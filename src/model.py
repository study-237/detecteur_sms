"""Entraînement, évaluation, sauvegarde et prédiction."""
import hashlib
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .config import LOCAL_WEIGHT, METRICS_PATH, MODEL_PATH, ORIGINAL_TAG, RANDOM_STATE, VALID_PATH
from .data import load_dataset
from .preprocess import TOKEN_LABELS, normalize


def _features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5),
                                 sublinear_tf=True, min_df=2)),
    ])


def build_pipeline() -> Pipeline:
    """Modèle déployé : TF-IDF (mots + caractères) + régression logistique (explicable)."""
    return Pipeline([
        ("tfidf", _features()),
        ("clf", LogisticRegression(C=10, max_iter=3000, class_weight="balanced")),
    ])


def dataset_hash(df: pd.DataFrame) -> str:
    payload = df[["message", "label"]].astype(str).sort_values("message").to_csv(index=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _weights(df: pd.DataFrame) -> np.ndarray:
    """Poids 1 pour le dataset d'origine, LOCAL_WEIGHT pour les messages locaux."""
    is_orig = df["remarque"].astype(str).str.contains(ORIGINAL_TAG, regex=False)
    return np.where(is_orig, 1.0, LOCAL_WEIGHT)


def _scores(y_true, y_pred) -> dict:
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "n_test": int(len(y_true))}


def train(df: pd.DataFrame | None = None) -> dict:
    df = (load_dataset() if df is None else df).reset_index(drop=True)
    X, y, w = df["message"].astype(str), df["label"].astype(int), _weights(df)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    # 1) Comparaison avec d'autres modèles (validation croisée, F1)
    candidates = {
        "Régression logistique (déployé)": build_pipeline(),
        "SVM linéaire": Pipeline([("tfidf", _features()), ("clf", LinearSVC(class_weight="balanced"))]),
        "Naive Bayes": Pipeline([("tfidf", _features()), ("clf", ComplementNB())]),
    }
    benchmark = {n: float(np.mean(cross_val_score(p, X, y, cv=cv, scoring="f1",
                                                  params={"clf__sample_weight": w})))
                 for n, p in candidates.items()}

    # 2) Évaluation honnête : 80 % entraînement / 20 % test jamais vu
    itr, ite = train_test_split(df.index, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    ev = build_pipeline().fit(X[itr], y[itr], clf__sample_weight=w[itr])
    pred = pd.Series(ev.predict(X[ite]), index=ite)
    tn, fp, fn, tp = confusion_matrix(y[ite], pred, labels=[0, 1]).ravel()
    local_te = ite[w[ite] > 1.0]
    test_local = _scores(y[local_te], pred[local_te]) if len(local_te) >= 10 else None

    # 3) Modèle final : réentraîné sur 100 % des données
    final = build_pipeline().fit(X, y, clf__sample_weight=w)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)

    # 4) Validation locale : messages écrits à part, jamais vus à l'entraînement
    validation_locale = None
    if VALID_PATH.exists():
        val = pd.read_csv(VALID_PATH, encoding="utf-8-sig").dropna()
        train_keys = {" ".join(m.casefold().split()) for m in X}
        val = val[~val["message"].map(lambda m: " ".join(str(m).casefold().split())).isin(train_keys)]
        if len(val) >= 10:
            vp = final.predict(val["message"].astype(str))
            validation_locale = _scores(val["label"].astype(int), vp)

    metrics = {
        "date_entrainement": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "hash_dataset": dataset_hash(df),
        "n_messages": int(len(df)),
        "n_frauduleux": int(y.sum()),
        "n_normaux": int((y == 0).sum()),
        "n_locaux": int((w > 1.0).sum()),
        "test": _scores(y[ite], pred),
        "test_local": test_local,
        "validation_locale": validation_locale,
        "matrice_confusion": {"vrai_negatif": int(tn), "faux_positif": int(fp),
                              "faux_negatif": int(fn), "vrai_positif": int(tp)},
        "benchmark_f1_cv5": benchmark,
    }
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def ensure_model():
    """Charge le modèle ; le réentraîne s'il est absent, illisible ou si le dataset a changé."""
    df = load_dataset()
    if MODEL_PATH.exists() and METRICS_PATH.exists():
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            if metrics.get("hash_dataset") == dataset_hash(df):
                return joblib.load(MODEL_PATH), metrics
        except Exception:
            pass  # fichier corrompu ou version de scikit-learn différente -> on réentraîne
    metrics = train(df)
    return joblib.load(MODEL_PATH), metrics


def predict_proba(pipe, text: str) -> float:
    return float(pipe.predict_proba([text])[0][1])


def explain(pipe, text: str, k: int = 6) -> dict:
    """Mots / éléments qui poussent vers « frauduleux » ou vers « normal »."""
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    names = tfidf.get_feature_names_out()
    X = tfidf.transform([text]).tocoo()
    contribs = {}
    for j, v in zip(X.col, X.data):
        n = names[j]
        if not n.startswith("word__") or " " in n:
            continue
        w = n[len("word__"):]
        contribs[TOKEN_LABELS.get(w, w)] = float(v * clf.coef_[0][j])
    ordered = sorted(contribs.items(), key=lambda kv: kv[1])
    return {
        "risque": [(w, c) for w, c in reversed(ordered) if c > 0][:k],
        "rassurant": [(w, c) for w, c in ordered if c < 0][:k],
    }
