"""Lecture / écriture du dataset et de la file de suggestions."""
from datetime import datetime

import pandas as pd

from .config import BASE_PATH, COLUMNS, DATA_PATH, LABELS, SUGGESTIONS_PATH


def _key(msg: str) -> str:
    return " ".join(str(msg).casefold().split())


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df = df.dropna(subset=["message", "label"])
    df["label"] = df["label"].astype(int)
    return df[COLUMNS].reset_index(drop=True)


def save_dataset(df: pd.DataFrame) -> None:
    df[COLUMNS].to_csv(DATA_PATH, index=False, encoding="utf-8-sig")


def _next_num(df: pd.DataFrame) -> int:
    nums = df["identifiant"].astype(str).str.extract(r"^AJ(\d+)$")[0].dropna().astype(int)
    return int(nums.max()) + 1 if len(nums) else 1


def add_messages(rows: list[tuple[str, int]], source: str = "Ajout manuel") -> dict:
    """Ajoute des (message, label). Ignore les vides et les doublons.

    Retourne {"ajoutes": n, "doublons": n, "invalides": n}.
    """
    df = load_dataset()
    existing = {_key(m) for m in df["message"]}
    stats = {"ajoutes": 0, "doublons": 0, "invalides": 0}
    new_rows, num = [], _next_num(df)
    date = datetime.now().strftime("%Y-%m-%d")
    for msg, label in rows:
        msg = str(msg).strip()
        try:
            label = int(label)
        except (TypeError, ValueError):
            label = -1
        if len(msg) < 3 or label not in LABELS:
            stats["invalides"] += 1
            continue
        if _key(msg) in existing:
            stats["doublons"] += 1
            continue
        existing.add(_key(msg))
        new_rows.append({"identifiant": f"AJ{num:04d}", "message": msg, "label": label,
                         "categorie": LABELS[label], "remarque": f"{source} ({date})"})
        num += 1
        stats["ajoutes"] += 1
    if new_rows:
        save_dataset(pd.concat([df, pd.DataFrame(new_rows, columns=COLUMNS)], ignore_index=True))
    return stats


def ensure_base() -> int:
    """Réinsère dans le dataset les messages du socle camerounais qui manqueraient.

    Le socle (data/base_camerounaise.csv) est versionné avec le code : quoi qu'il arrive au
    fichier de données (redémarrage, ancienne sauvegarde), ces messages sont toujours présents.
    Retourne le nombre de messages réinsérés.
    """
    if not BASE_PATH.exists():
        return 0
    base = pd.read_csv(BASE_PATH, encoding="utf-8-sig")[COLUMNS]
    df = load_dataset()
    ids, keys = set(df["identifiant"]), {_key(m) for m in df["message"]}
    manquants = base[~base["identifiant"].isin(ids) & ~base["message"].map(_key).isin(keys)]
    if len(manquants):
        save_dataset(pd.concat([df, manquants], ignore_index=True))
    return int(len(manquants))


def delete_messages(ids: list[str]) -> int:
    ids = [i for i in ids if not str(i).startswith("CM")]  # le socle ne se supprime pas ici

    df = load_dataset()
    keep = df[~df["identifiant"].isin(ids)]
    save_dataset(keep)
    return len(df) - len(keep)


# ---- Suggestions des visiteurs (à valider par l'administrateur) ----
SUGG_COLS = ["date", "message", "label_suggere"]


def load_suggestions() -> pd.DataFrame:
    if SUGGESTIONS_PATH.exists():
        return pd.read_csv(SUGGESTIONS_PATH, encoding="utf-8-sig")
    return pd.DataFrame(columns=SUGG_COLS)


def add_suggestion(message: str, label: int) -> None:
    s = load_suggestions()
    row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "message": message.strip(), "label_suggere": int(label)}
    s = pd.concat([s, pd.DataFrame([row])], ignore_index=True)
    s.to_csv(SUGGESTIONS_PATH, index=False, encoding="utf-8-sig")


def save_suggestions(s: pd.DataFrame) -> None:
    s[SUGG_COLS].to_csv(SUGGESTIONS_PATH, index=False, encoding="utf-8-sig")
