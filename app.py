"""Détecteur de messages frauduleux — interface Streamlit."""
import hmac
import io
import os

import pandas as pd
import streamlit as st

from src.config import DATA_PATH, SEUIL_FRAUDE, SEUIL_SUSPECT, SUGGESTIONS_PATH
from src.data import (add_messages, add_suggestion, delete_messages, ensure_base, load_dataset,
                      load_suggestions, save_suggestions)
from src.github_sync import get_file, push_file
from src.model import ensure_model, explain, predict_proba, train

COURS = "INF365 – Ingénierie de données"
UNIVERSITE = "Université de Douala"
EQUIPE = ""  # ex. "Nom 1, Nom 2, Nom 3" ; laissez vide pour ne rien afficher

st.set_page_config(page_title="Détection de messages frauduleux", layout="wide")


# ───────────────────────── Utilitaires ─────────────────────────
def secret(name: str, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)


@st.cache_resource(show_spinner="Chargement du modèle…")
def get_model():
    return ensure_model()


# ── Stockage durable (branche GitHub « donnees ») ──
FICHIERS = {DATA_PATH: "data/dataset_messages_nettoye.csv", SUGGESTIONS_PATH: "data/suggestions.csv"}


def gh_cfg():
    token, repo = secret("GITHUB_TOKEN"), secret("GITHUB_REPO")
    if not (token and repo):
        return None
    return {"token": token, "repo": repo, "base": secret("GITHUB_BRANCH", "main"),
            "branch": secret("GITHUB_DATA_BRANCH", "donnees")}


@st.cache_resource(show_spinner="Synchronisation des données…")
def bootstrap() -> str:
    """Au démarrage : récupère le dataset sauvegardé (le disque de l'hébergeur repart de zéro)."""
    cfg = gh_cfg()
    etat = "off"
    if cfg:
        try:
            for local, remote in FICHIERS.items():
                content = get_file(cfg["token"], cfg["repo"], remote, cfg["branch"])
                if content:
                    local.write_bytes(content)
            etat = "ok"
        except Exception as e:
            etat = f"erreur : {e}"
    # Le socle camerounais est toujours réinséré, même si la sauvegarde distante est ancienne ou absente
    if ensure_base() and etat == "ok":
        sync_up([DATA_PATH], silent=True)
    return etat


def sync_up(paths, silent=False) -> bool:
    """Sauvegarde les fichiers dans GitHub. Sans configuration : avertit que les données sont éphémères."""
    cfg = gh_cfg()
    if not cfg:
        if not silent:
            st.warning("Sauvegarde GitHub non configurée : cet ajout sera perdu au redémarrage de l'app. "
                       "Téléchargez le CSV ou configurez les Secrets (voir README).")
        return False
    try:
        for path in paths:
            if path.exists():
                push_file(cfg["token"], cfg["repo"], FICHIERS[path], path.read_bytes(),
                          "Mise à jour des données depuis l'application", cfg["branch"], cfg["base"])
        if not silent:
            st.toast("Données sauvegardées sur GitHub")
        return True
    except Exception as e:
        if not silent:
            st.error(f"La sauvegarde GitHub a échoué ({e}). Téléchargez le CSV pour ne rien perdre.")
        return False


def sidebar_status():
    etat = bootstrap()
    if etat == "off":
        st.sidebar.warning("Sauvegarde GitHub non configurée : les ajouts disparaîtront au redémarrage.")
    elif etat == "ok":
        st.sidebar.caption("Données sauvegardées sur GitHub")
    else:
        st.sidebar.error(f"Synchronisation GitHub impossible — {etat}")


def is_admin() -> bool:
    return st.session_state.get("admin", False)


def sidebar_login():
    st.sidebar.divider()
    if is_admin():
        st.sidebar.success("Mode administrateur")
        if st.sidebar.button("Se déconnecter"):
            st.session_state["admin"] = False
            st.rerun()
        return
    pwd_ref = secret("ADMIN_PASSWORD")
    with st.sidebar.expander("Administration"):
        if not pwd_ref:
            st.warning("Aucun mot de passe défini. Ajoutez ADMIN_PASSWORD dans .streamlit/secrets.toml (voir README).")
            return
        pwd = st.text_input("Mot de passe", type="password")
        if st.button("Connexion"):
            if hmac.compare_digest(str(pwd), str(pwd_ref)):
                st.session_state["admin"] = True
                st.rerun()
            else:
                st.error("Mot de passe incorrect.")


def need_admin() -> bool:
    if is_admin():
        return False
    st.info("Cette section est réservée à l'administrateur. Connectez-vous dans la barre latérale.")
    return True


def retrain():
    with st.spinner("Entraînement en cours…"):
        train()
        get_model.clear()


# ───────────────────────── Pages ─────────────────────────
EXEMPLES = {
    "Faux gain": "FÉLICITATIONS! Vous avez gagné 500000 FCFA. Appelez le 655123456 maintenant ou cliquez http://bit.ly/xyz",
    "Faux Mobile Money": "Cher client, votre compte est bloqué. Envoyez votre code PIN au 690000000 pour le débloquer.",
    "Message normal": "Salut, tu viens ce soir à la réunion de 18h ? On se retrouve devant l'université.",
}


def page_analyse():
    pipe, _ = get_model()
    st.title("Détection de messages frauduleux")
    st.caption("Collez un SMS ou un message WhatsApp : le modèle estime la probabilité qu'il soit frauduleux.")

    cols = st.columns(len(EXEMPLES))
    for col, (nom, txt) in zip(cols, EXEMPLES.items()):
        if col.button(nom, width="stretch"):
            st.session_state["msg"] = txt
            st.session_state.pop("resultat", None)

    msg = st.text_area("Message à analyser", key="msg", height=150, placeholder="Collez le message ici…")
    if st.button("Analyser", type="primary", disabled=not msg.strip()):
        st.session_state["resultat"] = {"msg": msg, "p": predict_proba(pipe, msg), "exp": explain(pipe, msg)}
        st.session_state.pop("feedback_ok", None)

    r = st.session_state.get("resultat")
    if not r:
        return
    p = r["p"]
    if p >= SEUIL_FRAUDE:
        st.error(f"**Message probablement frauduleux** — risque {p:.0%}")
    elif p >= SEUIL_SUSPECT:
        st.warning(f"**Message suspect** — risque {p:.0%}. Ne cliquez sur rien et vérifiez auprès de l'expéditeur officiel.")
    else:
        st.success(f"**Message probablement normal** — risque {p:.0%}")
    st.progress(min(max(p, 0.0), 1.0))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Ce qui augmente le risque**")
        for w, _ in r["exp"]["risque"] or []:
            st.markdown(f"- {w}")
        if not r["exp"]["risque"]:
            st.caption("Rien de notable.")
    with c2:
        st.markdown("**Ce qui rassure**")
        for w, _ in r["exp"]["rassurant"] or []:
            st.markdown(f"- {w}")
        if not r["exp"]["rassurant"]:
            st.caption("Rien de notable.")

    st.caption("Outil d'aide à la décision, pas une garantie. Ne communiquez jamais votre code PIN, "
               "et n'effectuez aucun transfert sur la base d'un seul message.")

    with st.expander("Ce résultat est faux ? Aidez à améliorer le modèle"):
        if st.session_state.get("feedback_ok"):
            st.success("Merci ! Votre suggestion sera vérifiée avant d'être utilisée.")
        else:
            vrai = st.radio("Ce message est en réalité :", ["Frauduleux", "Normal"], horizontal=True)
            if st.button("Envoyer la correction"):
                add_suggestion(r["msg"], 1 if vrai == "Frauduleux" else 0)
                sync_up([SUGGESTIONS_PATH], silent=True)
                st.session_state["feedback_ok"] = True
                st.rerun()


def page_ajout():
    st.title("Enrichir le dataset")
    if need_admin():
        return
    t1, t2, t3 = st.tabs(["Un message", "Import CSV", "Suggestions des visiteurs"])

    with t1:
        with st.form("ajout_simple", clear_on_submit=True):
            m = st.text_area("Message", height=120)
            lab = st.radio("Type", ["Frauduleux", "Normal"], horizontal=True)
            if st.form_submit_button("Ajouter au dataset", type="primary"):
                res = add_messages([(m, 1 if lab == "Frauduleux" else 0)])
                if res["ajoutes"]:
                    st.success("Message ajouté. Réentraînez le modèle (page « Données et modèle »).")
                    sync_up([DATA_PATH])
                elif res["doublons"]:
                    st.warning("Ce message existe déjà dans le dataset.")
                else:
                    st.error("Message invalide (trop court ?).")

    with t2:
        st.markdown("Fichier CSV avec au minimum les colonnes **message** et **label** "
                    "(1 = frauduleux, 0 = normal). Séparateur `,` ou `;`.")
        up = st.file_uploader("Fichier CSV", type="csv")
        if up is not None:
            try:
                raw = up.getvalue().decode("utf-8-sig")
                df = pd.read_csv(io.StringIO(raw), sep=None, engine="python")
                df.columns = [c.strip().lower() for c in df.columns]
                assert {"message", "label"} <= set(df.columns)
                df["label"] = pd.to_numeric(df["label"], errors="coerce")
                st.dataframe(df.head(10), width="stretch")
                st.caption(f"{len(df)} ligne(s) détectée(s).")
                if st.button("Importer", type="primary"):
                    rows = [(m, int(l) if pd.notna(l) else -1) for m, l in zip(df["message"], df["label"])]
                    res = add_messages(rows, source="Import CSV")
                    st.success(f"{res['ajoutes']} ajouté(s) · {res['doublons']} doublon(s) ignoré(s) · "
                               f"{res['invalides']} invalide(s) ignoré(s).")
                    if res["ajoutes"]:
                        sync_up([DATA_PATH])
            except Exception:
                st.error("Fichier illisible : vérifiez les colonnes « message » et « label ».")

    with t3:
        s = load_suggestions()
        if s.empty:
            st.info("Aucune suggestion en attente.")
        else:
            st.caption(f"{len(s)} suggestion(s) en attente. Cochez celles que vous validez "
                       "(corrigez l'étiquette si besoin).")
            s = s.copy()
            s["label_suggere"] = s["label_suggere"].astype(int)
            s.insert(0, "valider", False)
            s.insert(1, "rejeter", False)
            ed = st.data_editor(s, width="stretch", hide_index=True,
                                disabled=["date", "message"], key="sugg_editor",
                                column_config={"label_suggere": st.column_config.SelectboxColumn(
                                    "label (1=fraude)", options=[0, 1])})
            if st.button("Appliquer", type="primary"):
                ok = ed[ed["valider"]]
                res = add_messages(list(zip(ok["message"], ok["label_suggere"])), source="Suggestion validée")
                reste = ed[~(ed["valider"] | ed["rejeter"])]
                save_suggestions(reste[["date", "message", "label_suggere"]])
                sync_up([DATA_PATH, SUGGESTIONS_PATH])
                st.success(f"{res['ajoutes']} message(s) ajouté(s).")
                st.rerun()


def page_dataset():
    pipe, metrics = get_model()
    st.title("Données et modèle")
    df = load_dataset()

    c = st.columns(4)
    c[0].metric("Messages", len(df))
    c[1].metric("Frauduleux", int((df["label"] == 1).sum()))
    c[2].metric("Normaux", int((df["label"] == 0).sum()))
    c[3].metric("Dernier entraînement", metrics["date_entrainement"])

    st.subheader("Performances (20 % de messages jamais vus à l'entraînement)")
    t = metrics["test"]
    c = st.columns(4)
    c[0].metric("Exactitude", f"{t['accuracy']:.1%}")
    c[1].metric("Précision", f"{t['precision']:.1%}", help="Parmi les messages signalés frauduleux, part qui l'est vraiment.")
    c[2].metric("Rappel", f"{t['recall']:.1%}", help="Parmi les vraies fraudes, part détectée.")
    c[3].metric("F1", f"{t['f1']:.1%}")
    vl = metrics.get("validation_locale")
    if vl:
        st.markdown("**Validation locale** (messages camerounais écrits à part, jamais utilisés pour entraîner)")
        c = st.columns(4)
        c[0].metric("Exactitude", f"{vl['accuracy']:.1%}")
        c[1].metric("Précision", f"{vl['precision']:.1%}")
        c[2].metric("Rappel", f"{vl['recall']:.1%}")
        c[3].metric("Messages", vl["n_test"])
        st.caption("Échantillon réduit et rédigé par l'équipe : résultat indicatif, pas une garantie.")
    m = metrics["matrice_confusion"]
    st.dataframe(pd.DataFrame([[m["vrai_negatif"], m["faux_positif"]], [m["faux_negatif"], m["vrai_positif"]]],
                              index=["Réel : normal", "Réel : fraude"],
                              columns=["Prédit : normal", "Prédit : fraude"]))
    with st.expander("Comparaison avec d'autres algorithmes (F1, validation croisée 5 plis)"):
        st.bar_chart(pd.Series(metrics["benchmark_f1_cv5"]))

    st.subheader("Contenu du dataset")
    flt = st.selectbox("Filtrer", ["Tous", "Frauduleux", "Normaux", "Style camerounais (synthétique)", "Ajoutés par moi"])
    view = df
    if flt == "Frauduleux":
        view = df[df.label == 1]
    elif flt == "Normaux":
        view = df[df.label == 0]
    elif flt.startswith("Style camerounais"):
        view = df[df.identifiant.str.startswith("CM")]
    elif flt == "Ajoutés par moi":
        view = df[df.identifiant.str.startswith("AJ")]
    q = st.text_input("Rechercher un mot")
    if q:
        view = view[view.message.str.contains(q, case=False, regex=False)]
    st.dataframe(view, width="stretch", hide_index=True)

    st.subheader("Administration")
    if need_admin():
        return
    a, b, c3 = st.columns(3)
    if a.button("Réentraîner le modèle", type="primary"):
        retrain()
        st.success("Modèle réentraîné.")
        st.rerun()
    b.download_button("Télécharger le dataset", DATA_PATH.read_bytes(),
                      file_name="dataset_messages_nettoye.csv", mime="text/csv")

    with c3:
        if gh_cfg():
            if st.button("Forcer la sauvegarde GitHub"):
                if sync_up([DATA_PATH, SUGGESTIONS_PATH]):
                    st.success("Dataset sauvegardé.")
        else:
            st.caption("GitHub non configuré : téléchargez le CSV pour ne rien perdre (voir README).")

    with st.expander("Supprimer des messages (ex. erreur d'étiquette)"):
        st.caption("Les messages du socle camerounais (CM…) sont protégés : ils se modifient dans "
                   "data/base_camerounaise.csv.")
        ids = st.multiselect("Identifiants à supprimer",
                             [i for i in df["identifiant"].tolist() if not i.startswith("CM")])
        if ids and st.button("Supprimer définitivement"):
            n = delete_messages(ids)
            sync_up([DATA_PATH])
            st.success(f"{n} message(s) supprimé(s). Réentraînez le modèle.")
            st.rerun()


def page_apropos():
    _, m = get_model()
    st.title("À propos du projet")
    st.caption(f"Projet du cours {COURS} — {UNIVERSITE}, L3 Informatique" + (f" — {EQUIPE}" if EQUIPE else ""))

    st.markdown("""
### Contexte
Au Cameroun, le Mobile Money (Orange Money, MTN MoMo) est utilisé tous les jours, et les messages
frauduleux qui s'y rattachent sont devenus courants : faux gains, demandes de code PIN, faux recrutements,
faux colis. Ce projet cherche à repérer automatiquement ce type de message à partir de son texte.

### Objectif
Mettre en place une chaîne de données complète, de la collecte à la mise en service : préparer un jeu de
messages étiquetés, entraîner un classifieur, mesurer ses performances, le publier sous forme d'application
web, et pouvoir enrichir le jeu de données au fil du temps.

### Chaîne de traitement
1. **Collecte et nettoyage** : jeu de départ en français, suppression des doublons et des lignes vides.
2. **Préparation** : les liens, numéros de téléphone, montants et codes courts sont remplacés par des
   jetons génériques, pour que le modèle retienne la présence de ces éléments plutôt que leur valeur.
3. **Représentation** : TF-IDF sur les mots (1 à 2 mots) et sur les groupes de caractères (2 à 5).
4. **Modèle** : régression logistique, choisie pour sa lisibilité (on peut afficher les mots qui ont pesé
   dans la décision). Comparée à un SVM linéaire et à un Naive Bayes par validation croisée à 5 plis.
5. **Évaluation** : 80 % des messages pour l'entraînement, 20 % pour le test.
6. **Mise en service** : application Streamlit, code versionné sur GitHub, données sauvegardées dans une
   branche dédiée du dépôt.
7. **Mise à jour** : ajout de messages, import CSV, suggestions des visiteurs validées par l'administrateur,
   puis réentraînement.

### Données
""")
    st.markdown(
        f"Le jeu actuel contient **{m['n_messages']} messages** ({m['n_frauduleux']} frauduleux, "
        f"{m['n_normaux']} normaux). La base d'origine est le jeu SpamShield (licence CC BY 4.0), "
        "composé de SMS britanniques traduits en français. Comme ils reflètent mal le contexte camerounais, "
        f"**{m['n_locaux']} messages locaux** ont été ajoutés. Ceux dont l'identifiant commence par `CM` sont "
        "des messages **rédigés pour le projet** (numéros fictifs), à partir de schémas d'arnaque courants : "
        "ce ne sont pas des messages réels. Les messages ajoutés ensuite portent l'identifiant `AJ`.")

    t, vl = m["test"], m.get("validation_locale")
    st.markdown("### Résultats")
    st.markdown(
        f"Sur {t['n_test']} messages de test : exactitude **{t['accuracy']:.1%}**, précision "
        f"**{t['precision']:.1%}**, rappel **{t['recall']:.1%}**, F1 **{t['f1']:.1%}**. "
        "Le détail (matrice de confusion, comparaison des modèles) est dans la page « Données et modèle ».")
    if vl:
        st.markdown(
            f"Sur une validation locale de {vl['n_test']} messages camerounais écrits à part et jamais utilisés "
            f"pour l'entraînement : exactitude **{vl['accuracy']:.1%}**, rappel **{vl['recall']:.1%}**.")

    st.markdown("""
### Limites
- La base d'origine est traduite : elle reconnaît très bien les fausses loteries, moins bien les arnaques
  propres au Cameroun. Les messages locaux ajoutés compensent en partie, mais ils sont peu nombreux et
  rédigés par l'équipe : les scores sur cette partie sont indicatifs.
- Un score élevé n'est pas une preuve de fraude, un score bas n'est pas une garantie. En cas de doute,
  contactez directement l'opérateur ou la banque.

### Perspectives
- Collecter des messages réels, anonymisés, avec l'accord de leurs propriétaires.
- Tester d'autres représentations (par exemple des vecteurs de mots) et mesurer l'effet sur les messages locaux.
- Ajouter une analyse par lot (fichier de messages) et un suivi des erreurs signalées par les utilisateurs.
""")


# ───────────────────────── Navigation ─────────────────────────
PAGES = {"Analyser un message": page_analyse, "Enrichir le dataset": page_ajout,
         "Données et modèle": page_dataset, "À propos": page_apropos}
choix = st.sidebar.radio("Navigation", list(PAGES))
sidebar_login()
sidebar_status()
PAGES[choix]()
