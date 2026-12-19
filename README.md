# Détection de messages frauduleux

Projet INF365 (Ingénierie de données), Université de Douala. Application Streamlit qui estime si un SMS ou
un message WhatsApp est frauduleux, avec un modèle TF-IDF + régression logistique.

## Fichiers
- `app.py` : application Streamlit
- `src/preprocess.py` : normalisation des messages
- `src/model.py` : entraînement, évaluation, prédiction
- `src/data.py` : ajout, import et suppression de messages
- `src/github_sync.py` : sauvegarde du dataset dans GitHub
- `data/dataset_messages_nettoye.csv` : jeu de données

## Données
SMS SpamShield (CC BY 4.0) traduits en français, plus des messages de style camerounais rédigés pour le
projet (identifiants `CM…`, numéros fictifs). Les messages ajoutés ensuite portent l'identifiant `AJ…`.

## Lancer en local
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # puis modifier le mot de passe
streamlit run app.py
```
Le modèle est entraîné au premier lancement (une dizaine de secondes).

## Déploiement
Voir `.streamlit/secrets.toml.example` pour les paramètres (mot de passe administrateur, sauvegarde GitHub).
Sur Streamlit Community Cloud, ces paramètres se collent dans Settings > Secrets.

## Limites
Le jeu de départ est traduit de l'anglais : il détecte bien les fausses loteries, moins bien les arnaques
locales. Les scores sur les messages locaux reposent sur peu d'exemples et sont indicatifs.
