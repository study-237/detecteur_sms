# Détection de messages frauduleux

Projet INF365 (Ingénierie de données), Université de Douala. Application Streamlit qui estime si un SMS ou
un message WhatsApp est frauduleux (TF-IDF + régression logistique).

## Fichiers
- `app.py` : application Streamlit
- `src/preprocess.py` : normalisation des messages
- `src/model.py` : entraînement, évaluation, prédiction
- `src/data.py` : ajout, import, suppression, réinsertion du socle camerounais
- `src/github_sync.py` : sauvegarde du dataset dans GitHub
- `data/dataset_messages_nettoye.csv` : jeu de données complet (1487 messages)
- `data/base_camerounaise.csv` : socle de 218 messages camerounais (permanent)
- `data/validation_locale.csv` : 40 messages camerounais réservés à l'évaluation (jamais utilisés pour entraîner)

## Données
- 1269 SMS SpamShield (CC BY 4.0) traduits en français.
- 218 messages de style camerounais (identifiants `CM…`) : arnaques Mobile Money, faux recrutements, fausses
  bourses, faux colis, faux prêts, usurpations de proches, mais aussi vrais messages d'opérateurs, de banques,
  d'établissements et de la vie courante. Ils sont rédigés pour le projet, avec des numéros fictifs : ce ne sont
  pas des messages réels.
- Les messages ajoutés par l'administrateur portent l'identifiant `AJ…`.

## Comment les données sont protégées
1. Le socle `CM…` est versionné avec le code. À chaque démarrage, l'application vérifie qu'il est présent dans le
   dataset et réinsère ce qui manque. Il ne peut donc pas être perdu.
2. Les messages `AJ…` sont sauvegardés dans la branche `donnees` du dépôt GitHub à chaque ajout, import ou
   suppression, et relus au démarrage. Cela demande de renseigner le jeton GitHub dans les Secrets.
3. Sans jeton, les messages `AJ…` sont perdus au redémarrage de l'hébergeur (le disque est effacé).

## Lancer en local
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # puis modifier le mot de passe
streamlit run app.py
```

## Déploiement
Paramètres dans `.streamlit/secrets.toml.example` (mot de passe administrateur, sauvegarde GitHub). Sur Streamlit
Community Cloud, ils se collent dans Settings > Secrets.

## Limites
Le jeu de départ est traduit de l'anglais. Les messages locaux sont peu nombreux et rédigés par l'équipe : la
validation locale (40 messages) est indicative, pas une preuve de fiabilité sur des messages réels.
