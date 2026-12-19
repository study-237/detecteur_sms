# 🛡️ Détecteur de messages frauduleux (Streamlit)

Analyse d'un message, enrichissement du dataset, réentraînement du modèle, sauvegarde durable.

## Contenu du dataset (1387 messages)
- 1269 SMS d'origine (SpamShield, CC BY 4.0, traduits en français).
- 118 messages **synthétiques de style camerounais** (identifiants `CM…`) : arnaques Orange Money / MTN MoMo,
  faux recrutements, fausses bourses, faux colis, codes de vérification, **et** vrais messages d'opérateurs,
  de banques, de la vie courante. Ils sont **écrits à la main** à partir de schémas d'arnaque courants,
  avec des numéros fictifs : ce ne sont pas des messages réels. Remplacez-les progressivement par du réel.
- Vos ajouts futurs reçoivent l'identifiant `AJ…`.
- Les données locales pèsent 3× plus à l'entraînement (`LOCAL_WEIGHT` dans `src/config.py`).

## 1. Lancer en local
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml     # puis éditez le mot de passe
streamlit run app.py
```
Le modèle est créé automatiquement au premier lancement (≈ 10 s) et à chaque changement du dataset.
En local, les fichiers de `data/` sont conservés normalement.

## 2. Mettre le projet sur GitHub
```bash
git init && git add . && git commit -m "Version initiale"
git branch -M main
git remote add origin https://github.com/VOTRE-COMPTE/detecteur-sms.git
git push -u origin main
```
(`secrets.toml` et le modèle sont exclus par `.gitignore`.)

## 3. Créer le jeton GitHub (pour ne rien perdre)
Sur Streamlit Cloud, le disque est effacé à chaque redémarrage. L'application sauvegarde donc le dataset
dans une branche `donnees` de votre dépôt, puis le récupère au démarrage.
1. GitHub → Settings → Developer settings → **Fine-grained personal access tokens** → Generate new token.
2. *Repository access* : **Only select repositories** → votre dépôt uniquement.
3. *Permissions → Repository → Contents* : **Read and write**. Durée : 1 an (notez la date de renouvellement).
4. Copiez le jeton (affiché une seule fois).

## 4. Déployer (Streamlit Community Cloud, gratuit)
1. https://share.streamlit.io → connexion GitHub → **Create app**.
2. Dépôt `detecteur-sms`, branche `main`, fichier principal `app.py` → **Deploy**.
3. **Settings → Secrets** : collez le contenu de `.streamlit/secrets.toml.example`, avec votre mot de passe
   admin, le jeton et le nom du dépôt. Sauvegardez ; l'app redémarre.
4. Vérifiez la barre latérale : « ☁️ Données sauvegardées sur GitHub ». Si vous voyez un avertissement
   orange, les Secrets sont absents ou incorrects.

## 5. Utilisation au quotidien
| Page | Accès | Rôle |
|---|---|---|
| Analyser un message | Public | Score de risque, explication, signalement d'erreur |
| Enrichir le dataset | Admin | Ajout d'un message, import CSV (`message`, `label`), validation des suggestions |
| Dataset & modèle | Public / Admin | Statistiques, performances ; réentraînement, export, sauvegarde, suppression |

Après chaque ajout : page **Dataset & modèle → Réentraîner le modèle**.
Chaque ajout, import ou suppression est sauvegardé automatiquement dans la branche `donnees`.
Les corrections des visiteurs vont dans une file d'attente : rien n'entre dans le dataset sans votre validation.

## 6. Précautions et limites
- **Branche `donnees` prioritaire** : une fois créée, c'est elle qui fournit le dataset à l'app. Si vous
  modifiez le CSV dans `main`, supprimez la branche `donnees` (ou copiez-y le fichier) pour que le
  changement soit pris en compte.
- **Suggestions des visiteurs** : sauvegardées au mieux ; si deux personnes écrivent en même temps, l'une
  peut échouer. Validez-les régulièrement.
- **Ne partagez jamais** le mot de passe admin ni le jeton. Si le jeton fuite : révoquez-le sur GitHub.
- **Vie privée** : n'ajoutez que des messages anonymisés (retirez noms, numéros, références de transaction).
- **Évaluation** : les chiffres sur les messages locaux reposent sur peu d'exemples (une vingtaine en
  test) rédigés par nous. Ils montrent que le modèle apprend le contexte local, pas qu'il est fiable sur
  tous les messages réels. Présentez-les ainsi en soutenance.
- Le modèle est une aide à la décision. Un score élevé n'est pas une preuve, un score bas non plus.

## 7. Prochaine étape pour la qualité
Collectez 200 à 300 messages **réels** (vos proches, vos groupes, avec leur accord), des deux classes,
équilibrés. Importez-les par CSV, réentraînez, puis comparez les performances sur ces seuls messages.
