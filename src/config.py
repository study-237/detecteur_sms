"""Chemins et paramètres centraux du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "dataset_messages_nettoye.csv"
SUGGESTIONS_PATH = ROOT / "data" / "suggestions.csv"
BASE_PATH = ROOT / "data" / "base_camerounaise.csv"      # socle permanent, versionné avec le code
VALID_PATH = ROOT / "data" / "validation_locale.csv"     # jamais utilisé pour entraîner
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

COLUMNS = ["identifiant", "message", "label", "categorie", "remarque"]
LABELS = {0: "normal", 1: "indésirable"}  # 1 = message frauduleux / spam

# Seuils de décision sur la probabilité d'être frauduleux
SEUIL_SUSPECT = 0.40
SEUIL_FRAUDE = 0.70

RANDOM_STATE = 42

# Les données locales (camerounaises, ajoutées par vous) pèsent plus à l'entraînement
# que les SMS britanniques traduits : elles représentent votre vrai contexte.
LOCAL_WEIGHT = 3.0
ORIGINAL_TAG = "SpamShield"  # présent dans la colonne « remarque » du dataset d'origine
