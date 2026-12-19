"""Normalisation des messages avant vectorisation.

Les éléments très variables (liens, numéros, montants...) sont remplacés par des
jetons génériques : le modèle apprend « il y a un lien » plutôt qu'un lien précis.
"""
import re

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:com|net|org|co\.uk|info|biz|cm|fr|tk|ly)\b\S*)", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d \-.]{7,}\d)(?!\w)")
MONEY_RE = re.compile(
    r"(?:[£$€]\s?\d[\d.,]*|\d[\d.,]*\s?(?:£|\$|€|livres?|euros?|dollars?|fcfa|f\s?cfa|xaf|francs?)(?!\w))",
    re.I,
)
SHORTCODE_RE = re.compile(r"(?<!\w)\d{4,6}(?!\w)")
NUM_RE = re.compile(r"\d+")

# Jetons -> libellé lisible (utilisé pour expliquer les décisions)
TOKEN_LABELS = {
    "tokurl": "présence d'un lien",
    "tokemail": "présence d'une adresse e-mail",
    "toktel": "numéro de téléphone",
    "tokmontant": "montant d'argent",
    "tokcode": "code court (ex. 5 chiffres)",
    "toknombre": "nombre",
    "tokmaj": "beaucoup de MAJUSCULES",
    "tokexclam": "points d'exclamation répétés",
}


def normalize(text: str) -> str:
    text = str(text)
    extras = []
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 8 and sum(c.isupper() for c in letters) / len(letters) > 0.4:
        extras.append("tokmaj")
    if text.count("!") >= 2:
        extras.append("tokexclam")

    text = URL_RE.sub(" tokurl ", text)
    text = EMAIL_RE.sub(" tokemail ", text)
    text = PHONE_RE.sub(" toktel ", text)
    text = MONEY_RE.sub(" tokmontant ", text)
    text = SHORTCODE_RE.sub(" tokcode ", text)
    text = NUM_RE.sub(" toknombre ", text)
    return (text + " " + " ".join(extras)).casefold()
