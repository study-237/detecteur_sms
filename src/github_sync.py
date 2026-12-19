"""Stockage durable : le dataset est sauvegardé dans une branche dédiée du dépôt GitHub.

Pourquoi une branche à part ? Streamlit Cloud redémarre l'app à chaque commit de la
branche déployée. Écrire dans une branche « donnees » évite ces redémarrages.
"""
import base64

import requests

API = "https://api.github.com"


def _h(token: str) -> dict:
    return {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}


def ensure_branch(token: str, repo: str, branch: str, base: str) -> None:
    r = requests.get(f"{API}/repos/{repo}/git/ref/heads/{branch}", headers=_h(token), timeout=20)
    if r.status_code == 200:
        return
    b = requests.get(f"{API}/repos/{repo}/git/ref/heads/{base}", headers=_h(token), timeout=20)
    b.raise_for_status()
    c = requests.post(f"{API}/repos/{repo}/git/refs", headers=_h(token), timeout=20,
                      json={"ref": f"refs/heads/{branch}", "sha": b.json()["object"]["sha"]})
    c.raise_for_status()


def get_file(token: str, repo: str, path: str, branch: str):
    """Contenu du fichier (bytes) ou None s'il n'existe pas / si la branche n'existe pas."""
    r = requests.get(f"{API}/repos/{repo}/contents/{path}", headers=_h(token),
                     params={"ref": branch}, timeout=20)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    j = r.json()
    if j.get("content"):
        return base64.b64decode(j["content"])
    blob = requests.get(j["git_url"], headers=_h(token), timeout=30)
    blob.raise_for_status()
    return base64.b64decode(blob.json()["content"])


def push_file(token: str, repo: str, path: str, content: bytes, message: str,
              branch: str, base: str = "main") -> str:
    """Crée ou met à jour un fichier dans `branch` (créée si besoin). Retourne l'URL du commit."""
    ensure_branch(token, repo, branch, base)
    url = f"{API}/repos/{repo}/contents/{path}"
    for tentative in range(2):  # 2e essai si un autre commit est passé entre-temps
        r = requests.get(url, headers=_h(token), params={"ref": branch}, timeout=20)
        body = {"message": message, "branch": branch,
                "content": base64.b64encode(content).decode()}
        if r.status_code == 200:
            body["sha"] = r.json()["sha"]
        r = requests.put(url, headers=_h(token), json=body, timeout=30)
        if r.status_code in (409, 422) and tentative == 0:
            continue
        r.raise_for_status()
        return r.json()["commit"]["html_url"]
