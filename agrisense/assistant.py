"""Assistant agronomique de démonstration (français et darija).

Pas de modèle de langage ici : l'assistant cherche la fiche la plus proche de la
question dans une petite base de connaissances (``knowledge_base.json``) et ajoute le
contexte de la parcelle citée (ex. « P12 »). Le rapport prévoit à terme un modèle de
langage relié à cette base ; les fiches sont à faire relire par un agronome.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

KB_PATH = Path(__file__).with_name("knowledge_base.json")


def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+|[\u0600-\u06ff]+", text)


def is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06ff]", text))


def load_kb() -> list[dict]:
    return json.loads(KB_PATH.read_text(encoding="utf-8"))


def answer(question: str, parcels: dict | None = None, kb: list[dict] | None = None) -> dict:
    kb = kb or load_kb()
    tokens = set(normalize(question))
    best, best_score = None, 0
    for fiche in kb:
        kw = {k for word in fiche["keywords"] for k in normalize(word)}
        score = len(tokens & kw)
        if score > best_score:
            best, best_score = fiche, score
    lang = "darija" if is_arabic(question) else "fr"
    if best is None:
        text = ("Je n'ai pas de fiche sur ce sujet. Essayez : arrosage, stress, alternariose, gommose, "
                "acariens, cératite, engrais, sel, récolte, gel.")
        return {"fiche": None, "lang": "fr", "text": text}
    text = best[lang]
    m = re.search(r"\bp\s?(\d{1,3})\b", question.lower())
    if parcels and m:
        p = parcels.get(int(m.group(1)))
        if p:
            text += (f"\n\nParcelle P{int(m.group(1)):02d} : stress hydrique {p['stress_level']} "
                     f"({p['stress']}/100), arrosage conseillé {p['irrigation']['gross_mm']} mm cette semaine "
                     f"({p['irrigation']['m3_total']:.0f} m³).")
    return {"fiche": best["id"], "title": best["title"], "lang": lang, "text": text}
