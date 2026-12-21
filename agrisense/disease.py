"""Risque de maladies et ravageurs des agrumes à 7 jours (règles agronomiques).

Faute d'historique d'alertes confirmées sur le terrain, le prototype n'entraîne pas de
modèle : il applique des règles de favorabilité climatique tirées de la littérature
(conditions d'infection connues). Ce sont des indicateurs de démonstration, non validés
par un agronome.

* Alternariose (Alternaria alternata) : humidité élevée (>= 85 %) et 20 à 29 °C.
* Gommose à Phytophthora : pluie cumulée >= 10 mm sur 3 jours et 15 à 30 °C.
* Acarien tétranyque (Tetranychus urticae) : temps chaud et sec (Tmax >= 32 °C, HR <= 40 %).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DISEASES = {
    "alternariose": "Alternariose (taches brunes)",
    "phytophthora": "Gommose à Phytophthora",
    "tetranyque": "Acarien tétranyque",
}


def daily_favourability(w: pd.DataFrame) -> pd.DataFrame:
    tmean = w["tmean"]
    alt = np.clip((w["rh"] - 75) / 15, 0, 1) * ((tmean >= 18) & (tmean <= 30)).astype(float)
    rain3 = w["rain"].rolling(3, min_periods=1).sum()
    phy = np.clip(rain3 / 20, 0, 1) * ((tmean >= 15) & (tmean <= 30)).astype(float)
    tet = np.clip((w["tmax"] - 28) / 8, 0, 1) * np.clip((55 - w["rh"]) / 25, 0, 1)
    return pd.DataFrame({"alternariose": alt, "phytophthora": phy, "tetranyque": tet}, index=w.index)


def risk_7d(recent: pd.DataFrame, forecast: pd.DataFrame) -> dict:
    """Score 0-100 par maladie sur les 7 jours à venir, avec la raison principale."""
    w = pd.concat([recent.tail(3), forecast])
    fav = daily_favourability(w).loc[forecast.index]
    out = {}
    for key, label in DISEASES.items():
        s = fav[key]
        score = int(round(100 * (0.6 * s.max() + 0.4 * s.mean())))
        level = "élevé" if score >= 60 else "moyen" if score >= 30 else "faible"
        peak = s.idxmax().strftime("%d/%m") if s.max() > 0 else None
        out[key] = {"label": label, "score": score, "level": level, "peak_day": peak}
    return out
