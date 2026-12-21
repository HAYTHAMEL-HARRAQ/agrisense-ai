"""Plan d'irrigation hebdomadaire par bilan hydrique FAO-56 simplifié.

ETc = Kc x ET0, avec un Kc déduit de la vigueur mesurée par satellite :
Kcb = Kcb_max x fc, où fc (taux de couvert) est estimé par interpolation linéaire
du NDVI entre sol nu et couvert complet (Allen & Pereira, 2009). Le besoin net de la
semaine soustrait la pluie efficace, puis il est divisé par l'efficience du goutte-à-goutte.
1 mm sur un hectare = 10 m³.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CITRUS, CitrusParams


def cover_fraction(ndvi: float, p: CitrusParams = CITRUS) -> float:
    return float(np.clip((ndvi - p.ndvi_bare) / (p.ndvi_full - p.ndvi_bare), 0.0, 1.0))


def crop_coefficient(ndvi: float, p: CitrusParams = CITRUS) -> float:
    fc = cover_fraction(ndvi, p)
    return max(p.kc_soil, p.kcb_max * fc + p.kc_soil * (1 - fc))


def effective_rain(rain_mm: np.ndarray) -> np.ndarray:
    """Pluie efficace : les petites pluies (< 5 mm) s'évaporent ; 80 % du reste."""
    rain_mm = np.asarray(rain_mm, float)
    return np.where(rain_mm >= 5.0, 0.8 * rain_mm, 0.0)


def weekly_plan(ndvi: float, stress_level: str, fc_weather: pd.DataFrame, area_ha: float,
                p: CitrusParams = CITRUS) -> dict:
    kc = crop_coefficient(ndvi, p)
    etc = kc * fc_weather["et0"].to_numpy()
    eff = effective_rain(fc_weather["rain"].to_numpy())
    net = np.maximum(etc - eff, 0.0)
    # Une parcelle déjà en stress reçoit un complément de 20 % la première semaine.
    bonus = 1.2 if stress_level == "élevé" else 1.0
    gross = net.sum() * bonus / p.irrigation_efficiency
    raw_mm = p.depletion_fraction * p.taw_mm_per_m * p.root_depth_m
    n_turns = int(np.clip(np.ceil(gross / max(raw_mm / 3, 1)), 1, 7)) if gross > 0.5 else 0
    days = fc_weather.index
    schedule = []
    if n_turns:
        picks = np.linspace(0, len(days) - 1, n_turns).round().astype(int)
        for i in picks:
            schedule.append({"date": days[i].strftime("%Y-%m-%d"), "mm": round(gross / n_turns, 1)})
    return {
        "kc": round(kc, 2),
        "etc_mm": round(float(etc.sum()), 1),
        "rain_eff_mm": round(float(eff.sum()), 1),
        "gross_mm": round(float(gross), 1),
        "m3_per_ha": round(float(gross * 10), 0),
        "m3_total": round(float(gross * 10 * area_ha), 0),
        "schedule": schedule,
    }
