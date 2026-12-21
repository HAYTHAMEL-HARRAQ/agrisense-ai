"""Indicateurs par parcelle : séries NDVI/NDMI, stress hydrique, sécheresse régionale."""
from __future__ import annotations

import numpy as np
import pandas as pd


def parcel_series(cube: dict, labels: np.ndarray, orchard: np.ndarray, min_valid: float = 0.6) -> pd.DataFrame:
    """Moyenne NDVI/NDMI de chaque parcelle pour chaque date, et médiane des vergers voisins."""
    ids = np.unique(labels[labels > 0])
    flat = labels.ravel()
    rows = []
    for t, day in enumerate(cube["dates"]):
        ndvi = cube["ndvi"][t].astype("float32").ravel()
        ndmi = cube["ndmi"][t].astype("float32").ravel()
        ok = np.isfinite(ndvi)
        peer_ndmi = np.nanmedian(np.where(orchard.ravel(), ndmi, np.nan))
        peer_ndvi = np.nanmedian(np.where(orchard.ravel(), ndvi, np.nan))
        # Statistiques par parcelle en une passe (bincount).
        n_all = np.bincount(flat, minlength=ids.max() + 1)
        n_ok = np.bincount(flat[ok], minlength=ids.max() + 1)
        s_ndvi = np.bincount(flat[ok], weights=ndvi[ok], minlength=ids.max() + 1)
        s_ndmi = np.bincount(flat[ok], weights=ndmi[ok], minlength=ids.max() + 1)
        for pid in ids:
            frac = n_ok[pid] / n_all[pid]
            if frac < min_valid:
                continue
            rows.append({
                "date": pd.Timestamp(day), "parcel": int(pid),
                "ndvi": s_ndvi[pid] / n_ok[pid], "ndmi": s_ndmi[pid] / n_ok[pid],
                "peer_ndvi": peer_ndvi, "peer_ndmi": peer_ndmi, "valid": frac,
            })
    df = pd.DataFrame(rows).sort_values(["parcel", "date"]).reset_index(drop=True)
    df["ndmi_rel"] = df["ndmi"] - df["peer_ndmi"]
    df["ndvi_rel"] = df["ndvi"] - df["peer_ndvi"]
    return df


def stress_index(series: pd.DataFrame) -> pd.DataFrame:
    """Indice de stress hydrique 0-100 à chaque date.

    60 % : rang de la parcelle parmi les vergers de la zone ce jour-là (NDMI bas = stress) ;
    40 % : baisse du NDMI de la parcelle sur ~15 jours. C'est un indice relatif : il
    signale les parcelles qui décrochent par rapport à leurs voisines et à elles-mêmes.
    """
    df = series.copy()
    df["rank"] = df.groupby("date")["ndmi"].rank(pct=True)
    prev = (df.set_index("date").groupby("parcel")["ndmi"]
              .transform(lambda s: s.rolling("16D", min_periods=1).max()).to_numpy())
    df["trend"] = df["ndmi"] - prev
    df["stress"] = (60 * (1 - df["rank"]) + 40 * np.clip(-df["trend"] / 0.08, 0, 1)).round(1)
    df["stress_level"] = pd.cut(df["stress"], [-1, 40, 65, 101], labels=["faible", "moyen", "élevé"]).astype(str)
    return df


def drought_indicator(weather: pd.DataFrame, as_of: pd.Timestamp, window: int = 90) -> dict:
    """Pluie des ``window`` derniers jours comparée à la même période des années passées."""
    rain = weather["rain"]
    cur = float(rain.loc[as_of - pd.Timedelta(days=window - 1): as_of].sum())
    past = []
    for y in sorted(set(rain.index.year)):
        end = as_of.replace(year=y) if not (as_of.month == 2 and as_of.day == 29) else as_of.replace(year=y, day=28)
        if end >= as_of or end - pd.Timedelta(days=window) < rain.index[0]:
            continue
        past.append(float(rain.loc[end - pd.Timedelta(days=window - 1): end].sum()))
    ref = float(np.mean(past)) if past else float("nan")
    anomaly = (cur - ref) / ref * 100 if ref and ref > 0 else float("nan")
    level = ("déficit sévère" if anomaly <= -50 else "déficit modéré" if anomaly <= -25
             else "plus humide que la normale" if anomaly >= 25 else "proche de la normale")
    return {"window_days": window, "rain_mm": round(cur, 1), "reference_mm": round(ref, 1),
            "anomaly_pct": round(anomaly, 0), "years": len(past), "level": level}
