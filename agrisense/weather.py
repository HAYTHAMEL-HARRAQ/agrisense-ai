"""Météo journalière : NASA POWER (archive) et Open-Meteo (prévision à 7 jours).

* Archive : jeu NASA POWER GEOS-IT (version 10) publié en Zarr sur AWS Open Data
  (``s3://nasa-power``). Lecture directe des blocs Zarr, sans clé ni compte.
  Variables : température min/max, humidité, vent, pluie, humidité du sol de la
  zone racinaire (GWETROOT). Grille de 0,5° x 0,625° (~55 km) : c'est une météo
  régionale, pas une station au champ.
* Prévision : API gratuite Open-Meteo (sans clé). Si elle n'est pas joignable,
  le module renvoie une prévision « naïve » (moyenne des 7 derniers jours),
  marquée comme telle dans la colonne ``source``.
"""
from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd

POWER_URL = "https://nasa-power.s3.us-west-2.amazonaws.com/geosit/temporal/power_geosit_daily_temporal_lst.zarr"
POWER_VARS = ["T2M_MAX", "T2M_MIN", "T2M", "RH2M", "WS2M", "PRECTOTCORR", "GWETROOT", "GWETTOP"]
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"


def _get(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - URL fixe
        return resp.read()


@lru_cache(maxsize=1)
def _zmetadata() -> dict:
    return json.loads(_get(f"{POWER_URL}/.zmetadata"))["metadata"]


def _decode_chunk(raw: bytes, zarray: dict) -> np.ndarray:
    from numcodecs import get_codec

    buf = get_codec(zarray["compressor"]).decode(raw) if zarray.get("compressor") else raw
    arr = np.frombuffer(buf, dtype=np.dtype(zarray["dtype"]))
    for f in reversed(zarray.get("filters") or []):
        arr = get_codec(f).decode(arr)
    return np.asarray(arr).reshape(zarray["chunks"])


@lru_cache(maxsize=8)
def _coord(name: str) -> np.ndarray:
    za = _zmetadata()[f"{name}/.zarray"]
    return _decode_chunk(_get(f"{POWER_URL}/{name}/0"), za)[: za["shape"][0]]


def power_point(lat: float, lon: float, start: str, end: str, variables=POWER_VARS) -> pd.DataFrame:
    """Série journalière NASA POWER au point de grille le plus proche."""
    meta = _zmetadata()
    lats, lons = _coord("lat"), _coord("lon")
    iy, ix = int(np.abs(lats - lat).argmin()), int(np.abs(lons - lon).argmin())
    t_attrs = meta["time/.zattrs"]
    origin = pd.Timestamp(t_attrs["units"].split("since ")[1])
    times = origin + pd.to_timedelta(_coord("time"), unit="D")
    d0, d1 = pd.Timestamp(start), pd.Timestamp(end)
    out = {}
    for var in variables:
        za = meta[f"{var}/.zarray"]
        ct, cy, cx = za["chunks"]
        sep = za.get("dimension_separator", ".")
        i0, i1 = int(np.searchsorted(times, d0)), int(np.searchsorted(times, d1, side="right"))
        values = np.full(i1 - i0, np.nan, dtype="float32")
        for kt in range(i0 // ct, (i1 - 1) // ct + 1):
            key = sep.join(map(str, (kt, iy // cy, ix // cx)))
            try:
                block = _decode_chunk(_get(f"{POWER_URL}/{var}/{key}"), za)
            except urllib.error.HTTPError:
                continue
            series = block[:, iy % cy, ix % cx]
            a, b = max(i0, kt * ct), min(i1, (kt + 1) * ct)
            values[a - i0 : b - i0] = series[a - kt * ct : b - kt * ct]
        out[var] = values
    df = pd.DataFrame(out, index=pd.DatetimeIndex(times[i0:i1], name="date"))
    df = df.where(df > -900)  # valeurs manquantes POWER (-999)
    df.attrs["grid_point"] = (float(lats[iy]), float(lons[ix]))
    return df.dropna(how="all")


def extraterrestrial_radiation(lat_deg: float, doy: np.ndarray) -> np.ndarray:
    """Rayonnement extraterrestre Ra (MJ m-2 j-1), FAO-56 éq. 21."""
    phi = math.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    return (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws)
    )


def et0_hargreaves(tmax, tmin, lat_deg: float, doy) -> np.ndarray:
    """ET0 de Hargreaves-Samani (mm/j), méthode de repli admise par la FAO-56 (éq. 52)."""
    tmax, tmin = np.asarray(tmax, float), np.asarray(tmin, float)
    ra_mm = 0.408 * extraterrestrial_radiation(lat_deg, np.asarray(doy, float))
    tmean = (tmax + tmin) / 2
    return np.maximum(0.0023 * ra_mm * (tmean + 17.8) * np.sqrt(np.maximum(tmax - tmin, 0)), 0)


def history(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    df = power_point(lat, lon, start, end)
    df = df.rename(columns={
        "T2M_MAX": "tmax", "T2M_MIN": "tmin", "T2M": "tmean", "RH2M": "rh",
        "WS2M": "wind", "PRECTOTCORR": "rain", "GWETROOT": "soil_root", "GWETTOP": "soil_top",
    })
    df["et0"] = et0_hargreaves(df["tmax"], df["tmin"], lat, df.index.dayofyear)
    df["source"] = "NASA POWER GEOS-IT"
    return df


def forecast(lat: float, lon: float, last_obs: pd.DataFrame, days: int = 7) -> pd.DataFrame:
    """Prévision à ``days`` jours : Open-Meteo, sinon persistance des 7 derniers jours."""
    params = (
        f"?latitude={lat}&longitude={lon}&forecast_days={days}&timezone=Africa%2FCasablanca"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,"
        "relative_humidity_2m_mean,et0_fao_evapotranspiration,wind_speed_10m_mean"
    )
    try:
        d = json.loads(_get(OPEN_METEO_URL + params, timeout=20))["daily"]
        df = pd.DataFrame({
            "tmax": d["temperature_2m_max"], "tmin": d["temperature_2m_min"],
            "rain": d["precipitation_sum"], "rh": d["relative_humidity_2m_mean"],
            "et0": d["et0_fao_evapotranspiration"], "wind": np.array(d["wind_speed_10m_mean"]) / 3.6,
        }, index=pd.DatetimeIndex(pd.to_datetime(d["time"]), name="date"))
        df["tmean"] = (df["tmax"] + df["tmin"]) / 2
        df["source"] = "Open-Meteo (prévision)"
        return df
    except (urllib.error.URLError, OSError, KeyError, ValueError):
        recent = last_obs.tail(7).mean(numeric_only=True)
        start = last_obs.index[-1] + timedelta(days=1)
        idx = pd.date_range(start, periods=days, freq="D", name="date")
        df = pd.DataFrame({c: recent[c] for c in ["tmax", "tmin", "tmean", "rh", "wind", "rain", "et0"]}, index=idx)
        df["et0"] = et0_hargreaves(df["tmax"], df["tmin"], lat, idx.dayofyear)
        df["source"] = "prévision naïve (moyenne des 7 derniers jours)"
        return df
