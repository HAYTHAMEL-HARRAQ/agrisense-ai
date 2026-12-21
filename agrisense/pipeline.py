"""Chaîne complète : satellite + météo -> indicateurs -> modèle -> tableau de bord."""
from __future__ import annotations

import json
import logging
import warnings
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from . import cube as cube_mod
from . import disease, indicators, irrigation, maps, model, parcels, sentinel, weather
from .assistant import load_kb
from .vision import model_status
from .config import CACHE_DIR, DASHBOARD_DIR, OUTPUT_DIR, PILOT

log = logging.getLogger(__name__)
SPLIT_DATE = "2026-06-01"


def _center():
    w, s, e, n = PILOT.bbox
    return (s + n) / 2, (w + e) / 2


def load_weather(end: str) -> pd.DataFrame:
    path = CACHE_DIR / f"weather_{end}.csv"
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists():
        df = pd.read_csv(path, index_col="date", parse_dates=True)
        df.attrs["grid_point"] = tuple(json.loads(meta.read_text())["grid_point"])
    else:
        lat, lon = _center()
        df = weather.history(lat, lon, "2020-01-01", end)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
        meta.write_text(json.dumps({"grid_point": df.attrs["grid_point"]}))
    return df


def _r(x, n=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def _basemap(scene_id: str, profile: dict, out_dir) -> list:
    """Image en couleurs naturelles (TCI) de la scène la plus dégagée, servant de fond de carte."""
    sc = next(s for s in _scene_cache if s.scene_id == scene_id)
    rgb = []
    tci_url = sc.band_url("TCI")
    import rasterio

    with sentinel._gdal_env(), rasterio.open("/vsicurl/" + tci_url) as src:
        from rasterio.windows import from_bounds

        left, bottom, right, top = profile["bounds_utm"]
        win = from_bounds(left, bottom, right, top, transform=src.transform)
        h, w = profile["shape"]
        rgb = src.read(window=win, out_shape=(3, h * 2, w * 2)).astype("float32")
    prof10 = dict(profile, transform=[10, 0.0, left, 0.0, -10, top], shape=(h * 2, w * 2))
    arr, bounds = maps.to_wgs84(rgb, prof10, nodata=0)
    img = np.moveaxis(np.nan_to_num(arr), 0, -1)
    maps.save_rgb_jpeg(np.clip(img * 1.15, 0, 255), out_dir / "basemap.jpg", quality=72)
    return bounds


_scene_cache: list = []


def run(end: str | None = None) -> dict:
    end = end or date.today().isoformat()
    out_data = DASHBOARD_DIR / "data"
    out_img = DASHBOARD_DIR / "img"
    for d in (out_data, out_img, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Satellite
    _scene_cache[:] = sentinel.search_scenes(PILOT.mgrs_tile, PILOT.start, min(end, PILOT.end), PILOT.max_cloud)
    cube = cube_mod.build_cube(end=min(end, PILOT.end))
    ndvi = cube["ndvi"].astype("float32")
    ndmi = cube["ndmi"].astype("float32")
    dates = pd.to_datetime(cube["dates"])
    prof = cube["profile"]
    log.info("Cube : %d dates, %s -> %s", len(dates), dates[0].date(), dates[-1].date())

    # 2. Météo
    wx = load_weather(end)
    lat, lon = _center()
    fc = weather.forecast(lat, lon, wx)
    wx_all = pd.concat([wx, fc[~fc.index.isin(wx.index)]])

    # 3. Vergers et parcelles
    orchard = parcels.orchard_mask(ndvi)
    labels = parcels.split_parcels(orchard)
    log.info("Vergers : %.0f ha, %d parcelles", orchard.sum() * 0.04, labels.max())

    # 4. Séries et stress
    series = indicators.parcel_series(cube, labels, orchard)
    stress = model.add_history_features(indicators.stress_index(series))
    stress.to_csv(OUTPUT_DIR / "parcel_timeseries.csv.gz", index=False, float_format="%.4f")

    # 5. Modèle de prévision du stress
    ds = model.build_dataset(stress, wx)
    trained = model.train_and_evaluate(ds, SPLIT_DATE)
    metrics = trained["metrics"]
    log.info("Modèle : AUC %.3f (référence %.3f), lift top 10 %% x%.1f",
             metrics["auc_model"], metrics["auc_baseline"], metrics["lift_top10"])

    # 6. État du jour et prévision à 7 jours
    last_date = stress["date"].max()
    latest = stress[stress["date"] >= last_date - pd.Timedelta(days=12)].sort_values("date").groupby("parcel").tail(1)
    feats = model.forecast_features(latest, wx_all, horizon=7)
    feats["pred_delta"] = trained["reg"].predict(feats[model.FEATURES])
    feats["p_drop"] = trained["clf"].predict_proba(feats[model.FEATURES])[:, 1]
    feats = feats.set_index("parcel")
    base_rate = float(ds["drop"].mean())
    metrics["base_rate"] = round(base_rate, 3)

    # Indice de vigueur saisonnière : NDVI moyen des 12 derniers mois, en rang.
    year = stress[stress["date"] > last_date - pd.Timedelta(days=365)]
    vig = year.groupby("parcel")["ndvi"].mean()
    vig_rank = (vig.rank(pct=True) * 100).round(0)

    disease_risk = disease.risk_7d(wx, fc)
    drought = indicators.drought_indicator(wx, wx.index[-1])

    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    area = {int(i): float(c) * (PILOT.resolution ** 2) / 1e4 for i, c in zip(ids, counts)}
    props, parcel_state = {}, {}
    for _, row in latest.iterrows():
        pid = int(row["parcel"])
        plan = irrigation.weekly_plan(row["ndvi"], row["stress_level"], fc, area[pid])
        f = feats.loc[pid]
        # Niveaux relatifs au taux de base des décrochages dans l'historique.
        risk = "élevé" if f["p_drop"] >= 3 * base_rate else "moyen" if f["p_drop"] >= 1.5 * base_rate else "faible"
        state = {
            "id": pid, "name": f"P{pid:02d}", "area_ha": round(area[pid], 2),
            "date": row["date"].strftime("%Y-%m-%d"),
            "ndvi": _r(row["ndvi"]), "ndmi": _r(row["ndmi"]), "ndmi_rel": _r(row["ndmi_rel"]),
            "trend": _r(row["trend"]), "stress": _r(row["stress"], 0), "stress_level": row["stress_level"],
            "p_drop_7d": _r(f["p_drop"], 2), "pred_delta_7d": _r(f["pred_delta"]), "risk_7d": risk,
            "vigour_rank": int(vig_rank.get(pid, 0)), "vigour_ndvi": _r(vig.get(pid, np.nan)),
            "irrigation": plan,
        }
        parcel_state[pid] = state
        props[pid] = {"id": pid, "name": state["name"]}
    geo = parcels.to_geojson(labels, prof, props)

    # 7. Séries temporelles pour les graphiques
    # Format compact : dates communes, valeurs alignées (null quand la parcelle est masquée).
    all_dates = sorted(stress["date"].unique())
    peer = stress.groupby("date")["peer_ndmi"].first().reindex(all_dates)
    ts = {"d": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in all_dates],
          "peer": [None if not np.isfinite(v) else round(float(v), 3) for v in peer], "p": {}}
    for pid, g in stress.groupby("parcel"):
        if pid not in parcel_state:
            continue
        g = g.set_index("date").reindex(all_dates)
        ts["p"][str(int(pid))] = [[None if not np.isfinite(v) else round(float(v), 2) for v in g[c]]
                                  for c in ("ndvi", "ndmi")]

    # 8. Cartes
    recent = dates >= dates[-1] - pd.Timedelta(days=20)
    def last_valid(stack):  # dernière valeur valide de chaque pixel sur la période récente
        sub = stack[recent]
        out = np.full(sub.shape[1:], np.nan, dtype="float32")
        for layer in sub:
            out = np.where(np.isfinite(layer), layer, out)
        return out
    ndvi_now = last_valid(ndvi)
    ndmi_now = last_valid(ndmi)
    ref_win = (dates >= dates[-1] - pd.Timedelta(days=75)) & (dates < dates[-1] - pd.Timedelta(days=20))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ndmi_ref = np.nanmedian(ndmi[ref_win], axis=0)
        veg = np.nanmedian(ndvi, axis=0) >= 0.3
    change = np.where(veg, ndmi_now - ndmi_ref, np.nan)
    a, bounds = maps.to_wgs84(ndvi_now, prof)
    maps.save_rgba(maps.colorize(a, 0.0, 0.85, "ndvi"), out_img / "ndvi.webp")
    a, _ = maps.to_wgs84(change, prof)
    maps.save_rgba(maps.colorize(a, -0.15, 0.15, "change"), out_img / "ndmi_change.webp")
    a, _ = maps.to_wgs84(np.where(orchard, 1.0, np.nan), prof, resampling="nearest")
    rgba = np.zeros(a.shape + (4,), np.uint8)
    rgba[np.isfinite(a)] = (255, 255, 255, 120)
    maps.save_rgba(rgba, out_img / "orchards.webp")
    valid_frac = np.isfinite(ndvi).mean(axis=(1, 2))
    best = int(np.argmax(np.where(recent, valid_frac, -1)))
    base_bounds = _basemap(cube["scene_ids"][best], prof, out_img)

    # 9. Synthèse coopérative
    states = list(parcel_state.values())
    total_area = sum(s["area_ha"] for s in states)
    coop = {
        "parcels": len(states), "area_ha": round(total_area, 1),
        "orchard_area_ha": round(float(orchard.sum()) * 0.04, 0),
        "stress_high": sum(s["stress_level"] == "élevé" for s in states),
        "stress_high_area": round(sum(s["area_ha"] for s in states if s["stress_level"] == "élevé"), 1),
        "risk_high": sum(s["risk_7d"] == "élevé" for s in states),
        "water_m3_week": round(sum(s["irrigation"]["m3_total"] for s in states), 0),
        "water_mm_mean": round(float(np.average([s["irrigation"]["gross_mm"] for s in states],
                                                  weights=[s["area_ha"] for s in states])), 1),
    }

    wx_recent = wx.loc[wx.index[-90]:]
    weather_json = {
        "grid_point": list(wx.attrs.get("grid_point", ())) or None,
        "history": {"d": wx_recent.index.strftime("%Y-%m-%d").tolist(),
                    "tmax": wx_recent["tmax"].round(1).tolist(), "tmin": wx_recent["tmin"].round(1).tolist(),
                    "rain": wx_recent["rain"].round(1).tolist(), "et0": wx_recent["et0"].round(2).tolist(),
                    "rh": wx_recent["rh"].round(0).tolist()},
        "forecast": {"d": fc.index.strftime("%Y-%m-%d").tolist(), "tmax": fc["tmax"].round(1).tolist(),
                     "tmin": fc["tmin"].round(1).tolist(), "rain": fc["rain"].round(1).tolist(),
                     "et0": fc["et0"].round(2).tolist(), "rh": fc["rh"].round(0).tolist(),
                     "source": fc["source"].iloc[0]},
    }
    summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "pilot": {"name": PILOT.name, "crop": PILOT.crop, "bbox": PILOT.bbox, "tile": PILOT.mgrs_tile},
        "satellite": {"scenes": len(dates), "first": str(dates[0].date()), "last": str(dates[-1].date()),
                      "basemap_date": str(dates[best].date()), "basemap_scene": cube["scene_ids"][best]},
        "bounds": bounds, "basemap_bounds": base_bounds,
        "coop": coop, "drought": drought, "disease": disease_risk, "model": metrics,
        "weather_source": {"history": "NASA POWER GEOS-IT (AWS Open Data)", "forecast": fc["source"].iloc[0]},
        "vision": model_status(),
    }
    dump = lambda obj, name: (out_data / name).write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")  # noqa: E731
    dump(summary, "summary.json")
    dump({str(k): v for k, v in parcel_state.items()}, "parcels_state.json")
    dump(geo, "parcels.geojson")
    dump(ts, "timeseries.json")
    dump(weather_json, "weather.json")
    dump(load_kb(), "knowledge_base.json")
    # bundle.js : les mêmes données dans un script, pour ouvrir index.html sans serveur.
    bundle = {"summary": summary, "parcels": {str(k): v for k, v in parcel_state.items()}, "geo": geo,
              "timeseries": ts, "weather": weather_json, "kb": load_kb()}
    (out_data / "bundle.js").write_text(
        "window.AGRI=" + json.dumps(bundle, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    (OUTPUT_DIR / "model_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Tableau de bord écrit dans %s", DASHBOARD_DIR)
    return summary
