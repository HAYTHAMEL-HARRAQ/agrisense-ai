"""Modèle d'alerte précoce : quelles parcelles vont décrocher en eau ?

Question : d'ici la prochaine image (3 à 20 jours), le NDMI de la parcelle va-t-il
baisser d'au moins 0,03 *par rapport aux vergers voisins* ? Raisonner en écart aux
voisins retire les variations communes à toute la zone (soleil d'hiver, brume, pluie)
et isole ce qui est propre à la parcelle : un arrosage insuffisant, une panne de réseau.
On apprend sur l'historique réel des parcelles (paires d'images successives) et on valide
sur une période postérieure à l'entraînement, pour ne pas tricher avec le temps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

DROP = -0.03  # baisse de l'écart de NDMI aux voisins considérée comme un décrochage

FEATURES = [
    "ndvi", "ndmi", "ndmi_rel", "ndvi_rel", "trend", "gap_days",
    "rain_15", "rain_30", "et0_15", "tmax_7", "rh_7", "soil_root",
    "h_et0", "h_rain", "h_tmax", "doy_sin", "doy_cos",
    "rel_mean60", "rel_std60", "dev60", "ndvi_rel_mean60",
]

FEATURE_LABELS = {
    "ndvi": "NDVI actuel", "ndmi": "NDMI actuel", "ndmi_rel": "NDMI vs voisins",
    "ndvi_rel": "NDVI vs voisins", "trend": "tendance NDMI 15 j", "gap_days": "horizon (jours)",
    "rain_15": "pluie 15 j passés", "rain_30": "pluie 30 j passés", "et0_15": "ET0 15 j passés",
    "tmax_7": "Tmax 7 j passés", "rh_7": "humidité 7 j passés", "soil_root": "humidité sol (NASA)",
    "h_et0": "ET0 sur l'horizon", "h_rain": "pluie sur l'horizon", "h_tmax": "Tmax sur l'horizon",
    "doy_sin": "saison (sin)", "doy_cos": "saison (cos)",
    "rel_mean60": "écart moyen aux voisins (60 j)", "rel_std60": "instabilité de l'écart (60 j)",
    "dev60": "écart du jour vs sa moyenne 60 j", "ndvi_rel_mean60": "vigueur moyenne vs voisins (60 j)",
}


def add_history_features(stress: pd.DataFrame) -> pd.DataFrame:
    """Statistiques glissantes sur 60 jours de l'écart de la parcelle à ses voisins."""
    df = stress.sort_values(["parcel", "date"]).reset_index(drop=True)
    g = df.set_index("date").groupby("parcel")
    df["rel_mean60"] = g["ndmi_rel"].transform(lambda x: x.rolling("60D", min_periods=2).mean()).to_numpy()
    df["rel_std60"] = g["ndmi_rel"].transform(lambda x: x.rolling("60D", min_periods=3).std()).to_numpy()
    df["ndvi_rel_mean60"] = g["ndvi_rel"].transform(lambda x: x.rolling("60D", min_periods=2).mean()).to_numpy()
    df["dev60"] = df["ndmi_rel"] - df["rel_mean60"]
    return df


def _weather_features(weather: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp) -> dict:
    w = weather
    past = lambda n: w.loc[t0 - pd.Timedelta(days=n - 1): t0]  # noqa: E731
    hz = w.loc[t0 + pd.Timedelta(days=1): t1]
    return {
        "rain_15": past(15)["rain"].sum(), "rain_30": past(30)["rain"].sum(),
        "et0_15": past(15)["et0"].sum(), "tmax_7": past(7)["tmax"].mean(), "rh_7": past(7)["rh"].mean(),
        "soil_root": w["soil_root"].asof(t0) if "soil_root" in w else np.nan,
        "h_et0": hz["et0"].sum(), "h_rain": hz["rain"].sum(), "h_tmax": hz["tmax"].mean(),
    }


def build_dataset(stress: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    rows = []
    wcache: dict = {}
    for pid, g in stress.groupby("parcel"):
        g = g.sort_values("date").reset_index(drop=True)
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            gap = (b["date"] - a["date"]).days
            if not 3 <= gap <= 20:
                continue
            key = (a["date"], b["date"])
            if key not in wcache:
                wcache[key] = _weather_features(weather, *key)
            doy = a["date"].dayofyear
            rows.append({
                "parcel": pid, "date": a["date"], "target_date": b["date"],
                "ndvi": a["ndvi"], "ndmi": a["ndmi"], "ndmi_rel": a["ndmi_rel"], "ndvi_rel": a["ndvi_rel"],
                "trend": a["trend"], "gap_days": gap, **wcache[key],
                "doy_sin": np.sin(2 * np.pi * doy / 365), "doy_cos": np.cos(2 * np.pi * doy / 365),
                **{k: a[k] for k in ("rel_mean60", "rel_std60", "dev60", "ndvi_rel_mean60")},
                "delta_rel": b["ndmi_rel"] - a["ndmi_rel"],
            })
    df = pd.DataFrame(rows)
    df["drop"] = (df["delta_rel"] <= DROP).astype(int)
    return df


def _models():
    kw = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
    return HistGradientBoostingRegressor(**kw), HistGradientBoostingClassifier(**kw)


def train_and_evaluate(ds: pd.DataFrame, split_date: str) -> dict:
    split = pd.Timestamp(split_date)
    train, test = ds[ds["target_date"] < split], ds[ds["date"] >= split]
    reg, clf = _models()
    reg.fit(train[FEATURES], train["delta_rel"])
    clf.fit(train[FEATURES], train["drop"])
    pred = reg.predict(test[FEATURES])
    proba = clf.predict_proba(test[FEATURES])[:, 1]
    y = test["drop"].to_numpy()
    # Lift : part de vrais décrochages parmi les 10 % de parcelles jugées les plus à risque.
    top = proba >= np.quantile(proba, 0.9)
    imp = permutation_importance(clf, test[FEATURES], y, scoring="roc_auc", n_repeats=5, random_state=0)
    importances = sorted(
        ({"feature": f, "label": FEATURE_LABELS[f], "importance": round(float(m), 4)}
         for f, m in zip(FEATURES, imp.importances_mean)), key=lambda d: -d["importance"])
    metrics = {
        "split_date": split_date,
        "n_train": int(len(train)), "n_test": int(len(test)),
        "train_period": [str(train["date"].min().date()), str(train["target_date"].max().date())],
        "test_period": [str(test["date"].min().date()), str(test["target_date"].max().date())],
        "drop_threshold": DROP, "drop_rate_test": round(float(y.mean()), 3),
        "auc_model": round(float(roc_auc_score(y, proba)), 3),
        # Référence : « une parcelle au-dessus de sa moyenne récente va y revenir ».
        "auc_baseline": round(float(roc_auc_score(y, test["dev60"].fillna(0))), 3),
        "precision_top10": round(float(y[top].mean()), 3),
        "lift_top10": round(float(y[top].mean() / max(y.mean(), 1e-9)), 1),
        "mae_model": round(float(mean_absolute_error(test["delta_rel"], pred)), 4),
        "mae_persistence": round(float(mean_absolute_error(test["delta_rel"], np.zeros(len(test)))), 4),
        "r2_model": round(float(r2_score(test["delta_rel"], pred)), 3),
        "importances": importances,
    }
    # Modèles finaux ré-entraînés sur tout l'historique pour la prévision du jour.
    reg_all, clf_all = _models()
    reg_all.fit(ds[FEATURES], ds["delta_rel"])
    clf_all.fit(ds[FEATURES], ds["drop"])
    return {"metrics": metrics, "reg": reg_all, "clf": clf_all}


def forecast_features(latest: pd.DataFrame, weather_all: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    """Variables explicatives pour la prévision à ``horizon`` jours depuis la dernière image."""
    rows = []
    for _, a in latest.iterrows():
        t0 = a["date"]
        t1 = t0 + pd.Timedelta(days=horizon)
        doy = t0.dayofyear
        rows.append({
            "parcel": a["parcel"], "ndvi": a["ndvi"], "ndmi": a["ndmi"], "ndmi_rel": a["ndmi_rel"],
            "ndvi_rel": a["ndvi_rel"], "trend": a["trend"], "gap_days": horizon,
            **_weather_features(weather_all, t0, t1),
            "doy_sin": np.sin(2 * np.pi * doy / 365), "doy_cos": np.cos(2 * np.pi * doy / 365),
            **{k: a[k] for k in ("rel_mean60", "rel_std60", "dev60", "ndvi_rel_mean60")},
        })
    return pd.DataFrame(rows)
