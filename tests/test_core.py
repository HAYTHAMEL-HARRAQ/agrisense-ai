import numpy as np
import pandas as pd

from agrisense import assistant, disease, indicators, irrigation, parcels, sentinel, weather


def test_crop_coefficient_bounds():
    assert irrigation.crop_coefficient(0.0) == irrigation.CITRUS.kc_soil
    assert abs(irrigation.crop_coefficient(1.0) - irrigation.CITRUS.kcb_max) < 1e-9
    assert irrigation.crop_coefficient(0.3) < irrigation.crop_coefficient(0.6)


def test_effective_rain_ignores_small_showers():
    np.testing.assert_allclose(irrigation.effective_rain([2.0, 10.0]), [0.0, 8.0])


def test_weekly_plan_volume_consistency():
    idx = pd.date_range("2026-07-01", periods=7, freq="D")
    fc = pd.DataFrame({"et0": [7.0] * 7, "rain": [0.0] * 7}, index=idx)
    plan = irrigation.weekly_plan(0.6, "faible", fc, area_ha=2.0)
    assert plan["m3_per_ha"] == round(plan["gross_mm"] * 10)
    assert abs(plan["m3_total"] - plan["gross_mm"] * 10 * 2.0) < 1.0
    assert abs(sum(t["mm"] for t in plan["schedule"]) - plan["gross_mm"]) < 0.2


def test_et0_hargreaves_summer_souss_plausible():
    et0 = weather.et0_hargreaves([38.0], [22.0], 30.5, [196])[0]
    assert 6.0 < et0 < 9.0


def test_boa_offset_detection():
    assert sentinel.detect_boa_offset(np.full(1000, 400.0)) == 0.0
    assert sentinel.detect_boa_offset(np.full(1000, 1400.0)) == 1000.0


def test_orchard_mask_keeps_evergreen_pixels():
    rng = np.random.default_rng(0)
    t, h, w = 40, 30, 30
    ndvi = np.full((t, h, w), 0.15, dtype="float32")  # sol nu
    ndvi[:, 5:20, 5:20] = 0.65 + 0.03 * rng.standard_normal((t, 15, 15))  # verger
    season = 0.15 + 0.6 * (np.sin(np.linspace(0, 2 * np.pi, t)) > 0)
    ndvi[:, 22:28, 22:28] = season[:, None, None]  # culture annuelle
    m = parcels.orchard_mask(ndvi)
    assert m[10, 10] and not m[25, 25] and not m[0, 0]
    labels = parcels.split_parcels(m, block_px=10, min_px=20)
    assert labels.max() >= 1


def test_stress_index_ranks_driest_parcel_highest():
    d = pd.Timestamp("2026-07-01")
    df = pd.DataFrame({"date": [d] * 3, "parcel": [1, 2, 3], "ndmi": [0.30, 0.20, 0.05]})
    out = indicators.stress_index(df).set_index("parcel")
    assert out.loc[3, "stress"] > out.loc[1, "stress"]


def test_disease_rules_respond_to_humidity():
    idx = pd.date_range("2026-03-01", periods=10, freq="D")
    wet = pd.DataFrame({"tmean": 22.0, "tmax": 27.0, "rh": 95.0, "rain": 0.0}, index=idx)
    dry = wet.assign(rh=30.0)
    assert disease.risk_7d(wet[:3], wet[3:])["alternariose"]["score"] > disease.risk_7d(dry[:3], dry[3:])["alternariose"]["score"]


def test_assistant_french_and_darija():
    assert assistant.answer("Combien arroser mes agrumes ?")["fiche"] == "irrigation"
    r = assistant.answer("شحال نسقي الليمون؟")
    assert r["fiche"] == "irrigation" and r["lang"] == "darija"
    assert assistant.answer("bonjour")["fiche"] is None
