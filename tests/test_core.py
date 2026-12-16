"""Pruebas unitarias del núcleo (sin red ni Streamlit). Ejecutar:  pytest -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from riesgo.convective import (Z_GRID, convective_indices, ensure_columns, helicity_and_shear,
                               stp_fixed_layer, wind_profiles)
from riesgo.geo import canon_prov, haversine, in_argentina
from riesgo.hail_calibration import (calibrate_hail, gsod_to_labels, parse_reports,
                                     reports_to_labels)
from riesgo.metrics import best_threshold, contingency, reliability_table, score_probs
from riesgo.seismic import (b_value, decluster_gk, fit_gutenberg_richter, pois_cdf, probability_table,
                            rj_aftershock_prob, seismic_dataset)


from datetime import timedelta



# ----------------------------------------------------------------- geo
def test_haversine_mendoza_sanjuan():
    d = haversine(-32.89, -68.83, -31.54, -68.52)
    assert 145 < float(d) < 160


@pytest.mark.parametrize("label,exp", [("SAN JUAN(LIM.CON MENDOZA)", "SAN JUAN"), ("SGO.DEL ESTERO", "SANTIAGO DEL ESTERO"),
                                       ("RIOJA", "LA RIOJA"), ("TFAIAS.", "TIERRA DEL FUEGO"), ("CHILE", None),
                                       ("OCEANO PACIFICO", None), ("MMENDOZA", "MENDOZA"), ("SAN JUA", "SAN JUAN"),
                                       ("Buenos Aires F.D.", "BUENOS AIRES")])
def test_canon_prov(label, exp):
    assert canon_prov(label) == exp


def test_in_argentina():
    assert in_argentina(-32.9, -68.8) and not in_argentina(-12.0, -77.0)


# ----------------------------------------------------------------- convectivo
def _frame(n=3, ps=930.0, lvl_speed=20.0):
    from riesgo.config import HOURLY, LEVELS
    df = pd.DataFrame(index=pd.date_range("2026-01-01", periods=n, freq="h"))
    for c in HOURLY:
        df[c] = np.nan
    df["surface_pressure"], df["temperature_2m"], df["dew_point_2m"] = ps, 30.0, 12.0
    df["wind_speed_10m"], df["wind_direction_10m"] = 3.0, 90.0
    for lv in LEVELS:
        df[f"wind_speed_{lv}hPa"], df[f"wind_direction_{lv}hPa"] = lvl_speed, 270.0
    df["cape"], df["convective_inhibition"] = 2000.0, -20.0
    df["precipitation"], df["freezing_level_height"], df["lifted_index"] = 1.0, 3500.0, -4.0
    df["wind_gusts_10m"] = 15.0
    return df


def test_srh_sign_hemispheres():
    th = np.deg2rad(np.linspace(0, 150, len(Z_GRID)))
    spd = np.linspace(5, 25, len(Z_GRID))
    U, V = (spd * np.cos(th))[None], (spd * np.sin(th))[None]
    assert helicity_and_shear(U, -V, 1.0)[2][0] > 0      # hodógrafo horario, HN
    assert helicity_and_shear(U, V, 1.0)[2][0] < 0
    assert helicity_and_shear(U, V, -1.0)[2][0] > 0      # espejo en HS


def test_wind_profile_excludes_underground_levels():
    df = _frame(ps=930.0)                                  # 1000 y 925 hPa bajo tierra
    U, V, ok = wind_profiles(df)
    assert ok.all()
    u0 = -3.0 * np.sin(np.deg2rad(90.0))
    assert math.isclose(U[0, 0], u0, abs_tol=1e-6)         # z=0 usa el viento a 10 m
    assert not np.isnan(U).any()


def test_stp_zero_without_energy_or_rotation():
    assert stp_fixed_layer(0, 500, 200, 25, 10) == 0
    assert stp_fixed_layer(2000, 500, -50, 25, 10) == 0
    assert stp_fixed_layer(2000, 500, 200, 10, 10) == 0     # cizalla < 12,5 m/s
    assert stp_fixed_layer(2000, 500, 200, 25, 10) > 1


def test_convective_indices_monotonic_in_cape():
    lo, hi = _frame(), _frame()
    lo["cape"], hi["cape"] = 200.0, 2500.0
    d_lo, _ = convective_indices(lo, -32.9)
    d_hi, _ = convective_indices(hi, -32.9)
    assert (d_hi["sev"] >= d_lo["sev"]).all() and (d_hi["hail"] >= d_lo["hail"]).all()


def test_missing_profile_does_not_crash():
    df = ensure_columns(pd.DataFrame(index=pd.date_range("2026-01-01", periods=4, freq="h")))
    d, has = convective_indices(df, -32.9)
    assert not has and d["shear06"].eq(0).all()


# ----------------------------------------------------------------- sismología
def _gr_catalog(n=6000, b=1.0, mc=3.0, seed=0, years=15):
    rng = np.random.default_rng(seed)
    mag = np.round(mc - 0.05 + rng.exponential(1 / (b * math.log(10)), n), 1)
    mag = mag[mag >= mc]
    t = pd.Timestamp("2011-01-01", tz="UTC") + pd.to_timedelta(rng.uniform(0, years * 365.25, len(mag)), "D")
    return pd.DataFrame({"time": t, "lat": -32.9 + rng.normal(0, .5, len(mag)),
                         "lon": -68.8 + rng.normal(0, .5, len(mag)), "mag": mag,
                         "depth": rng.uniform(0, 200, len(mag))}).sort_values("time").reset_index(drop=True)


def test_b_value_recovers_truth():
    q = _gr_catalog()
    assert abs(b_value(q["mag"].values, 3.0) - 1.0) < 0.1


def test_decluster_removes_aftershocks():
    t = np.array([0.0, 1.0, 2.0, 900.0])   # ventana GK de M6,0 ≈ 500 días
    lat, lon = np.zeros(4), np.zeros(4)
    mag = np.array([6.0, 4.0, 4.1, 4.5])
    keep = decluster_gk(t, lat, lon, mag)
    assert keep.tolist() == [True, False, False, True]


def test_rj_and_poisson_sanity():
    assert rj_aftershock_prob(6.5, 5.0, 1, 8) > rj_aftershock_prob(6.5, 6.0, 1, 8)
    assert math.isclose(sum(math.exp(-2) * 2 ** k / math.factorial(k) for k in range(30)), pois_cdf(29, 2), rel_tol=1e-9)


def test_gr_pipeline_and_table():
    q = _gr_catalog()
    s = fit_gutenberg_richter(q, q["time"].min(), q["time"].max(), declus=False, fit_opt=3.0)
    assert s and abs(s["b"] - 1.0) < 0.1
    tab = probability_table(s, q["mag"].max(), mags=(5.0,))
    assert len(tab) == 1 and "1 año" in tab.columns


# def test_seismic_dataset_has_no_leakage():
#     q = _gr_catalog(n=3000)
#     t0, t1 = q["time"].min(), q["time"].max()
#     X1, y1 = seismic_dataset(q, t0, t1, 4.5, 7)
#     #cut = q["time"].min() + pd.Timedelta(days=3000)
#     cut = q["time"].min() + pd.DateOffset(days=3000)
#     q2 = q.copy()
#     q2.loc[q2["time"] > cut, "mag"] += 1.5                  # alterar solo el futuro
#     X2, _ = seismic_dataset(q2, t0, t1, 4.5, 7)
#     past = X1.index <= (cut.normalize() - pd.Timedelta(days=1))
#     assert np.allclose(X1[past].drop(columns=["ptr", "logit_tr"]).values,
#                        X2[past].drop(columns=["ptr", "logit_tr"]).values, equal_nan=True)


def test_seismic_dataset_has_no_leakage():
    q = _gr_catalog(n=3000)
    t0, t1 = q["time"].min(), q["time"].max()
    X1, y1 = seismic_dataset(q, t0, t1, 4.5, 7)
    cut = q["time"].min() + timedelta(days=3000)
    q2 = q.copy()
    q2.loc[q2["time"] > cut, "mag"] += 1.5                  # alterar solo el futuro
    X2, _ = seismic_dataset(q2, t0, t1, 4.5, 7)
    past = X1.index <= (cut.normalize() - timedelta(days=1))
    assert np.allclose(X1[past].drop(columns=["ptr", "logit_tr"]).values,
                       X2[past].drop(columns=["ptr", "logit_tr"]).values, equal_nan=True)


# ----------------------------------------------------------------- métricas y granizo
def test_scores_and_contingency():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.8, 0.7, 0.3, 0.9])
    b0 = np.mean((y - y.mean()) ** 2)
    b, bss, auc = score_probs(y, p, b0)
    assert bss > 0.5 and auc == 1.0
    c = contingency(y, p, 0.5)
    assert c["POD (detección)"] == 1.0 and c["FAR (falsas alarmas)"] == 0.0
    assert 0.3 < best_threshold(y, p) <= 0.9
    assert len(reliability_table(y, p, bins=3)) >= 2


def test_parse_reports_and_labels():
    df = pd.DataFrame({"Fecha": ["03/01/2023", "15/02/2023", "xx"], "Latitud": [-32.9, -33.0, -32.9],
                       "Longitud": [-68.8, -68.7, -68.8], "Fenómeno": ["Granizo", "Viento", "Granizo"]})
    rep, warns = parse_reports(df)
    assert len(rep) == 2 and warns and rep["date"].iloc[0] == pd.Timestamp("2023-01-03")
    days = pd.date_range("2022-12-01", "2023-03-31")
    y = reports_to_labels(rep, -32.9, -68.8, 50, days, types=["granizo"])
    assert y.loc["2023-01-03"] == 1 and y.loc["2023-02-15"] == 0 and np.isnan(y.loc["2022-12-15"])
    with pytest.raises(ValueError):
        parse_reports(pd.DataFrame({"a": [1]}))


def test_gsod_labels_use_only_observed_days():
    g = pd.DataFrame({"date": pd.to_datetime(["2023-01-01", "2023-01-02"]), "station": "x", "name": "x",
                      "lat": -32.8, "lon": -68.8, "hail": [True, False], "thunder": [True, True]})
    days = pd.date_range("2023-01-01", "2023-01-04")
    y = gsod_to_labels(g, "hail", -32.9, -68.8, 100, days)
    assert y.iloc[0] == 1 and y.iloc[1] == 0 and y.iloc[2:].isna().all()


def test_calibrate_hail_detects_signal_and_noise():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2022-01-01", periods=1200)
    cape = rng.gamma(2, 400, len(idx))
    feats = pd.DataFrame({"cape_max": cape, "shear06": rng.uniform(0, 30, len(idx))}, index=idx)
    heur = pd.Series(np.clip(cape / 3000, 0, 1), index=idx)
    p = 1 / (1 + np.exp(-(cape - 1800) / 250))
    y_sig = pd.Series((rng.random(len(idx)) < p).astype(float), index=idx)
    y_noise = pd.Series((rng.random(len(idx)) < 0.1).astype(float), index=idx)
    r1 = calibrate_hail(feats, heur, y_sig, fc_feats=feats.tail(5), fc_heur=heur.tail(5))
    r2 = calibrate_hail(feats, heur, y_noise)
    assert r1["ok"] and r1["skill"] > 0.1 and len(r1["forecast"]) == 5
    assert (not r2["ok"]) or r2["skill"] < 0.05
