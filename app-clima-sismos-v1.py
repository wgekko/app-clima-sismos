"""
Riesgo de tormentas severas, granizo, tornados y sismos —  ARGENTINA (v1)

Instalar:  pip install streamlit requests numpy pandas altair scikit-learn
Ejecutar:  streamlit run riesgo_clima_sismos_app.py

Fuentes abiertas (sin API key):
  - Open-Meteo: geocodificación, pronóstico y archivo histórico (CC BY 4.0, uso no comercial)
  - INPRES vía GitHub (Sismos-Argentina/inpres-sismos): catálogo sísmico argentino 2011-hoy
  - USGS FDSN: catálogo de largo plazo (opcional)
  - Sismosfera (Guillermo-Andreae/sismosfera-open-seismic-data): terremotos históricos verificados
Herramienta educativa. NO reemplaza alertas oficiales (SMN, INPRES, Defensa Civil).
"""
import io
import json
import math
import re
import unicodedata
import warnings
from datetime import datetime, timedelta, timezone

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

warnings.filterwarnings("ignore", category=DeprecationWarning)

st.set_page_config(page_title="Riesgo clima y sismos · Argentina", layout="wide", page_icon=":material/cloud_upload:")
UA = {"User-Agent": "riesgo-clima-sismos-argentina"}

INPRES_URLS = [
    "https://raw.githubusercontent.com/Sismos-Argentina/inpres-sismos/main/data/sismos.csv",
    "https://raw.githubusercontent.com/LuisOVaras/inpres-sismos/main/data/sismos.csv",
]
HIST_URL = ("https://raw.githubusercontent.com/Guillermo-Andreae/sismosfera-open-seismic-data/"
            "main/data/terremotos-historicos-verificados.json")


# =====================================================================
# Utilidades de gráficos (con títulos de ejes)
# =====================================================================
def line_chart(df, ytitle, xtitle, rules=None, height=280, xtype="T"):
    d = df.copy()
    d.index.name = "x"
    d = d.reset_index().melt("x", var_name="Serie", value_name="y")
    base = alt.Chart(d).encode(
        x=alt.X(f"x:{xtype}", title=xtitle),
        y=alt.Y("y:Q", title=ytitle),
        color=alt.Color("Serie:N", title=None, legend=alt.Legend(orient="bottom")),
        tooltip=["x", "Serie", alt.Tooltip("y:Q", format=".2f")])
    ch = base.mark_line()
    if rules:
        r = pd.DataFrame(rules, columns=["y", "label"])
        ch = (alt.Chart(r).mark_rule(strokeDash=[4, 4], opacity=0.6).encode(y="y:Q")
              + alt.Chart(r).mark_text(align="left", dx=4, dy=-5, fontSize=11, opacity=0.8)
              .encode(y="y:Q", text="label:N", x=alt.value(2)) + ch)
    return ch.properties(height=height).interactive()


def bar_chart(s, ytitle, xtitle, height=260, xtype="O"):
    d = s.rename("y").rename_axis("x").reset_index()
    return (alt.Chart(d).mark_bar().encode(
        x=alt.X(f"x:{xtype}", title=xtitle, sort=None), y=alt.Y("y:Q", title=ytitle),
        tooltip=["x", "y"]).properties(height=height))


# =====================================================================
# Descarga de datos
# =====================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def geocode(q):
    r = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                     params={"name": q, "count": 20, "language": "es", "format": "json",
                             "countryCode": "AR"}, timeout=20, headers=UA)
    r.raise_for_status()
    return [p for p in r.json().get("results", []) if p.get("country_code", "AR") == "AR"]


HOURLY = ["temperature_2m", "dew_point_2m", "precipitation", "wind_gusts_10m",
          "wind_speed_10m", "wind_direction_10m", "cape", "convective_inhibition",
          "lifted_index", "freezing_level_height",
          "wind_speed_925hPa", "wind_direction_925hPa",
          "wind_speed_500hPa", "wind_direction_500hPa"]


def _hourly_df(js):
    df = pd.DataFrame(js["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


@st.cache_data(ttl=1800, show_spinner="Descargando pronóstico...")
def get_forecast(lat, lon, days):
    r = requests.get("https://api.open-meteo.com/v1/forecast",
                     params={"latitude": lat, "longitude": lon, "hourly": ",".join(HOURLY),
                             "forecast_days": days, "timezone": "auto", "wind_speed_unit": "ms"},
                     timeout=30, headers=UA)
    if r.status_code != 200:
        raise RuntimeError(f"Open-Meteo respondió {r.status_code}: {r.text[:200]}")
    return _hourly_df(r.json())


@st.cache_data(ttl=86400, show_spinner="Descargando histórico 2022 → hoy (puede tardar)...")
def get_hist_weather(lat, lon):
    end = (datetime.now(timezone.utc) - timedelta(days=6)).strftime("%Y-%m-%d")
    common = {"latitude": lat, "longitude": lon, "start_date": "2022-01-01", "end_date": end,
              "timezone": "auto", "wind_speed_unit": "ms"}
    h = requests.get("https://historical-forecast-api.open-meteo.com/v1/forecast",
                     params={**common, "hourly": ",".join(HOURLY)}, timeout=180, headers=UA)
    a = requests.get("https://archive-api.open-meteo.com/v1/archive",
                     params={**common, "daily": "precipitation_sum,wind_gusts_10m_max"},
                     timeout=120, headers=UA)
    for r in (h, a):
        if r.status_code != 200:
            raise RuntimeError(f"Open-Meteo histórico respondió {r.status_code}: {r.text[:200]}")
    obs = pd.DataFrame(a.json()["daily"])
    obs["time"] = pd.to_datetime(obs["time"])
    return _hourly_df(h.json()), obs.set_index("time")


@st.cache_data(ttl=6 * 3600, show_spinner="Descargando catálogo INPRES...")
def load_inpres():
    last = None
    for u in INPRES_URLS:
        try:
            r = requests.get(u, timeout=90, headers=UA)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.content.decode("utf-8", errors="replace")))
            break
        except Exception as e:  # noqa
            last = e
    else:
        raise RuntimeError(f"No se pudo descargar el catálogo INPRES: {last}")
    df.columns = [c.strip().lower() for c in df.columns]
    df["time"] = pd.to_datetime(df["fecha"].astype(str) + " " + df["hora"].astype(str),
                                format="%d/%m/%Y %H:%M:%S", errors="coerce", utc=True)
    df["depth"] = df["profundidad"].astype(str).str.extract(r"(-?\d+\.?\d*)")[0].astype(float)
    df = df.rename(columns={"latitud": "lat", "longitud": "lon", "magnitud": "mag"})
    df = df.dropna(subset=["time", "lat", "lon", "mag"])
    df["prov"] = df["provincia"].map(canon_prov)
    df["place"] = df["provincia"].astype(str)
    return df[["time", "lat", "lon", "depth", "mag", "prov", "place", "sentido"]] \
        .sort_values("time").reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner="Descargando catálogo USGS...")
def load_usgs(lat, lon, radius_km, years, min_mag):
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=365.25 * years)
    r = requests.get("https://earthquake.usgs.gov/fdsnws/event/1/query",
                     params={"format": "geojson", "latitude": lat, "longitude": lon,
                             "maxradiuskm": radius_km, "minmagnitude": min_mag,
                             "starttime": start.strftime("%Y-%m-%d"),
                             "endtime": end.strftime("%Y-%m-%d"), "eventtype": "earthquake",
                             "orderby": "time", "limit": 20000}, timeout=60, headers=UA)
    if r.status_code != 200:
        raise RuntimeError(f"USGS respondió {r.status_code}: {r.text[:200]}")
    rows = [{"time": pd.to_datetime(f["properties"]["time"], unit="ms", utc=True),
             "mag": f["properties"]["mag"], "place": f["properties"]["place"],
             "lon": f["geometry"]["coordinates"][0], "lat": f["geometry"]["coordinates"][1],
             "depth": f["geometry"]["coordinates"][2], "prov": None, "sentido": None}
            for f in r.json()["features"] if f["properties"]["mag"] is not None]
    return pd.DataFrame(rows)


@st.cache_data(ttl=86400, show_spinner=False)
def load_historic():
    r = requests.get(HIST_URL, timeout=30, headers=UA)
    r.raise_for_status()
    return pd.DataFrame(json.loads(r.text))


# =====================================================================
# Provincias argentinas (normalización de etiquetas del INPRES)
# =====================================================================
PROVS = ["BUENOS AIRES", "CATAMARCA", "CHACO", "CHUBUT", "CORDOBA", "CORRIENTES", "ENTRE RIOS",
         "FORMOSA", "JUJUY", "LA PAMPA", "LA RIOJA", "MENDOZA", "MISIONES", "NEUQUEN", "RIO NEGRO",
         "SALTA", "SAN JUAN", "SAN LUIS", "SANTA CRUZ", "SANTA FE", "SANTIAGO DEL ESTERO",
         "TIERRA DEL FUEGO", "TUCUMAN"]


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z ]+", " ", s).upper()
    return re.sub(r"\s+", " ", s).strip()


def canon_prov(label):
    """Primera provincia argentina nombrada en la etiqueta (None si es otro país/océano)."""
    s = _norm(label)
    if not s:
        return None
    if "TFAIAS" in s or "TIFAIAS" in s:
        return "TIERRA DEL FUEGO"
    hits = []
    for p in PROVS:
        i = s.find(p)
        if i >= 0:
            hits.append((i, p))
    if s.startswith("SAN JUA") and not hits:
        hits.append((0, "SAN JUAN"))
    if "SGO DEL ESTERO" in s:
        hits.append((s.find("SGO"), "SANTIAGO DEL ESTERO"))
    if "RIOJA" in s and not any(p == "LA RIOJA" for _, p in hits):
        hits.append((s.find("RIOJA"), "LA RIOJA"))
    return min(hits)[1] if hits else None


# =====================================================================
# Modelo convectivo (heurístico por ingredientes)
# =====================================================================
def wind_uv(speed, direction):
    th = np.deg2rad(direction)
    return -speed * np.sin(th), -speed * np.cos(th)


def convective_indices(df):
    d = df.copy()
    u0, v0 = wind_uv(d["wind_speed_10m"], d["wind_direction_10m"])
    u1, v1 = wind_uv(d["wind_speed_925hPa"], d["wind_direction_925hPa"])
    u6, v6 = wind_uv(d["wind_speed_500hPa"], d["wind_direction_500hPa"])
    d["shear06"] = np.hypot(u6 - u0, v6 - v0)
    d["shear01"] = np.hypot(u1 - u0, v1 - v0)
    has_shear = d["shear06"].notna().mean() > 0.5
    d["shear06"] = d["shear06"].fillna(0)
    d["shear01"] = d["shear01"].fillna(0)
    for c in ["cape", "convective_inhibition", "precipitation", "wind_gusts_10m"]:
        d[c] = d[c].fillna(0)
    d["freezing_level_height"] = d["freezing_level_height"].fillna(4000)
    d["lifted_index"] = d["lifted_index"].fillna(0)
    cin = d["convective_inhibition"].abs()
    cap_f = np.exp(-np.maximum(cin - 25, 0) / 100)
    trig = np.where(d["precipitation"] > 0.1, 1.0, 0.6)
    d["lcl"] = 125 * (d["temperature_2m"] - d["dew_point_2m"]).clip(lower=0)
    inst = np.clip(d["cape"] / 2500, 0, 1)
    d["sev"] = inst * (0.35 + 0.65 * np.clip(d["shear06"] / 25, 0, 1)) * cap_f * trig
    d["hail"] = (np.clip(d["cape"] / 2000, 0, 1) * np.clip(d["shear06"] / 20, 0, 1)
                 * np.clip((5200 - d["freezing_level_height"]) / 2500, 0.2, 1) * cap_f * trig)
    d["tor"] = (np.clip(d["cape"] / 1500, 0, 1) * np.clip(d["shear06"] / 20, 0, 1)
                * np.clip((2000 - d["lcl"]) / 1000, 0, 1) * np.clip(d["shear01"] / 10, 0, 1)
                * cap_f * trig)
    return d, has_shear


def daily_summary(h):
    g = h.groupby(h.index.date)
    d = pd.DataFrame({"cape": g["cape"].max(), "shear06": g["shear06"].max(),
                      "gust": g["wind_gusts_10m"].max() * 3.6,
                      "rain": g["precipitation"].sum(), "rain_h": g["precipitation"].max(),
                      "sev": g["sev"].max(), "hail": g["hail"].max(), "tor": g["tor"].max()})
    d["rain_i"] = np.maximum(np.clip(d["rain"] / 80, 0, 1), np.clip(d["rain_h"] / 30, 0, 1))
    d["wind_i"] = np.clip((d["gust"] - 40) / 80, 0, 1)
    return d


TH = {"sev": (0.15, 0.35, 0.6), "hail": (0.10, 0.25, 0.5), "tor": (0.03, 0.10, 0.25),
      "rain_i": (0.2, 0.4, 0.65), "wind_i": (0.15, 0.4, 0.7)}
LABELS = ["🟢 Bajo", "🟡 Moderado", "🟠 Alto", "🔴 Muy alto"]
NAMES = {"sev": "Tormenta severa", "hail": "Granizo", "tor": "Tornado",
         "rain_i": "Lluvia intensa", "wind_i": "Viento fuerte"}


def cat(x, key):
    return LABELS[sum(x >= t for t in TH[key])]


# ---------------- ML meteorológico (calibración local con histórico) ----------------
def ml_daily_features(h):
    g = h.groupby(h.index.date)
    f = pd.DataFrame({
        "cape_max": g["cape"].max(), "cin_max": g["convective_inhibition"].apply(lambda s: s.abs().max()),
        "li_min": g["lifted_index"].min(), "shear06": g["shear06"].max(), "shear01": g["shear01"].max(),
        "lcl_min": g["lcl"].min(), "fl_mean": g["freezing_level_height"].mean(),
        "prec_sum": g["precipitation"].sum(), "prec_max": g["precipitation"].max(),
        "gust_max": g["wind_gusts_10m"].max(), "t_max": g["temperature_2m"].max(),
        "td_max": g["dew_point_2m"].max()})
    doy = pd.to_datetime(f.index).dayofyear.values
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f.index = pd.to_datetime(f.index)
    return f.fillna(0)


def make_clf(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                          l2_regularization=1.0, random_state=0)


def score_probs(y, p, base_brier):
    from sklearn.metrics import brier_score_loss, roc_auc_score
    p = np.clip(p, 1e-4, 1 - 1e-4)
    b = brier_score_loss(y, p)
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return b, 1 - b / base_brier, auc


def weather_ml(lat, lon, fc_feats):
    hist_h, obs = get_hist_weather(lat, lon)
    hh, ok = convective_indices(hist_h)
    X = ml_daily_features(hh)
    if not ok:
        X = X.drop(columns=["shear06", "shear01"])
    X, obs = X.align(obs, join="inner", axis=0)[0], obs
    j = X.join(obs, how="inner").dropna()
    thr_r = max(float(np.percentile(j["precipitation_sum"], 95)), 5.0)
    thr_w = float(np.percentile(j["wind_gusts_10m_max"], 95))
    targets = {"Lluvia extrema": (j["precipitation_sum"] >= thr_r).astype(int).values,
               "Viento extremo": (j["wind_gusts_10m_max"] >= thr_w).astype(int).values}
    feats = [c for c in X.columns]
    cut = int(len(j) * 0.7)
    out, probs = [], {}
    for nm, y in targets.items():
        ytr, yte = y[:cut - 1], y[cut:]
        if ytr.sum() < 8 or yte.sum() < 5:
            out.append({"Objetivo": nm, "Modelo": "datos insuficientes", "Positivos test": int(yte.sum())})
            continue
        base = ytr.mean()
        b0 = np.mean((yte - base) ** 2)
        best = ("Climatología", -1e9, None, 0.0, np.nan)
        for kind, label in [("logit", "Logística"), ("hgb", "Gradient Boosting")]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = make_clf(kind).fit(j[feats].iloc[:cut - 1], ytr)
                p = m.predict_proba(j[feats].iloc[cut:])[:, 1]
            b, bss, auc = score_probs(yte, p, b0)
            out.append({"Objetivo": nm, "Modelo": label, "Brier": round(b, 4),
                        "BSS vs climatología": round(bss, 3), "AUC": round(auc, 3),
                        "Positivos test": int(yte.sum())})
            if bss > best[1]:
                best = (label, bss, kind, b, auc)
        if best[2] is not None and best[1] > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = make_clf(best[2]).fit(j[feats], y)
            probs[nm] = pd.Series(m.predict_proba(fc_feats[feats].fillna(0))[:, 1], index=fc_feats.index)
        else:
            probs[nm] = pd.Series(y.mean(), index=fc_feats.index)
    return pd.DataFrame(out), pd.DataFrame(probs), thr_r, thr_w, len(j), ok


# =====================================================================
# Sismología
# =====================================================================
def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.deg2rad(lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def estimate_mc(m):
    bins = np.round(np.arange(m.min(), m.max() + 0.2, 0.1), 1)
    cnt, _ = np.histogram(m, bins=np.append(bins, bins[-1] + 0.1) - 0.05)
    return float(bins[np.argmax(cnt)] + 0.2)


def decluster_gk(t_days, lat, lon, mag, min_main=4.0):
    """Declusterizado Gardner-Knopoff (1974). Requiere t_days ordenado.
    Solo los eventos >= min_main actúan como eventos principales (eficiente para catálogos grandes)."""
    keep = np.ones(len(mag), bool)
    for i in np.argsort(-mag):
        if mag[i] < min_main:
            break
        if not keep[i]:
            continue
        M = mag[i]
        dist = 10 ** (0.1238 * M + 0.983)
        tw = 10 ** (0.032 * M + 2.7389) if M >= 6.5 else 10 ** (0.5409 * M - 0.547)
        lo = np.searchsorted(t_days, t_days[i] - tw, "left")
        hi = np.searchsorted(t_days, t_days[i] + tw, "right")
        sl = slice(lo, hi)
        mask = (haversine(lat[i], lon[i], lat[sl], lon[sl]) <= dist) & (mag[sl] <= M)
        mask[i - lo] = False
        keep[sl] &= ~mask
    return keep


def b_value(mags, mc, dm=0.1):
    return math.log10(math.e) / (mags.mean() - (mc - dm / 2))


def pois_cdf(k, mu):
    if mu <= 0:
        return 1.0
    return min(1.0, sum(math.exp(-mu + i * math.log(mu) - math.lgamma(i + 1)) for i in range(int(k) + 1)))


def rj_aftershock_prob(mm, thr, t1, t2, a=-1.67, b=0.91, p=1.08, c=0.05):
    k = 10 ** (a + b * (mm - thr))
    return 1 - math.exp(-k * ((t1 + c) ** (1 - p) - (t2 + c) ** (1 - p)) / (p - 1))


def seismic_dataset(q, t_start, t_end, Mt, H, win=730, Mas=4.0, p=1.1, c=0.02):
    """Serie diaria de características (solo pasado) y objetivo: ≥1 sismo M≥Mt en (t, t+H]."""
    t0 = t_start.normalize()
    days = pd.date_range(t0, t_end.normalize(), freq="D")
    n = len(days)
    td = ((q["time"] - t0).dt.total_seconds() / 86400).values
    mag, dep = q["mag"].values, q["depth"].fillna(0).values
    di = np.clip(np.floor(td).astype(int), 0, n - 1)

    def rs(x, w):
        cs = np.cumsum(np.r_[0, x])
        idx = np.arange(n)
        return cs[idx + 1] - cs[np.maximum(idx + 1 - w, 0)]

    cnt = np.bincount(di, minlength=n).astype(float)
    c4 = np.bincount(di[mag >= 4.0], minlength=n).astype(float)
    en = np.bincount(di, weights=10 ** (1.5 * mag), minlength=n)
    dp = np.bincount(di, weights=dep, minlength=n)
    F = {}
    for w in [1, 7, 30, 90, 365]:
        F[f"n{w}"] = np.log1p(rs(cnt, w))
        F[f"n4_{w}"] = np.log1p(rs(c4, w))
        F[f"en{w}"] = np.log10(rs(en, w) + 1)
        F[f"dep{w}"] = rs(dp, w) / np.maximum(rs(cnt, w), 1)
    for th in [4.0, 5.0]:
        ev = np.zeros(n, bool)
        ev[np.unique(di[mag >= th])] = True
        last, arr = -1e4, np.zeros(n)
        for i in range(n):
            if ev[i]:
                last = i
            arr[i] = min(i - last, 3650)
        F[f"since{th:.0f}"] = np.log1p(arr)
    evt = np.bincount(di[mag >= Mt], minlength=n).astype(float)
    cs = np.r_[0, np.cumsum(evt)]
    idx = np.arange(n)
    lo = np.maximum(idx + 1 - win, 0)
    rate = (cs[idx + 1] - cs[lo]) / np.maximum(idx + 1 - lo, 1)
    ptr = 1 - np.exp(-np.maximum(rate, 1e-4) * H)
    F["ptr"] = ptr
    F["logit_tr"] = np.log(ptr / (1 - ptr))
    m = mag >= Mas
    te, me = td[m], mag[m]
    S = np.zeros(n)
    for i in range(n):
        tnow = i + 1.0
        sel = (te < tnow) & (te > tnow - 400)
        if sel.any():
            a = tnow - te[sel]
            S[i] = np.sum(10 ** (me[sel] - Mt) * ((a + c) ** (1 - p) - (a + H + c) ** (1 - p)) / (p - 1))
    F["logS"] = np.log1p(S * 50)
    X = pd.DataFrame(F, index=days)
    y = np.full(n, np.nan)
    for i in range(n - H):
        y[i] = float(cs[i + H + 1] - cs[i + 1] > 0)
    return X, y


SEIS_MODELS = ["Climatología (tasa base de entrenamiento)", "Poisson con tasa móvil (2 años)",
               "Logística (tasa móvil + réplicas)", "Gradient Boosting (árboles)",
               "Red neuronal MLP (32-16)"]


def fit_predict_seis(name, Xtr, ytr, Xte):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == SEIS_MODELS[0]:
        return np.full(len(Xte), ytr.mean())
    if name == SEIS_MODELS[1]:
        return Xte["ptr"].values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == SEIS_MODELS[2]:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            cols = ["logit_tr", "logS"]
        elif name == SEIS_MODELS[3]:
            m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                               l2_regularization=1.0, random_state=0)
            cols = list(Xtr.columns)
        else:
            m = make_pipeline(StandardScaler(), MLPClassifier((32, 16), alpha=1e-2, max_iter=400,
                                                              early_stopping=True, random_state=0))
            cols = list(Xtr.columns)
        m.fit(Xtr[cols], ytr)
        return m.predict_proba(Xte[cols])[:, 1]


# =====================================================================
# Interfaz
# =====================================================================
st.subheader("Riesgo de tormentas severas, tornados, granizo y sismos · Argentina")
st.caption("Herramienta educativa con datos abiertos. No es un sistema de alerta oficial: "
           "para alertas consulta al SMN, al INPRES y a Defensa Civil.")

with st.sidebar:
    st.subheader("Ubicación (solo Argentina)")
    query = st.text_input("Ciudad, localidad o provincia", "Mendoza")
    st.subheader("Sismos")
    source = st.radio("Catálogo", ["INPRES (2011-hoy, sismos pequeños)",
                                   "USGS (largo plazo, M≥4)"], index=0)
    mode = st.radio("Área de análisis", ["Radio alrededor del punto", "Toda la provincia"], index=0)
    radius = st.slider("Radio (km)", 50, 800, 300, 50)
    declus = st.checkbox("Declusterizar (solo eventos principales)", True)
    with_foreign = st.checkbox("Incluir sismos de otros países dentro del radio", False,
                               help="El INPRES cubre bien Argentina; fuera del país su "
                                    "catálogo es parcial.")
    years = st.slider("Años de catálogo", 5, 60, 15, 5)
    fit_opt = st.selectbox("Umbral de magnitud para el ajuste Gutenberg-Richter",
                           ["Auto", 3.0, 3.5, 4.0, 4.5],
                           help="Ajustar desde magnitudes muy pequeñas puede subestimar los sismos "
                                "grandes si b cambia con la magnitud. Auto usa M≥4,0 si hay ≥50 eventos.")
    st.subheader("Pronóstico")
    fdays = st.slider("Días de pronóstico", 3, 16, 7)

try:
    places = geocode(query) if query.strip() else []
except Exception as e:
    st.error(f"Error de geocodificación: {e}")
    st.stop()
if not places:
    st.warning("No se encontró ese lugar en Argentina. Prueba con otro nombre "
               "(esta herramienta está limitada a Argentina).")
    st.stop()

labels = [f"{p['name']}, {p.get('admin1', '')}" for p in places]
sel = st.sidebar.selectbox("Resultado", range(len(places)), format_func=lambda i: labels[i])
loc = places[sel]
lat, lon = loc["latitude"], loc["longitude"]
prov = canon_prov(loc.get("admin1", "") or loc["name"])
st.subheader(f":material/location_on: {labels[sel]} · Argentina  ({lat:.2f}, {lon:.2f})")

# ---- Pronóstico
daily = hourly = None
has_shear = True
try:
    hourly, has_shear = convective_indices(get_forecast(lat, lon, fdays))
    daily = daily_summary(hourly)
except Exception as e:
    st.warning(f"No se pudo obtener el pronóstico: {e}")

# ---- Catálogo sísmico
cat_df, cat_start, cat_end, stale_days = None, None, None, 0
use_prov = mode.startswith("Toda") and prov is not None and source.startswith("INPRES")
if mode.startswith("Toda") and not use_prov:
    st.sidebar.info("Modo provincia disponible solo con INPRES y si se reconoce la provincia; "
                    "se usa el radio.")
try:
    now = pd.Timestamp.now(tz="UTC")
    if source.startswith("INPRES"):
        allq = load_inpres()
        cat_end = allq["time"].max()
        stale_days = (now - cat_end).days
        #cat_start = max(allq["time"].min(), now - pd.Timedelta(days=365.25 * years))
        cat_start = max(allq["time"].min(), now - pd.Timedelta(days=int(round(365.25 * years))))
        q = allq[allq["time"] >= cat_start]
        if use_prov:
            q = q[q["prov"] == prov]
        else:
            q = q[haversine(lat, lon, q["lat"].values, q["lon"].values) <= radius]
            if not with_foreign:
                q = q[q["prov"].notna()]
    else:
        q = load_usgs(lat, lon, radius, years, 4.0)
        #cat_end, cat_start = now, now - pd.Timedelta(days=365.25 * years)
        cat_end, cat_start = now, now - pd.Timedelta(days=int(round(365.25 * years)))
    cat_df = q.sort_values("time").reset_index(drop=True)
except Exception as e:
    st.warning(f"No se pudo obtener el catálogo sísmico: {e}")

# ---- Ajuste Gutenberg-Richter
seis = None
if cat_df is not None and len(cat_df) >= 30:
    mc = estimate_mc(cat_df["mag"].values)
    qc = cat_df[cat_df["mag"] >= mc].copy()
    n_total_mc = len(qc)
    qd = qc
    if declus:
        td = (qc["time"] - qc["time"].min()).dt.total_seconds().values / 86400
        qd = qc[decluster_gk(td, qc["lat"].values, qc["lon"].values, qc["mag"].values)]
    if fit_opt == "Auto":
        mfit = max(mc, 4.0) if (qd["mag"] >= max(mc, 4.0)).sum() >= 50 else mc
    else:
        mfit = max(float(fit_opt), mc)
    qf = qd[qd["mag"] >= mfit - 1e-9]
    mags = qf["mag"].values
    n = len(mags)
    yrs = (cat_end - cat_start).total_seconds() / (365.25 * 86400)
    if n >= 20:
        b = b_value(mags, mfit)
        rng = np.random.default_rng(0)
        bb = math.log10(math.e) / (mags[rng.integers(0, n, (300, n))].mean(axis=1) - (mfit - 0.05))
        seis = dict(mc=mfit, mc_cat=mc, b=b, n=n, n_total=n_total_mc, yrs=yrs, bb=bb,
                    nb=rng.poisson(n, 300), qd=qf, qc=qc)


def rate(m):
    return seis["n"] / seis["yrs"] * 10 ** (-seis["b"] * (m - seis["mc"]))


def rate_boot(m):
    return seis["nb"] / seis["yrs"] * 10 ** (-seis["bb"] * (m - seis["mc"]))


HORIZ = {"30 días": 30 / 365.25, "1 año": 1, "10 años": 10, "50 años": 50}
tab_res, tab_storm, tab_eq, tab_ml, tab_met = st.tabs(
    ["Resumen", "Tormentas / granizo / tornado", "Sismos", "Machine learning (laboratorio)",
     "Fuentes y límites"])

# ---------------------------------------------------------------- Resumen
with tab_res:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Próximos días (convección)")
        if daily is not None:
            for k in ["sev", "hail", "tor", "rain_i", "wind_i"]:
                col = daily[k]
                st.write(f"**{NAMES[k]}:** {cat(col.max(), k)} · pico el {col.idxmax()}")
        else:
            st.write("Sin datos de pronóstico.")
    with c2:
        st.markdown("#### Sismos en el área elegida")
        area = f"provincia de {prov.title()}" if use_prov else f"radio de {radius} km"
        if seis:
            st.write(f"Área: {area} · catálogo {source.split(' (')[0]}")
            for m in [5.0, 6.0, 7.0]:
                if m >= seis["mc"]:
                    st.write(f"**M≥{m:.1f}:** probabilidad en 1 año ≈ {(1 - math.exp(-rate(m))) * 100:.1f}% "
                             f"(retorno ≈ {1 / rate(m):.0f} años)")
            big = cat_df.nlargest(1, "mag").iloc[0]
            st.write(f"**Mayor evento del catálogo:** M{big['mag']:.1f}, {big['time']:%Y-%m-%d}")
        else:
            st.write("Datos sísmicos insuficientes.")
        if stale_days > 3:
            st.warning(f":material/warning: El último sismo del catálogo INPRES es del {cat_end:%Y-%m-%d} "
                       f"(hace {stale_days} días): el repositorio no se actualiza desde entonces.")
    st.info("Los índices convectivos son puntuaciones relativas por ingredientes, no probabilidades "
            "calibradas. La pestaña de ML evalúa honestamente qué modelos añaden valor.")

# ---------------------------------------------------------------- Tormentas
with tab_storm:
    if daily is None:
        st.warning("Sin datos de pronóstico.")
    else:
        if not has_shear:
            st.warning("El modelo no devolvió viento en niveles altos: cizalladura = 0 (subestima el riesgo).")
        tbl = pd.DataFrame({"Fecha": daily.index})
        for k in ["sev", "hail", "tor", "rain_i", "wind_i"]:
            tbl[NAMES[k]] = [f"{cat(v, k)} ({v * 100:.0f})" for v in daily[k]]
        tbl["CAPE máx (J/kg)"] = daily["cape"].round(0).values
        tbl["Cizalla 0-6 km (m/s)"] = daily["shear06"].round(1).values
        tbl["Racha máx (km/h)"] = daily["gust"].round(0).values
        tbl["Lluvia (mm)"] = daily["rain"].round(1).values
        st.dataframe(tbl, hide_index=True, width="stretch")

        st.markdown("**Índices diarios por tipo de fenómeno**")
        dd = (daily[["sev", "hail", "tor", "rain_i", "wind_i"]].rename(columns=NAMES) * 100)
        dd.index = pd.to_datetime(dd.index)
        dl = dd.reset_index(names="Fecha").melt("Fecha", var_name="Fenómeno", value_name="Índice")
        st.altair_chart(alt.Chart(dl).mark_bar().encode(
            x=alt.X("yearmonthdate(Fecha):O", title="Fecha"),
            xOffset="Fenómeno:N",
            y=alt.Y("Índice:Q", title="Índice de riesgo relativo (0 = nulo, 100 = máximo)"),
            color=alt.Color("Fenómeno:N", legend=alt.Legend(orient="bottom")),
            tooltip=["Fecha", "Fenómeno", alt.Tooltip("Índice:Q", format=".0f")]).properties(height=280),
            width="stretch")

        st.markdown("**Ingredientes horarios (cada hora del pronóstico)**")
        a, b_ = st.columns(2)
        with a:
            st.markdown("*Energía disponible para tormentas (CAPE)*")
            st.altair_chart(line_chart(hourly[["cape"]].rename(columns={"cape": "CAPE"}),
                                       "CAPE (J/kg) · energía para corrientes ascendentes",
                                       "Fecha y hora local",
                                       rules=[(500, "500 moderada"), (1500, "1500 fuerte"),
                                              (2500, "2500 extrema")]), width="stretch")
        with b_:
            st.markdown("*Cizalladura del viento*")
            st.altair_chart(line_chart(
                hourly[["shear06", "shear01"]].rename(columns={"shear06": "0-6 km (tormenta organizada)",
                                                               "shear01": "0-1 km (rotación baja)"}),
                "Cambio de viento con la altura (m/s)", "Fecha y hora local",
                rules=[(10, "10 tornados 0-1 km"), (20, "20 supercélulas 0-6 km")]), width="stretch")
        with st.expander("¿Cómo leer estos gráficos? (guía de valores)"):
            st.markdown("""
**CAPE (J/kg)** mide cuánta energía tiene el aire cálido y húmedo para subir y formar tormentas.
Referencia orientativa: **< 500** poca energía · **500-1.500** moderada · **1.500-2.500** fuerte ·
**> 2.500** muy fuerte (granizo grande y vientos destructivos posibles). Un CAPE alto **no basta**:
hace falta además un disparador (frente, relieve, calor) y que la "tapa" (CIN) no lo frene.

**Cizalladura (m/s)** es cuánto cambia el viento entre el suelo y la altura. Es lo que **organiza**
las tormentas y les da larga vida.
- **0-6 km:** < 10 desorganizadas · 10-15 moderada · 15-20 multicélulas organizadas · **≥ 20 favorable
  a supercélulas** (las que producen granizo grande y tornados).
- **0-1 km:** valores **≥ 10** junto con base de nube baja favorecen rotación cerca del suelo (tornados).

**Cómo combinarlos:** el riesgo alto aparece cuando *ambos* son altos a la vez. Una cizalladura fuerte
con CAPE bajo (< 500) da tormentas débiles aunque estén bien organizadas.
**Líneas punteadas:** umbrales de referencia. **Horas:** pico habitual por la tarde-noche.
""")

# ---------------------------------------------------------------- Sismos
with tab_eq:
    if seis is None:
        st.warning("No hay suficientes sismos en el área elegida. Aumenta el radio o los años.")
    else:
        s = seis
        if stale_days > 3:
            st.warning(f":material/warning: Último dato del catálogo INPRES: {cat_end:%Y-%m-%d} (hace {stale_days} días).")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Completitud Mc · umbral de ajuste", f"{s['mc_cat']:.1f} · {s['mc']:.1f}",
                  help="Mc: magnitud desde la cual el catálogo registra casi todos los sismos. "
                       "Umbral de ajuste: magnitud mínima usada para calcular b y las tasas.")
        m2.metric("Valor b (Gutenberg-Richter)", f"{s['b']:.2f}",
                  help="≈1,0 típico. Menor = mayor proporción de sismos grandes.")
        m3.metric("Eventos en el ajuste", f"{s['n']}", f"{s['n_total']} ≥ Mc en total")
        m4.metric("Años de catálogo", f"{s['yrs']:.1f}")

        st.markdown("#### Probabilidad de al menos un sismo ≥ M en el área (Poisson + Gutenberg-Richter)")
        rows = []
        for m in [5.0, 5.5, 6.0, 6.5, 7.0]:
            if m < s["mc"]:
                continue
            lam, lb = rate(m), rate_boot(m)
            row = {"Magnitud ≥": m, "Observados": int((s["qd"]["mag"] >= m - 1e-9).sum()),
                   "Retorno (años)": round(1 / lam, 1)}
            for name, T in HORIZ.items():
                p = 1 - math.exp(-lam * T)
                lo, hi = np.percentile(1 - np.exp(-lb * T), [5, 95])
                row[name] = f"{p * 100:.1f}% ({lo * 100:.0f}-{hi * 100:.0f})"
            row["Extrapolado"] = "sí" if m > cat_df["mag"].max() else "no"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("'Observados' = sismos principales ≥ M realmente registrados en el catálogo. "
                   "Entre paréntesis: intervalo 90% por bootstrap. Con INPRES (15 años) las "
                   "magnitudes grandes se extrapolan desde sismos pequeños: contrasta con USGS.")

        recent = cat_df[(cat_df["time"] > cat_end - pd.Timedelta(days=30)) & (cat_df["mag"] >= 5.0)]
        if len(recent):
            ev = recent.nlargest(1, "mag").iloc[0]
            t1 = (cat_end - ev["time"]).total_seconds() / 86400
            st.markdown("#### Réplicas (Reasenberg-Jones, parámetros genéricos)")
            st.write(f"Evento reciente: M{ev['mag']:.1f}, {ev['time']:%Y-%m-%d}")
            ra = {f"M≥{thr}": f"{rj_aftershock_prob(ev['mag'], thr, t1, t1 + 7) * 100:.1f}%"
                  for thr in [4.0, 5.0, 6.0] if thr <= ev["mag"] + 1}
            st.write("Probabilidad de réplica en los próximos 7 días: "
                     + " · ".join(f"**{k}**: {v}" for k, v in ra.items()))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Frecuencia-magnitud (Gutenberg-Richter)**")
            grid = np.round(np.arange(s["mc"], s["qd"]["mag"].max() + 0.05, 0.1), 1)
            obs = [np.log10(max((s["qd"]["mag"] >= m - 1e-9).sum(), 1)) for m in grid]
            fit = np.log10(s["n"]) - s["b"] * (grid - s["mc"])
            st.altair_chart(line_chart(pd.DataFrame({"Observado": obs, "Ajuste GR": fit}, index=grid),
                                       "log10 del N° de sismos con magnitud ≥ M", "Magnitud M",
                                       xtype="Q"), width="stretch")
            st.caption("Cada +1 de magnitud hay ~10 veces menos sismos (pendiente = −b). "
                       "Si la línea observada se aplana a la izquierda, el catálogo está incompleto allí.")
        with c2:
            st.markdown("**Sismos por año (≥ Mc)**")
            ann = s["qc"].groupby(s["qc"]["time"].dt.year).size()
            st.altair_chart(bar_chart(ann, "N° de sismos ≥ Mc", "Año"), width="stretch")
            st.caption("El año en curso está incompleto. Cambios bruscos entre años pueden reflejar "
                       "cambios en la red de estaciones, no en la naturaleza.")

        st.markdown("**Mapa de eventos** (tamaño proporcional a la magnitud)")
        mp = s["qc"][["lat", "lon", "mag"]].copy()
        mp["size"] = 3000 * 10 ** (0.45 * (mp["mag"] - 4))
        st.map(mp.iloc[-8000:], latitude="lat", longitude="lon", size="size")

        st.markdown("**Profundidad de los sismos**")
        dep = pd.cut(s["qc"]["depth"], [-5, 10, 35, 70, 150, 300, 800],
                     labels=["0-10", "10-35", "35-70", "70-150", "150-300", ">300"])
        st.altair_chart(bar_chart(dep.value_counts().sort_index(), "N° de sismos",
                                  "Profundidad del hipocentro (km)"), width="stretch")
        st.caption("En Cuyo y el NOA hay muchos sismos intermedios (70-200 km) por la subducción "
                   "casi horizontal de la placa de Nazca.")

        try:
            hist = load_historic()
            hist["dist_km"] = haversine(lat, lon, hist["lat"].astype(float), hist["lon"].astype(float))
            hh = hist[hist["dist_km"] <= 1000].sort_values("dist_km")
            if len(hh):
                st.markdown("#### Grandes terremotos históricos cercanos (Sismosfera, ≤ 1.000 km)")
                th = hh[["name", "year", "mag", "depth_km", "dist_km"]].rename(columns={
                    "name": "Terremoto", "year": "Año", "mag": "Magnitud", "depth_km": "Prof. (km)",
                    "dist_km": "Distancia (km)"})
                th["Distancia (km)"] = th["Distancia (km)"].round(0)
                st.dataframe(th, hide_index=True, width="stretch",
                             column_config={"Año": st.column_config.NumberColumn(format="%d"),
                                            "Magnitud": st.column_config.NumberColumn(format="%.1f")})
        except Exception:
            pass

# ---------------------------------------------------------------- Machine learning
with tab_ml:
    st.markdown("### Laboratorio de machine learning")
    st.write("Aquí se **entrenan y comparan** modelos con validación cronológica (se entrena con el pasado "
             "y se evalúa con el futuro). La métrica clave es el **Brier Skill Score (BSS)**: "
             "> 0 = mejora a la climatología; ≈ 0 = sin ganancia real; < 0 = peor.")
    sub_s, sub_w = st.tabs(["Sismos (INPRES)", "Clima (histórico 2022→hoy)"])

    with sub_s:
        if cat_df is None or len(cat_df) < 500 or not source.startswith("INPRES"):
            st.info("Requiere el catálogo INPRES y suficientes eventos en el área (usa un radio mayor).")
        else:
            c1, c2, c3 = st.columns(3)
            Mt = c1.select_slider("Magnitud objetivo (≥)", [3.5, 4.0, 4.5, 5.0, 5.5], 4.5)
            H = c2.select_slider("Horizonte (días)", [7, 14, 30], 7)
            tf = c3.slider("% final reservado para test", 20, 50, 40)
            if st.button("Entrenar y evaluar modelos sísmicos"):
                if (cat_end - cat_df["time"].min()).days < 4 * 365:
                    st.warning("Se necesitan al menos 4 años de catálogo.")
                else:
                    with st.spinner("Construyendo características y entrenando..."):
                        X, y = seismic_dataset(cat_df, cat_df["time"].min(), cat_end, Mt, H)
                        X, y = X.iloc[365:], y[365:]
                        lab = ~np.isnan(y)
                        XL, yL = X[lab], y[lab].astype(int)
                        cut = int(len(yL) * (1 - tf / 100))
                        Xtr, ytr = XL.iloc[:cut - H], yL[:cut - H]
                        Xte, yte = XL.iloc[cut:], yL[cut:]
                    if ytr.sum() < 10 or yte.sum() < 10 or len(np.unique(ytr)) < 2:
                        st.warning(f"Pocos eventos positivos (train {int(ytr.sum())}, test {int(yte.sum())}). "
                                   "Baja la magnitud objetivo o amplía el radio.")
                    else:
                        base = ytr.mean()
                        b0 = np.mean((yte - base) ** 2)
                        res, preds = [], {}
                        for nm in SEIS_MODELS:
                            p = fit_predict_seis(nm, Xtr, ytr, Xte)
                            preds[nm] = p
                            bs, bss, auc = score_probs(yte, p, b0)
                            res.append({"Modelo": nm, "Brier": round(bs, 4),
                                        "BSS vs climatología": round(bss, 3), "AUC": round(auc, 3)})
                        rd = pd.DataFrame(res)
                        best = rd.loc[rd["Brier"].idxmin(), "Modelo"]
                        st.write(f"Tasa base: entrenamiento **{base * 100:.1f}%**, test **{yte.mean() * 100:.1f}%** "
                                 f"({int(yte.sum())} ventanas positivas de {len(yte)}).")
                        st.dataframe(rd, hide_index=True, width="stretch")
                        # probabilidad actual con el mejor modelo, reajustado con todo lo etiquetado
                        Xnow = X.iloc[[-1]]
                        pnow = float(fit_predict_seis(best, XL, yL, Xnow)[0])
                        st.success(f"Mejor modelo en test: **{best}**. Probabilidad de ≥1 sismo M≥{Mt} en "
                                   f"{H} días tras {cat_end:%Y-%m-%d}: **{pnow * 100:.1f}%**.")
                        pb = preds[best]
                        q5 = pd.qcut(pb, 5, duplicates="drop")
                        rel = pd.DataFrame({"p": pb, "o": yte}).groupby(q5, observed=True).mean()
                        rel.columns = ["Probabilidad predicha (media del grupo)",
                                       "Frecuencia observada"]
                        diag = pd.DataFrame({"x": [0, rel.max().max()], "y": [0, rel.max().max()]})
                        ch = (alt.Chart(rel.reset_index(drop=True)).mark_circle(size=90).encode(
                            x=alt.X("Probabilidad predicha (media del grupo):Q",
                                    title="Probabilidad predicha (media del grupo)"),
                            y=alt.Y("Frecuencia observada:Q", title="Frecuencia observada en test"))
                            + alt.Chart(diag).mark_line(strokeDash=[4, 4]).encode(x="x:Q", y="y:Q"))
                        st.markdown("**Curva de fiabilidad del mejor modelo** "
                                    "(puntos sobre la diagonal = probabilidades bien calibradas)")
                        st.altair_chart(ch.properties(height=260), width="stretch")
                        if rd["BSS vs climatología"].max() < 0.03:
                            st.info("Ningún modelo mejora de forma apreciable a la línea base estadística. "
                                    "Es un resultado habitual: los sismos regionales de pocos días de "
                                    "horizonte son casi aleatorios (sobre todo los intermedios de Cuyo y "
                                    "NOA, con pocas réplicas). Más complejidad (LSTM, CNN) con tan pocos "
                                    "eventos tiende a sobreajustar, no a mejorar.")

    with sub_w:
        st.write("Entrena un modelo que aprende, **para tu ubicación**, qué combinaciones de CAPE, "
                 "cizalladura, humedad y viento preceden a días extremos (lluvia o rachas en el 5% "
                 "superior del clima local según el reanálisis ERA5). No hay datos abiertos "
                 "etiquetados de granizo o tornados en Argentina, por lo que esos dos siguen siendo "
                 "heurísticos.")
        if hourly is None or daily is None:
            st.info("Se necesita el pronóstico.")
        elif st.button("Entrenar con el histórico de esta ubicación"):
            try:
                fc_feats = ml_daily_features(hourly)
                if not has_shear:
                    fc_feats = fc_feats.drop(columns=["shear06", "shear01"])
                with st.spinner("Descargando y entrenando..."):
                    met, probs, thr_r, thr_w, nd, ok = weather_ml(lat, lon, fc_feats)
                st.write(f"Días de entrenamiento: **{nd}** · día de lluvia extrema ≥ **{thr_r:.1f} mm** · "
                         f"día de viento extremo ≥ **{thr_w * 3.6:.0f} km/h** (racha de reanálisis).")
                st.dataframe(met, hide_index=True, width="stretch")
                out = probs.copy()
                out.index = out.index.date
                st.markdown("**Probabilidad por día (modelo con mejor BSS; si ninguno mejora a la "
                            "climatología se muestra la frecuencia histórica)**")
                st.dataframe((out * 100).round(1).rename_axis("Fecha").reset_index()
                             .rename(columns={c: f"{c} (%)" for c in out.columns}),
                             hide_index=True, width="stretch")
                st.altair_chart(line_chart((probs * 100).rename(columns=lambda c: c),
                                           "Probabilidad de día extremo (%)", "Fecha"),
                                width="stretch")
                st.caption("Limitación: el modelo se entrena con salidas de pronóstico 'recientes' "
                           "(horas iniciales de cada corrida) y se aplica a pronósticos de 1 a 16 días, "
                           "que son menos precisos; sobreestima la confianza en los días lejanos.")
            except Exception as e:
                st.error(f"No se pudo completar el entrenamiento: {e}")

# ---------------------------------------------------------------- Fuentes
with tab_met:
    st.markdown("""
**Alcance:** solo ubicaciones de Argentina (geocodificación restringida a AR).

**Fuentes de datos**
- **INPRES** (vía repositorio *Sismos-Argentina/inpres-sismos*, no oficial): más de 80.000 sismos desde 2011,
  con magnitudes pequeñas (Mc ≈ 2,8). Su actualización depende de ese repositorio (se avisa cuando está
  desactualizado). La profundidad viene como texto ("207 Km") y la provincia con errores tipográficos:
  la app los normaliza.
- **USGS:** catálogo global de largo plazo (M≥4), útil para magnitudes grandes.
- **Sismosfera** (*Guillermo-Andreae/sismosfera-open-seismic-data*): 26 grandes terremotos históricos
  verificados (se muestran los cercanos). Su catálogo "reciente" tiene solo 500 eventos globales: no sirve
  para entrenar modelos en Argentina.
- **Open-Meteo:** pronóstico, archivo de pronósticos (desde 2022) y reanálisis ERA5.

**Modelos**
- *Convectivo:* ingredientes (CAPE, CIN, cizalladura 0-6 y 0-1 km, LCL, nivel de congelación, disparador)
  combinados en índices 0-1. Heurístico, **no calibrado**, sin helicidad (SRH).
- *Sismos:* Gutenberg-Richter + Poisson con declusterizado Gardner-Knopoff (eventos principales M≥4) e intervalos bootstrap.
- *ML sísmico:* climatología, Poisson con tasa móvil, logística (tasa móvil + réplicas), Gradient Boosting y
  MLP, con validación cronológica. En las pruebas con datos reales del INPRES (Mendoza, San Juan, Salta,
  Córdoba, Neuquén) **ninguno superó de forma robusta a la tasa móvil de Poisson**.
- *ML meteorológico:* clasificador por ubicación sobre días extremos del clima local (ERA5).

**Límites:** no existe predicción de sismos individuales. LSTM/CNN no se incluyen porque con tan pocos
eventos y características tabulares no han mostrado ventaja y son difíciles de validar honestamente.
""")
