"""
Riesgo de tormentas severas, granizo, tornados y sismos en Argentina.
Versión 2:
  - Entrenamiento/validación LSTM sobre historial reciente (past_days) + métricas MAE/RMSE.
  - Conector directo a repositorios públicos (Sismos-Argentina / Sismosfera) + USGS + subida CSV/JSON.
  - Umbrales configurables y ficha de explicabilidad/pesos de probabilidades.
  - Exportación CSV de resultados y auditoría + reproducibilidad estocástica (rng seed).

Instalar: pip install streamlit requests numpy pandas torch plotly
Ejecutar: streamlit run app-clima-sismos-v2.py
"""

import hashlib
import math
from datetime import timedelta, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

st.set_page_config(page_title="Riesgo Clima y Sismos Argentina", layout="wide", page_icon=":material/cloud_upload:")
UA = {"User-Agent": "riesgo-clima-sismos-argentina"}

# Límites geográficos de Argentina
ARG_LAT_MIN, ARG_LAT_MAX = -55.5, -21.0
ARG_LON_MIN, ARG_LON_MAX = -74.0, -53.5

HOURLY_PARAMS = [
    "temperature_2m", "dew_point_2m", "precipitation", "wind_gusts_10m",
    "wind_speed_10m", "wind_direction_10m", "cape", "convective_inhibition",
    "lifted_index", "freezing_level_height",
    "wind_speed_925hPa", "wind_direction_925hPa",
    "wind_speed_500hPa", "wind_direction_500hPa",
]


# =====================================================================
# 1. Geocodificación y Descarga Meteorológica (Historial + Pronóstico)
# =====================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def geocode_argentina(q: str):
    query_str = f"{q.strip()}, Argentina"
    r = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": query_str, "count": 12, "language": "es", "format": "json"},
        timeout=20,
        headers=UA,
    )
    r.raise_for_status()
    results = r.json().get("results", [])
    filtered = []
    for p in results:
        cc = str(p.get("country_code", "")).upper()
        cname = str(p.get("country", "")).lower()
        lat_val = p.get("latitude", 0.0)
        lon_val = p.get("longitude", 0.0)
        lat_ok = ARG_LAT_MIN <= lat_val <= ARG_LAT_MAX
        lon_ok = ARG_LON_MIN <= lon_val <= ARG_LON_MAX
        if cc == "AR" or cname == "argentina" or (lat_ok and lon_ok):
            p["country"] = "Argentina"
            filtered.append(p)
    return filtered


@st.cache_data(ttl=1800, show_spinner="Descargando series meteorológicas (historial + pronóstico)...")
def get_forecast_with_history(lat: float, lon: float, forecast_days: int, past_days: int = 7) -> pd.DataFrame:
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(HOURLY_PARAMS),
            "forecast_days": forecast_days,
            "past_days": past_days,
            "timezone": "America/Argentina/Buenos_Aires",
            "wind_speed_unit": "ms",
        },
        timeout=30,
        headers=UA,
    )
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time").sort_index()


# =====================================================================
# 2. Ingesta Unificada Sísmica (GitHub Repos + USGS + Archivo Local)
# =====================================================================
def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    a = (
        np.sin((p2 - p1) / 2.0) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(np.deg2rad(lon2 - lon1) / 2.0) ** 2
    )
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(a))


def normalize_seismic_catalog(raw_df: pd.DataFrame, default_source: str = "Catálogo Externo") -> pd.DataFrame:
    cols_out = ["time", "lat", "lon", "mag", "depth", "place", "source"]
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=cols_out)

    df = raw_df.copy()
    col_map_candidates = {
        "time": ["time", "fecha", "fecha_hora", "datetime", "origin_time", "timestamp", "date", "utc_time"],
        "lat": ["lat", "latitude", "latitud", "y"],
        "lon": ["lon", "lng", "longitude", "longitud", "x"],
        "mag": ["mag", "magnitude", "magnitud", "ml", "mw", "mb", "md"],
        "depth": ["depth", "profundidad", "prof", "z", "depth_km"],
        "place": ["place", "lugar", "provincia", "region", "ubicacion", "location", "epicentro"],
        "source": ["source", "fuente", "catalog", "catalogo", "agency"],
    }

    lower_to_actual = {str(c).lower().strip(): c for c in df.columns}
    standardized = pd.DataFrame(index=df.index)

    for target, candidates in col_map_candidates.items():
        found = next((lower_to_actual[c] for c in candidates if c in lower_to_actual), None)
        standardized[target] = df[found] if found is not None else np.nan

    if pd.api.types.is_numeric_dtype(standardized["time"]):
        med = standardized["time"].dropna().median()
        unit = "ms" if (pd.notna(med) and med > 1e11) else "s"
        standardized["time"] = pd.to_datetime(standardized["time"], unit=unit, utc=True, errors="coerce")
    else:
        standardized["time"] = pd.to_datetime(standardized["time"], utc=True, errors="coerce")

    for num_col in ["lat", "lon", "mag", "depth"]:
        standardized[num_col] = pd.to_numeric(standardized[num_col], errors="coerce")

    standardized["depth"] = standardized["depth"].fillna(10.0).clip(lower=0.0)
    standardized["place"] = standardized["place"].fillna("Argentina").astype(str)
    standardized["source"] = standardized["source"].fillna(default_source).astype(str)

    standardized = standardized.dropna(subset=["time", "lat", "lon", "mag"])
    mask_arg = (
        (standardized["lat"].between(ARG_LAT_MIN, ARG_LAT_MAX))
        & (standardized["lon"].between(ARG_LON_MIN, ARG_LON_MAX))
        & (standardized["mag"] > 0)
    )
    return standardized.loc[mask_arg, cols_out].sort_values("time").reset_index(drop=True)


@st.cache_data(ttl=7200, show_spinner="Consultando repositorios públicos (Sismos-Argentina / Sismosfera)...")
def fetch_github_seismic_repos():
    """
    Intenta localizar y descargar archivos CSV/JSON desde los repositorios públicos
    Sismos-Argentina/inpres-sismos y Guillermo-Andreae/sismosfera-open-seismic-data.
    Si la estructura o red no está disponible, retorna DataFrame vacío y un log de estado.
    """
    repos = [
        ("Sismos-Argentina/inpres-sismos", "GitHub: Sismos-Argentina (INPRES)"),
        ("Guillermo-Andreae/sismosfera-open-seismic-data", "GitHub: Sismosfera"),
    ]
    frames = []
    status_notes = []

    for repo_slug, label in repos:
        try:
            api_url = f"https://api.github.com/repos/{repo_slug}/git/trees/HEAD?recursive=1"
            r = requests.get(api_url, timeout=15, headers=UA)
            if r.status_code != 200:
                status_notes.append(f"{label}: HTTP {r.status_code} (sin acceso directo)")
                continue
            tree = r.json().get("tree", [])
            data_files = [
                item["path"]
                for item in tree
                if item.get("type") == "blob"
                and str(item.get("path", "")).lower().endswith((".csv", ".json"))
                and not str(item.get("path", "")).lower().endswith(("package.json", "tsconfig.json"))
            ][:4]

            loaded_count = 0
            for path in data_files:
                raw_url = f"https://raw.githubusercontent.com/{repo_slug}/HEAD/{path}"
                fr = requests.get(raw_url, timeout=20, headers=UA)
                if fr.status_code != 200:
                    continue
                if path.lower().endswith(".csv"):
                    raw_df = pd.read_csv(pd.io.common.StringIO(fr.text))
                else:
                    parsed = fr.json()
                    if isinstance(parsed, dict):
                        for key in ["data", "events", "sismos", "earthquakes", "records"]:
                            if key in parsed and isinstance(parsed[key], list):
                                parsed = parsed[key]
                                break
                    if not isinstance(parsed, list):
                        continue
                    raw_df = pd.DataFrame(parsed)

                norm = normalize_seismic_catalog(raw_df, default_source=f"{label} ({path})")
                if not norm.empty:
                    frames.append(norm)
                    loaded_count += len(norm)

            status_notes.append(f"{label}: {loaded_count} eventos normalizados desde {len(data_files)} archivo(s)")
        except Exception as exc:
            status_notes.append(f"{label}: no disponible ({exc})")

    combined = (
        pd.concat(frames, ignore_index=True).drop_duplicates(subset=["time", "lat", "lon", "mag"])
        if frames
        else pd.DataFrame(columns=["time", "lat", "lon", "mag", "depth", "place", "source"])
    )
    return combined, status_notes


@st.cache_data(ttl=3600, show_spinner="Consultando catálogo sísmico USGS en Argentina...")
def fetch_usgs_argentina(lat: float, lon: float, radius_km: float, years: int, min_mag: float):
    end = pd.Timestamp.now(tz=timezone.utc).to_pydatetime()
    start = end - timedelta(days=365.25 * years)

    r = requests.get(
        "https://earthquake.usgs.gov/fdsnws/event/1/query",
        params={
            "format": "geojson",
            "latitude": lat,
            "longitude": lon,
            "maxradiuskm": radius_km,
            "minmagnitude": min_mag,
            "starttime": start.strftime("%Y-%m-%d"),
            "endtime": end.strftime("%Y-%m-%d"),
            "minlatitude": ARG_LAT_MIN,
            "maxlatitude": ARG_LAT_MAX,
            "minlongitude": ARG_LON_MIN,
            "maxlongitude": ARG_LON_MAX,
            "eventtype": "earthquake",
            "orderby": "time",
            "limit": 20000,
        },
        timeout=60,
        headers=UA,
    )
    r.raise_for_status()
    feats = r.json().get("features", [])
    rows = []
    for f in feats:
        props = f["properties"]
        geom = f["geometry"]["coordinates"]
        rows.append({
            "time": props.get("time"),
            "mag": props.get("mag"),
            "place": props.get("place", "Argentina"),
            "lon": geom[0],
            "lat": geom[1],
            "depth": geom[2],
            "source": "USGS FDSN (AR)",
        })
    df_norm = normalize_seismic_catalog(pd.DataFrame(rows), default_source="USGS FDSN (AR)")
    return df_norm, start, end


def parse_uploaded_seismic_file(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return pd.DataFrame(columns=["time", "lat", "lon", "mag", "depth", "place", "source"])
    name = uploaded_file.name.lower()
    raw = pd.read_json(uploaded_file) if name.endswith(".json") else pd.read_csv(uploaded_file)
    return normalize_seismic_catalog(raw, default_source=f"Archivo ({uploaded_file.name})")


# =====================================================================
# 3. Modelo Convectivo, Umbrales Configurables y Explicabilidad
# =====================================================================
def wind_uv(speed, direction):
    th = np.deg2rad(direction)
    return -speed * np.sin(th), -speed * np.cos(th)


def calculate_convective_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    u0, v0 = wind_uv(d["wind_speed_10m"], d["wind_direction_10m"])
    u1, v1 = wind_uv(d["wind_speed_925hPa"], d["wind_direction_925hPa"])
    u6, v6 = wind_uv(d["wind_speed_500hPa"], d["wind_direction_500hPa"])

    d["shear06"] = np.hypot(u6 - u0, v6 - v0).fillna(0)
    d["shear01"] = np.hypot(u1 - u0, v1 - v0).fillna(0)
    d["gust_kmh"] = d["wind_gusts_10m"].fillna(0) * 3.6

    for c in ["cape", "convective_inhibition", "precipitation", "wind_gusts_10m"]:
        d[c] = d[c].fillna(0)
    d["freezing_level_height"] = d["freezing_level_height"].fillna(4000)

    cin = d["convective_inhibition"].abs()
    cap_f = np.exp(-np.maximum(cin - 25, 0) / 100)
    trig = np.where(d["precipitation"] > 0.1, 1.0, 0.6)
    lcl = 125 * (d["temperature_2m"] - d["dew_point_2m"]).clip(lower=0)

    inst = np.clip(d["cape"] / 2500, 0, 1)
    d["sev"] = inst * (0.35 + 0.65 * np.clip(d["shear06"] / 25, 0, 1)) * cap_f * trig
    d["hail"] = (
        np.clip(d["cape"] / 2000, 0, 1)
        * np.clip(d["shear06"] / 20, 0, 1)
        * np.clip((5200 - d["freezing_level_height"]) / 2500, 0.2, 1)
        * cap_f
        * trig
    )
    d["tor"] = (
        np.clip(d["cape"] / 1500, 0, 1)
        * np.clip(d["shear06"] / 20, 0, 1)
        * np.clip((2000 - lcl) / 1000, 0, 1)
        * np.clip(d["shear01"] / 10, 0, 1)
        * cap_f
        * trig
    )
    d["lcl"] = lcl
    return d


# def filtrar_rango_dias(df_hourly: pd.DataFrame, dia_inicio: int, dia_fin: int) -> pd.DataFrame:
#     if df_hourly is None or df_hourly.empty:
#         return df_hourly
#     fecha_base = df_hourly.index.min().normalize()
#     inicio_dt = fecha_base + pd.Timedelta(days=dia_inicio - 1)
#     fin_dt = fecha_base + pd.Timedelta(days=dia_fin)
#     recorte = df_hourly[(df_hourly.index >= inicio_dt) & (df_hourly.index < fin_dt)]
#     return recorte if not recorte.empty else df_hourly

def filtrar_rango_dias(df_hourly: pd.DataFrame, dia_inicio: int, dia_fin: int) -> pd.DataFrame:
    if df_hourly is None or df_hourly.empty:
        return df_hourly
    d_ini = int(dia_inicio)
    d_fin = int(dia_fin)
    fecha_base = pd.Timestamp(df_hourly.index.min()).normalize()
    inicio_dt = fecha_base + pd.DateOffset(days=d_ini - 1)
    fin_dt = fecha_base + pd.DateOffset(days=d_fin)
    recorte = df_hourly[(df_hourly.index >= inicio_dt) & (df_hourly.index < fin_dt)]
    return recorte if not recorte.empty else df_hourly

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def compute_threshold_probabilities(
    df_rango: pd.DataFrame,
    lstm_preds: np.ndarray,
    th_rain_mod: float = 10.0,
    th_rain_sev: float = 25.0,
    th_gust_mod: float = 60.0,
    th_gust_sev: float = 80.0,
) -> dict:
    if df_rango is None or df_rango.empty:
        return {}

    max_rain_h = float(df_rango["precipitation"].max())
    sum_rain = float(df_rango["precipitation"].sum())
    hrs_rain_mod = int((df_rango["precipitation"] >= th_rain_mod).sum())
    hrs_rain_sev = int((df_rango["precipitation"] >= th_rain_sev).sum())

    max_gust = float(df_rango["gust_kmh"].max())
    hrs_gust_mod = int((df_rango["gust_kmh"] >= th_gust_mod).sum())
    hrs_gust_sev = int((df_rango["gust_kmh"] >= th_gust_sev).sum())

    p_rain_mod = sigmoid((max_rain_h - th_rain_mod) / 3.5 + 0.35 * hrs_rain_mod - 0.4) * 100.0
    p_rain_sev = sigmoid((max_rain_h - th_rain_sev) / 5.0 + 0.50 * hrs_rain_sev - 1.1) * 100.0

    p_gust_mod = sigmoid((max_gust - th_gust_mod) / 7.5 + 0.25 * hrs_gust_mod - 0.3) * 100.0
    p_gust_sev = sigmoid((max_gust - th_gust_sev) / 8.5 + 0.40 * hrs_gust_sev - 1.0) * 100.0

    fav_sev = float(df_rango["sev"].max()) * 100.0
    fav_hail = float(df_rango["hail"].max()) * 100.0
    fav_tor = float(df_rango["tor"].max()) * 100.0

    lstm_cape_p90 = float(np.percentile(lstm_preds[:, 0], 90)) if len(lstm_preds) else 0.0
    lstm_shear_p90 = float(np.percentile(lstm_preds[:, 1], 90)) if len(lstm_preds) else 0.0
    boost_lstm = 1.15 if (lstm_cape_p90 > 1500 and lstm_shear_p90 > 20) else 1.0

    prob_sev_est = min(85.0, fav_sev * 0.65 * boost_lstm)
    prob_hail_est = min(70.0, fav_hail * 0.50 * boost_lstm)
    prob_tor_est = min(35.0, fav_tor * 0.28 * boost_lstm)

    return {
        "max_rain_h": max_rain_h,
        "sum_rain": sum_rain,
        "hrs_rain_mod": hrs_rain_mod,
        "hrs_rain_sev": hrs_rain_sev,
        "p_rain_mod": p_rain_mod,
        "p_rain_sev": p_rain_sev,
        "max_gust": max_gust,
        "hrs_gust_mod": hrs_gust_mod,
        "hrs_gust_sev": hrs_gust_sev,
        "p_gust_mod": p_gust_mod,
        "p_gust_sev": p_gust_sev,
        "fav_sev": fav_sev,
        "fav_hail": fav_hail,
        "fav_tor": fav_tor,
        "prob_sev_est": prob_sev_est,
        "prob_hail_est": prob_hail_est,
        "prob_tor_est": prob_tor_est,
        "boost_lstm": boost_lstm,
    }


# =====================================================================
# 4. Modelo Sísmico: Gutenberg-Richter + Poisson + Bootstrap
# =====================================================================
def estimate_mc(m: np.ndarray) -> float:
    if len(m) < 15:
        return float(np.min(m))
    bins = np.round(np.arange(m.min(), m.max() + 0.2, 0.1), 1)
    if len(bins) < 3:
        return float(np.median(m))
    cnt, _ = np.histogram(m, bins=np.append(bins, bins[-1] + 0.1) - 0.05)
    return float(bins[np.argmax(cnt)] + 0.2)


def decluster_gk(t_days: np.ndarray, lat: np.ndarray, lon: np.ndarray, mag: np.ndarray) -> np.ndarray:
    keep = np.ones(len(mag), dtype=bool)
    for i in np.argsort(-mag):
        if not keep[i]:
            continue
        M = mag[i]
        dist = 10 ** (0.1238 * M + 0.983)
        tw = 10 ** (0.032 * M + 2.7389) if M >= 6.5 else 10 ** (0.5409 * M - 0.547)
        mask = (
            (np.abs(t_days - t_days[i]) <= tw)
            & (haversine(lat[i], lon[i], lat, lon) <= dist)
            & (mag <= M)
        )
        mask[i] = False
        keep[mask] = False
    return keep


def b_value_aki_utsu(mags: np.ndarray, mc: float, dm: float = 0.1) -> float:
    denom = mags.mean() - (mc - dm / 2.0)
    if denom <= 0.05:
        return 1.0
    return math.log10(math.e) / denom


def compute_seismic_hazard(quakes: pd.DataFrame, start_dt, end_dt, decluster: bool = True):
    if quakes is None or len(quakes) < 15:
        return None

    q = quakes.sort_values("time").reset_index(drop=True)
    mc = estimate_mc(q["mag"].values)
    qc = q[q["mag"] >= mc].copy()
    if len(qc) < 10:
        mc = float(q["mag"].min())
        qc = q.copy()

    n_total_mc = len(qc)
    if decluster and len(qc) <= 8000:
        t_days = (qc["time"] - qc["time"].min()).dt.total_seconds().values / 86400.0
        keep = decluster_gk(t_days, qc["lat"].values, qc["lon"].values, qc["mag"].values)
        qd = qc[keep].copy()
    else:
        qd = qc.copy()

    mags = qd["mag"].values
    n = len(mags)
    if n < 8:
        return None

    yrs = max(1.0, (end_dt - start_dt).days / 365.25)
    b = b_value_aki_utsu(mags, mc)

    rng = np.random.default_rng(42)
    B = 400
    boot_samples = mags[rng.integers(0, n, (B, n))]
    denom_b = np.maximum(boot_samples.mean(axis=1) - (mc - 0.05), 0.08)
    bb = math.log10(math.e) / denom_b
    nb = rng.poisson(n, B)

    return {
        "mc": mc,
        "b": b,
        "n": n,
        "n_total": n_total_mc,
        "yrs": yrs,
        "bb": bb,
        "nb": nb,
        "qd": qd,
        "qc": qc,
        "q": q,
        "declustered": decluster,
    }


def seismic_exceedance_table(seis: dict, horizon_years: float, horizon_label: str) -> pd.DataFrame:
    rows = []
    for m in [4.5, 5.0, 5.5, 6.0, 6.5, 7.0]:
        if m < seis["mc"] - 0.2:
            continue
        lam = (seis["n"] / seis["yrs"]) * (10 ** (-seis["b"] * (m - seis["mc"])))
        lam_boot = (seis["nb"] / seis["yrs"]) * (10 ** (-seis["bb"] * (m - seis["mc"])))

        p_central = (1.0 - math.exp(-lam * horizon_years)) * 100.0
        p_boot = (1.0 - np.exp(-lam_boot * horizon_years)) * 100.0
        lo, hi = np.percentile(p_boot, [5, 95])
        retorno = (1.0 / lam) if lam > 0 else float("inf")

        rows.append({
            "Magnitud ≥": f"M {m:.1f}",
            f"Probabilidad ({horizon_label})": f"{p_central:.1f}%",
            "IC 90% (Bootstrap P5–P95)": f"{lo:.1f}% – {hi:.1f}%",
            "Período de Retorno (años)": f"{retorno:.1f}" if retorno < 5000 else "> 5000",
            "Extrapolado": "Sí" if m > seis["q"]["mag"].max() else "No",
        })
    return pd.DataFrame(rows)


# =====================================================================
# 5. Red Neuronal LSTM (Entrenamiento Histórico + Validación + MC)
# =====================================================================
BaseModel = nn.Module if HAS_TORCH else object


class LSTMPredictor(BaseModel):
    def __init__(self, input_size=5, hidden_size=32, num_layers=1, output_size=2):
        super().__init__()
        if HAS_TORCH:
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.dropout = nn.Dropout(0.15)
            self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


def run_lstm_with_uncertainty(
    df_with_history: pd.DataFrame,
    seq_len: int = 24,
    pred_horizon: int = 24,
    n_mc: int = 25,
    seed: int = 42,
):
    """
    Entrena la LSTM sobre la serie reciente (incluyendo historial) y evalúa error interno
    (MAE/RMSE en CAPE y Cizalla 0-6 km) antes de proyectar el horizonte futuro con P10-P90.
    """
    features = ["cape", "shear06", "shear01", "temperature_2m", "precipitation"]
    data = df_with_history[features].values
    max_vals = np.array([3000.0, 40.0, 20.0, 45.0, 30.0])
    norm_data = data / max_vals

    X, Y = [], []
    for i in range(len(norm_data) - seq_len - 1):
        X.append(norm_data[i : i + seq_len])
        Y.append(norm_data[i + seq_len, :2])

    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)
    rng = np.random.default_rng(seed)

    if HAS_TORCH and len(X) > 15:
        torch.manual_seed(seed)
        split_idx = max(10, int(len(X) * 0.8))
        tx_tr, ty_tr = torch.tensor(X[:split_idx]), torch.tensor(Y[:split_idx])
        tx_va, ty_va = torch.tensor(X[split_idx:]), torch.tensor(Y[split_idx:])

        model = LSTMPredictor(input_size=5, hidden_size=32, output_size=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.MSELoss()

        model.train()
        final_loss = 0.0
        for _ in range(45):
            optimizer.zero_grad()
            preds = model(tx_tr)
            loss = criterion(preds, ty_tr)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())

        model.eval()
        with torch.no_grad():
            val_pred_scaled = model(tx_va).numpy() * max_vals[:2]
            val_true_scaled = ty_va.numpy() * max_vals[:2]
            err = val_pred_scaled - val_true_scaled
            mae_cape = float(np.mean(np.abs(err[:, 0])))
            rmse_cape = float(np.sqrt(np.mean(err[:, 0] ** 2)))
            mae_shear = float(np.mean(np.abs(err[:, 1])))

        model.train()
        mc_runs = np.zeros((n_mc, pred_horizon, 2))
        for m_idx in range(n_mc):
            curr_seq = norm_data[-seq_len:].copy()
            for step in range(pred_horizon):
                inp = torch.tensor(curr_seq[np.newaxis, ...], dtype=torch.float32)
                with torch.no_grad():
                    pred = model(inp).numpy()[0]
                noise = rng.normal(0.0, 0.015 * (1.0 + step / max(1, pred_horizon)), size=2)
                pred_noisy = np.clip(pred + noise, 0.0, 1.2)
                mc_runs[m_idx, step] = pred_noisy
                next_step = np.append(pred_noisy, curr_seq[-1, 2:])
                curr_seq = np.vstack([curr_seq[1:], next_step])

        mc_runs = mc_runs * max_vals[:2]
        mc_runs[:, :, 0] = np.clip(mc_runs[:, :, 0], 0, 3500)
        mc_runs[:, :, 1] = np.clip(mc_runs[:, :, 1], 0, 50)

        return {
            "mean": mc_runs.mean(axis=0),
            "p10": np.percentile(mc_runs, 10, axis=0),
            "p90": np.percentile(mc_runs, 90, axis=0),
            "engine": "LSTM PyTorch + MC Dropout (Historial + Pronóstico)",
            "fallback": False,
            "n_samples": len(X),
            "train_loss": final_loss,
            "mae_cape": mae_cape,
            "rmse_cape": rmse_cape,
            "mae_shear": mae_shear,
        }

    mc_runs = np.zeros((n_mc, pred_horizon, 2))
    for m_idx in range(n_mc):
        c_val, s_val = float(data[-1, 0]), float(data[-1, 1])
        for step in range(pred_horizon):
            scale = 1.0 + 0.04 * step
            c_val = max(0.0, c_val * 0.92 + rng.normal(0, 55 * scale))
            s_val = max(0.0, s_val * 0.94 + rng.normal(0, 1.4 * scale))
            mc_runs[m_idx, step] = [c_val, s_val]

    return {
        "mean": mc_runs.mean(axis=0),
        "p10": np.percentile(mc_runs, 10, axis=0),
        "p90": np.percentile(mc_runs, 90, axis=0),
        "engine": "Autoregresivo Estocástico Reproducible (Fallback)",
        "fallback": True,
        "n_samples": len(X),
        "train_loss": None,
        "mae_cape": None,
        "rmse_cape": None,
        "mae_shear": None,
    }


def get_cached_lstm_forecast(
    cache_key: str,
    df_with_history: pd.DataFrame,
    seq_len: int,
    pred_horizon: int,
    force_retrain: bool = False,
) -> dict:
    if "lstm_cache_v4" not in st.session_state:
        st.session_state["lstm_cache_v4"] = {}
    if force_retrain or cache_key not in st.session_state["lstm_cache_v4"]:
        st.session_state["lstm_cache_v4"][cache_key] = run_lstm_with_uncertainty(
            df_with_history, seq_len=seq_len, pred_horizon=pred_horizon, seed=42
        )
    return st.session_state["lstm_cache_v4"][cache_key]


# =====================================================================
# 6. Interfaz Principal
# =====================================================================
st.subheader("🇦🇷 Riesgo de Tormentas Severas, Granizo, Tornados y Sismos en Argentina")
st.markdown("##### Probabilidades calibrables · Trazabilidad · LSTM con historial · INPRES / Sismosfera · Exportación CSV")

with st.sidebar:
    st.header(":material/settings: Configuración")
    query = st.text_input("Ciudad / Localidad en Argentina", "Mendoza")
    radius = st.slider("Radio de análisis sísmico (km)", 50, 600, 250, 50)
    years = st.slider("Años de catálogo sísmico", 5, 50, 25, 5)
    min_mag = st.select_slider("Magnitud mínima a descargar", [2.5, 3.0, 3.5, 4.0, 4.5], 3.5)
    decluster_opt = st.checkbox("Declusterizar sismos (Gardner-Knopoff)", True)
    use_github_repos = st.checkbox("Consultar repos GitHub (Sismos-Argentina / Sismosfera)", False)

    st.markdown("---")
    st.markdown("### :material/calendar_month: Rangos y Umbrales")
    clima_dias_rango = st.slider("Rango de pronóstico climático (días)", 1, 14, (1, 5))
    past_days_lstm = st.slider("Días históricos para entrenar LSTM", 3, 14, 7)
    lstm_horizonte_hs = st.slider("Horizonte de proyección LSTM (horas)", 6, 72, 24, step=6)

    th_rain_mod = st.slider("Umbral lluvia intensa (mm/h)", 5.0, 25.0, 10.0, 1.0)
    th_rain_sev = st.slider("Umbral lluvia torrencial (mm/h)", 15.0, 50.0, 25.0, 1.0)
    th_gust_mod = st.slider("Umbral ráfagas fuertes (km/h)", 45.0, 80.0, 60.0, 5.0)
    th_gust_sev = st.slider("Umbral ráfagas severas (km/h)", 70.0, 120.0, 80.0, 5.0)

    modo_sismo = st.radio("Unidad de ventana sísmica", ["Días (corto plazo)", "Años (mediano/largo plazo)"], horizontal=True)
    if modo_sismo == "Días (corto plazo)":
        sismo_dias = st.slider("Ventana sísmica (días)", 7, 365, 30)
        horizonte_anios_sismo = sismo_dias / 365.25
        etiqueta_horizonte_sismo = f"{sismo_dias} días"
    else:
        sismo_anios = st.slider("Ventana sísmica (años)", 1, 50, 5)
        horizonte_anios_sismo = float(sismo_anios)
        etiqueta_horizonte_sismo = f"{sismo_anios} año(s)"

    st.markdown("---")
    st.markdown("### :material/neurology: Control LSTM y Datos Locales")
    seq_hours = st.slider("Ventana de secuencia histórica (hs)", 12, 36, 24)
    force_retrain = st.button(":material/autorenew: Reentrenar modelo LSTM", width='stretch')
    uploaded_catalog = st.file_uploader("Subir CSV/JSON (INPRES / Sismosfera)", type=["csv", "json"])

try:
    places = geocode_argentina(query) if query.strip() else []
except Exception as e:
    st.error(f"Error de conexión en geocodificación: {e}")
    st.stop()

if not places:
    st.warning(":material/autorenew: No se encontraron resultados en Argentina para esa búsqueda.")
    st.stop()

labels = [
    f"{p['name']}, {p.get('admin1', 'Provincia')}, {p.get('admin2', '')}".rstrip(", ") + ", Argentina"
    for p in places
]
sel = st.sidebar.selectbox("Seleccionar localidad:", range(len(places)), format_func=lambda i: labels[i])
loc = places[sel]
lat, lon = float(loc["latitude"]), float(loc["longitude"])

dias_a_descargar = max(clima_dias_rango[1], 3)
series_con_hist = calculate_convective_features(
    get_forecast_with_history(lat, lon, forecast_days=dias_a_descargar, past_days=past_days_lstm)
)

now_local = pd.Timestamp.now(tz="America/Argentina/Buenos_Aires").tz_localize(None)
forecast_only = series_con_hist[series_con_hist.index >= now_local.normalize()]
if forecast_only.empty:
    forecast_only = series_con_hist

hourly = filtrar_rango_dias(forecast_only, clima_dias_rango[0], clima_dias_rango[1])

quakes_usgs, start_date, end_date = fetch_usgs_argentina(lat, lon, radius, years, min_mag)
catalog_parts = [quakes_usgs]
github_notes = []

if use_github_repos:
    quakes_gh, github_notes = fetch_github_seismic_repos()
    if not quakes_gh.empty:
        d_gh = haversine(lat, lon, quakes_gh["lat"].values, quakes_gh["lon"].values)
        catalog_parts.append(quakes_gh[(d_gh <= radius) & (quakes_gh["mag"] >= min_mag)])

quakes_local = parse_uploaded_seismic_file(uploaded_catalog)
if not quakes_local.empty:
    d_loc = haversine(lat, lon, quakes_local["lat"].values, quakes_local["lon"].values)
    catalog_parts.append(quakes_local[(d_loc <= radius) & (quakes_local["mag"] >= min_mag)])

quakes = (
    pd.concat(catalog_parts, ignore_index=True)
    .drop_duplicates(subset=["time", "lat", "lon", "mag"])
    .sort_values("time")
    .reset_index(drop=True)
)
if not quakes.empty:
    start_date = min(start_date, quakes["time"].min().to_pydatetime())
    end_date = max(end_date, quakes["time"].max().to_pydatetime())

data_sig = hashlib.md5(
    f"{lat:.3f}_{lon:.3f}_{dias_a_descargar}_{past_days_lstm}_{seq_hours}_{lstm_horizonte_hs}_{len(series_con_hist)}".encode()
).hexdigest()
lstm_res = get_cached_lstm_forecast(
    cache_key=data_sig,
    df_with_history=series_con_hist,
    seq_len=seq_hours,
    pred_horizon=lstm_horizonte_hs,
    force_retrain=force_retrain,
)

probs = compute_threshold_probabilities(
    hourly,
    lstm_res["mean"],
    th_rain_mod=th_rain_mod,
    th_rain_sev=th_rain_sev,
    th_gust_mod=th_gust_mod,
    th_gust_sev=th_gust_sev,
)
seis = compute_seismic_hazard(quakes, start_date, end_date, decluster=decluster_opt)

st.info(
    f":material/location_on: **Ubicación:** {labels[sel]} ({lat:.3f}° S, {lon:.3f}° W) · "
    f"**Pronóstico:** Días {clima_dias_rango[0]}–{clima_dias_rango[1]} ({len(hourly)} hs) · "
    f"**Historial LSTM:** {past_days_lstm} días · **Horizonte sísmico:** {etiqueta_horizonte_sismo}"
)

tab_prob, tab_dashboard, tab_ml_dl, tab_seismic, tab_audit = st.tabs([
    ":material/tactic: Probabilidades y Matriz de Riesgo",
    ":material/qr_code: Ingredientes Convectivos",
    ":material/cognition: Deep Learning (LSTM + Incertidumbre)",
    ":material/earthquake: Peligro Sísmico (INPRES / Sismosfera)",
    ":material/eye_tracking: Trazabilidad, Explicabilidad y Exportación",
])

# =====================================================================
# TAB 1: PROBABILIDADES + HEATMAP DIARIO
# =====================================================================
with tab_prob:
    st.subheader(f"Probabilidades de Excedencia · Días {clima_dias_rango[0]} a {clima_dias_rango[1]}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"🌧️ Lluvia ≥ {th_rain_mod:.0f} mm/h",
        f"{probs['p_rain_mod']:.1f}%",
        f"≥ {th_rain_sev:.0f} mm/h: {probs['p_rain_sev']:.1f}% · Acum: {probs['sum_rain']:.1f} mm",
    )
    c2.metric(
        f"💨 Ráfagas ≥ {th_gust_mod:.0f} km/h",
        f"{probs['p_gust_mod']:.1f}%",
        f"≥ {th_gust_sev:.0f} km/h: {probs['p_gust_sev']:.1f}% · Pico: {probs['max_gust']:.0f} km/h",
    )
    c3.metric(
        "⛈️ Tormenta severa / Granizo",
        f"{probs['prob_sev_est']:.1f}% prob.",
        f"Fav. ambiental: {probs['fav_sev']:.0f}% · Granizo: {probs['prob_hail_est']:.1f}%",
    )
    c4.metric(
        "🌪️ Entorno tornádico",
        f"{probs['prob_tor_est']:.1f}% prob.",
        f"Favorabilidad ambiental: {probs['fav_tor']:.0f}%",
    )

    df_umbrales = pd.DataFrame([
        {"Fenómeno / Umbral": f"Lluvia intensa (≥ {th_rain_mod:.0f} mm/h)", "Máximo Rango": f"{probs['max_rain_h']:.1f} mm/h", "Horas ≥ Umbral": probs["hrs_rain_mod"], "Favorabilidad": "—", "Probabilidad Estimada": f"{probs['p_rain_mod']:.1f}%"},
        {"Fenómeno / Umbral": f"Lluvia torrencial (≥ {th_rain_sev:.0f} mm/h)", "Máximo Rango": f"{probs['max_rain_h']:.1f} mm/h", "Horas ≥ Umbral": probs["hrs_rain_sev"], "Favorabilidad": "—", "Probabilidad Estimada": f"{probs['p_rain_sev']:.1f}%"},
        {"Fenómeno / Umbral": f"Ráfagas fuertes (≥ {th_gust_mod:.0f} km/h)", "Máximo Rango": f"{probs['max_gust']:.0f} km/h", "Horas ≥ Umbral": probs["hrs_gust_mod"], "Favorabilidad": "—", "Probabilidad Estimada": f"{probs['p_gust_mod']:.1f}%"},
        {"Fenómeno / Umbral": f"Ráfagas severas (≥ {th_gust_sev:.0f} km/h)", "Máximo Rango": f"{probs['max_gust']:.0f} km/h", "Horas ≥ Umbral": probs["hrs_gust_sev"], "Favorabilidad": "—", "Probabilidad Estimada": f"{probs['p_gust_sev']:.1f}%"},
        {"Fenómeno / Umbral": "Tormenta severa / Supercelda", "Máximo Rango": f"CAPE {hourly['cape'].max():.0f} J/kg", "Horas ≥ Umbral": int((hourly["sev"] >= 0.35).sum()), "Favorabilidad": f"{probs['fav_sev']:.0f}%", "Probabilidad Estimada": f"{probs['prob_sev_est']:.1f}%"},
        {"Fenómeno / Umbral": "Granizo dañino", "Máximo Rango": f"Cizalla {hourly['shear06'].max():.1f} m/s", "Horas ≥ Umbral": int((hourly["hail"] >= 0.25).sum()), "Favorabilidad": f"{probs['fav_hail']:.0f}%", "Probabilidad Estimada": f"{probs['prob_hail_est']:.1f}%"},
        {"Fenómeno / Umbral": "Entorno tornádico", "Máximo Rango": f"Cizalla 0–1 km {hourly['shear01'].max():.1f} m/s", "Horas ≥ Umbral": int((hourly["tor"] >= 0.10).sum()), "Favorabilidad": f"{probs['fav_tor']:.0f}%", "Probabilidad Estimada": f"{probs['prob_tor_est']:.1f}%"},
    ])
    st.dataframe(df_umbrales, hide_index=True, width='stretch')

    st.markdown("#### :material/grid_on: Matriz / Heatmap Diario de Riesgo (Día × Variable)")
    g = hourly.groupby(hourly.index.strftime("%Y-%m-%d (%a)"))
    daily_norm = pd.DataFrame({
        "Lluvia (intensidad)": np.clip(g["precipitation"].max() / max(1.0, th_rain_sev), 0, 1) * 100,
        "Ráfagas (km/h)": np.clip((g["gust_kmh"].max() - 35.0) / max(1.0, th_gust_sev - 35.0), 0, 1) * 100,
        "Tormenta Severa": g["sev"].max() * 100,
        "Granizo": g["hail"].max() * 100,
        "Tornado (ambiente)": g["tor"].max() * 100,
        "CAPE máx (norm.)": np.clip(g["cape"].max() / 2500.0, 0, 1) * 100,
        "Cizalla 0–6 km (norm.)": np.clip(g["shear06"].max() / 30.0, 0, 1) * 100,
    }).T

    daily_text = pd.DataFrame({
        "Lluvia (intensidad)": [f"{v:.1f} mm/h" for v in g["precipitation"].max()],
        "Ráfagas (km/h)": [f"{v:.0f} km/h" for v in g["gust_kmh"].max()],
        "Tormenta Severa": [f"{v*100:.0f}%" for v in g["sev"].max()],
        "Granizo": [f"{v*100:.0f}%" for v in g["hail"].max()],
        "Tornado (ambiente)": [f"{v*100:.0f}%" for v in g["tor"].max()],
        "CAPE máx (norm.)": [f"{v:.0f} J/kg" for v in g["cape"].max()],
        "Cizalla 0–6 km (norm.)": [f"{v:.1f} m/s" for v in g["shear06"].max()],
    }, index=daily_norm.columns).T

    fig_heat = go.Figure(
        data=go.Heatmap(
            z=daily_norm.values,
            x=daily_norm.columns.tolist(),
            y=daily_norm.index.tolist(),
            text=daily_text.values,
            texttemplate="%{text}",
            colorscale="YlOrRd",
            zmin=0,
            zmax=100,
            colorbar=dict(title="Índice (0–100)"),
            hovertemplate="<b>%{y}</b><br>Día: %{x}<br>Valor: %{text}<br>Nivel relativo: %{z:.0f}/100<extra></extra>",
        )
    )
    fig_heat.update_layout(
        title="<b>Intensidad Relativa Diaria por Fenómeno e Ingrediente</b>",
        xaxis_title="Fecha del Pronóstico",
        yaxis_title="Variable / Fenómeno",
        template="plotly_dark",
        height=390,
        margin=dict(l=160, r=30, t=60, b=50),
    )
    st.plotly_chart(fig_heat, width='stretch')
    st.markdown("#### 🌧️💨 Evolución Diaria: Precipitación Acumulada y Ráfagas Máximas")
    daily_rain_gust = pd.DataFrame({
        "Lluvia acumulada (mm)": g["precipitation"].sum(),
        "Ráfaga máxima (km/h)": g["gust_kmh"].max(),
    })
    fig_daily_rg = go.Figure()
    fig_daily_rg.add_trace(
        go.Bar(
            x=daily_rain_gust.index.tolist(),
            y=daily_rain_gust["Lluvia acumulada (mm)"].values,
            name="Lluvia acumulada (mm)",
            marker_color="#00B4D8",
            yaxis="y1",
        )
    )
    fig_daily_rg.add_trace(
        go.Scatter(
            x=daily_rain_gust.index.tolist(),
            y=daily_rain_gust["Ráfaga máxima (km/h)"].values,
            name="Ráfaga máxima (km/h)",
            mode="lines+markers",
            line=dict(color="#FF7B00", width=2.6),
            marker=dict(size=7),
            yaxis="y2",
        )
    )
    fig_daily_rg.add_hline(
        y=th_gust_mod,
        line_dash="dash",
        line_color="rgba(255, 193, 7, 0.75)",
        yref="y2",
        annotation_text=f"Umbral ráfaga fuerte ({th_gust_mod:.0f} km/h)",
        annotation_position="top left",
    )
    fig_daily_rg.update_layout(
        title="<b>Precipitación Acumulada Diaria vs. Ráfaga Máxima Diaria</b>",
        xaxis_title="Día del Pronóstico",
        yaxis=dict(title="Precipitación acumulada (mm)", side="left", rangemode="tozero"),
        yaxis2=dict(
            title="Ráfaga máxima (km/h)",
            side="right",
            overlaying="y",
            showgrid=False,
            rangemode="tozero",
        ),
        template="plotly_dark",
        height=400,
        margin=dict(l=65, r=65, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_daily_rg, width='stretch')


# =====================================================================
# TAB 2: INGREDIENTES CONVECTIVOS
# =====================================================================
with tab_dashboard:
    st.subheader(f"Ingredientes Horarios · Días {clima_dias_rango[0]} a {clima_dias_rango[1]}")
    col1, col2 = st.columns(2)
    with col1:
        fig_cape = go.Figure()
        fig_cape.add_trace(go.Scatter(x=hourly.index, y=hourly["cape"], mode="lines", name="CAPE (J/kg)", line=dict(color="#8A2BE2", width=2.5)))
        fig_cape.add_hrect(y0=0, y1=500, fillcolor="green", opacity=0.1, annotation_text="Estable (<500)", annotation_position="top left")
        fig_cape.add_hrect(y0=500, y1=1500, fillcolor="yellow", opacity=0.1, annotation_text="Moderado (500–1500)", annotation_position="top left")
        fig_cape.add_hrect(y0=1500, y1=3000, fillcolor="red", opacity=0.1, annotation_text="Alto (>1500 J/kg)", annotation_position="top left")
        fig_cape.update_layout(title="<b>Inestabilidad Atmosférica (CAPE)</b>", xaxis_title="Fecha y Hora", yaxis_title="CAPE (J/kg)", template="plotly_dark", height=420)
        st.plotly_chart(fig_cape, width='stretch')
    with col2:
        fig_shear = go.Figure()
        fig_shear.add_trace(go.Scatter(x=hourly.index, y=hourly["shear06"], mode="lines", name="Cizalla 0–6 km", line=dict(color="#00D2FF", width=2.2)))
        fig_shear.add_trace(go.Scatter(x=hourly.index, y=hourly["shear01"], mode="lines", name="Cizalla 0–1 km", line=dict(color="#9932CC", width=1.8)))
        fig_shear.add_hline(y=20, line_dash="dash", line_color="orange", annotation_text="Umbral Superceldas (>20 m/s)", annotation_position="top left")
        fig_shear.update_layout(title="<b>Cizalladura Vertical del Viento</b>", xaxis_title="Fecha y Hora", yaxis_title="Cizalladura (m/s)", template="plotly_dark", height=420)
        st.plotly_chart(fig_shear, width='stretch')

# =====================================================================
# TAB 3: DEEP LEARNING (LSTM + BANDA DE INCERTIDUMBRE)
# =====================================================================
with tab_ml_dl:
    st.subheader(f"🧠 Proyección con Banda de Incertidumbre: {lstm_res['engine']}")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE Validación Interna CAPE", f"{lstm_res['mae_cape']:.0f} J/kg" if lstm_res["mae_cape"] is not None else "N/A")
    m2.metric("RMSE Validación Interna CAPE", f"{lstm_res['rmse_cape']:.0f} J/kg" if lstm_res["rmse_cape"] is not None else "N/A")
    m3.metric("MAE Validación Interna Cizalla", f"{lstm_res['mae_shear']:.1f} m/s" if lstm_res["mae_shear"] is not None else "N/A")

    future_times = [series_con_hist.index[-1] + timedelta(hours=i + 1) for i in range(lstm_horizonte_hs)]
    hist_h = series_con_hist.tail(36)
    c_lstm1, c_lstm2 = st.columns(2)

    with c_lstm1:
        fig_lstm_cape = go.Figure()
        fig_lstm_cape.add_trace(go.Scatter(x=hist_h.index, y=hist_h["cape"], name="CAPE Reciente", line=dict(color="#8A2BE2", width=2)))
        fig_lstm_cape.add_trace(go.Scatter(
            x=future_times + future_times[::-1],
            y=np.concatenate([lstm_res["p90"][:, 0], lstm_res["p10"][:, 0][::-1]]),
            fill="toself", fillcolor="rgba(255, 0, 255, 0.18)", line=dict(color="rgba(255,255,255,0)"),
            name="Banda Incertidumbre (P10–P90)",
        ))
        fig_lstm_cape.add_trace(go.Scatter(x=future_times, y=lstm_res["mean"][:, 0], name="Proyección Media LSTM", line=dict(color="#FF00FF", width=2.8, dash="dash")))
        fig_lstm_cape.update_layout(title=f"<b>Proyección CAPE (+{lstm_horizonte_hs} hs) con Banda P10–P90</b>", xaxis_title="Fecha y Hora", yaxis_title="CAPE (J/kg)", template="plotly_dark", height=400)
        st.plotly_chart(fig_lstm_cape, width='stretch')

    with c_lstm2:
        fig_lstm_shear = go.Figure()
        fig_lstm_shear.add_trace(go.Scatter(x=hist_h.index, y=hist_h["shear06"], name="Cizalla 0–6 km Reciente", line=dict(color="#00D2FF", width=2)))
        fig_lstm_shear.add_trace(go.Scatter(
            x=future_times + future_times[::-1],
            y=np.concatenate([lstm_res["p90"][:, 1], lstm_res["p10"][:, 1][::-1]]),
            fill="toself", fillcolor="rgba(0, 210, 255, 0.18)", line=dict(color="rgba(255,255,255,0)"),
            name="Banda Incertidumbre (P10–P90)",
        ))
        fig_lstm_shear.add_trace(go.Scatter(x=future_times, y=lstm_res["mean"][:, 1], name="Proyección Media Cizalla", line=dict(color="#00FFAA", width=2.8, dash="dash")))
        fig_lstm_shear.add_hline(y=20, line_dash="dot", line_color="orange", annotation_text="Umbral 20 m/s")
        fig_lstm_shear.update_layout(title=f"<b>Proyección Cizalladura 0–6 km (+{lstm_horizonte_hs} hs) con Banda P10–P90</b>", xaxis_title="Fecha y Hora", yaxis_title="Cizalladura (m/s)", template="plotly_dark", height=400)
        st.plotly_chart(fig_lstm_shear, width='stretch')

# =====================================================================
# TAB 4: PELIGRO SÍSMICO
# =====================================================================
with tab_seismic:
    st.subheader(f"🌋 Análisis Sísmico en Argentina · Radio {radius} km · Horizonte {etiqueta_horizonte_sismo}")
    if seis is None:
        st.warning("Datos sísmicos insuficientes en este radio/magnitud para ajustar Gutenberg-Richter.")
    else:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Magnitud Completitud (Mc)", f"M {seis['mc']:.1f}")
        s2.metric("Valor b (Aki-Utsu)", f"{seis['b']:.2f}")
        s3.metric("Eventos Independientes", f"{seis['n']}", f"de {seis['n_total']} ≥ Mc")
        s4.metric("Evento Máximo", f"M {seis['q']['mag'].max():.1f}")

        df_seis_prob = seismic_exceedance_table(seis, horizonte_anios_sismo, etiqueta_horizonte_sismo)
        st.dataframe(df_seis_prob, hide_index=True, width='stretch')

        g1, g2 = st.columns(2)
        with g1:
            grid_m = np.round(np.arange(seis["mc"], seis["qd"]["mag"].max() + 0.05, 0.1), 1)
            obs_log = [np.log10(max(1, (seis["qd"]["mag"] >= m - 1e-9).sum())) for m in grid_m]
            fit_log = np.log10(seis["n"]) - seis["b"] * (grid_m - seis["mc"])
            fig_gr = go.Figure()
            fig_gr.add_trace(go.Scatter(x=grid_m, y=obs_log, mode="markers+lines", name="Observado log10(N ≥ M)", line=dict(color="#00D2FF")))
            fig_gr.add_trace(go.Scatter(x=grid_m, y=fit_log, mode="lines", name=f"Ajuste GR (b={seis['b']:.2f})", line=dict(color="#FF6B6B", dash="dash")))
            fig_gr.update_layout(title="<b>Curva Frecuencia–Magnitud (Gutenberg–Richter)</b>", xaxis_title="Magnitud (M)", yaxis_title="log10(N acumulado ≥ M)", template="plotly_dark", height=380)
            st.plotly_chart(fig_gr, width='stretch')
        with g2:
            fig_ts = px.scatter(
                seis["qc"], x="time", y="mag", color="depth", size="mag",
                color_continuous_scale="Plasma", hover_data=["place", "depth", "source"],
                title="<b>Serie Temporal Sísmica (Magnitud vs. Tiempo y Profundidad)</b>",
                labels={"time": "Fecha", "mag": "Magnitud (M)", "depth": "Profundidad (km)"},
            )
            fig_ts.update_layout(template="plotly_dark", height=380)
            st.plotly_chart(fig_ts, width='stretch')

        if hasattr(px, "scatter_map"):
            fig_map = px.scatter_map(
                seis["qc"], lat="lat", lon="lon", size="mag", color="depth",
                color_continuous_scale="Viridis", hover_name="place",
                hover_data=["mag", "depth", "time", "source"], zoom=5, map_style="carto-darkmatter",
                title=f"Sismos ≥ Mc ({seis['mc']:.1f}) dentro de {radius} km",
            )
            fig_map.update_layout(height=450)
        else:
            fig_map = px.scatter_mapbox(
                seis["qc"], lat="lat", lon="lon", size="mag", color="depth",
                color_continuous_scale="Viridis", hover_name="place",
                hover_data=["mag", "depth", "time", "source"], zoom=5,
                title=f"Sismos ≥ Mc ({seis['mc']:.1f}) dentro de {radius} km",
            )
            fig_map.update_layout(mapbox_style="carto-darkmatter", height=450)
        st.plotly_chart(fig_map, width='stretch')

# =====================================================================
# TAB 5: TRAZABILIDAD, EXPLICABILIDAD Y EXPORTACIÓN CSV
# =====================================================================
with tab_audit:
    st.subheader("🧾 Trazabilidad, Supuestos y Exportación de Resultados")

    st.markdown("#### Ficha de Explicabilidad y Pesos del Modelo")
    st.markdown(
        "* **Lluvia y ráfagas:** Función logística sobre la distancia al umbral configurado por el usuario y la cantidad de horas que superan ese umbral en el rango elegido.\n"
        "* **Tormenta severa / Granizo / Tornado:** Se distingue entre *favorabilidad ambiental* (índice físico 0–100% basado en CAPE, cizalladura 0–6 km y 0–1 km, LCL, CIN y nivel de congelación) y *probabilidad estimada* (escalada a ocurrencia puntual con factor `1.15x` si la proyección LSTM supera CAPE > 1500 J/kg y cizalla > 20 m/s).\n"
        "* **Sismicidad:** Ajuste Gutenberg–Richter (máxima verosimilitud Aki–Utsu) sobre catálogo declusterizado (Gardner–Knopoff) con proceso de Poisson e intervalo bootstrap P5–P95. No predice eventos puntuales."
    )

    fuentes_sismo = sorted(quakes["source"].unique().tolist()) if quakes is not None and not quakes.empty else ["Sin registros"]
    audit_rows = [
        {"Componente": "Localidad (Argentina)", "Detalle": f"{labels[sel]} ({lat:.4f}, {lon:.4f})"},
        {"Componente": "Serie Meteorológica Total", "Detalle": f"{len(series_con_hist)} hs ({past_days_lstm} días historial + {dias_a_descargar} días pronóstico)"},
        {"Componente": "Rango Pronóstico Analizado", "Detalle": f"Días {clima_dias_rango[0]}–{clima_dias_rango[1]} ({len(hourly)} hs)"},
        {"Componente": "Umbrales Clima Configurados", "Detalle": f"Lluvia {th_rain_mod}/{th_rain_sev} mm/h · Ráfagas {th_gust_mod}/{th_gust_sev} km/h"},
        {"Componente": "Motor Deep Learning", "Detalle": f"{lstm_res['engine']} · Muestras: {lstm_res['n_samples']} · Fallback: {'Sí' if lstm_res['fallback'] else 'No'}"},
        {"Componente": "Catálogo Sísmico", "Detalle": f"{len(quakes)} eventos · Fuentes: {', '.join(fuentes_sismo)}"},
        {"Componente": "Ajuste Gutenberg-Richter", "Detalle": f"Mc = {seis['mc']:.1f} · b = {seis['b']:.3f} · Eventos: {seis['n']}" if seis else "No ajustado"},
    ]
    if github_notes:
        audit_rows.append({"Componente": "Repositorios GitHub", "Detalle": " | ".join(github_notes)})

    df_audit = pd.DataFrame(audit_rows)
    st.dataframe(df_audit, hide_index=True, width='stretch')

    st.markdown("#### Exportar Tablas a CSV")
    exp1, exp2, exp3 = st.columns(3)
    with exp1:
        st.download_button(
            "⬇️ Descargar Umbrales Clima (CSV)",
            df_umbrales.to_csv(index=False).encode("utf-8"),
            file_name="umbrales_clima_argentina.csv",
            mime="text/csv",
            width='stretch',
        )
    with exp2:
        if seis is not None:
            st.download_button(
                "⬇️ Descargar Excedencia Sísmica (CSV)",
                df_seis_prob.to_csv(index=False).encode("utf-8"),
                file_name="excedencia_sismica_argentina.csv",
                mime="text/csv",
                width='stretch',
            )
    with exp3:
        st.download_button(
            "⬇️ Descargar Auditoría y Trazabilidad (CSV)",
            df_audit.to_csv(index=False).encode("utf-8"),
            file_name="auditoria_modelo_argentina.csv",
            mime="text/csv",
            width='stretch',
        )