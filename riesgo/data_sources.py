"""Descarga y limpieza de datos. Todas las funciones de red están cacheadas con Streamlit.

Fuentes: Open-Meteo (geocodificación, pronóstico, histórico), INPRES (vía GitHub), USGS,
Sismosfera (terremotos históricos) y NOAA (estaciones ISD y resúmenes diarios GSOD).
"""
import io
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import streamlit as st

from . import config as C
from .geo import canon_prov, haversine

HEADERS = {"User-Agent": C.USER_AGENT}


def _get(url, **kw):
    kw.setdefault("timeout", 60)
    kw.setdefault("headers", HEADERS)
    return requests.get(url, **kw)


# ----------------------------------------------------------------- Geocodificación
@st.cache_data(ttl=3600, show_spinner=False)
def geocode(q):
    """Busca localidades SOLO en Argentina (countryCode=AR + filtro de seguridad)."""
    r = _get(C.OPENMETEO_GEOCODING, params={"name": q, "count": 20, "language": "es",
                                            "format": "json", "countryCode": "AR"}, timeout=20)
    r.raise_for_status()
    return [p for p in r.json().get("results", []) if p.get("country_code", "AR") == "AR"]


# ----------------------------------------------------------------- Pronóstico
def _hourly_df(js):
    df = pd.DataFrame(js["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


@st.cache_data(ttl=1800, show_spinner="Descargando pronóstico...")
def get_forecast(lat, lon, days, models=()):
    """Pronóstico horario. Con varios modelos las columnas llevan sufijo _<modelo>."""
    params = {"latitude": lat, "longitude": lon, "hourly": ",".join(C.HOURLY),
              "forecast_days": days, "timezone": "auto", "wind_speed_unit": "ms"}
    if models:
        params["models"] = ",".join(models)
    r = _get(C.OPENMETEO_FORECAST, params=params, timeout=40)
    if r.status_code != 200:
        raise RuntimeError(f"Open-Meteo respondió {r.status_code}: {r.text[:200]}")
    return _hourly_df(r.json())


@st.cache_data(ttl=86400, show_spinner="Descargando histórico 2022 → hoy (puede tardar)...")
def get_hist_weather(lat, lon):
    """Pronósticos archivados (ingredientes) + reanálisis ERA5 (precipitación y ráfagas diarias)."""
    end = (datetime.now(timezone.utc) - timedelta(days=6)).strftime("%Y-%m-%d")
    common = {"latitude": lat, "longitude": lon, "start_date": "2022-01-01", "end_date": end,
              "timezone": "auto", "wind_speed_unit": "ms"}
    h = _get(C.OPENMETEO_HIST_FORECAST, params={**common, "hourly": ",".join(C.HOURLY)}, timeout=240)
    a = _get(C.OPENMETEO_ARCHIVE, params={**common, "daily": "precipitation_sum,wind_gusts_10m_max"},
             timeout=120)
    for r in (h, a):
        if r.status_code != 200:
            raise RuntimeError(f"Open-Meteo histórico respondió {r.status_code}: {r.text[:200]}")
    obs = pd.DataFrame(a.json()["daily"])
    obs["time"] = pd.to_datetime(obs["time"])
    return _hourly_df(h.json()), obs.set_index("time")


# ----------------------------------------------------------------- Sismología
@st.cache_data(ttl=6 * 3600, show_spinner="Descargando catálogo INPRES...")
def load_inpres():
    """Catálogo INPRES (mirror en GitHub). Normaliza fecha, profundidad ('207 Km') y provincia."""
    last = None
    for u in C.INPRES_URLS:
        try:
            r = _get(u, timeout=90)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.content.decode("utf-8", errors="replace")))
            break
        except Exception as e:  # noqa: BLE001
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
    r = _get(C.USGS_QUERY, params={
        "format": "geojson", "latitude": lat, "longitude": lon, "maxradiuskm": radius_km,
        "minmagnitude": min_mag, "starttime": start.strftime("%Y-%m-%d"),
        "endtime": end.strftime("%Y-%m-%d"), "eventtype": "earthquake",
        "orderby": "time", "limit": 20000})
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
    """Terremotos históricos verificados (Sismosfera)."""
    r = _get(C.HIST_URL, timeout=30)
    r.raise_for_status()
    return pd.DataFrame(json.loads(r.text))


# ----------------------------------------------------------------- NOAA: estaciones y GSOD
@st.cache_data(ttl=7 * 86400, show_spinner="Consultando estaciones NOAA...")
def isd_stations_ar():
    """Estaciones argentinas del inventario ISD de NOAA (las del SMN llegan por la red GTS)."""
    r = _get(C.ISD_HISTORY_URL, timeout=90)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    df = df[df["CTRY"] == "AR"].copy()
    df["lat"] = pd.to_numeric(df["LAT"], errors="coerce")
    df["lon"] = pd.to_numeric(df["LON"], errors="coerce")
    df["end"] = pd.to_datetime(df["END"], format="%Y%m%d", errors="coerce")
    df["id"] = df["USAF"].str.zfill(6) + df["WBAN"].str.zfill(5)
    df["name"] = df["STATION NAME"].str.title()
    return df.dropna(subset=["lat", "lon"])[["id", "name", "lat", "lon", "end"]].reset_index(drop=True)


def nearest_stations(stations, lat, lon, radius_km, since="2022-01-01"):
    d = stations.copy()
    d["dist_km"] = haversine(lat, lon, d["lat"].values, d["lon"].values)
    d = d[(d["dist_km"] <= radius_km) & (d["end"] >= pd.Timestamp(since))]
    return d.sort_values("dist_km").reset_index(drop=True)


@st.cache_data(ttl=86400, show_spinner="Descargando GSOD de NOAA...")
def load_gsod(station_ids, y0, y1):
    """Resumen diario GSOD: indicadores de granizo (H) y tormenta eléctrica (T) por estación."""
    frames = []
    for sid in station_ids:
        for y in range(y0, y1 + 1):
            try:
                r = _get(C.GSOD_URL.format(year=y, station=sid), timeout=40)
            except requests.RequestException:
                continue
            if r.status_code != 200:
                continue
            df = pd.read_csv(io.StringIO(r.text), dtype={"FRSHTT": str})
            df["FRSHTT"] = df["FRSHTT"].fillna("000000").str.zfill(6)
            frames.append(pd.DataFrame({
                "date": pd.to_datetime(df["DATE"]), "station": sid,
                "name": df.get("NAME", sid), "lat": df.get("LATITUDE"), "lon": df.get("LONGITUDE"),
                "hail": df["FRSHTT"].str[3] == "1", "thunder": df["FRSHTT"].str[4] == "1"}))
    if not frames:
        return pd.DataFrame(columns=["date", "station", "name", "lat", "lon", "hail", "thunder"])
    return pd.concat(frames, ignore_index=True)
