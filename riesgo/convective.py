"""Modelo convectivo por ingredientes: perfil de viento, helicidad (SRH), STP e índices.

Ingredientes de una tormenta severa:  energía (CAPE)  +  organización (cizalladura, SRH)
+  humedad en capas bajas (LCL)  +  un disparador  −  una tapa que lo frene (CIN).

Mejoras respecto de versiones anteriores
- Los vientos se interpolan a alturas SOBRE EL SUELO usando la presión de superficie. En sitios
  elevados (Mendoza ~750 m, Salta ~1.200 m) el nivel de 925 hPa está bajo tierra y sus valores
  son extrapolaciones sin significado físico: aquí se descartan.
- Helicidad relativa a la tormenta (SRH) con movimiento de Bunkers, adaptada al hemisferio sur
  (la supercélula dominante rota en sentido horario, es decir "espejo" del hemisferio norte).
- STP de capa fija (Thompson et al., 2003) como base del índice de tornado.
"""
import numpy as np
import pandas as pd

from .config import HOURLY, LABELS, LEVELS, TH

Z_GRID = np.array([0, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000], float)
KAPPA = 287.05 * 0.0065 / 9.80665          # exponente de la atmósfera estándar (≈0,19)
_trapz = getattr(np, "trapezoid", None) or np.trapz


def uv_from_dir(speed, direction):
    """Componentes (u, v) a partir de rapidez y dirección meteorológica (de dónde sopla)."""
    th = np.deg2rad(np.asarray(direction, float))
    s = np.asarray(speed, float)
    return -s * np.sin(th), -s * np.cos(th)


def ensure_columns(df):
    """Agrega como NaN las variables ausentes para que el cálculo no falle."""
    for c in HOURLY:
        if c not in df.columns:
            df[c] = np.nan
    return df


def wind_profiles(df):
    """Perfil de viento (u, v) en alturas AGL de Z_GRID usando solo niveles sobre el suelo.

    Devuelve (U, V, ok) con U, V de forma (n_horas, len(Z_GRID)) y ok = fila con perfil válido.
    """
    n = len(df)
    ps = df["surface_pressure"].to_numpy(float)
    t0 = df["temperature_2m"].to_numpy(float) + 273.15
    u0, v0 = uv_from_dir(df["wind_speed_10m"], df["wind_direction_10m"])
    lev = np.array(LEVELS, float)
    lu = np.column_stack([uv_from_dir(df[f"wind_speed_{lv}hPa"], df[f"wind_direction_{lv}hPa"])[0]
                          for lv in LEVELS])
    lv_ = np.column_stack([uv_from_dir(df[f"wind_speed_{lv}hPa"], df[f"wind_direction_{lv}hPa"])[1]
                           for lv in LEVELS])
    U = np.full((n, len(Z_GRID)), np.nan)
    V = np.full_like(U, np.nan)
    ok = np.zeros(n, bool)
    for i in range(n):
        if np.isnan(ps[i]) or np.isnan(t0[i]) or np.isnan(u0[i]) or np.isnan(v0[i]):
            continue
        m = (lev < ps[i] - 25) & ~np.isnan(lu[i]) & ~np.isnan(lv_[i])   # solo niveles sobre el suelo
        if m.sum() < 3:
            continue
        p = np.r_[ps[i], lev[m]]
        z = t0[i] / 0.0065 * (1 - (p / ps[i]) ** KAPPA)               # altura AGL de cada nivel
        U[i] = np.interp(Z_GRID, z, np.r_[u0[i], lu[i][m]])
        V[i] = np.interp(Z_GRID, z, np.r_[v0[i], lv_[i][m]])
        ok[i] = True
    return U, V, ok


def helicity_and_shear(U, V, hemi=-1.0):
    """Cizalladura 0-1 y 0-6 km (m/s) y SRH 0-1 / 0-3 km (m²/s²).

    hemi = -1 en el hemisferio sur: se refleja v para reutilizar la fórmula del hemisferio norte
    (equivale a usar el movimiento de la tormenta 'izquierda' y rotación ciclónica horaria).
    """
    V = hemi * V
    hi = {z: int(np.where(Z_GRID == z)[0][0]) for z in (0, 1000, 3000, 5000, 6000)}
    shear06 = np.hypot(U[:, hi[6000]] - U[:, 0], V[:, hi[6000]] - V[:, 0])
    shear01 = np.hypot(U[:, hi[1000]] - U[:, 0], V[:, hi[1000]] - V[:, 0])
    m6 = Z_GRID <= 6000
    um = _trapz(U[:, m6], Z_GRID[m6], axis=1) / 6000.0
    vm = _trapz(V[:, m6], Z_GRID[m6], axis=1) / 6000.0
    su = U[:, [hi[5000], hi[6000]]].mean(axis=1) - U[:, [0, 1, 2]].mean(axis=1)
    sv = V[:, [hi[5000], hi[6000]]].mean(axis=1) - V[:, [0, 1, 2]].mean(axis=1)
    mag = np.hypot(su, sv)
    k = np.where(mag > 0.1, 7.5 / np.maximum(mag, 1e-9), 0.0)     # Bunkers: 7,5 m/s a la derecha
    cx, cy = um + k * sv, vm - k * su

    def srh(top):
        idx = np.where(Z_GRID <= top)[0]
        s = np.zeros(len(U))
        for a, b in zip(idx[:-1], idx[1:]):
            s += (U[:, b] - cx) * (V[:, a] - cy) - (U[:, a] - cx) * (V[:, b] - cy)
        return s
    return shear01, shear06, srh(1000), srh(3000)


def stp_fixed_layer(cape, lcl, srh01, shear06, cin_abs):
    """Significant Tornado Parameter de capa fija (aprox.). ≥1 = ambiente favorable a tornados fuertes."""
    lcl_t = np.clip((2000 - lcl) / 1000, 0, 1)
    sh_t = np.where(shear06 < 12.5, 0.0, np.minimum(shear06, 30.0) / 20.0)
    cin_t = np.clip((200 - cin_abs) / 150, 0, 1)
    return np.maximum((cape / 1500.0) * lcl_t * (srh01 / 150.0) * sh_t * cin_t, 0.0)


def convective_indices(df, lat):
    """Calcula ingredientes e índices horarios. Devuelve (DataFrame, hay_perfil_de_viento)."""
    d = ensure_columns(df.copy())
    U, V, ok = wind_profiles(d)
    has_profile = ok.mean() > 0.5
    if has_profile:
        s01, s06, h01, h03 = helicity_and_shear(U, V, -1.0 if lat < 0 else 1.0)
    else:
        s01 = s06 = h01 = h03 = np.full(len(d), np.nan)
    d["shear01"], d["shear06"], d["srh01"], d["srh03"] = s01, s06, h01, h03
    for c in ["shear01", "shear06", "srh01", "srh03"]:
        d[c] = d[c].fillna(0)
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
        d["lifted_index"] = pd.to_numeric(d["lifted_index"], errors="coerce").fillna(0)
    for c in ["cape", "convective_inhibition", "precipitation", "wind_gusts_10m"]:
        d[c] = d[c].fillna(0)
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
        d["lifted_index"] = pd.to_numeric(d["lifted_index"], errors="coerce").fillna(0)
    d["freezing_level_height"] = d["freezing_level_height"].fillna(4000)
    d["lifted_index"] = d["lifted_index"].fillna(0)
    cin = d["convective_inhibition"].abs()
    cap_f = np.exp(-np.maximum(cin - 25, 0) / 100)                 # la tapa frena la convección
    trig = np.where(d["precipitation"] > 0.1, 1.0, 0.6)            # el modelo ya dispara precipitación
    d["lcl"] = 125 * (d["temperature_2m"] - d["dew_point_2m"]).clip(lower=0)
    inst = np.clip(d["cape"] / 2500, 0, 1)
    d["sev"] = inst * (0.35 + 0.65 * np.clip(d["shear06"] / 25, 0, 1)) * cap_f * trig
    d["hail"] = (np.clip(d["cape"] / 2000, 0, 1) * np.clip(d["shear06"] / 20, 0, 1)
                 * np.clip((5200 - d["freezing_level_height"]) / 2500, 0.2, 1) * cap_f * trig)
    d["stp"] = stp_fixed_layer(d["cape"], d["lcl"], d["srh01"], d["shear06"], cin)
    d["tor"] = np.clip(d["stp"] / 1.5, 0, 1) * trig
    return d, has_profile


def daily_summary(h):
    """Resumen diario (máximos horarios) y índices de lluvia y viento."""
    g = h.groupby(h.index.date)
    d = pd.DataFrame({"cape": g["cape"].max(), "shear06": g["shear06"].max(),
                      "srh01": g["srh01"].max(), "stp": g["stp"].max(),
                      "gust": g["wind_gusts_10m"].max() * 3.6,
                      "rain": g["precipitation"].sum(), "rain_h": g["precipitation"].max(),
                      "sev": g["sev"].max(), "hail": g["hail"].max(), "tor": g["tor"].max()})
    d["rain_i"] = np.maximum(np.clip(d["rain"] / 80, 0, 1), np.clip(d["rain_h"] / 30, 0, 1))
    d["wind_i"] = np.clip((d["gust"] - 40) / 80, 0, 1)
    return d


def category(x, key):
    """Etiqueta de semáforo para un índice 0-1."""
    return LABELS[sum(x >= t for t in TH[key])]


def split_models(df, models):
    """Separa la respuesta multi-modelo de Open-Meteo (columnas con sufijo _<modelo>)."""
    out = {}
    for m in models:
        cols = {c[: -len(m) - 1]: df[c] for c in df.columns if c.endswith("_" + m)}
        if cols:
            out[m] = pd.DataFrame(cols, index=df.index)
    if not out and models:
        out[models[0]] = df
    return out
