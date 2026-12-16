"""Calibración del índice de granizo con reportes reales (CSV de SAMHI/DCC/otros) o NOAA GSOD.

Idea: ¿los días con granizo reportado cerca de la ubicación se distinguen por sus ingredientes
(CAPE, cizalladura, SRH, nivel de congelación...)? Se compara, con validación cronológica:
  1. climatología (frecuencia histórica),
  2. el índice heurístico actual recalibrado (Platt),
  3. regresión logística y 4. Gradient Boosting sobre los ingredientes.
Advertencia metodológica: "sin reporte" no equivale a "sin granizo" (sesgo hacia zonas pobladas).
"""
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd

from .geo import haversine
from .metrics import best_threshold, contingency, reliability_table, score_probs
from .ml_weather import make_clf

M_CLIM, M_SEAS, M_HEUR, M_LOGIT, M_HGB = (
    "Climatología (frecuencia histórica)", "Climatología estacional (por mes)",
    "Índice heurístico recalibrado", "Logística (ingredientes)", "Gradient Boosting (ingredientes)")
HAIL_MODELS = [M_CLIM, M_SEAS, M_HEUR, M_LOGIT, M_HGB]


def _month_rates(idx_tr, y_tr, base, k=10):
    """Frecuencia por mes suavizada hacia la base (k = peso de la base, en días)."""
    d = pd.DataFrame({"m": idx_tr.month, "y": y_tr})
    g = d.groupby("m")["y"].agg(["sum", "count"])
    return ((g["sum"] + k * base) / (g["count"] + k)).to_dict()
ALIASES = {"date": ["fecha", "date", "fecha_hora", "datetime", "time", "fecha_evento", "dia"],
           "lat": ["lat", "latitud", "latitude", "y"],
           "lon": ["lon", "lng", "long", "longitud", "longitude", "x"],
           "tipo": ["tipo", "type", "fenomeno", "hazard", "evento", "event_type", "categoria"]}


def _slug(c):
    c = unicodedata.normalize("NFKD", str(c)).encode("ascii", "ignore").decode().lower().strip()
    return re.sub(r"[^a-z0-9_]+", "_", c).strip("_")


def parse_reports(df):
    """Estandariza un CSV de reportes. Devuelve (DataFrame[date, lat, lon, tipo], avisos)."""
    cols = {_slug(c): c for c in df.columns}
    pick = {}
    for key, names in ALIASES.items():
        for n in names:
            if n in cols:
                pick[key] = cols[n]
                break
    missing = [k for k in ("date", "lat", "lon") if k not in pick]
    if missing:
        raise ValueError("No encuentro las columnas: " + ", ".join(missing)
                         + ". Se esperan nombres como fecha, lat/latitud, lon/longitud.")
    out = pd.DataFrame({
        "date": pd.to_datetime(df[pick["date"]], errors="coerce", dayfirst=True),
        "lat": pd.to_numeric(df[pick["lat"]], errors="coerce"),
        "lon": pd.to_numeric(df[pick["lon"]], errors="coerce"),
        "tipo": (df[pick["tipo"]].astype(str).str.lower().str.strip() if "tipo" in pick else "granizo")})
    n0 = len(out)
    out = out.dropna(subset=["date", "lat", "lon"])
    if out["date"].dt.tz is not None:
        out["date"] = out["date"].dt.tz_convert(None)
    out["date"] = out["date"].dt.normalize()
    warns = []
    if len(out) < n0:
        warns.append(f"Se descartaron {n0 - len(out)} filas sin fecha o coordenadas válidas.")
    return out.reset_index(drop=True), warns


def reports_to_labels(reports, lat, lon, radius_km, days, types=None):
    """1 = hubo ≥1 reporte a ≤ radius_km ese día; 0 = día dentro del periodo cubierto sin reporte;
    NaN = fuera del periodo que cubre el archivo (no se sabe)."""
    cover = (days >= reports["date"].min()) & (days <= reports["date"].max())
    r = reports if not types else reports[reports["tipo"].isin(types)]
    near = r[haversine(lat, lon, r["lat"].values, r["lon"].values) <= radius_km]
    y = pd.Series(np.where(cover, 0.0, np.nan), index=days)
    pos = days.intersection(pd.DatetimeIndex(near["date"].unique()))
    y.loc[pos] = 1.0
    return y


def gsod_to_labels(gsod, flag, lat, lon, radius_km, days):
    """Etiqueta por estaciones NOAA: 1 si alguna estación cercana marcó el fenómeno ese día,
    0 si hubo observación sin marca, NaN si no hubo observación."""
    g = gsod.dropna(subset=["lat", "lon"])
    g = g[haversine(lat, lon, g["lat"].astype(float).values, g["lon"].astype(float).values) <= radius_km]
    daily = g.groupby("date")[flag].max()
    y = pd.Series(np.nan, index=days)
    common = days.intersection(daily.index)
    y.loc[common] = daily.loc[common].astype(float).values
    return y


def calibrate_hail(feats, heur, y, test_frac=0.3, months=None, min_pos=8,
                   fc_feats=None, fc_heur=None):
    """Entrena/evalúa los modelos de granizo y (opcional) pronostica con el mejor."""
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    d = feats.copy()
    d["_heur"], d["_y"] = heur, y
    d = d.dropna(subset=["_y"]).dropna()
    if months:
        d = d[d.index.month.isin(months)]
    n = len(d)
    info = {"n_days": n, "ok": False}
    if n < 60:
        info["reason"] = f"Solo {n} días etiquetados: insuficiente."
        return info
    cut = int(n * (1 - test_frac))
    tr, te = d.iloc[:cut - 1], d.iloc[cut:]
    ytr, yte = tr["_y"].astype(int).values, te["_y"].astype(int).values
    info.update(pos_tr=int(ytr.sum()), pos_te=int(yte.sum()), n_tr=len(tr), n_te=len(te),
                base_tr=float(ytr.mean()), base_te=float(yte.mean()))
    if ytr.sum() < min_pos or yte.sum() < min_pos:
        info["reason"] = (f"Pocos días con evento (entrenamiento {int(ytr.sum())}, test {int(yte.sum())}; "
                          f"mínimo {min_pos}). Amplía el radio, el periodo o usa un fenómeno más frecuente.")
        return info
    cols = [c for c in d.columns if not c.startswith("_")]
    base = ytr.mean()
    b0 = np.mean((yte - base) ** 2)
    preds_te, preds_tr, fitted = {}, {}, {}
    preds_te[M_CLIM], preds_tr[M_CLIM] = np.full(len(te), base), np.full(len(tr), base)
    mr = _month_rates(tr.index, ytr, base)
    preds_te[M_SEAS] = np.array([mr.get(m, base) for m in te.index.month])
    preds_tr[M_SEAS] = np.array([mr.get(m, base) for m in tr.index.month])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegression(max_iter=2000).fit(tr[["_heur"]], ytr)
        preds_te[M_HEUR], preds_tr[M_HEUR] = (m.predict_proba(te[["_heur"]])[:, 1],
                                              m.predict_proba(tr[["_heur"]])[:, 1])
        for name, kind in [(M_LOGIT, "logit"), (M_HGB, "hgb")]:
            mm = make_clf(kind).fit(tr[cols], ytr)
            preds_te[name], preds_tr[name] = mm.predict_proba(te[cols])[:, 1], mm.predict_proba(tr[cols])[:, 1]
            fitted[name] = mm
    rows = []
    for name in HAIL_MODELS:
        b, bss, auc = score_probs(yte, preds_te[name], b0)
        rows.append({"Modelo": name, "Brier": round(b, 4), "BSS vs climatología": round(bss, 3),
                     "AUC": round(auc, 3) if not np.isnan(auc) else np.nan})
    met = pd.DataFrame(rows)
    best = met.loc[met["BSS vs climatología"].idxmax(), "Modelo"]
    skill = float(met["BSS vs climatología"].max())
    info.update(ok=True, metrics=met, best=best, skill=skill,
                raw_auc=float(score_probs(yte, te["_heur"].values, b0)[2]))
    if skill > 0 and best != M_CLIM:
        info["rel"] = reliability_table(yte, preds_te[best])
        thr = best_threshold(ytr, preds_tr[best])
        info["cont"] = {**contingency(yte, preds_te[best], thr), "umbral": thr}
        if best in fitted:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pi = permutation_importance(fitted[best], te[cols], yte, scoring="roc_auc",
                                            n_repeats=15, random_state=0)
            info["importance"] = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False).head(8)
    # Pronóstico con el mejor modelo reentrenado con todo; si no hay habilidad → climatología
    if fc_feats is not None:
        yall = d["_y"].astype(int).values
        if skill > 0 and best != M_CLIM:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if best == M_SEAS:
                    mr_all = _month_rates(d.index, yall, yall.mean())
                    p = np.array([mr_all.get(m, yall.mean()) for m in fc_feats.index.month])
                elif best == M_HEUR:
                    mm = LogisticRegression(max_iter=2000).fit(d[["_heur"]], yall)
                    p = mm.predict_proba(pd.DataFrame({"_heur": fc_heur.reindex(fc_feats.index).fillna(0)}))[:, 1]
                else:
                    kind = "logit" if best == M_LOGIT else "hgb"
                    mm = make_clf(kind).fit(d[cols], yall)
                    p = mm.predict_proba(fc_feats.reindex(columns=cols).fillna(0))[:, 1]
        else:
            p = np.full(len(fc_feats), yall.mean())
        info["forecast"] = pd.Series(p, index=fc_feats.index, name="Probabilidad")
    return info
