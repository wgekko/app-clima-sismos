"""Sismología estadística: Gutenberg-Richter, declusterizado, probabilidades, réplicas y ML."""
import math
import warnings

import numpy as np
import pandas as pd

from .geo import haversine


# ----------------------------------------------------------------- Estadística básica
def estimate_mc(m):
    """Magnitud de completitud por máxima curvatura (+0,2 de corrección)."""
    bins = np.round(np.arange(m.min(), m.max() + 0.2, 0.1), 1)
    cnt, _ = np.histogram(m, bins=np.append(bins, bins[-1] + 0.1) - 0.05)
    return float(bins[np.argmax(cnt)] + 0.2)


def b_value(mags, mc, dm=0.1):
    """Valor b por máxima verosimilitud (Aki-Utsu)."""
    return math.log10(math.e) / (mags.mean() - (mc - dm / 2))


def decluster_gk(t_days, lat, lon, mag, min_main=4.0):
    """Declusterizado Gardner-Knopoff (1974). Requiere `t_days` ordenado ascendentemente.

    Solo los eventos >= min_main actúan como principales (eficiente en catálogos grandes).
    """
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


def pois_cdf(k, mu):
    if mu <= 0:
        return 1.0
    return min(1.0, sum(math.exp(-mu + i * math.log(mu) - math.lgamma(i + 1)) for i in range(int(k) + 1)))


def rj_aftershock_prob(mm, thr, t1, t2, a=-1.67, b=0.91, p=1.08, c=0.05):
    """Probabilidad de ≥1 réplica M≥thr entre t1 y t2 días (Reasenberg-Jones, parámetros genéricos)."""
    k = 10 ** (a + b * (mm - thr))
    return 1 - math.exp(-k * ((t1 + c) ** (1 - p) - (t2 + c) ** (1 - p)) / (p - 1))


# ----------------------------------------------------------------- Ajuste completo
def fit_gutenberg_richter(cat_df, cat_start, cat_end, declus=True, fit_opt="Auto", seed=0):
    """Ajuste G-R sobre un catálogo (columnas time, lat, lon, mag). Devuelve dict o None."""
    if cat_df is None or len(cat_df) < 30:
        return None
    mc = estimate_mc(cat_df["mag"].values)
    qc = cat_df[cat_df["mag"] >= mc].copy()
    n_total = len(qc)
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
    if n < 20:
        return None
    yrs = (cat_end - cat_start).total_seconds() / (365.25 * 86400)
    rng = np.random.default_rng(seed)
    bb = math.log10(math.e) / (mags[rng.integers(0, n, (300, n))].mean(axis=1) - (mfit - 0.05))
    return dict(mc=mfit, mc_cat=mc, b=b_value(mags, mfit), n=n, n_total=n_total, yrs=yrs,
                bb=bb, nb=rng.poisson(n, 300), qd=qf, qc=qc)


def rate(s, m):
    """Tasa anual de sismos principales >= m (modelo G-R)."""
    return s["n"] / s["yrs"] * 10 ** (-s["b"] * (m - s["mc"]))


def rate_boot(s, m):
    return s["nb"] / s["yrs"] * 10 ** (-s["bb"] * (m - s["mc"]))


HORIZONS = {"30 días": 30 / 365.25, "1 año": 1, "10 años": 10, "50 años": 50}


def probability_table(s, max_catalog_mag, mags=(5.0, 5.5, 6.0, 6.5, 7.0)):
    """Tabla de probabilidades de excedencia con intervalos bootstrap del 90%."""
    rows = []
    for m in mags:
        if m < s["mc"]:
            continue
        lam, lb = rate(s, m), rate_boot(s, m)
        row = {"Magnitud ≥": m, "Observados": int((s["qd"]["mag"] >= m - 1e-9).sum()),
               "Retorno (años)": round(1 / lam, 1)}
        for name, T in HORIZONS.items():
            p = 1 - math.exp(-lam * T)
            lo, hi = np.percentile(1 - np.exp(-lb * T), [5, 95])
            row[name] = f"{p * 100:.1f}% ({lo * 100:.0f}-{hi * 100:.0f})"
        row["Extrapolado"] = "sí" if m > max_catalog_mag else "no"
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- ML sísmico (laboratorio)
def seismic_dataset(q, t_start, t_end, Mt, H, win=730, Mas=4.0, p=1.1, c=0.02):
    """Serie diaria de características (SOLO pasado) y objetivo y_t = ≥1 sismo M≥Mt en (t, t+H]."""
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
    rate_ = (cs[idx + 1] - cs[lo]) / np.maximum(idx + 1 - lo, 1)
    ptr = 1 - np.exp(-np.maximum(rate_, 1e-4) * H)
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
