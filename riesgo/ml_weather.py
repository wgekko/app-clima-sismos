"""ML meteorológico: características diarias y clasificador de días extremos (clima local)."""
import warnings

import numpy as np
import pandas as pd

from .metrics import score_probs


def ml_daily_features(h):
    """Resume el día con máximos/mínimos de los ingredientes (h = salida de convective_indices)."""
    g = h.groupby(h.index.date)
    f = pd.DataFrame({
        "cape_max": g["cape"].max(),
        "cin_max": g["convective_inhibition"].apply(lambda s: s.abs().max()),
        "li_min": g["lifted_index"].min(), "shear06": g["shear06"].max(),
        "shear01": g["shear01"].max(), "srh01": g["srh01"].max(), "srh03": g["srh03"].max(),
        "stp": g["stp"].max(), "lcl_min": g["lcl"].min(), "fl_mean": g["freezing_level_height"].mean(),
        "prec_sum": g["precipitation"].sum(), "prec_max": g["precipitation"].max(),
        "gust_max": g["wind_gusts_10m"].max(), "t_max": g["temperature_2m"].max(),
        "td_max": g["dew_point_2m"].max()})
    f.index = pd.to_datetime(f.index)
    doy = f.index.dayofyear.values
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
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


def weather_extremes_ml(hist_idx, obs, fc_feats, has_profile, test_frac=0.3):
    """Entrena por objetivo (lluvia / viento extremos, percentil 95 local de ERA5).

    Devuelve (métricas, probabilidades de pronóstico, umbral lluvia mm, umbral ráfaga m/s, n días).
    """
    X = ml_daily_features(hist_idx)
    if not has_profile:
        X = X.drop(columns=["shear06", "shear01", "srh01", "srh03", "stp"])
    j = X.join(obs, how="inner").dropna()
    thr_r = max(float(np.percentile(j["precipitation_sum"], 95)), 5.0)
    thr_w = float(np.percentile(j["wind_gusts_10m_max"], 95))
    targets = {"Lluvia extrema": (j["precipitation_sum"] >= thr_r).astype(int).values,
               "Viento extremo": (j["wind_gusts_10m_max"] >= thr_w).astype(int).values}
    feats = list(X.columns)
    cut = int(len(j) * (1 - test_frac))
    out, probs = [], {}
    for nm, y in targets.items():
        ytr, yte = y[:cut - 1], y[cut:]
        if ytr.sum() < 8 or yte.sum() < 5:
            out.append({"Objetivo": nm, "Modelo": "datos insuficientes", "Positivos test": int(yte.sum())})
            probs[nm] = pd.Series(y.mean(), index=fc_feats.index)
            continue
        base = ytr.mean()
        b0 = np.mean((yte - base) ** 2)
        best = (None, 0.0)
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
                best = (kind, bss)
        if best[0] is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = make_clf(best[0]).fit(j[feats], y)
            fc = fc_feats.reindex(columns=feats).fillna(0)
            probs[nm] = pd.Series(m.predict_proba(fc)[:, 1], index=fc_feats.index)
        else:
            probs[nm] = pd.Series(y.mean(), index=fc_feats.index)
    return pd.DataFrame(out), pd.DataFrame(probs), thr_r, thr_w, len(j)
