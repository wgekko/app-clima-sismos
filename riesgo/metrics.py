"""Métricas de verificación probabilística y categórica."""
import numpy as np
import pandas as pd


def score_probs(y, p, base_brier):
    """Brier, Brier Skill Score (vs. climatología) y AUC."""
    from sklearn.metrics import brier_score_loss, roc_auc_score
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    b = brier_score_loss(y, p)
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return b, 1 - b / base_brier, auc


def reliability_table(y, p, bins=5):
    """Probabilidad predicha media vs. frecuencia observada por cuantiles de p."""
    d = pd.DataFrame({"p": np.asarray(p, float), "o": np.asarray(y, float)})
    q = pd.qcut(d["p"], bins, duplicates="drop")
    t = d.groupby(q, observed=True).agg(pred=("p", "mean"), obs=("o", "mean"), n=("o", "size"))
    return t.reset_index(drop=True)


def contingency(y, p, thr):
    """POD, FAR y CSI para un umbral de decisión."""
    y = np.asarray(y).astype(bool)
    f = np.asarray(p) >= thr
    hits, miss, fa = int((y & f).sum()), int((y & ~f).sum()), int((~y & f).sum())
    pod = hits / max(hits + miss, 1)
    far = fa / max(hits + fa, 1)
    csi = hits / max(hits + miss + fa, 1)
    return {"aciertos": hits, "omisiones": miss, "falsas alarmas": fa,
            "POD (detección)": pod, "FAR (falsas alarmas)": far, "CSI": csi}


def best_threshold(y, p):
    """Umbral que maximiza el CSI (se elige en entrenamiento, se aplica en test)."""
    cands = np.unique(np.quantile(p, np.linspace(0.5, 0.99, 30)))
    scores = [contingency(y, p, t)["CSI"] for t in cands]
    return float(cands[int(np.argmax(scores))])
