"""Utilidades geográficas y normalización de nombres de provincias."""
import re
import unicodedata

import numpy as np

from .config import AR_BOUNDS, PROVS


def haversine(lat1, lon1, lat2, lon2):
    """Distancia en km entre puntos (admite arrays de numpy)."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.deg2rad(np.asarray(lon2) - lon1) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def in_argentina(lat, lon):
    (la0, la1), (lo0, lo1) = AR_BOUNDS["lat"], AR_BOUNDS["lon"]
    return la0 <= lat <= la1 and lo0 <= lon <= lo1


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z ]+", " ", s).upper()
    return re.sub(r"\s+", " ", s).strip()


def canon_prov(label):
    """Primera provincia argentina nombrada en una etiqueta (None si es otro país u océano).

    El catálogo INPRES trae etiquetas con errores tipográficos ("SGO.DEL ESTERO", "SAN JUA"...).
    """
    s = _norm(label)
    if not s:
        return None
    if "TFAIAS" in s or "TIFAIAS" in s:
        return "TIERRA DEL FUEGO"
    hits = [(s.find(p), p) for p in PROVS if p in s]
    if s.startswith("SAN JUA") and not hits:
        hits.append((0, "SAN JUAN"))
    if "SGO DEL ESTERO" in s:
        hits.append((s.find("SGO"), "SANTIAGO DEL ESTERO"))
    if "RIOJA" in s and not any(p == "LA RIOJA" for _, p in hits):
        hits.append((s.find("RIOJA"), "LA RIOJA"))
    return min(hits)[1] if hits else None
