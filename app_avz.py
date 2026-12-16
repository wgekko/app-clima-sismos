"""Riesgo de tormentas, granizo, tornados y sismos · Argentina.

Ejecutar:  streamlit run app.py
Herramienta educativa: NO reemplaza alertas oficiales (SMN, INPRES, Defensa Civil).
"""
import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from riesgo import config as C
from riesgo import data_sources as DS
from riesgo import education as ED
from riesgo.convective import category, convective_indices, daily_summary, split_models
from riesgo.geo import canon_prov, haversine, in_argentina
from riesgo.hail_calibration import (calibrate_hail, gsod_to_labels, parse_reports,
                                     reports_to_labels)
from riesgo.metrics import reliability_table, score_probs
from riesgo.ml_weather import ml_daily_features, weather_extremes_ml
from riesgo.seismic import (SEIS_MODELS, fit_gutenberg_richter, fit_predict_seis,  # noqa
                            probability_table, rate, rj_aftershock_prob, seismic_dataset)
from riesgo.viz import bar_chart, importance_chart, line_chart, reliability_chart

from datetime import timedelta
import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*generic.*unit for NumPy timedelta.*",
    category=DeprecationWarning,
)


st.set_page_config(
    page_title="Riesgo clima y sismos · Argentina",
    page_icon=":material/cloud_upload:",
    layout="wide",
)
MONTHS = {
    1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic",
}


# =====================================================================
# Cálculos cacheados
# =====================================================================
@st.cache_data(ttl=86400, show_spinner="Procesando el histórico (ingredientes, viento, helicidad)...")
def hist_bundle(lat, lon):
    """Histórico 2022→hoy con índices calculados + observaciones ERA5."""
    hist_h, obs = DS.get_hist_weather(lat, lon)
    hh, has = convective_indices(hist_h, lat)
    return hh, obs, has


def to_dt_index(s):
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    return s


# =====================================================================
# Barra lateral
# =====================================================================
st.subheader(":material/problem: Riesgo de tormentas, granizo, tornados y sismos · Argentina")
st.caption(
    f"v{C.APP_VERSION} · Herramienta educativa con datos abiertos. No es un sistema de alerta "
    "oficial: para alertas consulta al SMN, al INPRES y a Defensa Civil."
)
with st.expander(":material/waving_hand: Cómo usar esta herramienta (1 minuto)", expanded=False):
    st.markdown(ED.QUICK_START)

with st.sidebar:
    st.subheader(":material/location_on: Ubicación (solo Argentina)")
    query = st.text_input("Ciudad, localidad o provincia", "Mendoza")
    expert = st.toggle("Modo experto", False, help="Muestra tablas crudas, parámetros y diagnósticos.")
    st.subheader(":material/weather_hail: Pronóstico")
    fdays = st.slider("Días de pronóstico", 3, 16, 7)
    compare = st.checkbox(
        "Comparar modelos (GFS, ECMWF, ICON)",
        False,
        help="Si los modelos discrepan, la confianza en el pronóstico baja.",
    )
    st.subheader(":material/earthquake: Sismos")
    source = st.radio("Catálogo", ["INPRES (2011-hoy, sismos pequeños)", "USGS (largo plazo, M≥4)"])
    mode = st.radio("Área de análisis", ["Radio alrededor del punto", "Toda la provincia"])
    radius = st.slider("Radio (km)", 50, 800, 300, 50)
    declus = st.checkbox("Declusterizar (solo eventos principales)", True)
    with_foreign = st.checkbox("Incluir sismos de otros países dentro del radio", False)
    years = st.slider("Años de catálogo", 5, 60, 15, 5)
    fit_opt = st.selectbox(
        "Umbral de ajuste Gutenberg-Richter",
        ["Auto", 3.0, 3.5, 4.0, 4.5],
        help="Auto usa M≥4,0 si hay ≥50 eventos (evita subestimar los sismos grandes).",
    )

# =====================================================================
# Ubicación
# =====================================================================
try:
    places = DS.geocode(query) if query.strip() else []
except Exception as e:  # noqa: BLE001
    st.error(f"Error de geocodificación: {e}")
    st.stop()
if not places:
    st.warning("No se encontró ese lugar en Argentina. Esta herramienta está limitada a Argentina.")
    st.stop()
labels = [f"{p['name']}, {p.get('admin1', '')}" for p in places]
sel = st.sidebar.selectbox("Resultado", range(len(places)), format_func=lambda i: labels[i])
loc = places[sel]
lat, lon = loc["latitude"], loc["longitude"]
if not in_argentina(lat, lon):
    st.error("La ubicación está fuera de Argentina.")
    st.stop()
prov = canon_prov(loc.get("admin1", "") or loc["name"])
st.subheader(f":material/location_on: {labels[sel]} · Argentina ({lat:.2f}, {lon:.2f})")

# =====================================================================
# Datos: pronóstico y catálogo
# =====================================================================
daily = hourly = None
has_profile = True
try:
    hourly, has_profile = convective_indices(DS.get_forecast(lat, lon, fdays), lat)
    daily = daily_summary(hourly)
except Exception as e:  # noqa: BLE001
    st.warning(f"No se pudo obtener el pronóstico: {e}")

multi = {}
if compare and daily is not None:
    try:
        raw = DS.get_forecast(lat, lon, fdays, tuple(C.MODELS.values()))
        for m, dfm in split_models(raw, list(C.MODELS.values())).items():
            if dfm.get("cape") is not None and dfm["cape"].notna().any():
                hm, _ = convective_indices(dfm, lat)
                multi[m] = daily_summary(hm)
    except Exception as e:  # noqa: BLE001
        st.sidebar.warning(f"No se pudo comparar modelos: {e}")

cat_df, cat_start, cat_end, stale_days = None, None, None, 0
use_prov = mode.startswith("Toda") and prov is not None and source.startswith("INPRES")
try:
    now = pd.Timestamp.now(tz="UTC")
    n_years = int(years)
    window_delta = pd.Timedelta(days=int(round(365.25 * n_years)))
    if source.startswith("INPRES"):
        allq = DS.load_inpres().copy()
        allq["time"] = pd.to_datetime(allq["time"], utc=True, errors="coerce")
        allq = allq.dropna(subset=["time"])

        cat_end = pd.Timestamp(allq["time"].max())
        stale_days = int((now - cat_end).days)
        from datetime import timedelta
        #cat_start = max(pd.Timestamp(allq["time"].min()), now - window_delta)
        cat_start = max(pd.Timestamp(allq["time"].min()), now - timedelta(days=int(round(365.25 * n_years))))
        q = allq[allq["time"] >= cat_start]
        if use_prov:
            q = q[q["prov"] == prov]
        else:
            q = q[haversine(lat, lon, q["lat"].values, q["lon"].values) <= radius]
            if not with_foreign:
                q = q[q["prov"].notna()]
    else:
        q = DS.load_usgs(lat, lon, radius, n_years, 4.0).copy()
        q["time"] = pd.to_datetime(q["time"], utc=True, errors="coerce")
        q = q.dropna(subset=["time"])
        cat_end, cat_start = now, now - window_delta

    cat_df = q.sort_values("time").reset_index(drop=True)
except Exception as e:  # noqa: BLE001
    st.warning(f"No se pudo obtener el catálogo sísmico: {e}")
seis = fit_gutenberg_richter(cat_df, cat_start, cat_end, declus, fit_opt) if cat_df is not None else None

tabs = st.tabs([
    ":material/resume: Resumen",
    ":material/weather_mix: Tormentas",
    ":material/earthquake: Sismos",
    ":material/smart_toy: Machine learning",
    ":material/weather_hail: Calibración de granizo",
    ":material/data_table: Datos y pedidos",
    ":material/menu_book: Guía y glosario",
])
t_res, t_storm, t_eq, t_ml, t_cal, t_req, t_guide = tabs

# =====================================================================
# 📋 Resumen
# =====================================================================
with t_res:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("#### Próximos días: semáforo de ambiente convectivo")
        if daily is not None:
            rows = []
            conf = {
                "sev": "heuristico",
                "hail": "heuristico",
                "tor": "heuristico",
                "rain_i": "heuristico",
                "wind_i": "heuristico",
            }
            for k in ["sev", "hail", "tor", "rain_i", "wind_i"]:
                col = daily[k]
                rows.append({
                    "Fenómeno": C.NAMES[k],
                    "Nivel máximo": category(col.max(), k),
                    "Día pico": str(col.idxmax()),
                    "Confianza": C.CONFIDENCE[conf[k]],
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                "El nivel indica qué tan favorables son los ingredientes, no la probabilidad de "
                "que ocurra. Para calibrarlo con eventos reales usa la pestaña calibración de granizo."
            )
        else:
            st.write("Sin datos de pronóstico.")
    with c2:
        st.markdown("#### Sismos en el área elegida")
        if seis:
            area = f"provincia de {prov.title()}" if use_prov else f"radio de {radius} km"
            st.write(f"Área: {area} · {source.split(' (')[0]}")
            for m in [5.0, 6.0, 7.0]:
                if m >= seis["mc"]:
                    st.write(
                        f"**M≥{m:.1f}:** {(1 - math.exp(-rate(seis, m))) * 100:.1f}% en 1 año "
                        f"(retorno ≈ {1 / rate(seis, m):.0f} años)"
                    )
            st.caption(C.CONFIDENCE["validado"] + " (G-R + Poisson; ver 'Observados' en la pestaña sismos).")
            big = cat_df.nlargest(1, "mag").iloc[0]
            st.write(f"**Mayor evento del catálogo:** M{big['mag']:.1f} ({big['time']:%Y-%m-%d})")
        else:
            st.write("Datos sísmicos insuficientes.")
        if stale_days > 3:
            st.warning(
                f":material/warning: Último sismo del catálogo INPRES: {cat_end:%Y-%m-%d} (hace {stale_days} días). "
                "El mirror de GitHub no se actualiza desde entonces."
            )
    st.info("Ante avisos del SMN o de Defensa Civil, sigue siempre las indicaciones oficiales.")

# =====================================================================
# 🌩️ Tormentas
# =====================================================================
with t_storm:
    st.caption(C.CONFIDENCE["heuristico"])
    with st.expander("¿Qué estoy viendo y cómo interpretarlo?"):
        st.markdown(ED.HOW_TO_READ["storms"])
    if daily is None:
        st.warning("Sin datos de pronóstico.")
    else:
        if not has_profile:
            st.warning(
                "El modelo no devolvió el perfil de viento en altura: cizalladura y SRH = 0 "
                "(el riesgo de tornado y granizo se subestima)."
            )
        tbl = pd.DataFrame({"Fecha": daily.index})
        for k in ["sev", "hail", "tor", "rain_i", "wind_i"]:
            tbl[C.NAMES[k]] = [f"{category(v, k)} ({v * 100:.0f})" for v in daily[k]]
        tbl["CAPE máx (J/kg)"] = daily["cape"].round(0).values
        tbl["Cizalla 0-6 km (m/s)"] = daily["shear06"].round(1).values
        tbl["SRH 0-1 km (m²/s²)"] = daily["srh01"].round(0).values
        tbl["STP"] = daily["stp"].round(2).values
        tbl["Racha máx (km/h)"] = daily["gust"].round(0).values
        tbl["Lluvia (mm)"] = daily["rain"].round(1).values
        st.dataframe(tbl, hide_index=True, width="stretch")
        st.download_button(
            ":material/download: Descargar tabla (CSV)",
            tbl.to_csv(index=False).encode("utf-8"),
            "pronostico_convectivo.csv",
            "text/csv",
        )

        st.markdown("**Índices diarios por tipo de fenómeno**")
        dd = daily[["sev", "hail", "tor", "rain_i", "wind_i"]].rename(columns=C.NAMES) * 100
        dd.index = pd.to_datetime(dd.index)
        dl = dd.reset_index(names="Fecha").melt("Fecha", var_name="Fenómeno", value_name="Índice")
        st.altair_chart(
            alt.Chart(dl).mark_bar().encode(
                x=alt.X("yearmonthdate(Fecha):O", title="Fecha"),
                xOffset="Fenómeno:N",
                y=alt.Y("Índice:Q", title="Índice de riesgo relativo (0 = nulo, 100 = máximo)"),
                color=alt.Color("Fenómeno:N", legend=alt.Legend(orient="bottom")),
                tooltip=["Fecha", "Fenómeno", alt.Tooltip("Índice:Q", format=".0f")],
            ).properties(height=280),
            width="stretch",
        )

        st.markdown("**Ingredientes horarios**")
        a, b_ = st.columns(2)
        with a:
            st.markdown("*Energía disponible (CAPE)*")
            st.altair_chart(
                line_chart(
                    hourly[["cape"]].rename(columns={"cape": "CAPE"}),
                    "CAPE (J/kg) · energía para corrientes ascendentes",
                    "Fecha y hora local",
                    rules=[(500, "500 moderada"), (1500, "1500 fuerte"), (2500, "2500 extrema")],
                ),
                width="stretch",
            )
        with b_:
            st.markdown("*Cizalladura del viento (organización)*")
            st.altair_chart(
                line_chart(
                    hourly[["shear06", "shear01"]].rename(columns={"shear06": "0-6 km", "shear01": "0-1 km"}),
                    "Cambio de viento con la altura (m/s)",
                    "Fecha y hora local",
                    rules=[(10, "10 (0-1 km)"), (20, "20 supercélulas (0-6 km)")],
                ),
                width="stretch",
            )
        c_, d_ = st.columns(2)
        with c_:
            st.markdown("*Helicidad relativa a la tormenta (rotación)*")
            st.altair_chart(
                line_chart(
                    hourly[["srh01", "srh03"]].rename(columns={"srh01": "SRH 0-1 km", "srh03": "SRH 0-3 km"}),
                    "SRH (m²/s²) · positivo = rotación ciclónica",
                    "Fecha y hora local",
                    rules=[(150, "150 tornados")],
                ),
                width="stretch",
            )
        with d_:
            st.markdown("*Parámetro de tornado significativo (STP)*")
            st.altair_chart(
                line_chart(
                    hourly[["stp"]].rename(columns={"stp": "STP"}),
                    "STP (adimensional) · ≥ 1 ambiente favorable",
                    "Fecha y hora local",
                    rules=[(1, "1 favorable")],
                ),
                width="stretch",
            )
        with st.expander("¿Cómo leer estos gráficos? (guía de valores)"):
            st.markdown("""
- **CAPE:** <500 poca energía · 500-1.500 moderada · 1.500-2.500 fuerte · >2.500 extrema.
- **Cizalladura 0-6 km:** <10 desorganizadas · 15-20 multicélulas · ≥20 m/s favorable a supercélulas.
  **0-1 km** ≥10 m/s favorece rotación cerca del suelo.
- **SRH:** cuánta rotación puede aprovechar la tormenta. ≥150 en 0-1 km favorece tornados.
- **STP ≥ 1:** combinación de todo lo anterior; en EE. UU. señala ambientes de tornados fuertes.
- El riesgo alto exige **varios ingredientes a la vez**: mucha cizalladura con CAPE bajo da tormentas
  organizadas pero débiles.
- Los vientos se interpolan sobre el nivel del suelo, así que los valores son válidos también en
  sitios elevados (Mendoza, Salta, Jujuy).
""")
        if multi:
            st.markdown("**Incertidumbre entre modelos** (índice de tormenta severa máximo diario)")
            name_of = {v: k for k, v in C.MODELS.items()}
            comp = pd.DataFrame({name_of[m]: d["sev"] * 100 for m, d in multi.items()})
            comp.index = pd.to_datetime(comp.index)
            st.altair_chart(line_chart(comp, "Índice de tormenta severa (0-100)", "Fecha"), width="stretch")
            spread = (comp.max(axis=1) - comp.min(axis=1)).max()
            st.caption(
                f"Máxima discrepancia entre modelos: {spread:.0f} puntos. "
                + ("Los modelos discrepan: confianza baja." if spread > 25
                   else "Los modelos coinciden razonablemente.")
            )
        if expert:
            st.markdown("**Modo experto · tabla horaria completa**")
            st.dataframe(hourly.round(2), width="stretch")

# =====================================================================
# 🌎 Sismos
# =====================================================================
with t_eq:
    st.caption(C.CONFIDENCE["validado"])
    with st.expander("¿Qué estoy viendo y cómo interpretarlo?"):
        st.markdown(ED.HOW_TO_READ["seismic"])
    if seis is None:
        st.warning("No hay suficientes sismos en el área elegida. Aumenta el radio o los años.")
    else:
        s = seis
        if stale_days > 3:
            st.warning(f":material/warning: Último dato del catálogo INPRES: {cat_end:%Y-%m-%d} (hace {stale_days} días).")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Completitud Mc · umbral de ajuste",
            f"{s['mc_cat']:.1f} · {s['mc']:.1f}",
            help="Mc: magnitud desde la que el catálogo registra casi todo. Umbral: mínima usada para b y tasas.",
        )
        m2.metric("Valor b (Gutenberg-Richter)", f"{s['b']:.2f}", help="≈1,0 típico.")
        m3.metric("Eventos en el ajuste", f"{s['n']}", f"{s['n_total']} ≥ Mc en total")
        m4.metric("Años de catálogo", f"{s['yrs']:.1f}")
        st.markdown("#### Probabilidad de al menos un sismo ≥ M en el área")
        ptab = probability_table(s, cat_df["mag"].max())
        st.dataframe(ptab, hide_index=True, width="stretch")
        st.download_button(
            ":material/download: Descargar tabla (CSV)",
            ptab.to_csv(index=False).encode("utf-8"),
            "probabilidades_sismicas.csv",
            "text/csv",
        )
        st.caption(
            "'Observados' = sismos principales ≥ M realmente registrados. Entre paréntesis: "
            "intervalo 90% (bootstrap). Si el modelo y lo observado difieren mucho, confía en lo observado."
        )

        cutoff_30d = cat_end - pd.Timedelta(days=30)
        recent = cat_df[(cat_df["time"] > cutoff_30d) & (cat_df["mag"] >= 5.0)]
        if len(recent):
            ev = recent.nlargest(1, "mag").iloc[0]
            t1 = (cat_end - ev["time"]).total_seconds() / 86400
            st.markdown("#### Réplicas (Reasenberg-Jones, parámetros genéricos)")
            ra = {
                f"M≥{thr}": f"{rj_aftershock_prob(ev['mag'], thr, t1, t1 + 7) * 100:.1f}%"
                for thr in [4.0, 5.0, 6.0] if thr <= ev["mag"] + 1
            }
            st.write(
                f"Evento reciente M{ev['mag']:.1f} ({ev['time']:%Y-%m-%d}). Probabilidad de réplica en "
                "7 días: " + " · ".join(f"**{k}**: {v}" for k, v in ra.items())
            )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Frecuencia-magnitud (Gutenberg-Richter)**")
            grid = np.round(np.arange(s["mc"], s["qd"]["mag"].max() + 0.05, 0.1), 1)
            obs = [np.log10(max((s["qd"]["mag"] >= m - 1e-9).sum(), 1)) for m in grid]
            fit = np.log10(s["n"]) - s["b"] * (grid - s["mc"])
            st.altair_chart(
                line_chart(
                    pd.DataFrame({"Observado": obs, "Ajuste GR": fit}, index=grid),
                    "log10 del N° de sismos con magnitud ≥ M",
                    "Magnitud M",
                    xtype="Q",
                ),
                width="stretch",
            )
            st.caption("Cada +1 de magnitud hay ~10 veces menos sismos (pendiente = −b).")
        with c2:
            st.markdown("**Sismos por año (≥ Mc)**")
            ann = s["qc"].groupby(s["qc"]["time"].dt.year).size()
            st.altair_chart(bar_chart(ann, "N° de sismos ≥ Mc", "Año"), width="stretch")
            st.caption("El año en curso está incompleto; saltos bruscos pueden reflejar cambios en la red.")
        st.markdown("**Mapa de eventos** (tamaño proporcional a la magnitud)")
        mp = s["qc"][["lat", "lon", "mag"]].copy()
        mp["size"] = 3000 * 10 ** (0.45 * (mp["mag"] - 4))
        st.map(mp.iloc[-8000:], latitude="lat", longitude="lon", size="size")
        st.markdown("**Profundidad de los sismos**")
        dep = pd.cut(
            s["qc"]["depth"],
            [-5, 10, 35, 70, 150, 300, 800],
            labels=["0-10", "10-35", "35-70", "70-150", "150-300", ">300"],
        )
        st.altair_chart(
            bar_chart(dep.value_counts().sort_index(), "N° de sismos", "Profundidad del hipocentro (km)"),
            width="stretch",
        )
        st.caption("En Cuyo y el NOA abundan sismos intermedios (70-200 km): subducción casi horizontal de Nazca.")
        try:
            hist = DS.load_historic()
            hist["dist_km"] = haversine(lat, lon, hist["lat"].astype(float), hist["lon"].astype(float))
            hh_ = hist[hist["dist_km"] <= 1000].sort_values("dist_km")
            if len(hh_):
                st.markdown("#### Grandes terremotos históricos cercanos (Sismosfera, ≤ 1.000 km)")
                th = hh_[["name", "year", "mag", "depth_km", "dist_km"]].rename(columns={
                    "name": "Terremoto",
                    "year": "Año",
                    "mag": "Magnitud",
                    "depth_km": "Prof. (km)",
                    "dist_km": "Distancia (km)",
                })
                th["Distancia (km)"] = th["Distancia (km)"].round(0)
                st.dataframe(
                    th,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Año": st.column_config.NumberColumn(format="%d"),
                        "Magnitud": st.column_config.NumberColumn(format="%.1f"),
                    },
                )
        except Exception:  # noqa: BLE001
            pass
        if expert:
            st.markdown("**Modo experto**")
            st.write(f"IC 90% de b (bootstrap): {np.percentile(s['bb'], 5):.2f} – {np.percentile(s['bb'], 95):.2f}")

# =====================================================================
# 🤖 Machine learning
# =====================================================================
with t_ml:
    st.caption(C.CONFIDENCE["validado"] + " · cada modelo se compara contra la climatología")
    with st.expander("¿Qué es este laboratorio?"):
        st.markdown(ED.HOW_TO_READ["ml"])
    sub_s, sub_w = st.tabs(["Sismos (INPRES)", "Clima: días extremos (2022→hoy)"])

    with sub_s:
        if cat_df is None or len(cat_df) < 500 or not source.startswith("INPRES"):
            st.info("Requiere el catálogo INPRES y suficientes eventos en el área (usa un radio mayor).")
        else:
            c1, c2, c3 = st.columns(3)
            Mt = c1.select_slider("Magnitud objetivo (≥)", [3.5, 4.0, 4.5, 5.0, 5.5], 4.5)
            H = c2.select_slider("Horizonte (días)", [7, 14, 30], 7)
            tf = c3.slider("% final reservado para test", 20, 50, 40)
            key = ("seis", lat, lon, Mt, H, tf, radius, use_prov)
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
                        Xtr, ytr, Xte, yte = XL.iloc[:cut - H], yL[:cut - H], XL.iloc[cut:], yL[cut:]
                        if ytr.sum() < 10 or yte.sum() < 10 or len(np.unique(ytr)) < 2:
                            st.session_state[key] = {
                                "err": f"Pocos eventos positivos (train {int(ytr.sum())}, "
                                       f"test {int(yte.sum())}). Baja la magnitud o amplía el radio."
                            }
                        else:
                            base = ytr.mean()
                            b0 = np.mean((yte - base) ** 2)
                            res, preds = [], {}
                            for nm in SEIS_MODELS:
                                p = fit_predict_seis(nm, Xtr, ytr, Xte)
                                preds[nm] = p
                                bs, bss, auc = score_probs(yte, p, b0)
                                res.append({
                                    "Modelo": nm,
                                    "Brier": round(bs, 4),
                                    "BSS vs climatología": round(bss, 3),
                                    "AUC": round(auc, 3),
                                })
                            rd = pd.DataFrame(res)
                            best = rd.loc[rd["Brier"].idxmin(), "Modelo"]
                            pnow = float(fit_predict_seis(best, XL, yL, X.iloc[[-1]])[0])
                            st.session_state[key] = {
                                "rd": rd,
                                "best": best,
                                "pnow": pnow,
                                "base": base,
                                "yte": yte,
                                "pb": preds[best],
                            }
            r = st.session_state.get(key)
            if r and "err" in r:
                st.warning(r["err"])
            elif r:
                st.write(
                    f"Tasa base: entrenamiento **{r['base'] * 100:.1f}%** · test **{r['yte'].mean() * 100:.1f}%** "
                    f"({int(r['yte'].sum())} ventanas positivas de {len(r['yte'])})."
                )
                st.dataframe(r["rd"], hide_index=True, width="stretch")
                st.success(
                    f"Mejor modelo en test: **{r['best']}**. Probabilidad de ≥1 sismo M≥{Mt} en {H} días "
                    f"tras {cat_end:%Y-%m-%d}: **{r['pnow'] * 100:.1f}%**."
                )
                st.markdown("**Curva de fiabilidad del mejor modelo** (sobre la diagonal = bien calibrado)")
                st.altair_chart(reliability_chart(reliability_table(r["yte"], r["pb"])), width="stretch")
                if r["rd"]["BSS vs climatología"].max() < 0.03:
                    st.info(
                        "Ningún modelo mejora de forma apreciable a la línea base. Es lo esperable: los sismos "
                        "regionales a pocos días son casi aleatorios (más aún los intermedios de Cuyo y NOA, "
                        "con pocas réplicas). Más complejidad (LSTM, CNN) con tan pocos eventos sobreajusta."
                    )

    with sub_w:
        st.write(
            "Entrena, **para tu ubicación**, un modelo de días extremos (lluvia o rachas en el 5% superior "
            "del clima local según ERA5) usando pronósticos archivados 2022→hoy. No hay datos abiertos "
            "etiquetados de granizo/tornado: para eso está la pestaña calibración de granizo."
        )
        if hourly is None:
            st.info("Se necesita el pronóstico.")
        else:
            wkey = ("wx", lat, lon)
            if st.button("Entrenar con el histórico de esta ubicación"):
                try:
                    hh, obs, ok = hist_bundle(lat, lon)
                    fc = ml_daily_features(hourly)
                    with st.spinner("Entrenando..."):
                        st.session_state[wkey] = weather_extremes_ml(hh, obs, fc, ok)
                except Exception as e:  # noqa: BLE001
                    st.session_state[wkey] = {"err": f"No se pudo completar el entrenamiento: {e}"}
            r = st.session_state.get(wkey)
            if isinstance(r, dict):
                st.error(r["err"])
            elif r:
                met, probs, thr_r, thr_w, nd = r
                st.write(
                    f"Días de entrenamiento: **{nd}** · lluvia extrema ≥ **{thr_r:.1f} mm** · viento "
                    f"extremo ≥ **{thr_w * 3.6:.0f} km/h** (ráfaga de reanálisis)."
                )
                st.dataframe(met, hide_index=True, width="stretch")
                out = (probs * 100).round(1)
                out.index = pd.to_datetime(out.index)
                st.altair_chart(line_chart(out, "Probabilidad de día extremo (%)", "Fecha"), width="stretch")
                st.caption(
                    "Si ningún modelo supera a la climatología se muestra la frecuencia histórica. "
                    "Limitación: se entrena con pronósticos de plazo corto y se aplica a plazos de 1-16 días."
                )

# =====================================================================
# 🧊 Calibración de granizo
# =====================================================================
with t_cal:
    st.caption(C.CONFIDENCE["experimental"] + " · requiere tus datos de reportes (o NOAA GSOD)")
    with st.expander("¿Para qué sirve este módulo y qué advertencias tiene?", expanded=True):
        st.markdown(ED.HOW_TO_READ["hail"])
    src = st.radio(
        "Fuente de eventos",
        ["📄 Mi CSV de reportes (SAMHI, DCC u otros)", "🛰️ NOAA GSOD (estaciones cercanas)"],
        horizontal=True,
    )
    cc1, cc2, cc3 = st.columns(3)
    radius_ev = cc1.slider(
        "Radio evento-lugar (km)",
        10,
        200,
        50,
        10,
        help="Un día es 'positivo' si hubo un evento a esta distancia o menos.",
    )
    months = cc2.multiselect(
        "Meses a usar",
        list(MONTHS),
        [10, 11, 12, 1, 2, 3, 4],
        format_func=MONTHS.get,
        help="Temporada de tormentas (reduce días 'fáciles').",
    )
    test_frac = cc3.slider("% final para test", 20, 40, 30)

    label_fn, ready, note = None, False, ""
    if src.startswith("📄"):
        up = st.file_uploader("CSV con columnas fecha, latitud, longitud (y opcionalmente tipo)", type="csv")
        if up is not None:
            try:
                rep, warns = parse_reports(pd.read_csv(up, sep=None, engine="python"))
                for w in warns:
                    st.warning(w)
                st.success(f"{len(rep)} reportes válidos entre {rep['date'].min():%Y-%m-%d} y {rep['date'].max():%Y-%m-%d}.")
                tipos = sorted(rep["tipo"].unique())
                chosen = st.multiselect(
                    "Tipos de evento a considerar",
                    tipos,
                    [t for t in tipos if "granizo" in t or "hail" in t] or tipos,
                )
                near = (haversine(lat, lon, rep["lat"].values, rep["lon"].values) <= radius_ev).sum()
                st.write(f"Reportes dentro de {radius_ev} km del lugar: **{near}**")
                if expert:
                    st.dataframe(rep.head(50), width="stretch")
                label_fn = lambda days: reports_to_labels(rep, lat, lon, radius_ev, days, chosen)  # noqa: E731
                ready = True
            except Exception as e:  # noqa: BLE001
                st.error(f"No se pudo leer el CSV: {e}")
        else:
            st.info("Sube un CSV. En la pestaña ✉️ tienes cartas listas para pedir datos a SAMHI y a la DCC.")
    else:
        g_rad = st.slider("Radio de búsqueda de estaciones (km)", 50, 400, 150, 25)
        flag_name = st.selectbox(
            "Fenómeno",
            [
                "Tormenta eléctrica (T) · más frecuente, mejor para empezar",
                "Granizo (H) · raro: pocos eventos por estación",
            ],
        )
        flag = "thunder" if flag_name.startswith("Tormenta") else "hail"
        try:
            near = DS.nearest_stations(DS.isd_stations_ar(), lat, lon, g_rad)
            if near.empty:
                st.warning("No hay estaciones NOAA activas dentro de ese radio.")
            else:
                st.dataframe(
                    near.head(10).assign(dist_km=lambda d: d["dist_km"].round(0))
                    .rename(columns={"id": "Estación", "name": "Nombre", "dist_km": "Distancia (km)"})
                    [["Estación", "Nombre", "Distancia (km)"]],
                    hide_index=True,
                    width="stretch",
                )
                ids = tuple(near["id"].head(6))

                def label_fn(days, ids=ids, flag=flag):  # noqa: E306
                    g = DS.load_gsod(ids, 2022, pd.Timestamp.now().year)
                    return gsod_to_labels(g, flag, lat, lon, g_rad, days)

                ready = True
        except Exception as e:  # noqa: BLE001
            st.error(f"No se pudo consultar NOAA: {e}")

    ckey = ("cal", lat, lon, src, radius_ev, tuple(months), test_frac)
    if ready and st.button(":material/compass_calibration: Calibrar con estos datos"):
        try:
            hh, obs, ok = hist_bundle(lat, lon)
            feats = ml_daily_features(hh)
            if not ok:
                feats = feats.drop(columns=["shear06", "shear01", "srh01", "srh03", "stp"])
            heur = to_dt_index(hh.groupby(hh.index.date)["hail"].max())
            y = label_fn(feats.index)
            fcf = ml_daily_features(hourly).reindex(columns=feats.columns).fillna(0)
            fch = to_dt_index(daily["hail"])
            with st.spinner("Entrenando y evaluando..."):
                st.session_state[ckey] = calibrate_hail(
                    feats, heur, y, test_frac / 100, months or None, fc_feats=fcf, fc_heur=fch
                )
        except Exception as e:  # noqa: BLE001
            st.session_state[ckey] = {"ok": False, "reason": f"Error: {e}"}
    res = st.session_state.get(ckey)
    if res:
        for line in ED.interpret_calibration(res):
            st.markdown("- " + line)
        if res.get("ok"):
            st.dataframe(res["metrics"], hide_index=True, width="stretch")
            r1, r2 = st.columns(2)
            if "rel" in res:
                with r1:
                    st.markdown("**Curva de fiabilidad (test)**")
                    st.altair_chart(reliability_chart(res["rel"]), width="stretch")
            if "importance" in res:
                with r2:
                    st.markdown("**¿Qué ingredientes importan?**")
                    st.altair_chart(importance_chart(res["importance"]), width="stretch")
            if "cont" in res:
                st.markdown("**Verificación categórica (test)**")
                st.dataframe(pd.DataFrame([res["cont"]]).round(3), hide_index=True, width="stretch")
            if "forecast" in res:
                fp = (res["forecast"] * 100).round(1)
                fp.index = pd.to_datetime(fp.index)
                st.markdown("**Probabilidad calibrada de evento (próximos días)**")
                st.altair_chart(
                    line_chart(fp.to_frame("Probabilidad (%)"), "Probabilidad de evento (%)", "Fecha"),
                    width="stretch",
                )
                st.download_button(
                    ":material/download: Descargar pronóstico calibrado (CSV)",
                    fp.rename("probabilidad_pct").to_csv().encode("utf-8"),
                    "granizo_calibrado.csv",
                    "text/csv",
                )

# =====================================================================
# ✉️ Datos y pedidos
# =====================================================================
with t_req:
    st.markdown("### Cómo conseguir datos de eventos reales")
    st.markdown("""
- **SAMHI** (CIMA, UBA-CONICET): la base más completa de reportes de granizo, tornados y vientos. Se
  entrega **bajo solicitud**; el contacto del artículo es la Dra. Paola Salio (salio@cima.fcen.uba.ar).
- **Dirección de Contingencias Climáticas (Mendoza):** registra denuncias y daños agrícolas; no encontré
  datos abiertos a nivel de evento, así que conviene pedirlos formalmente.
- **NOAA GSOD:** abierto y utilizable hoy (pestaña 🧊), con eventos puntuales en estaciones.
""")
    with st.form("cartas"):
        nombre = st.text_input("Tu nombre")
        afil = st.text_input("Institución / afiliación (opcional)")
        area = st.text_input("Área de interés", f"{labels[sel]} y alrededores (100 km)")
        periodo = st.text_input("Periodo", "2018 a la fecha")
        prop = st.text_area(
            "Propósito",
            "Calibrar con eventos reales un modelo educativo de riesgo de granizo "
            "(validación cronológica y puntaje de Brier), sin fines comerciales.",
        )
        ok = st.form_submit_button("Generar cartas")
    if ok:
        args = (nombre or "[Tu nombre]", afil or "[Afiliación]", prop, area, periodo)
        for title, fn, fname in [
            ("📨 Carta a SAMHI", ED.letter_samhi, "carta_samhi.txt"),
            ("📨 Carta a la DCC (Mendoza)", ED.letter_dcc, "carta_dcc.txt"),
        ]:
            txt = fn(*args)
            st.markdown(f"#### {title}")
            st.text_area(title, txt, height=340, key=fname, label_visibility="collapsed")
            st.download_button(
                f":material/download: Descargar {fname}",
                txt.encode("utf-8"),
                fname,
                "text/plain",
                key="d" + fname,
            )

# =====================================================================
# 📚 Guía y glosario
# =====================================================================
with t_guide:
    st.markdown("### Guía rápida")
    st.markdown(ED.QUICK_START)
    st.markdown("### Glosario")
    q_ = st.text_input("Buscar término", "")
    for term, desc in ED.GLOSSARY.items():
        if not q_ or q_.lower() in term.lower() or q_.lower() in desc.lower():
            with st.expander(term):
                st.write(desc)
    st.markdown("### Fuentes y límites")
    st.markdown(ED.SOURCES_MD)
    st.markdown("### Niveles de confianza")
    for v in C.CONFIDENCE.values():
        st.write(v)