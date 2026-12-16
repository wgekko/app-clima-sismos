"""Contenido didáctico: guías, glosario, plantillas de cartas e interpretación automática."""
from datetime import date

QUICK_START = """
**Tres pasos para usar la herramienta**
1. **Elige un lugar** de Argentina en la barra lateral (ciudad, localidad o provincia).
2. **Mira el Resumen:** un semáforo para los próximos días (tormentas, granizo, tornado, lluvia,
   viento) y las probabilidades sísmicas del área. Cada módulo indica su **nivel de confianza**.
3. **Profundiza** en las pestañas. En *Machine learning* y *Calibración de granizo* puedes comprobar
   por ti mismo si un modelo realmente mejora a una referencia simple.

**Idea clave:** un buen modelo no es el más complejo, sino el que **gana a una línea base sencilla
con datos que no vio al entrenar**. Aquí se mide siempre contra esa línea base.
"""

HOW_TO_READ = {
    "storms": """
**¿Qué estoy viendo?** El pronóstico horario de un modelo numérico (Open-Meteo) convertido en
*ingredientes* de tormentas severas. Cada índice (0-100) mide cuánto se alinean esos ingredientes;
**no es una probabilidad**.

**Cómo leer el semáforo:** 🟢 ambiente poco favorable · 🟡 algunos ingredientes presentes ·
🟠 combinación favorable · 🔴 combinación muy favorable. Un 🔴 significa *"si se dispara una tormenta
aquí, puede ser severa"*, no *"habrá una tormenta severa"*.

**Receta de una tormenta severa:** energía (CAPE) + organización (cizalladura, SRH) + humedad en
capas bajas (LCL baja) + un disparador, menos una tapa (CIN) que lo impida.
""",
    "seismic": """
**¿Qué estoy viendo?** La frecuencia con que ocurrieron sismos en el área durante el catálogo.
Se ajusta la ley de **Gutenberg-Richter** (cada +1 de magnitud hay ~10 veces menos sismos) y se
convierte en probabilidades con un proceso de **Poisson** (eventos independientes y al azar).

**Esto NO es una predicción** de cuándo temblará: es *peligro probabilístico*, útil para
dimensionar el riesgo a largo plazo. Compara siempre con la columna **Observados**: si el modelo y
lo observado difieren mucho, desconfía del modelo.
""",
    "ml": """
**¿Qué es este laboratorio?** Un banco de pruebas honesto. Se entrena con el pasado y se evalúa con el
futuro (**validación cronológica**). El **Brier Skill Score (BSS)** mide cuánto mejora el modelo a la
**climatología**: > 0 mejora, ≈ 0 empata, < 0 empeora. El **AUC** mide si ordena bien los días de
mayor a menor riesgo (0,5 = azar, 1 = perfecto).

**Lección habitual:** en sismos regionales de pocos días de horizonte, ni el aprendizaje
automático ni la red neuronal superan a una tasa móvil sencilla.
""",
    "hail": """
**¿Para qué sirve este módulo?** Para convertir el índice heurístico de granizo en algo contrastado
con la realidad. Aporta una base de reportes (CSV propio, SAMHI, DCC) o usa observaciones NOAA GSOD y
el módulo comprueba, con datos no vistos, si los ingredientes realmente distinguen los días con granizo.

**Advertencia:** *"sin reporte"* no equivale a *"sin granizo"*. Los reportes se concentran donde hay
gente, y los resultados con pocos eventos son inestables. Por eso el módulo exige un mínimo de días
con evento y declara cuando **no** hay mejora.
""",
}

GLOSSARY = {
    "CAPE (J/kg)": "Energía disponible para que una burbuja de aire cálido y húmedo suba. <500 poca; "
                   "500-1.500 moderada; 1.500-2.500 fuerte; >2.500 extrema (referencia orientativa).",
    "CIN (J/kg)": "'Tapa' que frena la convección. Valores altos impiden que nazca la tormenta aunque haya "
                  "mucho CAPE.",
    "Cizalladura (m/s)": "Cambio del viento con la altura. Organiza las tormentas y las hace durar. "
                         "0-6 km ≥ 20 m/s favorece supercélulas.",
    "SRH (m²/s²)": "Helicidad relativa a la tormenta: cuánta rotación puede aprovechar una tormenta. "
                   "SRH 0-1 km ≥ 150 favorece tornados. Aquí se calcula para el hemisferio sur.",
    "LCL (m)": "Altura de la base de las nubes. Cuanto más baja (< 1.000-1.500 m), más favorable a "
               "tornados.",
    "STP": "Parámetro de tornado significativo: combina CAPE, LCL, SRH, cizalladura y CIN. ≥ 1 indica "
           "ambiente favorable a tornados fuertes (calibrado originalmente en EE. UU.).",
    "Nivel de congelación": "Altura de la isoterma 0 °C. Más baja = el granizo se derrite menos al caer.",
    "Mc": "Magnitud de completitud: por encima de ella el catálogo registra casi todos los sismos.",
    "Valor b": "Pendiente de la ley de Gutenberg-Richter. ≈1 es típico; menor = más sismos grandes "
               "en proporción.",
    "Poisson": "Modelo de eventos independientes que ocurren al azar a tasa constante.",
    "Declusterizado": "Eliminar réplicas y premonitores para quedarse con los eventos principales.",
    "Intervalo bootstrap": "Rango de incertidumbre obtenido re-muestreando los datos muchas veces.",
    "Climatología": "Frecuencia histórica del evento: la línea base que todo modelo debe superar.",
    "Brier / BSS": "Error cuadrático de una probabilidad. BSS = 1 − Brier/Brier_climatología.",
    "AUC": "Capacidad de ordenar días con evento por encima de días sin evento (0,5 = azar).",
    "POD / FAR / CSI": "Detección (aciertos/eventos), proporción de falsas alarmas y índice crítico "
                       "de éxito, que combina ambos.",
    "Curva de fiabilidad": "Compara la probabilidad pronosticada con la frecuencia realmente observada.",
    "Sobreajuste": "Cuando un modelo memoriza el pasado y falla con datos nuevos.",
    "GSOD": "Resumen diario de NOAA con indicadores de granizo (H) y tormenta eléctrica (T) por estación.",
    "SAMHI": "Base de datos de reportes de eventos meteorológicos de alto impacto de Sudamérica (CIMA).",
}

SOURCES_MD = """
**Alcance:** solo ubicaciones de Argentina.

| Fuente | Qué aporta | Acceso |
|---|---|---|
| Open-Meteo | Geocodificación, pronóstico, archivo de pronósticos (2022→) y ERA5 | API abierta |
| INPRES (mirror GitHub) | +80.000 sismos 2011→, magnitudes pequeñas | CSV abierto; depende de que el mirror se actualice |
| USGS | Catálogo global de largo plazo (M≥4) | API abierta |
| Sismosfera | Grandes terremotos históricos verificados | JSON abierto |
| NOAA GSOD / ISD | Indicadores diarios de granizo y tormenta por estación | CSV abierto |
| SAMHI (CIMA, UBA-CONICET) | Reportes de granizo, tornados, viento, inundaciones | **Bajo solicitud** |
| Dirección de Contingencias Climáticas (Mendoza) | Denuncias y daños agrícolas | **Por pedido de información** |

**Límites:** no existe predicción de sismos individuales. Los índices convectivos no están
calibrados con eventos locales (para eso está la pestaña de calibración). Los modelos numéricos
globales (10-25 km) no resuelven tormentas individuales. Para alertas oficiales usa siempre el SMN, el
INPRES y Defensa Civil.
"""


def letter_samhi(nombre, afiliacion, proposito, area, periodo):
    return f"""Asunto: Solicitud de acceso a datos de la base SAMHI (reportes de granizo y eventos severos)

Estimada Dra. Paola Salio y equipo SAMHI (CIMA, UBA-CONICET):

Me comunico para solicitar acceso a los datos de la Base de Datos de Amenazas Meteorológicas y sus
Impactos de América del Sur (SAMHI), descrita en Salio et al. (2024, BAMS).

Datos solicitados
- Fenómeno: granizo (y, si es posible, vientos severos y tornados).
- Área: {area}.
- Periodo: {periodo}.
- Campos deseados: fecha y hora, coordenadas (o localidad/distrito), tipo de evento, tamaño estimado
  del granizo, fuente del reporte y nivel de verificación, e impactos asociados.
- Formato: CSV o acceso a la API GraphQL.

Propósito y uso
{proposito}
Me comprometo a citar la base según las indicaciones que ustedes establezcan, a no redistribuir los
datos sin autorización y a compartir los resultados si lo consideran útil.

Agradezco de antemano su respuesta y quedo atento/a a cualquier requisito adicional.

Saludos cordiales,
{nombre}
{afiliacion}
{date.today():%d/%m/%Y}
"""


def letter_dcc(nombre, afiliacion, proposito, area, periodo):
    return f"""Asunto: Solicitud de información pública — registros de granizo (Dirección de Contingencias Climáticas)

Señores/as de la Dirección de Contingencias Climáticas, Ministerio de Producción, Provincia de Mendoza:

En el marco de la normativa de acceso a la información pública aplicable en la provincia, solicito
copia de los registros que obren en poder de la Dirección sobre eventos de granizo, en formato
electrónico abierto (CSV o planilla), con la mayor desagregación disponible y sin datos personales.

Información solicitada
1. Fecha del siniestro de cada evento de granizo registrado, y distrito/departamento o coordenadas
   de las zonas afectadas.
2. Superficie dañada (ha) y/o porcentaje de daño por distrito y cultivo, si está disponible.
3. Número y ubicación de celdas de tormenta severas detectadas por el radar, con fecha y hora.
4. Registros de las operaciones de la lucha antigranizo (vuelos/generadores) con fecha y zona.
- Área: {area}.
- Periodo: {periodo}.

Finalidad
{proposito}

Podré recibir la respuesta por correo electrónico. Dejo constancia de que los datos se utilizarán
con fines no comerciales y con la debida cita de la fuente.

Atentamente,
{nombre}
{afiliacion}
{date.today():%d/%m/%Y}
"""


def interpret_calibration(res):
    """Texto de interpretación automática de un resultado de calibrate_hail."""
    if not res.get("ok"):
        return [f"⚠️ {res.get('reason', 'No se pudo calibrar.')}"]
    out = []
    met = res["metrics"].set_index("Modelo")
    skill = res["skill"]
    if skill <= 0.02:
        out.append("**Ningún modelo mejora de forma apreciable a la climatología.** Con estos datos no "
                   "hay evidencia de que los ingredientes distingan los días con evento; por eso el "
                   "pronóstico usa la frecuencia histórica.")
    else:
        out.append(f"**{res['best']}** mejora a la climatología en {skill * 100:.0f}% (BSS = {skill:.2f}).")
    seas = float(met.loc["Climatología estacional (por mes)", "BSS vs climatología"])
    ing = float(met.loc[["Logística (ingredientes)", "Gradient Boosting (ingredientes)"], "BSS vs climatología"].max())
    if skill > 0.02 and ing - seas < 0.01 and res["best"] not in ("Climatología estacional (por mes)",):
        out.append("⚠️ Gran parte de la mejora proviene de la **estacionalidad** (los eventos ocurren en ciertos "
                   f"meses): la climatología por mes ya logra BSS = {seas:.2f}. Los ingredientes aportan poco.")
    elif ing - seas >= 0.01:
        out.append(f"Los ingredientes aportan **más allá de la estacionalidad** (BSS {ing:.2f} frente a {seas:.2f} "
                   "de la climatología por mes).")
    out.append(f"El **índice heurístico actual** ordena los días con un AUC de {res['raw_auc']:.2f} "
               f"({'mejor que el azar' if res['raw_auc'] > 0.55 else 'casi sin capacidad de discriminar'}).")
    if "cont" in res:
        c = res["cont"]
        out.append(f"Con el umbral elegido en entrenamiento, en test el modelo detectó el "
                   f"{c['POD (detección)'] * 100:.0f}% de los días con evento (POD) con "
                   f"{c['FAR (falsas alarmas)'] * 100:.0f}% de falsas alarmas (FAR).")
    out.append(f"Días con evento: entrenamiento {res['pos_tr']} · test {res['pos_te']}. "
               "Con pocos eventos, los resultados son inestables: tómalos como indicio, no como prueba.")
    return out
