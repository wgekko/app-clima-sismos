# app avanzada (app_avz) Riesgo de tormentas, granizo, tornados y sismos · Argentina

Herramienta **educativa** en Streamlit. Dada una localidad argentina, estima el ambiente favorable a
tormentas severas, granizo y tornados (pronóstico), el peligro sísmico del área (INPRES/USGS) y permite
**contrastar con datos reales** si los modelos aportan valor. No reemplaza alertas oficiales
(SMN, INPRES, Defensa Civil).

## Instalación y uso
```bash
pip install -r requirements.txt
streamlit run app.py
pytest -q            # pruebas del núcleo (sin red)
```

## Qué incluye
| Pestaña | Contenido | Confianza |
|---|---|---|
| 📋 Resumen | Semáforo de 5 fenómenos + probabilidades sísmicas | según módulo |
| 🌩️ Tormentas | CAPE, CIN, cizalladura, **SRH**, **STP**, comparación GFS/ECMWF/ICON | 🟡 heurístico |
| 🌎 Sismos | Gutenberg-Richter + Poisson, declusterizado, réplicas, históricos | 🟢 estadístico |
| 🤖 Machine learning | Laboratorio con validación cronológica (sismos y días extremos) | 🟢 vs. climatología |
| 🧊 Calibración de granizo | Calibra con **tu CSV de reportes** o con **NOAA GSOD** | 🔴 experimental |
| ✉️ Datos y pedidos | Cartas listas para SAMHI y la DCC (Mendoza) | — |
| 📚 Guía y glosario | Explicaciones, glosario, fuentes y límites | — |

## Estructura
```
app.py                    Interfaz Streamlit (pestañas)
riesgo/config.py          URLs, variables, umbrales y etiquetas
riesgo/data_sources.py    Descargas (Open-Meteo, INPRES, USGS, Sismosfera, NOAA)
riesgo/convective.py      Perfil de viento sobre el suelo, SRH, STP, índices
riesgo/seismic.py         G-R, declusterizado, probabilidades, réplicas, dataset ML
riesgo/ml_weather.py      Días extremos (lluvia/viento) con ERA5
riesgo/hail_calibration.py  Calibración con reportes/GSOD (+ línea base estacional)
riesgo/metrics.py         Brier, BSS, AUC, fiabilidad, POD/FAR/CSI
riesgo/education.py       Guías, glosario, cartas, interpretación automática
tests/test_core.py        25 pruebas unitarias
```

## Formato del CSV de reportes
Columnas (nombres flexibles): `fecha` (dd/mm/aaaa), `latitud`, `longitud` y opcional `tipo`
(p. ej. granizo). Usa la **fecha local** del evento.

## Decisiones metodológicas clave
- **Siempre contra una línea base:** todo modelo se compara con la climatología (y, en granizo, con la
  climatología estacional) usando validación cronológica y Brier Skill Score.
- **Vientos sobre el suelo:** los niveles de presión bajo tierra se descartan (importa en Mendoza, Salta…).
- **Hemisferio sur:** la SRH se calcula con el espejo del hemisferio norte (rotación ciclónica horaria).
- **Sin predicción de sismos individuales:** solo peligro probabilístico.
- **Aviso sobre datos:** el espejo del INPRES en GitHub puede desactualizarse; la app lo avisa.

## Limitaciones conocidas
- Los módulos de pronóstico histórico, GSOD y multi-modelo se probaron con respuestas simuladas;
  conviene verificarlos con las APIs reales y revisar nombres de variables si Open-Meteo cambia.
- Los reportes de granizo tienen sesgo hacia zonas pobladas; "sin reporte" no es "sin granizo".
- Los umbrales de semáforo son heurísticos hasta calibrarlos con eventos locales.

## Fuentes
Open-Meteo · INPRES (Sismos-Argentina/inpres-sismos) · USGS · Sismosfera · NOAA ISD/GSOD ·
SAMHI (Salio et al., 2024, BAMS) · Mezher et al. (2012, hail climatology of Argentina).



##  -----------------------------------------------------------------------------------------
## (para la versiones de app-clima-sismos-v2 )
# Riesgo de Tormentas Severas, Granizo, Tornados y Sismos en Argentina

Aplicación web interactiva desarrollada en **Streamlit** para evaluar y visualizar peligros meteorológicos severos y peligrosidad sísmica probabilística en localidades de **Argentina**, combinando modelos físicos convectivos, Deep Learning (LSTM) y sismología estadística.

---

## Características Principales

## 1.Pronóstico Meteorológico y Riesgo Convectivo

 **Geocodificación acotada a Argentina:** Búsqueda de ciudades y localidades mediante la API de Open-Meteo con filtrado geográfico nacional.
 **Ingredientes Convectivos:** Cálculo horario de inestabilidad atmosférica ($\text{CAPE}$), inhibición convectiva ($\text{CIN}$), nivel de condensación por ascenso ($\text{LCL}$), nivel de congelación y cizalladura vertical del viento ($0\text{--}1\text{ km}$ y $0\text{--}6\text{ km}$).
 **Probabilidades de Excedencia Calibrables:** Sliders interactivos para configurar umbrales de lluvia intensa/torrencial ($\text{mm/h}$) y ráfagas fuertes/severas ($\text{km/h}$), diferenciando entre *favorabilidad ambiental* y *probabilidad estimada*.
 **Visualizaciones Diarias:** Matriz/heatmap de intensidad relativa diaria por fenómeno y gráfico combinado de precipitación acumulada diaria vs. ráfaga máxima diaria.

## 2. Deep Learning con Banda de Incertidumbre (LSTM)
 **Entrenamiento con Historial Reciente:** Descarga días históricos previos (`past_days`) junto con el pronóstico para entrenar una red neuronal **LSTM en PyTorch**.
 **Validación Interna y Cuantificación de Incertidumbre:** Reporta métricas de error ($\text{MAE}$ y $\text{RMSE}$) sobre $\text{CAPE}$ y cizalladura, proyectando escenarios futuros con banda de incertidumbre **P10–P90** mediante *Monte Carlo Dropout* (con fallback estocástico reproducible si PyTorch no está disponible).

## 3. Peligro Sísmico Probabilístico (INPRES / Sismosfera / USGS)
 **Ingesta Unificada:** Consulta automática al catálogo USGS dentro de Argentina, conector opcional a repositorios públicos de GitHub (`Sismos-Argentina/inpres-sismos` y `Guillermo-Andreae/sismosfera-open-seismic-data`) y carga de archivos locales en formato `.csv` o `.json`.
 **Modelado Estadístico:** Estimación de magnitud de completitud ($M_c$), declusterización espacio-temporal de **Gardner-Knopoff**, ajuste de la ley de **Gutenberg-Richter** (máxima verosimilitud de Aki-Utsu) y cálculo de probabilidades de excedencia de Poisson con intervalos de confianza bootstrap ($\text{P5--P95}$).

## 4. Trazabilidad y Exportación
 -- Ficha detallada de supuestos físicos y estadísticos del sistema.
 -- Descarga directa en formato **CSV** de las tablas de umbrales climáticos, excedencia sísmica y auditoría del modelo.

---

## Instalación y Ejecución Local

1. **Clonar el repositorio:**
   ``` bash
   git clone https://github.com/tu-usuario/tu-repositorio.git
   cd tu-repositorio
   ```

2. **Crear y activar un entorno virtual (recomendado):**
   ``` bash
   python -m venv .venv
   source .venv/bin/activate  # En Linux/macOS
   # .venv\Scripts\activate   # En Windows
   ```

3. **Instalar las dependencias:**
   ``` bash
   pip install -r requirements.txt
   ```

4. **Ejecutar la aplicación:**
   ``` bash
   streamlit run app_pronostico.py
   ```

---

## Estructura Sugerida del Repositorio

```text
├── app-clima-sismos-v1.py  # Código principal de la aplicación Streamlit
├── app-clima-sismos-v2.py   # Código principal de la aplicación Streamlit
├── .steamlit
├───── config.toml   # condiguracion de la pagina
├── steamlit
├───── config.toml    # modelo de condiguracion de la pagina
├── requirements.txt     # Dependencias de Python
└── README.md            # Documentación del proyecto
```

---

## Aviso Metodológico

Esta herramienta tiene fines educativos, exploratorios y de análisis técnico. Los índices convectivos y proyecciones LSTM no reemplazan los alertas meteorológicos oficiales emitidos por el **Servicio Meteorológico Nacional (SMN)**, ni los cálculos probabilísticos de Gutenberg-Richter constituyen predicciones deterministas de sismos puntuales (información oficial disponible en el **INPRES**).


video demo version avanzada



https://github.com/user-attachments/assets/7ba2d663-3f38-48d1-b5e3-625b6a6cd70a



demo version v2



https://github.com/user-attachments/assets/af93bb1a-5b14-4dac-a567-ab19b64f4834



