"""Configuración central: URLs, constantes físicas, umbrales y etiquetas.

Todo lo "ajustable" vive aquí para que sea fácil de auditar y modificar.
"""
APP_VERSION = "3.0"
USER_AGENT = f"riesgo-argentina-streamlit/{APP_VERSION}"

# ----------------------------------------------------------------- Fuentes de datos
INPRES_URLS = [
    "https://raw.githubusercontent.com/Sismos-Argentina/inpres-sismos/main/data/sismos.csv",
    "https://raw.githubusercontent.com/LuisOVaras/inpres-sismos/main/data/sismos.csv",
]
HIST_URL = ("https://raw.githubusercontent.com/Guillermo-Andreae/sismosfera-open-seismic-data/"
            "main/data/terremotos-historicos-verificados.json")
ISD_HISTORY_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
GSOD_URL = "https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{year}/{station}.csv"
OPENMETEO_GEOCODING = "https://geocoding-api.open-meteo.com/v1/search"
OPENMETEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_HIST_FORECAST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPENMETEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
USGS_QUERY = "https://earthquake.usgs.gov/fdsnws/event/1/query"

# ----------------------------------------------------------------- Variables meteorológicas
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300]          # hPa
SURFACE_VARS = ["temperature_2m", "dew_point_2m", "precipitation", "wind_gusts_10m",
                "wind_speed_10m", "wind_direction_10m", "cape", "convective_inhibition",
                "lifted_index", "freezing_level_height", "surface_pressure"]
LEVEL_VARS = [f"wind_{k}_{lv}hPa" for lv in LEVELS for k in ("speed", "direction")]
HOURLY = SURFACE_VARS + LEVEL_VARS
MODELS = {"GFS (NOAA)": "gfs_seamless", "ECMWF IFS": "ecmwf_ifs025", "ICON (DWD)": "icon_seamless"}

# ----------------------------------------------------------------- Umbrales de categorías
TH = {"sev": (0.15, 0.35, 0.60), "hail": (0.10, 0.25, 0.50), "tor": (0.07, 0.33, 0.67),
      "rain_i": (0.20, 0.40, 0.65), "wind_i": (0.15, 0.40, 0.70)}
LABELS = ["🟢 Bajo", "🟡 Moderado", "🟠 Alto", "🔴 Muy alto"]
NAMES = {"sev": "Tormenta severa", "hail": "Granizo", "tor": "Tornado",
         "rain_i": "Lluvia intensa", "wind_i": "Viento fuerte"}
CONFIDENCE = {"validado": "🟢 Estadístico, validado fuera de muestra",
              "heuristico": "🟡 Heurístico: no calibrado con eventos reales",
              "experimental": "🔴 Experimental: probado solo con datos simulados"}

# ----------------------------------------------------------------- Provincias (nombres INPRES)
PROVS = ["BUENOS AIRES", "CATAMARCA", "CHACO", "CHUBUT", "CORDOBA", "CORRIENTES", "ENTRE RIOS",
         "FORMOSA", "JUJUY", "LA PAMPA", "LA RIOJA", "MENDOZA", "MISIONES", "NEUQUEN", "RIO NEGRO",
         "SALTA", "SAN JUAN", "SAN LUIS", "SANTA CRUZ", "SANTA FE", "SANTIAGO DEL ESTERO",
         "TIERRA DEL FUEGO", "TUCUMAN"]

# Caja geográfica aproximada de Argentina continental + islas australes
AR_BOUNDS = {"lat": (-55.3, -21.7), "lon": (-73.7, -53.5)}
