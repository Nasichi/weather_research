"""Target sites and the forecast models used for each."""

from dataclasses import dataclass

# Open-Meteo model id -> max lead day available in the Previous Runs archive.
# Probed 2026-11-05; regional models have short horizons.
GLOBAL_MODELS: dict[str, int] = {
    "ecmwf_ifs025": 5,  # ECMWF IFS 0.25°
    "ecmwf_ifs": 5,  # ECMWF IFS HRES 9 km (archive only from ~Nov 2025)
    "ecmwf_aifs025_single": 5,  # ECMWF AIFS (AI model, archive from ~Mar 2025)
    "gfs_global": 5,  # NOAA GFS
    "icon_global": 5,  # DWD ICON global
    "ukmo_global_deterministic_10km": 5,  # UK Met Office (gaps in early 2025)
    "gem_global": 5,  # Canada GEM
    "jma_gsm": 5,  # Japan GSM
    "cma_grapes_global": 5,  # China GRAPES
    "meteofrance_arpege_world": 4,  # Météo-France ARPEGE
}
EUROPE_MODELS: dict[str, int] = {
    "icon_eu": 4,  # DWD ICON-EU ~6.5 km (domain ends at 29.5°N: no Canaries)
    "icon_d2": 2,  # DWD ICON-D2 2.1 km, Germany
    "meteofrance_arome_france": 2,  # Météo-France AROME 1.3 km
}

# Archive start per model (earlier chunks would only return nulls).
ARCHIVE_START = "2024-02-01"
MODEL_START: dict[str, str] = {
    "ecmwf_aifs025_single": "2025-02-15",
    "ecmwf_ifs": "2025-10-15",
}

# Models with complete coverage over the whole archive at leads 1-5. Their mean is
# the reference ("multi-model mean") that the ML model learns to correct.
CORE_MODELS: tuple[str, ...] = ("ecmwf_ifs025", "gfs_global", "icon_global", "gem_global", "jma_gsm")


@dataclass(frozen=True)
class Site:
    key: str
    name: str
    lat: float
    lon: float
    elevation: float  # station elevation, passed to Open-Meteo for lapse-rate correction
    obs_source: str  # "dwd" | "meteostat"
    obs_station: str
    models: dict[str, int]
    targets: tuple[str, ...]  # observation columns we can verify against


SITES: dict[str, Site] = {
    "villingen": Site(
        key="villingen",
        name="Villingen-Schwenningen (DWD 05229)",
        lat=48.0453,
        lon=8.4608,
        elevation=719,
        obs_source="dwd",
        obs_station="05229",
        models=GLOBAL_MODELS | EUROPE_MODELS,
        targets=("t2m", "td2m"),  # station has no hourly wind
    ),
    "telde": Site(
        key="telde",
        name="Telde / Gran Canaria Airport (GCLP, WMO 60030)",
        lat=27.9225,
        lon=-15.3894,
        elevation=25,
        obs_source="meteostat",
        obs_station="60030",
        models=dict(GLOBAL_MODELS),
        targets=("t2m", "td2m", "ws10m"),  # no precipitation observations available
    ),
}

# Observation column -> Open-Meteo forecast variable
TARGET_TO_FCST_VAR: dict[str, str] = {
    "t2m": "temperature_2m",
    "td2m": "dew_point_2m",
    "ws10m": "wind_speed_10m",
}
FCST_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "wind_speed_10m",
    "cloud_cover",
    "precipitation",
)
LEAD_DAYS: tuple[int, ...] = (1, 2, 3, 4, 5)
