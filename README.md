# weather_research

Weather research and AI-based forecasting on modest hardware.

- `docs/01_state_of_the_art.md`: survey of public data, AI forecasting models, and the options for limited hardware (Nov 2026).

## Current focus: local point forecasts via ML post-processing

Target sites:

| Site | Observation station | Lat / Lon | Elev. |
|---|---|---|---|
| Villingen-Schwenningen (DE) | DWD 05229 | 48.0453 / 8.4608 | 719 m |
| Telde, Gran Canaria (ES) | Gran Canaria Airport (GCLP, WMO 60030) | 27.9225 / -15.3894 | 25 m |

Approach: collect archived NWP/AI forecasts (Open-Meteo Previous Runs API) and station observations, measure how good the raw models are, then train small local models (LightGBM, small NNs) that correct and blend them.

## Setup

```bash
uv sync          # creates .venv with all dependencies
```

## Usage

```bash
# 1. observations + archived forecasts (cached; re-running only fetches new data)
uv run python -m weather_research.fetch
# 2. train & evaluate post-processing models (test year 2025-11 .. 2026-10)
uv run python -m weather_research.train --site villingen --target t2m
uv run python -m weather_research.train --site telde --target t2m    # also: td2m, ws10m (telde)
```

Data lands in `data/` and results in `outputs/`; git ignores both, and the scripts can regenerate them.

## Data sources

- **Forecasts:** [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), with each model's forecast at fixed lead days 1–5. Most of the archive starts Feb 2024; AIFS starts Mar 2025 and IFS 9 km Nov 2025. Free for non-commercial use (CC BY 4.0).
- **Villingen-Schwenningen observations:** [DWD Climate Data Center](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/), hourly temperature, dew point and precipitation. The station records no wind.
- **Telde observations:** [Meteostat](https://meteostat.net) hourly data for station 60030. Only observation sources are kept (ISD, METAR, DWD POI). Meteostat's `dwd_mosmix` gap-filling is a *forecast* and is dropped. Precipitation exists there only as MOSMIX, so Telde has no rain target. Since Sep 2025, Meteostat takes 2/3 of hours from METAR, which rounds temperature to whole °C, and 1/3 (the 3-hourly synoptic hours) from DWD POI.
  - **Wind excludes METAR.** Meteostat's METAR wind for GCLP is about 1/3 lower than ISD-lite and DWD POI at the same hours, apparently because knots are partly read as km/h. Wind therefore comes from ISD-lite (training) and DWD POI, which makes the test year 3-hourly.

## Results (test year 2025-11 .. 2026-10, MAE by lead day 1 → 5)

The model is a two-stage MOS: ridge regression over all models' forecasts, then LightGBM on the remaining error. "Best raw" is the best single model at each lead day.

| Site / target | Best raw model | Best raw MAE | Two-stage MOS MAE | Gain | 80% interval coverage |
|---|---|---|---|---|---|
| Villingen t2m [°C] | ICON-D2 / GEM / IFS | 1.17 → 2.13 | 0.99 → 1.73 | 15–22% | 74% |
| Villingen td2m [°C] | AIFS | 1.10 → 1.83 | 0.93 → 1.72 | 5–16% | 80% |
| Telde t2m [°C] | IFS 9 km | 0.96 → 1.15 | 0.80 → 0.95 | 13–18% | 66% |
| Telde td2m [°C] | GFS | 1.31 → 1.59 | 1.12 → 1.37 | 13–16% | 74% |
| Telde ws10m [m/s] | GFS | 1.84 → 2.06 | 1.13 → 1.37 | 33–38% | 76% |

All raw models underestimate the trade winds at Gran Canaria airport, which is where post-processing gains most. The quantile intervals are still too narrow, mostly for Telde t2m.

## Module layout (`src/weather_research/`)

| Module | Purpose |
|---|---|
| `sites.py` | Sites, models, variables, lead days |
| `obs.py` | DWD / Meteostat observation loaders |
| `forecasts.py` | Cached, rate-limited Open-Meteo Previous Runs fetcher |
| `dataset.py` | Feature table: forecasts, core-model mean/spread, calendar, obs and error at issue time |
| `train.py` | Baselines (raw models, multi-model mean, ridge MOS) vs LightGBM, plus quantiles, scores and plots |
