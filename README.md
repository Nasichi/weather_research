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
uv run python -c "import weather_research"
```

Data lands in `data/`, which git ignores; the scripts can regenerate it.
