"""Build a (valid time × lead day) training table for one site and target variable.

Every feature must be known when the forecast is issued (~24·lead h before valid time):
  * all models' forecasts for this valid time and lead (target variable + other variables)
  * mean / spread of the core models
  * calendar terms (hour of day, day of year)
  * the observation at issue time and the core mean's error at issue time (persistence of bias)
Target: residual = observation - core-model mean.
"""

import numpy as np
import pandas as pd

from .paths import PROCESSED
from .sites import CORE_MODELS, FCST_VARIABLES, LEAD_DAYS, TARGET_TO_FCST_VAR, Site


def build_dataset(site: Site, target: str) -> pd.DataFrame:
    fc = pd.read_parquet(PROCESSED / f"fcst_{site.key}.parquet")
    obs = pd.read_parquet(PROCESSED / f"obs_{site.key}.parquet")[target]
    var = TARGET_TO_FCST_VAR[target]

    per_lead = []
    for d in LEAD_DAYS:
        cols = {}
        for m, max_lead in site.models.items():
            if d > max_lead:
                continue
            for v in FCST_VARIABLES:
                c = f"{m}__{v}_previous_day{d}"
                if c in fc:
                    cols[f"{m}__{v}"] = fc[c]
        f = pd.DataFrame(cols)

        core = f[[f"{m}__{var}" for m in CORE_MODELS]]
        f["core_mean"] = core.mean(axis=1).where(core.notna().sum(axis=1) >= 3)
        f["core_std"] = core.std(axis=1)
        # each model's deviation from the core mean (much easier for trees than raw values)
        for m in site.models:
            if f"{m}__{var}" in f:
                f[f"{m}__{var}_dev"] = f[f"{m}__{var}"] - f["core_mean"]
        for v in FCST_VARIABLES:
            if v != var:
                f[f"core_mean__{v}"] = f[[f"{m}__{v}" for m in CORE_MODELS]].mean(axis=1)

        # information available at issue time (valid time - 24*d hours)
        lag = pd.Timedelta(hours=24 * d)
        issue_times = f.index - lag
        f["obs_at_issue"] = obs.reindex(issue_times).to_numpy()
        f["err_at_issue"] = f["obs_at_issue"] - f["core_mean"].reindex(issue_times).to_numpy()

        f["lead"] = d
        f["obs"] = obs.reindex(f.index).to_numpy()
        per_lead.append(f)

    df = pd.concat(per_lead)
    hour = df.index.hour + df.index.minute / 60
    doy = df.index.dayofyear
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df["y"] = df["obs"] - df["core_mean"]
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("obs", "y") and not c.startswith("pred_")]
