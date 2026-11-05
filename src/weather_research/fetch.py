"""Download observations and archived forecasts for the configured sites.

    uv run python -m weather_research.fetch                 # everything
    uv run python -m weather_research.fetch --site telde --obs-only
"""

import argparse

import pandas as pd

from .forecasts import RateLimited, load_forecasts
from .obs import load_obs
from .paths import PROCESSED
from .sites import SITES


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", choices=list(SITES), action="append")
    ap.add_argument("--obs-only", action="store_true")
    ap.add_argument("--models", nargs="+", help="only fetch/cache these models (skips writing the combined file)")
    args = ap.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)

    for key in args.site or list(SITES):
        site = SITES[key]
        print(f"== {site.name}")
        obs = load_obs(site)
        obs.to_parquet(PROCESSED / f"obs_{key}.parquet")
        recent = obs[obs.index >= "2024-01-01"]
        print(f"  obs: {obs.index.min():%Y-%m-%d} .. {obs.index.max():%Y-%m-%d %H:%M}, "
              f"coverage since 2024: " + ", ".join(f"{c}={recent[c].notna().mean():.0%}" for c in site.targets))
        if args.obs_only:
            continue
        try:
            fc = load_forecasts(site, models=args.models)
        except RateLimited as e:
            print(f"  !! {e}")
            return
        if args.models:
            continue
        wide = pd.concat({m: df for m, df in fc.items()}, axis=1)  # columns: (model, var_previous_dayN)
        wide.columns = [f"{m}__{c}" for m, c in wide.columns]
        wide.to_parquet(PROCESSED / f"fcst_{key}.parquet")
        print(f"  forecasts: {wide.shape[1]} columns, {wide.index.min():%Y-%m-%d} .. {wide.index.max():%Y-%m-%d}")


if __name__ == "__main__":
    main()
