"""Archived NWP/AI forecasts from the Open-Meteo Previous Runs API.

`<var>_previous_dayN` = the value for a valid time as forecast N*24 h earlier. Chunks are
cached as parquet so re-runs only fetch what is new. Free tier: non-commercial use,
10k calls/day, 5k/hour, 600/minute (a call with >10 variables or >2 weeks counts as
several), so requests are paced.
"""

import time
from pathlib import Path

import pandas as pd
import requests

from .paths import RAW, USER_AGENT
from .sites import ARCHIVE_START, FCST_VARIABLES, LEAD_DAYS, MODEL_START, Site

API = "https://previous-runs-api.open-meteo.com/v1/forecast"
CHUNK_DAYS = 92
MIN_INTERVAL_S = 2.0
_last_request = 0.0


class RateLimited(RuntimeError):
    pass


def _get(params: dict) -> dict:
    global _last_request
    for attempt in range(6):
        wait = MIN_INTERVAL_S - (time.time() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.time()
        r = requests.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=120)
        if r.status_code == 429 or (r.status_code >= 400 and "limit" in r.text.lower()):
            reason = r.json().get("reason", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
            if "inute" in reason:
                print(f"    minutely limit hit, sleeping 65 s ({reason})")
                time.sleep(65)
                continue
            raise RateLimited(f"{reason} -- cached chunks are kept; rerun later to resume.")
        if r.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        try:
            return r.json()
        except ValueError:  # occasionally an empty/truncated body under load -> retry
            print(f"    non-JSON response ({len(r.content)} bytes), retrying")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"giving up after retries: {params.get('models')} {params.get('start_date')}")


def _chunks(start: pd.Timestamp, end: pd.Timestamp):
    s = start
    while s <= end:
        e = min(s + pd.Timedelta(days=CHUNK_DAYS - 1), end)
        yield s, e
        s = e + pd.Timedelta(days=1)


def fetch_model(site: Site, model: str, end: pd.Timestamp | None = None, verbose: bool = True) -> pd.DataFrame:
    max_lead = site.models[model]
    leads = [d for d in LEAD_DAYS if d <= max_lead]
    cols = [f"{v}_previous_day{d}" for v in FCST_VARIABLES for d in leads]
    today = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    end = end or today - pd.Timedelta(days=1)
    start = pd.Timestamp(MODEL_START.get(model, ARCHIVE_START))
    cache_dir: Path = RAW / "forecasts" / site.key / model
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for s, e in _chunks(start, end):
        # Complete chunks (all lead days issued) are cached for good; the newest, still
        # growing chunk is cached as "partial" and reused for 12 h.
        complete = e < today - pd.Timedelta(days=max(LEAD_DAYS) + 2)
        path = cache_dir / f"{s:%Y%m%d}_{e:%Y%m%d}{'' if complete else '_partial'}.parquet"
        if path.exists() and (complete or time.time() - path.stat().st_mtime < 12 * 3600):
            frames.append(pd.read_parquet(path))
            continue
        for old in cache_dir.glob(f"{s:%Y%m%d}_*_partial.parquet"):
            old.unlink()
        js = _get({
            "latitude": site.lat, "longitude": site.lon, "elevation": site.elevation,
            "hourly": ",".join(cols), "models": model,
            "start_date": f"{s:%Y-%m-%d}", "end_date": f"{e:%Y-%m-%d}",
            "wind_speed_unit": "ms", "timezone": "GMT",
        })
        h = js["hourly"]
        df = pd.DataFrame({c: h.get(c) for c in cols}, index=pd.to_datetime(h["time"]).tz_localize("UTC"), dtype=float)
        df.index.name = "time"
        df.to_parquet(path)
        frames.append(df)
        if verbose:
            n = int(df[f"temperature_2m_previous_day{leads[0]}"].notna().sum())
            print(f"    {model:32s} {s:%Y-%m-%d}..{e:%Y-%m-%d}  t2m@day{leads[0]} non-null: {n}/{len(df)}")
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="last")]


def load_forecasts(site: Site, models: list[str] | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    return {m: fetch_model(site, m, verbose=verbose) for m in (models or site.models)}
