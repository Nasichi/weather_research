"""Station observations -> hourly UTC DataFrame with standard columns.

Columns (where available): t2m [°C], td2m [°C], rh [%], ws10m [m/s], precip [mm/h].
"""

import io
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .paths import RAW, USER_AGENT
from .sites import Site

# ---------------------------------------------------------------- DWD (Germany)
DWD_BASE = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly"
# group directory -> (file code, {DWD column: our column})
DWD_GROUPS = {
    "air_temperature": ("TU", {"TT_TU": "t2m", "RF_TU": "rh"}),
    "dew_point": ("TD", {"TD": "td2m"}),
    "precipitation": ("RR", {"R1": "precip"}),
}


def _download(url: str, dest: Path, max_age_s: float | None = None) -> Path:
    """Download url to dest unless a cached copy exists (and is younger than max_age_s)."""
    if dest.exists() and (max_age_s is None or time.time() - dest.stat().st_mtime < max_age_s):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def _read_dwd_zip(path: Path, colmap: dict[str, str]) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.startswith("produkt_"))
        df = pd.read_csv(io.BytesIO(z.read(name)), sep=";", na_values=[-999, "-999"], skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df["time"] = pd.to_datetime(df["MESS_DATUM"].astype(str), format="%Y%m%d%H", utc=True)
    return df.set_index("time")[list(colmap)].rename(columns=colmap).astype(float)


def load_dwd(station: str) -> pd.DataFrame:
    out = []
    for group, (code, colmap) in DWD_GROUPS.items():
        parts = []
        # historical (quality-controlled, up to end of last year): file name contains dates
        listing = requests.get(f"{DWD_BASE}/{group}/historical/", headers={"User-Agent": USER_AGENT}, timeout=60).text
        m = re.search(rf"stundenwerte_{code}_{station}_\d+_\d+_hist\.zip", listing)
        if m:
            p = _download(f"{DWD_BASE}/{group}/historical/{m.group(0)}", RAW / "obs" / "dwd" / m.group(0))
            parts.append(_read_dwd_zip(p, colmap))
        # recent (last ~500 days, refreshed daily)
        fn = f"stundenwerte_{code}_{station}_akt.zip"
        p = _download(f"{DWD_BASE}/{group}/recent/{fn}", RAW / "obs" / "dwd" / fn, max_age_s=12 * 3600)
        parts.append(_read_dwd_zip(p, colmap))
        g = pd.concat(parts)
        g = g[~g.index.duplicated(keep="first")]  # prefer historical (QC'd) where both exist
        out.append(g)
    return pd.concat(out, axis=1).sort_index()


# ---------------------------------------------------------------- Meteostat (global)
MS_URL = "https://data.meteostat.net/hourly/{year}/{station}.csv.gz"
# Allowlist of *observation* sources. Meteostat also fills gaps with forecasts
# (e.g. "dwd_mosmix"), which must never be used as ground truth.
MS_OBS_SOURCES = {"isd_lite", "metar", "dwd_poi", "synop"}
# Per-variable exclusions. GCLP (60030): Meteostat's METAR wind is ~1/3 lower than ISD-lite
# and DWD POI at the same hours of day (values look like knots partly read as km/h), and
# since Sep 2025 METAR supplies 2/3 of all hours -> wind uses ISD-lite / DWD POI only
# (3-hourly synoptic hours from Sep 2025 on).
MS_EXCLUDE = {"wspd": {"metar"}}


def magnus_dewpoint(t: pd.Series, rh: pd.Series) -> pd.Series:
    a, b = 17.625, 243.04
    g = np.log(rh.clip(1, 100) / 100) + a * t / (b + t)
    return b * g / (a - g)


def load_meteostat(station: str, start_year: int = 2023) -> pd.DataFrame:
    frames = []
    this_year = pd.Timestamp.now(tz="UTC").year
    for year in range(start_year, this_year + 1):
        dest = RAW / "obs" / "meteostat" / f"{station}_{year}.csv.gz"
        _download(MS_URL.format(year=year, station=station), dest,
                  max_age_s=12 * 3600 if year == this_year else None)
        frames.append(pd.read_csv(dest))
    d = pd.concat(frames, ignore_index=True)
    d.index = pd.to_datetime(d[["year", "month", "day", "hour"]]).dt.tz_localize("UTC")
    d.index.name = "time"
    out = pd.DataFrame(index=d.index)
    for src_col, col in (("temp", "t2m"), ("rhum", "rh"), ("wspd", "ws10m")):
        ok = d[f"{src_col}_source"].isin(MS_OBS_SOURCES - MS_EXCLUDE.get(src_col, set()))
        out[col] = d[src_col].where(ok).astype(float)
    out["ws10m"] = out["ws10m"] / 3.6  # km/h -> m/s
    out["td2m"] = magnus_dewpoint(out["t2m"], out["rh"])
    out["t2m_source"] = d["temp_source"].where(d["temp_source"].isin(MS_OBS_SOURCES))
    return out[out.index <= pd.Timestamp.now(tz="UTC")].sort_index()


def load_obs(site: Site) -> pd.DataFrame:
    if site.obs_source == "dwd":
        df = load_dwd(site.obs_station)
    elif site.obs_source == "meteostat":
        df = load_meteostat(site.obs_station)
    else:
        raise ValueError(site.obs_source)
    # basic plausibility filter
    for col, lo, hi in (("t2m", -40, 50), ("td2m", -50, 35), ("ws10m", 0, 60), ("precip", 0, 150)):
        if col in df:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
    return df
