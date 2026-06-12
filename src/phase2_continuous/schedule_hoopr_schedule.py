"""
Fetch future schedule from hoopR schedule parquet (nba_schedule_YYYY.parquet).

Used when the 3-day window is in the future (d3 >= today). Output is canonical
game dicts so when results later appear in team_box and get merged, evaluation aligns.

China backup: tries primary URL -> mirror (HOOPR_SCHEDULE_MIRROR_BASE_URL) -> local (CHINA_LOCAL_DATA_DIR).
"""

import io
import logging
import os
import time
from typing import Any

import pandas as pd
import requests

from src import config
from src.config_china import (
    HOOPR_SCHEDULE_MIRROR_BASE_URL,
    HOOPR_SCHEDULE_PARQUET_BASE_URL,
    HOOPR_SCHEDULE_YEAR,
)
from src.phase2_continuous.schedule_normalize import game_dict_from_schedule_row

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = 30
MAX_RETRIES = 2
RETRY_BACKOFF = 2.0

# Column name aliases for hoopR schedule parquet (load_nba_schedule: home_abbreviation, away_abbreviation, game_date)
HOME_ABBR_COLS = ["home_abbreviation", "home_abbr", "home_team_abbr"]
AWAY_ABBR_COLS = ["away_abbreviation", "away_abbr", "away_team_abbr"]
DATE_COLS = ["game_date", "date", "game_date_time"]


def _get_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _fetch_parquet(url: str) -> pd.DataFrame | None:
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(url, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            return pd.read_parquet(io.BytesIO(r.content))
        except Exception as e:
            logger.warning("Fetch schedule parquet attempt %d failed: %s", attempt + 1, e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF ** (attempt + 1))
    return None


def _load_schedule_parquet(year: int) -> pd.DataFrame | None:
    """
    Load nba_schedule parquet for the given year.
    Tries: primary URL -> mirror (HOOPR_SCHEDULE_MIRROR_BASE_URL) -> local (CHINA_LOCAL_DATA_DIR).
    Returns DataFrame or None. Logs when fallback is used.
    """
    base = HOOPR_SCHEDULE_PARQUET_BASE_URL.rstrip("/")
    url = f"{base}/nba_schedule_{year}.parquet"
    df = _fetch_parquet(url)
    if df is not None and not df.empty:
        return df

    # Fallback 1: mirror
    if HOOPR_SCHEDULE_MIRROR_BASE_URL:
        mirror_url = f"{HOOPR_SCHEDULE_MIRROR_BASE_URL.rstrip('/')}/nba_schedule_{year}.parquet"
        df = _fetch_parquet(mirror_url)
        if df is not None and not df.empty:
            logger.info("Using schedule parquet from mirror: %s", mirror_url)
            return df

    # Fallback 2: local directory
    local_dir = getattr(config, "CHINA_LOCAL_DATA_DIR", "") or os.environ.get("CHINA_LOCAL_DATA_DIR", "")
    if local_dir and os.path.isdir(local_dir):
        path = os.path.join(local_dir, f"nba_schedule_{year}.parquet")
        if os.path.isfile(path):
            try:
                df = pd.read_parquet(path)
                if df is not None and not df.empty:
                    logger.info("Using schedule parquet from local: %s", path)
                    return df
            except Exception as e:
                logger.warning("Failed to load local schedule parquet %s: %s", path, e)

    logger.debug("Could not load schedule parquet from primary, mirror, or local for year %s", year)
    return None


def get_schedule_from_hoopr_schedule(
    window_dates: set[str],
    season_year: int | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch schedule for the given dates from hoopR schedule parquet; return canonical game dicts.

    season_year: year for nba_schedule_YYYY.parquet (e.g. 2026 for 2025-26). Default from config.
    """
    if not window_dates:
        return []

    year = season_year if season_year is not None else HOOPR_SCHEDULE_YEAR
    df = _load_schedule_parquet(year)
    if df is None or df.empty:
        return []

    date_col = _get_col(df, DATE_COLS)
    home_col = _get_col(df, HOME_ABBR_COLS)
    away_col = _get_col(df, AWAY_ABBR_COLS)
    if not date_col or not home_col or not away_col:
        logger.warning(
            "hoopR schedule parquet missing date/home/away columns. Have: %s",
            list(df.columns),
        )
        return []

    df = df.copy()
    df["_game_date_norm"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
    filtered = df[df["_game_date_norm"].astype(str).str[:10].isin(window_dates)]
    if filtered.empty:
        return []

    games = []
    for _, row in filtered.iterrows():
        gd = str(row["_game_date_norm"])[:10]
        home_raw = row.get(home_col)
        away_raw = row.get(away_col)
        if pd.isna(home_raw) or pd.isna(away_raw):
            continue
        g = game_dict_from_schedule_row(
            gd,
            str(home_raw).strip(),
            str(away_raw).strip(),
            use_espn_canonical=True,
        )
        if g:
            games.append(g)
    return games
