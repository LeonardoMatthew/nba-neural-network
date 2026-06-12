"""
Phase 0 China version: Ingest NBA data from China-accessible sources.

Strategies (in order):
  A. hoopR GitHub parquet
  B. Configurable URL mirror (Gitee)
  C. Kaggle API
  D. Local files
"""

import io
import logging
import os
import time
from typing import Optional

import pandas as pd
import requests

from src import config
from src import utils
from src.phase0_ingest.ingester import print_ingest_summary
from src.phase0_ingest.phase0_ingest_chineseversion.espn_to_raw_schema import (
    convert_espn_team_box_to_raw,
)

logger = logging.getLogger(__name__)

def _get_hoopr_base_url() -> str:
    return getattr(
        config, "HOOPR_BASE_URL",
        "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/team_box/parquet",
    )


def _get_china_base_url() -> str:
    return getattr(config, "CHINA_DATA_BASE_URL", "") or os.environ.get("CHINA_DATA_BASE_URL", "")


def _get_china_local_dir() -> str:
    return getattr(config, "CHINA_LOCAL_DATA_DIR", "") or os.environ.get("CHINA_LOCAL_DATA_DIR", "")

# Season -> hoopR parquet year(s). hoopR uses season END year in filename.
# team_box_2024 = 2023-24 season (Oct 2023 - Jun 2024), etc.
SEASON_TO_HOOPR_YEARS: dict[str, list[int]] = {
    "2023-24": [2024],
    "2024-25": [2025],
    "2025-26": [2026],
}

REQUEST_TIMEOUT = 60
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0


def _fetch_url(url: str) -> Optional[bytes]:
    """Fetch URL with retries. Returns response content or None."""
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(url, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            return r.content
        except Exception as e:
            logger.warning("Fetch %s attempt %d failed: %s", url, attempt + 1, e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF ** (attempt + 1))
    return None


def _fetch_hoopr_parquet(season: str, date_to_iso: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Fetch and merge hoopR parquet for a season. Returns DataFrame or None."""
    years = SEASON_TO_HOOPR_YEARS.get(season, [])
    if not years:
        return None

    all_dfs = []
    base = _get_hoopr_base_url()
    for year in years:
        url = f"{base.rstrip('/')}/team_box_{year}.parquet"
        content = _fetch_url(url)
        if content is None:
            logger.warning("Could not fetch %s", url)
            continue
        try:
            df = pd.read_parquet(io.BytesIO(content))
            all_dfs.append(df)
            logger.info("Fetched team_box_%s.parquet: %d rows", year, len(df))
        except Exception as e:
            logger.warning("Failed to parse parquet for %s: %s", year, e)

    if not all_dfs:
        return None

    combined = pd.concat(all_dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset=["game_id", "team_id"], keep="first")
    return combined


def _fetch_mirror_csv(season: str) -> Optional[pd.DataFrame]:
    """Fetch games_{season}.csv from CHINA_DATA_BASE_URL."""
    base = _get_china_base_url().rstrip("/")
    if not base:
        return None
    url = f"{base}/games_{season}.csv"
    content = _fetch_url(url)
    if content is None:
        return None
    try:
        df = pd.read_csv(io.BytesIO(content))
        logger.info("Fetched from mirror: %s (%d rows)", url, len(df))
        return df
    except Exception as e:
        logger.warning("Failed to parse CSV from mirror: %s", e)
        return None


def _fetch_mirror_parquet(season: str, date_to_iso: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Fetch team_box parquet from mirror if base URL is set."""
    base = _get_china_base_url().rstrip("/")
    if not base:
        return None
    years = SEASON_TO_HOOPR_YEARS.get(season, [])
    all_dfs = []
    for year in years:
        url = f"{base}/team_box_{year}.parquet"
        content = _fetch_url(url)
        if content is None:
            continue
        try:
            df = pd.read_parquet(io.BytesIO(content))
            all_dfs.append(df)
        except Exception:
            continue
    if not all_dfs:
        return None
    return pd.concat(all_dfs, ignore_index=True).drop_duplicates(subset=["game_id", "team_id"], keep="first")


def _load_local_csv(season: str) -> Optional[pd.DataFrame]:
    """Load games_{season}.csv from CHINA_LOCAL_DATA_DIR."""
    local_dir = _get_china_local_dir()
    if not local_dir or not os.path.isdir(local_dir):
        return None
    path = os.path.join(local_dir, f"games_{season}.csv")
    if not os.path.isfile(path):
        return None
    try:
        df = pd.read_csv(path)
        logger.info("Loaded local: %s (%d rows)", path, len(df))
        return df
    except Exception as e:
        logger.warning("Failed to load local CSV %s: %s", path, e)
        return None


def _try_kaggle(season: str) -> Optional[pd.DataFrame]:
    """Try to download from Kaggle wyattowalsh/basketball."""
    try:
        import kaggle
        kaggle.api.authenticate()
        # wyattowalsh/basketball has different schema - would need converter
        # For now, skip; user can use local/mirror with pre-converted CSVs
        logger.info("Kaggle strategy not fully implemented; use mirror or local CSV")
        return None
    except ImportError:
        logger.debug("kaggle package not installed")
        return None
    except Exception as e:
        logger.warning("Kaggle fetch failed: %s", e)
        return None


def _ingest_one_season_china(
    season: str,
    is_current: bool,
    date_to_iso: Optional[str],
) -> Optional[str]:
    """
    Fetch one season via China strategies, convert, write. Returns path or None.
    """
    logger.info("Processing season %s (China sources)", season)

    raw_df: Optional[pd.DataFrame] = None
    source = ""
    is_csv_direct = False

    # Strategy A: hoopR GitHub
    raw_df = _fetch_hoopr_parquet(season, date_to_iso)
    if raw_df is not None:
        source = "hoopR GitHub"

    # Strategy B: Mirror CSV (already in our schema)
    if raw_df is None:
        df_csv = _fetch_mirror_csv(season)
        if df_csv is not None:
            # Check if already has our schema
            if "home_team_id" in df_csv.columns and "away_team_id" in df_csv.columns:
                raw_df = df_csv
                source = "mirror CSV"
                is_csv_direct = True
            else:
                raw_df = None

    # Strategy B alt: Mirror parquet
    if raw_df is None:
        raw_df = _fetch_mirror_parquet(season, date_to_iso)
        if raw_df is not None:
            source = "mirror parquet"

    # Strategy C: Kaggle
    if raw_df is None:
        raw_df = _try_kaggle(season)
        if raw_df is not None:
            source = "Kaggle"

    # Strategy D: Local
    if raw_df is None:
        df_local = _load_local_csv(season)
        if df_local is not None:
            if "home_team_id" in df_local.columns:
                raw_df = df_local
                source = "local CSV"
                is_csv_direct = True
            else:
                raw_df = None

    if raw_df is None or raw_df.empty:
        logger.warning("Season %s: No data from any China source", season)
        return None

    logger.info("Season %s: Got data from %s (%d rows)", season, source, len(raw_df))

    if is_csv_direct:
        clean_df = raw_df
        for col in config.RAW_GAME_COLUMNS:
            if col not in clean_df.columns:
                clean_df[col] = None
        clean_df = clean_df[config.RAW_GAME_COLUMNS]
    else:
        # Full seasons: cap at regular season end. Current season: cap at date_to_iso.
        if is_current and date_to_iso:
            cap = date_to_iso
        else:
            # Use regular season end from config
            cap = None
            if season in config.SEASON_DATE_RANGES:
                _, end = config.SEASON_DATE_RANGES[season]
                cap = end
        clean_df = convert_espn_team_box_to_raw(
            raw_df, season=season, game_type="Regular Season", date_to_iso=cap
        )

    if clean_df.empty:
        logger.warning("Season %s: No games after conversion", season)
        return None

    if is_current and date_to_iso:
        before = len(clean_df)
        clean_df = clean_df[clean_df["game_date"] <= date_to_iso]
        logger.info("Season %s: Filtered to date <= %s: %d -> %d", season, date_to_iso, before, len(clean_df))

    path = config.get_raw_games_path(season)
    utils.ensure_dir(config.RAW_DIR)
    utils.write_games_csv(clean_df, path, config.RAW_GAME_COLUMNS)
    logger.info("Season %s: Written to %s", season, path)
    return path


def run_china_ingest(
    seasons: Optional[list[str]] = None,
    date_to_iso: Optional[str] = None,
) -> list[str]:
    """
    Ingest NBA game data using China-accessible sources.

    Tries: hoopR GitHub -> mirror URL -> Kaggle -> local folder.
    Writes to data/raw/games_{season}.csv in project RAW_GAME_COLUMNS schema.

    Args:
        seasons: List of season strings. Default: config.SEASONS
        date_to_iso: Cap for current season (default: today)

    Returns:
        List of written file paths
    """
    seasons = seasons or config.SEASONS
    date_to_iso = date_to_iso or config.get_today_iso()
    current_season = seasons[-1] if seasons else None

    utils.ensure_dir(config.RAW_DIR)
    written: list[str] = []

    logger.info("China ingest for seasons: %s, date cap: %s", seasons, date_to_iso)

    for season in seasons:
        is_current = season == current_season
        path = _ingest_one_season_china(
            season=season,
            is_current=is_current,
            date_to_iso=date_to_iso if is_current else None,
        )
        if path:
            written.append(path)

    print("\n" + "=" * 60)
    print("PHASE 0 CHINA INGEST SUMMARY")
    print("=" * 60)
    print_ingest_summary(written, current_season=current_season)

    return written
