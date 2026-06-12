"""
Phase 2: Fetch actual game results for the prediction window from China-accessible sources
and merge them into data/raw/games_2025-26.csv so evaluation can match predictions.

Used before evaluate_predictions() in the cycle so that the 3 dates in predictions_latest.csv
have correct result data in raw, guaranteeing evaluation can run.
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
from src.phase0_ingest.phase0_ingest_chineseversion.espn_to_raw_schema import (
    convert_espn_team_box_to_raw,
)

logger = logging.getLogger(__name__)

# Same China-accessible hoopR base as Phase 0 China ingest
HOOPR_BASE_URL = getattr(
    config,
    "HOOPR_BASE_URL",
    "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/team_box/parquet",
)
REQUEST_TIMEOUT = 60
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0
# Current season for evaluation window
EVALUATION_SEASON = "2025-26"
HOOPR_YEAR_FOR_2025_26 = 2026


def get_schedule_from_hoopr_for_dates(
    target_dates: set[str],
    season: str = EVALUATION_SEASON,
) -> list[dict]:
    """
    Fetch schedule (games) for the given dates from hoopR team_box parquet.

    Returns list of game dicts compatible with build_features_for_inference:
    {game_date, home_team_id, away_team_id, home_team_abbr, away_team_abbr, home_team_name, away_team_name}.
    """
    if not target_dates:
        return []

    raw_df = fetch_results_from_china_for_dates(target_dates, season=season)
    if raw_df.empty:
        return []

    games = []
    for _, row in raw_df.iterrows():
        games.append({
            "game_id": row.get("game_id") or "",
            "game_date": str(row["game_date"])[:10],
            "home_team_id": int(row["home_team_id"]),
            "away_team_id": int(row["away_team_id"]),
            "home_team_abbr": str(row["home_team_abbr"]),
            "away_team_abbr": str(row["away_team_abbr"]),
            "home_team_name": str(row.get("home_team_name") or ""),
            "away_team_name": str(row.get("away_team_name") or ""),
        })
    return games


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


def _load_team_box_parquet(year: int) -> Optional[pd.DataFrame]:
    """
    Load team_box parquet for the given hoopR year (e.g. 2026 for 2025-26).
    Tries: primary URL (HOOPR_BASE_URL) -> mirror (CHINA_DATA_BASE_URL) -> local (CHINA_LOCAL_DATA_DIR).
    Returns DataFrame or None. Logs which source was used when fallback is used.
    """
    base = HOOPR_BASE_URL.rstrip("/")
    url = f"{base}/team_box_{year}.parquet"
    content = _fetch_url(url)
    if content is not None:
        try:
            df = pd.read_parquet(io.BytesIO(content))
            if df is not None and not df.empty and "game_date" in df.columns:
                return df
        except Exception as e:
            logger.warning("Failed to parse primary hoopR parquet: %s", e)

    # Fallback 1: mirror (Gitee)
    china_base = getattr(config, "CHINA_DATA_BASE_URL", "") or os.environ.get("CHINA_DATA_BASE_URL", "")
    if china_base:
        mirror_url = f"{china_base.rstrip('/')}/team_box_{year}.parquet"
        content = _fetch_url(mirror_url)
        if content is not None:
            try:
                df = pd.read_parquet(io.BytesIO(content))
                if df is not None and not df.empty and "game_date" in df.columns:
                    logger.info("Using team_box from mirror: %s", mirror_url)
                    return df
            except Exception as e:
                logger.warning("Failed to parse mirror parquet: %s", e)

    # Fallback 2: local directory
    local_dir = getattr(config, "CHINA_LOCAL_DATA_DIR", "") or os.environ.get("CHINA_LOCAL_DATA_DIR", "")
    if local_dir and os.path.isdir(local_dir):
        path = os.path.join(local_dir, f"team_box_{year}.parquet")
        if os.path.isfile(path):
            try:
                df = pd.read_parquet(path)
                if df is not None and not df.empty and "game_date" in df.columns:
                    logger.info("Using team_box from local: %s", path)
                    return df
            except Exception as e:
                logger.warning("Failed to load local parquet %s: %s", path, e)

    logger.warning("Could not load team_box from primary, mirror, or local for year %s", year)
    return None


def get_prediction_window_dates(predictions_path: str) -> set[str]:
    """
    Read predictions_latest.csv and return the set of game dates (YYYY-MM-DD)
    so we know which dates to fetch results for.
    """
    if not os.path.isfile(predictions_path):
        return set()
    try:
        df = pd.read_csv(predictions_path)
        if "game_date" not in df.columns or df.empty:
            return set()
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
        return set(df["game_date"].astype(str).str[:10].tolist())
    except Exception as e:
        logger.warning("Could not read prediction dates from %s: %s", predictions_path, e)
        return set()


def fetch_results_from_china_for_dates(
    target_dates: set[str],
    season: str = EVALUATION_SEASON,
) -> pd.DataFrame:
    """
    Fetch game results for the given dates from China-accessible hoopR parquet.
    Tries primary URL -> mirror (CHINA_DATA_BASE_URL) -> local (CHINA_LOCAL_DATA_DIR).
    Returns a DataFrame in RAW_GAME_COLUMNS schema (only rows for target_dates).
    """
    if not target_dates:
        return pd.DataFrame(columns=config.RAW_GAME_COLUMNS)

    full_df = _load_team_box_parquet(HOOPR_YEAR_FOR_2025_26)
    if full_df is None or full_df.empty:
        return pd.DataFrame(columns=config.RAW_GAME_COLUMNS)

    full_df = full_df.copy()
    full_df["_game_date_norm"] = pd.to_datetime(full_df["game_date"]).dt.strftime("%Y-%m-%d")
    filtered = full_df[full_df["_game_date_norm"].astype(str).str[:10].isin(target_dates)]
    if filtered.empty:
        logger.info("No hoopR rows for evaluation dates %s", sorted(target_dates))
        return pd.DataFrame(columns=config.RAW_GAME_COLUMNS)

    date_to_iso = max(target_dates)
    raw_df = convert_espn_team_box_to_raw(
        filtered,
        season=season,
        game_type="Regular Season",
        date_to_iso=date_to_iso,
    )
    return raw_df


def merge_results_into_raw(new_games: pd.DataFrame, season: str) -> int:
    """
    Merge new_games into data/raw/games_{season}.csv.
    Dedupe by (game_date, home_team_abbr, away_team_abbr), keeping new data last.
    Returns number of rows added (that were not already present).
    """
    if new_games.empty:
        return 0

    path = config.get_raw_games_path(season)
    utils.ensure_dir(config.RAW_DIR)

    if not os.path.isfile(path):
        utils.write_games_csv(new_games, path, config.RAW_GAME_COLUMNS)
        return len(new_games)

    existing = utils.read_games_csv(path)
    if existing.empty:
        utils.write_games_csv(new_games, path, config.RAW_GAME_COLUMNS)
        return len(new_games)

    existing = existing.reindex(columns=config.RAW_GAME_COLUMNS, fill_value=None)
    new_games = new_games.reindex(columns=config.RAW_GAME_COLUMNS, fill_value=None)
    combined = pd.concat([existing, new_games], ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["game_date", "home_team_abbr", "away_team_abbr"],
        keep="last",
    )
    combined = combined.sort_values("game_date").reset_index(drop=True)
    utils.write_games_csv(combined, path, config.RAW_GAME_COLUMNS)
    added = len(combined) - len(existing)
    logger.info(
        "Merged evaluation results into %s: %d new rows (total %d)",
        path,
        added,
        len(combined),
    )
    return added


def refresh_raw_for_evaluation(
    predictions_path: str,
    season: str = EVALUATION_SEASON,
) -> int:
    """
    Ensure data/raw/games_{season}.csv contains actual results for every date
    in predictions_latest.csv by fetching from China-accessible sources and merging.

    Call this before evaluate_predictions() in the cycle.
    Returns number of game rows added to raw.
    """
    dates = get_prediction_window_dates(predictions_path)
    if not dates:
        return 0

    logger.info("Fetching evaluation results from China for dates: %s", sorted(dates))
    new_games = fetch_results_from_china_for_dates(dates, season=season)
    if new_games.empty:
        return 0

    return merge_results_into_raw(new_games, season)


def refresh_raw_for_evaluation_inter(
    predictions_path: str,
    season: str = EVALUATION_SEASON,
) -> int:
    """
    Ensure data/raw/games_{season}.csv contains actual results for every date
    in predictions_latest.csv by fetching from NBA API (LeagueGameFinder) and merging.

    Used by cycle_manager.py (international mode) for up-to-date data.
    Returns number of game rows added to raw.
    """
    dates = get_prediction_window_dates(predictions_path)
    if not dates:
        return 0

    date_from = min(dates)
    date_to = max(dates)
    logger.info(
        "Fetching evaluation results from NBA API for dates: %s to %s",
        date_from,
        date_to,
    )

    from src.phase0_ingest.ingester import (
        _fetch_games_with_retry,
        _merge_games_by_id,
    )

    all_dfs = []
    for conference in ("West", "East"):
        try:
            df = _fetch_games_with_retry(
                season=season,
                conference=conference,
                date_from=date_from,
                date_to=date_to,
                season_type="Regular Season",
            )
            if not df.empty:
                all_dfs.append(df)
        except RuntimeError as e:
            logger.warning("NBA API fetch failed for evaluation dates: %s", e)
            return 0

    if not all_dfs:
        return 0

    combined = pd.concat(all_dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset=["GAME_ID", "TEAM_ID"], keep="first")

    raw_df = _merge_games_by_id(combined, season=season, game_type="Regular Season")
    if raw_df.empty:
        return 0

    # Filter to only target dates (ingester may include nearby games)
    raw_df["game_date"] = pd.to_datetime(raw_df["game_date"]).dt.strftime("%Y-%m-%d")
    raw_df = raw_df[raw_df["game_date"].astype(str).str[:10].isin(dates)]

    if raw_df.empty:
        return 0

    return merge_results_into_raw(raw_df, season)


def refresh_raw_for_evaluation_inter(
    predictions_path: str,
    season: str = EVALUATION_SEASON,
) -> int:
    """
    Ensure data/raw/games_{season}.csv contains actual results for every date
    in predictions_latest.csv by fetching from NBA API (LeagueGameFinder).

    Used by international cycle (--inter) for up-to-date data. Call before evaluate_predictions().
    Returns number of game rows added to raw.
    """
    dates = get_prediction_window_dates(predictions_path)
    if not dates:
        return 0

    date_min = min(dates)
    date_max = max(dates)

    from src.phase0_ingest.ingester import (
        _fetch_games_with_retry,
        _merge_games_by_id,
    )

    logger.info(
        "Fetching evaluation results from NBA API for dates: %s to %s",
        date_min,
        date_max,
    )

    all_dfs = []
    for conference in ("West", "East"):
        try:
            df = _fetch_games_with_retry(
                season=season,
                conference=conference,
                date_from=date_min,
                date_to=date_max,
                season_type="Regular Season",
            )
            if not df.empty:
                all_dfs.append(df)
        except RuntimeError as e:
            logger.warning("NBA API evaluation fetch failed for %s: %s", conference, e)
            continue

    if not all_dfs:
        return 0

    combined = pd.concat(all_dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset=["GAME_ID", "TEAM_ID"], keep="first")

    raw_df = _merge_games_by_id(combined, season=season, game_type="Regular Season")
    if raw_df.empty:
        return 0

    return merge_results_into_raw(raw_df, season)
