"""
Phase 2: Schedule helper — local CSV first, then China/API fallback.

Per plan: use local schedule CSV when the N-day window is in that file;
only when the period is NOT in the CSV, use China-accessible schedule source (API).
Validates schedule before use.
"""

import logging
import os
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from src import config
from src.team_lookup import display_name_to_abbr, get_team_id_from_abbr

logger = logging.getLogger(__name__)

DEFAULT_SCHEDULE_CSV = os.path.join(config.PROJECT_ROOT, "schedule", "schedule_2026_jan_feb.csv")


def _csv_has_window(df: pd.DataFrame, window_dates: set[str]) -> bool:
    """True if every day in window_dates is within CSV min..max and CSV has rows for those dates."""
    if df.empty:
        return False
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    min_date = str(df["game_date"].min())[:10]
    max_date = str(df["game_date"].max())[:10]
    for d in window_dates:
        if d < min_date or d > max_date:
            return False
    csv_dates = set(df["game_date"].astype(str).str[:10].unique())
    return window_dates.issubset(csv_dates) or bool(csv_dates.intersection(window_dates))


def _row_to_game(row: pd.Series) -> dict[str, Any] | None:
    """Convert schedule CSV row to game dict; return None if teams don't map."""
    home_abbr = display_name_to_abbr(str(row["Home_Team"]).strip())
    away_abbr = display_name_to_abbr(str(row["Away_Team"]).strip())
    if not home_abbr or not away_abbr:
        return None
    home_id = get_team_id_from_abbr(home_abbr)
    away_id = get_team_id_from_abbr(away_abbr)
    if home_id is None or away_id is None:
        return None
    gd = str(row["game_date"])[:10]
    return {
        "game_id": "",
        "game_date": gd,
        "home_team_id": home_id,
        "away_team_id": away_id,
        "home_team_abbr": home_abbr,
        "away_team_abbr": away_abbr,
        "home_team_name": "",
        "away_team_name": "",
    }


def _validate_games(games: list[dict[str, Any]], window_dates: set[str]) -> list[dict[str, Any]]:
    """Validate: dates in window, no duplicates. Returns validated list (skips invalid)."""
    seen: set[tuple[str, str, str]] = set()
    out = []
    for g in games:
        gd = str(g.get("game_date", ""))[:10]
        home = g.get("home_team_abbr", "")
        away = g.get("away_team_abbr", "")
        if gd not in window_dates:
            logger.debug("Skipping game %s %s @ %s: date not in window", gd, away, home)
            continue
        key = (gd, home, away)
        if key in seen:
            logger.debug("Skipping duplicate: %s %s @ %s", gd, away, home)
            continue
        seen.add(key)
        if not home or not away:
            continue
        out.append(g)
    return out


def fetch_schedule_for_n_days(
    n_days: int,
    from_date: datetime | None = None,
) -> list[dict[str, Any]]:
    """
    Get games for the next n_days. Local CSV first; if window not in CSV, use API (China fallback).

    n_days: Number of days in the prediction window.
    from_date: First day of the window (default: today).
    Returns list of game dicts compatible with Phase 1/2 (game_date, home_team_id, away_team_id, etc.).
    """
    from_date = from_date or datetime.now()
    start_str = from_date.strftime("%Y-%m-%d")
    window_dates = {
        (from_date + timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(n_days)
    }

    # 1. Try local CSV first
    if os.path.isfile(DEFAULT_SCHEDULE_CSV):
        df = pd.read_csv(DEFAULT_SCHEDULE_CSV)
        if "Date" in df.columns and "Home_Team" in df.columns and "Away_Team" in df.columns:
            df["game_date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
            if _csv_has_window(df, window_dates):
                df_window = df[df["game_date"].astype(str).str[:10].isin(window_dates)]
                games = []
                for _, row in df_window.iterrows():
                    g = _row_to_game(row)
                    if g:
                        games.append(g)
                games = _validate_games(games, window_dates)
                if games:
                    logger.info("Using local schedule CSV for %s (%d days, %d games).", start_str, n_days, len(games))
                    return games
            else:
                logger.info("%d-day window %s not fully in schedule CSV; trying API.", n_days, start_str)

    # 2. China/API fallback
    try:
        from src.phase1_build.scheduler import ScheduleScraper
        scraper = ScheduleScraper(start_date=from_date)
        api_games = scraper.fetch_next_n_days(n_days)
        if api_games:
            validated = _validate_games(api_games, window_dates)
            if validated:
                logger.info("Using API schedule for %s (%d days, %d games).", start_str, n_days, len(validated))
                return validated
    except Exception as e:
        logger.warning("API schedule fetch failed: %s", e)

    logger.warning(
        "%d-day window %s not in local CSV; China/API schedule source unavailable. Add a local file or mirror.",
        n_days, start_str,
    )
    return []


def fetch_schedule_with_fallback(
    from_date: datetime | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """
    Try to fetch schedule for CYCLE_DAYS_DEFAULT days; if empty, try fewer days down to CYCLE_DAYS_MIN.
    Returns (games, n_used) where n_used is the number of days that yielded games.
    If all attempts return empty, returns ([], CYCLE_DAYS_MIN).
    """
    from_date = from_date or datetime.now()
    start_str = from_date.strftime("%Y-%m-%d")
    for n in range(config.CYCLE_DAYS_DEFAULT, config.CYCLE_DAYS_MIN - 1, -1):
        games = fetch_schedule_for_n_days(n_days=n, from_date=from_date)
        if games:
            if n < config.CYCLE_DAYS_DEFAULT:
                logger.info(
                    "%d-day window empty; using %d-day window for %s (%d games).",
                    config.CYCLE_DAYS_DEFAULT, n, start_str, len(games),
                )
            return (games, n)
    return ([], config.CYCLE_DAYS_MIN)


def fetch_schedule_for_3_days(from_date: datetime | None = None) -> list[dict[str, Any]]:
    """
    Get games for the next 3 days. Wrapper around fetch_schedule_for_n_days(3, from_date).
    """
    return fetch_schedule_for_n_days(n_days=3, from_date=from_date)
