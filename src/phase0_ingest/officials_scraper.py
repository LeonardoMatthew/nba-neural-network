"""
Phase 0: Referee assignment scraper via NBA Stats API.

Reads game_ids from existing games CSVs, fetches the 3 officials per game
using BoxScoreSummaryV2, and saves to data/raw/officials_{season}.csv.

Columns saved:
  game_id, game_date,
  official_1_id, official_1_name,
  official_2_id, official_2_name,
  official_3_id, official_3_name

Usage (CLI):
  python main.py --scrape-officials           # all configured seasons
  python main.py --scrape-officials 2024-25   # specific season

Rate-limiting: 1.5s delay between requests by default.
Resumes automatically — games already in the output CSV are skipped.

China note: stats.nba.com may require a VPN. Run with --inter flag or from
outside China. hoopR parquet files do NOT include referee data.
"""

import logging
import os
import time
from typing import Optional

import pandas as pd

from src import config

logger = logging.getLogger(__name__)


def _officials_path(season: str) -> str:
    return os.path.join(config.RAW_DIR, f"officials_{season}.csv")


def scrape_officials_for_season(
    season: str,
    delay: float = 1.5,
    max_retries: int = 3,
    resume: bool = True,
) -> pd.DataFrame:
    """
    Scrape referee assignments for all games in season from BoxScoreSummaryV2.

    Args:
        season:      Season string, e.g. '2024-25'.
        delay:       Seconds between API requests (nba_api rate-limiting).
        max_retries: Retry attempts per game on failure.
        resume:      Skip games already present in the output CSV.

    Returns:
        DataFrame with official assignments (may be empty on failure).
    """
    try:
        from nba_api.stats.endpoints import BoxScoreSummaryV2
    except ImportError:
        logger.error("nba_api not installed — cannot scrape officials.")
        return pd.DataFrame()

    games_path = config.get_raw_games_path(season)
    if not os.path.isfile(games_path):
        logger.warning("No games CSV for %s at %s — skipping.", season, games_path)
        return pd.DataFrame()

    games_df = pd.read_csv(games_path, dtype={"game_id": str})
    if "game_id" not in games_df.columns:
        logger.warning("No game_id column in %s — cannot scrape officials.", games_path)
        return pd.DataFrame()

    game_ids = games_df["game_id"].dropna().unique().tolist()
    logger.info("Scraping officials for %s — %d games.", season, len(game_ids))

    out_path = _officials_path(season)
    existing_ids: set = set()
    existing_rows: list = []
    if resume and os.path.isfile(out_path):
        try:
            existing_df = pd.read_csv(out_path, dtype={"game_id": str})
            existing_ids = set(existing_df["game_id"].dropna().tolist())
            existing_rows = existing_df.to_dict("records")
            logger.info("Resuming: %d games already scraped.", len(existing_ids))
        except Exception:
            pass

    rows = list(existing_rows)
    n_total = len(game_ids)

    for i, gid in enumerate(game_ids):
        if gid in existing_ids:
            continue

        for attempt in range(max_retries):
            try:
                summary = BoxScoreSummaryV2(game_id=gid, timeout=10)
                officials = summary.officials.get_data_frame()

                row: dict = {"game_id": gid}
                gd_rows = games_df[games_df["game_id"] == gid]["game_date"]
                row["game_date"] = str(gd_rows.iloc[0])[:10] if not gd_rows.empty else ""

                for j, (_, o) in enumerate(officials.iterrows(), start=1):
                    if j > 3:
                        break
                    row[f"official_{j}_id"] = int(o.get("OFFICIAL_ID", 0) or 0)
                    first = str(o.get("FIRST_NAME", "") or "").strip()
                    last = str(o.get("LAST_NAME", "") or "").strip()
                    row[f"official_{j}_name"] = f"{first} {last}".strip()

                # Pad missing officials (some games have fewer than 3 listed)
                for j in range(len(officials) + 1, 4):
                    row[f"official_{j}_id"] = None
                    row[f"official_{j}_name"] = None

                rows.append(row)
                time.sleep(delay)
                break

            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning("Retry %d/3 for game %s: %s", attempt + 1, gid, e)
                    time.sleep(delay * 2)
                else:
                    logger.error("Failed to fetch officials for game %s: %s", gid, e)

        if (i + 1) % 50 == 0 or (i + 1) == n_total:
            logger.info("Progress: %d/%d games", i + 1, n_total)
            # Checkpoint save
            _save_officials(rows, out_path)

    df = _save_officials(rows, out_path)
    return df


def _save_officials(rows: list, path: str) -> pd.DataFrame:
    """Save officials rows to CSV and return the DataFrame."""
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # Ensure column order
    cols = ["game_id", "game_date",
            "official_1_id", "official_1_name",
            "official_2_id", "official_2_name",
            "official_3_id", "official_3_name"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df = df[cols]
    df.to_csv(path, index=False)
    logger.info("Saved %d rows → %s", len(df), path)
    return df


def scrape_all_officials(seasons: Optional[list] = None, delay: float = 1.5) -> None:
    """Scrape officials for all configured seasons (or the subset provided)."""
    if seasons is None:
        seasons = config.SEASONS
    for season in seasons:
        scrape_officials_for_season(season, delay=delay)
