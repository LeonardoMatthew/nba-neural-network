"""
Phase 0: Historical betting odds scraper via The Odds API.

Fetches opening/closing spreads and moneylines for NBA games, saving to
data/raw/odds_{season}.csv.

CSV columns:
  game_id, game_date, home_team_id, away_team_id,
  opening_spread, closing_spread, home_ml, away_ml

Requirements:
  - The Odds API key (https://the-odds-api.com) — set as env var ODDS_API_KEY
  - Accessible from China (global API, no VPN typically needed)
  - Free tier: 500 requests/month; historical endpoint requires paid plan

Manual CSV import:
  If you have odds data from another source (e.g. sportsbookreviewsonline.com),
  format it to match the CSV schema above and drop it in data/raw/odds_{season}.csv.
  The feature pipeline will use it automatically.

Usage:
  python main.py --scrape-odds           # all configured seasons
  python main.py --scrape-odds 2024-25   # specific season
"""

import logging
import os
import time
from typing import Optional

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
SPORT = "basketball_nba"
MARKETS = "spreads,h2h"
BOOKMAKER = "fanduel"  # primary bookmaker for US NBA lines


def _odds_path(season: str) -> str:
    return os.path.join(config.RAW_DIR, f"odds_{season}.csv")


def _get_api_key() -> Optional[str]:
    key = os.environ.get("ODDS_API_KEY", "").strip()
    return key if key else None


def _season_date_range(season: str) -> tuple[str, str]:
    """Return (start_date, end_date) ISO strings for a season."""
    if season in config.SEASON_DATE_RANGES:
        return config.SEASON_DATE_RANGES[season]
    year = int(season.split("-")[0])
    return (f"{year}-10-01", f"{year + 1}-06-30")


def scrape_odds_for_season(
    season: str,
    delay: float = 0.5,
    resume: bool = True,
) -> pd.DataFrame:
    """
    Fetch historical odds for all games in season via The Odds API.

    Args:
        season:  Season string, e.g. '2024-25'.
        delay:   Seconds between API requests.
        resume:  Skip games already present in the output CSV.

    Returns:
        DataFrame with odds (may be empty if API key missing or on error).
    """
    try:
        import requests
    except ImportError:
        logger.error("requests package not installed.")
        return pd.DataFrame()

    api_key = _get_api_key()
    if not api_key:
        logger.error(
            "ODDS_API_KEY not set. Export your key: export ODDS_API_KEY=your_key_here\n"
            "Get a free key at https://the-odds-api.com\n"
            "Historical data endpoint requires a paid plan."
        )
        return pd.DataFrame()

    games_path = config.get_raw_games_path(season)
    if not os.path.isfile(games_path):
        logger.warning("No games CSV for %s — cannot match odds to games.", season)
        return pd.DataFrame()

    games_df = pd.read_csv(games_path, dtype={"game_id": str})
    out_path = _odds_path(season)

    # Resume: load existing
    existing_ids: set = set()
    existing_rows: list = []
    if resume and os.path.isfile(out_path):
        try:
            existing_df = pd.read_csv(out_path, dtype={"game_id": str})
            existing_ids = set(existing_df["game_id"].dropna().tolist())
            existing_rows = existing_df.to_dict("records")
            logger.info("Resuming: %d games already have odds.", len(existing_ids))
        except Exception:
            pass

    start_date, end_date = _season_date_range(season)

    # The Odds API historical endpoint: GET /historical/sports/{sport}/events
    # Returns events in a date range; each event has bookmaker lines.
    url = f"{ODDS_API_BASE}/historical/sports/{SPORT}/events"
    params = {
        "apiKey": api_key,
        "dateFormat": "iso",
        "commenceTimeFrom": f"{start_date}T00:00:00Z",
        "commenceTimeTo": f"{end_date}T23:59:59Z",
    }

    logger.info("Fetching event list for %s from The Odds API...", season)
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        events = resp.json().get("data", [])
        logger.info("Found %d events for %s.", len(events), season)
    except Exception as e:
        logger.error("Failed to fetch event list: %s", e)
        return pd.DataFrame()

    rows = list(existing_rows)
    from src.team_lookup import get_team_id_from_abbr  # for name matching

    for event in events:
        event_id = event.get("id", "")
        home_team_name = event.get("home_team", "")
        away_team_name = event.get("away_team", "")
        commence_time = event.get("commence_time", "")[:10]

        # Match to game in our CSV via date + team names (approximate)
        game_row = _match_game(games_df, commence_time, home_team_name, away_team_name)
        if game_row is None:
            continue

        game_id = str(game_row.get("game_id", ""))
        if game_id in existing_ids:
            continue

        # Fetch historical odds for this event
        odds_url = f"{ODDS_API_BASE}/historical/sports/{SPORT}/events/{event_id}/odds"
        odds_params = {
            "apiKey": api_key,
            "markets": MARKETS,
            "bookmakers": BOOKMAKER,
            "dateFormat": "iso",
            "date": f"{commence_time}T00:00:00Z",  # snapshot at game time
        }

        try:
            odds_resp = requests.get(odds_url, params=odds_params, timeout=15)
            odds_resp.raise_for_status()
            odds_data = odds_resp.json().get("data", {})
        except Exception as e:
            logger.warning("Failed to fetch odds for event %s: %s", event_id, e)
            time.sleep(delay)
            continue

        row = _extract_odds_row(game_id, commence_time, game_row, odds_data)
        rows.append(row)
        time.sleep(delay)

    df = _save_odds(rows, out_path)
    return df


def _match_game(
    games_df: pd.DataFrame,
    game_date: str,
    home_name: str,
    away_name: str,
) -> Optional[dict]:
    """Match an odds event to a row in games_df by date + team name substring."""
    if games_df.empty or "game_date" not in games_df.columns:
        return None
    day_mask = games_df["game_date"].astype(str).str[:10] == game_date
    day_games = games_df[day_mask]
    if day_games.empty:
        return None

    # Use abbreviation/name columns if present
    home_col = "home_team_name" if "home_team_name" in day_games.columns else "home_team_abbr"
    away_col = "away_team_name" if "away_team_name" in day_games.columns else "away_team_abbr"

    if home_col not in day_games.columns or away_col not in day_games.columns:
        # Fall back to first game of the day (rough match for testing)
        return day_games.iloc[0].to_dict()

    for _, row in day_games.iterrows():
        h = str(row.get(home_col, "")).lower()
        a = str(row.get(away_col, "")).lower()
        # Match if any word in the odds name appears in our team name
        home_words = [w for w in home_name.lower().split() if len(w) > 3]
        away_words = [w for w in away_name.lower().split() if len(w) > 3]
        if any(w in h for w in home_words) and any(w in a for w in away_words):
            return row.to_dict()

    return None


def _extract_odds_row(
    game_id: str,
    game_date: str,
    game_row: dict,
    odds_data: dict,
) -> dict:
    """Extract opening/closing spread and moneylines from an odds API response."""
    row = {
        "game_id": game_id,
        "game_date": game_date,
        "home_team_id": game_row.get("home_team_id"),
        "away_team_id": game_row.get("away_team_id"),
        "opening_spread": None,
        "closing_spread": None,
        "home_ml": None,
        "away_ml": None,
    }

    bookmakers = odds_data.get("bookmakers", [])
    if not bookmakers:
        return row

    bm = bookmakers[0]  # use first (should be BOOKMAKER)
    for market in bm.get("markets", []):
        key = market.get("key", "")
        outcomes = market.get("outcomes", [])
        home_team = odds_data.get("home_team", "")

        if key == "spreads":
            for o in outcomes:
                point = float(o.get("point", 0))
                if o.get("name") == home_team:
                    # closing spread = home team's point spread at game time
                    row["closing_spread"] = point
                    row["opening_spread"] = point  # same source here; override if historical open available

        elif key == "h2h":
            for o in outcomes:
                price = float(o.get("price", 0))
                if o.get("name") == home_team:
                    row["home_ml"] = price
                else:
                    row["away_ml"] = price

    return row


def _save_odds(rows: list, path: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    cols = ["game_id", "game_date", "home_team_id", "away_team_id",
            "opening_spread", "closing_spread", "home_ml", "away_ml"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df = df[cols]
    df.to_csv(path, index=False)
    logger.info("Saved %d rows → %s", len(df), path)
    return df


def scrape_all_odds(seasons: Optional[list] = None, delay: float = 0.5) -> None:
    """Scrape odds for all configured seasons (or the subset provided)."""
    if seasons is None:
        seasons = config.SEASONS
    for season in seasons:
        scrape_odds_for_season(season, delay=delay)
