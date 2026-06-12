"""
Phase 0: Historical game log ingestion via NBA Stats API.

Uses official nba_api library with LeagueGameFinder endpoint.
Strategy: 2 requests per month (West + East conference) to reduce rate limiting.
Fetches 2023-24, 2024-25, 2025-26 (up to today) game logs.
Outputs cleaned CSVs to data/raw/ with all LeagueGameFinder stats (one per season).
"""

import logging
import time
from calendar import monthrange
from datetime import datetime
from typing import Optional

import pandas as pd
from nba_api.stats.endpoints import LeagueGameFinder

from src import config
from src import utils
from src.team_lookup import get_team_abbr, get_team_name

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Constants
NUM_TEAMS = 30
CONFERENCES = ["West", "East"]

# LeagueGameFinder stat columns to map to home_*/away_*
STAT_COLUMNS_MAP = {
    "WL": "wl",
    "MIN": "min",
    "PTS": "pts",
    "FGM": "fgm",
    "FGA": "fga",
    "FG_PCT": "fg_pct",
    "FG3M": "fg3m",
    "FG3A": "fg3a",
    "FG3_PCT": "fg3_pct",
    "FTM": "ftm",
    "FTA": "fta",
    "FT_PCT": "ft_pct",
    "OREB": "oreb",
    "DREB": "dreb",
    "REB": "reb",
    "AST": "ast",
    "STL": "stl",
    "BLK": "blk",
    "TOV": "tov",
    "PF": "pf",
    "PLUS_MINUS": "plus_minus",
}


def _get_month_ranges(start_date: str, end_date: str) -> list[tuple[str, str]]:
    """
    Generate list of (month_start, month_end) tuples for the date range.
    
    Args:
        start_date: Start date as YYYY-MM-DD
        end_date: End date as YYYY-MM-DD
        
    Returns:
        List of (month_start, month_end) tuples
    """
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    
    ranges = []
    current = start_dt.replace(day=1)
    
    while current <= end_dt:
        year, month = current.year, current.month
        _, last_day = monthrange(year, month)
        
        # Month start: max of first day of month and start_date
        month_start = max(
            datetime(year, month, 1),
            start_dt
        ).strftime("%Y-%m-%d")
        
        # Month end: min of last day of month and end_date
        month_end = min(
            datetime(year, month, last_day),
            end_dt
        ).strftime("%Y-%m-%d")
        
        ranges.append((month_start, month_end))
        
        # Move to next month
        if month == 12:
            current = datetime(year + 1, 1, 1)
        else:
            current = datetime(year, month + 1, 1)
    
    return ranges


def _fetch_games_with_retry(
    season: str,
    conference: str,
    date_from: str,
    date_to: str,
    season_type: str = "Regular Season",
) -> pd.DataFrame:
    """
    Fetch games from LeagueGameFinder with retry and exponential backoff.
    
    Args:
        season: Season string (e.g. "2023-24")
        conference: "West" or "East"
        date_from: Start date YYYY-MM-DD
        date_to: End date YYYY-MM-DD
        season_type: "Regular Season", "Playoffs", or "PlayIn"
        
    Returns:
        DataFrame with game data
        
    Raises:
        RuntimeError: If all retries fail
    """
    last_error = None
    
    for attempt in range(config.MAX_RETRIES):
        try:
            logger.info(
                f"Fetching {season} {conference} ({date_from} to {date_to}), "
                f"attempt {attempt + 1}/{config.MAX_RETRIES}"
            )
            
            games = LeagueGameFinder(
                player_or_team_abbreviation="T",
                season_nullable=season,
                conference_nullable=conference,
                date_from_nullable=date_from,
                date_to_nullable=date_to,
                season_type_nullable=season_type,
                timeout=config.REQUEST_TIMEOUT_SECONDS,
            )
            
            df = games.league_game_finder_results.get_data_frame()
            logger.info(f"  -> Got {len(df)} rows")
            return df
            
        except Exception as e:
            last_error = e
            logger.warning(f"  -> Attempt {attempt + 1} failed: {e}")
            
            if attempt < config.MAX_RETRIES - 1:
                backoff = config.RETRY_BACKOFF_BASE ** (attempt + 1)
                logger.info(f"  -> Retrying in {backoff:.1f}s...")
                time.sleep(backoff)
    
    raise RuntimeError(
        f"LeagueGameFinder failed after {config.MAX_RETRIES} attempts "
        f"(season={season}, conference={conference}, "
        f"date_from={date_from}, date_to={date_to}): {last_error}"
    ) from last_error


def _fetch_season_games(
    season: str,
    date_to_iso: Optional[str] = None,
    season_type: str = "Regular Season",
) -> pd.DataFrame:
    """
    Fetch all games for a season using monthly + conference requests.
    
    Args:
        season: Season string (e.g. "2023-24")
        date_to_iso: Cap end date (for current season), format YYYY-MM-DD
        season_type: "Regular Season", "Playoffs", or "PlayIn"
        
    Returns:
        Combined DataFrame with all games (two rows per game)
    """
    # Get season date range from config
    if season not in config.SEASON_DATE_RANGES:
        raise ValueError(f"Unknown season: {season}")
    
    start_date, end_date = config.SEASON_DATE_RANGES[season]
    
    # Cap end_date for current season
    if date_to_iso:
        end_date = min(end_date, date_to_iso)
    
    # Don't fetch if start_date is in the future
    today = datetime.now().strftime("%Y-%m-%d")
    if start_date > today:
        logger.info(f"Season {season} hasn't started yet (starts {start_date})")
        return pd.DataFrame()
    
    # Get month ranges
    month_ranges = _get_month_ranges(start_date, end_date)
    logger.info(f"Season {season}: {len(month_ranges)} months to fetch")
    
    all_dfs = []
    request_count = 0
    
    for month_start, month_end in month_ranges:
        for conference in CONFERENCES:
            try:
                df = _fetch_games_with_retry(
                    season=season,
                    conference=conference,
                    date_from=month_start,
                    date_to=month_end,
                    season_type=season_type,
                )
                
                if not df.empty:
                    all_dfs.append(df)
                
                request_count += 1
                
                # Delay between requests
                time.sleep(config.REQUEST_DELAY_SECONDS)
                
                # Extra cooldown every few requests
                if request_count % 4 == 0:
                    time.sleep(config.BATCH_COOLDOWN_SECONDS)
                    
            except RuntimeError as e:
                # On final failure, raise to fail the run (per plan: fail for reproducibility)
                raise
    
    if not all_dfs:
        return pd.DataFrame()
    
    # Combine all DataFrames
    combined = pd.concat(all_dfs, ignore_index=True)
    
    # Remove duplicate rows (same GAME_ID + TEAM_ID)
    combined = combined.drop_duplicates(subset=["GAME_ID", "TEAM_ID"], keep="first")
    
    logger.info(f"Season {season}: {len(combined)} total team-game rows after dedup")
    
    return combined


def _parse_matchup(matchup: str) -> tuple[Optional[str], Optional[str]]:
    """
    Parse MATCHUP string to determine home and away team abbreviations.
    
    MATCHUP formats:
    - "AWAY @ HOME" - when row's team is away
    - "HOME vs. AWAY" - when row's team is home
    
    Args:
        matchup: MATCHUP string from API
        
    Returns:
        (away_abbr, home_abbr) tuple, or (None, None) if parsing fails
    """
    if pd.isna(matchup) or not isinstance(matchup, str):
        return None, None
    
    if " @ " in matchup:
        parts = matchup.split(" @ ", 1)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip()  # away, home
    
    if " vs. " in matchup:
        parts = matchup.split(" vs. ", 1)
        if len(parts) == 2:
            return parts[1].strip(), parts[0].strip()  # away, home
    
    return None, None


def _merge_games_by_id(
    raw_df: pd.DataFrame,
    season: str,
    game_type: str = "Regular Season",
) -> pd.DataFrame:
    """
    Merge two rows per game (one per team) into one row with home_*/away_* columns.
    
    Args:
        raw_df: DataFrame with LeagueGameFinder results (two rows per game)
        season: Season string for the output
        game_type: Game type string for the output
        
    Returns:
        DataFrame with one row per game, all stats as home_*/away_*
    """
    if raw_df.empty:
        return pd.DataFrame(columns=config.RAW_GAME_COLUMNS)
    
    # Normalize GAME_DATE to YYYY-MM-DD
    def normalize_date(d):
        if pd.isna(d):
            return ""
        if isinstance(d, str) and "T" in d:
            return d.split("T")[0]
        try:
            return pd.to_datetime(d).strftime("%Y-%m-%d")
        except Exception:
            return str(d)[:10]
    
    raw_df = raw_df.copy()
    raw_df["game_date_norm"] = raw_df["GAME_DATE"].apply(normalize_date)
    
    # Parse MATCHUP to get home/away abbreviations
    raw_df["parsed_away"], raw_df["parsed_home"] = zip(
        *raw_df["MATCHUP"].apply(_parse_matchup)
    )
    
    games = []
    skipped = 0
    
    for game_id, grp in raw_df.groupby("GAME_ID"):
        if len(grp) < 2:
            skipped += 1
            continue
        
        # Get home/away abbreviations from parsed matchup
        home_abbr = None
        away_abbr = None
        game_date = None
        
        for _, row in grp.iterrows():
            if pd.notna(row["parsed_home"]) and pd.notna(row["parsed_away"]):
                home_abbr = row["parsed_home"]
                away_abbr = row["parsed_away"]
            if row["game_date_norm"]:
                game_date = row["game_date_norm"]
        
        if not home_abbr or not away_abbr:
            skipped += 1
            continue
        
        # Find home and away rows by team abbreviation
        home_rows = grp[grp["TEAM_ABBREVIATION"] == home_abbr]
        away_rows = grp[grp["TEAM_ABBREVIATION"] == away_abbr]
        
        if home_rows.empty or away_rows.empty:
            skipped += 1
            continue
        
        home_row = home_rows.iloc[0]
        away_row = away_rows.iloc[0]
        
        # Build output row
        game_data = {
            "game_id": game_id,
            "game_date": game_date,
            "season": season,
            "game_type": game_type,
            "home_team_id": int(home_row["TEAM_ID"]),
            "away_team_id": int(away_row["TEAM_ID"]),
            "home_team_abbr": home_abbr,
            "away_team_abbr": away_abbr,
            "home_team_name": home_row.get("TEAM_NAME", get_team_name(home_row["TEAM_ID"])),
            "away_team_name": away_row.get("TEAM_NAME", get_team_name(away_row["TEAM_ID"])),
        }
        
        # Map all stat columns to home_*/away_*
        for api_col, output_col in STAT_COLUMNS_MAP.items():
            home_val = home_row.get(api_col)
            away_val = away_row.get(api_col)
            game_data[f"home_{output_col}"] = home_val if pd.notna(home_val) else None
            game_data[f"away_{output_col}"] = away_val if pd.notna(away_val) else None
        
        games.append(game_data)
    
    if skipped > 0:
        logger.warning(f"Skipped {skipped} games with incomplete data")
    
    if not games:
        return pd.DataFrame(columns=config.RAW_GAME_COLUMNS)
    
    # Create DataFrame with correct column order
    result = pd.DataFrame(games)
    
    # Ensure all expected columns exist
    for col in config.RAW_GAME_COLUMNS:
        if col not in result.columns:
            result[col] = None
    
    return result[config.RAW_GAME_COLUMNS]


def _validate_game_count(df: pd.DataFrame, season: str, is_current_season: bool) -> bool:
    """
    Validate game count for a season.
    
    Args:
        df: DataFrame with cleaned game data
        season: Season string
        is_current_season: Whether this is the current (incomplete) season
        
    Returns:
        True if validation passes, False otherwise
    """
    n_games = len(df)
    
    if is_current_season:
        # Current season: just ensure we have some games
        if n_games == 0:
            logger.warning(f"Season {season}: No games found (current season)")
            return False
        logger.info(f"Season {season}: {n_games} games (current season, in progress)")
        return True
    
    # Full season: check expected range
    if n_games < config.EXPECTED_GAMES_PER_FULL_SEASON_MIN:
        logger.warning(
            f"Season {season}: Only {n_games} games, expected "
            f"{config.EXPECTED_GAMES_PER_FULL_SEASON_MIN}-{config.EXPECTED_GAMES_PER_FULL_SEASON_MAX}"
        )
        return False
    
    if n_games > config.EXPECTED_GAMES_PER_FULL_SEASON_MAX:
        logger.warning(
            f"Season {season}: {n_games} games, more than expected "
            f"{config.EXPECTED_GAMES_PER_FULL_SEASON_MAX} (may include playoffs?)"
        )
        # Don't fail, just warn
    
    logger.info(f"Season {season}: {n_games} games (validation passed)")
    return True


def print_ingest_summary(
    written_paths: list[str],
    sample_seasons: Optional[set[str]] = None,
    current_season: Optional[str] = None,
) -> None:
    """Print per-file game count, expected vs actual, and Phase 0 final summary.

    Args:
        written_paths: List of written CSV file paths
        sample_seasons: Set of seasons that used sample data (for annotation)
        current_season: Season considered in-progress (for expected count logic)
    """
    import os
    sample_seasons = sample_seasons or set()
    current_season = current_season or (config.SEASONS[-1] if config.SEASONS else None)
    total = 0
    full_season_expected = 1230  # 30 teams * 82 games / 2

    for p in sorted(written_paths):
        if not os.path.isfile(p):
            continue
        df = pd.read_csv(p)
        n = len(df)
        total += n
        name = os.path.basename(p)
        season = name.replace("games_", "").replace(".csv", "")
        suffix = " [SAMPLE]" if season in sample_seasons else ""

        if season == current_season:
            expected_str = "partial (current)"
            status = "PASS" if n > 0 else "WARN"
        else:
            expected_str = str(full_season_expected)
            if n >= config.EXPECTED_GAMES_PER_FULL_SEASON_MIN:
                status = "PASS"
            else:
                status = "WARN"
        print(f"{name}: {n} games (expected: {expected_str}) {status}{suffix}")
    print(f"Total: {total} games")
    print("\n--- Phase 0 Final Summary ---")
    print(f"Seasons: {', '.join(config.SEASONS)}")
    print(f"Games ingested: {total}")
    if current_season and total > 0:
        print(f"Current season ({current_season}) included through today.")


def _ingest_one_season(
    season: str,
    is_current: bool,
    cap_date: Optional[str],
    season_type: str,
) -> str:
    """
    Fetch, merge, validate, and write one season's game data.
    
    Args:
        season: Season string (e.g. "2023-24")
        is_current: Whether this is the current (incomplete) season
        cap_date: Date cap for current season (YYYY-MM-DD), or None for past seasons
        season_type: "Regular Season", "Playoffs", or "PlayIn"
        
    Returns:
        Path to the written CSV file
        
    Raises:
        RuntimeError: If API fetch fails after all retries
        ValueError: If no games fetched or no games after merge
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing season: {season}")
    logger.info(f"{'='*60}")
    
    # Fetch raw data (two rows per game)
    raw_df = _fetch_season_games(
        season=season,
        date_to_iso=cap_date,
        season_type=season_type,
    )
    
    if raw_df.empty:
        raise ValueError(f"Season {season}: No data fetched")
    
    # Merge to one row per game with home_*/away_* columns
    clean_df = _merge_games_by_id(
        raw_df=raw_df,
        season=season,
        game_type=season_type,
    )
    
    if clean_df.empty:
        raise ValueError(f"Season {season}: No games after merge")
    
    # Filter current season by date
    if is_current and cap_date:
        before_filter = len(clean_df)
        clean_df = clean_df[clean_df["game_date"] <= cap_date]
        logger.info(f"Season {season}: Filtered {before_filter} -> {len(clean_df)} games (date <= {cap_date})")
    
    # Validate game count
    _validate_game_count(clean_df, season, is_current)
    
    # Write to CSV
    path = config.get_raw_games_path(season)
    utils.write_games_csv(clean_df, path, config.RAW_GAME_COLUMNS)
    logger.info(f"Season {season}: Written to {path}")
    
    return path


def run_ingest(
    seasons: Optional[list[str]] = None,
    date_to_iso: Optional[str] = None,
    season_type: str = "Regular Season",
) -> list[str]:
    """
    Ingest historical game logs for the given seasons and write CSVs to data/raw/.
    
    Uses nba_api LeagueGameFinder with monthly + conference requests (2 per month).
    Each season produces one CSV with all LeagueGameFinder stats as home_*/away_* columns.
    
    If any season fails (API error), the entire run fails. Use run_ingest_with_fallback()
    for per-season fallback to sample data.
    
    Args:
        seasons: List of season strings (e.g. ["2023-24"]). Default: config.SEASONS
        date_to_iso: Only include games with game_date <= this (YYYY-MM-DD). 
                     Default: config.get_today_iso()
        season_type: "Regular Season", "Playoffs", or "PlayIn". Default: "Regular Season"
        
    Returns:
        List of written file paths
        
    Raises:
        RuntimeError: If any season's API fetch fails after all retries
    """
    seasons = seasons or config.SEASONS
    date_to_iso = date_to_iso or config.get_today_iso()
    
    utils.ensure_dir(config.RAW_DIR)
    written = []
    
    current_season = seasons[-1] if seasons else None
    
    logger.info(f"Starting ingest for seasons: {seasons}")
    logger.info(f"Date cutoff: {date_to_iso}")
    logger.info(f"Season type: {season_type}")
    
    for season in seasons:
        is_current = (season == current_season)
        cap_date = date_to_iso if is_current else None
        
        try:
            path = _ingest_one_season(
                season=season,
                is_current=is_current,
                cap_date=cap_date,
                season_type=season_type,
            )
            written.append(path)
        except ValueError as e:
            # No data fetched or empty after merge - skip this season
            logger.warning(str(e))
            continue
        # RuntimeError from API failure propagates up (no fallback in run_ingest)
    
    print("\n" + "="*60)
    print("INGEST SUMMARY")
    print("="*60)
    print_ingest_summary(written, current_season=current_season)
    
    return written


# ---------------------------------------------------------------------------
# Sample data fallback (when API is blocked)
# ---------------------------------------------------------------------------

def _generate_sample_games(
    season: str,
    game_type: str = "Regular Season",
    num_games: int = 1230,
    date_to_iso: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate realistic sample game data when the API is unavailable.
    
    This is a fallback for testing/development when stats.nba.com blocks requests.
    """
    import random
    from datetime import datetime, timedelta
    from src.team_lookup import TEAM_ID_TO_ABBR_AND_NAME
    
    team_ids = list(TEAM_ID_TO_ABBR_AND_NAME.keys())
    
    # Season start dates
    start_dates = {
        "2023-24": "2023-10-24",
        "2024-25": "2024-10-22",
        "2025-26": "2025-10-21",
    }
    
    start_date = start_dates.get(season, "2023-10-24")
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    
    # Cap by date_to_iso for current season
    if date_to_iso:
        end_dt = datetime.strptime(date_to_iso, "%Y-%m-%d")
        days_available = (end_dt - start_dt).days
        if days_available < 0:
            return pd.DataFrame(columns=config.RAW_GAME_COLUMNS)
        # Scale number of games based on days available (174 days = full season)
        num_games = min(num_games, int((days_available / 174) * 1230))
    
    if num_games <= 0:
        return pd.DataFrame(columns=config.RAW_GAME_COLUMNS)
    
    games = []
    
    for i in range(num_games):
        # Pick two random teams
        home_id, away_id = random.sample(team_ids, 2)
        home_abbr, home_name = TEAM_ID_TO_ABBR_AND_NAME[home_id]
        away_abbr, away_name = TEAM_ID_TO_ABBR_AND_NAME[away_id]
        
        # Generate realistic stats
        home_pts = random.randint(95, 130)
        away_pts = random.randint(95, 130)
        # Ensure no ties
        if home_pts == away_pts:
            home_pts += random.choice([-1, 1])
        
        home_win = home_pts > away_pts
        
        # Generate game date (spread across season)
        day_offset = int((i / num_games) * 174)  # 174 days in regular season
        game_date = (start_dt + timedelta(days=day_offset)).strftime("%Y-%m-%d")
        
        game_data = {
            "game_id": f"002{season[:2]}{season[3:5]}{i:05d}",
            "game_date": game_date,
            "season": season,
            "game_type": game_type,
            "home_team_id": home_id,
            "away_team_id": away_id,
            "home_team_abbr": home_abbr,
            "away_team_abbr": away_abbr,
            "home_team_name": home_name,
            "away_team_name": away_name,
            # Stats
            "home_wl": "W" if home_win else "L",
            "away_wl": "L" if home_win else "W",
            "home_min": 240,
            "away_min": 240,
            "home_pts": home_pts,
            "away_pts": away_pts,
            "home_fgm": random.randint(35, 50),
            "away_fgm": random.randint(35, 50),
            "home_fga": random.randint(80, 100),
            "away_fga": random.randint(80, 100),
            "home_fg_pct": round(random.uniform(0.40, 0.55), 3),
            "away_fg_pct": round(random.uniform(0.40, 0.55), 3),
            "home_fg3m": random.randint(8, 18),
            "away_fg3m": random.randint(8, 18),
            "home_fg3a": random.randint(25, 45),
            "away_fg3a": random.randint(25, 45),
            "home_fg3_pct": round(random.uniform(0.30, 0.45), 3),
            "away_fg3_pct": round(random.uniform(0.30, 0.45), 3),
            "home_ftm": random.randint(12, 25),
            "away_ftm": random.randint(12, 25),
            "home_fta": random.randint(15, 30),
            "away_fta": random.randint(15, 30),
            "home_ft_pct": round(random.uniform(0.70, 0.90), 3),
            "away_ft_pct": round(random.uniform(0.70, 0.90), 3),
            "home_oreb": random.randint(8, 15),
            "away_oreb": random.randint(8, 15),
            "home_dreb": random.randint(28, 40),
            "away_dreb": random.randint(28, 40),
            "home_reb": random.randint(40, 55),
            "away_reb": random.randint(40, 55),
            "home_ast": random.randint(20, 32),
            "away_ast": random.randint(20, 32),
            "home_stl": random.randint(5, 12),
            "away_stl": random.randint(5, 12),
            "home_blk": random.randint(3, 8),
            "away_blk": random.randint(3, 8),
            "home_tov": random.randint(10, 18),
            "away_tov": random.randint(10, 18),
            "home_pf": random.randint(15, 25),
            "away_pf": random.randint(15, 25),
            "home_plus_minus": home_pts - away_pts,
            "away_plus_minus": away_pts - home_pts,
        }
        games.append(game_data)
    
    df = pd.DataFrame(games)
    
    # Ensure all expected columns exist
    for col in config.RAW_GAME_COLUMNS:
        if col not in df.columns:
            df[col] = None
    
    return df[config.RAW_GAME_COLUMNS]


def run_ingest_with_fallback(
    seasons: Optional[list[str]] = None,
    date_to_iso: Optional[str] = None,
    season_type: str = "Regular Season",
    use_sample_on_failure: bool = True,
) -> list[str]:
    """
    Ingest historical game logs with per-season fallback to sample data if API fails.
    
    Unlike run_ingest(), this processes each season independently:
    - If a season's API fetch succeeds, real data is written
    - If a season's API fetch fails, sample data is generated for ONLY that season
    - Successfully written seasons are never overwritten
    
    Args:
        seasons: List of season strings (e.g. ["2023-24"]). Default: config.SEASONS
        date_to_iso: Only include games with game_date <= this (YYYY-MM-DD). 
                     Default: config.get_today_iso()
        season_type: "Regular Season", "Playoffs", or "PlayIn". Default: "Regular Season"
        use_sample_on_failure: If True, generate sample data when API fails. 
                               If False, raise the error. Default: True
        
    Returns:
        List of written file paths
    """
    import warnings
    
    seasons = seasons or config.SEASONS
    date_to_iso = date_to_iso or config.get_today_iso()
    current_season = seasons[-1] if seasons else None
    
    utils.ensure_dir(config.RAW_DIR)
    written = []
    sample_seasons: set[str] = set()  # Track which seasons used sample data
    
    logger.info(f"Starting ingest for seasons: {seasons}")
    logger.info(f"Date cutoff: {date_to_iso}")
    logger.info(f"Season type: {season_type}")
    
    for season in seasons:
        is_current = (season == current_season)
        cap_date = date_to_iso if is_current else None
        
        try:
            # Try to fetch real data for this season
            path = _ingest_one_season(
                season=season,
                is_current=is_current,
                cap_date=cap_date,
                season_type=season_type,
            )
            written.append(path)
            
        except ValueError as e:
            # No data fetched or empty after merge - skip this season
            logger.warning(str(e))
            continue
            
        except RuntimeError as e:
            # API failure for this season
            if not use_sample_on_failure:
                raise
            
            warnings.warn(
                f"NBA Stats API failed for season {season}: {e}. "
                f"Generating sample data for this season. "
                f"Run again later or from a different network for real data.",
                UserWarning,
                stacklevel=2,
            )
            
            logger.warning(f"Season {season}: Falling back to sample data")
            
            # Generate sample data for ONLY this season
            num_games = 1230
            df = _generate_sample_games(
                season=season,
                game_type=season_type,
                num_games=num_games,
                date_to_iso=cap_date,
            )
            
            if df.empty:
                logger.warning(f"Season {season}: Sample data generation failed")
                continue
            
            path = config.get_raw_games_path(season)
            utils.write_games_csv(df, path, config.RAW_GAME_COLUMNS)
            written.append(path)
            sample_seasons.add(season)
            logger.info(f"Season {season}: Generated {len(df)} sample games -> {path}")
    
    # Print summary with annotation for sample data
    print("\n" + "="*60)
    if sample_seasons:
        print("INGEST SUMMARY (some seasons use sample data)")
    else:
        print("INGEST SUMMARY")
    print("="*60)
    print_ingest_summary(written, sample_seasons=sample_seasons, current_season=current_season)
    
    return written


# Legacy function for backward compatibility
def enrich_raw_games_with_team_names(seasons: Optional[list[str]] = None) -> list[str]:
    """
    Legacy function - no longer needed as team names are included during ingest.
    Kept for backward compatibility.
    """
    logger.info("enrich_raw_games_with_team_names: No action needed (team names included in ingest)")
    return []
