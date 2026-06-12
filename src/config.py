"""Settings: seasons, paths, hyperparams, feature list, raw output schema."""

import os
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "data", "checkpoints")
TRAINING_RESULT_DIR = os.path.join(PROJECT_ROOT, "TRAINING RESULT")
MODEL_SAVE_DIR = os.path.join(TRAINING_RESULT_DIR, "MODEL SAVE")
SIMULATION_2025_26_DIR = os.path.join(PROJECT_ROOT, "SIMULATION MODEL 2025-2026")
# 2025-26 simulation runs through this date (inclusive). Use at least this when data is available.
SIMULATION_2025_26_END_DATE = "2026-03-11"

# ---------------------------------------------------------------------------
# Seasons to ingest (Phase 0)
# ---------------------------------------------------------------------------
SEASONS = ["2023-24", "2024-25", "2025-26"]

# Season date ranges for Regular Season (month-based iteration)
# Format: (start_date, end_date) - end_date is regular season end (~mid-April)
# For current season (2025-26), end_date will be capped to yesterday at runtime
SEASON_DATE_RANGES: dict[str, tuple[str, str]] = {
    "2023-24": ("2023-10-24", "2024-04-14"),  # Regular season
    "2024-25": ("2024-10-22", "2025-04-13"),  # Regular season
    "2025-26": ("2025-10-21", "2026-04-12"),  # Regular season (end capped to yesterday)
}

# ---------------------------------------------------------------------------
# Phase 0: Raw output schema (documented for downstream phases)
# ---------------------------------------------------------------------------
# One CSV per season written to data/raw/: games_2023-24.csv, games_2024-25.csv, games_2025-26.csv
# Each row = one game with home_* and away_* stats from LeagueGameFinder
# - game_date: used for train/inference separation (only games with game_date <= yesterday are training)
# - game_type: "Regular Season", "Playoffs", "PlayIn" (Phase 0 uses Regular Season only)

# Core columns (identifiers and basic info)
RAW_GAME_COLUMNS_CORE = [
    "game_id",
    "game_date",
    "season",
    "game_type",
    "home_team_id",
    "away_team_id",
    "home_team_abbr",
    "away_team_abbr",
    "home_team_name",
    "away_team_name",
]

# Stats columns from LeagueGameFinder (for each team: home_* and away_*)
# LeagueGameFinder returns: MIN, PTS, FGM, FGA, FG_PCT, FG3M, FG3A, FG3_PCT,
#                           FTM, FTA, FT_PCT, OREB, DREB, REB, AST, STL, BLK, TOV, PF, PLUS_MINUS, WL
RAW_GAME_STATS_FIELDS = [
    "wl",         # Win/Loss
    "min",        # Minutes played
    "pts",        # Points (score)
    "fgm",        # Field Goals Made
    "fga",        # Field Goals Attempted
    "fg_pct",     # Field Goal Percentage
    "fg3m",       # 3-Point Field Goals Made
    "fg3a",       # 3-Point Field Goals Attempted
    "fg3_pct",    # 3-Point Field Goal Percentage
    "ftm",        # Free Throws Made
    "fta",        # Free Throws Attempted
    "ft_pct",     # Free Throw Percentage
    "oreb",       # Offensive Rebounds
    "dreb",       # Defensive Rebounds
    "reb",        # Total Rebounds
    "ast",        # Assists
    "stl",        # Steals
    "blk",        # Blocks
    "tov",        # Turnovers
    "pf",         # Personal Fouls
    "plus_minus", # Plus/Minus
]

# Generate home_* and away_* columns for each stat
RAW_GAME_COLUMNS_STATS = []
for stat in RAW_GAME_STATS_FIELDS:
    RAW_GAME_COLUMNS_STATS.append(f"home_{stat}")
    RAW_GAME_COLUMNS_STATS.append(f"away_{stat}")

# Full schema: core + all stats
RAW_GAME_COLUMNS = RAW_GAME_COLUMNS_CORE + RAW_GAME_COLUMNS_STATS

# Alias for backward compatibility
RAW_GAME_COLUMNS_WITH_NAMES = RAW_GAME_COLUMNS


def get_raw_games_path(season: str) -> str:
    """Path to raw games CSV for a given season (e.g. 2023-24)."""
    return os.path.join(RAW_DIR, f"games_{season}.csv")


def get_yesterday_iso() -> str:
    """Yesterday's date as YYYY-MM-DD for filtering current-season games."""
    return (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")


def get_today_iso() -> str:
    """Today's date as YYYY-MM-DD for including today's games in Phase 0 ingest."""
    return datetime.now().strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Phase 0 China version (China-accessible data sources)
# ---------------------------------------------------------------------------
HOOPR_BASE_URL = (
    "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/team_box/parquet"
)
HOOPR_PLAYER_BOX_BASE_URL = (
    "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/player_box/parquet"
)
CHINA_DATA_BASE_URL = ""  # e.g. "https://gitee.com/user/repo/raw/main/nba_data/"
CHINA_LOCAL_DATA_DIR = ""  # e.g. "data/china_mirror"

# ---------------------------------------------------------------------------
# nba_api rate limiting (Phase 0)
# ---------------------------------------------------------------------------
REQUEST_DELAY_SECONDS = 2.0        # Delay between API requests
BATCH_COOLDOWN_SECONDS = 5.0       # Extra cooldown after batch of requests
MAX_RETRIES = 3                    # Max retry attempts per request
RETRY_BACKOFF_BASE = 2.0           # Exponential backoff base (2s, 4s, 8s)
REQUEST_TIMEOUT_SECONDS = 60       # Timeout for each API request

# ---------------------------------------------------------------------------
# Game count validation (Phase 0)
# ---------------------------------------------------------------------------
# Regular season: 30 teams × 82 games ÷ 2 = 1230 games per season
EXPECTED_GAMES_PER_FULL_SEASON_MIN = 1200
EXPECTED_GAMES_PER_FULL_SEASON_MAX = 1235

# ---------------------------------------------------------------------------
# Phase 2: Cycle prediction window
# ---------------------------------------------------------------------------
CYCLE_DAYS_DEFAULT = 3   # Default prediction window (days). Fallback to fewer if schedule empty.
CYCLE_DAYS_MIN = 3       # Minimum cycle length; never reduce below this.

# ---------------------------------------------------------------------------
# Phase 3: Monitoring
# ---------------------------------------------------------------------------
MONITOR_ROLLING_WINDOW: int = 30        # Rolling accuracy window (games).
MONITOR_ALERT_THRESHOLD: float = 0.65  # Alert threshold (log warning if rolling < this).

# ---------------------------------------------------------------------------
# Hyperparams / feature list (Phase 1+)
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    "net_rating_diff",
    "pace_diff",
    "efg_diff",
    "h2h_home_win_pct",
    "home_win_pct",
    "away_win_pct",
    "elo_diff",
    "rest_days_home",
    "rest_days_away",
    "is_b2b_home",
    "is_b2b_away",
    "home_home_win_pct",
    "away_away_win_pct",
    "off_rating_diff",
    "def_rating_diff",
    "tov_rate_diff",
    "reb_rate_diff",
    "ft_rate_diff",
    "recent_form_home",
    "recent_form_away",
    "streak_home",
    "streak_away",
    "venue_elo_diff",
    "travel_burden_home",
    "travel_burden_away",
    "standings_diff",
    "home_playoff_race",
    "away_playoff_race",
    "altitude_advantage",
    "star_adjustment_home",
    "star_adjustment_away",
    "star_out_home",
    "star_out_away",
    "total_minutes_missing_home",
    "total_minutes_missing_away",
    "avg_foul_rate_crew",
    "avg_pace_impact_crew",
    "home_whistle_bias_crew",
    "home_spread_closing",
    "line_movement",
    "home_ml_implied_prob",
]

# Feature groups for multi-model ensemble (anti-overfit: each sub-model sees a subset)
FEATURE_GROUP_STRENGTH = [
    "net_rating_diff",
    "off_rating_diff",
    "def_rating_diff",
    "elo_diff",
    "home_win_pct",
    "away_win_pct",
    "h2h_home_win_pct",
    "venue_elo_diff",
    "star_adjustment_home",
    "star_adjustment_away",
    "star_out_home",
    "star_out_away",
    "total_minutes_missing_home",
    "total_minutes_missing_away",
    "home_spread_closing",
    "line_movement",
    "home_ml_implied_prob",
]
FEATURE_GROUP_CONTEXT = [
    "rest_days_home",
    "rest_days_away",
    "is_b2b_home",
    "is_b2b_away",
    "home_home_win_pct",
    "away_away_win_pct",
    "recent_form_home",
    "recent_form_away",
    "travel_burden_home",
    "travel_burden_away",
    "standings_diff",
    "home_playoff_race",
    "away_playoff_race",
    "altitude_advantage",
    "avg_foul_rate_crew",
    "avg_pace_impact_crew",
    "home_whistle_bias_crew",
]
FEATURE_GROUP_EFFICIENCY = [
    "pace_diff",
    "efg_diff",
    "tov_rate_diff",
    "reb_rate_diff",
    "ft_rate_diff",
    "streak_home",
    "streak_away",
]

# Sub-model architecture (small to reduce overfitting)
SUBMODEL_HIDDEN_LAYERS = [48, 24]
SUBMODEL_DROPOUT = 0.25

# Training hyperparams
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
EPOCHS = 100
HIDDEN_LAYERS = [128, 64]
DROPOUT = 0.25
WEIGHT_DECAY = 5e-5

# Time-decay weighting (exponential decay within rolling windows; recent games weighted higher)
TIME_DECAY_LAMBDA = 0.1

# Blowout filter: exclude games with margin > this from training rows (garbage-time distortion)
BLOWOUT_MARGIN_THRESHOLD = 25

# Altitude (feet) for home-court advantage: DEN, UTA (team_id -> feet)
ALTITUDE_TEAMS = {1610612743: 5280, 1610612761: 4226}

# Validation (time-based: last fraction of rows by date)
VAL_FRACTION = 0.25

# Early stopping (patience epochs without val loss improvement)
EARLY_STOPPING_PATIENCE = 10
RESTORE_BEST_WEIGHTS = True

# LR scheduler (ReduceLROnPlateau on validation loss)
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_FACTOR = 0.5

# Prediction: home wins if P(home win) >= this threshold
HOME_WIN_THRESHOLD = 0.5

# Phase 2 fine-tune (incremental training on new results only)
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LR = 1e-4

# Ensemble (multi-model stacking)
N_FOLDS_STACKING = 5
MODEL_VERSION = "2.0"
ENSEMBLE_ENABLED = True
