"""
Phase 1: Feature engineering for NBA game prediction.

Derives high-correlation features from raw game rows:
- Net Rating (per 100 poss), Pace, Effective FG%, H2H win rate, Rolling win %, ELO diff.
Uses only past games for each row (chronological order) to avoid data leakage.
"""

import hashlib
import logging
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd

from src import config
from src.team_locations import TEAM_ARENAS, haversine_miles

logger = logging.getLogger(__name__)


def _feature_version() -> str:
    """Short hash of feature config — used as cache invalidation key.

    When FEATURE_NAMES, ROLLING_WINDOW, ELO_K, or TIME_DECAY_LAMBDA change,
    this hash changes and all cached vectors are treated as stale misses.
    """
    key = (
        "|".join(config.FEATURE_NAMES)
        + f"|W{ROLLING_WINDOW}|K{ELO_K}|L{getattr(config, 'TIME_DECAY_LAMBDA', 0.1)}"
    )
    return hashlib.md5(key.encode()).hexdigest()[:8]

def _season_to_hoopr_year(season: str) -> int:
    """Season string -> hoopR year for player_box (e.g. '2023-24' -> 2024)."""
    try:
        part = str(season).split("-")[1]
        y = int(part)
        return 2000 + y if y < 100 else y
    except (IndexError, ValueError):
        return 2026

# Rolling window for win rate (games)
ROLLING_WINDOW = 20
ROLLING_WINDOW_RECENT = 5
STREAK_CAP = 10
DEFAULT_REST_DAYS = 3

# Default when no history (e.g. early season)
DEFAULT_WIN_PCT = 0.5
DEFAULT_NET_RATING = 0.0
DEFAULT_PACE = 100.0
DEFAULT_EFG = 0.5
DEFAULT_ELO = 1500
ELO_K = 20
DEFAULT_REB_RATE = 0.5
DEFAULT_FT_RATE = 0.0
DEFAULT_TOV_RATE = 0.0


def _time_decay_weights(n: int) -> np.ndarray:
    """Exponential weights for last n games: weight_i = exp(-lambda * (n-1-i)), normalized to sum 1.
    Index i from 0 (oldest) to n-1 (most recent). Most recent game gets highest weight."""
    if n <= 0:
        return np.array([])
    lam = getattr(config, "TIME_DECAY_LAMBDA", 0.1)
    weights = np.exp(-lam * np.arange(n - 1, -1, -1, dtype=np.float64))
    s = weights.sum()
    if s <= 0:
        return np.ones(n, dtype=np.float64) / n
    return weights / s


def _possessions(fga: float, oreb: float, tov: float, fta: float) -> float:
    """Estimate possessions: FGA - OREB + TOV + 0.44*FTA."""
    return max(1.0, float(fga) - float(oreb) + float(tov) + 0.44 * float(fta))


def _efg(fgm: float, fg3m: float, fga: float) -> float:
    """Effective FG%: (FGM + 0.5 * FG3M) / FGA."""
    fga = max(1.0, float(fga))
    return (float(fgm) + 0.5 * float(fg3m)) / fga


def _pace(poss: float, min_played: float) -> float:
    """Pace: possessions per 48 minutes."""
    min_played = max(1.0, float(min_played))
    return float(poss) * 48.0 / min_played


def _net_rating(pts: float, opp_pts: float, poss: float) -> float:
    """Net rating per 100 possessions: (pts - opp_pts) / poss * 100."""
    poss = max(1.0, float(poss))
    return (float(pts) - float(opp_pts)) / poss * 100.0


# Extended team stats tuple: (gd, nr, pace, efg, win, pts, opp_pts, poss, tov, reb, opp_reb, ftm, fga, is_home)
# Indices: 0=gd, 1=nr, 2=pace, 3=efg, 4=win, 5=pts, 6=opp_pts, 7=poss, 8=tov, 9=reb, 10=opp_reb, 11=ftm, 12=fga, 13=is_home
def build_team_stats_from_games(games: pd.DataFrame) -> dict:
    """
    Build per-team cumulative stats from game rows (chronologically sorted).
    Returns dict: team_id -> list of extended tuples (game_date, net_rating, pace, efg, win,
    pts, opp_pts, poss, tov, reb, opp_reb, ftm, fga, is_home) for rolling computation.
    """
    games = games.sort_values("game_date").reset_index(drop=True)
    team_games: dict[int, list[tuple]] = defaultdict(list)

    for _, row in games.iterrows():
        gd = str(row["game_date"])[:10]
        home_id = int(row["home_team_id"])
        away_id = int(row["away_team_id"])
        home_pts = float(row.get("home_pts", 0) or 0)
        away_pts = float(row.get("away_pts", 0) or 0)
        home_win = (row.get("home_wl") or "").strip().upper() == "W"

        home_fga = float(row.get("home_fga", 0) or 0)
        home_oreb = float(row.get("home_oreb", 0) or 0)
        home_tov = float(row.get("home_tov", 0) or 0)
        home_fta = float(row.get("home_fta", 0) or 0)
        home_min = float(row.get("home_min", 240) or 240)
        home_fgm = float(row.get("home_fgm", 0) or 0)
        home_fg3m = float(row.get("home_fg3m", 0) or 0)
        home_reb = float(row.get("home_reb", 0) or 0)
        home_ftm = float(row.get("home_ftm", 0) or 0)

        away_fga = float(row.get("away_fga", 0) or 0)
        away_oreb = float(row.get("away_oreb", 0) or 0)
        away_tov = float(row.get("away_tov", 0) or 0)
        away_fta = float(row.get("away_fta", 0) or 0)
        away_min = float(row.get("away_min", 240) or 240)
        away_fgm = float(row.get("away_fgm", 0) or 0)
        away_fg3m = float(row.get("away_fg3m", 0) or 0)
        away_reb = float(row.get("away_reb", 0) or 0)
        away_ftm = float(row.get("away_ftm", 0) or 0)

        home_poss = _possessions(home_fga, home_oreb, home_tov, home_fta)
        away_poss = _possessions(away_fga, away_oreb, away_tov, away_fta)
        avg_poss = (home_poss + away_poss) / 2.0

        home_nr = _net_rating(home_pts, away_pts, home_poss)
        away_nr = _net_rating(away_pts, home_pts, away_poss)
        home_p = _pace(avg_poss, home_min)
        away_p = _pace(avg_poss, away_min)
        home_e = _efg(home_fgm, home_fg3m, home_fga)
        away_e = _efg(away_fgm, away_fg3m, away_fga)

        team_games[home_id].append((
            gd, home_nr, home_p, home_e, home_win,
            home_pts, away_pts, home_poss, home_tov, home_reb, away_reb, home_ftm, home_fga,
            True,
        ))
        team_games[away_id].append((
            gd, away_nr, away_p, away_e, not home_win,
            away_pts, home_pts, away_poss, away_tov, away_reb, home_reb, away_ftm, away_fga,
            False,
        ))

    return dict(team_games)


def build_h2h_from_games(games: pd.DataFrame) -> dict[tuple[int, int], list[tuple[str, int]]]:
    """
    Build H2H history: (team_a, team_b) -> [(game_date, winner_id), ...]
    Keys use sorted (min_id, max_id) for consistency.
    """
    games = games.sort_values("game_date").reset_index(drop=True)
    h2h: dict[tuple[int, int], list[tuple[str, int]]] = defaultdict(list)

    for _, row in games.iterrows():
        gd = str(row["game_date"])[:10]
        home_id = int(row["home_team_id"])
        away_id = int(row["away_team_id"])
        home_win = (row.get("home_wl") or "").strip().upper() == "W"
        winner_id = home_id if home_win else away_id
        key = (min(home_id, away_id), max(home_id, away_id))
        h2h[key].append((gd, winner_id))

    return dict(h2h)


def build_elo_from_games(games: pd.DataFrame) -> dict[int, list[tuple[str, float]]]:
    """
    Build per-team ELO history from game rows (chronologically sorted).
    Returns dict: team_id -> [(game_date, elo_after_this_game), ...]
    so we can look up "elo before date D" (no future leakage).
    """
    games = games.sort_values("game_date").reset_index(drop=True)
    team_elo: dict[int, float] = {}
    team_history: dict[int, list[tuple[str, float]]] = defaultdict(list)

    for _, row in games.iterrows():
        gd = str(row["game_date"])[:10]
        home_id = int(row["home_team_id"])
        away_id = int(row["away_team_id"])
        home_win = (row.get("home_wl") or "").strip().upper() == "W"

        home_elo = team_elo.get(home_id, DEFAULT_ELO)
        away_elo = team_elo.get(away_id, DEFAULT_ELO)

        expected_home = 1.0 / (1.0 + 10.0 ** ((away_elo - home_elo) / 400.0))
        actual = 1.0 if home_win else 0.0

        new_home_elo = home_elo + ELO_K * (actual - expected_home)
        new_away_elo = away_elo + ELO_K * (expected_home - actual)

        team_elo[home_id] = new_home_elo
        team_elo[away_id] = new_away_elo
        team_history[home_id].append((gd, new_home_elo))
        team_history[away_id].append((gd, new_away_elo))

    return dict(team_history)


def build_venue_elo_from_games(games: pd.DataFrame) -> dict[int, dict[str, list[tuple[str, float]]]]:
    """
    Per-team home_elo and away_elo (updated only when team plays in that venue).
    Returns: team_id -> {"home": [(game_date, elo_after)], "away": [(game_date, elo_after)]}.
    """
    games = games.sort_values("game_date").reset_index(drop=True)
    home_elo: dict[int, float] = {}
    away_elo: dict[int, float] = {}
    team_history: dict[int, dict[str, list[tuple[str, float]]]] = defaultdict(
        lambda: {"home": [], "away": []}
    )

    for _, row in games.iterrows():
        gd = str(row["game_date"])[:10]
        home_id = int(row["home_team_id"])
        away_id = int(row["away_team_id"])
        home_win = (row.get("home_wl") or "").strip().upper() == "W"

        h_elo = home_elo.get(home_id, DEFAULT_ELO)
        a_elo = away_elo.get(away_id, DEFAULT_ELO)
        expected_home = 1.0 / (1.0 + 10.0 ** ((a_elo - h_elo) / 400.0))
        actual = 1.0 if home_win else 0.0
        new_h_elo = h_elo + ELO_K * (actual - expected_home)
        new_a_elo = a_elo + ELO_K * (expected_home - actual)

        home_elo[home_id] = new_h_elo
        away_elo[away_id] = new_a_elo
        team_history[home_id]["home"].append((gd, new_h_elo))
        team_history[away_id]["away"].append((gd, new_a_elo))

    return dict(team_history)


def _season_win_pct(
    history: list,
    before_date: str,
    season: str,
) -> float:
    """Win % in the given season before before_date (season-to-date)."""
    from datetime import datetime
    if season not in config.SEASON_DATE_RANGES:
        return DEFAULT_WIN_PCT
    start_str, end_str = config.SEASON_DATE_RANGES[season]
    before = [t for t in history if t[0] < before_date and start_str <= t[0] <= end_str]
    if not before:
        return DEFAULT_WIN_PCT
    wins = sum(1 for t in before if t[4])
    return wins / len(before)


def _playoff_race_factor(win_pct: float) -> float:
    """Game importance: 1.0 for bubble (0.35-0.60), 0.5 for 0.30-0.35 or 0.60-0.65, 0.0 otherwise."""
    if 0.35 <= win_pct <= 0.60:
        return 1.0
    if 0.30 <= win_pct < 0.35 or 0.60 < win_pct <= 0.65:
        return 0.5
    return 0.0


def _travel_miles_7d(
    team_id: int,
    before_date: str,
    games_df: pd.DataFrame,
    team_arenas: dict,
) -> float:
    """Total miles traveled by team in the 7 days before before_date (consecutive game venues)."""
    from datetime import datetime, timedelta
    if games_df.empty or "game_date" not in games_df.columns or team_id not in team_arenas:
        return 0.0
    try:
        end = datetime.strptime(before_date, "%Y-%m-%d")
        start = end - timedelta(days=7)
        start_str = start.strftime("%Y-%m-%d")
    except ValueError:
        return 0.0
    # Games where team played (home or away) in (start_str, before_date)
    mask = (
        ((games_df["home_team_id"] == team_id) | (games_df["away_team_id"] == team_id))
        & (games_df["game_date"].astype(str).str[:10] >= start_str)
        & (games_df["game_date"].astype(str).str[:10] < before_date)
    )
    subset = games_df.loc[mask].sort_values("game_date")
    if len(subset) < 2:
        return 0.0
    # Venue for each game = home_team_id (arena where game was played)
    venues = subset["home_team_id"].astype(int).tolist()
    total_miles = 0.0
    for i in range(len(venues) - 1):
        t1, t2 = venues[i], venues[i + 1]
        if t1 in team_arenas and t2 in team_arenas:
            lat1, lon1 = team_arenas[t1]
            lat2, lon2 = team_arenas[t2]
            total_miles += haversine_miles(lat1, lon1, lat2, lon2)
    return float(total_miles)


def _get_venue_elo_before(
    venue_history: list[tuple[str, float]],
    before_date: str,
) -> float:
    """Return the last elo in venue_history where game_date < before_date; else DEFAULT_ELO."""
    before = [(d, elo) for d, elo in venue_history if d < before_date]
    if not before:
        return DEFAULT_ELO
    return before[-1][1]


def _get_elo_before(team_history: list[tuple[str, float]], before_date: str) -> float:
    """Return the last elo in history where game_date < before_date; if none, return DEFAULT_ELO."""
    before = [(d, elo) for d, elo in team_history if d < before_date]
    if not before:
        return DEFAULT_ELO
    return before[-1][1]


def _rolling_win_pct(history: list, before_date: str, n: int) -> float:
    """Weighted win % from last n games before before_date (time-decay: recent games weighted higher)."""
    before = [t for t in history if t[0] < before_date]
    if not before:
        return DEFAULT_WIN_PCT
    recent = before[-n:]
    weights = _time_decay_weights(len(recent))
    wins_weighted = sum(w * (1.0 if t[4] else 0.0) for w, t in zip(weights, recent))
    return float(wins_weighted)


def _rolling_avg(
    history: list,
    before_date: str,
    n: int,
    idx: int,
    baselines: Optional[dict] = None,
    season: Optional[str] = None,
) -> float:
    """Weighted average of idx-th value from last n games (time-decay). Optionally Z-score by season baseline."""
    if baselines is not None and season is not None and idx in (1, 2, 3):
        stat_name = ["net_rating", "pace", "efg"][idx - 1]
        return _rolling_avg_z(history, before_date, n, idx, stat_name, baselines, season)
    before = [t for t in history if t[0] < before_date]
    if not before:
        if idx == 1:
            return DEFAULT_NET_RATING
        if idx == 2:
            return DEFAULT_PACE
        if idx == 3:
            return DEFAULT_EFG
        return DEFAULT_WIN_PCT
    recent = before[-n:]
    weights = _time_decay_weights(len(recent))
    return float(np.dot(weights, [t[idx] for t in recent]))


def _rest_days(history: list, before_date: str) -> float:
    """Days since team's last game before before_date. Default DEFAULT_REST_DAYS if no prior game."""
    from datetime import datetime
    before = [t for t in history if t[0] < before_date]
    if not before:
        return float(DEFAULT_REST_DAYS)
    last_date = before[-1][0]
    try:
        d0 = datetime.strptime(last_date, "%Y-%m-%d")
        d1 = datetime.strptime(before_date, "%Y-%m-%d")
        return float(max(0, (d1 - d0).days))
    except ValueError:
        return float(DEFAULT_REST_DAYS)


def _win_pct_venue(history: list, before_date: str, n: int, is_home: bool) -> float:
    """Weighted win % from last n games in same venue (time-decay)."""
    before = [t for t in history if t[0] < before_date and t[13] == is_home]
    if not before:
        return DEFAULT_WIN_PCT
    recent = before[-n:]
    weights = _time_decay_weights(len(recent))
    wins_weighted = sum(w * (1.0 if t[4] else 0.0) for w, t in zip(weights, recent))
    return float(wins_weighted)


def _off_rating_avg(
    history: list,
    before_date: str,
    n: int,
    baselines: Optional[dict] = None,
    season: Optional[str] = None,
) -> float:
    """Weighted rolling avg offensive rating (pts/poss*100). Optionally Z-scored by season."""
    before = [t for t in history if t[0] < before_date]
    if not before:
        return 100.0
    recent = before[-n:]
    ratings = np.array([(t[5] / max(1.0, t[7])) * 100.0 for t in recent], dtype=np.float64)
    if baselines is not None and season is not None:
        z_vals = []
        for t, r in zip(recent, ratings):
            key = (str(season), t[0])
            mean, std = baselines.get(key, {}).get("off_rating", (0.0, 1.0))
            std = max(float(std), 1e-6)
            z_vals.append((r - float(mean)) / std)
        ratings = np.array(z_vals, dtype=np.float64)
    weights = _time_decay_weights(len(recent))
    return float(np.dot(weights, ratings))


def _def_rating_avg(
    history: list,
    before_date: str,
    n: int,
    baselines: Optional[dict] = None,
    season: Optional[str] = None,
) -> float:
    """Weighted rolling avg defensive rating (opp_pts/poss*100). Optionally Z-scored by season."""
    before = [t for t in history if t[0] < before_date]
    if not before:
        return 100.0
    recent = before[-n:]
    ratings = np.array([(t[6] / max(1.0, t[7])) * 100.0 for t in recent], dtype=np.float64)
    if baselines is not None and season is not None:
        z_vals = []
        for t, r in zip(recent, ratings):
            key = (str(season), t[0])
            mean, std = baselines.get(key, {}).get("def_rating", (0.0, 1.0))
            std = max(float(std), 1e-6)
            z_vals.append((r - float(mean)) / std)
        ratings = np.array(z_vals, dtype=np.float64)
    weights = _time_decay_weights(len(recent))
    return float(np.dot(weights, ratings))


def _tov_rate_avg(
    history: list,
    before_date: str,
    n: int,
    baselines: Optional[dict] = None,
    season: Optional[str] = None,
) -> float:
    """Weighted rolling avg TOV rate (tov/poss). Optionally Z-scored by season."""
    before = [t for t in history if t[0] < before_date]
    if not before:
        return DEFAULT_TOV_RATE
    recent = before[-n:]
    rates = np.array([t[8] / max(1.0, t[7]) for t in recent], dtype=np.float64)
    if baselines is not None and season is not None:
        z_vals = []
        for t, r in zip(recent, rates):
            key = (str(season), t[0])
            mean, std = baselines.get(key, {}).get("tov_rate", (0.0, 1.0))
            std = max(float(std), 1e-6)
            z_vals.append((r - float(mean)) / std)
        rates = np.array(z_vals, dtype=np.float64)
    weights = _time_decay_weights(len(recent))
    return float(np.dot(weights, rates))


def _reb_rate_avg(
    history: list,
    before_date: str,
    n: int,
    baselines: Optional[dict] = None,
    season: Optional[str] = None,
) -> float:
    """Weighted rolling avg rebound rate reb/(reb+opp_reb). Optionally Z-scored by season."""
    before = [t for t in history if t[0] < before_date]
    if not before:
        return DEFAULT_REB_RATE
    recent = before[-n:]
    rates = np.array(
        [t[9] / max(t[9] + t[10], 1.0) for t in recent],
        dtype=np.float64,
    )
    if baselines is not None and season is not None:
        z_vals = []
        for t, r in zip(recent, rates):
            key = (str(season), t[0])
            mean, std = baselines.get(key, {}).get("reb_rate", (0.0, 1.0))
            std = max(float(std), 1e-6)
            z_vals.append((r - float(mean)) / std)
        rates = np.array(z_vals, dtype=np.float64)
    weights = _time_decay_weights(len(recent))
    return float(np.dot(weights, rates))


def _ft_rate_avg(
    history: list,
    before_date: str,
    n: int,
    baselines: Optional[dict] = None,
    season: Optional[str] = None,
) -> float:
    """Weighted rolling avg FT rate (ftm/fga). Optionally Z-scored by season."""
    before = [t for t in history if t[0] < before_date]
    if not before:
        return DEFAULT_FT_RATE
    recent = before[-n:]
    rates = np.array([t[11] / max(1.0, t[12]) for t in recent], dtype=np.float64)
    if baselines is not None and season is not None:
        z_vals = []
        for t, r in zip(recent, rates):
            key = (str(season), t[0])
            mean, std = baselines.get(key, {}).get("ft_rate", (0.0, 1.0))
            std = max(float(std), 1e-6)
            z_vals.append((r - float(mean)) / std)
        rates = np.array(z_vals, dtype=np.float64)
    weights = _time_decay_weights(len(recent))
    return float(np.dot(weights, rates))


def _recent_form(history: list, before_date: str, n: int = ROLLING_WINDOW_RECENT) -> float:
    """Win % over last n games before before_date."""
    return _rolling_win_pct(history, before_date, n)


def _streak(history: list, before_date: str) -> float:
    """Current win/loss streak: positive = wins, negative = losses. Capped to +/- STREAK_CAP."""
    before = [t for t in history if t[0] < before_date]
    if not before:
        return 0.0
    count = 0
    last_win = before[-1][4]
    for t in reversed(before):
        if t[4] == last_win:
            count += 1
        else:
            break
    if not last_win:
        count = -count
    return float(max(-STREAK_CAP, min(STREAK_CAP, count)))


# Season baselines for Z-scoring (stat_name -> (mean, std)); key (season, game_date)
SEASON_BASELINE_STATS = [
    "net_rating", "pace", "efg", "off_rating", "def_rating", "tov_rate", "reb_rate", "ft_rate",
]


def _infer_season(game_date: str) -> str:
    """Infer season from game_date using config SEASON_DATE_RANGES."""
    from datetime import datetime
    try:
        d = datetime.strptime(str(game_date)[:10], "%Y-%m-%d")
    except ValueError:
        return list(config.SEASON_DATE_RANGES.keys())[-1]
    for season, (start, end) in config.SEASON_DATE_RANGES.items():
        try:
            s = datetime.strptime(start, "%Y-%m-%d")
            e = datetime.strptime(end, "%Y-%m-%d")
            if s <= d <= e:
                return season
        except ValueError:
            continue
    return list(config.SEASON_DATE_RANGES.keys())[-1]


def build_season_baselines(games: pd.DataFrame) -> dict:
    """
    Expanding league mean/std per (season, game_date) for Z-scoring.
    Returns dict: (season, game_date) -> {stat_name: (mean, std), ...}.
    Uses only games in same season with game_date < current date (no leakage).
    """
    if games.empty or "game_date" not in games.columns:
        return {}
    games = games.sort_values("game_date").reset_index(drop=True)
    # Build list of (season, game_date, net_rating, pace, efg, off_rating, def_rating, tov_rate, reb_rate, ft_rate) per team-game
    rows: list[tuple] = []
    for _, row in games.iterrows():
        gd = str(row["game_date"])[:10]
        season = row.get("season")
        if season is None or (isinstance(season, float) and np.isnan(season)):
            season = _infer_season(gd)
        home_pts = float(row.get("home_pts", 0) or 0)
        away_pts = float(row.get("away_pts", 0) or 0)
        home_fga = float(row.get("home_fga", 0) or 0)
        home_oreb = float(row.get("home_oreb", 0) or 0)
        home_tov = float(row.get("home_tov", 0) or 0)
        home_fta = float(row.get("home_fta", 0) or 0)
        home_min = float(row.get("home_min", 240) or 240)
        home_fgm = float(row.get("home_fgm", 0) or 0)
        home_fg3m = float(row.get("home_fg3m", 0) or 0)
        home_reb = float(row.get("home_reb", 0) or 0)
        home_ftm = float(row.get("home_ftm", 0) or 0)
        away_fga = float(row.get("away_fga", 0) or 0)
        away_oreb = float(row.get("away_oreb", 0) or 0)
        away_tov = float(row.get("away_tov", 0) or 0)
        away_fta = float(row.get("away_fta", 0) or 0)
        away_reb = float(row.get("away_reb", 0) or 0)
        away_min = float(row.get("away_min", 240) or 240)
        home_poss = _possessions(home_fga, home_oreb, home_tov, home_fta)
        away_poss = _possessions(away_fga, away_oreb, away_tov, away_fta)
        avg_poss = (home_poss + away_poss) / 2.0
        home_nr = _net_rating(home_pts, away_pts, home_poss)
        away_nr = _net_rating(away_pts, home_pts, away_poss)
        home_p = _pace(avg_poss, home_min)
        away_p = _pace(avg_poss, away_min)
        home_e = _efg(home_fgm, home_fg3m, home_fga)
        away_e = _efg(float(row.get("away_fgm", 0) or 0), float(row.get("away_fg3m", 0) or 0), away_fga)
        home_off = (home_pts / max(home_poss, 1)) * 100
        away_off = (away_pts / max(away_poss, 1)) * 100
        home_def = (away_pts / max(home_poss, 1)) * 100
        away_def = (home_pts / max(away_poss, 1)) * 100
        home_tov_r = home_tov / max(home_poss, 1)
        away_tov_r = away_tov / max(away_poss, 1)
        home_reb_r = home_reb / max(home_reb + away_reb, 1)
        away_reb_r = away_reb / max(away_reb + home_reb, 1)
        home_ft_r = (float(row.get("home_ftm", 0) or 0) / max(home_fga, 1))
        away_ft_r = (float(row.get("away_ftm", 0) or 0) / max(away_fga, 1))
        rows.append((season, gd, home_nr, home_p, home_e, home_off, home_def, home_tov_r, home_reb_r, home_ft_r))
        rows.append((season, gd, away_nr, away_p, away_e, away_off, away_def, away_tov_r, away_reb_r, away_ft_r))

    baselines: dict = {}
    for season in set(r[0] for r in rows):
        season_rows = [r for r in rows if r[0] == season]
        dates = sorted(set(r[1] for r in season_rows))
        for d in dates:
            prior = [r for r in season_rows if r[1] < d]
            bl: dict = {}
            if not prior:
                for i, s in enumerate(SEASON_BASELINE_STATS):
                    bl[s] = (0.0, 1.0)  # z = value when std=1
            else:
                for i, s in enumerate(SEASON_BASELINE_STATS):
                    vals = [p[2 + i] for p in prior]
                    m = float(np.mean(vals))
                    std = float(np.std(vals))
                    bl[s] = (m, max(std, 1e-6))
            baselines[(str(season), d)] = bl
    return baselines


def _rolling_avg_z(
    history: list,
    before_date: str,
    n: int,
    idx: int,
    stat_name: str,
    baselines: dict,
    season: str,
) -> float:
    """Weighted average of Z-scored idx-th value using season expanding baselines."""
    before = [t for t in history if t[0] < before_date]
    if not before:
        if idx == 1:
            return DEFAULT_NET_RATING
        if idx == 2:
            return DEFAULT_PACE
        if idx == 3:
            return DEFAULT_EFG
        return DEFAULT_WIN_PCT
    recent = before[-n:]
    weights = _time_decay_weights(len(recent))
    z_vals = []
    for t in recent:
        gd = t[0]
        key = (str(season), gd)
        if key not in baselines:
            mean, std = 0.0, 1.0
        else:
            mean, std = baselines[key].get(stat_name, (0.0, 1.0))
        std = max(float(std), 1e-6)
        z = (t[idx] - float(mean)) / std
        z_vals.append(z)
    return float(np.dot(weights, np.array(z_vals, dtype=np.float64)))


def _h2h_home_win_pct(h2h: dict, home_id: int, away_id: int, before_date: str) -> float:
    """H2H win rate for home team (games where home played vs away before before_date)."""
    key = (min(home_id, away_id), max(home_id, away_id))
    if key not in h2h:
        return DEFAULT_WIN_PCT
    games = [(gd, wid) for gd, wid in h2h[key] if gd < before_date]
    if not games:
        return DEFAULT_WIN_PCT
    home_wins = sum(1 for _, wid in games if wid == home_id)
    return home_wins / len(games)


def build_opp_quality_from_games(
    games: pd.DataFrame,
    team_stats: dict,
) -> dict:
    """
    Build per-team opponent quality history (Strength of Schedule).

    For each game each team played, records the opponent's rolling net_rating, pace,
    and efg% BEFORE that game date (no leakage). Used to opponent-adjust rolling stats.

    Returns: team_id -> [(game_date, opp_net_rating, opp_pace, opp_efg), ...]
    """
    games = games.sort_values("game_date").reset_index(drop=True)
    opp_quality: dict[int, list] = defaultdict(list)

    for _, row in games.iterrows():
        gd = str(row["game_date"])[:10]
        home_id = int(row["home_team_id"])
        away_id = int(row["away_team_id"])

        away_history = team_stats.get(away_id, [])
        home_history = team_stats.get(home_id, [])

        # Raw (non-Z-scored) opponent rolling stats before this game
        opp_nr_for_home = _rolling_avg(away_history, gd, ROLLING_WINDOW, 1)
        opp_pace_for_home = _rolling_avg(away_history, gd, ROLLING_WINDOW, 2)
        opp_efg_for_home = _rolling_avg(away_history, gd, ROLLING_WINDOW, 3)

        opp_nr_for_away = _rolling_avg(home_history, gd, ROLLING_WINDOW, 1)
        opp_pace_for_away = _rolling_avg(home_history, gd, ROLLING_WINDOW, 2)
        opp_efg_for_away = _rolling_avg(home_history, gd, ROLLING_WINDOW, 3)

        opp_quality[home_id].append((gd, opp_nr_for_home, opp_pace_for_home, opp_efg_for_home))
        opp_quality[away_id].append((gd, opp_nr_for_away, opp_pace_for_away, opp_efg_for_away))

    return dict(opp_quality)


def _rolling_sos(
    opp_quality_list: list,
    before_date: str,
    n: int,
) -> tuple:
    """
    Rolling strength-of-schedule: weighted avg (opp_nr, opp_pace, opp_efg) from last n games.

    Returns (sos_net_rating, sos_pace, sos_efg). All three are raw (absolute-scale) values.
    Used to adjust rolling stats before computing home-away diffs.
    """
    before = [t for t in opp_quality_list if t[0] < before_date]
    if not before:
        return (DEFAULT_NET_RATING, DEFAULT_PACE, DEFAULT_EFG)
    recent = before[-n:]
    weights = _time_decay_weights(len(recent))
    sos_nr = float(np.dot(weights, [t[1] for t in recent]))
    sos_pace = float(np.dot(weights, [t[2] for t in recent]))
    sos_efg = float(np.dot(weights, [t[3] for t in recent]))
    return sos_nr, sos_pace, sos_efg


def build_features_for_training(games: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Build feature matrix X and target y from historical games.
    Only uses past games for each row (chronological).
    Uses season baselines for Z-scoring efficiency/rating stats when available.
    """
    games = games.sort_values("game_date").reset_index(drop=True)
    team_stats = build_team_stats_from_games(games)
    opp_quality = build_opp_quality_from_games(games, team_stats)
    h2h = build_h2h_from_games(games)
    team_elos = build_elo_from_games(games)
    venue_elos = build_venue_elo_from_games(games)
    baselines = build_season_baselines(games)

    player_box_df = None
    impact_ratings = {}
    try:
        from src.phase1_build.player_impact import (
            load_player_box,
            compute_player_impact_ratings,
            get_missing_player_adjustment,
            get_star_out,
            get_total_minutes_missing,
        )
        seasons_in_games = games["season"].dropna().unique().tolist() if "season" in games.columns else list(config.SEASON_DATE_RANGES.keys())
        years = list(dict.fromkeys(_season_to_hoopr_year(s) for s in seasons_in_games))
        dfs = []
        for year in years:
            df = load_player_box(year)
            if df is not None and not df.empty:
                dfs.append(df)
        if dfs:
            player_box_df = pd.concat(dfs, ignore_index=True)
            impact_ratings = compute_player_impact_ratings(player_box_df)
    except Exception as e:
        logger.debug("Star player weight unavailable: %s", e)

    # Referee features (optional — graceful fallback to 0.0 if CSV absent)
    _officials_df = None
    _official_stats = None
    _league_avg_pace = 100.0
    try:
        from src.phase1_build.referee import (
            load_officials_data,
            build_official_stats,
            compute_league_avg_pace,
        )
        seasons_list = games["season"].dropna().unique().tolist() if "season" in games.columns else list(config.SEASON_DATE_RANGES.keys())
        _officials_df = load_officials_data(seasons_list)
        if _officials_df is not None:
            _official_stats = build_official_stats(games, _officials_df)
            _league_avg_pace = compute_league_avg_pace(games)
    except Exception as e:
        logger.debug("Referee data unavailable: %s", e)

    # Odds features (optional — graceful fallback to neutral if CSV absent)
    _odds_df = None
    try:
        from src.phase1_build.odds import load_odds_data as _load_odds
        seasons_list_odds = games["season"].dropna().unique().tolist() if "season" in games.columns else list(config.SEASON_DATE_RANGES.keys())
        _odds_df = _load_odds(seasons_list_odds)
    except Exception as e:
        logger.debug("Odds data unavailable: %s", e)

    rows = []
    y_list = []

    # Feature cache — only active when USE_SQLITE is enabled
    _cache_active = False
    _fv = None
    _db_cache = None
    try:
        from src import utils as _utils
        if _utils.USE_SQLITE:
            from src import db as _db_cache
            _fv = _feature_version()
            _cache_active = True
    except Exception:
        pass

    for _, row in games.iterrows():
        gd = str(row["game_date"])[:10]
        season = row.get("season")
        if season is None or (isinstance(season, float) and np.isnan(season)):
            season = _infer_season(gd)
        season = str(season)
        home_id = int(row["home_team_id"])
        away_id = int(row["away_team_id"])
        home_win = (row.get("home_wl") or "").strip().upper() == "W"

        # Cache hit — skip heavy computation
        if _cache_active:
            try:
                _cached = _db_cache.feature_cache_from_db(
                    gd, home_id, away_id, _fv, db_path=_db_cache.DB_PATH
                )
                if _cached is not None:
                    rows.append(_cached)
                    y_list.append(1 if home_win else 0)
                    continue
            except Exception:
                pass

        home_history = team_stats.get(home_id, [])
        away_history = team_stats.get(away_id, [])

        home_venue_elo = _get_venue_elo_before(venue_elos.get(home_id, {}).get("home", []), gd)
        away_venue_elo = _get_venue_elo_before(venue_elos.get(away_id, {}).get("away", []), gd)
        venue_elo_diff = home_venue_elo - away_venue_elo

        travel_burden_home = _travel_miles_7d(home_id, gd, games, TEAM_ARENAS)
        travel_burden_away = _travel_miles_7d(away_id, gd, games, TEAM_ARENAS)

        home_season_wp = _season_win_pct(home_history, gd, season)
        away_season_wp = _season_win_pct(away_history, gd, season)
        standings_diff = home_season_wp - away_season_wp
        home_playoff_race = _playoff_race_factor(home_season_wp)
        away_playoff_race = _playoff_race_factor(away_season_wp)

        altitude_advantage = 0.0
        alt_teams = getattr(config, "ALTITUDE_TEAMS", {})
        home_alt = alt_teams.get(home_id, 0)
        away_alt = alt_teams.get(away_id, 0)
        if home_alt and not away_alt:
            altitude_advantage = home_alt / 5280.0
        elif away_alt and not home_alt:
            altitude_advantage = -away_alt / 5280.0

        star_adjustment_home = 0.0
        star_adjustment_away = 0.0
        star_out_home = 0.0
        star_out_away = 0.0
        total_minutes_missing_home = 0.0
        total_minutes_missing_away = 0.0
        if player_box_df is not None and impact_ratings:
            try:
                star_adjustment_home = get_missing_player_adjustment(home_id, gd, player_box_df, impact_ratings)
                star_adjustment_away = get_missing_player_adjustment(away_id, gd, player_box_df, impact_ratings)
                star_out_home = get_star_out(home_id, gd, player_box_df, impact_ratings)
                star_out_away = get_star_out(away_id, gd, player_box_df, impact_ratings)
                total_minutes_missing_home = get_total_minutes_missing(home_id, gd, player_box_df, impact_ratings)
                total_minutes_missing_away = get_total_minutes_missing(away_id, gd, player_box_df, impact_ratings)
            except Exception:
                pass

        game_id = str(row.get("game_id", "") or "")

        # Odds features (Step 2.4) — neutral defaults if CSV absent
        home_spread_closing = 0.0
        line_movement = 0.0
        home_ml_implied_prob = 0.5
        if _odds_df is not None:
            try:
                from src.phase1_build.odds import get_odds_features as _gof
                home_spread_closing, line_movement, home_ml_implied_prob = _gof(game_id, _odds_df)
            except Exception:
                pass

        # Referee crew features (Step 2.3) — 0.0 if officials CSV not present
        avg_foul_rate_crew = 0.0
        avg_pace_impact_crew = 0.0
        home_whistle_bias_crew = 0.0
        if _officials_df is not None and _official_stats is not None:
            try:
                from src.phase1_build.referee import get_crew_features as _gcf
                avg_foul_rate_crew, avg_pace_impact_crew, home_whistle_bias_crew = _gcf(
                    game_id, gd, _officials_df, _official_stats, _league_avg_pace
                )
            except Exception:
                pass

        home_nr = _rolling_avg(home_history, gd, ROLLING_WINDOW, 1, baselines=baselines, season=season)
        away_nr = _rolling_avg(away_history, gd, ROLLING_WINDOW, 1, baselines=baselines, season=season)
        home_pace = _rolling_avg(home_history, gd, ROLLING_WINDOW, 2, baselines=baselines, season=season)
        away_pace = _rolling_avg(away_history, gd, ROLLING_WINDOW, 2, baselines=baselines, season=season)
        home_efg = _rolling_avg(home_history, gd, ROLLING_WINDOW, 3, baselines=baselines, season=season)
        away_efg = _rolling_avg(away_history, gd, ROLLING_WINDOW, 3, baselines=baselines, season=season)

        # Opponent-adjusted stats (Step 2.2): add SOS correction to each stat before diff
        home_sos_nr, home_sos_pace, home_sos_efg = _rolling_sos(opp_quality.get(home_id, []), gd, ROLLING_WINDOW)
        away_sos_nr, away_sos_pace, away_sos_efg = _rolling_sos(opp_quality.get(away_id, []), gd, ROLLING_WINDOW)

        home_wp = _rolling_win_pct(home_history, gd, ROLLING_WINDOW)
        away_wp = _rolling_win_pct(away_history, gd, ROLLING_WINDOW)
        h2h_pct = _h2h_home_win_pct(h2h, home_id, away_id, gd)

        home_elo = _get_elo_before(team_elos.get(home_id, []), gd)
        away_elo = _get_elo_before(team_elos.get(away_id, []), gd)
        elo_diff = home_elo - away_elo

        # Opponent-adjusted diffs: (stat + SOS) home - (stat + SOS) away
        net_rating_diff = (home_nr + home_sos_nr) - (away_nr + away_sos_nr)
        pace_diff = (home_pace + home_sos_pace) - (away_pace + away_sos_pace)
        efg_diff = (home_efg + home_sos_efg) - (away_efg + away_sos_efg)

        rest_home = _rest_days(home_history, gd)
        rest_away = _rest_days(away_history, gd)
        is_b2b_home = 1.0 if rest_home == 1 else 0.0
        is_b2b_away = 1.0 if rest_away == 1 else 0.0
        home_home_wp = _win_pct_venue(home_history, gd, ROLLING_WINDOW, True)
        away_away_wp = _win_pct_venue(away_history, gd, ROLLING_WINDOW, False)
        home_off = _off_rating_avg(home_history, gd, ROLLING_WINDOW, baselines=baselines, season=season)
        away_off = _off_rating_avg(away_history, gd, ROLLING_WINDOW, baselines=baselines, season=season)
        home_def = _def_rating_avg(home_history, gd, ROLLING_WINDOW, baselines=baselines, season=season)
        away_def = _def_rating_avg(away_history, gd, ROLLING_WINDOW, baselines=baselines, season=season)
        # off: harder opp net_rating → boost (add); def: harder opp → your lower def_rating more impressive (subtract)
        off_rating_diff = (home_off + home_sos_nr) - (away_off + away_sos_nr)
        def_rating_diff = (home_def - home_sos_nr) - (away_def - away_sos_nr)
        home_tov_r = _tov_rate_avg(home_history, gd, ROLLING_WINDOW, baselines=baselines, season=season)
        away_tov_r = _tov_rate_avg(away_history, gd, ROLLING_WINDOW, baselines=baselines, season=season)
        home_reb_r = _reb_rate_avg(home_history, gd, ROLLING_WINDOW, baselines=baselines, season=season)
        away_reb_r = _reb_rate_avg(away_history, gd, ROLLING_WINDOW, baselines=baselines, season=season)
        home_ft_r = _ft_rate_avg(home_history, gd, ROLLING_WINDOW, baselines=baselines, season=season)
        away_ft_r = _ft_rate_avg(away_history, gd, ROLLING_WINDOW, baselines=baselines, season=season)
        tov_rate_diff = home_tov_r - away_tov_r
        reb_rate_diff = home_reb_r - away_reb_r
        ft_rate_diff = home_ft_r - away_ft_r
        recent_form_home = _recent_form(home_history, gd, ROLLING_WINDOW_RECENT)
        recent_form_away = _recent_form(away_history, gd, ROLLING_WINDOW_RECENT)
        streak_home = _streak(home_history, gd)
        streak_away = _streak(away_history, gd)

        feat = [
            net_rating_diff, pace_diff, efg_diff, h2h_pct, home_wp, away_wp, elo_diff,
            rest_home, rest_away, is_b2b_home, is_b2b_away,
            home_home_wp, away_away_wp,
            off_rating_diff, def_rating_diff,
            tov_rate_diff, reb_rate_diff, ft_rate_diff,
            recent_form_home, recent_form_away,
            streak_home, streak_away,
            venue_elo_diff,
            travel_burden_home,
            travel_burden_away,
            standings_diff,
            home_playoff_race,
            away_playoff_race,
            altitude_advantage,
            star_adjustment_home,
            star_adjustment_away,
            star_out_home,
            star_out_away,
            total_minutes_missing_home,
            total_minutes_missing_away,
            avg_foul_rate_crew,
            avg_pace_impact_crew,
            home_whistle_bias_crew,
            home_spread_closing,
            line_movement,
            home_ml_implied_prob,
        ]
        rows.append(feat)
        y_list.append(1 if home_win else 0)
        if _cache_active:
            try:
                _db_cache.feature_cache_to_db(
                    gd, home_id, away_id, feat, int(home_win), _fv,
                    db_path=_db_cache.DB_PATH,
                )
            except Exception:
                pass

    # Blowout filter: remove training rows where margin > threshold (garbage-time distorts efficiency)
    blowout_threshold = getattr(config, "BLOWOUT_MARGIN_THRESHOLD", 25)
    if blowout_threshold > 0:
        filtered_rows = []
        filtered_y = []
        for i in range(len(games)):
            row = games.iloc[i]
            home_pts = float(row.get("home_pts", 0) or 0)
            away_pts = float(row.get("away_pts", 0) or 0)
            if abs(home_pts - away_pts) <= blowout_threshold:
                filtered_rows.append(rows[i])
                filtered_y.append(y_list[i])
        n_removed = len(rows) - len(filtered_rows)
        if n_removed > 0:
            logger.info("Blowout filter removed %d rows (margin > %d)", n_removed, blowout_threshold)
        rows = filtered_rows
        y_list = filtered_y

    X = np.array(rows, dtype=np.float64)
    y = np.array(y_list, dtype=np.float32)
    return X, y


def build_features_for_inference(
    upcoming: list[dict],
    past_games: pd.DataFrame,
) -> np.ndarray:
    """
    Build feature matrix for future games using past_games only.
    Uses season baselines for Z-scoring when past_games is non-empty.
    """
    if not past_games.empty:
        past_games = past_games.sort_values("game_date").reset_index(drop=True)
    team_stats = build_team_stats_from_games(past_games)
    opp_quality = build_opp_quality_from_games(past_games, team_stats) if not past_games.empty else {}
    h2h = build_h2h_from_games(past_games)
    team_elos = build_elo_from_games(past_games)
    venue_elos = build_venue_elo_from_games(past_games) if not past_games.empty else defaultdict(lambda: {"home": [], "away": []})
    baselines = build_season_baselines(past_games) if not past_games.empty else {}

    player_box_df = None
    impact_ratings = {}
    if not past_games.empty:
        try:
            from src.phase1_build.player_impact import (
                load_player_box,
                compute_player_impact_ratings,
                get_missing_player_adjustment,
                get_star_out,
                get_total_minutes_missing,
            )
            seasons_in = past_games["season"].dropna().unique().tolist() if "season" in past_games.columns else list(config.SEASON_DATE_RANGES.keys())
            years = list(dict.fromkeys(_season_to_hoopr_year(s) for s in seasons_in))
            dfs = []
            for year in years:
                df = load_player_box(year)
                if df is not None and not df.empty:
                    dfs.append(df)
            if dfs:
                player_box_df = pd.concat(dfs, ignore_index=True)
                impact_ratings = compute_player_impact_ratings(player_box_df)
        except Exception as e:
            logger.debug("Star player weight unavailable for inference: %s", e)

    # Referee features (optional)
    _officials_df_inf = None
    _official_stats_inf = None
    _league_avg_pace_inf = 100.0
    if not past_games.empty:
        try:
            from src.phase1_build.referee import (
                load_officials_data,
                build_official_stats,
                compute_league_avg_pace,
            )
            seasons_list_inf = past_games["season"].dropna().unique().tolist() if "season" in past_games.columns else list(config.SEASON_DATE_RANGES.keys())
            _officials_df_inf = load_officials_data(seasons_list_inf)
            if _officials_df_inf is not None:
                _official_stats_inf = build_official_stats(past_games, _officials_df_inf)
                _league_avg_pace_inf = compute_league_avg_pace(past_games)
        except Exception as e:
            logger.debug("Referee data unavailable for inference: %s", e)

    # Odds features for inference (optional)
    _odds_df_inf = None
    if not past_games.empty:
        try:
            from src.phase1_build.odds import load_odds_data as _load_odds_inf
            seasons_list_odds_inf = past_games["season"].dropna().unique().tolist() if "season" in past_games.columns else list(config.SEASON_DATE_RANGES.keys())
            _odds_df_inf = _load_odds_inf(seasons_list_odds_inf)
        except Exception as e:
            logger.debug("Odds data unavailable for inference: %s", e)

    rows = []
    for game in upcoming:
        gd = str(game["game_date"])[:10]
        season = _infer_season(gd)
        home_id = int(game["home_team_id"])
        away_id = int(game["away_team_id"])

        home_history = team_stats.get(home_id, [])
        away_history = team_stats.get(away_id, [])

        home_venue_elo = _get_venue_elo_before(venue_elos.get(home_id, {}).get("home", []), gd)
        away_venue_elo = _get_venue_elo_before(venue_elos.get(away_id, {}).get("away", []), gd)
        venue_elo_diff = home_venue_elo - away_venue_elo

        travel_burden_home = _travel_miles_7d(home_id, gd, past_games, TEAM_ARENAS) if not past_games.empty else 0.0
        travel_burden_away = _travel_miles_7d(away_id, gd, past_games, TEAM_ARENAS) if not past_games.empty else 0.0

        home_season_wp = _season_win_pct(home_history, gd, season)
        away_season_wp = _season_win_pct(away_history, gd, season)
        standings_diff = home_season_wp - away_season_wp
        home_playoff_race = _playoff_race_factor(home_season_wp)
        away_playoff_race = _playoff_race_factor(away_season_wp)

        altitude_advantage = 0.0
        alt_teams = getattr(config, "ALTITUDE_TEAMS", {})
        home_alt = alt_teams.get(home_id, 0)
        away_alt = alt_teams.get(away_id, 0)
        if home_alt and not away_alt:
            altitude_advantage = home_alt / 5280.0
        elif away_alt and not home_alt:
            altitude_advantage = -away_alt / 5280.0

        star_adjustment_home = 0.0
        star_adjustment_away = 0.0
        star_out_home = 0.0
        star_out_away = 0.0
        total_minutes_missing_home = 0.0
        total_minutes_missing_away = 0.0
        if player_box_df is not None and impact_ratings:
            try:
                star_adjustment_home = get_missing_player_adjustment(home_id, gd, player_box_df, impact_ratings)
                star_adjustment_away = get_missing_player_adjustment(away_id, gd, player_box_df, impact_ratings)
                star_out_home = get_star_out(home_id, gd, player_box_df, impact_ratings)
                star_out_away = get_star_out(away_id, gd, player_box_df, impact_ratings)
                total_minutes_missing_home = get_total_minutes_missing(home_id, gd, player_box_df, impact_ratings)
                total_minutes_missing_away = get_total_minutes_missing(away_id, gd, player_box_df, impact_ratings)
            except Exception:
                pass

        home_nr = _rolling_avg(home_history, gd, ROLLING_WINDOW, 1, baselines=baselines or None, season=season if baselines else None)
        away_nr = _rolling_avg(away_history, gd, ROLLING_WINDOW, 1, baselines=baselines or None, season=season if baselines else None)
        home_pace = _rolling_avg(home_history, gd, ROLLING_WINDOW, 2, baselines=baselines or None, season=season if baselines else None)
        away_pace = _rolling_avg(away_history, gd, ROLLING_WINDOW, 2, baselines=baselines or None, season=season if baselines else None)
        home_efg = _rolling_avg(home_history, gd, ROLLING_WINDOW, 3, baselines=baselines or None, season=season if baselines else None)
        away_efg = _rolling_avg(away_history, gd, ROLLING_WINDOW, 3, baselines=baselines or None, season=season if baselines else None)

        # Opponent-adjusted stats (Step 2.2)
        home_sos_nr, home_sos_pace, home_sos_efg = _rolling_sos(opp_quality.get(home_id, []), gd, ROLLING_WINDOW)
        away_sos_nr, away_sos_pace, away_sos_efg = _rolling_sos(opp_quality.get(away_id, []), gd, ROLLING_WINDOW)

        home_wp = _rolling_win_pct(home_history, gd, ROLLING_WINDOW)
        away_wp = _rolling_win_pct(away_history, gd, ROLLING_WINDOW)
        h2h_pct = _h2h_home_win_pct(h2h, home_id, away_id, gd)

        home_elo = _get_elo_before(team_elos.get(home_id, []), gd)
        away_elo = _get_elo_before(team_elos.get(away_id, []), gd)
        elo_diff = home_elo - away_elo

        net_rating_diff = (home_nr + home_sos_nr) - (away_nr + away_sos_nr)
        pace_diff = (home_pace + home_sos_pace) - (away_pace + away_sos_pace)
        efg_diff = (home_efg + home_sos_efg) - (away_efg + away_sos_efg)

        rest_home = _rest_days(home_history, gd)
        rest_away = _rest_days(away_history, gd)
        is_b2b_home = 1.0 if rest_home == 1 else 0.0
        is_b2b_away = 1.0 if rest_away == 1 else 0.0
        home_home_wp = _win_pct_venue(home_history, gd, ROLLING_WINDOW, True)
        away_away_wp = _win_pct_venue(away_history, gd, ROLLING_WINDOW, False)
        b_s = baselines or None
        s = season if baselines else None
        home_off = _off_rating_avg(home_history, gd, ROLLING_WINDOW, baselines=b_s, season=s)
        away_off = _off_rating_avg(away_history, gd, ROLLING_WINDOW, baselines=b_s, season=s)
        home_def = _def_rating_avg(home_history, gd, ROLLING_WINDOW, baselines=b_s, season=s)
        away_def = _def_rating_avg(away_history, gd, ROLLING_WINDOW, baselines=b_s, season=s)
        off_rating_diff = (home_off + home_sos_nr) - (away_off + away_sos_nr)
        def_rating_diff = (home_def - home_sos_nr) - (away_def - away_sos_nr)
        home_tov_r = _tov_rate_avg(home_history, gd, ROLLING_WINDOW, baselines=b_s, season=s)
        away_tov_r = _tov_rate_avg(away_history, gd, ROLLING_WINDOW, baselines=b_s, season=s)
        home_reb_r = _reb_rate_avg(home_history, gd, ROLLING_WINDOW, baselines=b_s, season=s)
        away_reb_r = _reb_rate_avg(away_history, gd, ROLLING_WINDOW, baselines=b_s, season=s)
        home_ft_r = _ft_rate_avg(home_history, gd, ROLLING_WINDOW, baselines=b_s, season=s)
        away_ft_r = _ft_rate_avg(away_history, gd, ROLLING_WINDOW, baselines=b_s, season=s)
        tov_rate_diff = home_tov_r - away_tov_r
        reb_rate_diff = home_reb_r - away_reb_r
        ft_rate_diff = home_ft_r - away_ft_r
        recent_form_home = _recent_form(home_history, gd, ROLLING_WINDOW_RECENT)
        recent_form_away = _recent_form(away_history, gd, ROLLING_WINDOW_RECENT)
        streak_home = _streak(home_history, gd)
        streak_away = _streak(away_history, gd)

        # Odds features (Step 2.4)
        inf_home_spread_closing = 0.0
        inf_line_movement = 0.0
        inf_home_ml_implied_prob = 0.5
        if _odds_df_inf is not None:
            try:
                from src.phase1_build.odds import get_odds_features as _gof_inf
                game_id_odds = str(game.get("game_id", "") or "")
                inf_home_spread_closing, inf_line_movement, inf_home_ml_implied_prob = _gof_inf(
                    game_id_odds, _odds_df_inf
                )
            except Exception:
                pass

        # Referee crew features (Step 2.3)
        inf_avg_foul_rate_crew = 0.0
        inf_avg_pace_impact_crew = 0.0
        inf_home_whistle_bias_crew = 0.0
        if _officials_df_inf is not None and _official_stats_inf is not None:
            try:
                from src.phase1_build.referee import get_crew_features as _gcf_inf
                game_id_inf = str(game.get("game_id", "") or "")
                inf_avg_foul_rate_crew, inf_avg_pace_impact_crew, inf_home_whistle_bias_crew = _gcf_inf(
                    game_id_inf, gd, _officials_df_inf, _official_stats_inf, _league_avg_pace_inf
                )
            except Exception:
                pass

        rows.append([
            net_rating_diff, pace_diff, efg_diff, h2h_pct, home_wp, away_wp, elo_diff,
            rest_home, rest_away, is_b2b_home, is_b2b_away,
            home_home_wp, away_away_wp,
            off_rating_diff, def_rating_diff,
            tov_rate_diff, reb_rate_diff, ft_rate_diff,
            recent_form_home, recent_form_away,
            streak_home, streak_away,
            venue_elo_diff,
            travel_burden_home,
            travel_burden_away,
            standings_diff,
            home_playoff_race,
            away_playoff_race,
            altitude_advantage,
            star_adjustment_home,
            star_adjustment_away,
            star_out_home,
            star_out_away,
            total_minutes_missing_home,
            total_minutes_missing_away,
            inf_avg_foul_rate_crew,
            inf_avg_pace_impact_crew,
            inf_home_whistle_bias_crew,
            inf_home_spread_closing,
            inf_line_movement,
            inf_home_ml_implied_prob,
        ])

    return np.array(rows, dtype=np.float64)
