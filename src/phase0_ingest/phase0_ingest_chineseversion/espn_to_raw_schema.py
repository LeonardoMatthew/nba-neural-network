"""
Convert ESPN team_box format (2 rows per game) to project RAW_GAME_COLUMNS schema.

hoopR ESPN team_box columns (approximate):
  game_id, season, game_date, team_abbreviation, team_id, team_home_away, team_score,
  field_goals_made, field_goals_attempted, field_goal_pct, three_point_field_goals_made,
  three_point_field_goals_attempted, three_point_field_goal_pct, free_throws_made,
  free_throws_attempted, free_throw_pct, offensive_rebounds, defensive_rebounds,
  total_rebounds, assists, steals, blocks, turnovers, fouls, team_winner, etc.
"""

import logging
from typing import Any

import pandas as pd

from src import config
from src.team_lookup import ABBR_TO_TEAM_ID, TEAM_ID_TO_ABBR_AND_NAME

logger = logging.getLogger(__name__)

# ESPN/hoopR may use different abbreviations than stats.nba.com. Map to our canonical.
ESPN_ABBR_TO_CANONICAL: dict[str, str] = {
    "UTAH": "UTA",
    "BRK": "BKN",
    "BRO": "BKN",
    "CHO": "CHA",
    "CHA": "CHA",
    "PHO": "PHX",
    "SAS": "SAS",
    "NY": "NYK",
    "GS": "GSW",
    "SA": "SAS",
    "NO": "NOP",
    "OKC": "OKC",
    "WSH": "WAS",
}
# EAST, WEST = All-Star teams - no canonical mapping; those games are skipped


def _normalize_abbr(abbr: str) -> str:
    """Map ESPN abbreviation to our canonical (stats.nba.com) abbreviation."""
    key = abbr.strip().upper() if abbr else ""
    return ESPN_ABBR_TO_CANONICAL.get(key, key)

# ESPN column name variations (hoopR may use different names)
ESPN_COL_ALIASES = {
    "team_score": ["team_score", "score", "pts"],
    "field_goals_made": ["field_goals_made", "fgm"],
    "field_goals_attempted": ["field_goals_attempted", "fga"],
    "field_goal_pct": ["field_goal_pct", "fg_pct"],
    "three_point_field_goals_made": ["three_point_field_goals_made", "fg3m"],
    "three_point_field_goals_attempted": ["three_point_field_goals_attempted", "fg3a"],
    "three_point_field_goal_pct": ["three_point_field_goal_pct", "fg3_pct"],
    "free_throws_made": ["free_throws_made", "ftm"],
    "free_throws_attempted": ["free_throws_attempted", "fta"],
    "free_throw_pct": ["free_throw_pct", "ft_pct"],
    "offensive_rebounds": ["offensive_rebounds", "oreb"],
    "defensive_rebounds": ["defensive_rebounds", "dreb"],
    "total_rebounds": ["total_rebounds", "reb"],
    "assists": ["assists", "ast"],
    "steals": ["steals", "stl"],
    "blocks": ["blocks", "blk"],
    "turnovers": ["turnovers", "total_turnovers", "tov"],
    "fouls": ["fouls", "pf"],
}


def _get_col(df: pd.DataFrame, canonical: str) -> str | None:
    """Return first matching column name from df, or None."""
    aliases = ESPN_COL_ALIASES.get(canonical, [canonical])
    for a in aliases:
        if a in df.columns:
            return a
    return None


def _safe_get(row: pd.Series, col: str | None, default: Any = None) -> Any:
    if col is None:
        return default
    val = row.get(col)
    if pd.isna(val):
        return default
    return val


def convert_espn_team_box_to_raw(
    espn_df: pd.DataFrame,
    season: str,
    game_type: str = "Regular Season",
    date_to_iso: str | None = None,
) -> pd.DataFrame:
    """
    Convert ESPN team_box DataFrame (2 rows per game) to project raw schema.

    Args:
        espn_df: DataFrame with ESPN team_box format (one row per team per game)
        season: Season string (e.g. "2023-24")
        game_type: "Regular Season", "Playoffs", or "PlayIn"
        date_to_iso: Optional cap for game_date (filter rows with game_date <= this)

    Returns:
        DataFrame with one row per game, config.RAW_GAME_COLUMNS schema
    """
    if espn_df.empty:
        return pd.DataFrame(columns=config.RAW_GAME_COLUMNS)

    # Normalize game_date to YYYY-MM-DD
    date_col = "game_date" if "game_date" in espn_df.columns else None
    if date_col:
        espn_df = espn_df.copy()
        espn_df["_game_date_norm"] = pd.to_datetime(espn_df[date_col]).dt.strftime("%Y-%m-%d")
    else:
        espn_df["_game_date_norm"] = ""

    if date_to_iso:
        espn_df = espn_df[espn_df["_game_date_norm"] <= date_to_iso]

    home_away_col = _get_col(espn_df, "team_score")  # use any col to check; we need team_home_away
    home_away_key = "team_home_away" if "team_home_away" in espn_df.columns else None
    if not home_away_key:
        # Try alternatives
        for k in ["home_away", "loc"]:
            if k in espn_df.columns:
                home_away_key = k
                break
    if not home_away_key:
        logger.warning("No home/away column found in ESPN data; inferring from row order")
        home_away_key = None

    games = []
    for game_id, grp in espn_df.groupby("game_id"):
        if len(grp) < 2:
            continue

        home_row = None
        away_row = None
        for _, row in grp.iterrows():
            ha = _safe_get(row, home_away_key, "")
            if str(ha).upper() in ("HOME", "home", "H"):
                home_row = row
            elif str(ha).upper() in ("AWAY", "away", "A", "@"):
                away_row = row
        if home_row is None or away_row is None:
            # Fallback: first row = home, second = away (arbitrary but common)
            rows = list(grp.itertuples(index=False))
            if len(rows) >= 2:
                home_row = grp.iloc[0]
                away_row = grp.iloc[1]

        if home_row is None or away_row is None:
            continue

        def _abbr(row: pd.Series) -> str:
            for c in ["team_abbreviation", "team_abbr", "abbreviation"]:
                if c in espn_df.columns:
                    v = row.get(c)
                    if pd.notna(v) and v:
                        return str(v).strip().upper()
            return ""

        home_abbr_raw = _abbr(home_row)
        away_abbr_raw = _abbr(away_row)
        if not home_abbr_raw or not away_abbr_raw:
            continue

        home_abbr = _normalize_abbr(home_abbr_raw)
        away_abbr = _normalize_abbr(away_abbr_raw)
        if not home_abbr or not away_abbr:
            continue

        home_id = ABBR_TO_TEAM_ID.get(home_abbr)
        away_id = ABBR_TO_TEAM_ID.get(away_abbr)
        if home_id is None or away_id is None:
            logger.debug("Unknown team abbr: home=%s->%s away=%s->%s", home_abbr_raw, home_abbr, away_abbr_raw, away_abbr)
            continue

        home_name = TEAM_ID_TO_ABBR_AND_NAME.get(home_id, ("", ""))[1] if home_id else ""
        away_name = TEAM_ID_TO_ABBR_AND_NAME.get(away_id, ("", ""))[1] if away_id else ""

        game_date = _safe_get(home_row, "_game_date_norm") or _safe_get(away_row, "_game_date_norm") or ""

        def _stat(row: pd.Series, canonical: str, default: Any = 0):
            c = _get_col(espn_df, canonical)
            return _safe_get(row, c, default)

        home_pts = _stat(home_row, "team_score", 0)
        away_pts = _stat(away_row, "team_score", 0)
        home_win = home_pts > away_pts

        game_data = {
            "game_id": game_id,
            "game_date": game_date,
            "season": season,
            "game_type": game_type,
            "home_team_id": int(home_id),
            "away_team_id": int(away_id),
            "home_team_abbr": home_abbr,  # canonical
            "away_team_abbr": away_abbr,  # canonical
            "home_team_name": home_name,
            "away_team_name": away_name,
            "home_wl": "W" if home_win else "L",
            "away_wl": "L" if home_win else "W",
            "home_min": 240,
            "away_min": 240,
            "home_pts": home_pts,
            "away_pts": away_pts,
            "home_fgm": _stat(home_row, "field_goals_made"),
            "away_fgm": _stat(away_row, "field_goals_made"),
            "home_fga": _stat(home_row, "field_goals_attempted"),
            "away_fga": _stat(away_row, "field_goals_attempted"),
            "home_fg_pct": _stat(home_row, "field_goal_pct"),
            "away_fg_pct": _stat(away_row, "field_goal_pct"),
            "home_fg3m": _stat(home_row, "three_point_field_goals_made"),
            "away_fg3m": _stat(away_row, "three_point_field_goals_made"),
            "home_fg3a": _stat(home_row, "three_point_field_goals_attempted"),
            "away_fg3a": _stat(away_row, "three_point_field_goals_attempted"),
            "home_fg3_pct": _stat(home_row, "three_point_field_goal_pct"),
            "away_fg3_pct": _stat(away_row, "three_point_field_goal_pct"),
            "home_ftm": _stat(home_row, "free_throws_made"),
            "away_ftm": _stat(away_row, "free_throws_made"),
            "home_fta": _stat(home_row, "free_throws_attempted"),
            "away_fta": _stat(away_row, "free_throws_attempted"),
            "home_ft_pct": _stat(home_row, "free_throw_pct"),
            "away_ft_pct": _stat(away_row, "free_throw_pct"),
            "home_oreb": _stat(home_row, "offensive_rebounds"),
            "away_oreb": _stat(away_row, "offensive_rebounds"),
            "home_dreb": _stat(home_row, "defensive_rebounds"),
            "away_dreb": _stat(away_row, "defensive_rebounds"),
            "home_reb": _stat(home_row, "total_rebounds"),
            "away_reb": _stat(away_row, "total_rebounds"),
            "home_ast": _stat(home_row, "assists"),
            "away_ast": _stat(away_row, "assists"),
            "home_stl": _stat(home_row, "steals"),
            "away_stl": _stat(away_row, "steals"),
            "home_blk": _stat(home_row, "blocks"),
            "away_blk": _stat(away_row, "blocks"),
            "home_tov": _stat(home_row, "turnovers"),
            "away_tov": _stat(away_row, "turnovers"),
            "home_pf": _stat(home_row, "fouls"),
            "away_pf": _stat(away_row, "fouls"),
            "home_plus_minus": (home_pts - away_pts) if home_pts and away_pts else None,
            "away_plus_minus": (away_pts - home_pts) if home_pts and away_pts else None,
        }
        games.append(game_data)

    result = pd.DataFrame(games)
    if result.empty:
        return pd.DataFrame(columns=config.RAW_GAME_COLUMNS)

    for col in config.RAW_GAME_COLUMNS:
        if col not in result.columns:
            result[col] = None

    return result[config.RAW_GAME_COLUMNS]
