"""
Star player weight: load hoopR player_box parquet (China-accessible), compute per-player impact,
and return adjustment when top players are missing (e.g. 3 consecutive games DNP).
"""

import io
import logging
import os
import time
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd
import requests

from src import config

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = 20
MAX_RETRIES = 2
RETRY_BACKOFF = 2.0
IMPACT_WINDOW = 20
MISSED_GAMES_THRESHOLD = 3       # Consecutive DNPs for the original star_adjustment proxy
INJURY_DETECTION_THRESHOLD = 2   # Consecutive DNPs for the new star_out / minutes_missing features
TOP_PLAYERS_BY_MINUTES = 150
TOP_PLAYERS_FOR_STAR_OUT = 5     # Top-N by impact_score to check for star_out feature


def _fetch_url(url: str) -> Optional[bytes]:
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


# Module-level cache: once a year's data is loaded (or confirmed missing), never fetch again
_player_box_cache: dict = {}


def load_player_box(year: int) -> Optional[pd.DataFrame]:
    """
    Load player_box_{year}.parquet via primary -> mirror -> local (same pattern as team_box).
    Results are cached in memory for the lifetime of the process — subsequent calls for
    the same year are instant (no network, no disk I/O).
    """
    if year in _player_box_cache:
        return _player_box_cache[year]
    base = getattr(
        config,
        "HOOPR_PLAYER_BOX_BASE_URL",
        "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/player_box/parquet",
    ).rstrip("/")
    url = f"{base}/player_box_{year}.parquet"
    content = _fetch_url(url)
    if content is not None:
        try:
            df = pd.read_parquet(io.BytesIO(content))
            if df is not None and not df.empty:
                _player_box_cache[year] = df
                return df
        except Exception as e:
            logger.warning("Failed to parse primary player_box parquet: %s", e)

    china_base = getattr(config, "CHINA_DATA_BASE_URL", "") or os.environ.get("CHINA_DATA_BASE_URL", "")
    if china_base:
        mirror_url = f"{china_base.rstrip('/')}/player_box_{year}.parquet"
        content = _fetch_url(mirror_url)
        if content is not None:
            try:
                df = pd.read_parquet(io.BytesIO(content))
                if df is not None and not df.empty:
                    logger.info("Using player_box from mirror: %s", mirror_url)
                    _player_box_cache[year] = df
                    return df
            except Exception as e:
                logger.warning("Failed to parse mirror parquet: %s", e)

    local_dir = getattr(config, "CHINA_LOCAL_DATA_DIR", "") or os.environ.get("CHINA_LOCAL_DATA_DIR", "")
    if local_dir and os.path.isdir(local_dir):
        path = os.path.join(local_dir, f"player_box_{year}.parquet")
        if os.path.isfile(path):
            try:
                df = pd.read_parquet(path)
                if df is not None and not df.empty:
                    logger.info("Using player_box from local: %s", path)
                    _player_box_cache[year] = df
                    return df
            except Exception as e:
                logger.warning("Failed to load local parquet %s: %s", path, e)

    logger.warning("Could not load player_box for year %s", year)
    _player_box_cache[year] = None  # cache the miss too — never fetch again this session
    return None


def _col(df: pd.DataFrame, *candidates: str) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def compute_player_impact_ratings(player_box_df: pd.DataFrame) -> dict:
    """
    Per-player impact from last 20 games: (plus_minus / max(minutes,1)) * minutes_share.
    Returns dict: athlete_id -> {team_id, impact_score, ...}. Top 150 by total minutes.
    """
    if player_box_df is None or player_box_df.empty:
        return {}
    df = player_box_df.copy()
    date_col = _col(df, "game_date", "game_date_time")
    aid_col = _col(df, "athlete_id", "athlete_id")
    min_col = _col(df, "minutes", "MIN", "min")
    pm_col = _col(df, "plus_minus", "plus_minus", "PLUS_MINUS")
    tid_col = _col(df, "team_id", "team_id")
    dnp_col = _col(df, "did_not_play", "did_not_play")
    if not all([date_col, aid_col, min_col, tid_col]):
        logger.warning("player_box missing required columns for impact")
        return {}

    df[date_col] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
    if pm_col:
        df["_pm"] = pd.to_numeric(df[pm_col], errors="coerce").fillna(0)
    else:
        df["_pm"] = 0.0
    df["_min"] = pd.to_numeric(df[min_col], errors="coerce").fillna(0)
    df["_dnp"] = df[dnp_col].fillna(False).astype(bool) if dnp_col else pd.Series(False, index=df.index)

    df = df.sort_values(date_col)
    impact_by_player: dict = {}
    total_minutes_by_player: dict = defaultdict(float)

    for aid in df[aid_col].dropna().unique():
        sub = df[df[aid_col] == aid].copy()
        if len(sub) < 2:
            continue
        sub = sub.tail(IMPACT_WINDOW)
        team_id = int(sub[tid_col].iloc[-1]) if tid_col else 0
        total_min = sub["_min"].sum()
        total_minutes_by_player[aid] = total_min
        if total_min < 1:
            continue
        # minutes_share per game; impact = sum of (pm_per_min * min_share) over window, normalized
        sub["_min_share"] = sub["_min"] / sub.groupby(date_col)["_min"].transform("sum").replace(0, 1)
        sub["_pm_per_min"] = sub["_pm"] / sub["_min"].replace(0, 1)
        impact = (sub["_pm_per_min"] * sub["_min_share"]).sum() / max(len(sub), 1)
        impact_by_player[aid] = {"team_id": team_id, "impact_score": float(impact), "total_minutes": total_min}

    # Keep top TOP_PLAYERS_BY_MINUTES by total minutes
    sorted_ids = sorted(impact_by_player.keys(), key=lambda x: total_minutes_by_player[x], reverse=True)
    top_ids = set(sorted_ids[:TOP_PLAYERS_BY_MINUTES])
    return {aid: impact_by_player[aid] for aid in top_ids if aid in impact_by_player}


def get_missing_player_adjustment(
    team_id: int,
    game_date: str,
    player_box_df: Optional[pd.DataFrame],
    impact_ratings: dict,
) -> float:
    """
    If a top-impact player for this team had DNP or 0 minutes in all of the last 3 games, treat as out.
    Return negative sum of their impact (clamped to [-1, 0]). Else 0.0.
    """
    if player_box_df is None or player_box_df.empty or not impact_ratings:
        return 0.0
    df = player_box_df
    date_col = _col(df, "game_date", "game_date_time")
    aid_col = _col(df, "athlete_id", "athlete_id")
    min_col = _col(df, "minutes", "minutes", "MIN", "min")
    tid_col = _col(df, "team_id", "team_id")
    dnp_col = _col(df, "did_not_play", "did_not_play")
    if not all([date_col, aid_col, tid_col]):
        return 0.0

    team_players = [aid for aid, v in impact_ratings.items() if v.get("team_id") == team_id]
    if not team_players:
        return 0.0

    team_games = df[df[tid_col] == team_id].copy()
    if team_games.empty:
        return 0.0
    team_games[date_col] = pd.to_datetime(team_games[date_col]).dt.strftime("%Y-%m-%d")
    team_games = team_games[team_games[date_col] < game_date].sort_values(date_col)
    last_dates = team_games[date_col].drop_duplicates().tail(MISSED_GAMES_THRESHOLD).tolist()
    if len(last_dates) < MISSED_GAMES_THRESHOLD:
        return 0.0

    last_games = team_games[team_games[date_col].isin(last_dates)]
    adjustment = 0.0
    for aid in team_players:
        player_games = last_games[last_games[aid_col] == aid]
        if len(player_games) < len(last_dates):
            continue
        mins = player_games[min_col] if min_col else pd.Series([0] * len(player_games))
        mins = pd.to_numeric(mins, errors="coerce").fillna(0)
        dnp = player_games[dnp_col].all() if dnp_col and dnp_col in player_games.columns else False
        if (mins == 0).all() or dnp:
            adjustment += impact_ratings[aid].get("impact_score", 0.0)
    # Clamp to [-1, 0]; scale so large impact sum becomes -1
    if adjustment > 0:
        adjustment = -min(1.0, adjustment / 10.0)
    return float(adjustment)


# ---------------------------------------------------------------------------
# Phase 2: improved injury features (2-game threshold, separate signals)
# ---------------------------------------------------------------------------

def _get_dnp_player_minutes(
    team_id: int,
    game_date: str,
    player_box_df: pd.DataFrame,
    impact_ratings: dict,
    threshold: int = INJURY_DETECTION_THRESHOLD,
) -> list[tuple[int, float]]:
    """
    Return list of (athlete_id, avg_minutes_when_healthy) for top-impact players
    who DNP'd in all of the last `threshold` games before game_date.
    avg_minutes is computed from their last IMPACT_WINDOW healthy games before the injury.
    """
    df = player_box_df
    date_col = _col(df, "game_date", "game_date_time")
    aid_col = _col(df, "athlete_id", "athlete_id")
    min_col = _col(df, "minutes", "MIN", "min")
    tid_col = _col(df, "team_id", "team_id")
    dnp_col = _col(df, "did_not_play", "did_not_play")
    if not all([date_col, aid_col, tid_col]):
        return []

    team_players = [aid for aid, v in impact_ratings.items() if v.get("team_id") == team_id]
    if not team_players:
        return []

    team_games = df[df[tid_col] == team_id].copy()
    if team_games.empty:
        return []
    team_games[date_col] = pd.to_datetime(team_games[date_col]).dt.strftime("%Y-%m-%d")
    team_games = team_games[team_games[date_col] < game_date].sort_values(date_col)
    last_dates = team_games[date_col].drop_duplicates().tail(threshold).tolist()
    if len(last_dates) < threshold:
        return []

    last_games = team_games[team_games[date_col].isin(last_dates)]
    result = []
    for aid in team_players:
        player_last = last_games[last_games[aid_col] == aid]
        if len(player_last) < len(last_dates):
            continue
        mins = pd.to_numeric(player_last[min_col], errors="coerce").fillna(0) if min_col else pd.Series([0] * len(player_last))
        dnp_flag = player_last[dnp_col].all() if dnp_col and dnp_col in player_last.columns else False
        if (mins == 0).all() or dnp_flag:
            # Avg minutes from healthy games before the injury window
            healthy = team_games[(team_games[aid_col] == aid) & (team_games[date_col] < last_dates[0])]
            avg_mins = (
                float(pd.to_numeric(healthy[min_col].tail(IMPACT_WINDOW), errors="coerce").fillna(0).mean())
                if (min_col and not healthy.empty)
                else 0.0
            )
            result.append((aid, avg_mins))
    return result


def get_star_out(
    team_id: int,
    game_date: str,
    player_box_df: Optional[pd.DataFrame],
    impact_ratings: dict,
) -> float:
    """
    Returns 1.0 if any top-impact player (top TOP_PLAYERS_FOR_STAR_OUT by impact_score)
    for team_id has been DNP in the last INJURY_DETECTION_THRESHOLD games. Else 0.0.
    """
    if player_box_df is None or player_box_df.empty or not impact_ratings:
        return 0.0
    team_impacts = sorted(
        [(aid, v) for aid, v in impact_ratings.items() if v.get("team_id") == team_id],
        key=lambda x: x[1].get("impact_score", 0.0),
        reverse=True,
    )
    if not team_impacts:
        return 0.0
    top_ids = {aid for aid, _ in team_impacts[:TOP_PLAYERS_FOR_STAR_OUT]}
    dnp_players = _get_dnp_player_minutes(team_id, game_date, player_box_df, impact_ratings)
    return 1.0 if any(aid in top_ids for aid, _ in dnp_players) else 0.0


def get_total_minutes_missing(
    team_id: int,
    game_date: str,
    player_box_df: Optional[pd.DataFrame],
    impact_ratings: dict,
) -> float:
    """
    Sum of average minutes per game (when healthy) for all top-impact players who
    have been DNP in the last INJURY_DETECTION_THRESHOLD games. Raw minutes value
    (e.g. 35.0 if a 35-min/game player is out). StandardScaler normalises downstream.
    """
    if player_box_df is None or player_box_df.empty or not impact_ratings:
        return 0.0
    dnp_players = _get_dnp_player_minutes(team_id, game_date, player_box_df, impact_ratings)
    return float(sum(avg_min for _, avg_min in dnp_players))
