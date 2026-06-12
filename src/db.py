"""
SQLite database layer for NBA prediction model.

Tables:
  games              - raw game data (mirrors data/raw/games_{season}.csv)
  predictions        - model predictions per cycle (mirrors predictions_latest.csv)
  evaluation_results - per-game prediction correctness
  elo_ratings        - ELO snapshots per cycle (mirrors elo_snapshot_latest.json)
  cumulative_stats   - running accuracy totals (mirrors cumulative_stats.json)
  feature_cache      - computed 31-feature matrix per game (Step 1.3 placeholder)

Usage:
  Enabled via --use-sqlite CLI flag.  Default is flat-file (CSV/JSON) for full
  backward compatibility.  When enabled, read/write functions route through this
  module instead of the legacy flat-file helpers.

Migration:
  python main.py --migrate-db   # imports all CSV/JSON data into SQLite once
"""

import contextlib
import json
import logging
import os
import re
import sqlite3
from datetime import datetime
from typing import Optional

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Database path
# ---------------------------------------------------------------------------

DB_PATH = os.path.join(config.CHECKPOINTS_DIR, "nba_model.db")

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS games (
    game_id          TEXT,
    game_date        TEXT NOT NULL,
    season           TEXT NOT NULL,
    game_type        TEXT,
    home_team_id     INTEGER,
    away_team_id     INTEGER,
    home_team_abbr   TEXT,
    away_team_abbr   TEXT,
    home_team_name   TEXT,
    away_team_name   TEXT,
    home_wl          TEXT,
    home_min         REAL,
    home_pts         REAL,
    home_fgm         REAL,
    home_fga         REAL,
    home_fg_pct      REAL,
    home_fg3m        REAL,
    home_fg3a        REAL,
    home_fg3_pct     REAL,
    home_ftm         REAL,
    home_fta         REAL,
    home_ft_pct      REAL,
    home_oreb        REAL,
    home_dreb        REAL,
    home_reb         REAL,
    home_ast         REAL,
    home_stl         REAL,
    home_blk         REAL,
    home_tov         REAL,
    home_pf          REAL,
    home_plus_minus  REAL,
    away_wl          TEXT,
    away_min         REAL,
    away_pts         REAL,
    away_fgm         REAL,
    away_fga         REAL,
    away_fg_pct      REAL,
    away_fg3m        REAL,
    away_fg3a        REAL,
    away_fg3_pct     REAL,
    away_ftm         REAL,
    away_fta         REAL,
    away_ft_pct      REAL,
    away_oreb        REAL,
    away_dreb        REAL,
    away_reb         REAL,
    away_ast         REAL,
    away_stl         REAL,
    away_blk         REAL,
    away_tov         REAL,
    away_pf          REAL,
    away_plus_minus  REAL,
    PRIMARY KEY (game_date, home_team_id, away_team_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    game_date        TEXT NOT NULL,
    home             TEXT NOT NULL,
    away             TEXT NOT NULL,
    home_team_id     INTEGER,
    away_team_id     INTEGER,
    P_home_win       REAL,
    predicted_winner TEXT,
    confidence       REAL,
    cycle_id         TEXT
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    evaluated_at     TEXT NOT NULL,
    game_date        TEXT NOT NULL,
    home             TEXT NOT NULL,
    away             TEXT NOT NULL,
    predicted_winner TEXT,
    actual_winner    TEXT,
    correct          INTEGER,
    P_home_win       REAL,
    cycle_id         TEXT
);

CREATE TABLE IF NOT EXISTS elo_ratings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_date TEXT NOT NULL,
    team_id       INTEGER NOT NULL,
    team_abbr     TEXT,
    elo           REAL,
    rank          INTEGER
);

CREATE TABLE IF NOT EXISTS cumulative_stats (
    key        TEXT PRIMARY KEY,
    value_int  INTEGER,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS feature_cache (
    game_date        TEXT NOT NULL,
    home_team_id     INTEGER NOT NULL,
    away_team_id     INTEGER NOT NULL,
    feature_version  TEXT NOT NULL,
    features_json    TEXT NOT NULL,
    label            INTEGER,
    PRIMARY KEY (game_date, home_team_id, away_team_id, feature_version)
);
"""

# ---------------------------------------------------------------------------
# Connection management
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _connect(db_path: str = DB_PATH):
    """Yield a SQLite connection with WAL mode and foreign keys on."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str = DB_PATH) -> None:
    """Create all tables if they do not exist. Safe to call repeatedly."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)
    logger.info("SQLite DB initialised at %s", db_path)


# ---------------------------------------------------------------------------
# Games table
# ---------------------------------------------------------------------------

def games_to_db(df: pd.DataFrame, db_path: str = DB_PATH) -> int:
    """
    Upsert a games DataFrame into the games table.
    Returns the number of rows inserted/replaced.
    """
    if df.empty:
        return 0
    init_db(db_path)
    df = df.copy()
    if "game_date" in df.columns:
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")

    cols = [c for c in _games_columns() if c in df.columns]
    rows = df[cols].where(pd.notna(df[cols]), None).to_dict("records")

    placeholders = ", ".join(f":{c}" for c in cols)
    col_list = ", ".join(cols)
    sql = f"INSERT OR REPLACE INTO games ({col_list}) VALUES ({placeholders})"

    with _connect(db_path) as conn:
        conn.executemany(sql, rows)

    logger.debug("games_to_db: upserted %d rows", len(rows))
    return len(rows)


def db_to_games(
    season: Optional[str] = None,
    before_date: Optional[str] = None,
    db_path: str = DB_PATH,
) -> pd.DataFrame:
    """
    Read games from DB.  Optionally filter by season and/or before_date (inclusive).
    Returns DataFrame with same schema as raw CSV.
    """
    init_db(db_path)
    conditions = []
    params: list = []
    if season:
        conditions.append("season = ?")
        params.append(season)
    if before_date:
        conditions.append("game_date <= ?")
        params.append(before_date)

    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"SELECT * FROM games {where} ORDER BY game_date"

    with _connect(db_path) as conn:
        cursor = conn.execute(sql, params)
        rows = cursor.fetchall()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame([dict(r) for r in rows])
    if "game_date" in df.columns:
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    return df


def db_to_all_games(db_path: str = DB_PATH) -> pd.DataFrame:
    """Load all seasons from DB into one DataFrame (same shape as concatenated CSVs)."""
    return db_to_games(db_path=db_path)


def _games_columns() -> list[str]:
    """All column names for the games table (matches RAW_GAME_COLUMNS + season)."""
    base = list(config.RAW_GAME_COLUMNS)
    if "season" not in base:
        base.insert(base.index("game_date") + 1, "season")
    return base


# ---------------------------------------------------------------------------
# Predictions table
# ---------------------------------------------------------------------------

def predictions_to_db(
    df: pd.DataFrame,
    cycle_id: Optional[str] = None,
    db_path: str = DB_PATH,
) -> int:
    """Insert predictions into predictions table. Returns rows inserted."""
    if df.empty:
        return 0
    init_db(db_path)
    now = datetime.utcnow().isoformat()
    df = df.copy()
    if "game_date" in df.columns:
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    df["created_at"] = now
    df["cycle_id"] = cycle_id or now[:10]

    cols = [
        "created_at", "game_date", "home", "away", "home_team_id", "away_team_id",
        "P_home_win", "predicted_winner", "confidence", "cycle_id",
    ]
    present = [c for c in cols if c in df.columns]
    rows = df[present].where(pd.notna(df[present]), None).to_dict("records")
    placeholders = ", ".join(f":{c}" for c in present)
    col_list = ", ".join(present)
    sql = f"INSERT INTO predictions ({col_list}) VALUES ({placeholders})"

    with _connect(db_path) as conn:
        conn.executemany(sql, rows)

    logger.debug("predictions_to_db: inserted %d rows (cycle_id=%s)", len(rows), cycle_id)
    return len(rows)


def db_to_predictions_latest(db_path: str = DB_PATH) -> pd.DataFrame:
    """Return the most recent prediction cycle as a DataFrame."""
    init_db(db_path)
    sql = """
        SELECT * FROM predictions
        WHERE cycle_id = (SELECT cycle_id FROM predictions ORDER BY created_at DESC LIMIT 1)
        ORDER BY game_date, home
    """
    with _connect(db_path) as conn:
        cursor = conn.execute(sql)
        rows = cursor.fetchall()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


def db_to_predictions_by_cycle(cycle_id: str, db_path: str = DB_PATH) -> pd.DataFrame:
    """Return predictions for a specific cycle_id."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute(
            "SELECT * FROM predictions WHERE cycle_id = ? ORDER BY game_date, home",
            [cycle_id],
        )
        rows = cursor.fetchall()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


# ---------------------------------------------------------------------------
# Evaluation results table
# ---------------------------------------------------------------------------

def evaluation_to_db(
    results: list[dict],
    cycle_id: Optional[str] = None,
    db_path: str = DB_PATH,
) -> int:
    """Insert per-game evaluation results. Returns rows inserted."""
    if not results:
        return 0
    init_db(db_path)
    now = datetime.utcnow().isoformat()
    cid = cycle_id or now[:10]
    rows = []
    for r in results:
        rows.append({
            "evaluated_at": now,
            "game_date": str(r.get("game_date", ""))[:10],
            "home": r.get("home", ""),
            "away": r.get("away", ""),
            "predicted_winner": r.get("predicted_winner"),
            "actual_winner": r.get("actual_winner"),
            "correct": 1 if r.get("correct") else 0,
            "P_home_win": r.get("P_home_win"),
            "cycle_id": cid,
        })
    sql = """INSERT INTO evaluation_results
             (evaluated_at, game_date, home, away, predicted_winner, actual_winner,
              correct, P_home_win, cycle_id)
             VALUES (:evaluated_at, :game_date, :home, :away, :predicted_winner,
                     :actual_winner, :correct, :P_home_win, :cycle_id)"""
    with _connect(db_path) as conn:
        conn.executemany(sql, rows)
    logger.debug("evaluation_to_db: inserted %d rows", len(rows))
    return len(rows)


def db_to_evaluation_results(db_path: str = DB_PATH) -> pd.DataFrame:
    """Return all evaluation results as a DataFrame."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute("SELECT * FROM evaluation_results ORDER BY game_date, home")
        rows = cursor.fetchall()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


# ---------------------------------------------------------------------------
# Cumulative stats table
# ---------------------------------------------------------------------------

def cumulative_stats_from_db(db_path: str = DB_PATH) -> dict:
    """Return cumulative accuracy stats as dict (same structure as cumulative_stats.json)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute("SELECT key, value_int FROM cumulative_stats")
        rows = cursor.fetchall()
    return {r["key"]: r["value_int"] for r in rows}


def cumulative_stats_to_db(correct: int, total: int, db_path: str = DB_PATH) -> None:
    """Increment cumulative stats (total_correct and total_predictions)."""
    init_db(db_path)
    now = datetime.utcnow().isoformat()
    existing = cumulative_stats_from_db(db_path)
    new_correct = existing.get("total_correct", 0) + correct
    new_total = existing.get("total_predictions", 0) + total

    sql = """INSERT INTO cumulative_stats (key, value_int, updated_at)
             VALUES (?, ?, ?)
             ON CONFLICT(key) DO UPDATE SET value_int = excluded.value_int,
                                            updated_at = excluded.updated_at"""
    with _connect(db_path) as conn:
        conn.execute(sql, ("total_correct", new_correct, now))
        conn.execute(sql, ("total_predictions", new_total, now))
    logger.debug("cumulative_stats_to_db: +%d/%d → %d/%d", correct, total, new_correct, new_total)


# ---------------------------------------------------------------------------
# ELO ratings table
# ---------------------------------------------------------------------------

def elo_snapshot_to_db(
    elo_rank: list[dict],
    snapshot_date: Optional[str] = None,
    db_path: str = DB_PATH,
) -> int:
    """Insert an ELO snapshot. Returns rows inserted."""
    if not elo_rank:
        return 0
    init_db(db_path)
    snap = snapshot_date or datetime.utcnow().strftime("%Y-%m-%d")
    rows = [
        {
            "snapshot_date": snap,
            "team_id": r.get("team_id", 0),
            "team_abbr": r.get("team", r.get("team_abbr", "")),
            "elo": r.get("elo"),
            "rank": r.get("rank"),
        }
        for r in elo_rank
    ]
    sql = """INSERT INTO elo_ratings (snapshot_date, team_id, team_abbr, elo, rank)
             VALUES (:snapshot_date, :team_id, :team_abbr, :elo, :rank)"""
    with _connect(db_path) as conn:
        conn.executemany(sql, rows)
    logger.debug("elo_snapshot_to_db: inserted %d rows (date=%s)", len(rows), snap)
    return len(rows)


def elo_snapshot_from_db(
    snapshot_date: Optional[str] = None,
    db_path: str = DB_PATH,
) -> list[dict]:
    """
    Return the latest (or a specific date's) ELO snapshot as a list of dicts.
    Each dict: {rank, team, elo, snapshot_date}.
    """
    init_db(db_path)
    if snapshot_date:
        sql = "SELECT * FROM elo_ratings WHERE snapshot_date = ? ORDER BY rank"
        params = [snapshot_date]
    else:
        sql = """SELECT * FROM elo_ratings
                 WHERE snapshot_date = (SELECT MAX(snapshot_date) FROM elo_ratings)
                 ORDER BY rank"""
        params = []

    with _connect(db_path) as conn:
        cursor = conn.execute(sql, params)
        rows = cursor.fetchall()

    return [
        {"rank": r["rank"], "team": r["team_abbr"], "elo": r["elo"],
         "snapshot_date": r["snapshot_date"]}
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Feature cache table (Step 1.3 placeholder)
# ---------------------------------------------------------------------------

def feature_cache_to_db(
    game_date: str,
    home_team_id: int,
    away_team_id: int,
    features: list[float],
    label: Optional[int],
    feature_version: str,
    db_path: str = DB_PATH,
) -> None:
    """Cache a feature vector for one game."""
    init_db(db_path)
    sql = """INSERT OR REPLACE INTO feature_cache
             (game_date, home_team_id, away_team_id, feature_version, features_json, label)
             VALUES (?, ?, ?, ?, ?, ?)"""
    with _connect(db_path) as conn:
        conn.execute(sql, (game_date, home_team_id, away_team_id, feature_version,
                           json.dumps(features), label))


def feature_cache_from_db(
    game_date: str,
    home_team_id: int,
    away_team_id: int,
    feature_version: str,
    db_path: str = DB_PATH,
) -> Optional[list[float]]:
    """Return cached feature vector for a game, or None if not cached."""
    init_db(db_path)
    sql = """SELECT features_json FROM feature_cache
             WHERE game_date=? AND home_team_id=? AND away_team_id=? AND feature_version=?"""
    with _connect(db_path) as conn:
        cursor = conn.execute(sql, (game_date, home_team_id, away_team_id, feature_version))
        row = cursor.fetchone()
    if row is None:
        return None
    return json.loads(row["features_json"])


# ---------------------------------------------------------------------------
# Migration: CSV/JSON → SQLite
# ---------------------------------------------------------------------------

def _season_from_path(path: str) -> Optional[str]:
    """Extract season string from a path like 'data/raw/games_2023-24.csv'."""
    m = re.search(r"games_(\d{4}-\d{2,4})\.csv", os.path.basename(path))
    return m.group(1) if m else None


def migrate_from_flat_files(db_path: str = DB_PATH) -> dict:
    """
    One-time migration: copy all flat-file data into SQLite.

    Reads:
      - data/raw/games_{season}.csv        → games table
      - data/checkpoints/predictions_latest.csv → predictions table
      - data/checkpoints/cumulative_stats.json  → cumulative_stats table
      - TRAINING RESULT/elo_snapshot_latest.json → elo_ratings table

    Returns a summary dict with row counts.
    """
    from src import utils  # avoid circular at module level

    init_db(db_path)
    summary = {"games": 0, "predictions": 0, "cumulative_stats": 0, "elo_ratings": 0}

    # 1. Raw games CSVs
    for season in config.SEASONS:
        path = config.get_raw_games_path(season)
        if not os.path.isfile(path):
            logger.info("Skipping %s (not found)", path)
            continue
        df = utils.read_games_csv(path)
        if df.empty:
            continue
        if "season" not in df.columns:
            df["season"] = season
        n = games_to_db(df, db_path)
        summary["games"] += n
        logger.info("Migrated %d rows from %s", n, path)

    # 2. predictions_latest.csv
    pred_path = os.path.join(config.CHECKPOINTS_DIR, "predictions_latest.csv")
    if os.path.isfile(pred_path):
        try:
            pred_df = pd.read_csv(pred_path)
            if not pred_df.empty:
                n = predictions_to_db(pred_df, cycle_id="migrated", db_path=db_path)
                summary["predictions"] = n
                logger.info("Migrated %d predictions from %s", n, pred_path)
        except Exception as e:
            logger.warning("Failed to migrate predictions: %s", e)

    # 3. cumulative_stats.json
    stats_path = os.path.join(config.CHECKPOINTS_DIR, "cumulative_stats.json")
    if os.path.isfile(stats_path):
        try:
            with open(stats_path) as f:
                stats = json.load(f)
            correct = int(stats.get("total_correct", 0))
            total = int(stats.get("total_predictions", 0))
            # Write absolute values directly (not incremental)
            now = datetime.utcnow().isoformat()
            sql = """INSERT INTO cumulative_stats (key, value_int, updated_at)
                     VALUES (?, ?, ?)
                     ON CONFLICT(key) DO UPDATE SET value_int=excluded.value_int,
                                                    updated_at=excluded.updated_at"""
            with _connect(db_path) as conn:
                conn.execute(sql, ("total_correct", correct, now))
                conn.execute(sql, ("total_predictions", total, now))
            summary["cumulative_stats"] = 2
            logger.info("Migrated cumulative_stats: %d/%d", correct, total)
        except Exception as e:
            logger.warning("Failed to migrate cumulative_stats: %s", e)

    # 4. elo_snapshot_latest.json
    elo_path = os.path.join(config.TRAINING_RESULT_DIR, "elo_snapshot_latest.json")
    if os.path.isfile(elo_path):
        try:
            with open(elo_path) as f:
                elo_data = json.load(f)
            # elo_data can be a list or dict of {team_abbr: {"rank": .., "elo": ..}}
            elo_list = []
            if isinstance(elo_data, list):
                elo_list = elo_data
            elif isinstance(elo_data, dict):
                for abbr, v in elo_data.items():
                    elo_list.append({"team": abbr, "elo": v.get("elo"), "rank": v.get("rank")})
            if elo_list:
                n = elo_snapshot_to_db(elo_list, db_path=db_path)
                summary["elo_ratings"] = n
                logger.info("Migrated %d ELO entries", n)
        except Exception as e:
            logger.warning("Failed to migrate elo_snapshot: %s", e)

    logger.info("Migration complete: %s", summary)
    return summary
