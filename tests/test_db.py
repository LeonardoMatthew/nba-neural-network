"""
Tests for src/db.py — SQLite database layer.

Coverage:
  TestSchema          - init_db creates all expected tables
  TestGamesRoundTrip  - write games → read back, verify identical shape/values
  TestGamesFilter     - season filter and before_date filter
  TestPredictions     - predictions round-trip and latest-cycle query
  TestEvaluationResults - evaluation insertion and retrieval
  TestCumulativeStats - increment and absolute read-back
  TestEloSnapshot     - save/load snapshot, multi-snapshot latest selection
  TestFeatureCache    - cache miss returns None; cache hit returns vector
  TestMigrationHelpers - _season_from_path extracts season correctly
  TestUtilsRouting    - USE_SQLITE flag routes read_games_csv through DB
"""

import json
import os
import tempfile

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers — isolated temp DB so tests never touch the real nba_model.db
# ---------------------------------------------------------------------------

@pytest.fixture()
def tmp_db(tmp_path):
    """Return a path to a fresh temp SQLite file."""
    return str(tmp_path / "test_nba.db")


def _make_games_df(n: int = 4, season: str = "2023-24") -> pd.DataFrame:
    """Return a minimal games DataFrame with the columns db.games_to_db expects."""
    rows = []
    for i in range(n):
        rows.append({
            "game_id": f"00{i:06d}",
            "game_date": f"2024-01-{i+1:02d}",
            "season": season,
            "game_type": "Regular Season",
            "home_team_id": 1610612737 + i,
            "away_team_id": 1610612738 + i,
            "home_team_abbr": "ATL",
            "away_team_abbr": "BOS",
            "home_team_name": "Atlanta Hawks",
            "away_team_name": "Boston Celtics",
            "home_wl": "W" if i % 2 == 0 else "L",
            "home_pts": 110.0 + i,
            "away_pts": 105.0 + i,
            "home_fgm": 40.0,
            "home_fga": 85.0,
            "home_fg_pct": 0.471,
            "home_fg3m": 12.0,
            "home_fg3a": 30.0,
            "home_fg3_pct": 0.400,
            "home_ftm": 18.0,
            "home_fta": 22.0,
            "home_ft_pct": 0.818,
            "home_oreb": 8.0,
            "home_dreb": 35.0,
            "home_reb": 43.0,
            "home_ast": 25.0,
            "home_stl": 8.0,
            "home_blk": 5.0,
            "home_tov": 13.0,
            "home_pf": 20.0,
            "home_plus_minus": 5.0,
            "away_wl": "L" if i % 2 == 0 else "W",
            "away_pts": 105.0 + i,
            "away_fgm": 38.0,
            "away_fga": 82.0,
            "away_fg_pct": 0.463,
            "away_fg3m": 10.0,
            "away_fg3a": 28.0,
            "away_fg3_pct": 0.357,
            "away_ftm": 19.0,
            "away_fta": 24.0,
            "away_ft_pct": 0.792,
            "away_oreb": 7.0,
            "away_dreb": 33.0,
            "away_reb": 40.0,
            "away_ast": 22.0,
            "away_stl": 7.0,
            "away_blk": 4.0,
            "away_tov": 15.0,
            "away_pf": 22.0,
            "away_plus_minus": -5.0,
            "home_min": 240.0,
            "away_min": 240.0,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# TestSchema
# ---------------------------------------------------------------------------

class TestSchema:
    def test_all_tables_created(self, tmp_db):
        from src.db import init_db
        import sqlite3

        init_db(tmp_db)
        conn = sqlite3.connect(tmp_db)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        conn.close()

        expected = {"games", "predictions", "evaluation_results", "elo_ratings",
                    "cumulative_stats", "feature_cache"}
        assert expected.issubset(tables)

    def test_init_db_idempotent(self, tmp_db):
        """Calling init_db twice must not raise."""
        from src.db import init_db
        init_db(tmp_db)
        init_db(tmp_db)  # second call should not fail


# ---------------------------------------------------------------------------
# TestGamesRoundTrip
# ---------------------------------------------------------------------------

class TestGamesRoundTrip:
    def test_write_then_read_same_rows(self, tmp_db):
        from src.db import games_to_db, db_to_games

        df = _make_games_df(4)
        n = games_to_db(df, db_path=tmp_db)
        assert n == 4

        result = db_to_games(db_path=tmp_db)
        assert len(result) == 4

    def test_home_pts_preserved(self, tmp_db):
        from src.db import games_to_db, db_to_games

        df = _make_games_df(2)
        games_to_db(df, db_path=tmp_db)
        result = db_to_games(db_path=tmp_db)

        assert list(result["home_pts"]) == list(df["home_pts"].values)

    def test_game_date_format_preserved(self, tmp_db):
        from src.db import games_to_db, db_to_games

        df = _make_games_df(1)
        games_to_db(df, db_path=tmp_db)
        result = db_to_games(db_path=tmp_db)
        assert result.iloc[0]["game_date"] == "2024-01-01"

    def test_upsert_no_duplicates(self, tmp_db):
        """Inserting the same rows twice should not grow the table."""
        from src.db import games_to_db, db_to_games

        df = _make_games_df(3)
        games_to_db(df, db_path=tmp_db)
        games_to_db(df, db_path=tmp_db)  # identical rows — should upsert, not append
        result = db_to_games(db_path=tmp_db)
        assert len(result) == 3

    def test_empty_df_returns_zero(self, tmp_db):
        from src.db import games_to_db
        n = games_to_db(pd.DataFrame(), db_path=tmp_db)
        assert n == 0

    def test_empty_db_returns_empty_df(self, tmp_db):
        from src.db import db_to_games, init_db
        init_db(tmp_db)
        result = db_to_games(db_path=tmp_db)
        assert result.empty


# ---------------------------------------------------------------------------
# TestGamesFilter
# ---------------------------------------------------------------------------

class TestGamesFilter:
    def test_season_filter(self, tmp_db):
        from src.db import games_to_db, db_to_games

        df_2324 = _make_games_df(3, season="2023-24")
        df_2425 = _make_games_df(2, season="2024-25")
        # give different dates to avoid PK collision
        df_2425["game_date"] = ["2025-01-01", "2025-01-02"]
        df_2425["home_team_id"] = [1610612750, 1610612751]
        df_2425["away_team_id"] = [1610612752, 1610612753]
        games_to_db(df_2324, db_path=tmp_db)
        games_to_db(df_2425, db_path=tmp_db)

        result = db_to_games(season="2023-24", db_path=tmp_db)
        assert len(result) == 3
        assert all(result["season"] == "2023-24")

    def test_before_date_filter(self, tmp_db):
        from src.db import games_to_db, db_to_games

        df = _make_games_df(4)
        # dates are 2024-01-01 .. 2024-01-04
        games_to_db(df, db_path=tmp_db)

        result = db_to_games(before_date="2024-01-02", db_path=tmp_db)
        assert len(result) == 2
        assert all(result["game_date"] <= "2024-01-02")

    def test_season_and_date_combined(self, tmp_db):
        from src.db import games_to_db, db_to_games

        df = _make_games_df(4, season="2023-24")
        games_to_db(df, db_path=tmp_db)

        result = db_to_games(season="2023-24", before_date="2024-01-02", db_path=tmp_db)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# TestPredictions
# ---------------------------------------------------------------------------

class TestPredictions:
    def _pred_df(self, n=3, cycle="2024-01-10") -> pd.DataFrame:
        rows = [
            {"game_date": f"2024-01-{10+i}", "home": "ATL", "away": "BOS",
             "P_home_win": 0.55 + i * 0.05, "predicted_winner": "ATL", "confidence": 0.55 + i * 0.05}
            for i in range(n)
        ]
        return pd.DataFrame(rows)

    def test_predictions_inserted(self, tmp_db):
        from src.db import predictions_to_db, db_to_predictions_latest

        df = self._pred_df(3)
        n = predictions_to_db(df, cycle_id="cycle-A", db_path=tmp_db)
        assert n == 3

        result = db_to_predictions_latest(db_path=tmp_db)
        assert len(result) == 3

    def test_latest_returns_most_recent_cycle(self, tmp_db):
        from src.db import predictions_to_db, db_to_predictions_latest
        import time

        predictions_to_db(self._pred_df(2), cycle_id="cycle-A", db_path=tmp_db)
        time.sleep(0.01)  # ensure different created_at timestamps
        predictions_to_db(self._pred_df(3), cycle_id="cycle-B", db_path=tmp_db)

        result = db_to_predictions_latest(db_path=tmp_db)
        assert len(result) == 3
        assert all(result["cycle_id"] == "cycle-B")

    def test_p_home_win_stored(self, tmp_db):
        from src.db import predictions_to_db, db_to_predictions_latest

        df = self._pred_df(1)
        predictions_to_db(df, cycle_id="c", db_path=tmp_db)
        result = db_to_predictions_latest(db_path=tmp_db)
        assert abs(result.iloc[0]["P_home_win"] - 0.55) < 1e-6


# ---------------------------------------------------------------------------
# TestEvaluationResults
# ---------------------------------------------------------------------------

class TestEvaluationResults:
    def _results(self, n=3):
        return [
            {"game_date": f"2024-01-{i+1:02d}", "home": "ATL", "away": "BOS",
             "predicted_winner": "ATL", "actual_winner": "ATL" if i % 2 == 0 else "BOS",
             "correct": i % 2 == 0, "P_home_win": 0.6}
            for i in range(n)
        ]

    def test_insert_and_retrieve(self, tmp_db):
        from src.db import evaluation_to_db, db_to_evaluation_results

        results = self._results(4)
        n = evaluation_to_db(results, cycle_id="c1", db_path=tmp_db)
        assert n == 4

        df = db_to_evaluation_results(db_path=tmp_db)
        assert len(df) == 4

    def test_correct_field_stored_as_int(self, tmp_db):
        from src.db import evaluation_to_db, db_to_evaluation_results

        evaluation_to_db(self._results(2), db_path=tmp_db)
        df = db_to_evaluation_results(db_path=tmp_db)
        assert df["correct"].dtype in (int, "int64")

    def test_empty_results(self, tmp_db):
        from src.db import evaluation_to_db
        assert evaluation_to_db([], db_path=tmp_db) == 0


# ---------------------------------------------------------------------------
# TestCumulativeStats
# ---------------------------------------------------------------------------

class TestCumulativeStats:
    def test_initial_state_empty(self, tmp_db):
        from src.db import cumulative_stats_from_db, init_db
        init_db(tmp_db)
        stats = cumulative_stats_from_db(db_path=tmp_db)
        assert stats == {}

    def test_increment(self, tmp_db):
        from src.db import cumulative_stats_to_db, cumulative_stats_from_db

        cumulative_stats_to_db(7, 10, db_path=tmp_db)
        stats = cumulative_stats_from_db(db_path=tmp_db)
        assert stats["total_correct"] == 7
        assert stats["total_predictions"] == 10

    def test_multiple_increments_accumulate(self, tmp_db):
        from src.db import cumulative_stats_to_db, cumulative_stats_from_db

        cumulative_stats_to_db(7, 10, db_path=tmp_db)
        cumulative_stats_to_db(3, 5, db_path=tmp_db)
        stats = cumulative_stats_from_db(db_path=tmp_db)
        assert stats["total_correct"] == 10
        assert stats["total_predictions"] == 15


# ---------------------------------------------------------------------------
# TestEloSnapshot
# ---------------------------------------------------------------------------

class TestEloSnapshot:
    def _elo_rank(self, n=5, offset=0):
        return [
            {"rank": i + 1, "team": f"T{i+offset:02d}", "team_id": 100 + i + offset, "elo": 1500.0 + i * 10}
            for i in range(n)
        ]

    def test_save_and_load(self, tmp_db):
        from src.db import elo_snapshot_to_db, elo_snapshot_from_db

        rank = self._elo_rank(5)
        n = elo_snapshot_to_db(rank, snapshot_date="2024-01-01", db_path=tmp_db)
        assert n == 5

        result = elo_snapshot_from_db(snapshot_date="2024-01-01", db_path=tmp_db)
        assert len(result) == 5

    def test_latest_snapshot_returned(self, tmp_db):
        from src.db import elo_snapshot_to_db, elo_snapshot_from_db

        elo_snapshot_to_db(self._elo_rank(5, offset=0), snapshot_date="2024-01-01", db_path=tmp_db)
        elo_snapshot_to_db(self._elo_rank(5, offset=10), snapshot_date="2024-02-01", db_path=tmp_db)

        result = elo_snapshot_from_db(db_path=tmp_db)  # no date → latest
        assert all(r["snapshot_date"] == "2024-02-01" for r in result)

    def test_elo_value_preserved(self, tmp_db):
        from src.db import elo_snapshot_to_db, elo_snapshot_from_db

        rank = [{"rank": 1, "team": "ATL", "team_id": 1610612737, "elo": 1523.7}]
        elo_snapshot_to_db(rank, snapshot_date="2024-01-01", db_path=tmp_db)
        result = elo_snapshot_from_db(snapshot_date="2024-01-01", db_path=tmp_db)
        assert abs(result[0]["elo"] - 1523.7) < 1e-4

    def test_empty_snapshot(self, tmp_db):
        from src.db import elo_snapshot_to_db
        assert elo_snapshot_to_db([], db_path=tmp_db) == 0


# ---------------------------------------------------------------------------
# TestFeatureCache
# ---------------------------------------------------------------------------

class TestFeatureCache:
    def test_cache_miss_returns_none(self, tmp_db):
        from src.db import feature_cache_from_db, init_db
        init_db(tmp_db)
        result = feature_cache_from_db("2024-01-01", 1001, 1002, "v1", db_path=tmp_db)
        assert result is None

    def test_cache_hit_returns_vector(self, tmp_db):
        from src.db import feature_cache_to_db, feature_cache_from_db

        features = [0.1, 0.2, 0.3, -0.5, 1.2]
        feature_cache_to_db("2024-01-01", 1001, 1002, features, label=1,
                             feature_version="v1", db_path=tmp_db)
        result = feature_cache_from_db("2024-01-01", 1001, 1002, "v1", db_path=tmp_db)
        assert result == pytest.approx(features)

    def test_different_version_is_cache_miss(self, tmp_db):
        from src.db import feature_cache_to_db, feature_cache_from_db

        features = [1.0, 2.0]
        feature_cache_to_db("2024-01-01", 1001, 1002, features, label=0,
                             feature_version="v1", db_path=tmp_db)
        result = feature_cache_from_db("2024-01-01", 1001, 1002, "v2", db_path=tmp_db)
        assert result is None

    def test_upsert_overwrites_old_vector(self, tmp_db):
        from src.db import feature_cache_to_db, feature_cache_from_db

        feature_cache_to_db("2024-01-01", 1001, 1002, [1.0, 2.0], label=0,
                             feature_version="v1", db_path=tmp_db)
        feature_cache_to_db("2024-01-01", 1001, 1002, [9.9, 8.8], label=1,
                             feature_version="v1", db_path=tmp_db)
        result = feature_cache_from_db("2024-01-01", 1001, 1002, "v1", db_path=tmp_db)
        assert result == pytest.approx([9.9, 8.8])


# ---------------------------------------------------------------------------
# TestMigrationHelpers
# ---------------------------------------------------------------------------

class TestMigrationHelpers:
    def test_season_from_path_standard(self):
        from src.db import _season_from_path
        assert _season_from_path("data/raw/games_2023-24.csv") == "2023-24"

    def test_season_from_path_full(self):
        from src.db import _season_from_path
        assert _season_from_path("/Users/me/project/data/raw/games_2025-26.csv") == "2025-26"

    def test_season_from_path_no_match(self):
        from src.db import _season_from_path
        assert _season_from_path("predictions_latest.csv") is None

    def test_season_from_path_four_digit_suffix(self):
        from src.db import _season_from_path
        assert _season_from_path("games_2024-2025.csv") == "2024-2025"


# ---------------------------------------------------------------------------
# TestMigration (flat files → SQLite)
# ---------------------------------------------------------------------------

class TestMigration:
    def test_migrate_from_csv(self, tmp_db, tmp_path):
        """Migration reads a synthetic CSV and inserts rows into DB."""
        import src.db as db_mod
        from src.db import migrate_from_flat_files, db_to_all_games
        from src import config

        # Write a minimal CSV to data/raw/games_2023-24.csv via tmp override
        csv_path = tmp_path / "games_2023-24.csv"
        df = _make_games_df(3, season="2023-24")
        df.to_csv(csv_path, index=False)

        # Patch config to use our tmp dir so migrate finds the file
        original_raw = config.RAW_DIR
        original_seasons = config.SEASONS
        config.RAW_DIR = str(tmp_path)
        config.SEASONS = ["2023-24"]

        try:
            summary = migrate_from_flat_files(db_path=tmp_db)
            assert summary["games"] == 3
        finally:
            config.RAW_DIR = original_raw
            config.SEASONS = original_seasons

    def test_migrate_cumulative_stats_json(self, tmp_db, tmp_path):
        """Migration reads cumulative_stats.json and inserts into DB."""
        import src.config as config_mod
        from src.db import migrate_from_flat_files, cumulative_stats_from_db

        stats_data = {"total_correct": 150, "total_predictions": 200}
        stats_path = tmp_path / "cumulative_stats.json"
        stats_path.write_text(json.dumps(stats_data))

        original = config_mod.CHECKPOINTS_DIR
        config_mod.CHECKPOINTS_DIR = str(tmp_path)
        try:
            migrate_from_flat_files(db_path=tmp_db)
            stats = cumulative_stats_from_db(db_path=tmp_db)
            assert stats["total_correct"] == 150
            assert stats["total_predictions"] == 200
        finally:
            config_mod.CHECKPOINTS_DIR = original


# ---------------------------------------------------------------------------
# TestUtilsRouting
# ---------------------------------------------------------------------------

class TestUtilsRouting:
    """Verify that utils.USE_SQLITE=True routes read_games_csv through the DB."""

    def test_read_games_csv_uses_db_when_flag_set(self, tmp_db, monkeypatch):
        from src import utils, db as db_mod

        # Populate the DB with known data
        df_in = _make_games_df(3, season="2023-24")
        db_mod.games_to_db(df_in, db_path=tmp_db)

        # Patch DB_PATH so utils calls our temp DB
        monkeypatch.setattr(db_mod, "DB_PATH", tmp_db)
        monkeypatch.setattr(utils, "USE_SQLITE", True)

        # Path pattern "games_2023-24.csv" → season extracted in read_games_csv
        result = utils.read_games_csv("data/raw/games_2023-24.csv")
        assert len(result) == 3

    def test_read_games_csv_uses_file_when_flag_false(self, tmp_path, monkeypatch):
        from src import utils

        monkeypatch.setattr(utils, "USE_SQLITE", False)

        # File doesn't exist → empty DataFrame (legacy behaviour)
        result = utils.read_games_csv(str(tmp_path / "games_2023-24.csv"))
        assert result.empty
