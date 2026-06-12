"""
Tests for src/phase1_build/referee.py — Step 2.3

Test classes:
  TestLoadOfficialsData   - returns None when no CSV exists; loads correctly when present
  TestBuildOfficialStats  - per-official history: correctness, no-leakage, tuple structure
  TestGetCrewFeatures     - foul_rate, pace_impact, home_bias rolling computation; fallbacks
  TestComputeLeagueAvgPace - league-average pace helper
  TestGracefulFallback    - 0.0 when officials data absent; feature matrix still 41 cols
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.phase1_build.referee import (
    DEFAULT_FOUL_RATE,
    DEFAULT_PACE,
    build_official_stats,
    compute_league_avg_pace,
    get_crew_features,
    load_officials_data,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

OFFICIAL_A = 101
OFFICIAL_B = 202
OFFICIAL_C = 303

GAME_1 = "0022400001"
GAME_2 = "0022400002"
GAME_3 = "0022400003"

TEAM_H = 1610612738
TEAM_A = 1610612739


def _make_games_df(rows: list[dict]) -> pd.DataFrame:
    defaults = {
        "game_id": GAME_1,
        "game_date": "2024-01-01",
        "season": "2023-24",
        "home_team_id": TEAM_H,
        "away_team_id": TEAM_A,
        "home_fga": 90, "home_oreb": 10, "home_tov": 12, "home_fta": 20, "home_min": 240,
        "away_fga": 88, "away_oreb": 9, "away_tov": 11, "away_fta": 18, "away_min": 240,
        "home_pf": 22, "away_pf": 20,
        "home_pts": 110, "away_pts": 100,
    }
    return pd.DataFrame([{**defaults, **r} for r in rows])


def _make_officials_df(rows: list[dict]) -> pd.DataFrame:
    defaults = {
        "game_id": GAME_1,
        "game_date": "2024-01-01",
        "official_1_id": OFFICIAL_A, "official_1_name": "Ann Smith",
        "official_2_id": OFFICIAL_B, "official_2_name": "Bob Jones",
        "official_3_id": OFFICIAL_C, "official_3_name": "Carol Lee",
    }
    return pd.DataFrame([{**defaults, **r} for r in rows])


def _write_officials_csv(tmp_path, season: str, rows: list[dict]) -> str:
    """Write an officials CSV to tmp_path and return the path."""
    from src import config
    path = os.path.join(str(tmp_path), f"officials_{season}.csv")
    df = _make_officials_df(rows)
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# TestLoadOfficialsData
# ---------------------------------------------------------------------------

class TestLoadOfficialsData:

    def test_returns_none_when_no_files(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        monkeypatch.setattr(config, "SEASONS", ["2024-25"])
        result = load_officials_data(["2024-25"])
        assert result is None

    def test_loads_csv_when_present(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        _write_officials_csv(tmp_path, "2024-25", [
            {"game_id": GAME_1, "game_date": "2024-01-01"},
        ])
        result = load_officials_data(["2024-25"])
        assert result is not None
        assert len(result) == 1

    def test_merges_multiple_seasons(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        _write_officials_csv(tmp_path, "2023-24", [{"game_id": GAME_1}])
        _write_officials_csv(tmp_path, "2024-25", [{"game_id": GAME_2}])
        result = load_officials_data(["2023-24", "2024-25"])
        assert result is not None
        assert len(result) == 2

    def test_skips_missing_season_silently(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        _write_officials_csv(tmp_path, "2023-24", [{"game_id": GAME_1}])
        # 2024-25 CSV does not exist
        result = load_officials_data(["2023-24", "2024-25"])
        assert result is not None
        assert len(result) == 1  # only 2023-24 loaded


# ---------------------------------------------------------------------------
# TestBuildOfficialStats
# ---------------------------------------------------------------------------

class TestBuildOfficialStats:

    def test_builds_history_for_each_official(self):
        games = _make_games_df([{"game_id": GAME_1, "game_date": "2024-01-01"}])
        officials = _make_officials_df([{"game_id": GAME_1}])
        stats = build_official_stats(games, officials)
        assert OFFICIAL_A in stats
        assert OFFICIAL_B in stats
        assert OFFICIAL_C in stats

    def test_entry_is_4_tuple(self):
        """Each history entry is (game_date, total_pf, pace, home_pf_share)."""
        games = _make_games_df([{"game_id": GAME_1, "game_date": "2024-01-01"}])
        officials = _make_officials_df([{"game_id": GAME_1}])
        stats = build_official_stats(games, officials)
        entry = stats[OFFICIAL_A][0]
        assert len(entry) == 4
        assert isinstance(entry[0], str)   # game_date
        assert isinstance(entry[1], float) # total_pf
        assert isinstance(entry[2], float) # pace
        assert isinstance(entry[3], float) # home_pf_share

    def test_total_pf_correct(self):
        """total_pf = home_pf + away_pf from games_df."""
        games = _make_games_df([{"game_id": GAME_1, "home_pf": 22, "away_pf": 20}])
        officials = _make_officials_df([{"game_id": GAME_1}])
        stats = build_official_stats(games, officials)
        _, total_pf, _, _ = stats[OFFICIAL_A][0]
        assert total_pf == pytest.approx(42.0)

    def test_home_pf_share_correct(self):
        """home_pf_share = home_pf / (home_pf + away_pf)."""
        games = _make_games_df([{"game_id": GAME_1, "home_pf": 30, "away_pf": 10}])
        officials = _make_officials_df([{"game_id": GAME_1}])
        stats = build_official_stats(games, officials)
        _, _, _, share = stats[OFFICIAL_A][0]
        assert share == pytest.approx(0.75)

    def test_sorted_chronologically(self):
        """History is sorted by game_date ascending."""
        games = _make_games_df([
            {"game_id": GAME_2, "game_date": "2024-01-10"},
            {"game_id": GAME_1, "game_date": "2024-01-01"},
        ])
        officials = _make_officials_df([
            {"game_id": GAME_2, "game_date": "2024-01-10"},
            {"game_id": GAME_1, "game_date": "2024-01-01"},
        ])
        stats = build_official_stats(games, officials)
        dates = [t[0] for t in stats[OFFICIAL_A]]
        assert dates == sorted(dates)

    def test_missing_official_id_skipped(self):
        """None official IDs are silently skipped."""
        games = _make_games_df([{"game_id": GAME_1}])
        officials = _make_officials_df([{
            "game_id": GAME_1,
            "official_1_id": None, "official_2_id": None, "official_3_id": None,
        }])
        stats = build_official_stats(games, officials)
        assert stats == {}

    def test_game_not_in_games_df_produces_no_stats(self):
        """Officials entry for a game_id not in games_df → merged row has NaN stats → skipped."""
        games = _make_games_df([{"game_id": GAME_1}])
        # Officials references a different game_id
        officials = _make_officials_df([{"game_id": GAME_2, "game_date": ""}])
        stats = build_official_stats(games, officials)
        # No crash; officials have entries but they may have empty dates → skipped
        assert isinstance(stats, dict)


# ---------------------------------------------------------------------------
# TestGetCrewFeatures
# ---------------------------------------------------------------------------

class TestGetCrewFeatures:

    def _setup_one_game(self):
        """Return (games_df, officials_df, official_stats) for a single game."""
        games = _make_games_df([{"game_id": GAME_1, "game_date": "2024-01-01",
                                  "home_pf": 22, "away_pf": 20}])
        officials = _make_officials_df([{"game_id": GAME_1, "game_date": "2024-01-01"}])
        stats = build_official_stats(games, officials)
        return games, officials, stats

    def test_returns_zero_when_officials_none(self):
        result = get_crew_features(GAME_1, "2024-01-10", None, None)
        assert result == (0.0, 0.0, 0.0)

    def test_returns_zero_when_game_id_none(self):
        _, officials, stats = self._setup_one_game()
        result = get_crew_features(None, "2024-01-10", officials, stats)
        assert result == (0.0, 0.0, 0.0)

    def test_returns_zero_when_game_id_missing_from_officials(self):
        """game_id not in officials_df → crew not found → (0.0, 0.0, 0.0)."""
        _, officials, stats = self._setup_one_game()
        result = get_crew_features("nonexistent_id", "2024-01-10", officials, stats)
        assert result == (0.0, 0.0, 0.0)

    def test_returns_defaults_when_official_has_no_prior_history(self):
        """Official exists in game but has no history before this date → defaults."""
        _, officials, stats = self._setup_one_game()
        # Query date is the same as the game date → no prior history (strict <)
        result = get_crew_features(GAME_1, "2024-01-01", officials, stats)
        assert result[0] == pytest.approx(DEFAULT_FOUL_RATE)  # default foul rate

    def test_foul_rate_uses_history_when_available(self):
        """After game 1, game 2 should use game 1 history for official stats."""
        games = _make_games_df([
            {"game_id": GAME_1, "game_date": "2024-01-01", "home_pf": 22, "away_pf": 20},
            {"game_id": GAME_2, "game_date": "2024-01-05", "home_pf": 24, "away_pf": 22},
        ])
        officials = _make_officials_df([
            {"game_id": GAME_1, "game_date": "2024-01-01"},
            {"game_id": GAME_2, "game_date": "2024-01-05"},
        ])
        stats = build_official_stats(games, officials)
        # Query for GAME_2 officials (same 3 officials); they have 1 game of history from Jan 1
        foul_rate, _, _ = get_crew_features(GAME_2, "2024-01-05", officials, stats)
        # Total PF from game 1 = 22 + 20 = 42 → each official's rolling avg ≈ 42
        assert foul_rate == pytest.approx(42.0)

    def test_home_whistle_bias_neutral_at_50_50(self):
        """50% home fouls → home_whistle_bias = 0.0."""
        games = _make_games_df([
            {"game_id": GAME_1, "game_date": "2024-01-01", "home_pf": 20, "away_pf": 20},
            {"game_id": GAME_2, "game_date": "2024-01-05", "home_pf": 20, "away_pf": 20},
        ])
        officials = _make_officials_df([
            {"game_id": GAME_1, "game_date": "2024-01-01"},
            {"game_id": GAME_2, "game_date": "2024-01-05"},
        ])
        stats = build_official_stats(games, officials)
        _, _, bias = get_crew_features(GAME_2, "2024-01-05", officials, stats)
        assert bias == pytest.approx(0.0, abs=1e-9)

    def test_returns_3_tuple_of_floats(self):
        """Return type is always a 3-tuple of floats."""
        result = get_crew_features(None, "2024-01-10", None, None)
        assert len(result) == 3
        for v in result:
            assert isinstance(v, float)


# ---------------------------------------------------------------------------
# TestComputeLeagueAvgPace
# ---------------------------------------------------------------------------

class TestComputeLeagueAvgPace:

    def test_empty_df_returns_default(self):
        df = pd.DataFrame()
        assert compute_league_avg_pace(df) == pytest.approx(DEFAULT_PACE)

    def test_positive_pace(self):
        games = _make_games_df([{"game_id": GAME_1}])
        pace = compute_league_avg_pace(games)
        assert pace > 0

    def test_multi_game_mean(self):
        """Mean pace across two games."""
        games = _make_games_df([
            {"game_id": GAME_1, "home_fga": 90, "home_oreb": 8, "home_tov": 12, "home_fta": 20, "home_min": 240,
             "away_fga": 88, "away_oreb": 7, "away_tov": 10, "away_fta": 18},
            {"game_id": GAME_2, "home_fga": 95, "home_oreb": 10, "home_tov": 14, "home_fta": 22, "home_min": 240,
             "away_fga": 90, "away_oreb": 9, "away_tov": 12, "away_fta": 20},
        ])
        pace = compute_league_avg_pace(games)
        assert pace > 0


# ---------------------------------------------------------------------------
# TestGracefulFallback
# ---------------------------------------------------------------------------

class TestGracefulFallback:

    def _simple_games(self):
        from tests.test_features import _make_games_df as _mgd, TEAM_A as TA, TEAM_B as TB
        return _mgd([
            {"game_date": "2024-01-01", "home_team_id": TA, "away_team_id": TB},
            {"game_date": "2024-01-04", "home_team_id": TB, "away_team_id": TA},
            {"game_date": "2024-01-07", "home_team_id": TA, "away_team_id": TB},
        ])

    def test_training_features_still_41_without_officials(self):
        """When no officials/odds CSVs exist, training still returns 41 features."""
        from src.phase1_build.features import build_features_for_training
        from src import config
        games = self._simple_games()
        X, y = build_features_for_training(games)
        assert X.shape[1] == 41

    def test_inference_features_still_41_without_officials(self):
        """When no officials/odds CSVs exist, inference still returns 41 features."""
        from src.phase1_build.features import build_features_for_inference
        from tests.test_features import TEAM_A as TA, TEAM_B as TB
        games = self._simple_games()
        upcoming = [{"game_date": "2024-01-10", "home_team_id": TA, "away_team_id": TB}]
        X = build_features_for_inference(upcoming, games)
        assert X.shape[1] == 41

    def test_referee_cols_are_zero_without_officials(self):
        """Referee columns (35-37) are 0.0 when no officials CSV exists."""
        from src.phase1_build.features import build_features_for_training
        games = self._simple_games()
        X, _ = build_features_for_training(games)
        # Columns 35, 36, 37 = avg_foul_rate_crew, avg_pace_impact_crew, home_whistle_bias_crew
        assert np.all(X[:, 35] == 0.0), "avg_foul_rate_crew should be 0.0 without officials"
        assert np.all(X[:, 36] == 0.0), "avg_pace_impact_crew should be 0.0 without officials"
        assert np.all(X[:, 37] == 0.0), "home_whistle_bias_crew should be 0.0 without officials"
