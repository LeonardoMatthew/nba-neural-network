"""
Tests for src/phase1_build/odds.py — Step 2.4

Test classes:
  TestLoadOddsData     - returns None when no CSV; loads correctly when present
  TestDevig            - American moneyline to devigged implied probability
  TestGetOddsFeatures  - spread, movement, implied prob; fallbacks for missing data
  TestGracefulFallback - neutral defaults when no odds CSV; still 41-column output
"""

import os

import numpy as np
import pandas as pd
import pytest

from src.phase1_build.odds import (
    DEFAULT_IMPLIED_PROB,
    DEFAULT_LINE_MOVEMENT,
    DEFAULT_SPREAD,
    _devig_implied_prob,
    get_odds_features,
    load_odds_data,
)

GAME_1 = "0022400001"
GAME_2 = "0022400002"
TEAM_H = 1610612738
TEAM_A = 1610612739


def _make_odds_df(rows: list[dict]) -> pd.DataFrame:
    defaults = {
        "game_id": GAME_1,
        "game_date": "2024-01-01",
        "home_team_id": TEAM_H,
        "away_team_id": TEAM_A,
        "opening_spread": -5.0,
        "closing_spread": -5.5,
        "home_ml": -220,
        "away_ml": 180,
    }
    return pd.DataFrame([{**defaults, **r} for r in rows])


def _write_odds_csv(tmp_path, season: str, rows: list[dict]) -> str:
    from src import config
    path = os.path.join(str(tmp_path), f"odds_{season}.csv")
    _make_odds_df(rows).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# TestLoadOddsData
# ---------------------------------------------------------------------------

class TestLoadOddsData:

    def test_returns_none_when_no_files(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        result = load_odds_data(["2024-25"])
        assert result is None

    def test_loads_csv_when_present(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        _write_odds_csv(tmp_path, "2024-25", [{"game_id": GAME_1}])
        result = load_odds_data(["2024-25"])
        assert result is not None
        assert len(result) == 1

    def test_merges_multiple_seasons(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        _write_odds_csv(tmp_path, "2023-24", [{"game_id": GAME_1}])
        _write_odds_csv(tmp_path, "2024-25", [{"game_id": GAME_2}])
        result = load_odds_data(["2023-24", "2024-25"])
        assert result is not None
        assert len(result) == 2

    def test_skips_missing_season_silently(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        _write_odds_csv(tmp_path, "2023-24", [{"game_id": GAME_1}])
        result = load_odds_data(["2023-24", "2024-25"])
        assert result is not None
        assert len(result) == 1


# ---------------------------------------------------------------------------
# TestDevig
# ---------------------------------------------------------------------------

class TestDevig:

    def test_pick_em_is_fifty_fifty(self):
        """±100 / ±100 moneylines → 50/50 after devig."""
        prob = _devig_implied_prob(-110, -110)
        assert prob == pytest.approx(0.5, abs=0.01)

    def test_heavy_home_favorite(self):
        """Large negative home ML → implied prob > 0.5."""
        prob = _devig_implied_prob(-400, 300)
        assert prob > 0.7

    def test_heavy_away_favorite(self):
        """Large positive home ML (underdog) → implied prob < 0.5."""
        prob = _devig_implied_prob(300, -400)
        assert prob < 0.3

    def test_devigged_sums_to_one_conceptually(self):
        """Home + away raw probs sum to >1 (vig); devigged home < raw home prob."""
        raw_home = 220 / (220 + 100)   # -220 home favorite raw prob
        devigged = _devig_implied_prob(-220, 180)
        assert devigged < raw_home  # devig reduces the vig

    def test_zero_ml_returns_default(self):
        """Zero moneyline (missing data) → DEFAULT_IMPLIED_PROB (0.5)."""
        assert _devig_implied_prob(0, 0) == DEFAULT_IMPLIED_PROB

    def test_invalid_input_returns_default(self):
        """Non-numeric inputs are handled gracefully."""
        assert _devig_implied_prob(float("nan"), float("nan")) == DEFAULT_IMPLIED_PROB


# ---------------------------------------------------------------------------
# TestGetOddsFeatures
# ---------------------------------------------------------------------------

class TestGetOddsFeatures:

    def test_returns_neutral_when_odds_none(self):
        result = get_odds_features(GAME_1, None)
        assert result == (DEFAULT_SPREAD, DEFAULT_LINE_MOVEMENT, DEFAULT_IMPLIED_PROB)

    def test_returns_neutral_when_game_id_none(self):
        odds = _make_odds_df([{"game_id": GAME_1}])
        result = get_odds_features(None, odds)
        assert result == (DEFAULT_SPREAD, DEFAULT_LINE_MOVEMENT, DEFAULT_IMPLIED_PROB)

    def test_returns_neutral_when_game_not_in_odds(self):
        odds = _make_odds_df([{"game_id": GAME_1}])
        result = get_odds_features("nonexistent", odds)
        assert result == (DEFAULT_SPREAD, DEFAULT_LINE_MOVEMENT, DEFAULT_IMPLIED_PROB)

    def test_closing_spread_returned(self):
        odds = _make_odds_df([{"game_id": GAME_1, "closing_spread": -5.5}])
        closing, _, _ = get_odds_features(GAME_1, odds)
        assert closing == pytest.approx(-5.5)

    def test_line_movement_computed(self):
        """line_movement = closing_spread - opening_spread."""
        odds = _make_odds_df([{
            "game_id": GAME_1, "opening_spread": -4.0, "closing_spread": -6.0
        }])
        _, movement, _ = get_odds_features(GAME_1, odds)
        assert movement == pytest.approx(-2.0)  # line moved against home (more home bets)

    def test_line_movement_zero_when_no_movement(self):
        odds = _make_odds_df([{
            "game_id": GAME_1, "opening_spread": -5.0, "closing_spread": -5.0
        }])
        _, movement, _ = get_odds_features(GAME_1, odds)
        assert movement == pytest.approx(0.0)

    def test_implied_prob_from_moneyline(self):
        """Reasonable implied prob from standard -110/-110 line."""
        odds = _make_odds_df([{"game_id": GAME_1, "home_ml": -110, "away_ml": -110}])
        _, _, prob = get_odds_features(GAME_1, odds)
        assert prob == pytest.approx(0.5, abs=0.02)

    def test_implied_prob_default_when_ml_missing(self):
        odds = _make_odds_df([{"game_id": GAME_1, "home_ml": None, "away_ml": None}])
        _, _, prob = get_odds_features(GAME_1, odds)
        assert prob == DEFAULT_IMPLIED_PROB

    def test_returns_3_tuple_of_floats(self):
        result = get_odds_features(None, None)
        assert len(result) == 3
        for v in result:
            assert isinstance(v, float)


# ---------------------------------------------------------------------------
# TestGracefulFallback
# ---------------------------------------------------------------------------

class TestGracefulFallback:

    def _simple_games(self):
        from tests.test_features import _make_games_df as _mgd, TEAM_A as TA, TEAM_B as TB
        return _mgd([
            {"game_date": "2024-01-01", "home_team_id": TA, "away_team_id": TB},
            {"game_date": "2024-01-04", "home_team_id": TB, "away_team_id": TA},
        ])

    def test_training_still_41_without_odds(self):
        """When no odds CSV, training still outputs 41 features."""
        from src.phase1_build.features import build_features_for_training
        games = self._simple_games()
        X, y = build_features_for_training(games)
        assert X.shape[1] == 41

    def test_inference_still_41_without_odds(self):
        """When no odds CSV, inference still outputs 41 features."""
        from src.phase1_build.features import build_features_for_inference
        from tests.test_features import TEAM_A as TA, TEAM_B as TB
        games = self._simple_games()
        upcoming = [{"game_date": "2024-01-07", "home_team_id": TA, "away_team_id": TB}]
        X = build_features_for_inference(upcoming, games)
        assert X.shape[1] == 41

    def test_odds_cols_neutral_without_csv(self):
        """Odds columns: spread=0.0, movement=0.0, prob=0.5 when no CSV."""
        from src.phase1_build.features import build_features_for_training
        from src import config
        games = self._simple_games()
        X, _ = build_features_for_training(games)
        # Columns 38, 39, 40 = home_spread_closing, line_movement, home_ml_implied_prob
        assert np.all(X[:, 38] == 0.0), "home_spread_closing should be 0.0"
        assert np.all(X[:, 39] == 0.0), "line_movement should be 0.0"
        assert np.all(X[:, 40] == 0.5), "home_ml_implied_prob should be 0.5"
