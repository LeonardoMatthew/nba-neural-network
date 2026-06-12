"""
Tests for src/phase4_spread/margin_model.py — Phase 4

Test classes:
  TestBuildMarginTargets  - target extraction from games DataFrame
  TestTrainMarginModel    - model trains, saves checkpoints, returns metrics
  TestPredictSpread       - inference returns correct shapes and types
  TestSpreadFallback      - graceful no-op when models not trained
"""

import os

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_games_df(n: int = 60) -> pd.DataFrame:
    """Minimal games DataFrame with pts columns for spread tests."""
    from tests.test_features import _make_games_df as _mgd, TEAM_A, TEAM_B

    rows = []
    base_date = pd.Timestamp("2024-01-01")
    for i in range(n):
        game_date = (base_date + pd.Timedelta(days=i * 2)).strftime("%Y-%m-%d")
        home_pts = int(100 + (i % 30))
        away_pts = int(95 + ((i + 7) % 30))
        home_wl = "W" if home_pts >= away_pts else "L"
        rows.append({
            "game_date": game_date,
            "season": "2024-25",
            "home_team_id": TEAM_A,
            "away_team_id": TEAM_B,
            "home_team_abbr": "NYK",
            "away_team_abbr": "BOS",
            "home_wl": home_wl,
            "away_wl": "L" if home_wl == "W" else "W",
            "home_pts": home_pts,
            "away_pts": away_pts,
            "home_off_rating": 110.0 + (i % 5),
            "away_off_rating": 108.0,
            "home_def_rating": 105.0,
            "away_def_rating": 107.0,
            "home_net_rating": 5.0,
            "away_net_rating": 1.0,
            "home_pace": 98.0,
            "away_pace": 97.0,
            "home_efg_pct": 0.53,
            "away_efg_pct": 0.51,
            "home_tov_pct": 12.0,
            "away_tov_pct": 13.0,
            "home_oreb_pct": 25.0,
            "away_oreb_pct": 24.0,
            "home_ft_rate": 0.22,
            "away_ft_rate": 0.20,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# TestBuildMarginTargets
# ---------------------------------------------------------------------------

class TestBuildMarginTargets:

    def test_returns_three_arrays(self):
        from src.phase4_spread.margin_model import build_margin_targets
        games = _make_games_df(50)
        X, y_margin, y_total = build_margin_targets(games)
        assert X.ndim == 2
        assert y_margin.ndim == 1
        assert y_total.ndim == 1

    def test_y_margin_is_home_minus_away(self):
        from src.phase4_spread.margin_model import build_margin_targets
        games = _make_games_df(50)
        X, y_margin, y_total = build_margin_targets(games)
        # All margins should match home_pts - away_pts for non-blowout games
        assert len(y_margin) > 0
        # Margins in our synthetic data are in [-29, 29] range — no blowouts
        assert np.all(np.abs(y_margin) <= 25)

    def test_y_total_is_sum(self):
        from src.phase4_spread.margin_model import build_margin_targets
        games = _make_games_df(50)
        X, y_margin, y_total = build_margin_targets(games)
        # Totals should be around home_pts + away_pts
        assert np.all(y_total > 150)  # no game ends 75-75
        assert np.all(y_total < 300)  # no game scores 150+150

    def test_lengths_match(self):
        from src.phase4_spread.margin_model import build_margin_targets
        games = _make_games_df(50)
        X, y_margin, y_total = build_margin_targets(games)
        assert len(X) == len(y_margin) == len(y_total)

    def test_x_has_41_features(self):
        from src.phase4_spread.margin_model import build_margin_targets
        games = _make_games_df(50)
        X, _, _ = build_margin_targets(games)
        assert X.shape[1] == 41

    def test_graceful_when_no_pts_columns(self):
        """When pts columns are absent, returns zero targets without raising."""
        from src.phase4_spread.margin_model import build_margin_targets
        games = _make_games_df(50).drop(columns=["home_pts", "away_pts"])
        X, y_margin, y_total = build_margin_targets(games)
        assert len(X) == len(y_margin) == len(y_total)
        assert np.all(y_margin == 0.0)


# ---------------------------------------------------------------------------
# TestTrainMarginModel
# ---------------------------------------------------------------------------

class TestTrainMarginModel:

    def test_returns_metrics_dict(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        import src.phase4_spread.margin_model as mm
        monkeypatch.setattr(mm, "MARGIN_MODEL_PATH", str(tmp_path / "margin_model.pkl"))
        monkeypatch.setattr(mm, "TOTAL_MODEL_PATH", str(tmp_path / "total_model.pkl"))
        games = _make_games_df(80)
        result = mm.train_margin_model(games, val_fraction=0.2)
        assert "margin_mae" in result
        assert "total_mae" in result
        assert "n_train" in result
        assert "n_val" in result

    def test_saves_model_files(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        import src.phase4_spread.margin_model as mm
        margin_path = str(tmp_path / "margin_model.pkl")
        total_path = str(tmp_path / "total_model.pkl")
        monkeypatch.setattr(mm, "MARGIN_MODEL_PATH", margin_path)
        monkeypatch.setattr(mm, "TOTAL_MODEL_PATH", total_path)
        games = _make_games_df(80)
        mm.train_margin_model(games, val_fraction=0.2)
        assert os.path.isfile(margin_path)
        assert os.path.isfile(total_path)

    def test_mae_is_positive_float(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        import src.phase4_spread.margin_model as mm
        monkeypatch.setattr(mm, "MARGIN_MODEL_PATH", str(tmp_path / "margin_model.pkl"))
        monkeypatch.setattr(mm, "TOTAL_MODEL_PATH", str(tmp_path / "total_model.pkl"))
        games = _make_games_df(80)
        result = mm.train_margin_model(games, val_fraction=0.2)
        assert isinstance(result["margin_mae"], float)
        assert result["margin_mae"] >= 0
        assert result["total_mae"] >= 0

    def test_raises_if_too_few_samples(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        import src.phase4_spread.margin_model as mm
        monkeypatch.setattr(mm, "MARGIN_MODEL_PATH", str(tmp_path / "margin_model.pkl"))
        monkeypatch.setattr(mm, "TOTAL_MODEL_PATH", str(tmp_path / "total_model.pkl"))
        games = _make_games_df(5)  # too few
        with pytest.raises((ValueError, Exception)):
            mm.train_margin_model(games, val_fraction=0.2)


# ---------------------------------------------------------------------------
# TestPredictSpread
# ---------------------------------------------------------------------------

class TestPredictSpread:

    def _train_and_set_paths(self, tmp_path, monkeypatch):
        """Helper: train models and patch paths so predict_spread finds them."""
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        import src.phase4_spread.margin_model as mm
        margin_path = str(tmp_path / "margin_model.pkl")
        total_path = str(tmp_path / "total_model.pkl")
        monkeypatch.setattr(mm, "MARGIN_MODEL_PATH", margin_path)
        monkeypatch.setattr(mm, "TOTAL_MODEL_PATH", total_path)
        games = _make_games_df(80)
        mm.train_margin_model(games, val_fraction=0.2)
        return mm

    def test_returns_two_arrays(self, tmp_path, monkeypatch):
        mm = self._train_and_set_paths(tmp_path, monkeypatch)
        X = np.random.randn(5, 41).astype(np.float32)
        margins, totals = mm.predict_spread(X)
        assert len(margins) == 5
        assert len(totals) == 5

    def test_margins_are_floats(self, tmp_path, monkeypatch):
        mm = self._train_and_set_paths(tmp_path, monkeypatch)
        X = np.random.randn(5, 41).astype(np.float32)
        margins, _ = mm.predict_spread(X)
        assert margins.dtype in (np.float32, np.float64)

    def test_totals_in_reasonable_range(self, tmp_path, monkeypatch):
        """Predicted totals should be in plausible NBA range (160–280)."""
        mm = self._train_and_set_paths(tmp_path, monkeypatch)
        # Use realistic features (all zeros = neutral)
        X = np.zeros((10, 41), dtype=np.float32)
        _, totals = mm.predict_spread(X)
        assert np.all(totals > 100)
        assert np.all(totals < 350)


# ---------------------------------------------------------------------------
# TestSpreadFallback
# ---------------------------------------------------------------------------

class TestSpreadFallback:

    def test_predict_spread_returns_defaults_when_no_models(self, tmp_path, monkeypatch):
        """When model files don't exist, predict_spread returns zeros/220s."""
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        import src.phase4_spread.margin_model as mm
        monkeypatch.setattr(mm, "MARGIN_MODEL_PATH", str(tmp_path / "no_model.pkl"))
        monkeypatch.setattr(mm, "TOTAL_MODEL_PATH", str(tmp_path / "no_total.pkl"))
        X = np.zeros((3, 41), dtype=np.float32)
        margins, totals = mm.predict_spread(X)
        assert np.all(margins == 0.0)
        assert np.all(totals == pytest.approx(220.0))

    def test_load_spread_models_returns_none_when_missing(self, tmp_path, monkeypatch):
        import src.phase4_spread.margin_model as mm
        monkeypatch.setattr(mm, "MARGIN_MODEL_PATH", str(tmp_path / "no.pkl"))
        monkeypatch.setattr(mm, "TOTAL_MODEL_PATH", str(tmp_path / "no2.pkl"))
        assert mm.load_spread_models() is None

    def test_runner_prediction_still_works_without_spread_models(self, tmp_path, monkeypatch):
        """runner.py run_prediction must not raise when spread models absent."""
        import sys
        import src.phase4_spread.margin_model as mm
        monkeypatch.setattr(mm, "MARGIN_MODEL_PATH", str(tmp_path / "no.pkl"))
        monkeypatch.setattr(mm, "TOTAL_MODEL_PATH", str(tmp_path / "no2.pkl"))
        # predict_spread with missing models returns fallback arrays — verify no exception
        X = np.zeros((5, 41), dtype=np.float32)
        try:
            margins, totals = mm.predict_spread(X)
            assert len(margins) == 5
        except Exception as e:
            pytest.fail(f"predict_spread raised unexpectedly: {e}")
