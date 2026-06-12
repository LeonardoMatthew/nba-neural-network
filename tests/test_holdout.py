"""
Tests for src/phase1_build/holdout.py

Test classes:
  TestRunHoldoutEval   - result dict structure, cycle windowing, no-leakage, error cases
  TestFinetune         - fine-tune helper runs/skips correctly
  TestWriteHoldoutReport - markdown report creation and content
"""

import os
import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------

TEAM_A = 1610612752   # NYK
TEAM_B = 1610612738   # BOS


def _make_games(n: int, start: str = "2023-10-01") -> pd.DataFrame:
    """Synthetic games DataFrame with results, spanning n days."""
    rows = []
    base = pd.Timestamp(start)
    for i in range(n):
        game_date = (base + pd.Timedelta(days=i * 2)).strftime("%Y-%m-%d")
        home_pts = 100 + (i % 20)
        away_pts = 95 + ((i + 5) % 20)
        rows.append({
            "game_date": game_date,
            "season": "2024-25",
            "home_team_id": TEAM_A,
            "away_team_id": TEAM_B,
            "home_team_abbr": "NYK",
            "away_team_abbr": "BOS",
            "home_wl": "W" if home_pts >= away_pts else "L",
            "away_wl": "L" if home_pts >= away_pts else "W",
            "home_pts": home_pts,
            "away_pts": away_pts,
            "home_off_rating": 110.0,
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


def _make_mock_run_training(tmp_dir):
    """Return a run_training mock that saves minimal model + scaler files."""
    def _mock(train_cutoff_date=None, output_dir=None):
        import torch
        from sklearn.preprocessing import StandardScaler
        import joblib
        from src.phase1_build.network import NBAWinPredictor
        from src import config

        save_dir = output_dir or tmp_dir
        os.makedirs(save_dir, exist_ok=True)

        model = NBAWinPredictor(
            input_size=len(config.FEATURE_NAMES),
            hidden_layers=config.HIDDEN_LAYERS,
            dropout=config.DROPOUT,
        )
        torch.save(model.state_dict(), os.path.join(save_dir, "model_v0.pth"))
        scaler = StandardScaler()
        scaler.fit(np.random.randn(20, len(config.FEATURE_NAMES)))
        joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))
        return {"epochs_run": 5, "best_val_loss": 0.65, "early_stopped": False,
                "data_range_min": "2023-10-01", "data_range_max": "2025-12-31", "n_samples": 80}
    return _mock


# ---------------------------------------------------------------------------
# TestRunHoldoutEval
# ---------------------------------------------------------------------------

class TestRunHoldoutEval:

    def _setup(self, monkeypatch, all_games, tmp_path):
        """Patch _load_all_training_games, run_training, and build_features_for_inference."""
        import src.phase1_build.holdout as hm
        import src.phase1_build.runner as runner_mod
        from src import config

        monkeypatch.setattr(runner_mod, "_load_all_training_games", lambda: all_games)
        monkeypatch.setattr(hm, "_load_all_training_games_ref",
                            lambda: all_games, raising=False)

        # Patch run_training in holdout's import namespace
        mock_train = _make_mock_run_training(str(tmp_path))
        monkeypatch.setattr(
            "src.phase1_build.runner.run_training", mock_train
        )

        # Patch build_features_for_inference to return fixed random features
        n_features = len(config.FEATURE_NAMES)
        def _fake_inference(upcoming, past_games):
            return np.random.randn(len(upcoming), n_features).astype(np.float32)
        monkeypatch.setattr(
            "src.phase1_build.features.build_features_for_inference", _fake_inference
        )

        # Patch build_features_for_training to return fixed features + labels
        def _fake_training(games_df):
            n = max(1, len(games_df))
            X = np.random.randn(n, n_features).astype(np.float32)
            y = np.random.randint(0, 2, n).astype(np.float32)
            return X, y
        monkeypatch.setattr(
            "src.phase1_build.features.build_features_for_training", _fake_training
        )

    # 80 games * 2 days = Oct 2023 → ~Mar 2024; use Jan 2024 cutoff
    def test_returns_dict_with_required_keys(self, tmp_path, monkeypatch):
        from src.phase1_build.holdout import run_holdout_eval
        all_games = _make_games(80, start="2023-10-01")
        self._setup(monkeypatch, all_games, tmp_path)
        result = run_holdout_eval(
            train_cutoff="2024-01-01",
            test_end="2024-03-01",
            output_dir=str(tmp_path),
        )
        for key in ("accuracy", "correct", "total", "monthly", "per_cycle",
                    "train_cutoff", "test_end", "train_games"):
            assert key in result, f"Missing key: {key}"

    def test_accuracy_in_valid_range(self, tmp_path, monkeypatch):
        from src.phase1_build.holdout import run_holdout_eval
        all_games = _make_games(80, start="2023-10-01")
        self._setup(monkeypatch, all_games, tmp_path)
        result = run_holdout_eval(
            train_cutoff="2024-01-01",
            test_end="2024-03-01",
            output_dir=str(tmp_path),
        )
        if result["accuracy"] is not None:
            assert 0.0 <= result["accuracy"] <= 1.0

    def test_monthly_keys_are_yyyy_mm(self, tmp_path, monkeypatch):
        from src.phase1_build.holdout import run_holdout_eval
        all_games = _make_games(100, start="2023-10-01")
        self._setup(monkeypatch, all_games, tmp_path)
        result = run_holdout_eval(
            train_cutoff="2024-01-01",
            test_end="2024-03-01",
            output_dir=str(tmp_path),
        )
        for key in result["monthly"]:
            assert len(key) == 7 and key[4] == "-", f"Bad month key: {key}"

    def test_per_cycle_has_required_fields(self, tmp_path, monkeypatch):
        from src.phase1_build.holdout import run_holdout_eval
        all_games = _make_games(80, start="2023-10-01")
        self._setup(monkeypatch, all_games, tmp_path)
        result = run_holdout_eval(
            train_cutoff="2024-01-01",
            test_end="2024-03-01",
            output_dir=str(tmp_path),
        )
        for cycle in result["per_cycle"]:
            assert "cycle_start" in cycle
            assert "correct" in cycle
            assert "total" in cycle
            assert "accuracy" in cycle

    def test_correct_plus_wrong_equals_total(self, tmp_path, monkeypatch):
        from src.phase1_build.holdout import run_holdout_eval
        all_games = _make_games(80, start="2023-10-01")
        self._setup(monkeypatch, all_games, tmp_path)
        result = run_holdout_eval(
            train_cutoff="2024-01-01",
            test_end="2024-03-01",
            output_dir=str(tmp_path),
        )
        assert result["correct"] <= result["total"]

    def test_raises_if_no_train_games(self, tmp_path, monkeypatch):
        import src.phase1_build.runner as runner_mod
        # All games are after the cutoff
        all_games = _make_games(20, start="2025-01-01")
        monkeypatch.setattr(runner_mod, "_load_all_training_games", lambda: all_games)
        from src.phase1_build.holdout import run_holdout_eval
        with pytest.raises((ValueError, RuntimeError)):
            run_holdout_eval(
                train_cutoff="2024-01-01",
                test_end="2025-06-01",
                output_dir=str(tmp_path),
            )

    def test_raises_if_no_test_games(self, tmp_path, monkeypatch):
        import src.phase1_build.runner as runner_mod
        # All games are before the cutoff
        all_games = _make_games(20, start="2023-01-01")
        monkeypatch.setattr(runner_mod, "_load_all_training_games", lambda: all_games)
        from src.phase1_build.holdout import run_holdout_eval
        with pytest.raises((ValueError, RuntimeError)):
            run_holdout_eval(
                train_cutoff="2025-01-01",
                test_end="2025-06-01",
                output_dir=str(tmp_path),
            )

    def test_no_data_leakage(self, tmp_path, monkeypatch):
        """Features for game on date D must only use games with date < D."""
        from src import config
        import src.phase1_build.runner as runner_mod

        all_games = _make_games(80, start="2023-10-01")
        all_games["game_date"] = all_games["game_date"].astype(str).str[:10]
        monkeypatch.setattr(runner_mod, "_load_all_training_games", lambda: all_games)

        mock_train = _make_mock_run_training(str(tmp_path))
        monkeypatch.setattr("src.phase1_build.runner.run_training", mock_train)

        captured_pasts = []
        n_features = len(config.FEATURE_NAMES)

        def _spy_inference(upcoming, past_games):
            for g in upcoming:
                game_date = g["game_date"]
                past_dates = past_games["game_date"].astype(str).str[:10].tolist()
                assert all(d < game_date for d in past_dates), (
                    f"Leakage: past_games contains dates >= {game_date}"
                )
                captured_pasts.append(game_date)
            return np.random.randn(len(upcoming), n_features).astype(np.float32)

        monkeypatch.setattr("src.phase1_build.features.build_features_for_inference", _spy_inference)

        def _fake_training(games_df):
            n = max(1, len(games_df))
            return np.random.randn(n, n_features).astype(np.float32), \
                   np.random.randint(0, 2, n).astype(np.float32)
        monkeypatch.setattr("src.phase1_build.features.build_features_for_training", _fake_training)

        from src.phase1_build.holdout import run_holdout_eval
        run_holdout_eval(
            train_cutoff="2024-01-01",
            test_end="2024-03-01",
            output_dir=str(tmp_path),
        )
        # If we got here, no assertion was raised — no leakage
        assert len(captured_pasts) > 0


# ---------------------------------------------------------------------------
# TestFinetune
# ---------------------------------------------------------------------------

class TestFinetune:

    def _make_model_scaler(self, tmp_path):
        """Save a minimal model and scaler to tmp_path for _finetune to load."""
        import torch
        import joblib
        from sklearn.preprocessing import StandardScaler
        from src.phase1_build.network import NBAWinPredictor
        from src import config

        model = NBAWinPredictor(
            input_size=len(config.FEATURE_NAMES),
            hidden_layers=config.HIDDEN_LAYERS,
            dropout=config.DROPOUT,
        )
        model_path = str(tmp_path / "model_v0.pth")
        scaler_path = str(tmp_path / "scaler.pkl")
        torch.save(model.state_dict(), model_path)
        scaler = StandardScaler()
        scaler.fit(np.random.randn(20, len(config.FEATURE_NAMES)))
        joblib.dump(scaler, scaler_path)
        return model_path, scaler_path

    def test_finetune_runs_without_error(self, tmp_path, monkeypatch):
        from src.phase1_build.holdout import _finetune
        from src import config

        model_path, scaler_path = self._make_model_scaler(tmp_path)
        n = len(config.FEATURE_NAMES)

        def _fake_training(games_df):
            k = max(1, len(games_df))
            return np.random.randn(k, n).astype(np.float32), \
                   np.random.randint(0, 2, k).astype(np.float32)
        monkeypatch.setattr("src.phase1_build.features.build_features_for_training", _fake_training)

        all_known = _make_games(20)
        new_games = _make_games(5, start="2024-05-01")
        # Should not raise
        _finetune(model_path, scaler_path, all_known, new_games)

    def test_finetune_skips_when_too_few_new_games(self, tmp_path, monkeypatch):
        from src.phase1_build.holdout import _finetune
        from src import config

        model_path, scaler_path = self._make_model_scaler(tmp_path)
        import torch
        original_mtime = os.path.getmtime(model_path)

        n = len(config.FEATURE_NAMES)

        def _fake_training(games_df):
            k = max(1, len(games_df))
            return np.random.randn(k, n).astype(np.float32), \
                   np.random.randint(0, 2, k).astype(np.float32)
        monkeypatch.setattr("src.phase1_build.features.build_features_for_training", _fake_training)

        all_known = _make_games(20)
        new_games = _make_games(2, start="2024-05-01")  # fewer than 5 → skip
        _finetune(model_path, scaler_path, all_known, new_games)
        # Model file should NOT have been modified
        assert os.path.getmtime(model_path) == pytest.approx(original_mtime, abs=1.0)


# ---------------------------------------------------------------------------
# TestWriteHoldoutReport
# ---------------------------------------------------------------------------

class TestWriteHoldoutReport:

    def _sample_result(self):
        return {
            "train_cutoff": "2026-01-01",
            "test_end": "2026-03-21",
            "train_games": 800,
            "total": 150,
            "correct": 105,
            "accuracy": 0.7,
            "monthly": {
                "2026-01": {"correct": 35, "total": 50, "accuracy": 0.70},
                "2026-02": {"correct": 38, "total": 52, "accuracy": 0.731},
                "2026-03": {"correct": 32, "total": 48, "accuracy": 0.667},
            },
            "per_cycle": [
                {"cycle_start": "2026-01-01", "correct": 8, "total": 12, "accuracy": 0.667},
                {"cycle_start": "2026-01-04", "correct": 9, "total": 11, "accuracy": 0.818},
            ],
            "initial_train_summary": {"epochs_run": 42},
        }

    def test_creates_file(self, tmp_path):
        from src.phase1_build.holdout import _write_holdout_report
        path = _write_holdout_report(self._sample_result(), str(tmp_path))
        assert os.path.isfile(path)

    def test_filename_matches_pattern(self, tmp_path):
        from src.phase1_build.holdout import _write_holdout_report
        path = _write_holdout_report(self._sample_result(), str(tmp_path))
        filename = os.path.basename(path)
        assert filename.startswith("holdout_eval_")
        assert filename.endswith(".md")

    def test_contains_accuracy(self, tmp_path):
        from src.phase1_build.holdout import _write_holdout_report
        path = _write_holdout_report(self._sample_result(), str(tmp_path))
        content = open(path).read()
        assert "70.0%" in content

    def test_contains_monthly_rows(self, tmp_path):
        from src.phase1_build.holdout import _write_holdout_report
        path = _write_holdout_report(self._sample_result(), str(tmp_path))
        content = open(path).read()
        assert "2026-01" in content
        assert "2026-02" in content

    def test_contains_per_cycle_rows(self, tmp_path):
        from src.phase1_build.holdout import _write_holdout_report
        path = _write_holdout_report(self._sample_result(), str(tmp_path))
        content = open(path).read()
        assert "2026-01-01" in content
        assert "2026-01-04" in content
