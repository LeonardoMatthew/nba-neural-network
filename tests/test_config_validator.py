"""
Tests for src/config_validator.py — Step 1.4

Test classes:
  TestFeatureListChecks   - duplicates, count, group coverage, cross-group overlaps
  TestHyperparamChecks    - range violations on each training param
  TestCheckpointChecks    - missing dirs/files produce warnings (not errors)
  TestDataFreshnessChecks - stale/fresh CSV, missing file, malformed CSV
  TestValidateConfig      - raises on errors, returns cleanly when valid
"""

import os
import tempfile
from unittest.mock import patch

import pytest

from src.config_validator import (
    ConfigValidationError,
    _check_checkpoints,
    _check_data_freshness,
    _check_feature_lists,
    _check_hyperparams,
    validate_config,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _errors_warnings():
    return [], []


# ---------------------------------------------------------------------------
# TestFeatureListChecks
# ---------------------------------------------------------------------------

class TestFeatureListChecks:

    def test_valid_config_has_no_errors(self):
        e, w = _errors_warnings()
        _check_feature_lists(e, w)
        assert e == [], f"Unexpected errors: {e}"

    def test_duplicate_in_feature_names(self, monkeypatch):
        from src import config
        duped = config.FEATURE_NAMES[:] + ["elo_diff"]  # elo_diff appears twice
        monkeypatch.setattr(config, "FEATURE_NAMES", duped)
        e, w = _errors_warnings()
        _check_feature_lists(e, w)
        assert any("duplicate" in msg.lower() for msg in e)

    def test_wrong_feature_count(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "FEATURE_NAMES", config.FEATURE_NAMES[:10])
        e, w = _errors_warnings()
        _check_feature_lists(e, w)
        assert any("41" in msg for msg in e)

    def test_unknown_feature_in_group(self, monkeypatch):
        from src import config
        bad_group = config.FEATURE_GROUP_STRENGTH + ["nonexistent_feature"]
        monkeypatch.setattr(config, "FEATURE_GROUP_STRENGTH", bad_group)
        e, w = _errors_warnings()
        _check_feature_lists(e, w)
        assert any("nonexistent_feature" in msg for msg in e)

    def test_cross_group_overlap(self, monkeypatch):
        from src import config
        # Put elo_diff (strength) also in context
        monkeypatch.setattr(config, "FEATURE_GROUP_CONTEXT",
                            config.FEATURE_GROUP_CONTEXT + ["elo_diff"])
        e, w = _errors_warnings()
        _check_feature_lists(e, w)
        assert any("elo_diff" in msg for msg in e)

    def test_ungrouped_feature(self, monkeypatch):
        from src import config
        # Remove elo_diff from strength group → it's in FEATURE_NAMES but no group
        monkeypatch.setattr(config, "FEATURE_GROUP_STRENGTH",
                            [f for f in config.FEATURE_GROUP_STRENGTH if f != "elo_diff"])
        e, w = _errors_warnings()
        _check_feature_lists(e, w)
        assert any("elo_diff" in msg for msg in e)

    def test_groups_cover_all_features(self):
        """Real config: groups should cover all 41 features with no gaps."""
        from src import config
        all_grouped = (
            set(config.FEATURE_GROUP_STRENGTH)
            | set(config.FEATURE_GROUP_CONTEXT)
            | set(config.FEATURE_GROUP_EFFICIENCY)
        )
        assert all_grouped == set(config.FEATURE_NAMES)


# ---------------------------------------------------------------------------
# TestHyperparamChecks
# ---------------------------------------------------------------------------

class TestHyperparamChecks:

    def test_valid_config_has_no_errors(self):
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert e == []

    def test_learning_rate_zero(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "LEARNING_RATE", 0.0)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("LEARNING_RATE" in msg for msg in e)

    def test_learning_rate_above_one(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "LEARNING_RATE", 1.5)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("LEARNING_RATE" in msg for msg in e)

    def test_fine_tune_lr_above_lr_warns(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "FINE_TUNE_LR", config.LEARNING_RATE * 10)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("FINE_TUNE_LR" in msg for msg in w)

    def test_batch_size_zero(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "BATCH_SIZE", 0)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("BATCH_SIZE" in msg for msg in e)

    def test_batch_size_float(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "BATCH_SIZE", 32.5)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("BATCH_SIZE" in msg for msg in e)

    def test_epochs_zero(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "EPOCHS", 0)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("EPOCHS" in msg for msg in e)

    def test_val_fraction_out_of_range(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "VAL_FRACTION", 1.1)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("VAL_FRACTION" in msg for msg in e)

    def test_val_fraction_large_warns(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "VAL_FRACTION", 0.45)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("VAL_FRACTION" in msg for msg in w)

    def test_dropout_at_one_is_error(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "DROPOUT", 1.0)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("DROPOUT" in msg for msg in e)

    def test_weight_decay_negative(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "WEIGHT_DECAY", -1e-5)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("WEIGHT_DECAY" in msg for msg in e)

    def test_time_decay_lambda_zero(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "TIME_DECAY_LAMBDA", 0.0)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("TIME_DECAY_LAMBDA" in msg for msg in e)

    def test_blowout_threshold_negative(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "BLOWOUT_MARGIN_THRESHOLD", -1)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("BLOWOUT_MARGIN_THRESHOLD" in msg for msg in e)

    def test_lr_scheduler_factor_zero(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "LR_SCHEDULER_FACTOR", 0.0)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("LR_SCHEDULER_FACTOR" in msg for msg in e)

    def test_home_win_threshold_at_zero(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "HOME_WIN_THRESHOLD", 0.0)
        e, w = _errors_warnings()
        _check_hyperparams(e, w)
        assert any("HOME_WIN_THRESHOLD" in msg for msg in e)


# ---------------------------------------------------------------------------
# TestCheckpointChecks
# ---------------------------------------------------------------------------

class TestCheckpointChecks:

    def test_missing_raw_dir_warns(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "RAW_DIR", "/nonexistent/path/raw")
        e, w = _errors_warnings()
        _check_checkpoints(e, w)
        assert e == [], "Missing dir should warn, not error"
        assert any("RAW_DIR" in msg for msg in w)

    def test_missing_checkpoints_dir_warns(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", "/nonexistent/checkpoints")
        e, w = _errors_warnings()
        _check_checkpoints(e, w)
        assert e == []
        assert any("CHECKPOINTS_DIR" in msg for msg in w)

    def test_missing_season_csv_warns(self, monkeypatch):
        from src import config
        # Redirect raw dir to a temp empty dir so no CSVs exist
        with tempfile.TemporaryDirectory() as td:
            monkeypatch.setattr(config, "RAW_DIR", td)
            monkeypatch.setattr(config, "SEASONS", ["2023-24"])
            e, w = _errors_warnings()
            _check_checkpoints(e, w)
        assert e == []
        assert any("games_2023-24.csv" in msg for msg in w)

    def test_existing_dirs_no_warnings_about_dirs(self, monkeypatch):
        from src import config
        with tempfile.TemporaryDirectory() as raw_td, \
             tempfile.TemporaryDirectory() as ckpt_td, \
             tempfile.TemporaryDirectory() as tr_td:
            monkeypatch.setattr(config, "RAW_DIR", raw_td)
            monkeypatch.setattr(config, "CHECKPOINTS_DIR", ckpt_td)
            monkeypatch.setattr(config, "TRAINING_RESULT_DIR", tr_td)
            e, w = _errors_warnings()
            _check_checkpoints(e, w)
        assert e == []
        # Dir warnings should be absent; only missing-file warnings remain
        assert not any("RAW_DIR" in msg for msg in w)
        assert not any("CHECKPOINTS_DIR" in msg for msg in w)


# ---------------------------------------------------------------------------
# TestDataFreshnessChecks
# ---------------------------------------------------------------------------

class TestDataFreshnessChecks:

    def _write_csv(self, path: str, max_date: str):
        """Write a minimal game CSV with one row at max_date."""
        with open(path, "w") as f:
            f.write("game_date,home_team_id,away_team_id,home_wl\n")
            f.write(f"{max_date},1001,1002,W\n")

    def test_fresh_data_no_warning(self, tmp_path, monkeypatch):
        from src import config
        from datetime import date
        fresh_date = (date.today()).strftime("%Y-%m-%d")
        csv_path = tmp_path / "games_2025-26.csv"
        self._write_csv(str(csv_path), fresh_date)
        monkeypatch.setattr(config, "SEASONS", ["2025-26"])
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        e, w = _errors_warnings()
        _check_data_freshness(e, w)
        assert not any("days old" in msg for msg in w)

    def test_stale_data_warns(self, tmp_path, monkeypatch):
        from src import config
        from datetime import date, timedelta
        stale_date = (date.today() - timedelta(days=10)).strftime("%Y-%m-%d")
        csv_path = tmp_path / "games_2025-26.csv"
        self._write_csv(str(csv_path), stale_date)
        monkeypatch.setattr(config, "SEASONS", ["2025-26"])
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        e, w = _errors_warnings()
        _check_data_freshness(e, w)
        assert any("days old" in msg for msg in w)

    def test_missing_file_skipped_silently(self, tmp_path, monkeypatch):
        """If the latest season CSV doesn't exist, no freshness warning (already warned by checkpoint check)."""
        from src import config
        monkeypatch.setattr(config, "SEASONS", ["2025-26"])
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        e, w = _errors_warnings()
        _check_data_freshness(e, w)
        assert e == []
        assert not any("days old" in msg for msg in w)

    def test_exactly_3_days_old_no_warning(self, tmp_path, monkeypatch):
        """Data exactly 3 days old is within the threshold — no warning."""
        from src import config
        from datetime import date, timedelta
        three_days_ago = (date.today() - timedelta(days=3)).strftime("%Y-%m-%d")
        csv_path = tmp_path / "games_2025-26.csv"
        self._write_csv(str(csv_path), three_days_ago)
        monkeypatch.setattr(config, "SEASONS", ["2025-26"])
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        e, w = _errors_warnings()
        _check_data_freshness(e, w)
        assert not any("days old" in msg for msg in w)

    def test_4_days_old_warns(self, tmp_path, monkeypatch):
        from src import config
        from datetime import date, timedelta
        four_days_ago = (date.today() - timedelta(days=4)).strftime("%Y-%m-%d")
        csv_path = tmp_path / "games_2025-26.csv"
        self._write_csv(str(csv_path), four_days_ago)
        monkeypatch.setattr(config, "SEASONS", ["2025-26"])
        monkeypatch.setattr(config, "RAW_DIR", str(tmp_path))
        e, w = _errors_warnings()
        _check_data_freshness(e, w)
        assert any("days old" in msg for msg in w)


# ---------------------------------------------------------------------------
# TestValidateConfig
# ---------------------------------------------------------------------------

class TestValidateConfig:

    def test_valid_config_returns_empty_errors(self):
        """Real config should have no errors (warnings about missing checkpoints are OK)."""
        e, w = validate_config(raise_on_error=False)
        assert e == [], f"Unexpected config errors: {e}"

    def test_raises_on_error(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "LEARNING_RATE", 0.0)
        with pytest.raises(ConfigValidationError, match="LEARNING_RATE"):
            validate_config(raise_on_error=True)

    def test_no_raise_when_raise_on_error_false(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "LEARNING_RATE", 0.0)
        e, w = validate_config(raise_on_error=False)
        assert any("LEARNING_RATE" in msg for msg in e)

    def test_multiple_errors_all_reported(self, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "LEARNING_RATE", 0.0)
        monkeypatch.setattr(config, "EPOCHS", -1)
        monkeypatch.setattr(config, "BATCH_SIZE", 0)
        e, w = validate_config(raise_on_error=False)
        assert len(e) >= 3

    def test_warnings_dont_raise(self):
        """Checkpoint warnings (missing files) should not raise."""
        # Real config likely has missing checkpoints — should not raise
        validate_config(raise_on_error=True)  # should not raise
