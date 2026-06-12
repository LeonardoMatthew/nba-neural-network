"""
Config validator for the NBA prediction model.

Checks config.py for consistency before any pipeline step runs.
Four check categories:
  1. Feature list consistency  — no dupes, groups cover all 31 features, no overlaps
  2. Hyperparameter ranges     — numeric bounds on all training params
  3. Checkpoint existence      — warns if required files/dirs are missing
  4. Data freshness            — warns if latest raw game data is >3 days old

Usage:
    from src.config_validator import validate_config
    validate_config()               # raises ConfigValidationError on errors; prints warnings
    validate_config(raise_on_error=False)  # returns (errors, warnings) without raising
"""

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)


class ConfigValidationError(Exception):
    """Raised when config has fatal errors that would break the pipeline."""


def _check_feature_lists(errors: list, warnings: list) -> None:
    """Feature list consistency checks."""
    from src import config

    names = config.FEATURE_NAMES
    strength = config.FEATURE_GROUP_STRENGTH
    context = config.FEATURE_GROUP_CONTEXT
    efficiency = config.FEATURE_GROUP_EFFICIENCY

    # No duplicates in FEATURE_NAMES
    seen: set = set()
    dupes = []
    for f in names:
        if f in seen:
            dupes.append(f)
        seen.add(f)
    if dupes:
        errors.append(f"FEATURE_NAMES has duplicates: {dupes}")

    # Exactly 41 features (31 base + 4 Phase 2.1 injury + 3 Phase 2.3 referee + 3 Phase 2.4 odds)
    if len(names) != 41:
        errors.append(f"FEATURE_NAMES has {len(names)} entries, expected 41")

    # Each group: no internal duplicates
    for group_name, group in [("FEATURE_GROUP_STRENGTH", strength),
                               ("FEATURE_GROUP_CONTEXT", context),
                               ("FEATURE_GROUP_EFFICIENCY", efficiency)]:
        if len(group) != len(set(group)):
            errors.append(f"{group_name} has duplicates")

    # All group members exist in FEATURE_NAMES
    names_set = set(names)
    all_grouped = set(strength) | set(context) | set(efficiency)
    unknown = all_grouped - names_set
    if unknown:
        errors.append(f"Features in groups but not in FEATURE_NAMES: {sorted(unknown)}")

    # No feature appears in more than one group
    overlap_sc = set(strength) & set(context)
    overlap_se = set(strength) & set(efficiency)
    overlap_ce = set(context) & set(efficiency)
    overlaps = overlap_sc | overlap_se | overlap_ce
    if overlaps:
        errors.append(f"Features appear in multiple groups: {sorted(overlaps)}")

    # Groups cover all features (no ungrouped)
    ungrouped = names_set - all_grouped
    if ungrouped:
        errors.append(f"Features in FEATURE_NAMES but not in any group: {sorted(ungrouped)}")


def _check_hyperparams(errors: list, warnings: list) -> None:
    """Hyperparameter range checks."""
    from src import config

    def _bounded(name: str, val, lo, hi, inclusive_lo=False, inclusive_hi=False):
        ok_lo = val >= lo if inclusive_lo else val > lo
        ok_hi = val <= hi if inclusive_hi else val < hi
        if not (ok_lo and ok_hi):
            lo_bracket = "[" if inclusive_lo else "("
            hi_bracket = "]" if inclusive_hi else ")"
            errors.append(f"{name}={val} is outside valid range {lo_bracket}{lo}, {hi}{hi_bracket}")

    def _positive_int(name: str, val):
        if not isinstance(val, int) or val <= 0:
            errors.append(f"{name}={val!r} must be a positive integer")

    _bounded("LEARNING_RATE", config.LEARNING_RATE, 0, 1)
    _bounded("FINE_TUNE_LR", config.FINE_TUNE_LR, 0, 1)
    if config.FINE_TUNE_LR >= config.LEARNING_RATE:
        warnings.append(
            f"FINE_TUNE_LR ({config.FINE_TUNE_LR}) >= LEARNING_RATE ({config.LEARNING_RATE}); "
            "fine-tuning lr is typically smaller"
        )
    _positive_int("BATCH_SIZE", config.BATCH_SIZE)
    _positive_int("EPOCHS", config.EPOCHS)
    _bounded("VAL_FRACTION", config.VAL_FRACTION, 0, 1)
    if config.VAL_FRACTION > 0.4:
        warnings.append(f"VAL_FRACTION={config.VAL_FRACTION} is large (>0.4); less data for training")
    _positive_int("EARLY_STOPPING_PATIENCE", config.EARLY_STOPPING_PATIENCE)
    _positive_int("LR_SCHEDULER_PATIENCE", config.LR_SCHEDULER_PATIENCE)
    _bounded("LR_SCHEDULER_FACTOR", config.LR_SCHEDULER_FACTOR, 0, 1)
    _bounded("HOME_WIN_THRESHOLD", config.HOME_WIN_THRESHOLD, 0, 1)
    _bounded("DROPOUT", config.DROPOUT, 0, 1, inclusive_lo=True)
    _bounded("SUBMODEL_DROPOUT", config.SUBMODEL_DROPOUT, 0, 1, inclusive_lo=True)
    if config.WEIGHT_DECAY < 0:
        errors.append(f"WEIGHT_DECAY={config.WEIGHT_DECAY} must be >= 0")
    if not (config.TIME_DECAY_LAMBDA > 0):
        errors.append(f"TIME_DECAY_LAMBDA={config.TIME_DECAY_LAMBDA} must be > 0")
    if config.BLOWOUT_MARGIN_THRESHOLD < 0:
        errors.append(f"BLOWOUT_MARGIN_THRESHOLD={config.BLOWOUT_MARGIN_THRESHOLD} must be >= 0")


def _check_checkpoints(errors: list, warnings: list) -> None:
    """Warn if required directories or checkpoint files are missing."""
    from src import config

    # Required directories (warn if absent — may not exist on first run)
    for name, path in [
        ("RAW_DIR", config.RAW_DIR),
        ("CHECKPOINTS_DIR", config.CHECKPOINTS_DIR),
        ("TRAINING_RESULT_DIR", config.TRAINING_RESULT_DIR),
    ]:
        if not os.path.isdir(path):
            warnings.append(f"{name} directory missing: {path}")

    # Raw CSV files for each season
    for season in config.SEASONS:
        path = config.get_raw_games_path(season)
        if not os.path.isfile(path):
            warnings.append(f"Raw game data missing: {path}")

    # Model checkpoints (optional — missing only on very first run)
    checkpoint_files = {
        "Primary MLP": os.path.join(config.CHECKPOINTS_DIR, "model_latest.pth"),
        "Scaler": os.path.join(config.CHECKPOINTS_DIR, "scaler.pkl"),
        "Meta-learner": os.path.join(config.CHECKPOINTS_DIR, "meta_model.pkl"),
        "Calibrator": os.path.join(config.CHECKPOINTS_DIR, "calibrator_ensemble.pkl"),
        "XGBoost residual": os.path.join(config.CHECKPOINTS_DIR, "model2_residual.pkl"),
    }
    for label, path in checkpoint_files.items():
        if not os.path.isfile(path):
            warnings.append(f"{label} checkpoint missing: {path}")


def _check_data_freshness(errors: list, warnings: list, stale_days: int = 3) -> None:
    """Warn if the latest raw game date is more than stale_days old."""
    from src import config

    latest_season = config.SEASONS[-1]
    path = config.get_raw_games_path(latest_season)
    if not os.path.isfile(path):
        return  # already warned in checkpoint check

    try:
        max_date: Optional[str] = None
        with open(path, "r", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
            if "game_date" not in header:
                warnings.append(f"Cannot check data freshness: no game_date column in {path}")
                return
            date_idx = header.index("game_date")
            for line in f:
                parts = line.strip().split(",")
                if len(parts) > date_idx:
                    val = parts[date_idx].strip().strip('"')[:10]
                    if val and (max_date is None or val > max_date):
                        max_date = val

        if max_date is None:
            warnings.append(f"No game dates found in {path}; is the file empty?")
            return

        latest = datetime.strptime(max_date, "%Y-%m-%d")
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        age_days = (today - latest).days
        if age_days > stale_days:
            warnings.append(
                f"Latest game data is {age_days} days old (last game: {max_date}). "
                f"Run Phase 0 (python main.py --phase0) to refresh."
            )
    except Exception as exc:
        warnings.append(f"Could not check data freshness for {path}: {exc}")


def run_checks() -> tuple[list[str], list[str]]:
    """
    Run all config checks. Returns (errors, warnings).
    Errors are fatal; warnings are advisory.
    """
    errors: list[str] = []
    warnings: list[str] = []

    _check_feature_lists(errors, warnings)
    _check_hyperparams(errors, warnings)
    _check_checkpoints(errors, warnings)
    _check_data_freshness(errors, warnings)

    return errors, warnings


def validate_config(raise_on_error: bool = True) -> tuple[list[str], list[str]]:
    """
    Validate config and optionally raise on errors.

    Args:
        raise_on_error: If True (default), raises ConfigValidationError listing all
                        errors when any are found. Warnings are always printed.

    Returns:
        (errors, warnings) — both lists of strings.
    """
    errors, warnings = run_checks()

    for w in warnings:
        logger.warning("[config] %s", w)

    if errors:
        msg = "Config validation failed:\n" + "\n".join(f"  • {e}" for e in errors)
        if raise_on_error:
            raise ConfigValidationError(msg)

    return errors, warnings
