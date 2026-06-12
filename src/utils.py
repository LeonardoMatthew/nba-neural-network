"""Shared tools: scaler persistence (Phase 1+), CSV/IO helpers for Phase 0."""

import os
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# SQLite mode flag
# ---------------------------------------------------------------------------
# Default False: all I/O uses flat files (CSV/JSON), matching existing behaviour.
# Set to True via --use-sqlite CLI flag (main.py) to route game reads/writes
# through src.db instead.  All other pipeline code is unaffected.
USE_SQLITE: bool = False


# ---------------------------------------------------------------------------
# CSV / IO (Phase 0 and general)
# ---------------------------------------------------------------------------

def ensure_dir(path: str) -> None:
    """Create directory and parents if they do not exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def write_games_csv(df: pd.DataFrame, path: str, columns: list) -> None:
    """Write a games DataFrame to CSV with the given column order.

    When USE_SQLITE is True, also upserts the rows into the SQLite games table
    (dual-write for the transition period).  The CSV write always happens first
    so that a DB failure never leaves the CSV unwritten.
    """
    ensure_dir(os.path.dirname(path))
    available = [c for c in columns if c in df.columns]
    df[available].to_csv(path, index=False, date_format="%Y-%m-%d")
    if USE_SQLITE:
        try:
            from src import db as _db
            season = _db._season_from_path(path)
            df_copy = df.copy()
            if season and "season" not in df_copy.columns:
                df_copy["season"] = season
            _db.games_to_db(df_copy, db_path=_db.DB_PATH)
        except Exception as exc:  # pragma: no cover
            import logging
            logging.getLogger(__name__).warning("DB dual-write failed for %s: %s", path, exc)


def read_games_csv(path: str) -> pd.DataFrame:
    """Read a games CSV; game_date parsed as datetime.

    When USE_SQLITE is True, reads from the SQLite games table instead of the
    CSV file.  The season is inferred from the file-path pattern
    ``games_{season}.csv`` so callers need not change their call sites.
    """
    if USE_SQLITE:
        try:
            from src import db as _db
            season = _db._season_from_path(path)
            df = _db.db_to_games(season=season, db_path=_db.DB_PATH)
            return df
        except Exception as exc:  # pragma: no cover
            import logging
            logging.getLogger(__name__).warning(
                "DB read failed for %s, falling back to CSV: %s", path, exc
            )
    # --- flat-file path (default) ---
    if not os.path.isfile(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "game_date" in df.columns:
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    return df


# ---------------------------------------------------------------------------
# Scaler persistence (Phase 1+)
# ---------------------------------------------------------------------------

def save_scaler(scaler, path: str) -> None:
    """Save sklearn StandardScaler (or similar) to path via joblib."""
    import joblib
    ensure_dir(os.path.dirname(path))
    joblib.dump(scaler, path)


def load_scaler(path: str):
    """Load scaler from path."""
    import joblib
    return joblib.load(path)


# ---------------------------------------------------------------------------
# SAVE MODEL: copy to TRAINING RESULT/MODEL SAVE (single model, overwrite)
# ---------------------------------------------------------------------------

def save_model_to_training_result() -> tuple[str, str]:
    """
    Copy current model and scaler from data/checkpoints/ to TRAINING RESULT/MODEL SAVE/.
    Uses fixed names model_latest.pth and scaler_latest.pkl; overwrites and removes
    any other .pth/.pkl in MODEL SAVE so only one model and one scaler exist.
    Returns (model_dest_path, scaler_dest_path).
    """
    from src import config
    model_src = os.path.join(config.CHECKPOINTS_DIR, "model_latest.pth")
    if not os.path.isfile(model_src):
        model_src = os.path.join(config.CHECKPOINTS_DIR, "model_v0.pth")
    scaler_src = os.path.join(config.CHECKPOINTS_DIR, "scaler.pkl")
    if not os.path.isfile(model_src):
        raise FileNotFoundError(f"No model at {model_src}. Run Phase 1 or Phase 2 first.")
    if not os.path.isfile(scaler_src):
        raise FileNotFoundError(f"No scaler at {scaler_src}. Run Phase 1 first.")
    ensure_dir(config.MODEL_SAVE_DIR)
    model_dest = os.path.join(config.MODEL_SAVE_DIR, "model_latest.pth")
    scaler_dest = os.path.join(config.MODEL_SAVE_DIR, "scaler_latest.pkl")
    # Remove any other .pth and .pkl in MODEL SAVE so only one model and one scaler
    for name in os.listdir(config.MODEL_SAVE_DIR):
        if name.endswith(".pth") and name != "model_latest.pth":
            os.remove(os.path.join(config.MODEL_SAVE_DIR, name))
        if name.endswith(".pkl") and name != "scaler_latest.pkl":
            os.remove(os.path.join(config.MODEL_SAVE_DIR, name))
    import shutil
    shutil.copy2(model_src, model_dest)
    shutil.copy2(scaler_src, scaler_dest)
    return (model_dest, scaler_dest)


# ---------------------------------------------------------------------------
# SIMULATION: copy model to simulation folder (read-only on source)
# ---------------------------------------------------------------------------

def copy_model_to_simulation(output_dir: str) -> list[str]:
    """
    Copy model and scaler from data/checkpoints/ to output_dir (SIMULATION MODEL 2025-2026).
    Source is read-only; never modified. Used at simulation start to populate the simulation folder.

    When ensemble exists: copies submodel_*.pth, meta_model.pkl, model2_residual.pkl,
    scaler.pkl, calibrator_ensemble.pkl (if exists).
    When single MLP only: copies model_latest.pth or model_v0.pth and scaler.pkl.

    Returns list of destination paths copied.
    """
    from src import config
    import shutil

    ensure_dir(output_dir)
    src_dir = config.CHECKPOINTS_DIR
    copied: list[str] = []

    def _copy_if_exists(name: str, dest_name: str | None = None) -> bool:
        src = os.path.join(src_dir, name)
        dst_name = dest_name or name
        dst = os.path.join(output_dir, dst_name)
        if os.path.isfile(src):
            shutil.copy2(src, dst)
            copied.append(dst)
            return True
        return False

    # Check for ensemble
    meta_path = os.path.join(src_dir, "meta_model.pkl")
    has_ensemble = os.path.isfile(meta_path)
    for name in ("strength", "context", "efficiency"):
        if not os.path.isfile(os.path.join(src_dir, f"submodel_{name}.pth")):
            has_ensemble = False
            break

    if has_ensemble:
        for name in ("strength", "context", "efficiency"):
            _copy_if_exists(f"submodel_{name}.pth")
            _copy_if_exists(f"scaler_{name}.pkl")
        _copy_if_exists("meta_model.pkl")
        _copy_if_exists("model2_residual.pkl")
        _copy_if_exists("scaler.pkl")
        _copy_if_exists("calibrator_ensemble.pkl")
        # Also copy single MLP so walk-forward can fine-tune it
        mlp_src = "model_latest.pth" if os.path.isfile(os.path.join(src_dir, "model_latest.pth")) else "model_v0.pth"
        _copy_if_exists(mlp_src, "model_latest.pth")
    else:
        model_src = os.path.join(src_dir, "model_latest.pth")
        if not os.path.isfile(model_src):
            model_src = os.path.join(src_dir, "model_v0.pth")
        if not os.path.isfile(model_src):
            raise FileNotFoundError(f"No model at {model_src}. Run Phase 1 first.")
        scaler_src = os.path.join(src_dir, "scaler.pkl")
        if not os.path.isfile(scaler_src):
            raise FileNotFoundError(f"No scaler at {scaler_src}. Run Phase 1 first.")
        shutil.copy2(model_src, os.path.join(output_dir, "model_latest.pth"))
        copied.append(os.path.join(output_dir, "model_latest.pth"))
        shutil.copy2(scaler_src, os.path.join(output_dir, "scaler_latest.pkl"))
        copied.append(os.path.join(output_dir, "scaler_latest.pkl"))

    return copied
