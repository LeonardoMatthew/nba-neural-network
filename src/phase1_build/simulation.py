"""
Phase 1: Schedule-based simulation for 3-day prediction and evaluation.

Reads the saved schedule CSV (January through end of data), uses Phase 0 data only
for training and feature building, runs 3-day windows, predicts, and evaluates
against actuals. Reports per-batch and overall accuracy.
"""

import logging
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src import config
from src import utils
from src.team_lookup import (
    ABBR_TO_DISPLAY,
    TEAM_ID_TO_ABBR_AND_NAME,
    display_name_to_abbr,
    get_team_abbr,
    get_team_id_from_abbr,
)
from src.phase1_build.features import (
    build_elo_from_games,
    build_features_for_inference,
    build_features_for_training,
    _get_elo_before,
)
from src.phase1_build.residual_model import (
    build_residual_state_from_past,
    build_residual_features_for_inference,
    update_residual_state,
)
from src.phase1_build.network import load_model, predict, save_model, train_model
from src.phase1_build.runner import _load_all_training_games
from src.phase1_build.runner import MODEL_V0_PATH, run_training, SCALER_PATH

logger = logging.getLogger(__name__)


def _ensemble_available_in_dir(ckpt_dir: str) -> bool:
    """True if stacking ensemble checkpoints exist in ckpt_dir (meta_model + submodels)."""
    meta_path = os.path.join(ckpt_dir, "meta_model.pkl")
    if not os.path.isfile(meta_path):
        return False
    for name in ("strength", "context", "efficiency"):
        sub_path = os.path.join(ckpt_dir, f"submodel_{name}.pth")
        if not os.path.isfile(sub_path):
            return False
    return True


def _ensemble_available() -> bool:
    """True if stacking ensemble checkpoints exist (meta_model + submodels) in default CHECKPOINTS_DIR."""
    return _ensemble_available_in_dir(config.CHECKPOINTS_DIR)


def _get_model_path_in_dir(ckpt_dir: str) -> str:
    """Path to load: model_latest if exists, else model_v0, within ckpt_dir."""
    latest = os.path.join(ckpt_dir, "model_latest.pth")
    v0 = os.path.join(ckpt_dir, "model_v0.pth")
    if os.path.isfile(latest):
        return latest
    return v0


def _get_scaler_path_in_dir(ckpt_dir: str) -> str:
    """Path to scaler: scaler_latest.pkl if exists, else scaler.pkl, within ckpt_dir."""
    latest = os.path.join(ckpt_dir, "scaler_latest.pkl")
    standard = os.path.join(ckpt_dir, "scaler.pkl")
    if os.path.isfile(latest):
        return latest
    return standard


def _fine_tune_on_new_games(
    new_games: pd.DataFrame,
    ckpt_dir: str,
    ensemble=None,
) -> None:
    """
    Incremental fine-tuning on new games only (matches live Phase 2 cycle).
    Loads model and scaler from ckpt_dir, fine-tunes, saves back to ckpt_dir only.
    Never writes to data/checkpoints/. If ensemble is provided, also fine-tunes submodels.
    """
    if new_games.empty:
        return
    raw = _load_all_training_games()
    if raw.empty:
        return
    min_new = str(new_games["game_date"].min())[:10]
    past_games = raw[raw["game_date"] < min_new].sort_values("game_date").reset_index(drop=True)
    all_games = pd.concat([past_games, new_games], ignore_index=True).sort_values("game_date").reset_index(drop=True)
    X, y = build_features_for_training(all_games)
    n_new = len(new_games)
    X_new = X[-n_new:]
    y_new = y[-n_new:]
    model_path = _get_model_path_in_dir(ckpt_dir)
    scaler_path = _get_scaler_path_in_dir(ckpt_dir)
    if os.path.isfile(model_path) and os.path.isfile(scaler_path):
        scaler = utils.load_scaler(scaler_path)
        X_new_scaled = scaler.transform(X_new)
        model = load_model(model_path)
        train_model(
            model,
            X_new_scaled.astype(np.float32),
            y_new,
            epochs=20,
            batch_size=min(config.BATCH_SIZE, len(y_new)),
            lr=5e-5,
        )
        dest = os.path.join(ckpt_dir, "model_latest.pth")
        utils.ensure_dir(ckpt_dir)
        save_model(model, dest)
        logger.info("Fine-tuned MLP on %d new games; saved to %s", n_new, dest)
    else:
        logger.warning("Model or scaler missing in %s; skipping MLP fine-tune.", ckpt_dir)
    if ensemble is not None:
        for sm in ensemble.submodels.values():
            sm.fine_tune(X_new, y_new, epochs=20, lr=5e-5)
        ensemble.save(ckpt_dir)
        ensemble.load(ckpt_dir)
        logger.info("Fine-tuned ensemble submodels on %d new games; saved to %s", n_new, ckpt_dir)

# Default schedule path (saved data: January through end of data)
DEFAULT_SCHEDULE_PATH = os.path.join(config.PROJECT_ROOT, "schedule", "schedule_2026_jan_feb.csv")

# Evaluation date range (3-day windows run through Feb 25)
SIM_START_DATE = "2026-01-01"
SIM_END_DATE = "2026-02-25"


def _safe_int(val) -> int | None:
    """Return int(val) or None if missing/invalid."""
    if pd.isna(val) or val == "" or val is None:
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _load_schedule_csv(path: str) -> pd.DataFrame:
    """Load schedule CSV; normalize Date to game_date; dedupe by (Date, Home_Team, Away_Team)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Schedule CSV not found: {path}")
    df = pd.read_csv(path)
    for col in ["Date", "Away_Team", "Home_Team", "Away_Score", "Home_Score", "Status"]:
        if col not in df.columns:
            raise ValueError(f"Schedule CSV missing column: {col}")
    df["game_date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    # Dedupe: keep first occurrence of (game_date, home, away)
    df = df.drop_duplicates(subset=["game_date", "Home_Team", "Away_Team"], keep="first")
    return df.reset_index(drop=True)


def _schedule_row_to_game(row: pd.Series) -> dict | None:
    """Convert a schedule CSV row to internal game dict (game_date, home_team_id, away_team_id, etc.)."""
    home_abbr = display_name_to_abbr(str(row["Home_Team"]).strip())
    away_abbr = display_name_to_abbr(str(row["Away_Team"]).strip())
    if not home_abbr or not away_abbr:
        return None
    home_id = get_team_id_from_abbr(home_abbr)
    away_id = get_team_id_from_abbr(away_abbr)
    if home_id is None or away_id is None:
        return None
    return {
        "game_date": str(row["game_date"])[:10],
        "home_team_id": home_id,
        "away_team_id": away_id,
        "home_team_abbr": home_abbr,
        "away_team_abbr": away_abbr,
        "home_pts": _safe_int(row.get("Home_Score")),
        "away_pts": _safe_int(row.get("Away_Score")),
        "status": str(row.get("Status", "")).strip(),
    }


def _has_result(game: dict) -> bool:
    """True if game has final result (Status contains Final, non-null scores)."""
    if game.get("home_pts") is None or game.get("away_pts") is None:
        return False
    s = (game.get("status") or "").upper()
    return "FINAL" in s


def _actual_winner(game: dict) -> str:
    """Return 'home' or 'away' for actual winner."""
    if game["home_pts"] > game["away_pts"]:
        return "home"
    return "away"


def _past_games_before(cutoff_date: str) -> pd.DataFrame:
    """Return all games with game_date < cutoff_date from training data."""
    all_games = _load_all_training_games()
    if all_games.empty:
        return all_games
    return all_games[all_games["game_date"] < cutoff_date].sort_values("game_date").reset_index(drop=True)


def _three_day_windows(sim_start: str, sim_end: str) -> list[tuple[str, str, str]]:
    """Yield (start, day2, end) date strings for 3-day windows from sim_start through sim_end (window end <= sim_end)."""
    start = datetime.strptime(sim_start, "%Y-%m-%d")
    end = datetime.strptime(sim_end, "%Y-%m-%d")
    windows = []
    while start <= end:
        d2 = start + timedelta(days=1)
        d3 = start + timedelta(days=2)
        if d3 <= end:
            windows.append((start.strftime("%Y-%m-%d"), d2.strftime("%Y-%m-%d"), d3.strftime("%Y-%m-%d")))
        start += timedelta(days=3)
    return windows


def _validate_schedule(df: pd.DataFrame) -> None:
    """Validate schedule CSV: non-empty, date range. Log warnings for unmapped teams."""
    if df.empty:
        raise ValueError("Schedule CSV is empty.")
    min_date = str(df["game_date"].min())[:10]
    max_date = str(df["game_date"].max())[:10]
    logger.info("Schedule date range: %s to %s (%d rows)", min_date, max_date, len(df))


def _schedule_df_from_games_2025_26() -> tuple[pd.DataFrame, str, str]:
    """
    Build a schedule DataFrame from data/raw/games_2025-26.csv for simulation.

    Returns (schedule_df, min_date, max_date). Schedule has columns Date, Away_Team, Home_Team,
    Away_Score, Home_Score, Status. Team columns use display names (Rockets, Nets, etc.) via ABBR_TO_DISPLAY.
    """
    path = config.get_raw_games_path("2025-26")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"2025-26 games not found: {path}. Run Phase 0 first.")
    raw = utils.read_games_csv(path)
    if raw.empty:
        raise ValueError("games_2025-26.csv is empty.")
    raw = raw.sort_values("game_date").reset_index(drop=True)
    rows = []
    for _, row in raw.iterrows():
        gd = str(row["game_date"])[:10]
        home_abbr = str(row.get("home_team_abbr", "")).strip()
        away_abbr = str(row.get("away_team_abbr", "")).strip()
        home_display = ABBR_TO_DISPLAY.get(home_abbr, home_abbr)
        away_display = ABBR_TO_DISPLAY.get(away_abbr, away_abbr)
        home_pts = _safe_int(row.get("home_pts"))
        away_pts = _safe_int(row.get("away_pts"))
        status = "Final" if (home_pts is not None and away_pts is not None) else ""
        rows.append({
            "Date": gd,
            "Away_Team": away_display,
            "Home_Team": home_display,
            "Away_Score": away_pts if away_pts is not None else "",
            "Home_Score": home_pts if home_pts is not None else "",
            "Status": status,
        })
    df = pd.DataFrame(rows)
    df["game_date"] = df["Date"]
    min_date = str(df["game_date"].min())[:10]
    max_date = str(df["game_date"].max())[:10]
    return df, min_date, max_date


def _schedule_df_2026_to_today() -> tuple[pd.DataFrame, str, str]:
    """
    Schedule from Jan 1, 2026 through Feb 25 (same training as --simulate: data before 2026-01-01).

    Returns (schedule_df, "2026-01-01", end_date). End date is min(yesterday, 2026-02-25) so
    only games with results are included. If no 2026 games in data, returns empty DataFrame.
    """
    df, _, _ = _schedule_df_from_games_2025_26()
    end_date = min(config.get_yesterday_iso(), "2026-02-25")
    filtered = df[(df["game_date"] >= "2026-01-01") & (df["game_date"] <= end_date)].copy()
    return filtered.reset_index(drop=True), "2026-01-01", end_date


def run_simulation(
    schedule_path: str | None = None,
    schedule_df: pd.DataFrame | None = None,
    sim_start_date: str | None = None,
    sim_end_date: str | None = None,
    walkforward: bool = False,
    checkpoint_dir: str | None = None,
) -> dict:
    """
    Run 3-day prediction simulation using a schedule CSV or DataFrame.

    - Training: all games with game_date < sim_start_date. Model and scaler loaded or trained.
      If walkforward=True, incremental fine-tune every 6 days (every 2 windows) on new games.
    - checkpoint_dir: when provided (e.g. for --simulate-2025-26), all model I/O uses this dir;
      never writes to data/checkpoints/. When None, uses config.CHECKPOINTS_DIR.
    - Schedule: from schedule_df if provided, else from schedule_path.
    - Windows: 3-day windows from sim_start_date through sim_end_date.
    - Returns dict with per_batch accuracies, game_results, and overall accuracy.
    """
    sim_start = sim_start_date or SIM_START_DATE
    sim_end = sim_end_date or SIM_END_DATE
    ckpt_dir = checkpoint_dir or config.CHECKPOINTS_DIR

    if schedule_df is not None:
        df = schedule_df.copy()
        if "game_date" not in df.columns and "Date" in df.columns:
            df["game_date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    else:
        path = schedule_path or DEFAULT_SCHEDULE_PATH
        df = _load_schedule_csv(path)
    _validate_schedule(df)

    # Convert to list of game dicts (with team IDs); drop rows we can't map
    games_all = []
    for _, row in df.iterrows():
        g = _schedule_row_to_game(row)
        if g is not None:
            games_all.append(g)

    past_games = _past_games_before(sim_start)
    if past_games.empty:
        raise ValueError(f"No training data (game_date < {sim_start}). Run Phase 0 first.")

    # Prefer ensemble when checkpoints exist in ckpt_dir; else single MLP.
    use_ensemble = _ensemble_available_in_dir(ckpt_dir)
    model = None
    scaler = None
    ensemble = None

    def _load_or_train_model(cutoff_date: str):
        """Full retrain (only when checkpoint_dir is None, i.e. legacy --simulate --walkforward)."""
        nonlocal model, scaler, ensemble, use_ensemble, past_games
        past_games = _past_games_before(cutoff_date)
        if past_games.empty:
            return
        logger.info("Training on data before %s (%d games).", cutoff_date, len(past_games))
        run_training(train_cutoff_date=cutoff_date)
        from src.phase1_build.ensemble import run_ensemble_training, StackingEnsemble
        run_ensemble_training(train_cutoff_date=cutoff_date)
        use_ensemble = True
        ensemble = StackingEnsemble()
        ensemble.load(config.CHECKPOINTS_DIR)
        X_past, y_past = build_features_for_training(past_games)
        past_for_residual = past_games
        if len(past_games) != len(y_past):
            blowout = getattr(config, "BLOWOUT_MARGIN_THRESHOLD", 25)
            mask = past_games.apply(
                lambda r: abs(float(r.get("home_pts") or 0) - float(r.get("away_pts") or 0)) <= blowout,
                axis=1,
            )
            past_for_residual = past_games.loc[mask].reset_index(drop=True)
        p_str_past = ensemble.submodels["strength"].predict(X_past)
        p_ctx_past = ensemble.submodels["context"].predict(X_past)
        p_eff_past = ensemble.submodels["efficiency"].predict(X_past)
        res_state = build_residual_state_from_past(
            past_for_residual, y_past, p_str_past, p_ctx_past, p_eff_past
        )
        return res_state

    if not walkforward:
        if use_ensemble:
            from src.phase1_build.ensemble import StackingEnsemble
            ensemble = StackingEnsemble()
            ensemble.load(ckpt_dir)
            logger.info("Using stacking ensemble for simulation.")
            X_past, y_past = build_features_for_training(past_games)
            past_for_residual = past_games
            if len(past_games) != len(y_past):
                blowout = getattr(config, "BLOWOUT_MARGIN_THRESHOLD", 25)
                mask = past_games.apply(
                    lambda r: abs(float(r.get("home_pts") or 0) - float(r.get("away_pts") or 0)) <= blowout,
                    axis=1,
                )
                past_for_residual = past_games.loc[mask].reset_index(drop=True)
            p_str_past = ensemble.submodels["strength"].predict(X_past)
            p_ctx_past = ensemble.submodels["context"].predict(X_past)
            p_eff_past = ensemble.submodels["efficiency"].predict(X_past)
            res_state = build_residual_state_from_past(
                past_for_residual, y_past, p_str_past, p_ctx_past, p_eff_past
            )
            team_history, h2h_residuals = res_state
        else:
            model_path = _get_model_path_in_dir(ckpt_dir)
            scaler_path = _get_scaler_path_in_dir(ckpt_dir)
            if not os.path.isfile(model_path) or not os.path.isfile(scaler_path):
                if checkpoint_dir is None:
                    logger.info("Model or scaler missing; running Phase 1 training (data before %s).", sim_start)
                    run_training(train_cutoff_date=sim_start)
                    model_path = MODEL_V0_PATH
                    scaler_path = SCALER_PATH
                else:
                    raise FileNotFoundError(f"Model or scaler missing in {checkpoint_dir}. Copy model first.")
            model = load_model(model_path)
            scaler = utils.load_scaler(scaler_path)
            team_history, h2h_residuals = None, None
    else:
        if checkpoint_dir is not None:
            # Isolated simulation: load from ckpt_dir; incremental fine-tune (single MLP only)
            if use_ensemble:
                from src.phase1_build.ensemble import StackingEnsemble
                ensemble = StackingEnsemble()
                ensemble.load(ckpt_dir)
                logger.info("Using stacking ensemble for simulation (no retrain).")
                X_past, y_past = build_features_for_training(past_games)
                past_for_residual = past_games
                if len(past_games) != len(y_past):
                    blowout = getattr(config, "BLOWOUT_MARGIN_THRESHOLD", 25)
                    mask = past_games.apply(
                        lambda r: abs(float(r.get("home_pts") or 0) - float(r.get("away_pts") or 0)) <= blowout,
                        axis=1,
                    )
                    past_for_residual = past_games.loc[mask].reset_index(drop=True)
                p_str_past = ensemble.submodels["strength"].predict(X_past)
                p_ctx_past = ensemble.submodels["context"].predict(X_past)
                p_eff_past = ensemble.submodels["efficiency"].predict(X_past)
                res_state = build_residual_state_from_past(
                    past_for_residual, y_past, p_str_past, p_ctx_past, p_eff_past
                )
                team_history, h2h_residuals = res_state
            else:
                model_path = _get_model_path_in_dir(ckpt_dir)
                scaler_path = _get_scaler_path_in_dir(ckpt_dir)
                model = load_model(model_path)
                scaler = utils.load_scaler(scaler_path)
                team_history, h2h_residuals = None, None
        else:
            res_state = _load_or_train_model(sim_start)
            team_history, h2h_residuals = res_state if res_state else (None, None)

    # ELO history from past games (for baseline and team rank)
    team_elos = build_elo_from_games(past_games)

    windows = _three_day_windows(sim_start, sim_end)
    batch_results = []
    game_results: list[dict] = []
    total_correct = 0
    total_evaluated = 0
    total_elo_correct = 0
    new_games_for_finetune: list[dict] = []  # Accumulate over last 1-2 windows when checkpoint_dir

    for window_i, (start, day2, end) in enumerate(windows):
        # Walk-forward: fine-tune every window (every 3 days)
        if walkforward:
            past_games = _past_games_before(start)
            if window_i > 0:
                if checkpoint_dir is not None:
                    # Incremental fine-tune on new games (isolated; never touches data/checkpoints)
                    raw = _load_all_training_games()
                    if raw.empty:
                        pass
                    else:
                        keys = {(g["game_date"], g["home_team_abbr"], g["away_team_abbr"]) for g in new_games_for_finetune}
                        mask = raw.apply(
                            lambda row: (str(row["game_date"])[:10], str(row.get("home_team_abbr", "")), str(row.get("away_team_abbr", ""))) in keys,
                            axis=1,
                        )
                        new_games_df = raw.loc[mask].sort_values("game_date").reset_index(drop=True)
                        ensemble_arg = ensemble if use_ensemble else None
                        _fine_tune_on_new_games(new_games_df, checkpoint_dir, ensemble=ensemble_arg)
                        if not use_ensemble:
                            model = load_model(_get_model_path_in_dir(checkpoint_dir))
                            scaler = utils.load_scaler(_get_scaler_path_in_dir(checkpoint_dir))
                    new_games_for_finetune = []
                else:
                    res_state = _load_or_train_model(start)
                    if res_state:
                        team_history, h2h_residuals = res_state
            team_elos = build_elo_from_games(past_games)

        window_dates = {start, day2, end}
        window_games = [g for g in games_all if g["game_date"] in window_dates]
        if not window_games:
            batch_results.append({"window": f"{start} to {end}", "correct": 0, "total": 0, "accuracy": None})
            print(f"Window {start} to {end}: 0 games (skip)")
            continue

        # Build features from past games only (expanding when walkforward)
        window_past = _past_games_before(start) if walkforward else past_games
        X = build_features_for_inference(window_games, window_past)
        if len(X) == 0:
            batch_results.append({"window": f"{start} to {end}", "correct": 0, "total": 0, "accuracy": None})
            print(f"Window {start} to {end}: 0 feature rows (skip)")
            continue

        if use_ensemble:
            X_residual = build_residual_features_for_inference(
                window_games, team_history, h2h_residuals
            )
            probs = ensemble.predict(X.astype(np.float64), X_residual=X_residual)
        else:
            X_scaled = scaler.transform(X)
            probs = predict(model, X_scaled.astype(np.float32))

        correct = 0
        elo_correct = 0
        evaluated = 0
        for i, game in enumerate(window_games):
            if not _has_result(game):
                continue
            evaluated += 1
            gd = game["game_date"]
            home_id = game["home_team_id"]
            away_id = game["away_team_id"]
            home_abbr = game["home_team_abbr"]
            away_abbr = game["away_team_abbr"]
            # Model prediction
            p = float(probs[i]) if i < len(probs) else 0.5
            pred_winner = "home" if p >= config.HOME_WIN_THRESHOLD else "away"
            actual = _actual_winner(game)
            is_correct = pred_winner == actual
            if is_correct:
                correct += 1
            game_results.append({
                "game_date": gd,
                "home_abbr": home_abbr,
                "away_abbr": away_abbr,
                "P_home_win": round(p, 4),
                "predicted_winner": home_abbr if pred_winner == "home" else away_abbr,
                "actual_winner": "home" if actual == "home" else "away",
                "actual_winner_abbr": home_abbr if actual == "home" else away_abbr,
                "correct": is_correct,
            })
            if checkpoint_dir is not None and walkforward:
                new_games_for_finetune.append(game)
            # ELO baseline: pick home if home_elo > away_elo (using ELO before this game)
            home_elo = _get_elo_before(team_elos.get(home_id, []), gd)
            away_elo = _get_elo_before(team_elos.get(away_id, []), gd)
            elo_pred_winner = "home" if home_elo > away_elo else "away"
            if elo_pred_winner == actual:
                elo_correct += 1

        # Update residual state with this window's results (for next window)
        if use_ensemble and evaluated > 0:
            inds = [i for i, g in enumerate(window_games) if _has_result(g)]
            window_df = pd.DataFrame([window_games[i] for i in inds])
            y_window = np.array(
                [1 if _actual_winner(window_games[i]) == "home" else 0 for i in inds],
                dtype=np.float64,
            )
            p_str_w = ensemble.submodels["strength"].predict(X.astype(np.float64))
            p_ctx_w = ensemble.submodels["context"].predict(X.astype(np.float64))
            p_eff_w = ensemble.submodels["efficiency"].predict(X.astype(np.float64))
            update_residual_state(
                team_history, h2h_residuals,
                window_df, y_window,
                p_str_w[inds], p_ctx_w[inds], p_eff_w[inds],
            )

        total_correct += correct
        total_elo_correct += elo_correct
        total_evaluated += evaluated
        acc = (correct / evaluated) if evaluated else None
        batch_results.append({"window": f"{start} to {end}", "correct": correct, "total": evaluated, "accuracy": acc})
        pct = f"{100 * acc:.1f}%" if acc is not None else "N/A"
        print(f"Window {start} to {end}: {correct}/{evaluated} = {pct}")

    overall_acc = (total_correct / total_evaluated) if total_evaluated else None
    elo_baseline_acc = (total_elo_correct / total_evaluated) if total_evaluated else None
    print(f"\nOverall (model): {total_correct}/{total_evaluated} = {100 * overall_acc:.1f}%" if overall_acc is not None else "Overall: no games with results.")
    if elo_baseline_acc is not None:
        print(f"Overall (ELO baseline): {total_elo_correct}/{total_evaluated} = {100 * elo_baseline_acc:.1f}%")

    # Team ELO rank as of sim_start (before simulation window)
    team_rating: dict[int, float] = {}
    for tid in TEAM_ID_TO_ABBR_AND_NAME:
        team_rating[tid] = _get_elo_before(team_elos.get(tid, []), sim_start)
    sorted_teams = sorted(team_rating.items(), key=lambda x: -x[1])
    elo_rank = [
        {"rank": r, "team": get_team_abbr(tid), "elo": round(elo, 1)}
        for r, (tid, elo) in enumerate(sorted_teams, 1)
    ]
    print(f"\nTeam ELO rank (as of {sim_start}, data before simulation):")
    for row in elo_rank[:10]:
        print(f"  {row['rank']:2}. {row['team']}  {row['elo']:.1f}")
    print("  ...")
    for row in elo_rank[-5:]:
        print(f"  {row['rank']:2}. {row['team']}  {row['elo']:.1f}")

    return {
        "batch_results": batch_results,
        "game_results": game_results,
        "total_correct": total_correct,
        "total_evaluated": total_evaluated,
        "overall_accuracy": overall_acc,
        "elo_baseline_correct": total_elo_correct,
        "elo_baseline_accuracy": elo_baseline_acc,
        "elo_rank": elo_rank,
    }
