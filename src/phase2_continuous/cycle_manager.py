"""
Phase 2: Evaluate -> Retrain -> Schedule -> Predict.

Loads last predictions, evaluates vs actuals from data/raw/, optionally fine-tunes
on new results, fetches next N days schedule (7 default, fallback 6..3), predicts, and writes a report to TRAINING RESULT.
"""

import logging
import os
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src import utils
from src.phase1_build.features import build_elo_from_games, build_features_for_inference, build_features_for_training
from src.phase1_build.residual_model import (
    build_residual_state_from_past,
    build_residual_features_for_inference,
)
from src.phase1_build.network import load_model, predict, save_model, train_model
from src.phase1_build.runner import MODEL_V0_PATH, PREDICTIONS_PATH, SCALER_PATH, _load_all_training_games
from src.phase2_continuous.evaluator import evaluate_predictions
from src.phase2_continuous.fetch_evaluation_results import refresh_raw_for_evaluation_inter
from src.phase2_continuous.reporting import (
    compute_elo_change_summary,
    get_latest_training_report_filename,
    write_cycle_and_prediction_report,
)
from src.phase2_continuous.schedule_helper import fetch_schedule_with_fallback
from src.team_lookup import TEAM_ID_TO_ABBR_AND_NAME, get_team_abbr

logger = logging.getLogger(__name__)

MODEL_LATEST_PATH = os.path.join(config.CHECKPOINTS_DIR, "model_latest.pth")


def _ensemble_available() -> bool:
    """True if stacking ensemble checkpoints exist (meta_model + submodels)."""
    meta_path = os.path.join(config.CHECKPOINTS_DIR, "meta_model.pkl")
    if not os.path.isfile(meta_path):
        return False
    for name in ("strength", "context", "efficiency"):
        sub_path = os.path.join(config.CHECKPOINTS_DIR, f"submodel_{name}.pth")
        if not os.path.isfile(sub_path):
            return False
    return True


def _get_elo_rank(past_games: pd.DataFrame, cutoff_date: str) -> list[dict[str, Any]]:
    """Build 30-team ELO rank as of cutoff_date from past_games. Returns list of {rank, team, elo}."""
    from src.phase1_build.features import _get_elo_before

    team_elos = build_elo_from_games(past_games)
    team_rating: dict[int, float] = {}
    for tid in TEAM_ID_TO_ABBR_AND_NAME:
        team_rating[tid] = _get_elo_before(team_elos.get(tid, []), cutoff_date)
    sorted_teams = sorted(team_rating.items(), key=lambda x: -x[1])
    return [
        {"rank": r, "team": get_team_abbr(tid), "elo": round(elo, 1)}
        for r, (tid, elo) in enumerate(sorted_teams, 1)
    ]


def _load_raw_games() -> pd.DataFrame:
    """Load all raw games (same logic as runner)."""
    all_dfs = []
    for season in config.SEASONS:
        path = config.get_raw_games_path(season)
        if not os.path.isfile(path):
            continue
        df = utils.read_games_csv(path)
        if df.empty:
            continue
        all_dfs.append(df)
    if not all_dfs:
        return pd.DataFrame()
    combined = pd.concat(all_dfs, ignore_index=True)
    if "game_date" in combined.columns:
        combined["game_date"] = pd.to_datetime(combined["game_date"]).dt.strftime("%Y-%m-%d")
    return combined.sort_values("game_date").reset_index(drop=True)


def _get_model_path() -> str:
    """Path to load: model_latest if exists, else model_v0."""
    if os.path.isfile(MODEL_LATEST_PATH):
        return MODEL_LATEST_PATH
    return MODEL_V0_PATH


def run_cycle(from_date: datetime | None = None) -> dict[str, Any]:
    """
    Phase 2 cycle: evaluate last predictions -> retrain (if new results) -> schedule next N days (7 default) -> predict -> report.

    from_date: First day of the prediction window (default: today). E.g. datetime(2026, 2, 8) for Feb 8.
    """
    from_date = from_date or datetime.now()
    start_str = from_date.strftime("%Y-%m-%d")

    # 0. Ensure raw has results for prediction-window dates (fetch from NBA API)
    n_refreshed = refresh_raw_for_evaluation_inter(PREDICTIONS_PATH)
    if n_refreshed > 0:
        logger.info("Refreshed %d game(s) into data/raw/ for evaluation.", n_refreshed)

    # 1. Evaluate last predictions
    eval_result = evaluate_predictions(PREDICTIONS_PATH)
    accuracy = eval_result.get("accuracy")
    total_eval = eval_result.get("total", 0)
    correct_eval = eval_result.get("correct", 0)
    results = eval_result.get("results", [])
    total_predictions_in_file = eval_result.get("total_predictions_in_file", 0)

    if total_eval > 0:
        logger.info("Evaluation: %d/%d = %.1f%%", correct_eval, total_eval, (accuracy or 0) * 100)

    # 2. Retrain on new results (if we have any)
    n_new_games = 0
    raw = _load_raw_games()
    utils.ensure_dir(config.CHECKPOINTS_DIR)
    model_path = _get_model_path()
    has_ensemble = _ensemble_available()
    has_single_model = os.path.isfile(model_path) and os.path.isfile(SCALER_PATH)
    if not has_ensemble and not has_single_model:
        raise FileNotFoundError(
            f"Neither ensemble nor single model found. Run Phase 1 (and optionally --ensemble) first."
        )

    if results and not raw.empty and has_single_model:
        # New games: raw rows matching (game_date, home_team_abbr, away_team_abbr) from evaluation
        keys = {(r["game_date"], r["home"], r["away"]) for r in results}
        mask = raw.apply(
            lambda row: (str(row["game_date"])[:10], str(row.get("home_team_abbr", "")), str(row.get("away_team_abbr", ""))) in keys,
            axis=1,
        )
        new_games = raw.loc[mask].sort_values("game_date").reset_index(drop=True)
        if not new_games.empty:
            min_new = str(new_games["game_date"].min())[:10]
            past_games = raw[raw["game_date"] < min_new].sort_values("game_date").reset_index(drop=True)
            all_games = pd.concat([past_games, new_games], ignore_index=True).sort_values("game_date").reset_index(drop=True)
            X, y = build_features_for_training(all_games)
            n_new = len(new_games)
            X_new = X[-n_new:]
            y_new = y[-n_new:]
            scaler = utils.load_scaler(SCALER_PATH)
            X_new_scaled = scaler.transform(X_new)
            model = load_model(model_path)
            train_model(
                model,
                X_new_scaled.astype(np.float32),
                y_new,
                epochs=config.FINE_TUNE_EPOCHS,
                batch_size=min(config.BATCH_SIZE, len(y_new)),
                lr=config.FINE_TUNE_LR,
            )
            save_model(model, MODEL_LATEST_PATH)
            date_suffix = datetime.now().strftime("%Y%m%d")
            save_model(model, os.path.join(config.CHECKPOINTS_DIR, f"model_v{date_suffix}.pth"))
            logger.info("Fine-tuned on %d new games; saved model_latest.pth and model_v%s.pth", n_new, date_suffix)
            n_new_games = n_new

    # 3. Schedule: local CSV first, then China/API fallback (try 3 days, fallback 2..1 if empty)
    upcoming, n_used = fetch_schedule_with_fallback(from_date)
    day_labels = ", ".join(str((from_date + timedelta(days=i)).day) for i in range(n_used))
    month_abbr = from_date.strftime("%b")
    window_str = f"{n_used} days from {start_str} ({month_abbr} {day_labels})"
    if not upcoming:
        logger.warning("No upcoming games for %s; writing report with empty predictions.", window_str)

    # 4. Predict
    past_games = _load_all_training_games()
    predictions_list: list[dict[str, Any]] = []
    if upcoming and not past_games.empty:
        X = build_features_for_inference(upcoming, past_games)
        if has_ensemble:
            from src.phase1_build.ensemble import StackingEnsemble
            ensemble = StackingEnsemble()
            ensemble.load(config.CHECKPOINTS_DIR)
            X_past, y_past = build_features_for_training(past_games)
            p_str_past = ensemble.submodels["strength"].predict(X_past)
            p_ctx_past = ensemble.submodels["context"].predict(X_past)
            p_eff_past = ensemble.submodels["efficiency"].predict(X_past)
            team_history, h2h_residuals = build_residual_state_from_past(
                past_games, y_past, p_str_past, p_ctx_past, p_eff_past
            )
            X_residual = build_residual_features_for_inference(
                upcoming, team_history, h2h_residuals
            )
            probs = ensemble.predict(X.astype(np.float64), X_residual=X_residual)
        else:
            model = load_model(_get_model_path())
            scaler = utils.load_scaler(SCALER_PATH)
            X_scaled = scaler.transform(X)
            probs = predict(model, X_scaled.astype(np.float32))
        for i, game in enumerate(upcoming):
            p = float(probs[i]) if i < len(probs) else 0.5
            winner = game["home_team_abbr"] if p >= config.HOME_WIN_THRESHOLD else game["away_team_abbr"]
            predictions_list.append({
                "game_date": game["game_date"],
                "home": game["home_team_abbr"],
                "away": game["away_team_abbr"],
                "P_home_win": round(p, 4),
                "predicted_winner": winner,
            })
        out_df = pd.DataFrame(predictions_list)
        out_df.to_csv(PREDICTIONS_PATH, index=False)
        logger.info("Predictions written to %s", PREDICTIONS_PATH)
        for g in predictions_list:
            print(f"{g['game_date']} | {g['away']} @ {g['home']} | P(home)={g['P_home_win']:.2%} -> {g['predicted_winner']}")

    # 5. ELO rank (as of from_date) for report
    cutoff = from_date.strftime("%Y-%m-%d")
    past_for_elo = raw[raw["game_date"] < cutoff] if not raw.empty else _load_all_training_games()
    if past_for_elo.empty:
        past_for_elo = _load_all_training_games()
    elo_rank = _get_elo_rank(past_for_elo, cutoff) if not past_for_elo.empty else []

    # 6. Combined report (cycle summary + prediction result); dated file kept, prediction_latest.md updated
    last_training_ref = get_latest_training_report_filename()
    accuracy_dict = {}
    if accuracy is not None:
        accuracy_dict = {
            "model_accuracy": accuracy,
            "evaluated_correct": correct_eval,
            "evaluated_total": total_eval,
        }
    elo_change_summary = compute_elo_change_summary(elo_rank) if elo_rank else None
    report_path = write_cycle_and_prediction_report(
        run_datetime=datetime.now(),
        evaluation_correct=correct_eval if total_eval > 0 else None,
        evaluation_total=total_eval,
        evaluation_accuracy=accuracy if accuracy is not None else None,
        total_predictions_in_file=total_predictions_in_file,
        retrain_n_games=n_new_games,
        preparation_note=f"Schedule: next {n_used} days from {start_str} (local CSV / API).",
        prediction_window=window_str,
        n_games_predicted=len(predictions_list),
        games_predicted=predictions_list,
        last_training_ref=last_training_ref,
        accuracy=accuracy_dict if accuracy_dict else None,
        elo_rank=elo_rank if elo_rank else None,
        elo_rank_change_summary=elo_change_summary,
        predictions_path=PREDICTIONS_PATH,
        model_path=_get_model_path(),
    )
    logger.info("Cycle and prediction report written to %s", report_path)

    return {
        "evaluation_accuracy": accuracy,
        "evaluation_total": total_eval,
        "evaluation_correct": correct_eval,
        "predictions": predictions_list,
        "report_path": report_path,
    }
