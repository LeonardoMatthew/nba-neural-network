"""
Phase 2 China version: Evaluate -> Retrain -> Schedule (China only) -> Predict.

Same flow as cycle_manager but: (1) optionally refresh data/raw/ via run_china_ingest at start;
(2) fetch next N days (7 default, fallback to 6..3) from schedule_helper_chineseversion only (no ScheduleScraper).
"""

import logging
import os
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src import utils
from src.config_china import CHINA_REFRESH_RAW_BEFORE_CYCLE
from src.phase1_build.features import build_elo_from_games, build_features_for_inference, build_features_for_training
from src.phase1_build.network import load_model, predict, save_model, train_model
from src.phase1_build.runner import MODEL_V0_PATH, PREDICTIONS_PATH, SCALER_PATH, _load_all_training_games
from src.phase2_continuous.evaluator import evaluate_predictions, log_predictions_missing_in_raw
from src.phase2_continuous.fetch_evaluation_results import refresh_raw_for_evaluation
from src.evaluation_metrics import compute_full_metrics
from src.phase2_continuous.reporting import (
    compute_elo_change_summary,
    get_latest_training_report_filename,
    write_cycle_and_prediction_report,
)
from src.phase2_continuous.schedule_helper_chineseversion import fetch_schedule_with_fallback
from src.team_lookup import TEAM_ID_TO_ABBR_AND_NAME, get_team_abbr

logger = logging.getLogger(__name__)

MODEL_LATEST_PATH = os.path.join(config.CHECKPOINTS_DIR, "model_latest.pth")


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
    Phase 2 cycle China version: optionally refresh raw -> evaluate -> retrain -> schedule (China only) -> predict -> report.
    """
    from_date = from_date or datetime.now()
    start_str = from_date.strftime("%Y-%m-%d")

    # 0. Optional: refresh data/raw/ via China ingest so evaluation has latest results
    if CHINA_REFRESH_RAW_BEFORE_CYCLE:
        try:
            from src.phase0_ingest.phase0_ingest_chineseversion import run_china_ingest
            run_china_ingest(date_to_iso=config.get_today_iso())
            logger.info("China version: refreshed data/raw/ via China ingest.")
        except Exception as e:
            logger.warning("China version: refresh raw failed (continuing): %s", e)

    # 0. Ensure raw has results for prediction-window dates (fetch from China)
    n_refreshed = refresh_raw_for_evaluation(PREDICTIONS_PATH)
    if n_refreshed > 0:
        logger.info("Refreshed %d game(s) into data/raw/ for evaluation.", n_refreshed)

    # 1. Optional validation: log predictions that have no result in raw (future or missing)
    log_predictions_missing_in_raw(PREDICTIONS_PATH)

    # 2. Evaluate last predictions
    eval_result = evaluate_predictions(PREDICTIONS_PATH)
    accuracy = eval_result.get("accuracy")
    total_eval = eval_result.get("total", 0)
    correct_eval = eval_result.get("correct", 0)
    results = eval_result.get("results", [])
    total_predictions_in_file = eval_result.get("total_predictions_in_file", 0)

    if total_eval > 0:
        logger.info("Evaluation: %d/%d = %.1f%%", correct_eval, total_eval, (accuracy or 0) * 100)

    # Build list of games that had no result in raw (for report "missing" section)
    missing_games: list[dict[str, Any]] = []
    if total_predictions_in_file > total_eval and os.path.isfile(PREDICTIONS_PATH):
        try:
            pred_df = pd.read_csv(PREDICTIONS_PATH)
            pred_df["game_date"] = pd.to_datetime(pred_df["game_date"]).dt.strftime("%Y-%m-%d")
            results_keys = {(r["game_date"], r["home"], r["away"]) for r in results}
            for _, row in pred_df.iterrows():
                gd = str(row["game_date"])[:10]
                home = str(row["home"]).strip()
                away = str(row["away"]).strip()
                if (gd, home, away) not in results_keys:
                    missing_games.append({
                        "game_date": gd,
                        "home": home,
                        "away": away,
                        "predicted_winner": str(row.get("predicted_winner", "")).strip(),
                    })
        except Exception as e:
            logger.debug("Could not build missing-games list: %s", e)

    # 3. Retrain on new results (if we have any)
    n_new_games = 0
    raw = _load_raw_games()
    utils.ensure_dir(config.CHECKPOINTS_DIR)
    model_path = _get_model_path()
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}. Run Phase 1 first.")
    if not os.path.isfile(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}. Run Phase 1 first.")

    if results and not raw.empty:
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

    # 4. Schedule: China version only (try 3 days, fallback 2..1 if empty)
    upcoming, n_used = fetch_schedule_with_fallback(from_date)
    day_labels = ", ".join(str((from_date + timedelta(days=i)).day) for i in range(n_used))
    month_abbr = from_date.strftime("%b")
    window_str = f"{n_used} days from {start_str} ({month_abbr} {day_labels})"
    if not upcoming:
        logger.warning("China version: No upcoming games for %s; writing report with empty predictions.", window_str)

    # 5. Predict
    past_games = _load_all_training_games()
    predictions_list: list[dict[str, Any]] = []
    if upcoming and not past_games.empty:
        model = load_model(_get_model_path())
        scaler = utils.load_scaler(SCALER_PATH)
        X = build_features_for_inference(upcoming, past_games)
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

    # 6. ELO rank (as of from_date) for report
    cutoff = from_date.strftime("%Y-%m-%d")
    past_for_elo = raw[raw["game_date"] < cutoff] if not raw.empty else _load_all_training_games()
    if past_for_elo.empty:
        past_for_elo = _load_all_training_games()
    elo_rank = _get_elo_rank(past_for_elo, cutoff) if not past_for_elo.empty else []

    # 7. Full metrics (calibration, Brier, log loss) when we have evaluation results with probs
    detailed_metrics = None
    if results and total_eval > 0 and any(r.get("P_home_win") is not None for r in results):
        try:
            y_true = np.array([1 if r["actual_winner"] == "home" else 0 for r in results], dtype=np.float64)
            y_prob = np.array([float(r.get("P_home_win", 0.5)) for r in results], dtype=np.float64)
            detailed_metrics = compute_full_metrics(y_true, y_prob)
        except Exception as e:
            logger.debug("Could not compute full metrics: %s", e)

    # 8. Combined report (cycle summary + prediction result); dated file kept, prediction_latest.md updated
    last_training_ref = get_latest_training_report_filename()
    accuracy_dict = {}
    if accuracy is not None:
        accuracy_dict = {
            "model_accuracy": accuracy,
            "evaluated_correct": correct_eval,
            "evaluated_total": total_eval,
        }
    elo_change_summary = compute_elo_change_summary(elo_rank) if elo_rank else None
    today_str = datetime.now().strftime("%Y-%m-%d")
    last_day_str = (from_date + timedelta(days=n_used - 1)).strftime("%Y-%m-%d")
    use_hoopr_past = last_day_str < today_str
    preparation_note = (
        "Schedule: hoopR-derived (single source for schedule + results)."
        if use_hoopr_past
        else f"Schedule: next {n_used} days from {start_str} (China: hoopR parquet / local CSV / China URL)."
    )
    if CHINA_REFRESH_RAW_BEFORE_CYCLE:
        preparation_note = "Refreshed data/raw/ via China ingest. " + preparation_note
    report_path = write_cycle_and_prediction_report(
        run_datetime=datetime.now(),
        evaluation_correct=correct_eval if total_eval > 0 else None,
        evaluation_total=total_eval,
        evaluation_accuracy=accuracy if accuracy is not None else None,
        total_predictions_in_file=total_predictions_in_file,
        retrain_n_games=n_new_games,
        preparation_note=preparation_note,
        prediction_window=window_str,
        n_games_predicted=len(predictions_list),
        games_predicted=predictions_list,
        last_training_ref=last_training_ref,
        accuracy=accuracy_dict if accuracy_dict else None,
        elo_rank=elo_rank if elo_rank else None,
        elo_rank_change_summary=elo_change_summary,
        predictions_path=PREDICTIONS_PATH,
        model_path=_get_model_path(),
        schedule_source="hoopR (single source for schedule + results)" if use_hoopr_past else None,
        detailed_metrics=detailed_metrics,
        missing_games=missing_games if missing_games else None,
    )
    logger.info("Cycle and prediction report written to %s", report_path)

    return {
        "evaluation_accuracy": accuracy,
        "evaluation_total": total_eval,
        "evaluation_correct": correct_eval,
        "predictions": predictions_list,
        "report_path": report_path,
    }
