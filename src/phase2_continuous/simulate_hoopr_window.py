"""
Feb 10-12 simulation: schedule and results from hoopR (single source).

Fetches schedule from hoopR, merges results into data/raw/, predicts and evaluates.

Also: Feb 13 until today simulation (run_simulate_feb13_until_today).
Also: Feb 13–18 and Feb 24 independent window (run_simulate_feb13_18_and_24).
"""

import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd

from src import config
from src import utils
from src.config_china import HOOPR_SCHEDULE_WINDOW_DATES
from src.phase1_build.features import build_features_for_inference
from src.phase1_build.network import load_model, predict
from src.phase1_build.runner import MODEL_V0_PATH, SCALER_PATH, _load_all_training_games
from src.phase2_continuous.cycle_manager_chineseversion import _get_elo_rank, _load_raw_games
from src.phase2_continuous.evaluator import evaluate_predictions
from src.phase2_continuous.fetch_evaluation_results import (
    fetch_results_from_china_for_dates,
    get_schedule_from_hoopr_for_dates,
    merge_results_into_raw,
)
from src.phase2_continuous.reporting import compute_elo_change_summary, write_cycle_and_prediction_report
from src.phase2_continuous.schedule_hoopr_schedule import get_schedule_from_hoopr_schedule

logger = logging.getLogger(__name__)

# Predictions path for this simulation (temp file)
SIM_PREDICTIONS_PATH = os.path.join(config.CHECKPOINTS_DIR, "predictions_feb10_12_sim.csv")
SIM_PREDICTIONS_PATH_FEB13_TODAY = os.path.join(config.CHECKPOINTS_DIR, "predictions_feb13_today_sim.csv")
SIM_PREDICTIONS_PATH_FEB13_18_AND_24 = os.path.join(config.CHECKPOINTS_DIR, "predictions_feb13_18_and_24_sim.csv")
SIM_PREDICTIONS_PATH_DATERANGE = os.path.join(config.CHECKPOINTS_DIR, "predictions_sim_daterange.csv")

# Fixed date set for standalone Feb 13–18 and Feb 24 simulation
WINDOW_DATES_FEB13_18_AND_24 = {
    "2026-02-13", "2026-02-14", "2026-02-15", "2026-02-16",
    "2026-02-17", "2026-02-18", "2026-02-24",
}


def _get_model_path() -> str:
    """Prefer model_latest, else model_v0."""
    latest = os.path.join(config.CHECKPOINTS_DIR, "model_latest.pth")
    if os.path.isfile(latest):
        return latest
    return MODEL_V0_PATH


def _get_games_for_date(date_str: str) -> list[dict]:
    """
    Get games for a single date: team_box first (schedule + results), then schedule parquet fallback.
    When team_box has no rows for that date, use nba_schedule parquet so we can still predict.
    """
    games = get_schedule_from_hoopr_for_dates({date_str})
    if games:
        return games
    fallback = get_schedule_from_hoopr_schedule({date_str})
    if fallback:
        logger.info("No team_box for %s; using schedule parquet for games", date_str)
        return fallback
    return []


def run_simulate_feb() -> dict:
    """
    Run Feb 10-12 simulation: hoopR schedule -> merge raw -> predict -> evaluate.
    Returns dict with correct, total, accuracy.
    """
    window_dates = set(HOOPR_SCHEDULE_WINDOW_DATES)

    # 1. Fetch schedule from hoopR
    games = get_schedule_from_hoopr_for_dates(window_dates)
    if not games:
        raise RuntimeError(
            f"No games from hoopR for {sorted(window_dates)}. "
            "Ensure hoopR parquet has data for Feb 10-12."
        )

    # 2. Fetch results and merge into raw
    new_games = fetch_results_from_china_for_dates(window_dates)
    if not new_games.empty:
        merge_results_into_raw(new_games, "2025-26")

    # 3. Load model and scaler
    model_path = _get_model_path()
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}. Run Phase 1 first.")
    if not os.path.isfile(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}. Run Phase 1 first.")

    model = load_model(model_path)
    scaler = utils.load_scaler(SCALER_PATH)
    past_games = _load_all_training_games()
    if past_games.empty:
        raise ValueError("No training games in data/raw/. Run Phase 0 first.")

    # 4. Build features and predict
    X = build_features_for_inference(games, past_games)
    if len(X) == 0:
        raise ValueError("No feature rows for Feb 10-12 games.")
    X_scaled = scaler.transform(X)
    probs = predict(model, X_scaled.astype(np.float32))

    # 5. Write predictions CSV
    utils.ensure_dir(config.CHECKPOINTS_DIR)
    predictions_list = []
    for i, game in enumerate(games):
        p = float(probs[i]) if i < len(probs) else 0.5
        winner = game["home_team_abbr"] if p >= config.HOME_WIN_THRESHOLD else game["away_team_abbr"]
        predictions_list.append({
            "game_date": game["game_date"],
            "home": game["home_team_abbr"],
            "away": game["away_team_abbr"],
            "P_home_win": round(p, 4),
            "predicted_winner": winner,
        })

    pd.DataFrame(predictions_list).to_csv(SIM_PREDICTIONS_PATH, index=False)

    # 6. Evaluate
    eval_result = evaluate_predictions(SIM_PREDICTIONS_PATH)
    correct = eval_result.get("correct", 0)
    total = eval_result.get("total", 0)
    accuracy = eval_result.get("accuracy")

    # 7. Print result
    if total > 0 and accuracy is not None:
        print(f"\n{correct} correct out of {total} ({100 * accuracy:.1f}% accuracy)")
    else:
        print(f"\n{correct} correct out of {total} (no games with results to evaluate)")

    return {"correct": correct, "total": total, "accuracy": accuracy}


def run_simulate_feb13_until_today() -> dict:
    """
    Run simulation Feb 13, 2026 through today by day (one cycle per day): hoopR schedule + results ->
    merge raw -> predict (no future leakage) -> evaluate per day -> collect cycle summaries ->
    ELO -> write cycle report with each cycle summary and final summary to TRAINING RESULT.
    Returns dict with report_path, correct, total, accuracy.
    """
    today_str = config.get_today_iso()
    start_str = "2026-02-13"

    # 1. Build window_dates (Feb 13 through today, inclusive), sorted
    try:
        dr = pd.date_range(start=start_str, end=today_str, freq="D")
        window_dates = set(d.strftime("%Y-%m-%d") for d in dr)
    except Exception:
        window_dates = set()
    if start_str > today_str:
        window_dates = set()

    if not window_dates:
        msg = (
            f"No dates in window (start={start_str}, today={today_str}). "
            "Simulation window is empty."
        )
        print(msg)
        return {"report_path": None, "correct": 0, "total": 0, "accuracy": None}

    sorted_dates = sorted(window_dates)

    # Ensure we have past games before the window (for first day)
    raw = _load_raw_games()
    past_before_start = raw[raw["game_date"] < start_str].reset_index(drop=True) if not raw.empty else pd.DataFrame()
    if past_before_start.empty:
        fallback = _load_all_training_games()
        past_before_start = fallback[fallback["game_date"] < start_str].reset_index(drop=True)
    if past_before_start.empty:
        raise ValueError(
            f"No training games before {start_str} in data/raw/. Run Phase 0 first."
        )

    model_path = _get_model_path()
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}. Run Phase 1 first.")
    if not os.path.isfile(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}. Run Phase 1 first.")

    model = load_model(model_path)
    scaler = utils.load_scaler(SCALER_PATH)
    utils.ensure_dir(config.CHECKPOINTS_DIR)

    cycle_summaries = []
    all_predictions = []

    for D in sorted_dates:
        # Fetch results for this day and merge so raw has D for evaluation
        new_games = fetch_results_from_china_for_dates({D})
        if not new_games.empty:
            merge_results_into_raw(new_games, "2025-26")

        raw = _load_raw_games()
        past_games = raw[raw["game_date"] < D].reset_index(drop=True) if not raw.empty else pd.DataFrame()
        if past_games.empty:
            past_games = past_before_start

        games_d = _get_games_for_date(D)
        if not games_d:
            cycle_summaries.append({
                "date": D,
                "correct": 0,
                "total": 0,
                "accuracy": None,
                "n_games": 0,
            })
            continue

        X = build_features_for_inference(games_d, past_games)
        if len(X) == 0:
            cycle_summaries.append({
                "date": D,
                "correct": 0,
                "total": 0,
                "accuracy": None,
                "n_games": len(games_d),
            })
            continue

        X_scaled = scaler.transform(X)
        probs = predict(model, X_scaled.astype(np.float32))

        predictions_list_d = []
        for i, game in enumerate(games_d):
            p = float(probs[i]) if i < len(probs) else 0.5
            winner = game["home_team_abbr"] if p >= config.HOME_WIN_THRESHOLD else game["away_team_abbr"]
            predictions_list_d.append({
                "game_date": game["game_date"],
                "home": game["home_team_abbr"],
                "away": game["away_team_abbr"],
                "P_home_win": round(p, 4),
                "predicted_winner": winner,
            })
        all_predictions.extend(predictions_list_d)

        # Write this day's predictions so evaluator sees only day D
        pd.DataFrame(predictions_list_d).to_csv(SIM_PREDICTIONS_PATH_FEB13_TODAY, index=False)
        eval_result = evaluate_predictions(SIM_PREDICTIONS_PATH_FEB13_TODAY)
        c = eval_result.get("correct", 0)
        t = eval_result.get("total", 0)
        acc = eval_result.get("accuracy")
        cycle_summaries.append({
            "date": D,
            "correct": c,
            "total": t,
            "accuracy": acc,
            "n_games": len(games_d),
        })

    # Final summary
    total_correct = sum(s["correct"] for s in cycle_summaries)
    total_evaluated = sum(s["total"] for s in cycle_summaries)
    overall_accuracy = (total_correct / total_evaluated) if total_evaluated else None
    final_summary = {
        "total_correct": total_correct,
        "total_evaluated": total_evaluated,
        "overall_accuracy": overall_accuracy,
    }

    # Write full predictions CSV
    pd.DataFrame(all_predictions).to_csv(SIM_PREDICTIONS_PATH_FEB13_TODAY, index=False)

    # ELO as of today (raw already has all merged data from loop)
    raw = _load_raw_games()
    cutoff = today_str
    past_for_elo = raw[raw["game_date"] < cutoff] if not raw.empty else pd.DataFrame()
    elo_rank = _get_elo_rank(past_for_elo, cutoff) if not past_for_elo.empty else []
    elo_rank_change_summary = compute_elo_change_summary(elo_rank) if elo_rank else None

    n_days = len(window_dates)
    prediction_window = f"Feb 13 through {today_str} ({n_days} days)"
    accuracy_dict = None
    if overall_accuracy is not None and total_evaluated > 0:
        accuracy_dict = {
            "model_accuracy": overall_accuracy,
            "evaluated_correct": total_correct,
            "evaluated_total": total_evaluated,
        }

    run_dt = datetime.now()
    report_path = write_cycle_and_prediction_report(
        run_datetime=run_dt,
        evaluation_correct=total_correct if total_evaluated > 0 else None,
        evaluation_total=total_evaluated,
        evaluation_accuracy=overall_accuracy,
        total_predictions_in_file=len(all_predictions),
        retrain_n_games=0,
        preparation_note="Simulation: Feb 13 until today. Schedule and results from hoopR (single source).",
        prediction_window=prediction_window,
        n_games_predicted=len(all_predictions),
        games_predicted=all_predictions,
        last_training_ref=None,
        accuracy=accuracy_dict,
        elo_rank=elo_rank if elo_rank else None,
        elo_rank_change_summary=elo_rank_change_summary,
        predictions_path=SIM_PREDICTIONS_PATH_FEB13_TODAY,
        model_path=model_path,
        schedule_source="hoopR (single source for schedule + results)",
        cycle_summaries=cycle_summaries,
        final_summary=final_summary,
    )

    if total_evaluated > 0 and overall_accuracy is not None:
        print(f"\n{total_correct} correct out of {total_evaluated} ({100 * overall_accuracy:.1f}% accuracy)")
    else:
        print(f"\n{total_correct} correct out of {total_evaluated} (no games with results to evaluate)")
    print(f"Report written to {report_path}")

    return {
        "report_path": report_path,
        "correct": total_correct,
        "total": total_evaluated,
        "accuracy": overall_accuracy,
    }


def run_simulate_feb13_18_and_24() -> dict:
    """
    Run simulation for Feb 13–18 and Feb 24 only (independent window): hoopR schedule + results ->
    merge raw -> predict (no future leakage) -> evaluate per day -> collect cycle summaries ->
    ELO -> write cycle report to TRAINING RESULT.
    Returns dict with report_path, correct, total, accuracy.
    """
    start_str = "2026-02-13"
    cutoff_str = "2026-02-24"  # ELO computed up to last date in window
    window_dates = set(WINDOW_DATES_FEB13_18_AND_24)
    sorted_dates = sorted(window_dates)

    if not window_dates:
        print("Simulation window is empty.")
        return {"report_path": None, "correct": 0, "total": 0, "accuracy": None}

    # Ensure we have past games before the window (for first day)
    raw = _load_raw_games()
    past_before_start = raw[raw["game_date"] < start_str].reset_index(drop=True) if not raw.empty else pd.DataFrame()
    if past_before_start.empty:
        fallback = _load_all_training_games()
        past_before_start = fallback[fallback["game_date"] < start_str].reset_index(drop=True)
    if past_before_start.empty:
        raise ValueError(
            f"No training games before {start_str} in data/raw/. Run Phase 0 first."
        )

    model_path = _get_model_path()
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}. Run Phase 1 first.")
    if not os.path.isfile(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}. Run Phase 1 first.")

    model = load_model(model_path)
    scaler = utils.load_scaler(SCALER_PATH)
    utils.ensure_dir(config.CHECKPOINTS_DIR)

    cycle_summaries = []
    all_predictions = []

    for D in sorted_dates:
        # Fetch results for this day and merge so raw has D for evaluation
        new_games = fetch_results_from_china_for_dates({D})
        if not new_games.empty:
            merge_results_into_raw(new_games, "2025-26")

        raw = _load_raw_games()
        past_games = raw[raw["game_date"] < D].reset_index(drop=True) if not raw.empty else pd.DataFrame()
        if past_games.empty:
            past_games = past_before_start

        games_d = _get_games_for_date(D)
        if not games_d:
            cycle_summaries.append({
                "date": D,
                "correct": 0,
                "total": 0,
                "accuracy": None,
                "n_games": 0,
            })
            continue

        X = build_features_for_inference(games_d, past_games)
        if len(X) == 0:
            cycle_summaries.append({
                "date": D,
                "correct": 0,
                "total": 0,
                "accuracy": None,
                "n_games": len(games_d),
            })
            continue

        X_scaled = scaler.transform(X)
        probs = predict(model, X_scaled.astype(np.float32))

        predictions_list_d = []
        for i, game in enumerate(games_d):
            p = float(probs[i]) if i < len(probs) else 0.5
            winner = game["home_team_abbr"] if p >= config.HOME_WIN_THRESHOLD else game["away_team_abbr"]
            predictions_list_d.append({
                "game_date": game["game_date"],
                "home": game["home_team_abbr"],
                "away": game["away_team_abbr"],
                "P_home_win": round(p, 4),
                "predicted_winner": winner,
            })
        all_predictions.extend(predictions_list_d)

        # Write this day's predictions so evaluator sees only day D
        pd.DataFrame(predictions_list_d).to_csv(SIM_PREDICTIONS_PATH_FEB13_18_AND_24, index=False)
        eval_result = evaluate_predictions(SIM_PREDICTIONS_PATH_FEB13_18_AND_24)
        c = eval_result.get("correct", 0)
        t = eval_result.get("total", 0)
        acc = eval_result.get("accuracy")
        cycle_summaries.append({
            "date": D,
            "correct": c,
            "total": t,
            "accuracy": acc,
            "n_games": len(games_d),
        })

    # Final summary
    total_correct = sum(s["correct"] for s in cycle_summaries)
    total_evaluated = sum(s["total"] for s in cycle_summaries)
    overall_accuracy = (total_correct / total_evaluated) if total_evaluated else None
    final_summary = {
        "total_correct": total_correct,
        "total_evaluated": total_evaluated,
        "overall_accuracy": overall_accuracy,
    }

    # Write full predictions CSV
    pd.DataFrame(all_predictions).to_csv(SIM_PREDICTIONS_PATH_FEB13_18_AND_24, index=False)

    # ELO as of cutoff (last date in window; include games on cutoff date)
    raw = _load_raw_games()
    past_for_elo = raw[raw["game_date"] <= cutoff_str].reset_index(drop=True) if not raw.empty else pd.DataFrame()
    elo_rank = _get_elo_rank(past_for_elo, cutoff_str) if not past_for_elo.empty else []
    elo_rank_change_summary = compute_elo_change_summary(elo_rank) if elo_rank else None

    prediction_window = "Feb 13–18 and Feb 24 (7 days)"
    accuracy_dict = None
    if overall_accuracy is not None and total_evaluated > 0:
        accuracy_dict = {
            "model_accuracy": overall_accuracy,
            "evaluated_correct": total_correct,
            "evaluated_total": total_evaluated,
        }

    run_dt = datetime.now()
    report_path = write_cycle_and_prediction_report(
        run_datetime=run_dt,
        evaluation_correct=total_correct if total_evaluated > 0 else None,
        evaluation_total=total_evaluated,
        evaluation_accuracy=overall_accuracy,
        total_predictions_in_file=len(all_predictions),
        retrain_n_games=0,
        preparation_note="Simulation: Feb 13–18 and Feb 24 (independent window). Schedule and results from hoopR.",
        prediction_window=prediction_window,
        n_games_predicted=len(all_predictions),
        games_predicted=all_predictions,
        last_training_ref=None,
        accuracy=accuracy_dict,
        elo_rank=elo_rank if elo_rank else None,
        elo_rank_change_summary=elo_rank_change_summary,
        predictions_path=SIM_PREDICTIONS_PATH_FEB13_18_AND_24,
        model_path=model_path,
        schedule_source="hoopR (single source for schedule + results)",
        cycle_summaries=cycle_summaries,
        final_summary=final_summary,
    )

    if total_evaluated > 0 and overall_accuracy is not None:
        print(f"\n{total_correct} correct out of {total_evaluated} ({100 * overall_accuracy:.1f}% accuracy)")
    else:
        print(f"\n{total_correct} correct out of {total_evaluated} (no games with results to evaluate)")
    print(f"Report written to {report_path}")

    return {
        "report_path": report_path,
        "correct": total_correct,
        "total": total_evaluated,
        "accuracy": overall_accuracy,
    }


def run_simulate_date_range(
    start_date: str = "2026-02-26",
    end_date: str = "2026-03-03",
) -> dict:
    """
    Run simulation day-by-day from start_date to end_date (inclusive): hoopR schedule + results ->
    merge raw -> predict (no future leakage) -> evaluate per day -> collect per-game results.
    Returns dict with cycle_summaries, all_predictions, game_results (per-game with actual_winner, correct),
    total_correct, total_evaluated, overall_accuracy, elo_rank, model_path, for use in a custom report.
    """
    try:
        dr = pd.date_range(start=start_date, end=end_date, freq="D")
        window_dates = set(d.strftime("%Y-%m-%d") for d in dr)
    except Exception:
        window_dates = set()
    if start_date > end_date or not window_dates:
        logger.warning("Simulation date range empty: start=%s end=%s", start_date, end_date)
        return {
            "cycle_summaries": [],
            "all_predictions": [],
            "game_results": [],
            "total_correct": 0,
            "total_evaluated": 0,
            "overall_accuracy": None,
            "elo_rank": [],
            "model_path": None,
            "start_date": start_date,
            "end_date": end_date,
        }

    sorted_dates = sorted(window_dates)

    raw = _load_raw_games()
    past_before_start = raw[raw["game_date"] < start_date].reset_index(drop=True) if not raw.empty else pd.DataFrame()
    if past_before_start.empty:
        fallback = _load_all_training_games()
        past_before_start = fallback[fallback["game_date"] < start_date].reset_index(drop=True)
    if past_before_start.empty:
        raise ValueError(
            f"No training games before {start_date} in data/raw/. Run Phase 0 first."
        )

    model_path = _get_model_path()
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}. Run Phase 1 first.")
    if not os.path.isfile(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}. Run Phase 1 first.")

    model = load_model(model_path)
    scaler = utils.load_scaler(SCALER_PATH)
    utils.ensure_dir(config.CHECKPOINTS_DIR)

    cycle_summaries = []
    all_predictions = []
    game_results = []

    for D in sorted_dates:
        new_games = fetch_results_from_china_for_dates({D})
        if not new_games.empty:
            merge_results_into_raw(new_games, "2025-26")

        raw = _load_raw_games()
        past_games = raw[raw["game_date"] < D].reset_index(drop=True) if not raw.empty else pd.DataFrame()
        if past_games.empty:
            past_games = past_before_start

        games_d = _get_games_for_date(D)
        if not games_d:
            cycle_summaries.append({
                "date": D,
                "correct": 0,
                "total": 0,
                "accuracy": None,
                "n_games": 0,
            })
            continue

        X = build_features_for_inference(games_d, past_games)
        if len(X) == 0:
            cycle_summaries.append({
                "date": D,
                "correct": 0,
                "total": 0,
                "accuracy": None,
                "n_games": len(games_d),
            })
            continue

        X_scaled = scaler.transform(X)
        probs = predict(model, X_scaled.astype(np.float32))

        predictions_list_d = []
        for i, game in enumerate(games_d):
            p = float(probs[i]) if i < len(probs) else 0.5
            winner = game["home_team_abbr"] if p >= config.HOME_WIN_THRESHOLD else game["away_team_abbr"]
            predictions_list_d.append({
                "game_date": game["game_date"],
                "home": game["home_team_abbr"],
                "away": game["away_team_abbr"],
                "P_home_win": round(p, 4),
                "predicted_winner": winner,
            })
        all_predictions.extend(predictions_list_d)

        pd.DataFrame(predictions_list_d).to_csv(SIM_PREDICTIONS_PATH_DATERANGE, index=False)
        eval_result = evaluate_predictions(SIM_PREDICTIONS_PATH_DATERANGE)
        c = eval_result.get("correct", 0)
        t = eval_result.get("total", 0)
        acc = eval_result.get("accuracy")
        cycle_summaries.append({
            "date": D,
            "correct": c,
            "total": t,
            "accuracy": acc,
            "n_games": len(games_d),
        })

        results = eval_result.get("results", [])
        key_to_result = {(r["game_date"], r["home"], r["away"]): r for r in results}
        for pred in predictions_list_d:
            key = (str(pred["game_date"])[:10], pred["home"], pred["away"])
            r = key_to_result.get(key)
            if r is not None:
                game_results.append({
                    "game_date": key[0],
                    "home": pred["home"],
                    "away": pred["away"],
                    "P_home_win": pred["P_home_win"],
                    "predicted_winner": pred["predicted_winner"],
                    "actual_winner_abbr": r["actual_winner_abbr"],
                    "correct": r["correct"],
                })
            else:
                game_results.append({
                    "game_date": key[0],
                    "home": pred["home"],
                    "away": pred["away"],
                    "P_home_win": pred["P_home_win"],
                    "predicted_winner": pred["predicted_winner"],
                    "actual_winner_abbr": None,
                    "correct": None,
                })

    total_correct = sum(s["correct"] for s in cycle_summaries)
    total_evaluated = sum(s["total"] for s in cycle_summaries)
    overall_accuracy = (total_correct / total_evaluated) if total_evaluated else None

    pd.DataFrame(all_predictions).to_csv(SIM_PREDICTIONS_PATH_DATERANGE, index=False)

    raw = _load_raw_games()
    past_for_elo = raw[raw["game_date"] <= end_date].reset_index(drop=True) if not raw.empty else pd.DataFrame()
    elo_rank = _get_elo_rank(past_for_elo, end_date) if not past_for_elo.empty else []

    return {
        "cycle_summaries": cycle_summaries,
        "all_predictions": all_predictions,
        "game_results": game_results,
        "total_correct": total_correct,
        "total_evaluated": total_evaluated,
        "overall_accuracy": overall_accuracy,
        "elo_rank": elo_rank,
        "model_path": model_path,
        "start_date": start_date,
        "end_date": end_date,
    }
