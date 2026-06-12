"""
Phase 2: Write training and prediction result reports to TRAINING RESULT folder.

Each training or prediction run produces one markdown file with training summary,
accuracy, ELO rank, ELO rank change summary, and (for prediction) games predicted.
"""

import json
import os
from datetime import datetime
from typing import Any

from src import config
from src import utils

CUMULATIVE_STATS_PATH = os.path.join(config.CHECKPOINTS_DIR, "cumulative_stats.json")


def _load_cumulative_stats() -> dict[str, Any]:
    """Load cumulative stats.

    When USE_SQLITE is True, reads from the SQLite cumulative_stats table.
    Falls back to (or uses exclusively, when False) cumulative_stats.json.
    """
    if utils.USE_SQLITE:
        try:
            from src import db as _db
            row = _db.cumulative_stats_from_db()
            if row:
                total = row.get("total_predictions", 0)
                correct = row.get("total_correct", 0)
                return {
                    "total_predictions": total,
                    "total_correct": correct,
                    "cumulative_accuracy": correct / total if total > 0 else None,
                    "cycles_run": row.get("cycles_run", 0),
                }
        except Exception:
            pass  # fall through to JSON
    if not os.path.isfile(CUMULATIVE_STATS_PATH):
        return {"total_predictions": 0, "total_correct": 0, "cumulative_accuracy": None, "cycles_run": 0}
    try:
        with open(CUMULATIVE_STATS_PATH) as f:
            return json.load(f)
    except Exception:
        return {"total_predictions": 0, "total_correct": 0, "cumulative_accuracy": None, "cycles_run": 0}


def _save_cumulative_stats(correct: int, total: int) -> None:
    """Update cumulative stats with new evaluation results.

    Always writes cumulative_stats.json (backward compat).
    When USE_SQLITE is True, also writes to the SQLite cumulative_stats table.
    """
    stats = _load_cumulative_stats()
    stats["total_predictions"] = stats.get("total_predictions", 0) + total
    stats["total_correct"] = stats.get("total_correct", 0) + correct
    stats["cumulative_accuracy"] = stats["total_correct"] / stats["total_predictions"] if stats["total_predictions"] > 0 else None
    stats["cycles_run"] = stats.get("cycles_run", 0) + 1
    stats["last_updated"] = datetime.now().strftime("%Y-%m-%d")
    utils.ensure_dir(os.path.dirname(CUMULATIVE_STATS_PATH))
    with open(CUMULATIVE_STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)
    if utils.USE_SQLITE:
        try:
            from src import db as _db
            _db.cumulative_stats_to_db(correct, total)
        except Exception:
            pass


def _timestamp_str() -> str:
    """Return YYYYMMDD_HHMMSS for filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_previous_elo_snapshot() -> dict[str, dict[str, Any]] | None:
    """Load previous ELO snapshot (team -> {rank, elo}). Returns None if none."""
    path = os.path.join(config.TRAINING_RESULT_DIR, "elo_snapshot_latest.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _save_elo_snapshot(elo_rank: list[dict[str, Any]]) -> None:
    """Save current ELO rank for next run diff.

    Always writes elo_snapshot_latest.json (backward compat).
    When USE_SQLITE is True, also writes to the SQLite elo_ratings table.
    """
    _ensure_training_result_dirs()
    path = os.path.join(config.TRAINING_RESULT_DIR, "elo_snapshot_latest.json")
    data = {row.get("team", ""): {"rank": row.get("rank"), "elo": row.get("elo")} for row in elo_rank}
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    if utils.USE_SQLITE:
        try:
            from src import db as _db
            snap_date = datetime.now().strftime("%Y-%m-%d")
            _db.elo_snapshot_to_db(elo_rank, snapshot_date=snap_date)
        except Exception:
            pass


def compute_elo_change_summary(elo_rank: list[dict[str, Any]]) -> str:
    """
    Compute ELO rank change vs previous run. Returns markdown text for report.
    - Rank changes: delta = previous_rank - current_rank (positive = moved up).
    - Biggest movers: top 5 up, top 5 down.
    """
    prev = _load_previous_elo_snapshot()
    if not prev:
        return "No previous ELO snapshot; this run is the baseline. Future runs will show rank changes."

    deltas: list[tuple[str, int, int, float]] = []  # (team, prev_rank, curr_rank, delta)
    for row in elo_rank:
        team = row.get("team", "")
        curr_rank = row.get("rank", 0)
        curr_elo = row.get("elo", 0)
        prev_info = prev.get(team, {})
        prev_rank = prev_info.get("rank")
        if prev_rank is not None:
            delta = int(prev_rank) - int(curr_rank)  # positive = moved up
            deltas.append((team, int(prev_rank), int(curr_rank), delta))

    if not deltas:
        return "No overlapping teams with previous run."

    moved_up = [t for t in deltas if t[3] > 0]
    moved_down = [t for t in deltas if t[3] < 0]
    moved_up.sort(key=lambda x: -x[3])
    moved_down.sort(key=lambda x: x[3])

    lines = []
    if not moved_up and not moved_down:
        lines.append("No rank changes from previous run.")
    else:
        lines.append(f"Compared to previous run: {len(moved_up)} team(s) moved up, {len(moved_down)} moved down.")
    lines.append("")
    lines.append("### Biggest movers (rank change)")
    lines.append("")
    lines.append("**Moved up (top 5):**")
    for team, prev_r, curr_r, d in moved_up[:5]:
        lines.append(f"- {team}: {prev_r} → {curr_r} (+{d})")
    if not moved_up[:5]:
        lines.append("- (none)")
    lines.append("")
    lines.append("**Moved down (top 5):**")
    for team, prev_r, curr_r, d in moved_down[:5]:
        lines.append(f"- {team}: {prev_r} → {curr_r} ({d})")
    if not moved_down[:5]:
        lines.append("- (none)")
    return "\n".join(lines)


def _ensure_training_result_dirs() -> None:
    """Ensure TRAINING RESULT and MODEL SAVE exist."""
    utils.ensure_dir(config.TRAINING_RESULT_DIR)
    utils.ensure_dir(config.MODEL_SAVE_DIR)


def write_training_report(
    *,
    training_summary: dict[str, Any] | None = None,
    accuracy: dict[str, Any] | None = None,
    elo_rank: list[dict[str, Any]] | None = None,
    elo_rank_change_summary: str | None = None,
    last_training_ref: str | None = None,
    model_comparison: dict[str, dict[str, Any]] | None = None,
) -> str:
    """
    Write one markdown report for a training run to TRAINING RESULT/.

    training_summary: e.g. {timestamp, data_range_min, data_range_max, n_samples, epochs, final_loss}
    accuracy: e.g. {model_accuracy, elo_baseline_accuracy, total_correct, total_evaluated}
    elo_rank: list of {rank, team, elo}
    last_training_ref: optional filename of previous training report (e.g. training_20260208_120000.md)

    Returns the path of the written file.
    """
    _ensure_training_result_dirs()
    ts = _timestamp_str()
    path = os.path.join(config.TRAINING_RESULT_DIR, f"training_{ts}.md")

    lines = [
        "# Training Result",
        "",
        f"**Run:** {ts}",
        "",
    ]

    if training_summary:
        lines.append("## Training")
        lines.append("")
        for k, v in training_summary.items():
            if v is not None and isinstance(v, float) and "loss" in k.lower():
                lines.append(f"- **{k}:** {v:.4f}")
            else:
                lines.append(f"- **{k}:** {v}")
        lines.append("")

    if accuracy:
        lines.append("## Accuracy")
        lines.append("")
        for k, v in accuracy.items():
            if v is not None and isinstance(v, float):
                lines.append(f"- **{k}:** {v:.1%}" if "accuracy" in k.lower() or "acc" in k else f"- **{k}:** {v}")
            else:
                lines.append(f"- **{k}:** {v}")
        lines.append("")

    if elo_rank:
        lines.append("## ELO Rank")
        lines.append("")
        lines.append("| Rank | Team | ELO |")
        lines.append("|------|------|-----|")
        for row in elo_rank:
            lines.append(f"| {row.get('rank', '')} | {row.get('team', '')} | {row.get('elo', '')} |")
        lines.append("")

    if elo_rank_change_summary:
        lines.append("## ELO Rank Change Summary")
        lines.append("")
        lines.append(elo_rank_change_summary)
        lines.append("")

    if model_comparison:
        lines.append("## Model Comparison (validation)")
        lines.append("")
        lines.append("| Model | Accuracy |")
        lines.append("|-------|----------|")
        for name, data in model_comparison.items():
            acc = data.get("accuracy")
            acc_str = f"{acc:.1%}" if acc is not None else "—"
            lines.append(f"| {name} | {acc_str} |")
        lines.append("")

    if last_training_ref:
        lines.append("## Based on")
        lines.append("")
        lines.append(f"- {last_training_ref}")
        lines.append("")

    if elo_rank:
        _save_elo_snapshot(elo_rank)

    with open(path, "w") as f:
        f.write("\n".join(lines))

    return path


def write_simulation_outputs(
    output_dir: str,
    sim_result: dict[str, Any],
    schedule_df: Any,
    *,
    training_summary: dict[str, Any] | None = None,
) -> str:
    """
    Write all simulation outputs to output_dir (SIMULATION MODEL 2025-2026).
    Never writes to TRAINING RESULT or data/checkpoints.

    Writes: summary_{ts}.md, batch_results.json, schedule_used.csv, game_results.csv,
    elo_snapshot.json. Returns the summary report path.
    """
    import json

    utils.ensure_dir(output_dir)
    ts = _timestamp_str()
    summary_path = os.path.join(output_dir, f"summary_{ts}.md")

    # Summary report (same format as write_training_report)
    lines = [
        "# Simulation Result",
        "",
        f"**Run:** {ts}",
        "",
    ]
    if training_summary:
        lines.append("## Training")
        lines.append("")
        for k, v in training_summary.items():
            if v is not None and isinstance(v, float) and "loss" in k.lower():
                lines.append(f"- **{k}:** {v:.4f}")
            else:
                lines.append(f"- **{k}:** {v}")
        lines.append("")

    accuracy = {
        "model_accuracy": sim_result.get("overall_accuracy"),
        "elo_baseline_accuracy": sim_result.get("elo_baseline_accuracy"),
        "total_correct": sim_result.get("total_correct"),
        "total_evaluated": sim_result.get("total_evaluated"),
    }
    lines.append("## Accuracy")
    lines.append("")
    for k, v in accuracy.items():
        if v is not None and isinstance(v, float):
            lines.append(f"- **{k}:** {v:.1%}" if "accuracy" in k.lower() else f"- **{k}:** {v}")
        else:
            lines.append(f"- **{k}:** {v}")
    lines.append("")

    elo_rank = sim_result.get("elo_rank")
    if elo_rank:
        lines.append("## ELO Rank")
        lines.append("")
        lines.append("| Rank | Team | ELO |")
        lines.append("|------|------|-----|")
        for row in elo_rank:
            lines.append(f"| {row.get('rank', '')} | {row.get('team', '')} | {row.get('elo', '')} |")
        lines.append("")
        # Save elo_snapshot to output_dir (not TRAINING RESULT)
        elo_path = os.path.join(output_dir, "elo_snapshot.json")
        data = {row.get("team", ""): {"rank": row.get("rank"), "elo": row.get("elo")} for row in elo_rank}
        with open(elo_path, "w") as f:
            json.dump(data, f, indent=2)

    with open(summary_path, "w") as f:
        f.write("\n".join(lines))

    # batch_results.json
    batch_path = os.path.join(output_dir, "batch_results.json")
    with open(batch_path, "w") as f:
        json.dump(sim_result.get("batch_results", []), f, indent=2)

    # schedule_used.csv
    if schedule_df is not None and not schedule_df.empty:
        sched_path = os.path.join(output_dir, "schedule_used.csv")
        schedule_df.to_csv(sched_path, index=False)

    # game_results.csv
    game_results = sim_result.get("game_results", [])
    if game_results:
        import pandas as pd
        gr_df = pd.DataFrame(game_results)
        gr_path = os.path.join(output_dir, "game_results.csv")
        gr_df.to_csv(gr_path, index=False)

    return summary_path


def _parse_correct(value: Any) -> bool:
    """Parse correct field from CSV (may be bool or string 'True'/'False')."""
    if value == True or value == 1:  # noqa: E712
        return True
    if value == False or value == 0:  # noqa: E712
        return False
    return str(value).strip().lower() in ("true", "1", "yes")


def merge_and_write_simulation_outputs(
    output_dir: str,
    existing_game_results: list[dict[str, Any]],
    existing_batch_results: list[dict[str, Any]],
    new_sim_result: dict[str, Any],
    new_schedule_df: Any,
    *,
    training_summary: dict[str, Any] | None = None,
    continuation_from_date: str,
) -> str:
    """
    Merge existing simulation outputs with a new (continuation) run and write combined files.
    Writes: game_results.csv (existing + new), batch_results.json (existing + new),
    summary_{ts}.md with combined accuracy, elo_snapshot.json from new run.
    Returns the summary report path.
    """
    import pandas as pd

    utils.ensure_dir(output_dir)
    ts = _timestamp_str()
    summary_path = os.path.join(output_dir, f"summary_{ts}.md")

    new_game_results = new_sim_result.get("game_results", [])
    new_batch = new_sim_result.get("batch_results", [])

    combined_game_results = existing_game_results + new_game_results
    combined_batch = existing_batch_results + new_batch

    total_correct = sum(1 for r in combined_game_results if _parse_correct(r.get("correct")))
    total_evaluated = len(combined_game_results)
    overall_accuracy = (total_correct / total_evaluated) if total_evaluated else None

    # ELO baseline: we don't have per-game ELO in CSV, so use new run's for display or None
    elo_rank = new_sim_result.get("elo_rank")

    lines = [
        "# Simulation Result (combined)",
        "",
        f"**Run:** {ts}",
        "",
        f"**Continuation from:** {continuation_from_date} — merged with previous run.",
        "",
    ]
    if training_summary:
        lines.append("## Training")
        lines.append("")
        for k, v in training_summary.items():
            if v is not None and isinstance(v, float) and "loss" in k.lower():
                lines.append(f"- **{k}:** {v:.4f}")
            else:
                lines.append(f"- **{k}:** {v}")
        lines.append("")

    lines.append("## Accuracy (combined)")
    lines.append("")
    lines.append(f"- **model_accuracy:** {overall_accuracy:.1%}" if overall_accuracy is not None else "- **model_accuracy:** N/A")
    lines.append(f"- **total_correct:** {total_correct}")
    lines.append(f"- **total_evaluated:** {total_evaluated}")
    lines.append("")

    if elo_rank:
        lines.append("## ELO Rank (after continuation)")
        lines.append("")
        lines.append("| Rank | Team | ELO |")
        lines.append("|------|------|-----|")
        for row in elo_rank:
            lines.append(f"| {row.get('rank', '')} | {row.get('team', '')} | {row.get('elo', '')} |")
        lines.append("")
        elo_path = os.path.join(output_dir, "elo_snapshot.json")
        data = {row.get("team", ""): {"rank": row.get("rank"), "elo": row.get("elo")} for row in elo_rank}
        with open(elo_path, "w") as f:
            json.dump(data, f, indent=2)

    with open(summary_path, "w") as f:
        f.write("\n".join(lines))

    batch_path = os.path.join(output_dir, "batch_results.json")
    with open(batch_path, "w") as f:
        json.dump(combined_batch, f, indent=2)

    if combined_game_results:
        gr_df = pd.DataFrame(combined_game_results)
        gr_path = os.path.join(output_dir, "game_results.csv")
        gr_df.to_csv(gr_path, index=False)

    if new_schedule_df is not None and not new_schedule_df.empty:
        sched_path = os.path.join(output_dir, "schedule_used.csv")
        new_schedule_df.to_csv(sched_path, index=False)

    return summary_path


def write_prediction_report(
    *,
    prediction_window: str,
    games_predicted: list[dict[str, Any]],
    last_training_ref: str | None = None,
    accuracy: dict[str, Any] | None = None,
    elo_rank: list[dict[str, Any]] | None = None,
    elo_rank_change_summary: str | None = None,
) -> str:
    """
    Write one markdown report for a prediction run to TRAINING RESULT/.

    prediction_window: e.g. "7 days from 2026-03-06 (Mar 6, 7, 8, 9, 10, 11, 12)"
    games_predicted: list of {game_date, home, away, P_home_win, predicted_winner}
    last_training_ref: e.g. "training_20260208_120000.md"
    accuracy, elo_rank: optional, for cycle reports that include evaluation.

    Returns the path of the written file.
    Single file: prediction_latest.md (overwritten each run).
    """
    _ensure_training_result_dirs()
    ts = _timestamp_str()
    path = os.path.join(config.TRAINING_RESULT_DIR, "prediction_latest.md")

    lines = [
        "# Prediction Result",
        "",
        f"**Last updated:** {ts}",
        "",
        "## Prediction Window",
        "",
        prediction_window,
        "",
    ]

    if last_training_ref:
        lines.append("## Based on training")
        lines.append("")
        lines.append(f"- {last_training_ref}")
        lines.append("")

    if games_predicted:
        lines.append("## Games Predicted")
        lines.append("")
        lines.append("| Date | Away @ Home | P(home win) | Predicted winner |")
        lines.append("|------|-------------|-------------|------------------|")
        for g in games_predicted:
            date = g.get("game_date", "")
            home = g.get("home", "")
            away = g.get("away", "")
            p = g.get("P_home_win", 0)
            winner = g.get("predicted_winner", "")
            lines.append(f"| {date} | {away} @ {home} | {p:.2%} | {winner} |")
        lines.append("")

    if accuracy:
        lines.append("## Accuracy (evaluation)")
        lines.append("")
        for k, v in accuracy.items():
            if v is not None and isinstance(v, float) and ("accuracy" in k.lower() or "acc" in k):
                lines.append(f"- **{k}:** {v:.1%}")
            else:
                lines.append(f"- **{k}:** {v}")
        lines.append("")

    if elo_rank:
        lines.append("## ELO Rank")
        lines.append("")
        lines.append("| Rank | Team | ELO |")
        lines.append("|------|------|-----|")
        for row in elo_rank:
            lines.append(f"| {row.get('rank', '')} | {row.get('team', '')} | {row.get('elo', '')} |")
        lines.append("")

    if elo_rank_change_summary:
        lines.append("## ELO Rank Change Summary")
        lines.append("")
        lines.append(elo_rank_change_summary)
        lines.append("")

    if elo_rank:
        _save_elo_snapshot(elo_rank)

    with open(path, "w") as f:
        f.write("\n".join(lines))

    return path


def write_cycle_summary(
    *,
    run_datetime: datetime,
    evaluation_correct: int | None = None,
    evaluation_total: int = 0,
    evaluation_accuracy: float | None = None,
    total_predictions_in_file: int = 0,
    retrain_n_games: int = 0,
    preparation_note: str = "",
    prediction_window: str = "",
    n_games_predicted: int = 0,
) -> str:
    """
    Write a dated cycle summary to TRAINING RESULT/ (one file per run).
    Filename: cycle_summary_YYYYMMDD_HHMMSS.md
    """
    _ensure_training_result_dirs()
    ts = _timestamp_str()
    path = os.path.join(config.TRAINING_RESULT_DIR, f"cycle_summary_{ts}.md")

    run_str = run_datetime.strftime("%Y-%m-%d %H:%M:%S")

    # 1. Evaluation
    if evaluation_total > 0 and evaluation_correct is not None and evaluation_accuracy is not None:
        eval_line = f"Evaluated last predictions: {evaluation_correct} correct out of {evaluation_total} ({evaluation_accuracy:.1%} accuracy)."
    elif total_predictions_in_file > 0 and evaluation_total == 0:
        eval_line = f"Had {total_predictions_in_file} previous prediction(s); none could be evaluated (no matching results in data/raw/ for that window). Update data/raw/ with latest game results to enable evaluation."
    else:
        eval_line = "No previous predictions to evaluate."

    # 2. Improvement
    if retrain_n_games > 0:
        improve_line = f"Fine-tuned on {retrain_n_games} new games; saved model_latest.pth"
    else:
        improve_line = "No new results; no retrain."

    # 3. Preparation
    prep_line = preparation_note if preparation_note else "Schedule: next 3 days (local CSV / API)."

    # 4. Next games predicted
    predict_line = f"{prediction_window} — {n_games_predicted} games predicted. See prediction_latest.md for full list and ELO."

    lines = [
        "# Cycle Summary",
        "",
        f"**Date / Run time:** {run_str}",
        "",
        "## 1. Evaluation",
        "",
        eval_line,
        "",
        "## 2. Improvement",
        "",
        improve_line,
        "",
        "## 3. Preparation",
        "",
        prep_line,
        "",
        "## 4. Next games predicted",
        "",
        predict_line,
        "",
    ]

    with open(path, "w") as f:
        f.write("\n".join(lines))

    return path


def write_cycle_and_prediction_report(
    *,
    run_datetime: datetime,
    evaluation_correct: int | None = None,
    evaluation_total: int = 0,
    evaluation_accuracy: float | None = None,
    total_predictions_in_file: int = 0,
    retrain_n_games: int = 0,
    preparation_note: str = "",
    prediction_window: str = "",
    n_games_predicted: int = 0,
    games_predicted: list[dict[str, Any]],
    last_training_ref: str | None = None,
    accuracy: dict[str, Any] | None = None,
    elo_rank: list[dict[str, Any]] | None = None,
    elo_rank_change_summary: str | None = None,
    predictions_path: str | None = None,
    model_path: str | None = None,
    schedule_source: str | None = None,
    cycle_summaries: list[dict[str, Any]] | None = None,
    final_summary: dict[str, Any] | None = None,
    detailed_metrics: dict[str, Any] | None = None,
    model_comparison: dict[str, dict[str, Any]] | None = None,
    feature_set: dict[str, Any] | None = None,
    sub_model_breakdown: dict[str, float] | None = None,
    missing_games: list[dict[str, Any]] | None = None,
) -> str:
    """
    Write one combined report (cycle summary + prediction result) to TRAINING RESULT/.
    Writes to: (1) cycle_and_prediction_YYYYMMDD_HHMMSS.md (dated, kept forever),
               (2) prediction_latest.md (same content, overwritten).
    Does not delete any existing files.
    Returns the path of the dated file.
    """
    _ensure_training_result_dirs()
    ts = _timestamp_str()
    dated_path = os.path.join(config.TRAINING_RESULT_DIR, f"cycle_and_prediction_{ts}.md")
    latest_path = os.path.join(config.TRAINING_RESULT_DIR, "prediction_latest.md")

    run_str = run_datetime.strftime("%Y-%m-%d %H:%M:%S")

    # --- Cycle summary block ---
    if evaluation_total > 0 and evaluation_correct is not None and evaluation_accuracy is not None:
        eval_line = f"Evaluated last predictions: {evaluation_correct} correct out of {evaluation_total} ({evaluation_accuracy:.1%} accuracy)."
    elif total_predictions_in_file > 0 and evaluation_total == 0:
        eval_line = f"Had {total_predictions_in_file} previous prediction(s); none could be evaluated (no matching results in data/raw/ for that window). Update data/raw/ with latest game results to enable evaluation."
    else:
        eval_line = "No previous predictions to evaluate."

    if retrain_n_games > 0:
        improve_line = f"Fine-tuned on {retrain_n_games} new games; saved model_latest.pth"
    else:
        improve_line = "No new results; no retrain."

    prep_line = preparation_note if preparation_note else "Schedule: next 3 days (local CSV / API)."
    predict_summary_line = f"{prediction_window} — {n_games_predicted} games predicted. See below for full list and ELO."

    lines = [
        "# Cycle and Prediction Result",
        "",
        f"**Date / Run time:** {run_str}",
        "",
    ]

    # Run details (paths, data source) for workflow verification
    if predictions_path or model_path or schedule_source:
        lines.append("## Run Details")
        lines.append("")
        if predictions_path:
            lines.append(f"- **Predictions saved to:** `{predictions_path}`")
        if model_path:
            lines.append(f"- **Model used:** `{model_path}`")
        if schedule_source:
            lines.append(f"- **Schedule source:** {schedule_source}")
        lines.append("")
        lines.append("---")
        lines.append("")

    lines.extend([
        "## Cycle Summary",
        "",
        "### 1. Evaluation",
        "",
        eval_line,
        "",
        "### 2. Improvement",
        "",
        improve_line,
        "",
        "### 3. Preparation",
        "",
        prep_line,
        "",
        "### 4. Next games predicted",
        "",
        predict_summary_line,
        "",
        "---",
        "",
        "## Prediction Result",
        "",
        "### Prediction Window",
        "",
        prediction_window,
        "",
    ])

    if last_training_ref:
        lines.append("### Based on training")
        lines.append("")
        lines.append(f"- {last_training_ref}")
        lines.append("")

    if games_predicted:
        lines.append("### Games Predicted")
        lines.append("")
        lines.append("| # | Date | Away @ Home | P(home win) | P(away win) | Predicted winner | Confidence |")
        lines.append("|---|------|-------------|-------------|-------------|------------------|------------|")
        for i, g in enumerate(games_predicted, 1):
            date = g.get("game_date", "")
            home = g.get("home", "")
            away = g.get("away", "")
            p = g.get("P_home_win", 0)
            p_away = 1.0 - p
            winner = g.get("predicted_winner", "")
            conf = max(p, p_away)
            lines.append(f"| {i} | {date} | {away} @ {home} | {p:.2%} | {p_away:.2%} | {winner} | {conf:.1%} |")
        lines.append("")

    # Accuracy (evaluation): always same structure (model_accuracy, evaluated_correct, evaluated_total)
    lines.append("### Accuracy (evaluation)")
    lines.append("")
    if accuracy:
        for k, v in accuracy.items():
            if v is not None and isinstance(v, float) and ("accuracy" in k.lower() or "acc" in k):
                lines.append(f"- **{k}:** {v:.1%}")
            else:
                lines.append(f"- **{k}:** {v}")
        if evaluation_total > 0 and evaluation_correct is not None:
            _save_cumulative_stats(evaluation_correct, evaluation_total)
    else:
        lines.append("- **model_accuracy:** —")
        lines.append("- **evaluated_correct:** —")
        lines.append("- **evaluated_total:** —")
        if total_predictions_in_file > 0:
            lines.append("")
            lines.append(f"({total_predictions_in_file} game(s) in last window could not be evaluated — no matching results in data/raw/. Update data/raw/ with latest game results to enable evaluation.)")
    lines.append("")

    if missing_games:
        lines.append("### Games missing (no result in data/raw/)")
        lines.append("")
        lines.append("The following predicted games had no matching result in data/raw/ (future or missing data):")
        lines.append("")
        lines.append("| # | Date | Away @ Home | Predicted winner |")
        lines.append("|---|------|-------------|------------------|")
        for i, g in enumerate(missing_games, 1):
            date = g.get("game_date", "")
            home = g.get("home", "")
            away = g.get("away", "")
            winner = g.get("predicted_winner", "")
            lines.append(f"| {i} | {date} | {away} @ {home} | {winner} |")
        lines.append("")

    if detailed_metrics:
        lines.append("### Model Performance (detailed metrics)")
        lines.append("")
        if detailed_metrics.get("brier_score") is not None:
            lines.append(f"- **Brier Score:** {detailed_metrics['brier_score']:.4f}")
        if detailed_metrics.get("log_loss") is not None:
            lines.append(f"- **Log Loss:** {detailed_metrics['log_loss']:.4f}")
        if detailed_metrics.get("roc_auc") is not None:
            lines.append(f"- **ROC AUC:** {detailed_metrics['roc_auc']:.4f}")
        acc_by_conf = detailed_metrics.get("accuracy_by_confidence") or {}
        for key in ("all", "above_60", "above_70", "above_80"):
            if key in acc_by_conf and acc_by_conf[key].get("accuracy") is not None:
                lines.append(f"- **Accuracy ({key}):** {acc_by_conf[key]['accuracy']:.1%} (n={acc_by_conf[key].get('count', 0)})")
        cal = detailed_metrics.get("calibration") or []
        if cal and any(b.get("count", 0) > 0 for b in cal):
            lines.append("")
            lines.append("#### Calibration (10 buckets)")
            lines.append("")
            lines.append("| Bucket | Predicted avg | Actual avg | Count |")
            lines.append("|--------|---------------|------------|-------|")
            for b in cal:
                pred_avg = b.get("predicted_avg")
                actual_avg = b.get("actual_avg")
                cnt = b.get("count", 0)
                pred_str = f"{pred_avg:.2%}" if pred_avg is not None else "—"
                actual_str = f"{actual_avg:.2%}" if actual_avg is not None else "—"
                lines.append(f"| {b.get('bucket', '')} | {pred_str} | {actual_str} | {cnt} |")
        lines.append("")

    if model_comparison:
        lines.append("### Model Comparison")
        lines.append("")
        lines.append("| Model | Accuracy |")
        lines.append("|-------|----------|")
        for name, data in model_comparison.items():
            acc = data.get("accuracy")
            acc_str = f"{acc:.1%}" if acc is not None else "—"
            lines.append(f"| {name} | {acc_str} |")
        lines.append("")

    if feature_set:
        lines.append("### Feature Set")
        lines.append("")
        lines.append(f"- **Feature count:** {feature_set.get('count', len(getattr(config, 'FEATURE_NAMES', [])))}")
        if feature_set.get("names"):
            lines.append(f"- **Features:** {', '.join(feature_set['names'][:10])}{'...' if len(feature_set.get('names', [])) > 10 else ''}")
        if getattr(config, "MODEL_VERSION", None):
            lines.append(f"- **Model version:** {config.MODEL_VERSION}")
        lines.append("")

    if sub_model_breakdown:
        lines.append("### Sub-Model Breakdown")
        lines.append("")
        for name, acc in sub_model_breakdown.items():
            lines.append(f"- **{name}:** {acc:.1%}" if acc is not None else f"- **{name}:** —")
        lines.append("")

    # Cumulative Performance: always show same structure
    cum = _load_cumulative_stats()
    lines.append("### Cumulative Performance")
    lines.append("")
    if evaluation_total and evaluation_accuracy is not None and evaluation_correct is not None:
        lines.append(f"- **This cycle:** {evaluation_correct}/{evaluation_total} ({evaluation_accuracy:.1%})")
    else:
        lines.append("- **This cycle:** —")
    total_p = cum.get("total_predictions", 0)
    total_c = cum.get("total_correct", 0)
    acc = cum.get("cumulative_accuracy")
    if total_p > 0 and acc is not None:
        lines.append(f"- **All-time:** {total_c}/{total_p} ({acc:.1%})")
    else:
        lines.append(f"- **All-time:** {total_c}/{total_p}")
    lines.append(f"- **Cycles run:** {cum.get('cycles_run', 0)}")
    lines.append("")

    # Model vs ELO disagreement (CLV proxy): flag games where |P_model - P_elo| > 0.15
    if games_predicted and elo_rank:
        team_elo = {row.get("team", ""): float(row.get("elo", 1500)) for row in elo_rank}
        disagreement_games = []
        for g in games_predicted:
            home_abbr = g.get("home", "")
            away_abbr = g.get("away", "")
            home_elo = team_elo.get(home_abbr, 1500.0)
            away_elo = team_elo.get(away_abbr, 1500.0)
            p_elo = 1.0 / (1.0 + 10.0 ** ((away_elo - home_elo) / 400.0))
            p_model = float(g.get("P_home_win", 0.5))
            disp = abs(p_model - p_elo)
            if disp > 0.15:
                disagreement_games.append({
                    "game_date": g.get("game_date", ""),
                    "home": home_abbr,
                    "away": away_abbr,
                    "P_model": p_model,
                    "P_elo": p_elo,
                    "disagreement": disp,
                })
        if disagreement_games:
            lines.append("### Model vs ELO disagreement")
            lines.append("")
            lines.append("Games where model probability differs from ELO-derived probability by more than 15%:")
            lines.append("")
            lines.append("| Date | Away @ Home | P(model) | P(ELO) | Disagreement |")
            lines.append("|------|-------------|----------|--------|--------------|")
            for d in disagreement_games:
                lines.append(f"| {d['game_date']} | {d['away']} @ {d['home']} | {d['P_model']:.1%} | {d['P_elo']:.1%} | {d['disagreement']:.1%} |")
            lines.append("")

    if elo_rank:
        lines.append("### ELO Rank")
        lines.append("")
        lines.append("| Rank | Team | ELO |")
        lines.append("|------|------|-----|")
        for row in elo_rank:
            lines.append(f"| {row.get('rank', '')} | {row.get('team', '')} | {row.get('elo', '')} |")
        lines.append("")

    if elo_rank_change_summary:
        lines.append("### ELO Rank Change Summary")
        lines.append("")
        lines.append(elo_rank_change_summary)
        lines.append("")

    if cycle_summaries:
        lines.append("## Cycle Summaries")
        lines.append("")
        lines.append("| Date | Correct | Total | Accuracy | Games |")
        lines.append("|------|---------|-------|----------|-------|")
        for s in cycle_summaries:
            date = s.get("date", "")
            c = s.get("correct", 0)
            t = s.get("total", 0)
            acc = s.get("accuracy")
            n = s.get("n_games", 0)
            acc_str = f"{acc:.1%}" if acc is not None else "—"
            lines.append(f"| {date} | {c} | {t} | {acc_str} | {n} |")
        lines.append("")

    if final_summary:
        lines.append("## Final Summary")
        lines.append("")
        total_correct = final_summary.get("total_correct", 0)
        total_evaluated = final_summary.get("total_evaluated", 0)
        overall_accuracy = final_summary.get("overall_accuracy")
        lines.append(f"- **Total correct:** {total_correct}")
        lines.append(f"- **Total evaluated:** {total_evaluated}")
        if overall_accuracy is not None:
            lines.append(f"- **Overall accuracy:** {overall_accuracy:.1%}")
        lines.append("")

    if elo_rank:
        _save_elo_snapshot(elo_rank)

    content = "\n".join(lines)
    for path in (dated_path, latest_path):
        with open(path, "w") as f:
            f.write(content)

    return dated_path


def get_latest_training_report_filename() -> str | None:
    """Return the filename (not full path) of the most recent training_*.md in TRAINING RESULT, or None."""
    _ensure_training_result_dirs()
    if not os.path.isdir(config.TRAINING_RESULT_DIR):
        return None
    names = [f for f in os.listdir(config.TRAINING_RESULT_DIR) if f.startswith("training_") and f.endswith(".md")]
    if not names:
        return None
    names.sort(reverse=True)
    return names[0]


def load_cycle_predictions_from_reports(dir_path: str | None = None) -> dict[tuple[str, str, str], dict[str, Any]]:
    """
    Parse cycle_and_prediction_*.md files in TRAINING RESULT and extract game predictions.
    Returns dict: (game_date, home, away) -> {"predicted_winner": str, "source": str}.
    game_date is YYYY-MM-DD; home/away are team abbreviations from "Away @ Home" column.
    """
    base = dir_path or config.TRAINING_RESULT_DIR
    if not os.path.isdir(base):
        return {}
    out = {}
    for name in sorted(os.listdir(base)):
        if not name.startswith("cycle_and_prediction_") or not name.endswith(".md"):
            continue
        path = os.path.join(base, name)
        try:
            with open(path) as f:
                text = f.read()
        except Exception:
            continue
        in_table = False
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("|"):
                in_table = False
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 7:
                continue
            if len(parts) > 3 and "Date" in parts[2] and "Away" in (parts[3] if len(parts) > 3 else ""):
                in_table = True
                continue
            if not in_table or len(parts) < 7 or parts[2] == "---" or parts[2] == "":
                continue
            try:
                date_str = parts[2][:10]
                matchup = parts[3]
                if " @ " not in matchup:
                    continue
                away, home = [s.strip() for s in matchup.split(" @ ", 1)]
                pred_winner = parts[6].strip()
                if date_str and home and away and pred_winner:
                    key = (date_str, home, away)
                    out[key] = {"predicted_winner": pred_winner, "source": name}
            except (IndexError, ValueError):
                continue
    return out


def write_simulation_daterange_report(
    sim_result: dict[str, Any],
    cycle_predictions: dict[tuple[str, str, str], dict[str, Any]],
    report_path: str | None = None,
) -> str:
    """
    Write a clean simulation report for a date-range run: day-by-day tables, evaluation results,
    comparison with prior cycle predictions (disagreements + reasoning), summary, ELO.
    """
    _ensure_training_result_dirs()
    start = sim_result.get("start_date", "")
    end = sim_result.get("end_date", "")
    if not report_path:
        report_path = os.path.join(
            config.TRAINING_RESULT_DIR,
            f"simulation_{start.replace('-', '')}_to_{end.replace('-', '')}.md",
        )

    game_results = sim_result.get("game_results", [])
    all_predictions = sim_result.get("all_predictions", [])
    cycle_summaries = sim_result.get("cycle_summaries", [])
    total_correct = sim_result.get("total_correct", 0)
    total_evaluated = sim_result.get("total_evaluated", 0)
    overall_accuracy = sim_result.get("overall_accuracy")
    elo_rank = sim_result.get("elo_rank", [])
    model_path = sim_result.get("model_path", "")

    lines = [
        f"# Simulation Report: {start} to {end}",
        "",
        f"**Window:** {start} through {end} (inclusive)",
        f"**Model:** {os.path.basename(model_path) if model_path else 'N/A'}",
        f"**Total games predicted:** {len(all_predictions)}",
        f"**Evaluated:** {total_correct} / {total_evaluated} correct" + (f" ({overall_accuracy:.1%})" if overall_accuracy is not None else ""),
        "",
        "---",
        "",
        "## Day-by-day results",
        "",
    ]

    by_date = {}
    for g in game_results:
        d = g["game_date"]
        if d not in by_date:
            by_date[d] = []
        by_date[d].append(g)

    for date in sorted(by_date.keys()):
        games = by_date[date]
        day_correct = sum(1 for g in games if g.get("correct") is True)
        day_total = sum(1 for g in games if g.get("correct") is not None)
        day_acc = f" ({day_correct}/{day_total})" if day_total else ""
        lines.append(f"### {date}{day_acc}")
        lines.append("")
        lines.append("| Game | Predicted | Confidence | Actual | Result |")
        lines.append("|------|-----------|------------|--------|--------|")
        for g in games:
            away, home = g["away"], g["home"]
            pred = g["predicted_winner"]
            conf = max(g["P_home_win"], 1 - g["P_home_win"])
            actual = g.get("actual_winner_abbr") or "—"
            res = "Correct" if g.get("correct") is True else ("Wrong" if g.get("correct") is False else "—")
            lines.append(f"| {away} @ {home} | {pred} | {conf:.1%} | {actual} | {res} |")
        lines.append("")

    disagreements = []
    for g in game_results:
        key = (g["game_date"], g["home"], g["away"])
        cycle = cycle_predictions.get(key)
        if cycle and cycle["predicted_winner"] != g["predicted_winner"]:
            disagreements.append({
                "game_date": g["game_date"],
                "home": g["home"],
                "away": g["away"],
                "sim_pred": g["predicted_winner"],
                "cycle_pred": cycle["predicted_winner"],
                "source": cycle["source"],
            })

    if disagreements:
        lines.append("---")
        lines.append("")
        lines.append("## Comparison with prior cycle reports")
        lines.append("")
        lines.append("Games where this simulation predicted a different winner than an earlier cycle report:")
        lines.append("")
        lines.append("| Date | Game | Simulation | Cycle report | Report |")
        lines.append("|------|------|------------|--------------|--------|")
        for d in disagreements:
            lines.append(f"| {d['game_date']} | {d['away']} @ {d['home']} | {d['sim_pred']} | {d['cycle_pred']} | {d['source']} |")
        lines.append("")
        lines.append("**Why predictions can differ:** Different model state (e.g. model_latest after more fine-tuning), different training cut-off (simulation uses only games before each day; cycles use data up to run time), or different schedule source (hoopR team_box vs schedule parquet).")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- **Total correct:** {total_correct} / {total_evaluated}")
    if overall_accuracy is not None:
        lines.append(f"- **Overall accuracy:** {overall_accuracy:.1%}")
    lines.append("")
    lines.append("**By day:**")
    lines.append("")
    lines.append("| Date | Correct | Total | Accuracy |")
    lines.append("|------|---------|-------|----------|")
    for s in cycle_summaries:
        acc_str = f"{s['accuracy']:.1%}" if s.get("accuracy") is not None else "—"
        lines.append(f"| {s['date']} | {s['correct']} | {s['total']} | {acc_str} |")
    lines.append("")

    if elo_rank:
        lines.append("---")
        lines.append("")
        lines.append("## ELO rankings (as of end of window)")
        lines.append("")
        lines.append("| Rank | Team | ELO |")
        lines.append("|------|------|-----|")
        for row in elo_rank:
            lines.append(f"| {row.get('rank', '')} | {row.get('team', '')} | {row.get('elo', '')} |")
        lines.append("")

    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    return report_path
