"""
Holdout evaluation with simulated production cycles.

Methodology (no data leakage):
  1. Train initial model on games < train_cutoff (with early stopping)
  2. Simulate production cycles over test window:
     a. Fine-tune on newly completed games — mirrors cycle_manager.py exactly
     b. Predict upcoming games using only past data (game_date < this game's date)
  3. Compare all predictions to actual results

Usage:
  python main.py --holdout-eval
  python main.py --holdout-eval --train-cutoff 2026-01-01 --test-end 2026-03-21
"""

import logging
import os
import tempfile
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from src import config, utils

logger = logging.getLogger(__name__)

# Raw data dir — player box parquets cached here so the loop never fetches from network
_RAW_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data", "raw",
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_holdout_eval(
    train_cutoff: str = "2026-01-01",
    test_end: Optional[str] = None,
    cycle_days: int = 3,
    output_dir: Optional[str] = None,
) -> dict:
    """
    Train on data before train_cutoff, simulate production cycles
    (fine-tune + predict) over the test window, report accuracy.

    Args:
        train_cutoff: ISO date. Model trained on games with date < this.
        test_end:     ISO date (inclusive). Defaults to yesterday.
        cycle_days:   Days per production cycle (default 3, matches CYCLE_DAYS_DEFAULT).
        output_dir:   Where to write the markdown report. Defaults to TRAINING RESULT/.

    Returns:
        dict with keys: accuracy, correct, total, monthly, per_cycle,
        train_cutoff, test_end, train_games, initial_train_summary.
    """
    from src.phase1_build.runner import run_training, _load_all_training_games
    from src.phase1_build.features import build_features_for_inference, build_features_for_training
    from src.phase1_build.network import load_model, predict, train_model, save_model

    if test_end is None:
        test_end = config.get_yesterday_iso()

    logger.info(
        "Holdout eval: train_cutoff=%s, test_end=%s, cycle_days=%d",
        train_cutoff, test_end, cycle_days,
    )

    all_games = _load_all_training_games()
    if all_games.empty:
        raise RuntimeError("No training games found. Run --phase0 first.")

    # Ensure game_date is string for comparison
    all_games["game_date"] = all_games["game_date"].astype(str).str[:10]

    train_games = all_games[all_games["game_date"] < train_cutoff].copy()
    test_games = all_games[
        (all_games["game_date"] >= train_cutoff) &
        (all_games["game_date"] <= test_end)
    ].copy()

    if train_games.empty:
        raise ValueError(f"No training games before {train_cutoff}.")
    if test_games.empty:
        raise ValueError(f"No test games between {train_cutoff} and {test_end}.")

    logger.info("Train games: %d | Test games: %d", len(train_games), len(test_games))

    # Pre-fetch player box data once so the cycle loop never blocks on network calls
    print("\nPre-fetching player box data (one-time cache)...")
    _prefetch_player_data(train_cutoff, test_end)

    print(f"\nHoldout eval: training on {len(train_games)} games before {train_cutoff}...")

    with tempfile.TemporaryDirectory() as tmp_dir:
        # ------------------------------------------------------------------ #
        # Phase 1: initial training                                            #
        # ------------------------------------------------------------------ #
        train_summary = run_training(train_cutoff_date=train_cutoff, output_dir=tmp_dir)
        logger.info("Initial training done: %s", train_summary)

        model_path = os.path.join(tmp_dir, "model_v0.pth")
        scaler_path = os.path.join(tmp_dir, "scaler.pkl")

        # ------------------------------------------------------------------ #
        # Phase 2: simulate production cycles                                  #
        # ------------------------------------------------------------------ #
        all_predictions = []
        current_cutoff = pd.Timestamp(train_cutoff)
        end_ts = pd.Timestamp(test_end)
        known_games = train_games.copy()  # grows after each cycle
        cycle_num = 0

        while current_cutoff <= end_ts:
            cycle_end = current_cutoff + pd.Timedelta(days=cycle_days)
            cycle_start_str = current_cutoff.strftime("%Y-%m-%d")
            cycle_end_str = cycle_end.strftime("%Y-%m-%d")

            cycle_mask = (
                (test_games["game_date"] >= cycle_start_str) &
                (test_games["game_date"] < cycle_end_str)
            )
            cycle_games = test_games[cycle_mask]

            if not cycle_games.empty:
                cycle_num += 1

                # Fine-tune on games completed since last cycle
                new_games = known_games[known_games["game_date"] >= train_cutoff]
                if len(new_games) >= 5:
                    _finetune(model_path, scaler_path, known_games, new_games)

                # Predict games — batch by date to avoid redundant network fetches.
                # All games on the same date share identical past_games, so one
                # build_features_for_inference call handles the whole day.
                model = load_model(model_path)
                scaler = utils.load_scaler(scaler_path)

                for game_date_str, date_group in cycle_games.groupby("game_date"):
                    game_date_str = str(game_date_str)[:10]
                    past = all_games[all_games["game_date"] < game_date_str]
                    upcoming_batch = [_row_to_upcoming(row) for _, row in date_group.iterrows()]

                    try:
                        X = build_features_for_inference(upcoming_batch, past)
                        X_scaled = scaler.transform(X)
                        probs = predict(model, X_scaled.astype(np.float32))
                    except Exception as e:
                        logger.warning("Feature build failed for %s: %s", game_date_str, e)
                        probs = [0.5] * len(upcoming_batch)

                    for j, (_, row) in enumerate(date_group.iterrows()):
                        prob = float(probs[j]) if j < len(probs) else 0.5
                        home_abbr = str(row.get("home_team_abbr", ""))
                        away_abbr = str(row.get("away_team_abbr", ""))
                        predicted_winner = home_abbr if prob >= config.HOME_WIN_THRESHOLD else away_abbr
                        actual_winner = home_abbr if str(row.get("home_wl", "")) == "W" else away_abbr
                        correct = predicted_winner == actual_winner

                        all_predictions.append({
                            "game_date": game_date_str,
                            "home": home_abbr,
                            "away": away_abbr,
                            "P_home_win": round(prob, 4),
                            "predicted_winner": predicted_winner,
                            "actual_winner": actual_winner,
                            "correct": correct,
                            "cycle_start": cycle_start_str,
                        })

                # Add completed cycle games to known_games for next fine-tune
                known_games = pd.concat([known_games, cycle_games], ignore_index=True)
                logger.info(
                    "Cycle %d (%s): %d games predicted",
                    cycle_num, cycle_start_str, len(cycle_games),
                )

            current_cutoff = cycle_end

    # ---------------------------------------------------------------------- #
    # Aggregate                                                                #
    # ---------------------------------------------------------------------- #
    if not all_predictions:
        return {
            "accuracy": None, "correct": 0, "total": 0,
            "monthly": {}, "per_cycle": [],
            "train_cutoff": train_cutoff, "test_end": test_end,
            "train_games": len(train_games), "initial_train_summary": train_summary,
        }

    pred_df = pd.DataFrame(all_predictions)
    total = len(pred_df)
    correct = int(pred_df["correct"].sum())
    accuracy = round(correct / total, 4) if total > 0 else None

    # Monthly breakdown
    pred_df["month"] = pred_df["game_date"].str[:7]
    monthly: dict = {}
    for month, grp in pred_df.groupby("month"):
        m_total = len(grp)
        m_correct = int(grp["correct"].sum())
        monthly[str(month)] = {
            "correct": m_correct,
            "total": m_total,
            "accuracy": round(m_correct / m_total, 4) if m_total > 0 else None,
        }

    # Per-cycle breakdown
    per_cycle: list = []
    for cycle_start, grp in pred_df.groupby("cycle_start"):
        c_total = len(grp)
        c_correct = int(grp["correct"].sum())
        per_cycle.append({
            "cycle_start": str(cycle_start),
            "correct": c_correct,
            "total": c_total,
            "accuracy": round(c_correct / c_total, 4) if c_total > 0 else None,
        })

    result = {
        "train_cutoff": train_cutoff,
        "test_end": test_end,
        "train_games": len(train_games),
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "monthly": monthly,
        "per_cycle": per_cycle,
        "initial_train_summary": train_summary,
    }

    logger.info("Holdout eval complete: %d/%d (%.1f%%)", correct, total, (accuracy or 0) * 100)

    path = _write_holdout_report(result, output_dir)
    print(f"\nHoldout accuracy: {correct}/{total} = {(accuracy or 0) * 100:.1f}%")
    print(f"Report: {path}")
    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _prefetch_player_data(train_cutoff: str, test_end: str) -> None:
    """
    Cache player_box_{year}.parquet locally so the cycle loop never hits the network.

    Strategy:
      1. Reduce network settings to fail-fast (1 attempt, 3s timeout) immediately.
      2. Point CHINA_LOCAL_DATA_DIR to data/raw/ so load_player_box finds local files.
      3. For each year not yet cached: try ONE quick download; if it succeeds save to disk.
         If it fails (no VPN, no internet), just continue — injury features degrade to 0.0.
      4. After this, the cycle loop's load_player_box calls hit local disk (instant) or
         fail in <3s if the file isn't there — never blocking for 40s.
    """
    import src.phase1_build.player_impact as pi

    # Step 1: fail-fast network settings — must happen BEFORE any fetch attempt
    pi.MAX_RETRIES = 1
    pi.REQUEST_TIMEOUT = 3

    os.makedirs(_RAW_DIR, exist_ok=True)

    # Step 2: point CHINA_LOCAL_DATA_DIR to data/raw/ so local files are found
    if not getattr(config, "CHINA_LOCAL_DATA_DIR", ""):
        config.CHINA_LOCAL_DATA_DIR = _RAW_DIR

    start_year = int(train_cutoff[:4])
    end_year = int(test_end[:4])

    for year in range(start_year, end_year + 1):
        local_path = os.path.join(_RAW_DIR, f"player_box_{year}.parquet")
        if os.path.isfile(local_path):
            logger.info("player_box_%d already cached — skipping.", year)
            continue
        # Step 3: try one quick download (3s timeout, 1 attempt)
        print(f"  Trying to cache player_box_{year}.parquet...")
        df = pi.load_player_box(year)
        if df is not None and not df.empty:
            df.to_parquet(local_path, index=False)
            print(f"  Cached player_box_{year}.parquet ({len(df)} rows)")
        else:
            print(f"  player_box_{year}.parquet unavailable — injury features will be 0.0")


def _row_to_upcoming(row) -> dict:
    """Convert a DataFrame row to the upcoming-games dict format used by build_features_for_inference."""
    return {
        "game_date": str(row["game_date"])[:10],
        "home_team_id": row.get("home_team_id", ""),
        "away_team_id": row.get("away_team_id", ""),
        "home_team_abbr": str(row.get("home_team_abbr", row.get("home_team_id", ""))),
        "away_team_abbr": str(row.get("away_team_abbr", row.get("away_team_id", ""))),
    }


def _finetune(
    model_path: str,
    scaler_path: str,
    all_known: pd.DataFrame,
    new_games: pd.DataFrame,
) -> None:
    """
    Fine-tune the model on new_games, mirroring cycle_manager.py exactly.

    Builds full feature matrix for all_known (sorted), extracts last n_new rows,
    scales with existing scaler, fine-tunes with FINE_TUNE_LR / FINE_TUNE_EPOCHS.
    """
    from src.phase1_build.features import build_features_for_training
    from src.phase1_build.network import load_model, train_model, save_model

    try:
        all_sorted = all_known.sort_values("game_date").reset_index(drop=True)
        X, y = build_features_for_training(all_sorted)
        n_new = len(new_games)
        X_new = X[-n_new:]
        y_new = y[-n_new:]
        if len(X_new) < 5:
            return
        scaler = utils.load_scaler(scaler_path)
        X_new_scaled = scaler.transform(X_new).astype(np.float32)
        model = load_model(model_path)
        train_model(
            model,
            X_new_scaled,
            y_new,
            epochs=config.FINE_TUNE_EPOCHS,
            batch_size=min(config.BATCH_SIZE, len(y_new)),
            lr=config.FINE_TUNE_LR,
        )
        save_model(model, model_path)
        logger.info("Fine-tuned on %d new games.", n_new)
    except Exception as e:
        logger.warning("Fine-tune failed: %s", e)


def _write_holdout_report(result: dict, output_dir: Optional[str] = None) -> str:
    """Write markdown report to TRAINING RESULT/holdout_eval_{ts}.md."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_dir is None:
        output_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "TRAINING RESULT",
        )
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"holdout_eval_{ts}.md")

    accuracy = result.get("accuracy")
    acc_str = f"{accuracy * 100:.1f}%" if accuracy is not None else "N/A"

    lines = [
        "# Holdout Evaluation Report",
        f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Train cutoff:** {result['train_cutoff']}  ",
        f"**Test end:** {result['test_end']}  ",
        f"**Train games:** {result['train_games']}  ",
        "",
        "## Overall",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Accuracy | **{acc_str}** |",
        f"| Correct | {result['correct']} |",
        f"| Total | {result['total']} |",
        "",
        "## Monthly Breakdown",
        "| Month | Correct | Total | Accuracy |",
        "|-------|---------|-------|----------|",
    ]
    for month, stats in sorted(result.get("monthly", {}).items()):
        m_acc = f"{stats['accuracy'] * 100:.1f}%" if stats["accuracy"] is not None else "N/A"
        lines.append(f"| {month} | {stats['correct']} | {stats['total']} | {m_acc} |")

    lines += [
        "",
        "## Per-Cycle Breakdown",
        "| Cycle Start | Correct | Total | Accuracy |",
        "|-------------|---------|-------|----------|",
    ]
    for c in result.get("per_cycle", []):
        c_acc = f"{c['accuracy'] * 100:.1f}%" if c["accuracy"] is not None else "N/A"
        lines.append(f"| {c['cycle_start']} | {c['correct']} | {c['total']} | {c_acc} |")

    with open(path, "w") as f:
        f.write("\n".join(lines))
    logger.info("Holdout report saved to %s", path)
    return path
