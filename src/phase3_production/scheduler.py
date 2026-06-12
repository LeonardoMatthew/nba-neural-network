"""
Phase 3.1 — Automated scheduler for the NBA prediction pipeline.

Schedule (all times in Asia/Shanghai, CST = UTC+8):
  Daily  10:00 AM  — ingest: pull latest game logs from hoopR (China mode)
  Daily   5:00 PM  — predict: evaluate last predictions + fine-tune + new predictions
  Daily   8:00 AM  — evaluate: refresh completed game results, log rolling accuracy
  Weekly  Sun 3:00 AM — full retrain: rebuild model from scratch on all historical data

Usage:
  python main.py --scheduler              # start (blocks until Ctrl+C)
  python main.py --scheduler --timezone UTC  # override timezone (default: Asia/Shanghai)
  python main.py --scheduler --dry-run    # print schedule without starting

State file: data/checkpoints/scheduler_status.json
Log file:   logs/scheduler.log
"""

import json
import logging
import os
import traceback
from datetime import datetime
from typing import Optional

from src import config

# ---------------------------------------------------------------------------
# Logging setup — writes to both console and logs/scheduler.log
# ---------------------------------------------------------------------------

LOG_DIR = os.path.join(os.path.dirname(config.CHECKPOINTS_DIR), "..", "logs")
LOG_DIR = os.path.normpath(LOG_DIR)
LOG_FILE = os.path.join(LOG_DIR, "scheduler.log")
STATUS_FILE = os.path.join(config.CHECKPOINTS_DIR, "scheduler_status.json")

DEFAULT_TIMEZONE = "Asia/Shanghai"


def _setup_logging(log_file: str = LOG_FILE) -> logging.Logger:
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger = logging.getLogger("nba_scheduler")
    if logger.handlers:
        return logger  # already set up
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Status tracking
# ---------------------------------------------------------------------------

def _load_status() -> dict:
    if os.path.isfile(STATUS_FILE):
        try:
            with open(STATUS_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_status(key: str, value: dict) -> None:
    os.makedirs(os.path.dirname(STATUS_FILE), exist_ok=True)
    status = _load_status()
    status[key] = value
    try:
        with open(STATUS_FILE, "w") as f:
            json.dump(status, f, indent=2)
    except Exception:
        pass


def _record_run(job_name: str, success: bool, detail: str = "") -> None:
    _save_status(job_name, {
        "last_run": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "success": success,
        "detail": detail,
    })


# ---------------------------------------------------------------------------
# Job: Ingest (daily 10am)
# ---------------------------------------------------------------------------

def job_ingest() -> None:
    """Pull latest game logs from hoopR (China-accessible parquet files)."""
    logger = _setup_logging()
    logger.info("=== JOB: ingest starting ===")
    try:
        from src import config as cfg
        date_to = cfg.get_today_iso()
        try:
            from src.phase0_ingest.phase0_ingest_chineseversion import run_china_ingest
            paths = run_china_ingest(date_to_iso=date_to)
            detail = f"wrote {len(paths)} file(s): {paths}"
        except Exception:
            from src.phase0_ingest import run_ingest_with_fallback
            paths = run_ingest_with_fallback(date_to_iso=date_to)
            detail = f"fallback ingest: {len(paths)} file(s)"
        logger.info("Ingest complete — %s", detail)
        _record_run("ingest", True, detail)
    except Exception as exc:
        msg = traceback.format_exc()
        logger.error("Ingest FAILED:\n%s", msg)
        _record_run("ingest", False, str(exc))


# ---------------------------------------------------------------------------
# Job: Predict (daily 5pm)
# ---------------------------------------------------------------------------

def job_predict() -> None:
    """Evaluate last predictions, fine-tune on new results, generate new predictions."""
    logger = _setup_logging()
    logger.info("=== JOB: predict starting ===")
    try:
        from src.phase2_continuous.cycle_manager import run_cycle
        result = run_cycle()
        accuracy = result.get("accuracy")
        n_pred = result.get("n_predictions", 0)
        acc_str = f"{accuracy*100:.1f}%" if accuracy is not None else "N/A"
        detail = f"cycle accuracy={acc_str}, predictions={n_pred}"
        logger.info("Predict complete — %s", detail)
        _record_run("predict", True, detail)
    except Exception as exc:
        msg = traceback.format_exc()
        logger.error("Predict FAILED:\n%s", msg)
        _record_run("predict", False, str(exc))


# ---------------------------------------------------------------------------
# Job: Evaluate (daily 8am)
# ---------------------------------------------------------------------------

def job_evaluate() -> None:
    """Refresh completed game results and log rolling accuracy."""
    logger = _setup_logging()
    logger.info("=== JOB: evaluate starting ===")
    try:
        from src.phase2_continuous.fetch_evaluation_results import refresh_raw_for_evaluation_inter
        from src.phase2_continuous.evaluator import evaluate_predictions
        from src.phase1_build.runner import PREDICTIONS_PATH

        n_refreshed = refresh_raw_for_evaluation_inter(PREDICTIONS_PATH)
        logger.info("Refreshed %d game result(s).", n_refreshed)

        eval_result = evaluate_predictions(PREDICTIONS_PATH)
        accuracy = eval_result.get("accuracy")
        total = eval_result.get("total", 0)
        correct = eval_result.get("correct", 0)

        if total > 0:
            acc_str = f"{accuracy*100:.1f}%" if accuracy is not None else "N/A"
            detail = f"{correct}/{total} = {acc_str} (cumulative)"
            logger.info("Evaluation: %s", detail)

            # Step 3.3 monitoring: rolling accuracy + alert check
            try:
                from src.phase3_production.monitor import check_and_alert, compute_rolling_accuracy
                results = eval_result.get("results", [])
                rolling_acc = compute_rolling_accuracy(results)
                if rolling_acc is not None:
                    logger.info("Rolling 30-game accuracy: %.1f%%", rolling_acc * 100)
                    detail += f" | rolling_30={rolling_acc*100:.1f}%"
                stats = {
                    "accuracy": accuracy,
                    "total": total,
                    "correct": correct,
                    "rolling_30": rolling_acc,
                    "results": results,
                    "alert": rolling_acc is not None and rolling_acc < 0.65,
                }
                check_and_alert(stats)
            except Exception:
                pass  # monitoring failure must not break the evaluate job
        else:
            detail = "no evaluated games"
            logger.info("No games to evaluate yet.")

        _record_run("evaluate", True, detail)
    except Exception as exc:
        msg = traceback.format_exc()
        logger.error("Evaluate FAILED:\n%s", msg)
        _record_run("evaluate", False, str(exc))


# ---------------------------------------------------------------------------
# Job: Weekly full retrain (Sunday 3am)
# ---------------------------------------------------------------------------

def job_weekly_retrain() -> None:
    """Full model retrain on all historical data (runs every Sunday at 3am)."""
    logger = _setup_logging()
    logger.info("=== JOB: weekly_retrain starting ===")
    try:
        from src.phase1_build.runner import run_phase1
        result = run_phase1()
        accuracy = result.get("accuracy")
        acc_str = f"{accuracy*100:.1f}%" if accuracy is not None else "N/A"
        detail = f"retrain complete, train accuracy={acc_str}"
        logger.info("Weekly retrain complete — %s", detail)
        _record_run("weekly_retrain", True, detail)
    except Exception as exc:
        msg = traceback.format_exc()
        logger.error("Weekly retrain FAILED:\n%s", msg)
        _record_run("weekly_retrain", False, str(exc))


# ---------------------------------------------------------------------------
# Scheduler setup
# ---------------------------------------------------------------------------

def build_scheduler(timezone: str = DEFAULT_TIMEZONE):
    """Build and return a configured BlockingScheduler (not yet started)."""
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    scheduler = BlockingScheduler(timezone=timezone)

    # Daily 10:00 AM — ingest
    scheduler.add_job(
        job_ingest,
        CronTrigger(hour=10, minute=0, timezone=timezone),
        id="ingest",
        name="Daily ingest (hoopR)",
        misfire_grace_time=1800,  # 30 min grace if scheduler was down
        replace_existing=True,
    )

    # Daily 5:00 PM — predict
    scheduler.add_job(
        job_predict,
        CronTrigger(hour=17, minute=0, timezone=timezone),
        id="predict",
        name="Daily predict (cycle)",
        misfire_grace_time=1800,
        replace_existing=True,
    )

    # Daily 8:00 AM — evaluate
    scheduler.add_job(
        job_evaluate,
        CronTrigger(hour=8, minute=0, timezone=timezone),
        id="evaluate",
        name="Daily evaluate",
        misfire_grace_time=1800,
        replace_existing=True,
    )

    # Weekly Sunday 3:00 AM — full retrain
    scheduler.add_job(
        job_weekly_retrain,
        CronTrigger(day_of_week="sun", hour=3, minute=0, timezone=timezone),
        id="weekly_retrain",
        name="Weekly full retrain",
        misfire_grace_time=3600,  # 1 hour grace
        replace_existing=True,
    )

    return scheduler


def print_schedule(timezone: str = DEFAULT_TIMEZONE) -> None:
    """Print the next scheduled run time for each job (dry-run mode)."""
    scheduler = build_scheduler(timezone)
    print(f"\nNBA Prediction Model — Scheduled Jobs ({timezone})")
    print("=" * 60)
    for job in scheduler.get_jobs():
        print(f"  {job.name:<30} trigger: {job.trigger}")
    print()


def run_scheduler(timezone: str = DEFAULT_TIMEZONE, dry_run: bool = False) -> None:
    """
    Start the blocking scheduler. Runs until Ctrl+C.

    Args:
        timezone: Timezone for all cron jobs (default: Asia/Shanghai).
        dry_run:  If True, print schedule and exit without starting.
    """
    logger = _setup_logging()

    if dry_run:
        print_schedule(timezone)
        return

    scheduler = build_scheduler(timezone)
    logger.info("Starting NBA scheduler (timezone=%s). Press Ctrl+C to stop.", timezone)
    logger.info("Jobs scheduled:")
    for job in scheduler.get_jobs():
        logger.info("  %-30s %s", job.name, job.trigger)

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")
