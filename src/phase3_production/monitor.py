"""
Phase 3.3 — Monitoring: rolling accuracy tracker, alert threshold, monthly report.

Features:
  - Rolling N-game accuracy computed from evaluate_predictions output
  - Alert logged (and optionally raised) when rolling accuracy drops below threshold
  - Monthly accuracy report written to logs/monthly_report_{YYYY_MM}.md
  - Callable from scheduler (job_evaluate already logs rolling 30-game; this module
    provides the persistent alert history and report generation)

Usage (standalone):
  python main.py --monitor              # run evaluation + alert check + log status
  python main.py --monitor --report     # also write monthly report

Alert config (from src/config.py, with fallback defaults here):
  MONITOR_ROLLING_WINDOW  = 30   (games)
  MONITOR_ALERT_THRESHOLD = 0.65 (65%)
"""

import json
import logging
import os
from datetime import datetime
from typing import Any

from src import config

# ---------------------------------------------------------------------------
# Constants (fall back to defaults if not in config)
# ---------------------------------------------------------------------------

ROLLING_WINDOW: int = getattr(config, "MONITOR_ROLLING_WINDOW", 30)
ALERT_THRESHOLD: float = getattr(config, "MONITOR_ALERT_THRESHOLD", 0.65)

LOG_DIR = os.path.normpath(
    os.path.join(os.path.dirname(config.CHECKPOINTS_DIR), "..", "logs")
)
ALERT_LOG_FILE = os.path.join(LOG_DIR, "accuracy_alerts.log")
MONITOR_STATUS_FILE = os.path.join(config.CHECKPOINTS_DIR, "monitor_status.json")


def _setup_logging() -> logging.Logger:
    os.makedirs(LOG_DIR, exist_ok=True)
    logger = logging.getLogger("nba_monitor")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(ALERT_LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Core accuracy helpers
# ---------------------------------------------------------------------------

def compute_rolling_accuracy(results: list[dict], n: int = ROLLING_WINDOW) -> float | None:
    """
    Return rolling accuracy over the last n evaluated games.

    Args:
        results: list of {correct: bool, ...} dicts from evaluate_predictions.
        n:       window size (default: ROLLING_WINDOW).

    Returns:
        float in [0, 1] or None if fewer than n results.
    """
    if len(results) < n:
        return None
    window = results[-n:]
    return sum(1 for r in window if r.get("correct")) / n


def get_accuracy_stats(predictions_path: str | None = None) -> dict[str, Any]:
    """
    Run evaluate_predictions and return full accuracy stats.

    Returns:
        {
          accuracy: float | None,
          total: int,
          correct: int,
          rolling_30: float | None,  (rolling over ROLLING_WINDOW games)
          results: list[dict],
          alert: bool,               (True if rolling < ALERT_THRESHOLD)
        }
    """
    from src.phase2_continuous.evaluator import evaluate_predictions
    from src.phase1_build.runner import PREDICTIONS_PATH

    path = predictions_path or PREDICTIONS_PATH
    result = evaluate_predictions(path)
    results = result.get("results", [])
    rolling = compute_rolling_accuracy(results, ROLLING_WINDOW)
    alert = rolling is not None and rolling < ALERT_THRESHOLD

    return {
        "accuracy": result.get("accuracy"),
        "total": result.get("total", 0),
        "correct": result.get("correct", 0),
        "rolling_30": rolling,
        "results": results,
        "alert": alert,
    }


# ---------------------------------------------------------------------------
# Alert
# ---------------------------------------------------------------------------

def check_and_alert(stats: dict[str, Any] | None = None) -> bool:
    """
    Check rolling accuracy; log an alert if below threshold.

    Args:
        stats: pre-computed stats dict (from get_accuracy_stats). If None, computed here.

    Returns:
        True if alert was triggered, False otherwise.
    """
    logger = _setup_logging()
    if stats is None:
        stats = get_accuracy_stats()

    rolling = stats.get("rolling_30")
    total = stats.get("total", 0)
    accuracy = stats.get("accuracy")
    acc_str = f"{accuracy * 100:.1f}%" if accuracy is not None else "N/A"

    if rolling is None:
        logger.info(
            "Monitor: fewer than %d evaluated games (%d total); skipping alert check.",
            ROLLING_WINDOW, total,
        )
        _save_status(rolling=None, alert=False, total=total, cumulative=accuracy)
        return False

    rolling_str = f"{rolling * 100:.1f}%"
    logger.info(
        "Monitor: rolling_%d=%.1f%% | cumulative=%s | total=%d",
        ROLLING_WINDOW, rolling * 100, acc_str, total,
    )

    if stats.get("alert"):
        logger.warning(
            "ACCURACY ALERT: rolling_%d=%.1f%% is BELOW threshold %.1f%%! "
            "Check model for drift or data issues.",
            ROLLING_WINDOW, rolling * 100, ALERT_THRESHOLD * 100,
        )
        _save_status(rolling=rolling, alert=True, total=total, cumulative=accuracy)
        return True

    logger.info(
        "Monitor: rolling_%d=%s is OK (threshold=%.1f%%).",
        ROLLING_WINDOW, rolling_str, ALERT_THRESHOLD * 100,
    )
    _save_status(rolling=rolling, alert=False, total=total, cumulative=accuracy)
    return False


def _save_status(rolling: float | None, alert: bool, total: int, cumulative: float | None) -> None:
    """Persist latest monitor run to monitor_status.json."""
    os.makedirs(os.path.dirname(MONITOR_STATUS_FILE), exist_ok=True)
    status = {
        "last_check": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        f"rolling_{ROLLING_WINDOW}": rolling,
        "alert": alert,
        "total_evaluated": total,
        "cumulative_accuracy": cumulative,
        "threshold": ALERT_THRESHOLD,
    }
    try:
        with open(MONITOR_STATUS_FILE, "w") as f:
            json.dump(status, f, indent=2)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Monthly report
# ---------------------------------------------------------------------------

def write_monthly_report(
    stats: dict[str, Any] | None = None,
    year: int | None = None,
    month: int | None = None,
) -> str:
    """
    Write a monthly accuracy report to logs/monthly_report_{YYYY_MM}.md.

    Args:
        stats:  pre-computed stats dict. If None, computed here.
        year:   report year (default: current).
        month:  report month (default: current).

    Returns:
        Path to written report file.
    """
    logger = _setup_logging()
    if stats is None:
        stats = get_accuracy_stats()

    now = datetime.now()
    yr = year or now.year
    mo = month or now.month

    # Filter results to the target month
    results = stats.get("results", [])
    month_results = [
        r for r in results
        if str(r.get("game_date", ""))[:7] == f"{yr:04d}-{mo:02d}"
    ]
    month_total = len(month_results)
    month_correct = sum(1 for r in month_results if r.get("correct"))
    month_acc = month_correct / month_total if month_total > 0 else None

    # Cumulative
    cumulative = stats.get("accuracy")
    total = stats.get("total", 0)
    correct = stats.get("correct", 0)
    rolling = stats.get("rolling_30")

    acc_str = f"{cumulative * 100:.1f}%" if cumulative is not None else "N/A"
    month_acc_str = f"{month_acc * 100:.1f}%" if month_acc is not None else "N/A (no games this month)"
    rolling_str = f"{rolling * 100:.1f}%" if rolling is not None else f"N/A (need {ROLLING_WINDOW}+ games)"
    alert_line = (
        f"> **ALERT**: Rolling {ROLLING_WINDOW}-game accuracy {rolling_str} is below "
        f"threshold {ALERT_THRESHOLD * 100:.1f}%."
        if stats.get("alert") else ""
    )

    # Per-date breakdown for this month
    date_lines = []
    by_date: dict[str, list] = {}
    for r in month_results:
        d = str(r.get("game_date", ""))[:10]
        by_date.setdefault(d, []).append(r)
    for d in sorted(by_date):
        day_r = by_date[d]
        day_c = sum(1 for x in day_r if x.get("correct"))
        day_a = day_c / len(day_r)
        date_lines.append(f"| {d} | {day_c}/{len(day_r)} | {day_a * 100:.1f}% |")

    date_table = (
        "| Date | Correct | Accuracy |\n|------|---------|----------|\n"
        + "\n".join(date_lines)
        if date_lines else "_No games evaluated this month._"
    )

    report = f"""# NBA Model Monthly Report — {yr:04d}-{mo:02d}

**Generated:** {now.strftime("%Y-%m-%d %H:%M:%S")}

---

## This Month ({yr:04d}-{mo:02d})

| Metric | Value |
|--------|-------|
| Games evaluated | {month_total} |
| Correct predictions | {month_correct} |
| Monthly accuracy | {month_acc_str} |

{date_table}

---

## Cumulative (All Time)

| Metric | Value |
|--------|-------|
| Games evaluated | {total} |
| Correct predictions | {correct} |
| Cumulative accuracy | {acc_str} |
| Rolling {ROLLING_WINDOW}-game accuracy | {rolling_str} |
| Alert threshold | {ALERT_THRESHOLD * 100:.1f}% |

{alert_line}

---

_Report generated by `python main.py --monitor --report`_
"""

    os.makedirs(LOG_DIR, exist_ok=True)
    report_path = os.path.join(LOG_DIR, f"monthly_report_{yr:04d}_{mo:02d}.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info("Monthly report written: %s", report_path)
    return report_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_monitor(write_report: bool = False) -> dict[str, Any]:
    """
    Run the full monitoring check: evaluate → alert check → optional report.

    Args:
        write_report: if True, also write the monthly markdown report.

    Returns:
        Stats dict with accuracy, rolling, alert flag.
    """
    logger = _setup_logging()
    logger.info("=== Monitor run starting ===")

    stats = get_accuracy_stats()
    alerted = check_and_alert(stats)

    if write_report:
        path = write_monthly_report(stats)
        logger.info("Report: %s", path)

    logger.info(
        "=== Monitor run complete: cumulative=%s, rolling_%d=%s, alert=%s ===",
        f"{stats['accuracy'] * 100:.1f}%" if stats["accuracy"] is not None else "N/A",
        ROLLING_WINDOW,
        f"{stats['rolling_30'] * 100:.1f}%" if stats["rolling_30"] is not None else "N/A",
        alerted,
    )
    return stats
