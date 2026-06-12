"""
Tests for src/phase3_production/monitor.py — Phase 3.3

Test classes:
  TestComputeRollingAccuracy  - rolling accuracy math
  TestCheckAndAlert           - alert logic + status file write
  TestWriteMonthlyReport      - report file creation + content
  TestRunMonitor              - end-to-end with mocked evaluator
"""

import json
import os

import pytest


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_results(n: int, correct_fraction: float = 0.7) -> list[dict]:
    """Generate n fake evaluated game results."""
    results = []
    for i in range(n):
        results.append({
            "game_date": f"2026-03-{(i % 28) + 1:02d}",
            "home": "NYK",
            "away": "BOS",
            "predicted_winner": "NYK",
            "actual_winner": "home",
            "correct": (i / n) < correct_fraction,
        })
    return results


# ---------------------------------------------------------------------------
# TestComputeRollingAccuracy
# ---------------------------------------------------------------------------

class TestComputeRollingAccuracy:

    def test_returns_none_when_fewer_than_n(self):
        from src.phase3_production.monitor import compute_rolling_accuracy
        results = _make_results(10)
        assert compute_rolling_accuracy(results, n=30) is None

    def test_returns_none_when_empty(self):
        from src.phase3_production.monitor import compute_rolling_accuracy
        assert compute_rolling_accuracy([], n=30) is None

    def test_exact_n_games_returns_value(self):
        from src.phase3_production.monitor import compute_rolling_accuracy
        results = _make_results(30, correct_fraction=0.7)
        acc = compute_rolling_accuracy(results, n=30)
        assert acc is not None
        assert 0.0 <= acc <= 1.0

    def test_uses_last_n_not_first_n(self):
        from src.phase3_production.monitor import compute_rolling_accuracy
        # First 30 games: all wrong. Last 30: all correct.
        bad = [{"correct": False} for _ in range(30)]
        good = [{"correct": True} for _ in range(30)]
        results = bad + good
        acc = compute_rolling_accuracy(results, n=30)
        assert acc == pytest.approx(1.0)

    def test_all_correct(self):
        from src.phase3_production.monitor import compute_rolling_accuracy
        results = [{"correct": True}] * 40
        assert compute_rolling_accuracy(results, n=30) == pytest.approx(1.0)

    def test_all_wrong(self):
        from src.phase3_production.monitor import compute_rolling_accuracy
        results = [{"correct": False}] * 40
        assert compute_rolling_accuracy(results, n=30) == pytest.approx(0.0)

    def test_custom_window(self):
        from src.phase3_production.monitor import compute_rolling_accuracy
        results = [{"correct": True}] * 5 + [{"correct": False}] * 5
        acc = compute_rolling_accuracy(results, n=10)
        assert acc == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# TestCheckAndAlert
# ---------------------------------------------------------------------------

class TestCheckAndAlert:

    def _make_stats(self, rolling: float | None, total: int = 50):
        return {
            "accuracy": 0.72,
            "total": total,
            "correct": int(total * 0.72),
            "rolling_30": rolling,
            "results": [],
            "alert": rolling is not None and rolling < 0.65,
        }

    def test_no_alert_when_rolling_above_threshold(self, tmp_path, monkeypatch):
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "MONITOR_STATUS_FILE", str(tmp_path / "monitor_status.json"))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        stats = self._make_stats(rolling=0.70)
        alerted = mon.check_and_alert(stats)
        assert alerted is False

    def test_alert_when_rolling_below_threshold(self, tmp_path, monkeypatch):
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "MONITOR_STATUS_FILE", str(tmp_path / "monitor_status.json"))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        stats = self._make_stats(rolling=0.55)
        alerted = mon.check_and_alert(stats)
        assert alerted is True

    def test_no_alert_when_rolling_is_none(self, tmp_path, monkeypatch):
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "MONITOR_STATUS_FILE", str(tmp_path / "monitor_status.json"))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        stats = self._make_stats(rolling=None, total=10)
        alerted = mon.check_and_alert(stats)
        assert alerted is False

    def test_status_file_written(self, tmp_path, monkeypatch):
        import src.phase3_production.monitor as mon
        status_path = str(tmp_path / "monitor_status.json")
        monkeypatch.setattr(mon, "MONITOR_STATUS_FILE", status_path)
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        stats = self._make_stats(rolling=0.72)
        mon.check_and_alert(stats)
        assert os.path.isfile(status_path)
        with open(status_path) as f:
            saved = json.load(f)
        assert "last_check" in saved
        assert saved["alert"] is False

    def test_alert_flag_true_in_status_file(self, tmp_path, monkeypatch):
        import src.phase3_production.monitor as mon
        status_path = str(tmp_path / "monitor_status.json")
        monkeypatch.setattr(mon, "MONITOR_STATUS_FILE", status_path)
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        stats = self._make_stats(rolling=0.50)
        mon.check_and_alert(stats)
        with open(status_path) as f:
            saved = json.load(f)
        assert saved["alert"] is True

    def test_exactly_at_threshold_is_not_alert(self, tmp_path, monkeypatch):
        """Rolling == threshold exactly: should NOT trigger alert (boundary is strict <)."""
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "MONITOR_STATUS_FILE", str(tmp_path / "monitor_status.json"))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        monkeypatch.setattr(mon, "ALERT_THRESHOLD", 0.65)
        stats = {**self._make_stats(rolling=0.65), "alert": False}
        alerted = mon.check_and_alert(stats)
        assert alerted is False


# ---------------------------------------------------------------------------
# TestWriteMonthlyReport
# ---------------------------------------------------------------------------

class TestWriteMonthlyReport:

    def _make_stats_with_results(self, n: int = 40):
        results = []
        for i in range(n):
            results.append({
                "game_date": f"2026-03-{(i % 28) + 1:02d}",
                "home": "NYK", "away": "BOS",
                "predicted_winner": "NYK", "actual_winner": "home",
                "correct": i % 3 != 0,
            })
        correct = sum(1 for r in results if r["correct"])
        return {
            "accuracy": correct / n,
            "total": n, "correct": correct,
            "rolling_30": correct / n,
            "results": results,
            "alert": False,
        }

    def test_creates_report_file(self, tmp_path, monkeypatch):
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "LOG_DIR", str(tmp_path))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        stats = self._make_stats_with_results()
        path = mon.write_monthly_report(stats, year=2026, month=3)
        assert os.path.isfile(path)

    def test_report_filename_includes_year_month(self, tmp_path, monkeypatch):
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "LOG_DIR", str(tmp_path))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        stats = self._make_stats_with_results()
        path = mon.write_monthly_report(stats, year=2026, month=3)
        assert "2026_03" in os.path.basename(path)

    def test_report_contains_accuracy(self, tmp_path, monkeypatch):
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "LOG_DIR", str(tmp_path))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        stats = self._make_stats_with_results(40)
        path = mon.write_monthly_report(stats, year=2026, month=3)
        content = open(path).read()
        assert "2026-03" in content
        assert "%" in content

    def test_report_contains_alert_when_flagged(self, tmp_path, monkeypatch):
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "LOG_DIR", str(tmp_path))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        stats = self._make_stats_with_results()
        stats["alert"] = True
        stats["rolling_30"] = 0.55
        path = mon.write_monthly_report(stats, year=2026, month=3)
        content = open(path).read()
        assert "ALERT" in content

    def test_empty_month_report_has_no_games_line(self, tmp_path, monkeypatch):
        """Report for a month with no results should say 'No games'."""
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "LOG_DIR", str(tmp_path))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        # Results are all in March; report for April → no games
        stats = self._make_stats_with_results(30)
        path = mon.write_monthly_report(stats, year=2026, month=4)
        content = open(path).read()
        assert "No games" in content


# ---------------------------------------------------------------------------
# TestRunMonitor
# ---------------------------------------------------------------------------

class TestRunMonitor:

    def test_run_monitor_returns_stats_dict(self, tmp_path, monkeypatch):
        import sys
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "MONITOR_STATUS_FILE", str(tmp_path / "monitor_status.json"))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))

        # Patch evaluate_predictions to return controlled data
        fake_eval = type(sys)("fake_eval")
        fake_eval.evaluate_predictions = lambda *a, **kw: {
            "accuracy": 0.72, "total": 50, "correct": 36,
            "results": _make_results(50, 0.72),
        }
        fake_runner = type(sys)("fake_runner")
        fake_runner.PREDICTIONS_PATH = str(tmp_path / "preds.csv")
        sys.modules["src.phase2_continuous.evaluator"] = fake_eval
        sys.modules["src.phase1_build.runner"] = fake_runner

        result = mon.run_monitor(write_report=False)

        del sys.modules["src.phase2_continuous.evaluator"]
        del sys.modules["src.phase1_build.runner"]

        assert "accuracy" in result
        assert "total" in result
        assert "rolling_30" in result
        assert "alert" in result

    def test_run_monitor_with_report_creates_file(self, tmp_path, monkeypatch):
        import sys
        import src.phase3_production.monitor as mon
        monkeypatch.setattr(mon, "MONITOR_STATUS_FILE", str(tmp_path / "monitor_status.json"))
        monkeypatch.setattr(mon, "ALERT_LOG_FILE", str(tmp_path / "alerts.log"))
        monkeypatch.setattr(mon, "LOG_DIR", str(tmp_path))

        fake_eval = type(sys)("fake_eval")
        fake_eval.evaluate_predictions = lambda *a, **kw: {
            "accuracy": 0.72, "total": 50, "correct": 36,
            "results": _make_results(50, 0.72),
        }
        fake_runner = type(sys)("fake_runner")
        fake_runner.PREDICTIONS_PATH = str(tmp_path / "preds.csv")
        sys.modules["src.phase2_continuous.evaluator"] = fake_eval
        sys.modules["src.phase1_build.runner"] = fake_runner

        mon.run_monitor(write_report=True)

        del sys.modules["src.phase2_continuous.evaluator"]
        del sys.modules["src.phase1_build.runner"]

        reports = [f for f in os.listdir(tmp_path) if f.startswith("monthly_report")]
        assert len(reports) == 1
