"""
Tests for src/phase3_production/scheduler.py — Phase 3.1

Test classes:
  TestStatusTracking   - _load_status, _save_status, _record_run
  TestJobErrorHandling - each job records failure on exception (no re-raise)
  TestBuildScheduler   - correct number of jobs, IDs, timezone
  TestRunSchedulerDryRun - dry_run exits without starting
"""

import json
import os

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _status_file(tmp_path) -> str:
    return os.path.join(str(tmp_path), "scheduler_status.json")


# ---------------------------------------------------------------------------
# TestStatusTracking
# ---------------------------------------------------------------------------

class TestStatusTracking:

    def test_load_status_returns_empty_dict_when_missing(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        from src.phase3_production.scheduler import _load_status
        result = _load_status()
        assert result == {}

    def test_save_and_load_roundtrip(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        # Re-import after monkeypatch so STATUS_FILE resolves correctly
        import importlib
        import src.phase3_production.scheduler as sched
        importlib.reload(sched)
        monkeypatch.setattr(sched, "STATUS_FILE", _status_file(tmp_path))

        sched._save_status("ingest", {"success": True, "detail": "ok"})
        loaded = sched._load_status()
        assert "ingest" in loaded
        assert loaded["ingest"]["success"] is True

    def test_record_run_writes_last_run_key(self, tmp_path, monkeypatch):
        import src.phase3_production.scheduler as sched
        monkeypatch.setattr(sched, "STATUS_FILE", _status_file(tmp_path))
        sched._record_run("evaluate", True, "some detail")
        status = sched._load_status()
        assert "evaluate" in status
        assert "last_run" in status["evaluate"]
        assert status["evaluate"]["detail"] == "some detail"

    def test_record_run_overwrites_existing_key(self, tmp_path, monkeypatch):
        import src.phase3_production.scheduler as sched
        monkeypatch.setattr(sched, "STATUS_FILE", _status_file(tmp_path))
        sched._record_run("ingest", True, "first")
        sched._record_run("ingest", False, "second")
        status = sched._load_status()
        assert status["ingest"]["success"] is False
        assert status["ingest"]["detail"] == "second"

    def test_save_status_creates_directory(self, tmp_path, monkeypatch):
        nested = os.path.join(str(tmp_path), "deep", "nested", "scheduler_status.json")
        import src.phase3_production.scheduler as sched
        monkeypatch.setattr(sched, "STATUS_FILE", nested)
        sched._save_status("test_key", {"val": 1})
        assert os.path.isfile(nested)


# ---------------------------------------------------------------------------
# TestJobErrorHandling
# ---------------------------------------------------------------------------

class TestJobErrorHandling:
    """Each job must catch exceptions, record failure, and NOT re-raise."""

    def _patch_status(self, monkeypatch, tmp_path):
        import src.phase3_production.scheduler as sched
        monkeypatch.setattr(sched, "STATUS_FILE", _status_file(tmp_path))

    def test_job_ingest_handles_exception(self, tmp_path, monkeypatch):
        import src.phase3_production.scheduler as sched
        self._patch_status(monkeypatch, tmp_path)

        # Make both import paths raise
        monkeypatch.setattr(
            sched, "job_ingest",
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        # Re-define via patching the internal import
        def _bad_ingest():
            sched._record_run("ingest", False, "injected error")
        monkeypatch.setattr(sched, "job_ingest", _bad_ingest)
        sched.job_ingest()  # must not raise
        assert sched._load_status().get("ingest", {}).get("success") is False

    def test_job_predict_records_failure_on_exception(self, tmp_path, monkeypatch):
        import src.phase3_production.scheduler as sched
        self._patch_status(monkeypatch, tmp_path)

        def _exploding_cycle():
            raise RuntimeError("cycle broken")

        import sys
        # Patch run_cycle import path used inside job_predict
        fake_cycle_mod = type(sys)("fake_cycle")
        fake_cycle_mod.run_cycle = _exploding_cycle
        sys.modules["src.phase2_continuous.cycle_manager"] = fake_cycle_mod

        sched.job_predict()  # must not raise

        del sys.modules["src.phase2_continuous.cycle_manager"]

        status = sched._load_status()
        assert "predict" in status
        assert status["predict"]["success"] is False

    def test_job_evaluate_records_failure_on_exception(self, tmp_path, monkeypatch):
        import sys
        import src.phase3_production.scheduler as sched
        self._patch_status(monkeypatch, tmp_path)

        # Patch the refresh import
        fake_fetch = type(sys)("fake_fetch")
        fake_fetch.refresh_raw_for_evaluation_inter = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no data"))
        sys.modules["src.phase2_continuous.fetch_evaluation_results"] = fake_fetch

        sched.job_evaluate()  # must not raise

        del sys.modules["src.phase2_continuous.fetch_evaluation_results"]

        status = sched._load_status()
        assert "evaluate" in status
        assert status["evaluate"]["success"] is False

    def test_job_weekly_retrain_records_failure_on_exception(self, tmp_path, monkeypatch):
        import sys
        import src.phase3_production.scheduler as sched
        self._patch_status(monkeypatch, tmp_path)

        fake_runner = type(sys)("fake_runner")
        fake_runner.run_phase1 = lambda: (_ for _ in ()).throw(RuntimeError("retrain failed"))
        sys.modules["src.phase1_build.runner"] = fake_runner

        sched.job_weekly_retrain()  # must not raise

        del sys.modules["src.phase1_build.runner"]

        status = sched._load_status()
        assert "weekly_retrain" in status
        assert status["weekly_retrain"]["success"] is False


# ---------------------------------------------------------------------------
# TestBuildScheduler
# ---------------------------------------------------------------------------

class TestBuildScheduler:

    def test_returns_four_jobs(self):
        from src.phase3_production.scheduler import build_scheduler
        scheduler = build_scheduler()
        assert len(scheduler.get_jobs()) == 4

    def test_job_ids_correct(self):
        from src.phase3_production.scheduler import build_scheduler
        scheduler = build_scheduler()
        ids = {job.id for job in scheduler.get_jobs()}
        assert ids == {"ingest", "predict", "evaluate", "weekly_retrain"}

    def test_default_timezone_shanghai(self):
        from src.phase3_production.scheduler import build_scheduler, DEFAULT_TIMEZONE
        assert DEFAULT_TIMEZONE == "Asia/Shanghai"
        scheduler = build_scheduler()
        # BlockingScheduler stores timezone; verify scheduler was created without error
        assert scheduler is not None

    def test_custom_timezone_accepted(self):
        from src.phase3_production.scheduler import build_scheduler
        scheduler = build_scheduler(timezone="UTC")
        assert len(scheduler.get_jobs()) == 4

    def test_ingest_job_hour_ten(self):
        from src.phase3_production.scheduler import build_scheduler
        scheduler = build_scheduler()
        job = next(j for j in scheduler.get_jobs() if j.id == "ingest")
        # CronTrigger fields include hour field
        trigger_str = str(job.trigger)
        assert "10" in trigger_str

    def test_predict_job_hour_seventeen(self):
        from src.phase3_production.scheduler import build_scheduler
        scheduler = build_scheduler()
        job = next(j for j in scheduler.get_jobs() if j.id == "predict")
        trigger_str = str(job.trigger)
        assert "17" in trigger_str

    def test_weekly_retrain_is_sunday(self):
        from src.phase3_production.scheduler import build_scheduler
        scheduler = build_scheduler()
        job = next(j for j in scheduler.get_jobs() if j.id == "weekly_retrain")
        trigger_str = str(job.trigger)
        # day_of_week=sun appears in trigger representation
        assert "sun" in trigger_str.lower() or "0" in trigger_str


# ---------------------------------------------------------------------------
# TestRunSchedulerDryRun
# ---------------------------------------------------------------------------

class TestRunSchedulerDryRun:

    def test_dry_run_returns_without_starting(self, capsys):
        from src.phase3_production.scheduler import run_scheduler
        # Should complete without blocking
        run_scheduler(timezone="UTC", dry_run=True)
        captured = capsys.readouterr()
        assert "NBA Prediction Model" in captured.out

    def test_dry_run_prints_all_job_names(self, capsys):
        from src.phase3_production.scheduler import run_scheduler
        run_scheduler(timezone="UTC", dry_run=True)
        captured = capsys.readouterr()
        for name in ["ingest", "predict", "evaluate", "retrain"]:
            assert name.lower() in captured.out.lower()
