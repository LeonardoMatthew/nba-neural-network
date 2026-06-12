#!/usr/bin/env python3
"""Entry point for NBA Neural Network (continuous learning system)."""
import argparse
import sys

# Ensure project root is on path when running as script
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="NBA Neural Network - 3-day prediction cycles (default: China mode)")
    parser.add_argument("--init", action="store_true", help="Phase 0: ingest historical data, then Phase 1: train and first prediction")
    parser.add_argument("--phase0", action="store_true", help="Phase 0 only: ingest historical game logs to data/raw/")
    parser.add_argument("--china", action="store_true", help="Use China-accessible data sources (hoopR GitHub, Gitee mirror, local)")
    parser.add_argument("--include-today", action="store_true", help="Include today's games in Phase 0 (default: yes)")
    parser.add_argument("--no-fallback", action="store_true", help="Fail if NBA API is unavailable (no sample data fallback)")
    parser.add_argument("--enrich-names", action="store_true", help="Add home/away team names and abbreviations to raw game CSVs")
    parser.add_argument("--phase1", action="store_true", help="Phase 1 only: train on raw data, save model, predict next 3 days")
    parser.add_argument("--simulate", action="store_true", help="Phase 1 simulation: 3-day windows from schedule CSV, predict and evaluate")
    parser.add_argument("--walkforward", action="store_true", help="With --simulate: retrain every 6 days (expanding window) instead of one static model")
    parser.add_argument("--simulate-feb", action="store_true", help="Feb 10-12 simulation: schedule and results from hoopR, predict and evaluate, print accuracy")
    parser.add_argument("--simulate-feb13-today", action="store_true", help="Simulation Feb 13 until today: hoopR schedule+results, predict, evaluate, write TRAINING RESULT report")
    parser.add_argument("--simulate-feb13-18-and-24", action="store_true", help="Simulation Feb 13–18 and Feb 24 (independent window): hoopR schedule+results, predict, evaluate, write TRAINING RESULT report")
    parser.add_argument("--schedule", type=str, default=None, metavar="PATH", help="Path to schedule CSV (default: schedule/schedule_2026_jan_feb.csv)")
    parser.add_argument("--cycle", action="store_true", help="Phase 2: evaluate, retrain, schedule (3-day window with fallback), predict. Default: China mode; use --inter for international.")
    parser.add_argument("--inter", action="store_true", help="Use international data sources (NBA API) for --cycle. Default is China mode.")
    parser.add_argument("--from-date", type=str, default=None, metavar="YYYY-MM-DD", help="For --cycle: first day of prediction window (e.g. 2026-02-08). For --simulate-daterange: start date.")
    parser.add_argument("--to-date", type=str, default=None, metavar="YYYY-MM-DD", help="For --simulate-daterange: end date (e.g. 2026-03-03)")
    parser.add_argument("--simulate-daterange", action="store_true", help="Simulation over a date range: predict and evaluate each day (China/hoopR), write clean report with comparison to prior cycle reports")
    parser.add_argument("--use-sqlite", action="store_true", help="Route game CSV reads/writes through SQLite (src/db.py). Default: flat-file CSV/JSON.")
    parser.add_argument("--migrate-db", action="store_true", help="One-time migration: import all CSV/JSON flat files into SQLite (data/checkpoints/nba_model.db).")
    parser.add_argument("--scrape-officials", nargs="*", metavar="SEASON", help="Scrape referee assignments from NBA API → data/raw/officials_{season}.csv. Pass season(s) or omit for all configured seasons. Requires VPN from China.")
    parser.add_argument("--scrape-odds", nargs="*", metavar="SEASON", help="Scrape historical odds from The Odds API → data/raw/odds_{season}.csv. Requires ODDS_API_KEY env var. Pass season(s) or omit for all.")
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning for sub-models (saves best_hparams.json)")
    parser.add_argument("--ensemble", action="store_true", help="Train full stacking ensemble (3 sub-models + residual + meta), save to checkpoints")
    parser.add_argument("--save-model", action="store_true", help="Copy current model and scaler from data/checkpoints/ to TRAINING RESULT/MODEL SAVE/")
    parser.add_argument("--simulate-2025-26", action="store_true", help="Simulation over 2025-26 season. Use --walkforward for live-style retraining. Outputs to SIMULATION MODEL 2025-2026/.")
    parser.add_argument("--simulate-2025-26-from", type=str, default=None, metavar="YYYY-MM-DD", help="With --simulate-2025-26: start simulation from this date (e.g. 2026-03-05), then merge with existing game_results and batch_results in SIMULATION MODEL 2025-2026/.")
    parser.add_argument("--simulate-2026-to-today", action="store_true", help="Simulation from Jan 1, 2026 through yesterday; same training as --simulate (data before 2026-01-01)")
    parser.add_argument("--scheduler", action="store_true", help="Phase 3: start automated scheduler (10am ingest, 5pm predict, 8am eval, Sun 3am retrain). Blocks until Ctrl+C.")
    parser.add_argument("--timezone", type=str, default="Asia/Shanghai", metavar="TZ", help="Timezone for --scheduler (default: Asia/Shanghai). Examples: UTC, US/Eastern.")
    parser.add_argument("--dry-run", action="store_true", help="With --scheduler: print schedule and exit without starting.")
    parser.add_argument("--run-job", type=str, default=None, metavar="JOB", choices=["ingest", "predict", "evaluate", "weekly_retrain"], help="Run a single scheduler job immediately (ingest|predict|evaluate|weekly_retrain).")
    parser.add_argument("--dashboard", action="store_true", help="Phase 3: start HTML dashboard server (localhost). Use --port to change port (default 8000).")
    parser.add_argument("--port", type=int, default=8000, metavar="PORT", help="Port for --dashboard (default: 8000).")
    parser.add_argument("--monitor", action="store_true", help="Phase 3: run accuracy monitor check (rolling accuracy, alert if <65%%).")
    parser.add_argument("--report", action="store_true", help="With --monitor: also write monthly accuracy report to logs/.")
    parser.add_argument("--train-spread", action="store_true", help="Phase 4: train margin + total regression models on historical data. Spread columns auto-added to future predictions.")
    parser.add_argument("--holdout-eval", action="store_true", help="Holdout evaluation: train on data before --train-cutoff, simulate production cycles (fine-tune+predict) over test window, report accuracy.")
    parser.add_argument("--train-cutoff", type=str, default="2026-01-01", metavar="YYYY-MM-DD", help="For --holdout-eval: train on games before this date (default: 2026-01-01).")
    parser.add_argument("--test-end", type=str, default=None, metavar="YYYY-MM-DD", help="For --holdout-eval: last test date inclusive (default: yesterday).")
    parser.add_argument("--cycle-days", type=int, default=3, metavar="N", help="For --holdout-eval: days per production cycle (default: 3).")
    args = parser.parse_args()

    # When --use-sqlite: enable DB routing in utils (affects read_games_csv / write_games_csv)
    if args.use_sqlite:
        from src import utils as _utils
        _utils.USE_SQLITE = True

    # --migrate-db: one-time import of all flat files into SQLite
    if args.migrate_db:
        from src.db import migrate_from_flat_files, DB_PATH
        print(f"Migrating flat files to SQLite: {DB_PATH}")
        summary = migrate_from_flat_files()
        print(f"Migration complete: {summary}")
        return

    # --scheduler: start automated pipeline scheduler
    if args.scheduler:
        from src.phase3_production.scheduler import run_scheduler
        run_scheduler(timezone=args.timezone, dry_run=args.dry_run)
        return

    # --dashboard: start FastAPI HTML dashboard
    if args.dashboard:
        from src.phase3_production.dashboard import run_dashboard
        run_dashboard(port=args.port)
        return

    # --train-spread: train margin + total regression models (Phase 4)
    if args.train_spread:
        from src.phase4_spread.margin_model import run_spread_training
        result = run_spread_training()
        print(f"Spread training complete: {result}")
        return

    # --holdout-eval: train on cutoff, simulate cycles, report accuracy on test window
    if args.holdout_eval:
        from src.phase1_build.holdout import run_holdout_eval
        result = run_holdout_eval(
            train_cutoff=args.train_cutoff,
            test_end=args.test_end,
            cycle_days=args.cycle_days,
        )
        acc = result.get("accuracy")
        print(f"\nFinal holdout accuracy: {result['correct']}/{result['total']} = {(acc or 0)*100:.1f}%")
        return

    # --monitor: run accuracy monitor check (+ optional monthly report)
    if args.monitor:
        from src.phase3_production.monitor import run_monitor
        run_monitor(write_report=args.report)
        return

    # --run-job: run a single scheduler job immediately (useful for testing/manual trigger)
    if args.run_job:
        from src.phase3_production import scheduler as _sched
        jobs = {
            "ingest": _sched.job_ingest,
            "predict": _sched.job_predict,
            "evaluate": _sched.job_evaluate,
            "weekly_retrain": _sched.job_weekly_retrain,
        }
        print(f"Running job: {args.run_job}")
        jobs[args.run_job]()
        return

    # --scrape-odds: fetch historical odds from The Odds API
    if args.scrape_odds is not None:
        from src.phase0_ingest.odds_scraper import scrape_all_odds, scrape_odds_for_season
        seasons = args.scrape_odds if args.scrape_odds else None
        if seasons:
            for s in seasons:
                scrape_odds_for_season(s)
        else:
            scrape_all_odds()
        return

    # --scrape-officials: one-time fetch of referee assignments via nba_api BoxScoreSummaryV2
    if args.scrape_officials is not None:
        from src.phase0_ingest.officials_scraper import scrape_all_officials, scrape_officials_for_season
        seasons = args.scrape_officials if args.scrape_officials else None
        if seasons:
            for s in seasons:
                scrape_officials_for_season(s)
        else:
            scrape_all_officials()
        return

    # Config validation — runs before every pipeline step (errors are fatal, warnings printed)
    from src.config_validator import validate_config
    import logging as _logging
    _logging.basicConfig(level=_logging.WARNING, format="%(levelname)s %(message)s")
    validate_config()

    # When --china: use Chinese-version modules (schedule from local/China URL only, no NBA API)
    if args.china:
        from src.config_china import set_china_mode
        set_china_mode(True)

    if args.enrich_names:
        from src.phase0_ingest import enrich_raw_games_with_team_names
        paths = enrich_raw_games_with_team_names()
        print(f"Enriched {len(paths)} file(s) with team names: {paths}")
    elif args.phase0:
        from src import config
        date_to = config.get_today_iso()  # Phase 0 fetches through today by default
        if args.china:
            from src.phase0_ingest.phase0_ingest_chineseversion import run_china_ingest
            paths = run_china_ingest(date_to_iso=date_to)
        elif args.no_fallback:
            from src.phase0_ingest import run_ingest
            paths = run_ingest(date_to_iso=date_to)
        else:
            from src.phase0_ingest import run_ingest_with_fallback
            paths = run_ingest_with_fallback(date_to_iso=date_to)
        print(f"\nPhase 0 done. Wrote {len(paths)} file(s) to data/raw/: {paths}")
    elif args.init:
        if args.china:
            from src import config
            from src.phase0_ingest.phase0_ingest_chineseversion import run_china_ingest
            from src.phase1_build.runner_chineseversion import run_phase1
            run_china_ingest(date_to_iso=config.get_today_iso())
            print("\nPhase 0 done. Running Phase 1 (train + first prediction, China version)...")
            run_phase1()
            print("\nPhase 1 done.")
        else:
            if args.no_fallback:
                from src.phase0_ingest import run_ingest
                run_ingest()
            else:
                from src.phase0_ingest import run_ingest_with_fallback
                run_ingest_with_fallback()
            from src.phase1_build.runner import run_phase1
            print("\nPhase 0 done. Running Phase 1 (train + first prediction)...")
            run_phase1()
            print("\nPhase 1 done.")
    elif args.phase1:
        from src.phase2_continuous.reporting import write_training_report
        if args.china:
            from src.phase1_build.runner_chineseversion import run_phase1
            summary = run_phase1()
            write_training_report(
                training_summary={**summary, "note": "Phase 1 train + predict, China version"} if summary else {"note": "Phase 1 train + predict, China version"},
            )
        else:
            from src.phase1_build.runner import run_phase1
            summary = run_phase1()
            write_training_report(
                training_summary={**summary, "note": "Phase 1 train + predict (no simulation)"} if summary else {"note": "Phase 1 train + predict (no simulation)"},
            )
        print("\nPhase 1 done.")
    elif args.simulate:
        from src.phase1_build.simulation import run_simulation
        from src.phase2_continuous.reporting import compute_elo_change_summary, write_training_report
        sim_result = run_simulation(schedule_path=args.schedule, walkforward=args.walkforward)
        elo_rank = sim_result.get("elo_rank") if sim_result else None
        elo_change = compute_elo_change_summary(elo_rank) if elo_rank else None
        write_training_report(
            training_summary={"note": "Phase 1 simulation (3-day windows)", "source": "schedule CSV"},
            accuracy={
                "model_accuracy": sim_result.get("overall_accuracy"),
                "elo_baseline_accuracy": sim_result.get("elo_baseline_accuracy"),
                "total_correct": sim_result.get("total_correct"),
                "total_evaluated": sim_result.get("total_evaluated"),
            } if sim_result else None,
            elo_rank=elo_rank,
            elo_rank_change_summary=elo_change,
        )
        print("\nSimulation done.")
    elif args.simulate_feb:
        from src.phase2_continuous.simulate_hoopr_window import run_simulate_feb
        run_simulate_feb()
        print("\nFeb 10-12 simulation done.")
    elif args.simulate_feb13_today:
        from src.phase2_continuous.simulate_hoopr_window import run_simulate_feb13_until_today
        result = run_simulate_feb13_until_today()
        report_path = result.get("report_path")
        if report_path:
            print(f"\nFeb 13–today simulation done. Report: {report_path}")
        else:
            print("\nFeb 13–today simulation done (no report; empty window).")
    elif args.simulate_feb13_18_and_24:
        from src.phase2_continuous.simulate_hoopr_window import run_simulate_feb13_18_and_24
        result = run_simulate_feb13_18_and_24()
        report_path = result.get("report_path")
        if report_path:
            print(f"\nFeb 13–18 and Feb 24 simulation done. Report: {report_path}")
        else:
            print("\nFeb 13–18 and Feb 24 simulation done (no report; empty window).")
    elif args.simulate_daterange:
        if not args.china:
            from src.config_china import set_china_mode
            set_china_mode(True)
        start_date = args.from_date or "2026-02-26"
        end_date = args.to_date or "2026-03-03"
        from src.phase2_continuous.simulate_hoopr_window import run_simulate_date_range
        from src.phase2_continuous.reporting import load_cycle_predictions_from_reports, write_simulation_daterange_report
        sim_result = run_simulate_date_range(start_date=start_date, end_date=end_date)
        cycle_predictions = load_cycle_predictions_from_reports()
        report_path = write_simulation_daterange_report(sim_result, cycle_predictions)
        total_correct = sim_result.get("total_correct", 0)
        total_evaluated = sim_result.get("total_evaluated", 0)
        acc = sim_result.get("overall_accuracy")
        if total_evaluated and acc is not None:
            print(f"\n{total_correct}/{total_evaluated} correct ({acc:.1%}). Report: {report_path}")
        else:
            print(f"\nSimulation done. Report: {report_path}")
    elif args.cycle:
        from datetime import datetime
        from src.config_china import set_china_mode
        from_date = None
        if args.from_date:
            from_date = datetime.strptime(args.from_date, "%Y-%m-%d")
        if args.inter:
            set_china_mode(False)
            from src.phase2_continuous.cycle_manager import run_cycle
        else:
            set_china_mode(True)
            from src.phase2_continuous.cycle_manager_chineseversion import run_cycle
        run_cycle(from_date=from_date)
        print("\nPhase 2 cycle done.")
    elif args.tune:
        from src.phase1_build.tuning import run_full_tuning
        run_full_tuning(n_trials=30)
        print("\nTuning done.")
    elif args.ensemble:
        from src.phase1_build.ensemble import run_ensemble_training, print_final_model_comparison
        result = run_ensemble_training()
        print(f"\nEnsemble training done. Val accuracy: {result.get('val_accuracy')}")
        print_final_model_comparison()
    elif args.save_model:
        from src import utils
        model_dest, scaler_dest = utils.save_model_to_training_result()
        print(f"\nModel and scaler saved to TRAINING RESULT/MODEL SAVE/")
        print(f"  {model_dest}")
        print(f"  {scaler_dest}")
    elif args.simulate_2025_26:
        import json
        import pandas as pd
        from src import config
        from src.phase1_build.simulation import run_simulation, _schedule_df_from_games_2025_26
        from src.phase2_continuous.reporting import write_simulation_outputs, merge_and_write_simulation_outputs
        from src import utils
        out_dir = config.SIMULATION_2025_26_DIR
        schedule_df, sim_start, sim_end = _schedule_df_from_games_2025_26()
        yesterday = config.get_yesterday_iso()
        target_end = getattr(config, "SIMULATION_2025_26_END_DATE", "2026-03-11")
        sim_end = min(sim_end, max(yesterday, target_end))
        schedule_df = schedule_df[schedule_df["game_date"] <= sim_end].reset_index(drop=True)

        continuation_from = getattr(args, "simulate_2025_26_from", None)
        if continuation_from:
            sim_start = continuation_from
            schedule_df = schedule_df[schedule_df["game_date"] >= sim_start].reset_index(drop=True)
            existing_game_results = []
            existing_batch_results = []
            gr_path = os.path.join(out_dir, "game_results.csv")
            batch_path = os.path.join(out_dir, "batch_results.json")
            if os.path.isfile(gr_path):
                existing_game_results = pd.read_csv(gr_path).to_dict("records")
            if os.path.isfile(batch_path):
                with open(batch_path) as f:
                    existing_batch_results = json.load(f)
            if not schedule_df.empty:
                # Use existing model in simulation folder (do not overwrite from data/checkpoints)
                training_note = "Phase 1 simulation 2025-26 continuation (3-day windows, walk-forward)" if args.walkforward else "Phase 1 simulation 2025-26 continuation (3-day windows)"
                sim_result = run_simulation(
                    schedule_df=schedule_df,
                    sim_start_date=sim_start,
                    sim_end_date=sim_end,
                    walkforward=args.walkforward,
                    checkpoint_dir=out_dir,
                )
                report_path = merge_and_write_simulation_outputs(
                    out_dir,
                    existing_game_results,
                    existing_batch_results,
                    sim_result,
                    schedule_df,
                    training_summary={"note": training_note, "source": "data/raw/games_2025-26.csv"},
                    continuation_from_date=continuation_from,
                )
                print(f"\n2025-26 simulation (continuation from {continuation_from}) done. Combined report and outputs saved to SIMULATION MODEL 2025-2026/")
                print(f"  {report_path}")
            else:
                print(f"\nNo games in schedule from {continuation_from} to {sim_end}. Refresh data/raw/games_2025-26.csv or check dates.")
        else:
            # 1. Clear stale files from simulation folder
            import glob
            for pattern in ("*.pth", "*.pkl", "*.json", "*.csv"):
                for f in glob.glob(os.path.join(out_dir, pattern)):
                    os.remove(f)
            utils.ensure_dir(out_dir)

            # 2. Clean retrain on 2023-24 + 2024-25 only
            from src.phase1_build.runner import run_training
            from src.phase1_build.ensemble import run_ensemble_training
            print("Training clean simulation model (2023-24 + 2024-25 data only)...")
            run_training(train_cutoff_date="2025-10-21", output_dir=out_dir)
            run_ensemble_training(train_cutoff_date="2025-10-21", output_dir=out_dir)
            print("Clean model trained and saved to SIMULATION MODEL 2025-2026/")

            training_note = "Phase 1 simulation 2025-26 (3-day windows, walk-forward)" if args.walkforward else "Phase 1 simulation 2025-26 (3-day windows)"
            sim_result = run_simulation(
                schedule_df=schedule_df,
                sim_start_date=sim_start,
                sim_end_date=sim_end,
                walkforward=args.walkforward,
                checkpoint_dir=out_dir,
            )
            report_path = write_simulation_outputs(
                out_dir,
                sim_result,
                schedule_df,
                training_summary={"note": training_note, "source": "data/raw/games_2025-26.csv"},
            )
            print(f"\n2025-26 simulation done. Report and outputs saved to SIMULATION MODEL 2025-2026/")
            print(f"  {report_path}")
    elif args.simulate_2026_to_today:
        from src.phase1_build.simulation import run_simulation, _schedule_df_2026_to_today
        from src.phase2_continuous.reporting import compute_elo_change_summary, write_training_report
        schedule_df, sim_start, sim_end = _schedule_df_2026_to_today()
        if schedule_df.empty:
            print("No 2026 games in data yet (Jan 2026 through yesterday). Run Phase 0 to refresh data.")
        else:
            sim_result = run_simulation(schedule_df=schedule_df, sim_start_date=sim_start, sim_end_date=sim_end)
            elo_rank = sim_result.get("elo_rank") if sim_result else None
            elo_change = compute_elo_change_summary(elo_rank) if elo_rank else None
            write_training_report(
                training_summary={"note": "Phase 1 simulation Jan 2026 to yesterday", "source": "data/raw/games_2025-26.csv"},
                accuracy={
                    "model_accuracy": sim_result.get("overall_accuracy"),
                    "elo_baseline_accuracy": sim_result.get("elo_baseline_accuracy"),
                    "total_correct": sim_result.get("total_correct"),
                    "total_evaluated": sim_result.get("total_evaluated"),
                } if sim_result else None,
                elo_rank=elo_rank,
                elo_rank_change_summary=elo_change,
            )
            print("\nSimulation Jan 2026 through Feb 25 done.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
