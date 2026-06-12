# CLAUDE.md — NBA Neural Network Model

Quick reference for Claude Code. Read this before touching any file.

---

## What This Project Does

Predicts NBA game winners (home win probability) using a 3-layer stacking ensemble. Runs in a continuous 3-day prediction cycle: ingest → feature engineering → train/fine-tune → predict → evaluate → repeat.

---

## Model Architecture

- **3 Sub-MLPs** (PyTorch `[48,24]`, ReLU, Dropout 0.25) — one per feature group (Strength, Context, Efficiency)
- **XGBoost residual model** — captures variance sub-MLPs miss
- **Logistic Regression meta-learner** — stacks sub-model outputs (6 meta-features)
- **Platt scaling calibrator** — calibrates final probabilities
- **Primary MLP** (PyTorch `[128,64]`) — standalone baseline
- **Custom ELO** — K=20, base 1500, venue-split (home/away separate)

Output: `P(home win)` float + `predicted_winner` (threshold 0.5). No spread, no O/U.

---

## Key Files

```
main.py                          CLI entry — all flags here
src/config.py                    ALL paths, hyperparams, feature lists — check here first
src/phase0_ingest/ingester.py    nba_api historical ingest
src/phase0_ingest/chinese_ingester.py  hoopR parquet ingest
src/phase1_build/features.py     All 35 feature engineering functions
src/phase1_build/network.py      NBAWinPredictor MLP definition
src/phase1_build/runner.py       Phase 1 train + predict orchestration
src/phase1_build/ensemble.py     StackingEnsemble class
src/phase1_build/multi_model.py  SubModelMLP (3 sub-models)
src/phase1_build/residual_model.py  XGBoost residual model
src/phase1_build/simulation.py   Walk-forward simulation engine
src/phase1_build/baselines.py    AlwaysHome, ELO, LR, RF, XGBoost baselines
src/phase1_build/tuning.py       Optuna hyperparameter search (30 trials)
src/phase2_continuous/cycle_manager.py  Phase 2 loop (evaluate→finetune→predict)
src/phase2_continuous/evaluator.py      Compare predictions vs actuals
src/phase2_continuous/reporting.py      Markdown report writer
src/evaluation_metrics.py        Brier, log loss, ROC AUC, calibration
src/team_locations.py            Arena lat/lon for haversine travel calc
```

---

## Data

| What | Where |
|------|-------|
| Raw game logs | `data/raw/games_{season}.csv` (~1,230 rows/season; 2023-24, 2024-25, 2025-26) |
| MLP weights | `data/checkpoints/model_latest.pth`, `model_v0.pth`, `model_v{YYYYMMDD}.pth` |
| Sub-model weights | `data/checkpoints/submodel_{strength,context,efficiency}.pth` |
| Scalers | `data/checkpoints/scaler.pkl`, `scaler_{group}.pkl` |
| XGBoost residual | `data/checkpoints/model2_residual.pkl` |
| Meta-learner + calibrator | `data/checkpoints/meta_model.pkl`, `calibrator_ensemble.pkl` |
| Current predictions | `data/checkpoints/predictions_latest.csv` |
| ELO snapshot | `TRAINING RESULT/elo_snapshot_latest.json` |
| Cumulative stats | `data/checkpoints/cumulative_stats.json` |
| Cycle reports | `TRAINING RESULT/cycle_and_prediction_{ts}.md` |
| Simulation outputs | `SIMULATION MODEL 2025-2026/` |

No database. All flat files (CSV, JSON, .pkl, .pth).

---

## All 31 Features

**Strength (10):** `net_rating_diff`, `off_rating_diff`, `def_rating_diff`, `elo_diff`, `home_win_pct`, `away_win_pct`, `h2h_home_win_pct`, `venue_elo_diff`, `star_adjustment_home`, `star_adjustment_away`

**Context (14):** `rest_days_home`, `rest_days_away`, `is_b2b_home`, `is_b2b_away`, `home_home_win_pct`, `away_away_win_pct`, `recent_form_home`, `recent_form_away`, `travel_burden_home`, `travel_burden_away`, `standings_diff`, `home_playoff_race`, `away_playoff_race`, `altitude_advantage`

**Efficiency (7):** `pace_diff`, `efg_diff`, `tov_rate_diff`, `reb_rate_diff`, `ft_rate_diff`, `streak_home`, `streak_away`

Rolling window: 20 games. Time-decay: `exp(-0.1 × (n-1-i))`. Z-scored against season-expanding baselines.

---

## Training Config (from src/config.py)

| Param | Value |
|-------|-------|
| Val fraction | 0.25 (time-based, no shuffle) |
| Loss | BCELoss |
| Optimizer | Adam, lr=1e-3, weight_decay=5e-5 |
| LR scheduler | ReduceLROnPlateau(factor=0.5, patience=5) |
| Early stopping | patience=10 |
| Max epochs | 100 initial / 10 fine-tune |
| Batch size | 32 |
| Fine-tune lr | 1e-4 |
| Blowout filter | margin > 25 pts removed |
| Cycle window | 3 days (CYCLE_DAYS_DEFAULT) |

---

## Data Sources

- **International mode** (`--inter`): `nba_api` LeagueGameFinder — batched by month × conference, 2s delay, 3 retries
- **Default/China mode** (`--cycle`): hoopR GitHub parquet — `team_box_{year}.parquet`, `player_box_{year}.parquet`
- **Schedule fallback**: local `schedule/schedule_2026_jan_feb.csv`

---

## Current Performance (as of Mar 20, 2026)

- Cumulative accuracy: **72.3%** (319/441 games, 14 cycles)
- Best cycle: **80.0%** (Mar 6, 2026)
- Best cycle ROC AUC: **0.8782** | Brier: **0.1752**
- Full-season walk-forward sim: **64.7%** (600/927 games)
- ELO baseline: **63.4%**

---

## Tech Stack

Python 3.11 (Conda: CS-ENV), PyTorch ≥ 2.0, XGBoost ≥ 2.0, scikit-learn ≥ 1.3, pandas ≥ 2.0, numpy ≥ 1.24, nba_api ≥ 1.4, pyarrow ≥ 10.0, Optuna ≥ 3.0, joblib ≥ 1.3, pytest

No API server. No scheduler. Purely CLI: `python main.py [flags]`.

---

## Known Gaps

- No real-time injury feed (only crude last-3-DNP proxy)
- No betting odds / line movement data
- No spread or O/U prediction
- No referee data
- No opponent-adjusted stats
- No automated cron — manual `python main.py --cycle` every 3 days
