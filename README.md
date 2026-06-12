# NBA Neural Network Model

> A self-improving neural network that predicts NBA game winners using **forward-tested**, live prediction cycles — no backtesting, no data leakage.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)

---

## Results

### Live Production Model (Forward-Tested)

All predictions are made **before games are played**. Evaluation happens only after results are in.

| Metric | Value |
|--------|-------|
| **Cumulative accuracy** | **72.3%** (319/441 games, 14 cycles) |
| **Best single cycle** | **80.0%** (Mar 6, 2026) |
| **Best ROC AUC** | 0.8782 |
| **Best Brier Score** | 0.1752 |
| **ELO baseline** | 63.4% |

### Holdout Evaluation (Jan 1 – Mar 21, 2026)

Clean temporal split: trained on 2,846 games before Jan 1, then simulated production cycles (fine-tune + predict) over the test window. No leakage.

| Metric | Value |
|--------|-------|
| **Holdout accuracy** | **63.1%** (311/493 games) |
| January | 60.1% (140/233) |
| February | 65.1% (108/166) |
| March | 67.0% (63/94) ↑ |

### Model Comparison

| | Live Production | Holdout Eval |
|--|--|--|
| **Accuracy** | **72.3%** | **63.1%** |
| Games | 441 | 493 |
| Period | Oct 2025 – Mar 2026 | Jan – Mar 2026 |
| Fine-tuning | 14+ cycles | Simulated (cold start Jan 1) |
| Method | Forward-tested live | Clean temporal holdout |
| Odds features | 0.0 (no data yet) | 0.0 (same) |

**Why the gap?** The live model accumulated 14+ cycles of fine-tuning through the full season before the measured window. The holdout starts fresh on Jan 1 — the per-month trend (60% → 65% → 67%) shows the model recovering as fine-tuning accumulates. The live 72.3% is real; the holdout 63.1% is the conservative worst-case cold-start number.

**Biggest remaining gap:** Odds features (`home_spread_closing`, `line_movement`, `home_ml_implied_prob`) are currently always 0.0 — no odds CSV scraped yet. Filling those 3/41 features could push holdout accuracy 2-4% higher.

---

## Architecture

### 3-Layer Stacking Ensemble

```
Raw Features (41)
       │
       ├─── Sub-MLP Strength    [48,24] ReLU Dropout(0.25)  ─┐
       ├─── Sub-MLP Context     [48,24] ReLU Dropout(0.25)  ─┤─→ Meta-features (6)
       ├─── Sub-MLP Efficiency  [48,24] ReLU Dropout(0.25)  ─┤
       └─── XGBoost Residual    (captures sub-model variance)─┘
                                                               │
                                              Logistic Regression Meta-learner
                                                               │
                                              Platt Scaling Calibrator
                                                               │
                                              P(home win) ∈ [0, 1]
```

- **Primary MLP** — `[128, 64]` standalone baseline (also used in production)
- **Custom ELO** — K=20, base 1500, venue-split (home/away separate ratings)
- **Spread models** (Phase 4) — Two XGBoost regressors for `predicted_margin` and `predicted_total`

### 41 Features

**Strength (13):** `net_rating_diff`, `off_rating_diff`, `def_rating_diff`, `elo_diff`, `home_win_pct`, `away_win_pct`, `h2h_home_win_pct`, `venue_elo_diff`, `star_adjustment_home`, `star_adjustment_away`, `home_spread_closing`, `line_movement`, `home_ml_implied_prob`

**Context (17):** `rest_days_home`, `rest_days_away`, `is_b2b_home`, `is_b2b_away`, `home_home_win_pct`, `away_away_win_pct`, `recent_form_home`, `recent_form_away`, `travel_burden_home`, `travel_burden_away`, `standings_diff`, `home_playoff_race`, `away_playoff_race`, `altitude_advantage`, `avg_foul_rate_crew`, `avg_pace_impact_crew`, `home_whistle_bias_crew`

**Efficiency (11):** `pace_diff`, `efg_diff`, `tov_rate_diff`, `reb_rate_diff`, `ft_rate_diff`, `streak_home`, `streak_away`, `star_out_home`, `star_out_away`, `total_minutes_missing_home`, `total_minutes_missing_away`

Rolling window: 20 games. Time-decay: `exp(-0.1 × (n−1−i))`. Opponent-adjusted (SOS). Z-scored against season-expanding baselines.

---

## Setup

```bash
conda create -n CS-ENV python=3.11
conda activate CS-ENV
pip install -r requirements.txt
pip install -r requirements-china.txt   # for China/hoopR data
```

---

## How to Run

### First-time setup

```bash
python main.py --init --china
```

Ingests historical data (Phase 0) and trains initial model (Phase 1).

### Ongoing prediction cycle — run every ~3 days

```bash
python main.py --cycle
```

Evaluates last predictions → fine-tunes on new results → predicts next 3 days. Default is China mode (hoopR); use `--inter` for NBA API.

### Holdout evaluation (honest accuracy test)

```bash
python main.py --holdout-eval --train-cutoff 2026-01-01 --test-end 2026-03-21
```

Trains on data before cutoff, simulates production cycles with fine-tuning over test window, reports accuracy with no data leakage.

### Spread prediction (Phase 4)

```bash
python main.py --train-spread     # train margin + total regressors
python main.py --cycle            # spread columns auto-added to predictions
```

### Dashboard (localhost)

```bash
python main.py --dashboard        # http://127.0.0.1:8000
python main.py --dashboard --port 9000
```

### Scheduler (automated pipeline)

```bash
python main.py --scheduler                          # start (blocks until Ctrl+C)
python main.py --scheduler --dry-run                # print schedule only
python main.py --run-job predict                    # run one job immediately
```

Jobs: ingest (10am), evaluate (8am), predict (5pm), weekly_retrain (Sun 3am).

### Other commands

```bash
python main.py --phase1                             # retrain from scratch
python main.py --ensemble                           # train stacking ensemble
python main.py --tune                               # Optuna hyperparameter search
python main.py --monitor                            # check rolling accuracy
python main.py --monitor --report                   # + write monthly report
python main.py --simulate-daterange --from-date 2026-02-26 --to-date 2026-03-03
python main.py --scrape-officials                   # fetch referee data (needs VPN)
python main.py --scrape-odds                        # fetch odds (needs ODDS_API_KEY)
python main.py --migrate-db --use-sqlite            # migrate flat files to SQLite
```

---

## Data

| What | Where |
|------|-------|
| Raw game logs | `data/raw/games_{season}.csv` |
| Player box (injury) | `data/raw/player_box_{year}.parquet` |
| Referee data | `data/raw/officials_{season}.csv` *(scrape first)* |
| Historical odds | `data/raw/odds_{season}.csv` *(scrape first)* |
| Model weights | `data/checkpoints/model_latest.pth`, `model_v0.pth` |
| Sub-model weights | `data/checkpoints/submodel_{strength,context,efficiency}.pth` |
| Scalers | `data/checkpoints/scaler.pkl`, `scaler_{group}.pkl` |
| Spread models | `data/checkpoints/margin_model.pkl`, `total_model.pkl` |
| Predictions | `data/checkpoints/predictions_latest.csv` |
| Cycle reports | `TRAINING RESULT/cycle_and_prediction_{ts}.md` |
| Holdout report | `TRAINING RESULT/holdout_eval_{ts}.md` |

---

## Project Layout

```
main.py                              CLI entry — all flags
src/
├── config.py                        Paths, hyperparams, feature lists
├── config_validator.py              Pre-flight config checks
├── db.py                            SQLite persistence layer
├── phase0_ingest/
│   ├── ingester.py                  NBA API ingest
│   ├── phase0_ingest_chineseversion/   hoopR parquet ingest (China)
│   ├── officials_scraper.py         Referee data scraper
│   └── odds_scraper.py              Betting odds scraper
├── phase1_build/
│   ├── features.py                  All 41 feature engineering functions
│   ├── network.py                   NBAWinPredictor MLP
│   ├── ensemble.py                  StackingEnsemble
│   ├── multi_model.py               3 sub-MLPs (Strength/Context/Efficiency)
│   ├── residual_model.py            XGBoost residual model
│   ├── player_impact.py             Injury/star-player features
│   ├── odds.py                      Betting odds features
│   ├── referee.py                   Referee crew features
│   ├── runner.py                    Phase 1 train + predict
│   ├── simulation.py                Walk-forward simulation engine
│   ├── holdout.py                   Holdout evaluation with cycles
│   └── baselines.py                 ELO, LR, RF, XGBoost baselines
├── phase2_continuous/
│   ├── cycle_manager.py             Evaluate → fine-tune → predict loop
│   ├── evaluator.py                 Predictions vs actuals
│   └── reporting.py                 Markdown report writer
├── phase3_production/
│   ├── scheduler.py                 APScheduler automated pipeline
│   ├── dashboard.py                 FastAPI HTML dashboard
│   └── monitor.py                   Rolling accuracy monitor + alerts
└── phase4_spread/
    └── margin_model.py              XGBoost spread/total regressors
```

---

## China Mode

Phase 2 (`--cycle`) defaults to China mode — uses hoopR GitHub parquet, optional Gitee mirror, local CSV fallback. No NBA API calls required.

For VPN users: player box parquets from hoopR can be pre-fetched without VPN:
```bash
python fetch_player_data.py    # run without VPN; saves to data/raw/
```

---

## Tech Stack

Python 3.11 · PyTorch ≥ 2.0 · XGBoost ≥ 2.0 · scikit-learn ≥ 1.3 · FastAPI · APScheduler 3.11 · pandas ≥ 2.0 · numpy ≥ 1.24 · Optuna ≥ 3.0 · joblib · pytest
