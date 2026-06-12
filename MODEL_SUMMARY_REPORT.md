# NBA Neural Network Model — Summary Report

*Last updated: March 24, 2026 · 14 completed prediction cycles · 441 forward-tested games*

---

## What Is This?

This is a self-improving machine learning system that predicts which team will win an NBA game — before the game is played.

It uses a **stacking ensemble** of neural networks and gradient boosting models that continuously learn from new results. Every 3 days, it automatically ingests fresh game data, fine-tunes itself on the latest results, and outputs new predictions.

**One output:** probability that the home team wins. No spread prediction, no score prediction — just win/loss.

---

## Performance at a Glance

### Live Production Results (Forward-Tested)

> All predictions were made **before the games were played**. No hindsight, no backtesting.

| Metric | Result |
|--------|--------|
| **Overall accuracy** | **72.3%** (319 of 441 games correct) |
| **Best single cycle** | **80.0%** — Mar 6, 2026 |
| **Best ROC AUC** | 0.8782 *(closer to 1.0 = better)* |
| **Best Brier Score** | 0.1752 *(closer to 0.0 = better)* |
| **ELO baseline** | 63.4% *(simple comparison benchmark)* |

### Holdout Evaluation (Cold-Start Test)

> A stricter test: train on data before Jan 1, 2026, then predict Jan–Mar as if starting fresh.

| Period | Accuracy |
|--------|----------|
| January 2026 | 60.1% (140/233) |
| February 2026 | 65.1% (108/166) |
| March 2026 | 67.0% (63/94) ↑ improving |
| **Overall** | **63.1%** (311/493 games) |

**Why is the holdout lower?** The live model had 14+ prediction cycles of learning before the measured window. The holdout starts from scratch on Jan 1 — the upward monthly trend (60% → 65% → 67%) shows the model recovering as it accumulates new data. The 72.3% live number is real; 63.1% represents the conservative worst-case if deployed cold.

---

## How the Model Works

### The Big Picture

```
NBA game data (box scores, schedules, standings)
                   │
                   ▼
        Feature Engineering (41 features)
        ┌──────────────────────────────┐
        │  Strength · Context · Efficiency │
        └──────────────────────────────┘
                   │
        ┌──────────┼──────────┐
        ▼          ▼          ▼
   Sub-MLP 1  Sub-MLP 2  Sub-MLP 3      XGBoost Residual
   (Strength) (Context)  (Efficiency)   (fills the gaps)
        └──────────┼──────────┘──────────┘
                   ▼
          Logistic Regression Meta-learner
          (combines all model outputs)
                   ▼
           Platt Scaling Calibrator
           (makes probabilities accurate)
                   ▼
          P(home win) ∈ [0, 1]
```

### The Layers, Explained

| Layer | What It Is | What It Does |
|-------|-----------|--------------|
| **Sub-MLP × 3** | Small neural networks (PyTorch) | Each specializes in one feature group (Strength, Context, Efficiency) |
| **XGBoost Residual** | Gradient boosting tree model | Captures patterns the neural nets miss |
| **Meta-Learner** | Logistic Regression | Combines all model outputs into one prediction |
| **Platt Calibrator** | Probability calibration | Ensures "70% confidence" actually means right ~70% of the time |
| **Primary MLP** | Larger standalone neural net `[128, 64]` | Also used in production as a baseline |
| **ELO System** | Custom rating tracker | Tracks team strength separately for home and away games |

---

## What Goes Into a Prediction

### 41 Features, 3 Groups

**Strength (13 features) — How good are these teams?**

| Feature | What It Measures |
|---------|-----------------|
| `net_rating_diff` | Points per 100 possessions, home minus away |
| `off_rating_diff` | Offensive efficiency gap |
| `def_rating_diff` | Defensive efficiency gap |
| `elo_diff` | ELO rating difference (season-long form) |
| `venue_elo_diff` | ELO split by home/away venue |
| `home_win_pct` / `away_win_pct` | Season win rates |
| `h2h_home_win_pct` | Head-to-head historical win rate |
| `star_adjustment_home/away` | Impact of top player's recent absence |
| `home_spread_closing` | Betting market closing spread *(not yet live)* |
| `line_movement` | Sharp money movement *(not yet live)* |
| `home_ml_implied_prob` | Market-implied win probability *(not yet live)* |

**Context (17 features) — What is the situation around the game?**

| Feature | What It Measures |
|---------|-----------------|
| `rest_days_home/away` | Days since last game |
| `is_b2b_home/away` | Playing second night in a row? |
| `travel_burden_home/away` | Miles traveled in last 7 days |
| `recent_form_home/away` | Win rate over last 10 games |
| `home_home_win_pct` | How well the home team plays at home |
| `away_away_win_pct` | How well the away team plays on the road |
| `standings_diff` | Current standings gap |
| `home/away_playoff_race` | Is this team fighting for playoff seeding? |
| `altitude_advantage` | Elevation of the arena |
| `avg_foul_rate_crew` | Referee tendency to call fouls |
| `avg_pace_impact_crew` | Referee tendency to speed up/slow games |
| `home_whistle_bias_crew` | Historical referee home-team bias |

**Efficiency (11 features) — How do these teams play the game?**

| Feature | What It Measures |
|---------|-----------------|
| `pace_diff` | Possessions per game gap |
| `efg_diff` | Effective field goal % gap (weights 3-pointers) |
| `tov_rate_diff` | Turnover rate gap |
| `reb_rate_diff` | Rebounding rate gap |
| `ft_rate_diff` | Free throw rate gap |
| `streak_home/away` | Current win/loss streak |
| `star_out_home/away` | Is a key player confirmed out? |
| `total_minutes_missing_home/away` | Cumulative minutes lost to injury |

### How Features Are Calculated

- **Rolling window:** Last 20 games (not entire season)
- **Time-decay:** Recent games weighted more heavily — `exp(-0.1 × games_ago)`
- **Normalization:** Z-scored against season averages (prevents cross-season leakage)
- **Blowout filter:** Games won/lost by 25+ points are removed from training (garbage-time stats distort patterns)
- **No look-ahead:** Every feature is computed using only data available before the game tip-off

---

## Training Details

### How the Model Learns

```
Historical game data (2023-24, 2024-25, 2025-26)
            │
    ┌───────┴───────┐
  Train set       Val set
  (first 75%)    (last 25%, chronological — no shuffle)
            │
    Backpropagation + Adam optimizer
    Early stopping (patience = 10 epochs)
    LR decay when plateau hits
            │
    Fine-tuned every 3 days on newest games
```

### Key Training Parameters

| Setting | Value | Why |
|---------|-------|-----|
| Optimizer | Adam (`lr=1e-3`) | Adaptive learning, fast convergence |
| Loss function | Binary Cross-Entropy | Standard for probability prediction |
| Early stopping | Patience = 10 epochs | Prevents overfitting |
| Max epochs | 100 initial, 10 per fine-tune | Initial training vs continuous updates |
| Fine-tune learning rate | `1e-4` | Slower updates to preserve learned knowledge |
| Batch size | 32 | Standard mini-batch |
| Hyperparameter search | Optuna, 30 trials | Automated tuning |

---

## The Prediction Cycle (Every 3 Days)

```
Step 1: EVALUATE
  → Load predictions made 3 days ago
  → Fetch actual game results
  → Compute accuracy, Brier score, ROC AUC

Step 2: FINE-TUNE
  → Add new games to training set
  → Run 10 fine-tune epochs on each model
  → Update all checkpoints

Step 3: PREDICT
  → Fetch upcoming schedule (next 3 days)
  → Compute all 41 features for each matchup
  → Run ensemble → calibrate → output predictions

Step 4: REPORT
  → Auto-generate Markdown cycle report
  → Save to TRAINING RESULT/
```

---

## Strengths

| Strength | Details |
|----------|---------|
| **No data leakage** | All features use strict `game_date < prediction_date` cutoff |
| **Calibrated probabilities** | Platt scaling ensures probabilities are well-calibrated |
| **Contextual awareness** | Rest, travel, back-to-backs, altitude — real situational factors |
| **Incremental learning** | Fine-tunes on new data every cycle without forgetting old patterns |
| **Blowout filter** | Removes statistical noise from blowout games during training |
| **Dual data sources** | NBA API + hoopR parquet with automatic fallbacks |
| **Validated live** | 72.3% on 441 real games, not a backtest |

---

## Known Limitations

| Gap | Impact |
|-----|--------|
| **No real-time injury feed** | Star player adjustment is a crude proxy (3 consecutive DNPs), not a live injury report |
| **Betting odds not yet live** | 3 odds features are currently zeroed out — filling them could add 2–4% accuracy |
| **No referee data (live)** | Referee crew features exist but require a VPN scrape to populate |
| **Win/loss only** | No point spread or over/under prediction |
| **No opponent-adjusted stats** | Rolling averages are raw, not strength-of-schedule weighted |
| **Limited history** | Only ~3,600 games across 3 seasons (2023-24 through 2025-26) |
| **No playoff tuning** | Same model runs in regular season and playoffs despite different dynamics |
| **Manual trigger** | Still requires `python main.py --cycle` every 3 days (automated scheduler available) |

---

## How to Run It

### First-time setup
```bash
conda create -n CS-ENV python=3.11
conda activate CS-ENV
pip install -r requirements.txt
python main.py --init --china          # ingest history + train initial model
```

### Ongoing cycle (every ~3 days)
```bash
python main.py --cycle                 # evaluate → fine-tune → predict
```

### Other commands
```bash
python main.py --phase1                # retrain from scratch
python main.py --ensemble              # train stacking ensemble
python main.py --tune                  # run Optuna hyperparameter search
python main.py --dashboard             # start local web dashboard (http://127.0.0.1:8000)
python main.py --monitor               # check rolling accuracy
python main.py --holdout-eval --train-cutoff 2026-01-01 --test-end 2026-03-21
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11 (Conda: CS-ENV) |
| Neural networks | PyTorch ≥ 2.0 |
| Gradient boosting | XGBoost ≥ 2.0 |
| Classical ML / meta-learner | scikit-learn ≥ 1.3 |
| Data processing | pandas ≥ 2.0, numpy ≥ 1.24 |
| NBA data (international) | nba_api ≥ 1.4 |
| NBA data (default/China) | hoopR parquet via HTTP, pyarrow ≥ 10.0 |
| Hyperparameter tuning | Optuna ≥ 3.0 |
| Dashboard | FastAPI + HTML |
| Automated scheduling | APScheduler 3.11 |
| Model persistence | joblib (sklearn/XGBoost), torch.save (PyTorch) |
| Storage | Flat files — CSV, JSON, `.pkl`, `.pth` *(no database required)* |
| Testing | pytest |

---

## File Map

```
main.py                              ← Run everything from here
src/
├── config.py                        All settings, paths, feature lists
├── phase0_ingest/                   Data ingestion (NBA API + hoopR)
├── phase1_build/
│   ├── features.py                  All 41 feature engineering functions
│   ├── network.py                   Primary MLP definition
│   ├── ensemble.py                  Stacking ensemble
│   ├── multi_model.py               3 sub-MLPs
│   ├── residual_model.py            XGBoost residual model
│   ├── simulation.py                Walk-forward simulation
│   └── baselines.py                 ELO, LR, RF, XGBoost baselines
├── phase2_continuous/
│   ├── cycle_manager.py             3-day evaluate → fine-tune → predict loop
│   ├── evaluator.py                 Predictions vs actuals
│   └── reporting.py                 Auto-generated Markdown reports
├── phase3_production/
│   ├── scheduler.py                 Automated pipeline (APScheduler)
│   ├── dashboard.py                 Web dashboard (FastAPI)
│   └── monitor.py                   Rolling accuracy + alerts
└── phase4_spread/
    └── margin_model.py              Spread / total prediction (XGBoost)

data/
├── raw/games_{season}.csv           Historical game logs
├── raw/player_box_{year}.parquet    Player box scores (injury data)
└── checkpoints/                     All saved models, scalers, predictions

TRAINING RESULT/                     Per-cycle prediction reports (14 cycles)
SIMULATION MODEL 2025-2026/          Full-season walk-forward simulation outputs
```

---

*This model is in active production use with 14 completed prediction cycles and 441 forward-tested games as of March 24, 2026.*
