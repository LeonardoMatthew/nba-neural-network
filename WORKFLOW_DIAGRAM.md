# NBA Neural Network — Workflow Diagram

High-level workflow of the project: entry points, phases, data flow, and the continuous prediction cycle.

---

## Phase explanations

| Phase | What it does |
|-------|--------------|
| **Phase 0 — Ingest** | Fetches historical NBA game data (scores, dates, teams) from APIs or China-accessible sources. Writes CSV files to `data/raw/`. Run once at setup. |
| **Phase 1 — Build & Predict** | Trains a neural network on past games using features like Net Rating, Pace, ELO, H2H. Saves the model and scaler, then predicts winners for the next 3 days. |
| **Phase 2 — Continuous cycle** | Run every 3 days. Compares last predictions to actual results, fine-tunes the model on new games, fetches the next 3 days schedule (fallback to fewer if empty), predicts, and writes a report to TRAINING RESULT. |

---

## 1. Entry points (main.py)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  python main.py [options]                                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│  --init           Phase 0 (ingest) → Phase 1 (train + first prediction)     │
│  --phase0         Phase 0 only: ingest to data/raw/                         │
│  --phase1         Phase 1 only: train + predict (assumes raw data exists)   │
│  --simulate       Phase 1 simulation: 3-day windows from schedule CSV       │
│  --cycle          Phase 2: evaluate → retrain → schedule → predict → report │
│  --from-date      With --cycle: first day of next 7-day window (YYYY-MM-DD) │
│  --enrich-names   Add home/away team names to raw CSVs                      │
│  --china          Phase 0: use China-accessible sources                     │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. End-to-end workflow (phases and data flow)

```mermaid
flowchart TB
    subgraph entry["Entry"]
        INIT["--init"]
        P0["--phase0"]
        P1["--phase1"]
        SIM["--simulate"]
        CYCLE["--cycle"]
    end

    subgraph phase0["Phase 0: Ingest"]
        INGEST["Ingest historical games\n(nba_api or China sources)"]
        RAW["data/raw/\ngames_2023-24.csv, 2024-25, 2025-26"]
    end

    subgraph phase1["Phase 1: Build & Predict"]
        LOAD_RAW["Load raw games\n(game_date ≤ yesterday)"]
        FEAT["Feature engineering\n(Net Rating, Pace, EFG%, H2H, ELO, etc.)"]
        TRAIN["Train neural network\n(NBAWinPredictor)"]
        SAVE["Save model_v0.pth\n+ scaler.pkl"]
        SCHED1["Fetch next 3 days\n(ScheduleScraper / schedule_helper)"]
        INFER["Build inference features\n→ predict P(home win)"]
        PRED_CSV["predictions_latest.csv\n(data/checkpoints/)"]
    end

    subgraph phase2["Phase 2: Continuous cycle"]
        EVAL["Evaluate last predictions\nvs data/raw/ actuals"]
        RETRAIN["If new results: fine-tune\non new games only\n→ model_latest.pth"]
        SCHED2["Fetch next 3 days\n(schedule CSV or API)\n(fallback 2→1 if empty)"]
        PRED2["Predict upcoming games"]
        REPORT["Write report to\nTRAINING RESULT/"]
    end

    INIT --> INGEST
    P0 --> INGEST
    INGEST --> RAW

    INIT --> LOAD_RAW
    P1 --> LOAD_RAW
    RAW --> LOAD_RAW

    LOAD_RAW --> FEAT
    FEAT --> TRAIN
    TRAIN --> SAVE
    SAVE --> SCHED1
    SCHED1 --> INFER
    INFER --> PRED_CSV

    CYCLE --> EVAL
    EVAL --> RETRAIN
    RETRAIN --> SCHED2
    SCHED2 --> PRED2
    PRED2 --> REPORT

    PRED_CSV -.->|"next cycle"| EVAL
    RAW -.->|"actuals"| EVAL
```

---

## 3. Phase 2 cycle (detail)

What runs when you execute **`python main.py --cycle`** (or “START”):

```mermaid
flowchart LR
    subgraph cycle["Phase 2 cycle (every 3 days)"]
        A["1. Evaluate\npredictions_latest.csv\nvs data/raw/ actuals"]
        B["2. Retrain?\nIf new games: load\nmodel_latest/model_v0\n→ fine-tune on new\n→ save model_latest.pth"]
        C["3. Schedule\nFetch next 3 days\n(local CSV or API)"]
        D["4. Predict\nLoad model + scaler\n→ inference →\npredictions_latest.csv"]
        E["5. Report\nTRAINING RESULT/\nprediction_latest.md\n+ ELO rank"]
    end
    A --> B --> C --> D --> E
```

---

## 4. Data and artifact flow

```mermaid
flowchart LR
    subgraph inputs["Inputs"]
        API["nba_api / China sources"]
        SCSV["schedule/*.csv"]
    end

    subgraph storage["Storage"]
        RAW["data/raw/\n(game CSVs)"]
        CK["data/checkpoints/\nmodel_v0.pth, model_latest.pth\nscaler.pkl, predictions_latest.csv"]
        RESULT["TRAINING RESULT/\nprediction_latest.md\nMODEL SAVE/ (on request)"]
    end

    subgraph model["Model"]
        NN["NBAWinPredictor\n(PyTorch)"]
        SCALER["StandardScaler"]
    end

    API --> RAW
    RAW --> NN
    RAW --> SCALER
    SCSV --> CK
    NN --> CK
    SCALER --> CK
    CK --> RESULT
```

---

## 5. Phase 1 training and prediction (detail)

```mermaid
flowchart TB
    subgraph train["Training"]
        T1["Load games from data/raw/\nfilter game_date ≤ yesterday"]
        T2["build_features_for_training()\nNet Rating, Pace, EFG%, H2H, ELO diff"]
        T3["StandardScaler.fit_transform"]
        T4["NBAWinPredictor\ntrain_model()"]
        T5["save model_v0.pth, scaler.pkl"]
    end

    subgraph pred["Prediction"]
        P1["ScheduleScraper.fetch_next_3_days()\nor schedule_helper"]
        P2["build_features_for_inference()\n(past games → team stats)"]
        P3["scaler.transform\nmodel forward → P(home win)"]
        P4["Write predictions_latest.csv"]
    end

    T1 --> T2 --> T3 --> T4 --> T5
    T5 --> P1
    P1 --> P2 --> P3 --> P4
    T1 -.->|"past_games"| P2
```

---

## 6. Execution order summary

| Order | Phase   | Command / Action                                      |
|-------|--------|--------------------------------------------------------|
| 1     | Phase 0| `--phase0` or first part of `--init`                  |
| 2     | Phase 1| `--phase1` or second part of `--init`                 |
| 3+    | Phase 2| `--cycle` every 3 days (evaluate → retrain → predict) |

**Typical usage:**
- One-time setup: `python main.py --init` (or run Phase 0 once, then `--phase1`).
- Ongoing: `python main.py --cycle` (or “START”) every 3 days for evaluation, retraining, and next 3-day predictions.
