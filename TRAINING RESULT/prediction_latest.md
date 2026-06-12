# Cycle and Prediction Result

**Date / Run time:** 2026-03-15 19:07:10

## Run Details

- **Predictions saved to:** `/Users/leonardomatthew/Desktop/PROJECTS /NBA NEURAL NETWORK MODEL /data/checkpoints/predictions_latest.csv`
- **Model used:** `/Users/leonardomatthew/Desktop/PROJECTS /NBA NEURAL NETWORK MODEL /data/checkpoints/model_latest.pth`

---

## Cycle Summary

### 1. Evaluation

Had 24 previous prediction(s); none could be evaluated (no matching results in data/raw/ for that window). Update data/raw/ with latest game results to enable evaluation.

### 2. Improvement

No new results; no retrain.

### 3. Preparation

Refreshed data/raw/ via China ingest. Schedule: next 3 days from 2026-03-16 (China: hoopR parquet / local CSV / China URL).

### 4. Next games predicted

3 days from 2026-03-16 (Mar 16, 17, 18) — 21 games predicted. See below for full list and ELO.

---

## Prediction Result

### Prediction Window

3 days from 2026-03-16 (Mar 16, 17, 18)

### Based on training

- training_20260226_174033.md

### Games Predicted

| # | Date | Away @ Home | P(home win) | P(away win) | Predicted winner | Confidence |
|---|------|-------------|-------------|-------------|------------------|------------|
| 1 | 2026-03-16 | GSW @ NYK | 73.18% | 26.82% | NYK | 73.2% |
| 2 | 2026-03-16 | UTA @ SAC | 58.02% | 41.98% | SAC | 58.0% |
| 3 | 2026-03-16 | ORL @ ATL | 65.62% | 34.38% | ATL | 65.6% |
| 4 | 2026-03-16 | GSW @ WAS | 30.04% | 69.96% | GSW | 70.0% |
| 5 | 2026-03-16 | POR @ BKN | 35.41% | 64.59% | POR | 64.6% |
| 6 | 2026-03-16 | PHX @ BOS | 67.61% | 32.39% | BOS | 67.6% |
| 7 | 2026-03-17 | MEM @ CHI | 62.64% | 37.36% | CHI | 62.6% |
| 8 | 2026-03-17 | DAL @ NOP | 67.19% | 32.81% | NOP | 67.2% |
| 9 | 2026-03-17 | LAL @ HOU | 56.23% | 43.77% | HOU | 56.2% |
| 10 | 2026-03-17 | SAS @ LAC | 59.19% | 40.81% | LAC | 59.2% |
| 11 | 2026-03-17 | MIA @ CHA | 48.45% | 51.55% | MIA | 51.6% |
| 12 | 2026-03-17 | OKC @ ORL | 62.43% | 37.57% | ORL | 62.4% |
| 13 | 2026-03-17 | DET @ WAS | 11.06% | 88.94% | DET | 88.9% |
| 14 | 2026-03-17 | IND @ NYK | 89.11% | 10.89% | NYK | 89.1% |
| 15 | 2026-03-18 | CLE @ MIL | 25.05% | 74.95% | CLE | 75.0% |
| 16 | 2026-03-18 | PHX @ MIN | 60.59% | 39.41% | MIN | 60.6% |
| 17 | 2026-03-18 | PHI @ DEN | 73.57% | 26.43% | DEN | 73.6% |
| 18 | 2026-03-18 | SAS @ SAC | 20.09% | 79.91% | SAS | 79.9% |
| 19 | 2026-03-18 | GSW @ BOS | 73.86% | 26.14% | BOS | 73.9% |
| 20 | 2026-03-18 | OKC @ BKN | 12.06% | 87.94% | OKC | 87.9% |
| 21 | 2026-03-18 | POR @ IND | 37.66% | 62.34% | POR | 62.3% |

### Accuracy (evaluation)

- **model_accuracy:** —
- **evaluated_correct:** —
- **evaluated_total:** —

(24 game(s) in last window could not be evaluated — no matching results in data/raw/. Update data/raw/ with latest game results to enable evaluation.)

### Games missing (no result in data/raw/)

The following predicted games had no matching result in data/raw/ (future or missing data):

| # | Date | Away @ Home | Predicted winner |
|---|------|-------------|------------------|
| 1 | 2026-03-13 | DAL @ MEM | DAL |
| 2 | 2026-03-13 | DEN @ SAS | SAS |
| 3 | 2026-03-13 | BOS @ OKC | OKC |
| 4 | 2026-03-13 | CHI @ LAL | LAL |
| 5 | 2026-03-13 | MEM @ DET | DET |
| 6 | 2026-03-13 | NYK @ IND | NYK |
| 7 | 2026-03-13 | PHX @ TOR | TOR |
| 8 | 2026-03-13 | CLE @ DAL | CLE |
| 9 | 2026-03-14 | NOP @ HOU | HOU |
| 10 | 2026-03-14 | MIN @ GSW | MIN |
| 11 | 2026-03-14 | UTA @ POR | POR |
| 12 | 2026-03-14 | CHI @ LAC | LAC |
| 13 | 2026-03-14 | BKN @ PHI | PHI |
| 14 | 2026-03-14 | MIL @ ATL | ATL |
| 15 | 2026-03-14 | CHA @ SAS | SAS |
| 16 | 2026-03-14 | WAS @ BOS | BOS |
| 17 | 2026-03-15 | ORL @ MIA | MIA |
| 18 | 2026-03-15 | DEN @ LAL | LAL |
| 19 | 2026-03-15 | SAC @ LAC | LAC |
| 20 | 2026-03-15 | MIN @ OKC | OKC |
| 21 | 2026-03-15 | DAL @ CLE | CLE |
| 22 | 2026-03-15 | DET @ TOR | DET |
| 23 | 2026-03-15 | IND @ MIL | MIL |
| 24 | 2026-03-15 | POR @ PHI | PHI |

### Cumulative Performance

- **This cycle:** —
- **All-time:** 319/441 (72.3%)
- **Cycles run:** 14

### Model vs ELO disagreement

Games where model probability differs from ELO-derived probability by more than 15%:

| Date | Away @ Home | P(model) | P(ELO) | Disagreement |
|------|-------------|----------|--------|--------------|
| 2026-03-16 | ORL @ ATL | 65.6% | 46.1% | 19.5% |
| 2026-03-17 | SAS @ LAC | 59.2% | 38.2% | 21.0% |
| 2026-03-17 | OKC @ ORL | 62.4% | 26.2% | 36.2% |

### ELO Rank

| Rank | Team | ELO |
|------|------|-----|
| 1 | OKC | 1728.2 |
| 2 | SAS | 1657.3 |
| 3 | BOS | 1639.1 |
| 4 | DET | 1623.8 |
| 5 | CLE | 1611.9 |
| 6 | NYK | 1596.3 |
| 7 | LAL | 1588.3 |
| 8 | DEN | 1580.9 |
| 9 | HOU | 1578.0 |
| 10 | LAC | 1573.8 |
| 11 | MIN | 1573.0 |
| 12 | PHX | 1565.0 |
| 13 | ORL | 1548.6 |
| 14 | MIA | 1544.8 |
| 15 | ATL | 1521.3 |
| 16 | CHA | 1516.1 |
| 17 | GSW | 1493.4 |
| 18 | TOR | 1492.5 |
| 19 | POR | 1488.8 |
| 20 | PHI | 1478.8 |
| 21 | MIL | 1454.1 |
| 22 | CHI | 1409.6 |
| 23 | NOP | 1405.2 |
| 24 | DAL | 1376.4 |
| 25 | MEM | 1361.8 |
| 26 | SAC | 1346.6 |
| 27 | IND | 1327.1 |
| 28 | UTA | 1326.0 |
| 29 | BKN | 1315.7 |
| 30 | WAS | 1277.6 |

### ELO Rank Change Summary

No rank changes from previous run.

### Biggest movers (rank change)

**Moved up (top 5):**
- (none)

**Moved down (top 5):**
- (none)
