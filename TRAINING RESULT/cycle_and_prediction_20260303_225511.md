# Cycle and Prediction Result

**Date / Run time:** 2026-03-03 22:55:11

## Run Details

- **Predictions saved to:** `/Users/leonardomatthew/Desktop/PROJECTS /NBA NEURAL NETWORK MODEL /data/checkpoints/predictions_latest.csv`
- **Model used:** `/Users/leonardomatthew/Desktop/PROJECTS /NBA NEURAL NETWORK MODEL /data/checkpoints/model_latest.pth`

---

## Cycle Summary

### 1. Evaluation

Had 25 previous prediction(s); none could be evaluated (no matching results in data/raw/ for that window). Update data/raw/ with latest game results to enable evaluation.

### 2. Improvement

No new results; no retrain.

### 3. Preparation

Refreshed data/raw/ via China ingest. Schedule: next 3 days from 2026-03-03 (China: hoopR parquet / local CSV / China URL).

### 4. Next 3 days predicted

3 days from 2026-03-03 (Feb 3, 4, 5) — 25 games predicted. See below for full list and ELO.

---

## Prediction Result

### Prediction Window

3 days from 2026-03-03 (Feb 3, 4, 5)

### Based on training

- training_20260226_174033.md

### Games Predicted

| # | Date | Away @ Home | P(home win) | P(away win) | Predicted winner | Confidence |
|---|------|-------------|-------------|-------------|------------------|------------|
| 1 | 2026-03-05 | LAL @ DEN | 51.13% | 48.87% | DEN | 51.1% |
| 2 | 2026-03-05 | NOP @ SAC | 35.92% | 64.08% | NOP | 64.1% |
| 3 | 2026-03-05 | CHI @ PHX | 58.70% | 41.30% | PHX | 58.7% |
| 4 | 2026-03-05 | TOR @ MIN | 57.69% | 42.31% | MIN | 57.7% |
| 5 | 2026-03-05 | DET @ SAS | 57.26% | 42.74% | SAS | 57.3% |
| 6 | 2026-03-05 | BKN @ MIA | 76.78% | 23.22% | MIA | 76.8% |
| 7 | 2026-03-05 | GSW @ HOU | 64.35% | 35.65% | HOU | 64.3% |
| 8 | 2026-03-05 | DAL @ ORL | 52.53% | 47.47% | ORL | 52.5% |
| 9 | 2026-03-05 | UTA @ WAS | 37.35% | 62.65% | UTA | 62.7% |
| 10 | 2026-03-04 | IND @ LAC | 72.52% | 27.48% | LAC | 72.5% |
| 11 | 2026-03-04 | ATL @ MIL | 45.35% | 54.65% | ATL | 54.6% |
| 12 | 2026-03-04 | POR @ MEM | 50.33% | 49.67% | MEM | 50.3% |
| 13 | 2026-03-04 | CHA @ BOS | 65.49% | 34.51% | BOS | 65.5% |
| 14 | 2026-03-04 | UTA @ PHI | 73.76% | 26.24% | PHI | 73.8% |
| 15 | 2026-03-04 | OKC @ NYK | 55.15% | 44.85% | NYK | 55.1% |
| 16 | 2026-03-03 | PHX @ SAC | 32.08% | 67.92% | PHX | 67.9% |
| 17 | 2026-03-03 | NOP @ LAL | 66.04% | 33.96% | LAL | 66.0% |
| 18 | 2026-03-03 | SAS @ PHI | 40.61% | 59.39% | SAS | 59.4% |
| 19 | 2026-03-03 | OKC @ CHI | 18.34% | 81.66% | OKC | 81.7% |
| 20 | 2026-03-03 | MEM @ MIN | 65.88% | 34.12% | MIN | 65.9% |
| 21 | 2026-03-03 | BKN @ MIA | 76.38% | 23.62% | MIA | 76.4% |
| 22 | 2026-03-03 | NYK @ TOR | 41.24% | 58.76% | NYK | 58.8% |
| 23 | 2026-03-03 | DAL @ CHA | 65.00% | 35.00% | CHA | 65.0% |
| 24 | 2026-03-03 | DET @ CLE | 54.68% | 45.32% | CLE | 54.7% |
| 25 | 2026-03-03 | WAS @ ORL | 77.93% | 22.07% | ORL | 77.9% |

### Accuracy (evaluation)

- **model_accuracy:** —
- **evaluated_correct:** —
- **evaluated_total:** —

(25 game(s) in last window could not be evaluated — no matching results in data/raw/. Update data/raw/ with latest game results to enable evaluation.)

### Cumulative Performance

- **This cycle:** —
- **All-time:** 69/96 (71.9%)
- **Cycles run:** 5

### Model vs ELO disagreement

Games where model probability differs from ELO-derived probability by more than 15%:

| Date | Away @ Home | P(model) | P(ELO) | Disagreement |
|------|-------------|----------|--------|--------------|
| 2026-03-04 | OKC @ NYK | 55.1% | 37.1% | 18.1% |

### ELO Rank

| Rank | Team | ELO |
|------|------|-----|
| 1 | OKC | 1698.5 |
| 2 | DET | 1667.0 |
| 3 | BOS | 1657.9 |
| 4 | SAS | 1627.6 |
| 5 | CLE | 1616.2 |
| 6 | NYK | 1606.7 |
| 7 | MIN | 1594.1 |
| 8 | HOU | 1593.6 |
| 9 | DEN | 1561.9 |
| 10 | LAL | 1560.6 |
| 11 | LAC | 1548.1 |
| 12 | PHX | 1547.5 |
| 13 | TOR | 1522.5 |
| 14 | GSW | 1514.6 |
| 15 | MIA | 1500.2 |
| 16 | ORL | 1499.2 |
| 17 | CHA | 1498.4 |
| 18 | PHI | 1495.1 |
| 19 | POR | 1492.9 |
| 20 | ATL | 1490.6 |
| 21 | MIL | 1482.3 |
| 22 | MEM | 1410.1 |
| 23 | CHI | 1403.5 |
| 24 | DAL | 1396.6 |
| 25 | NOP | 1387.2 |
| 26 | IND | 1357.1 |
| 27 | SAC | 1343.5 |
| 28 | UTA | 1315.8 |
| 29 | WAS | 1307.2 |
| 30 | BKN | 1303.4 |

### ELO Rank Change Summary

Compared to previous run: 3 team(s) moved up, 3 moved down.

### Biggest movers (rank change)

**Moved up (top 5):**
- DEN: 10 → 9 (+1)
- LAC: 12 → 11 (+1)
- TOR: 14 → 13 (+1)

**Moved down (top 5):**
- LAL: 9 → 10 (-1)
- PHX: 11 → 12 (-1)
- GSW: 13 → 14 (-1)
