# Cycle and Prediction Result

**Date / Run time:** 2026-03-15 19:03:26

## Run Details

- **Predictions saved to:** `/Users/leonardomatthew/Desktop/PROJECTS /NBA NEURAL NETWORK MODEL /data/checkpoints/predictions_latest.csv`
- **Model used:** `/Users/leonardomatthew/Desktop/PROJECTS /NBA NEURAL NETWORK MODEL /data/checkpoints/model_latest.pth`

---

## Cycle Summary

### 1. Evaluation

Evaluated last predictions: 39 correct out of 54 (72.2% accuracy).

### 2. Improvement

Fine-tuned on 54 new games; saved model_latest.pth

### 3. Preparation

Refreshed data/raw/ via China ingest. Schedule: next 3 days from 2026-03-13 (China: hoopR parquet / local CSV / China URL).

### 4. Next games predicted

3 days from 2026-03-13 (Mar 13, 14, 15) — 24 games predicted. See below for full list and ELO.

---

## Prediction Result

### Prediction Window

3 days from 2026-03-13 (Mar 13, 14, 15)

### Based on training

- training_20260226_174033.md

### Games Predicted

| # | Date | Away @ Home | P(home win) | P(away win) | Predicted winner | Confidence |
|---|------|-------------|-------------|-------------|------------------|------------|
| 1 | 2026-03-13 | DAL @ MEM | 42.54% | 57.46% | DAL | 57.5% |
| 2 | 2026-03-13 | DEN @ SAS | 68.35% | 31.65% | SAS | 68.3% |
| 3 | 2026-03-13 | BOS @ OKC | 77.68% | 22.32% | OKC | 77.7% |
| 4 | 2026-03-13 | CHI @ LAL | 84.10% | 15.90% | LAL | 84.1% |
| 5 | 2026-03-13 | MEM @ DET | 84.91% | 15.09% | DET | 84.9% |
| 6 | 2026-03-13 | NYK @ IND | 13.52% | 86.48% | NYK | 86.5% |
| 7 | 2026-03-13 | PHX @ TOR | 49.39% | 50.61% | PHX | 50.6% |
| 8 | 2026-03-13 | CLE @ DAL | 16.39% | 83.61% | CLE | 83.6% |
| 9 | 2026-03-14 | NOP @ HOU | 70.10% | 29.90% | HOU | 70.1% |
| 10 | 2026-03-14 | MIN @ GSW | 36.04% | 63.96% | MIN | 64.0% |
| 11 | 2026-03-14 | UTA @ POR | 72.39% | 27.61% | POR | 72.4% |
| 12 | 2026-03-14 | CHI @ LAC | 78.67% | 21.33% | LAC | 78.7% |
| 13 | 2026-03-14 | BKN @ PHI | 74.28% | 25.72% | PHI | 74.3% |
| 14 | 2026-03-14 | MIL @ ATL | 76.31% | 23.69% | ATL | 76.3% |
| 15 | 2026-03-14 | CHA @ SAS | 73.43% | 26.57% | SAS | 73.4% |
| 16 | 2026-03-14 | WAS @ BOS | 91.22% | 8.78% | BOS | 91.2% |
| 17 | 2026-03-15 | ORL @ MIA | 67.13% | 32.87% | MIA | 67.1% |
| 18 | 2026-03-15 | DEN @ LAL | 62.85% | 37.15% | LAL | 62.8% |
| 19 | 2026-03-15 | SAC @ LAC | 85.76% | 14.24% | LAC | 85.8% |
| 20 | 2026-03-15 | MIN @ OKC | 76.00% | 24.00% | OKC | 76.0% |
| 21 | 2026-03-15 | DAL @ CLE | 82.26% | 17.74% | CLE | 82.3% |
| 22 | 2026-03-15 | DET @ TOR | 30.86% | 69.14% | DET | 69.1% |
| 23 | 2026-03-15 | IND @ MIL | 73.14% | 26.86% | MIL | 73.1% |
| 24 | 2026-03-15 | POR @ PHI | 57.29% | 42.71% | PHI | 57.3% |

### Accuracy (evaluation)

- **model_accuracy:** 72.2%
- **evaluated_correct:** 39
- **evaluated_total:** 54

### Model Performance (detailed metrics)

- **Brier Score:** 0.2046
- **Log Loss:** 0.5963
- **ROC AUC:** 0.7237
- **Accuracy (all):** 72.2% (n=54)
- **Accuracy (above_60):** 74.3% (n=35)
- **Accuracy (above_70):** 80.0% (n=15)
- **Accuracy (above_80):** 87.5% (n=8)

#### Calibration (10 buckets)

| Bucket | Predicted avg | Actual avg | Count |
|--------|---------------|------------|-------|
| 0-10% | 8.05% | 0.00% | 1 |
| 10-20% | 16.46% | 0.00% | 2 |
| 20-30% | 25.52% | 50.00% | 4 |
| 30-40% | 37.72% | 57.14% | 7 |
| 40-50% | 46.00% | 60.00% | 5 |
| 50-60% | 55.35% | 78.57% | 14 |
| 60-70% | 64.77% | 84.62% | 13 |
| 70-80% | 74.60% | 100.00% | 3 |
| 80-90% | 83.96% | 80.00% | 5 |
| 90-100% | 95.00% | — | 0 |

### Cumulative Performance

- **This cycle:** 39/54 (72.2%)
- **All-time:** 280/387 (72.4%)
- **Cycles run:** 13

### Model vs ELO disagreement

Games where model probability differs from ELO-derived probability by more than 15%:

| Date | Away @ Home | P(model) | P(ELO) | Disagreement |
|------|-------------|----------|--------|--------------|
| 2026-03-13 | BOS @ OKC | 77.7% | 62.5% | 15.1% |
| 2026-03-14 | MIL @ ATL | 76.3% | 59.6% | 16.8% |
| 2026-03-15 | ORL @ MIA | 67.1% | 49.5% | 17.7% |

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
