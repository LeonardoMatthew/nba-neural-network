# Cycle and Prediction Result

**Date / Run time:** 2026-03-15 19:04:58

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
| 1 | 2026-03-13 | DAL @ MEM | 42.50% | 57.50% | DAL | 57.5% |
| 2 | 2026-03-13 | DEN @ SAS | 69.50% | 30.50% | SAS | 69.5% |
| 3 | 2026-03-13 | BOS @ OKC | 80.08% | 19.92% | OKC | 80.1% |
| 4 | 2026-03-13 | CHI @ LAL | 85.15% | 14.85% | LAL | 85.2% |
| 5 | 2026-03-13 | MEM @ DET | 86.17% | 13.83% | DET | 86.2% |
| 6 | 2026-03-13 | NYK @ IND | 13.45% | 86.55% | NYK | 86.5% |
| 7 | 2026-03-13 | PHX @ TOR | 50.12% | 49.88% | TOR | 50.1% |
| 8 | 2026-03-13 | CLE @ DAL | 16.48% | 83.52% | CLE | 83.5% |
| 9 | 2026-03-14 | NOP @ HOU | 70.90% | 29.10% | HOU | 70.9% |
| 10 | 2026-03-14 | MIN @ GSW | 36.13% | 63.87% | MIN | 63.9% |
| 11 | 2026-03-14 | UTA @ POR | 72.95% | 27.05% | POR | 73.0% |
| 12 | 2026-03-14 | CHI @ LAC | 79.74% | 20.26% | LAC | 79.7% |
| 13 | 2026-03-14 | BKN @ PHI | 74.94% | 25.06% | PHI | 74.9% |
| 14 | 2026-03-14 | MIL @ ATL | 77.71% | 22.29% | ATL | 77.7% |
| 15 | 2026-03-14 | CHA @ SAS | 75.01% | 24.99% | SAS | 75.0% |
| 16 | 2026-03-14 | WAS @ BOS | 91.75% | 8.25% | BOS | 91.8% |
| 17 | 2026-03-15 | ORL @ MIA | 68.37% | 31.63% | MIA | 68.4% |
| 18 | 2026-03-15 | DEN @ LAL | 63.57% | 36.43% | LAL | 63.6% |
| 19 | 2026-03-15 | SAC @ LAC | 86.61% | 13.39% | LAC | 86.6% |
| 20 | 2026-03-15 | MIN @ OKC | 77.47% | 22.53% | OKC | 77.5% |
| 21 | 2026-03-15 | DAL @ CLE | 83.03% | 16.97% | CLE | 83.0% |
| 22 | 2026-03-15 | DET @ TOR | 30.76% | 69.24% | DET | 69.2% |
| 23 | 2026-03-15 | IND @ MIL | 73.87% | 26.13% | MIL | 73.9% |
| 24 | 2026-03-15 | POR @ PHI | 57.81% | 42.19% | PHI | 57.8% |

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
- **All-time:** 319/441 (72.3%)
- **Cycles run:** 14

### Model vs ELO disagreement

Games where model probability differs from ELO-derived probability by more than 15%:

| Date | Away @ Home | P(model) | P(ELO) | Disagreement |
|------|-------------|----------|--------|--------------|
| 2026-03-13 | BOS @ OKC | 80.1% | 62.5% | 17.5% |
| 2026-03-14 | MIL @ ATL | 77.7% | 59.6% | 18.2% |
| 2026-03-15 | ORL @ MIA | 68.4% | 49.5% | 18.9% |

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
