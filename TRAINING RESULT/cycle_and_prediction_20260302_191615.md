# Cycle and Prediction Result

**Date / Run time:** 2026-03-02 19:16:15

## Run Details

- **Predictions saved to:** `/Users/leonardomatthew/Desktop/PROJECTS /NBA NEURAL NETWORK MODEL /data/checkpoints/predictions_latest.csv`
- **Model used:** `/Users/leonardomatthew/Desktop/PROJECTS /NBA NEURAL NETWORK MODEL /data/checkpoints/model_latest.pth`

---

## Cycle Summary

### 1. Evaluation

Evaluated last predictions: 14 correct out of 20 (70.0% accuracy).

### 2. Improvement

Fine-tuned on 20 new games; saved model_latest.pth

### 3. Preparation

Refreshed data/raw/ via China ingest. Schedule: next 3 days from 2026-02-28 (China: hoopR parquet / local CSV / China URL).

### 4. Next 3 days predicted

3 days from 2026-02-28 (Feb 28, 1, 2) — 20 games predicted. See below for full list and ELO.

---

## Prediction Result

### Prediction Window

3 days from 2026-02-28 (Feb 28, 1, 2)

### Based on training

- training_20260226_174033.md

### Games Predicted

| # | Date | Away @ Home | P(home win) | P(away win) | Predicted winner | Confidence |
|---|------|-------------|-------------|-------------|------------------|------------|
| 1 | 2026-03-02 | LAC @ GSW | 41.08% | 58.92% | LAC | 58.9% |
| 2 | 2026-03-02 | DEN @ UTA | 17.56% | 82.44% | DEN | 82.4% |
| 3 | 2026-03-02 | BOS @ MIL | 35.41% | 64.59% | BOS | 64.6% |
| 4 | 2026-03-02 | HOU @ WAS | 20.50% | 79.50% | HOU | 79.5% |
| 5 | 2026-03-01 | SAC @ LAL | 65.39% | 34.61% | LAL | 65.4% |
| 6 | 2026-03-01 | NOP @ LAC | 64.60% | 35.40% | LAC | 64.6% |
| 7 | 2026-03-01 | PHI @ BOS | 63.56% | 36.44% | BOS | 63.6% |
| 8 | 2026-03-01 | OKC @ DAL | 28.57% | 71.43% | OKC | 71.4% |
| 9 | 2026-03-01 | POR @ ATL | 58.50% | 41.50% | ATL | 58.5% |
| 10 | 2026-03-01 | DET @ ORL | 37.31% | 62.69% | DET | 62.7% |
| 11 | 2026-03-01 | MEM @ IND | 40.44% | 59.56% | MEM | 59.6% |
| 12 | 2026-03-01 | CLE @ BKN | 17.37% | 82.63% | CLE | 82.6% |
| 13 | 2026-03-01 | MIL @ CHI | 30.30% | 69.70% | MIL | 69.7% |
| 14 | 2026-03-01 | MIN @ DEN | 54.89% | 45.11% | DEN | 54.9% |
| 15 | 2026-03-01 | SAS @ NYK | 54.17% | 45.83% | NYK | 54.2% |
| 16 | 2026-02-28 | NOP @ UTA | 33.09% | 66.91% | NOP | 66.9% |
| 17 | 2026-02-28 | LAL @ GSW | 42.77% | 57.23% | LAL | 57.2% |
| 18 | 2026-02-28 | TOR @ WAS | 24.20% | 75.80% | TOR | 75.8% |
| 19 | 2026-02-28 | HOU @ MIA | 48.60% | 51.40% | HOU | 51.4% |
| 20 | 2026-02-28 | POR @ CHA | 58.21% | 41.79% | CHA | 58.2% |

### Accuracy (evaluation)

- **model_accuracy:** 70.0%
- **evaluated_correct:** 14
- **evaluated_total:** 20

### Model Performance (detailed metrics)

- **Brier Score:** 0.2069
- **Log Loss:** 0.5994
- **ROC AUC:** 0.7448
- **Accuracy (all):** 70.0% (n=20)
- **Accuracy (above_60):** 71.4% (n=7)
- **Accuracy (above_70):** 100.0% (n=4)
- **Accuracy (above_80):** 100.0% (n=1)

#### Calibration (10 buckets)

| Bucket | Predicted avg | Actual avg | Count |
|--------|---------------|------------|-------|
| 0-10% | 5.00% | — | 0 |
| 10-20% | 15.00% | — | 0 |
| 20-30% | 25.41% | 0.00% | 2 |
| 30-40% | 35.86% | 0.00% | 1 |
| 40-50% | 43.94% | 28.57% | 7 |
| 50-60% | 54.68% | 66.67% | 6 |
| 60-70% | 63.78% | 0.00% | 2 |
| 70-80% | 72.46% | 100.00% | 1 |
| 80-90% | 84.99% | 100.00% | 1 |
| 90-100% | 95.00% | — | 0 |

### Cumulative Performance

- **This cycle:** 14/20 (70.0%)
- **All-time:** 56/80 (70.0%)
- **Cycles run:** 4

### ELO Rank

| Rank | Team | ELO |
|------|------|-----|
| 1 | OKC | 1695.5 |
| 2 | DET | 1661.2 |
| 3 | BOS | 1646.3 |
| 4 | SAS | 1638.8 |
| 5 | CLE | 1613.3 |
| 6 | HOU | 1603.5 |
| 7 | NYK | 1595.4 |
| 8 | MIN | 1584.6 |
| 9 | DEN | 1567.4 |
| 10 | PHX | 1547.5 |
| 11 | LAL | 1546.3 |
| 12 | GSW | 1533.8 |
| 13 | LAC | 1532.3 |
| 14 | TOR | 1517.8 |
| 15 | POR | 1514.3 |
| 16 | ORL | 1505.0 |
| 17 | PHI | 1501.1 |
| 18 | MIL | 1500.9 |
| 19 | CHA | 1487.6 |
| 20 | MIA | 1486.9 |
| 21 | ATL | 1479.9 |
| 22 | MEM | 1401.1 |
| 23 | DAL | 1399.7 |
| 24 | CHI | 1390.5 |
| 25 | NOP | 1385.0 |
| 26 | IND | 1366.1 |
| 27 | SAC | 1348.1 |
| 28 | UTA | 1328.2 |
| 29 | WAS | 1315.3 |
| 30 | BKN | 1306.3 |

### ELO Rank Change Summary

Compared to previous run: 3 team(s) moved up, 3 moved down.

### Biggest movers (rank change)

**Moved up (top 5):**
- DET: 3 → 2 (+1)
- GSW: 13 → 12 (+1)
- MIL: 19 → 18 (+1)

**Moved down (top 5):**
- BOS: 2 → 3 (-1)
- LAC: 12 → 13 (-1)
- CHA: 18 → 19 (-1)
