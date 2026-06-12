# Tuning, Ensemble, and Jan 2026–to–Today Simulation

This document describes how to run hyperparameter tuning, train the stacking ensemble, and evaluate accuracy on the “Jan 2026 through yesterday” simulation using local data only.

## Workflow

1. **Run Optuna tuning (optional)**  
   ```bash
   python main.py --tune
   ```  
   - Tunes sub-models (strength, context, efficiency) and writes `data/checkpoints/best_hparams.json`.  
   - Default is 30 trials; you can change `n_trials` in `main.py` (e.g. `run_full_tuning(n_trials=50)`).

2. **Train the stacking ensemble**  
   ```bash
   python main.py --ensemble
   ```  
   - Trains the full stacking ensemble (3 sub-models + residual + meta) on Phase 0 data.  
   - If `best_hparams.json` exists, the ensemble uses those tuned hyperparameters for the sub-models.  
   - Saves all components under `data/checkpoints/` (submodels, residual model, meta model, calibrator).

3. **Run Jan 2026–to–yesterday simulation**  
   ```bash
   python main.py --simulate-2026-to-today
   ```  
   - Builds the evaluation schedule from `data/raw/games_2025-26.csv` (games from 2026-01-01 through yesterday).  
   - Uses 3-day windows; training data is all games before the simulation start (same as `--simulate`).  
   - If ensemble checkpoints exist, simulation uses the **ensemble** (with inference-time residual features); otherwise it uses the single MLP.  
   - Prints per-window and overall model accuracy and ELO baseline; writes a report to `TRAINING RESULT/`.

## Interpreting accuracy

- **Overall (model):** Fraction of games in the evaluation period where the model’s predicted winner (home if P(home win) ≥ 0.5) matches the actual winner.  
- **Overall (ELO baseline):** Same metric for the rule “pick home if home ELO > away ELO”.  
- Report path and exact filename are printed at the end of the run (e.g. under `TRAINING RESULT/`).

## Optional: train only on data before 2026-01-01

For a strict “no 2026 data in training” evaluation, ensure the model (and optionally the ensemble) is trained only on games with `game_date < 2026-01-01`. You can do this by running training with a cutoff (see Phase 1 / runner docs for `train_cutoff_date`) before running `--ensemble` and `--simulate-2026-to-today`.

## Summary

| Step | Command | Output |
|------|---------|--------|
| Tune (optional) | `python main.py --tune` | `data/checkpoints/best_hparams.json` |
| Train ensemble | `python main.py --ensemble` | Ensemble checkpoints in `data/checkpoints/` |
| Evaluate | `python main.py --simulate-2026-to-today` | Accuracy and report in TRAINING RESULT |
