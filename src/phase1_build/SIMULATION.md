# Phase 1 Simulation

The simulation uses the **saved schedule CSV** at `schedule/schedule_2026_jan_feb.csv` (January through end of data) for 3-day prediction and evaluation only. **Training is from Phase 0 data only** (`data/raw/`); the schedule CSV is not used for training. For each 3-day window from 2026-01-01 through 2026-02-07, the code predicts, then compares to actual results (only games with final scores).

## Schedule CSV format

Expected columns:

| Column | Meaning | Example |
|--------|---------|---------|
| Date | Game date YYYY-MM-DD | 2026-01-27 |
| Away_Team | Away team display name | Hawks, 76ers, Trail Blazers |
| Home_Team | Home team display name | Pacers, Kings, Cavaliers |
| Away_Score | Away points (empty if not final) | 132 or blank |
| Home_Score | Home points (empty if not final) | 116 or blank |
| Status | Final, Final-OT, Final-2OT, Scheduled | Final |

- **Evaluation:** Only rows with `Status` containing `"Final"` and non-null `Home_Score` and `Away_Score` are used for accuracy.
- **Display names:** Mapped to 3-letter abbreviations via `src/team_lookup.TEAM_DISPLAY_NAME_TO_ABBR` (e.g. Hawks → ATL, Denver Nuggets → DEN, Utah Jazz → UTA).

## 3-day windows

- Windows start at 2026-01-01 and advance by 3 days (Jan 1–3, Jan 4–6, …).
- Last window may be shorter if the schedule ends mid-window.
- For each window, the code filters the schedule to games in that date range, builds features from **Phase 0 data only** (game_date < 2026-01-01), runs inference, and computes accuracy only for games that have results.

## Accuracy

- **Per game:** Predicted winner = home if P(home win) ≥ 0.5, else away. Actual winner = home if Home_Score > Away_Score, else away. Correct if they match.
- **Per window:** Accuracy = (number correct) / (number of games in that window with results).
- **Overall:** Total correct / total evaluated across all windows.
- Windows with no games with results are skipped (no 0/0 printed).

## How to run

- **Saved data:** The schedule data (January through end of data) is saved at `schedule/schedule_2026_jan_feb.csv`. The simulation uses this file by default.
- Default schedule path: `schedule/schedule_2026_jan_feb.csv` (relative to project root).
- `python main.py --simulate` — run with default schedule.
- `python main.py --simulate --schedule path/to/schedule.csv` — run with custom schedule.

Requires `data/checkpoints/model_v0.pth` and `data/checkpoints/scaler.pkl` (run `python main.py --phase1` first).

## Duplicates

If the CSV has duplicate (date, home, away) rows, the simulation dedupes by keeping the first occurrence when parsing the schedule.
