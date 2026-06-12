"""Unit tests for Phase 2 evaluator."""

import pandas as pd
import pytest

from src.phase2_continuous.evaluator import evaluate_predictions


def test_evaluate_predictions_structure_and_accuracy(tmp_path):
    """evaluate_predictions returns accuracy, total, correct, and results list with expected keys."""
    pred_csv = tmp_path / "pred.csv"
    pred_df = pd.DataFrame([
        {"game_date": "2024-01-01", "home": "BOS", "away": "LAL", "P_home_win": 0.6, "predicted_winner": "BOS"},
        {"game_date": "2024-01-02", "home": "MIA", "away": "BOS", "P_home_win": 0.4, "predicted_winner": "BOS"},
    ])
    pred_df.to_csv(pred_csv, index=False)

    raw_games = pd.DataFrame([
        {"game_date": "2024-01-01", "home_team_abbr": "BOS", "away_team_abbr": "LAL", "home_wl": "W"},
        {"game_date": "2024-01-02", "home_team_abbr": "MIA", "away_team_abbr": "BOS", "home_wl": "L"},
    ])

    out = evaluate_predictions(predictions_path=str(pred_csv), raw_games=raw_games)

    assert "accuracy" in out
    assert "total" in out
    assert "correct" in out
    assert "results" in out
    assert out["total"] == 2
    assert out["correct"] == 2  # BOS won at home; MIA lost so away BOS won
    assert out["accuracy"] == 1.0
    assert len(out["results"]) == 2
    for r in out["results"]:
        assert "game_date" in r
        assert "home" in r
        assert "away" in r
        assert "predicted_winner" in r
        assert "actual_winner" in r
        assert "correct" in r


def test_evaluate_predictions_partial_correct(tmp_path):
    """evaluate_predictions accuracy and correct count when one prediction is wrong."""
    pred_csv = tmp_path / "pred2.csv"
    pred_df = pd.DataFrame([
        {"game_date": "2024-01-01", "home": "BOS", "away": "LAL", "P_home_win": 0.6, "predicted_winner": "BOS"},
        {"game_date": "2024-01-02", "home": "MIA", "away": "BOS", "P_home_win": 0.4, "predicted_winner": "MIA"},
    ])
    pred_df.to_csv(pred_csv, index=False)

    raw_games = pd.DataFrame([
        {"game_date": "2024-01-01", "home_team_abbr": "BOS", "away_team_abbr": "LAL", "home_wl": "W"},
        {"game_date": "2024-01-02", "home_team_abbr": "MIA", "away_team_abbr": "BOS", "home_wl": "L"},
    ])

    out = evaluate_predictions(predictions_path=str(pred_csv), raw_games=raw_games)

    assert out["total"] == 2
    assert out["correct"] == 1
    assert out["accuracy"] == 0.5
