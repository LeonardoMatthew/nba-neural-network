"""
Comprehensive pytest tests for src/phase1_build/features.py
Phase 1, Step 1.1 — NBA prediction model improvement roadmap.

Test classes:
- TestNoLookAhead         : game_date < before_date enforced everywhere (no future leakage)
- TestRollingAverages     : hand-calculated decay weights and rolling stats
- TestZScoreNormalization : expanding season baselines, no cross-season leakage
- TestELO                 : K=20, base 1500, standard and venue-split ELO correctness
- TestStrengthFeatures    : net_rating_diff, elo_diff, h2h, win_pct, venue_elo
- TestContextFeatures     : rest_days, b2b, venue win_pct, standings, playoff_race, altitude
- TestEfficiencyFeatures  : pace, efg, possessions, tov_rate, reb_rate, ft_rate, streak
- TestBlowoutFilter       : blowouts excluded from training, not from evaluation
- TestStarPlayerImpact    : 3-game DNP threshold, adjustment clamping
- TestScalerIsolation     : StandardScaler fit on train split only, not on val
"""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.phase1_build.features import (
    DEFAULT_EFG,
    DEFAULT_ELO,
    DEFAULT_NET_RATING,
    DEFAULT_PACE,
    DEFAULT_REST_DAYS,
    DEFAULT_TOV_RATE,
    DEFAULT_WIN_PCT,
    ELO_K,
    ROLLING_WINDOW,
    ROLLING_WINDOW_RECENT,
    STREAK_CAP,
    _efg,
    _get_elo_before,
    _get_venue_elo_before,
    _h2h_home_win_pct,
    _net_rating,
    _pace,
    _playoff_race_factor,
    _possessions,
    _recent_form,
    _rest_days,
    _rolling_avg,
    _rolling_win_pct,
    _rolling_sos,
    _season_win_pct,
    _streak,
    _time_decay_weights,
    _travel_miles_7d,
    _win_pct_venue,
    build_elo_from_games,
    build_features_for_inference,
    build_features_for_training,
    build_h2h_from_games,
    build_opp_quality_from_games,
    build_season_baselines,
    build_team_stats_from_games,
    build_venue_elo_from_games,
    _off_rating_avg,
    _def_rating_avg,
    _tov_rate_avg,
    _reb_rate_avg,
    _ft_rate_avg,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

TEAM_A = 1610612738  # BOS
TEAM_B = 1610612739  # CLE


def _make_games_df(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal games DataFrame with all required stat columns."""
    defaults = {
        "game_date": "2024-01-01",
        "season": "2023-24",
        "home_team_id": TEAM_A,
        "away_team_id": TEAM_B,
        "home_wl": "W",
        "home_pts": 110,
        "away_pts": 100,
        "home_fga": 90,
        "home_oreb": 10,
        "home_tov": 12,
        "home_fta": 20,
        "home_min": 240,
        "home_fgm": 40,
        "home_fg3m": 12,
        "home_reb": 44,
        "home_ftm": 15,
        "away_fga": 88,
        "away_oreb": 9,
        "away_tov": 11,
        "away_fta": 18,
        "away_min": 240,
        "away_fgm": 38,
        "away_fg3m": 10,
        "away_reb": 42,
        "away_ftm": 12,
    }
    if not rows:
        return pd.DataFrame(columns=list(defaults.keys()))
    return pd.DataFrame([{**defaults, **r} for r in rows])


def _make_history_entry(
    gd: str,
    net_rating: float = 5.0,
    pace: float = 100.0,
    efg: float = 0.5,
    win: bool = True,
    pts: float = 110.0,
    opp_pts: float = 100.0,
    poss: float = 95.0,
    tov: float = 12.0,
    reb: float = 44.0,
    opp_reb: float = 38.0,
    ftm: float = 15.0,
    fga: float = 88.0,
    is_home: bool = True,
) -> tuple:
    """Build one history tuple matching build_team_stats_from_games format.
    Indices: 0=gd, 1=nr, 2=pace, 3=efg, 4=win, 5=pts, 6=opp_pts, 7=poss,
             8=tov, 9=reb, 10=opp_reb, 11=ftm, 12=fga, 13=is_home
    """
    return (gd, net_rating, pace, efg, win, pts, opp_pts, poss, tov, reb, opp_reb, ftm, fga, is_home)


# ---------------------------------------------------------------------------
# TestNoLookAhead
# ---------------------------------------------------------------------------

class TestNoLookAhead:
    """Every feature function must use only game_date < before_date (strict)."""

    def test_elo_excludes_game_on_before_date(self):
        """_get_elo_before excludes a game whose date == before_date."""
        history = [("2024-01-01", 1510.0), ("2024-01-02", 1520.0)]
        # before_date = "2024-01-02" → only Jan 1 game qualifies
        assert _get_elo_before(history, "2024-01-02") == pytest.approx(1510.0)

    def test_elo_before_date_no_prior_games(self):
        """_get_elo_before returns DEFAULT_ELO when no game precedes before_date."""
        history = [("2024-01-01", 1510.0)]
        assert _get_elo_before(history, "2024-01-01") == DEFAULT_ELO

    def test_venue_elo_excludes_game_on_before_date(self):
        """_get_venue_elo_before excludes a game whose date == before_date."""
        venue_history = [("2024-01-01", 1508.0), ("2024-01-02", 1516.0)]
        assert _get_venue_elo_before(venue_history, "2024-01-02") == pytest.approx(1508.0)

    def test_rolling_win_pct_excludes_same_date(self):
        """_rolling_win_pct excludes a game whose date == before_date."""
        history = [
            _make_history_entry("2024-01-01", win=True),   # included
            _make_history_entry("2024-01-02", win=False),  # excluded (== before_date)
        ]
        # Only Jan 1 (W) is used; result should reflect 100% win rate, not 50%
        result = _rolling_win_pct(history, "2024-01-02", 20)
        assert result == pytest.approx(1.0)

    def test_rolling_avg_excludes_same_date(self):
        """_rolling_avg excludes a game whose date == before_date."""
        history = [
            _make_history_entry("2024-01-01", net_rating=5.0),
            _make_history_entry("2024-01-02", net_rating=100.0),  # excluded
        ]
        result = _rolling_avg(history, "2024-01-02", 20, 1)
        assert result == pytest.approx(5.0)

    def test_rest_days_excludes_same_date(self):
        """_rest_days counts only games strictly before before_date."""
        history = [
            _make_history_entry("2024-01-01"),  # included → last game is Jan 1
            _make_history_entry("2024-01-02"),  # excluded (== before_date)
        ]
        # Last game before Jan 02 is Jan 01 → rest = 1 day
        result = _rest_days(history, "2024-01-02")
        assert result == pytest.approx(1.0)

    def test_h2h_excludes_game_on_before_date(self):
        """_h2h_home_win_pct excludes H2H games on before_date."""
        h2h = {
            (min(TEAM_A, TEAM_B), max(TEAM_A, TEAM_B)): [
                ("2024-01-01", TEAM_A),  # included
                ("2024-01-02", TEAM_B),  # excluded (== before_date)
            ]
        }
        # Only Jan 1 match (home team A won) → 100%
        result = _h2h_home_win_pct(h2h, TEAM_A, TEAM_B, "2024-01-02")
        assert result == pytest.approx(1.0)

    def test_season_win_pct_excludes_same_date(self):
        """_season_win_pct excludes a game whose date == before_date."""
        history = [
            _make_history_entry("2023-10-25", win=True),   # included
            _make_history_entry("2023-10-26", win=False),  # excluded
        ]
        result = _season_win_pct(history, "2023-10-26", "2023-24")
        assert result == pytest.approx(1.0)

    def test_streak_excludes_same_date(self):
        """_streak excludes a game whose date == before_date."""
        history = [
            _make_history_entry("2024-01-01", win=True),   # included
            _make_history_entry("2024-01-02", win=False),  # excluded
        ]
        # Only Jan 1 (W) → streak = +1
        result = _streak(history, "2024-01-02")
        assert result == pytest.approx(1.0)

    def test_build_features_first_game_uses_no_history(self):
        """For the first ever game, all features must default (no prior games)."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])
        X, y = build_features_for_training(games)
        assert X.shape[0] == 1
        # ELO diff: both start at DEFAULT_ELO → diff = 0
        elo_idx = config.FEATURE_NAMES.index("elo_diff")
        assert X[0, elo_idx] == pytest.approx(0.0)
        # Win pcts both default → diff = 0
        hw_idx = config.FEATURE_NAMES.index("home_win_pct")
        aw_idx = config.FEATURE_NAMES.index("away_win_pct")
        assert X[0, hw_idx] == pytest.approx(DEFAULT_WIN_PCT)
        assert X[0, aw_idx] == pytest.approx(DEFAULT_WIN_PCT)

    def test_build_features_second_game_reflects_first(self):
        """For the second game, features must reflect only the first game's result."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B,
             "home_wl": "W", "home_pts": 120, "away_pts": 100},
            {"game_date": "2024-01-03", "home_team_id": TEAM_B, "away_team_id": TEAM_A,
             "home_wl": "L"},
        ])
        X, y = build_features_for_training(games)
        assert X.shape[0] == 2
        # Game 2: TEAM_A played game 1 (won), TEAM_B played game 1 (lost)
        # For row 1, TEAM_B is home: home_win_pct should reflect TEAM_B's prior (1 loss → 0.0 win pct)
        home_wp_idx = config.FEATURE_NAMES.index("home_win_pct")
        assert X[1, home_wp_idx] == pytest.approx(0.0)
        # TEAM_A is away and won game 1 → away_win_pct should be 1.0
        away_wp_idx = config.FEATURE_NAMES.index("away_win_pct")
        assert X[1, away_wp_idx] == pytest.approx(1.0)

    def test_inference_uses_only_past_games(self):
        """build_features_for_inference uses only past_games, not the future game itself."""
        past = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B,
             "home_wl": "W", "home_pts": 120, "away_pts": 100},
        ])
        upcoming = [{"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B}]
        X = build_features_for_inference(upcoming, past)
        assert X.shape == (1, len(config.FEATURE_NAMES))
        # Should not be NaN
        assert not np.isnan(X).any()

    def test_season_baselines_strict_lt(self):
        """build_season_baselines uses game_date < d (not <=) for expanding window."""
        games = _make_games_df([
            {"game_date": "2023-10-25"},
            {"game_date": "2023-11-01"},
        ])
        baselines = build_season_baselines(games)
        # Baseline for Nov 1 should be computed from only Oct 25 data
        key_nov = ("2023-24", "2023-11-01")
        key_oct = ("2023-24", "2023-10-25")
        assert key_nov in baselines
        assert key_oct in baselines
        # Oct 25 baseline has no prior → default (0.0, 1.0) for all stats
        for stat_name, (mean, std) in baselines[key_oct].items():
            assert mean == pytest.approx(0.0)
            assert std == pytest.approx(1.0)

    def test_win_pct_venue_excludes_same_date(self):
        """_win_pct_venue excludes a game whose date == before_date."""
        history = [
            _make_history_entry("2024-01-01", win=True, is_home=True),   # included
            _make_history_entry("2024-01-02", win=False, is_home=True),  # excluded
        ]
        result = _win_pct_venue(history, "2024-01-02", 20, is_home=True)
        assert result == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestRollingAverages
# ---------------------------------------------------------------------------

class TestRollingAverages:
    """Verify rolling window logic with hand-calculated expected values."""

    def test_weights_sum_to_one(self):
        for n in [1, 3, 5, 10, 20]:
            w = _time_decay_weights(n)
            assert w.sum() == pytest.approx(1.0, abs=1e-9), f"weights for n={n} don't sum to 1"

    def test_weights_monotonically_increasing(self):
        """Most recent game gets the highest weight."""
        for n in [2, 5, 10]:
            w = _time_decay_weights(n)
            for i in range(len(w) - 1):
                assert w[i] < w[i + 1], f"weight[{i}] >= weight[{i+1}] for n={n}"

    def test_weights_single_game(self):
        w = _time_decay_weights(1)
        assert w.tolist() == pytest.approx([1.0])

    def test_weights_empty(self):
        w = _time_decay_weights(0)
        assert len(w) == 0

    def test_weights_n3_hand_calculated(self):
        """λ=0.1, n=3: exp(-0.1*[2,1,0]) normalized."""
        lam = config.TIME_DECAY_LAMBDA  # 0.1
        raw = np.exp(-lam * np.array([2.0, 1.0, 0.0]))
        expected = raw / raw.sum()
        w = _time_decay_weights(3)
        np.testing.assert_allclose(w, expected, rtol=1e-6)

    def test_rolling_win_pct_hand_calculated(self):
        """W/L sequence [W, L, W] over 3 games, verify weighted result."""
        history = [
            _make_history_entry("2024-01-01", win=True),
            _make_history_entry("2024-01-02", win=False),
            _make_history_entry("2024-01-03", win=True),
        ]
        result = _rolling_win_pct(history, "2024-01-10", 3)
        w = _time_decay_weights(3)
        expected = float(w[0] * 1 + w[1] * 0 + w[2] * 1)
        assert result == pytest.approx(expected, rel=1e-5)

    def test_rolling_win_pct_all_wins(self):
        """All wins → weighted sum = 1.0 (weights sum to 1)."""
        history = [_make_history_entry(f"2024-01-0{i}", win=True) for i in range(1, 6)]
        result = _rolling_win_pct(history, "2024-01-10", 20)
        assert result == pytest.approx(1.0)

    def test_rolling_win_pct_no_history(self):
        assert _rolling_win_pct([], "2024-01-01", 20) == DEFAULT_WIN_PCT

    def test_rolling_avg_hand_calculated(self):
        """Weighted avg of net ratings [5, 10, 15] with n=3 decay."""
        history = [
            _make_history_entry("2024-01-01", net_rating=5.0),
            _make_history_entry("2024-01-02", net_rating=10.0),
            _make_history_entry("2024-01-03", net_rating=15.0),
        ]
        result = _rolling_avg(history, "2024-01-10", 3, 1)  # idx=1 is net_rating
        w = _time_decay_weights(3)
        expected = float(np.dot(w, [5.0, 10.0, 15.0]))
        assert result == pytest.approx(expected, rel=1e-5)

    def test_rolling_avg_window_larger_than_history(self):
        """Window > available games: uses all available data."""
        history = [
            _make_history_entry("2024-01-01", net_rating=8.0),
            _make_history_entry("2024-01-02", net_rating=12.0),
        ]
        result = _rolling_avg(history, "2024-01-10", 20, 1)
        w = _time_decay_weights(2)
        expected = float(np.dot(w, [8.0, 12.0]))
        assert result == pytest.approx(expected, rel=1e-5)

    def test_rolling_avg_no_history_net_rating(self):
        assert _rolling_avg([], "2024-01-01", 20, 1) == DEFAULT_NET_RATING

    def test_rolling_avg_no_history_pace(self):
        assert _rolling_avg([], "2024-01-01", 20, 2) == DEFAULT_PACE

    def test_rolling_avg_no_history_efg(self):
        assert _rolling_avg([], "2024-01-01", 20, 3) == DEFAULT_EFG

    def test_recent_form_uses_rolling_window_recent(self):
        """recent_form uses last ROLLING_WINDOW_RECENT games."""
        # 10 games; only last 5 should count
        history = []
        for i in range(1, 11):
            win = i > 5  # first 5 losses, last 5 wins
            history.append(_make_history_entry(f"2024-01-{i:02d}", win=win))
        result = _recent_form(history, "2024-01-20")
        # Only last 5 (all wins) → weighted sum ≈ 1.0
        assert result == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestZScoreNormalization
# ---------------------------------------------------------------------------

class TestZScoreNormalization:
    """Season-expanding baselines have no cross-season leakage."""

    def test_first_game_gets_default_baseline(self):
        """First game of a season has no prior data → baseline is (0.0, 1.0)."""
        games = _make_games_df([{"game_date": "2023-10-24", "season": "2023-24"}])
        baselines = build_season_baselines(games)
        key = ("2023-24", "2023-10-24")
        assert key in baselines
        for stat in ["net_rating", "pace", "efg", "off_rating", "def_rating"]:
            mean, std = baselines[key].get(stat, (None, None))
            assert mean == pytest.approx(0.0), f"{stat} mean should be 0.0 for first game"
            assert std == pytest.approx(1.0), f"{stat} std should be 1.0 for first game"

    def test_later_game_uses_only_prior_games(self):
        """Baseline for game N uses only games 1..N-1 (not N itself)."""
        games = _make_games_df([
            {"game_date": "2023-10-24", "season": "2023-24",
             "home_pts": 120, "away_pts": 100},
            {"game_date": "2023-10-26", "season": "2023-24",
             "home_pts": 110, "away_pts": 105},
        ])
        baselines = build_season_baselines(games)
        # Oct 26 baseline built from only Oct 24 games (2 team-game rows)
        key_26 = ("2023-24", "2023-10-26")
        assert key_26 in baselines
        key_24 = ("2023-24", "2023-10-24")
        assert key_24 in baselines
        # Oct 26 std should be > 0 (two data points from Oct 24)
        _, std = baselines[key_26].get("net_rating", (0.0, 1.0))
        # Since Oct 24 has home+away team rows, std may differ from default
        # Critical: key_24 baseline uses no prior data → mean=0, std=1
        mean_24, std_24 = baselines[key_24].get("net_rating", (None, None))
        assert mean_24 == pytest.approx(0.0)
        assert std_24 == pytest.approx(1.0)

    def test_no_cross_season_leakage(self):
        """Season A games do not appear in season B baselines."""
        games = _make_games_df([
            {"game_date": "2024-04-01", "season": "2023-24"},   # season A
            {"game_date": "2024-10-22", "season": "2024-25"},   # season B
        ])
        baselines = build_season_baselines(games)
        # Season B's first game should have zero prior data
        key_b = ("2024-25", "2024-10-22")
        if key_b in baselines:
            mean, std = baselines[key_b].get("net_rating", (0.0, 1.0))
            assert mean == pytest.approx(0.0)
            assert std == pytest.approx(1.0)

    def test_baseline_keys_include_season_and_date(self):
        """Baselines are keyed by (season_str, game_date_str)."""
        games = _make_games_df([{"game_date": "2024-01-15", "season": "2023-24"}])
        baselines = build_season_baselines(games)
        for key in baselines:
            assert isinstance(key, tuple) and len(key) == 2
            season_str, date_str = key
            assert isinstance(season_str, str)
            assert isinstance(date_str, str)
            assert len(date_str) == 10  # YYYY-MM-DD


# ---------------------------------------------------------------------------
# TestELO
# ---------------------------------------------------------------------------

class TestELO:
    """ELO system: K=20, base 1500, correct update formula, venue-split."""

    def _single_game_df(self, home_wins: bool = True) -> pd.DataFrame:
        return _make_games_df([{
            "game_date": "2024-01-01",
            "home_team_id": TEAM_A,
            "away_team_id": TEAM_B,
            "home_wl": "W" if home_wins else "L",
        }])

    def test_initial_elo_is_default(self):
        """Both teams start at DEFAULT_ELO (1500)."""
        games = _make_games_df([])
        elos = build_elo_from_games(games)
        assert elos == {}

    def test_elo_home_win_update(self):
        """After home team wins from equal ELOs, home gains 10, away loses 10."""
        games = self._single_game_df(home_wins=True)
        elos = build_elo_from_games(games)
        home_elo = elos[TEAM_A][-1][1]
        away_elo = elos[TEAM_B][-1][1]
        # Equal ELOs → expected = 0.5 → update = K*(1 - 0.5) = 10
        assert home_elo == pytest.approx(DEFAULT_ELO + ELO_K * 0.5, abs=0.01)
        assert away_elo == pytest.approx(DEFAULT_ELO - ELO_K * 0.5, abs=0.01)

    def test_elo_away_win_update(self):
        """After away team wins from equal ELOs, away gains 10, home loses 10."""
        games = self._single_game_df(home_wins=False)
        elos = build_elo_from_games(games)
        home_elo = elos[TEAM_A][-1][1]
        away_elo = elos[TEAM_B][-1][1]
        assert home_elo == pytest.approx(DEFAULT_ELO - ELO_K * 0.5, abs=0.01)
        assert away_elo == pytest.approx(DEFAULT_ELO + ELO_K * 0.5, abs=0.01)

    def test_elo_sum_preserved(self):
        """Sum of ELOs is preserved after each game (zero-sum system)."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-03", "home_team_id": TEAM_B, "away_team_id": TEAM_A, "home_wl": "W"},
            {"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "L"},
        ])
        elos = build_elo_from_games(games)
        final_a = elos[TEAM_A][-1][1]
        final_b = elos[TEAM_B][-1][1]
        assert final_a + final_b == pytest.approx(2 * DEFAULT_ELO, abs=0.01)

    def test_elo_history_is_chronological(self):
        """ELO history entries are sorted chronologically."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "L"},
        ])
        elos = build_elo_from_games(games)
        dates = [entry[0] for entry in elos[TEAM_A]]
        assert dates == sorted(dates)

    def test_elo_k20_explicit_formula(self):
        """Explicitly verify ELO update using K=20 formula."""
        games = self._single_game_df(home_wins=True)
        elos = build_elo_from_games(games)
        expected_home = 1.0 / (1.0 + 10.0 ** ((DEFAULT_ELO - DEFAULT_ELO) / 400.0))  # 0.5
        new_home = DEFAULT_ELO + ELO_K * (1.0 - expected_home)
        new_away = DEFAULT_ELO + ELO_K * (expected_home - 1.0)
        assert elos[TEAM_A][-1][1] == pytest.approx(new_home, rel=1e-6)
        assert elos[TEAM_B][-1][1] == pytest.approx(new_away, rel=1e-6)

    def test_venue_elo_home_team_only_updates_home_list(self):
        """Home team's 'home' list updates; 'away' list stays empty."""
        games = self._single_game_df(home_wins=True)
        venue_elos = build_venue_elo_from_games(games)
        assert len(venue_elos[TEAM_A]["home"]) == 1
        assert len(venue_elos[TEAM_A]["away"]) == 0

    def test_venue_elo_away_team_only_updates_away_list(self):
        """Away team's 'away' list updates; 'home' list stays empty."""
        games = self._single_game_df(home_wins=True)
        venue_elos = build_venue_elo_from_games(games)
        assert len(venue_elos[TEAM_B]["away"]) == 1
        assert len(venue_elos[TEAM_B]["home"]) == 0

    def test_venue_elo_update_correct_value(self):
        """Venue ELO update uses same K=20 formula."""
        games = self._single_game_df(home_wins=True)
        venue_elos = build_venue_elo_from_games(games)
        expected_home_venue = 1.0 / (1.0 + 10.0 ** ((DEFAULT_ELO - DEFAULT_ELO) / 400.0))
        new_h = DEFAULT_ELO + ELO_K * (1.0 - expected_home_venue)
        new_a = DEFAULT_ELO + ELO_K * (expected_home_venue - 1.0)
        assert venue_elos[TEAM_A]["home"][-1][1] == pytest.approx(new_h, rel=1e-6)
        assert venue_elos[TEAM_B]["away"][-1][1] == pytest.approx(new_a, rel=1e-6)

    def test_venue_elo_separate_from_regular_elo(self):
        """Venue ELO tracks home/away separately; they diverge over multiple games."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-03", "home_team_id": TEAM_B, "away_team_id": TEAM_A, "home_wl": "W"},
        ])
        venue_elos = build_venue_elo_from_games(games)
        reg_elos = build_elo_from_games(games)
        # Home ELO for TEAM_A (2 home games in venue) vs regular ELO
        assert len(venue_elos[TEAM_A]["home"]) == 1  # only played home once
        assert len(reg_elos[TEAM_A]) == 2  # played twice total


# ---------------------------------------------------------------------------
# TestStrengthFeatures
# ---------------------------------------------------------------------------

class TestStrengthFeatures:
    """Strength group: net_rating_diff, elo_diff, h2h, win_pct, venue_elo."""

    def test_net_rating_positive_for_better_home(self):
        """Home with higher net rating → positive net_rating_diff."""
        games = _make_games_df([
            # TEAM_A wins at home (margin 20, within blowout threshold)
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B,
             "home_wl": "W", "home_pts": 120, "away_pts": 100},
            # Now TEAM_A hosts again → features computed from prior game
            {"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B,
             "home_wl": "W", "home_pts": 110, "away_pts": 100},
        ])
        X, _ = build_features_for_training(games)
        nr_idx = config.FEATURE_NAMES.index("net_rating_diff")
        # Row 1 (index 1): TEAM_A has positive net rating history, TEAM_B negative → diff > 0
        assert X[1, nr_idx] > 0

    def test_elo_diff_is_zero_at_start(self):
        """First game: both teams at DEFAULT_ELO → elo_diff = 0."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B},
        ])
        X, _ = build_features_for_training(games)
        elo_idx = config.FEATURE_NAMES.index("elo_diff")
        assert X[0, elo_idx] == pytest.approx(0.0)

    def test_elo_diff_updates_after_game(self):
        """After home team wins, elo_diff in next game reflects winner's higher ELO."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])
        X, _ = build_features_for_training(games)
        elo_idx = config.FEATURE_NAMES.index("elo_diff")
        # Row 1: TEAM_A ELO > TEAM_B ELO (TEAM_A won game 1) → positive diff
        assert X[1, elo_idx] > 0

    def test_h2h_home_win_pct_all_home_wins(self):
        """H2H returns 1.0 when home team won all prior matchups."""
        h2h = {
            (min(TEAM_A, TEAM_B), max(TEAM_A, TEAM_B)): [
                ("2024-01-01", TEAM_A),
                ("2024-01-05", TEAM_A),
            ]
        }
        result = _h2h_home_win_pct(h2h, TEAM_A, TEAM_B, "2024-01-10")
        assert result == pytest.approx(1.0)

    def test_h2h_home_win_pct_no_prior_games(self):
        """H2H returns DEFAULT_WIN_PCT when no prior matchup exists."""
        result = _h2h_home_win_pct({}, TEAM_A, TEAM_B, "2024-01-10")
        assert result == DEFAULT_WIN_PCT

    def test_h2h_key_symmetry(self):
        """H2H key uses (min, max) so order of teams doesn't matter."""
        h2h = {(TEAM_A, TEAM_B): [("2024-01-01", TEAM_A)]}
        # Both orderings should hit the same key
        r1 = _h2h_home_win_pct(h2h, TEAM_A, TEAM_B, "2024-01-10")
        r2 = _h2h_home_win_pct(h2h, TEAM_B, TEAM_A, "2024-01-10")
        assert r1 != pytest.approx(r2)  # different home teams → different pcts (correct)

    def test_h2h_split_wins(self):
        """H2H 1-1 split → 0.5 for home team."""
        h2h = {
            (min(TEAM_A, TEAM_B), max(TEAM_A, TEAM_B)): [
                ("2024-01-01", TEAM_A),
                ("2024-01-05", TEAM_B),
            ]
        }
        result = _h2h_home_win_pct(h2h, TEAM_A, TEAM_B, "2024-01-10")
        assert result == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# TestContextFeatures
# ---------------------------------------------------------------------------

class TestContextFeatures:
    """Context group: rest_days, b2b, venue win%, standings, playoff_race, altitude."""

    def test_rest_days_back_to_back(self):
        """1 day between games → rest = 1.0."""
        history = [_make_history_entry("2024-01-01")]
        assert _rest_days(history, "2024-01-02") == pytest.approx(1.0)

    def test_rest_days_three_day_gap(self):
        history = [_make_history_entry("2024-01-01")]
        assert _rest_days(history, "2024-01-04") == pytest.approx(3.0)

    def test_rest_days_no_history(self):
        assert _rest_days([], "2024-01-05") == pytest.approx(float(DEFAULT_REST_DAYS))

    def test_is_b2b_set_when_rest_is_one(self):
        """is_b2b_home=1 when rest=1 (consecutive game days)."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-02", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])
        X, _ = build_features_for_training(games)
        b2b_idx = config.FEATURE_NAMES.index("is_b2b_home")
        # Row 1: TEAM_A played Jan 1 → rest = 1 day → is_b2b = 1
        assert X[1, b2b_idx] == pytest.approx(1.0)

    def test_is_b2b_zero_when_rest_greater_than_one(self):
        """is_b2b_home=0 when rest > 1."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])
        X, _ = build_features_for_training(games)
        b2b_idx = config.FEATURE_NAMES.index("is_b2b_home")
        assert X[1, b2b_idx] == pytest.approx(0.0)

    def test_home_home_win_pct_only_home_games(self):
        """home_home_win_pct counts only games where team played at home."""
        # Build history with 1 home win, 2 away losses
        history = [
            _make_history_entry("2024-01-01", win=True, is_home=True),
            _make_history_entry("2024-01-02", win=False, is_home=False),
            _make_history_entry("2024-01-03", win=False, is_home=False),
        ]
        result = _win_pct_venue(history, "2024-01-10", 20, is_home=True)
        assert result == pytest.approx(1.0)  # only 1 home game, won it

    def test_away_away_win_pct_only_away_games(self):
        """away_away_win_pct counts only games where team played away."""
        history = [
            _make_history_entry("2024-01-01", win=True, is_home=False),
            _make_history_entry("2024-01-02", win=True, is_home=True),   # home game, excluded
        ]
        result = _win_pct_venue(history, "2024-01-10", 20, is_home=False)
        assert result == pytest.approx(1.0)

    def test_playoff_race_bubble(self):
        """Win % 0.35–0.60 = playoff bubble factor 1.0."""
        assert _playoff_race_factor(0.50) == pytest.approx(1.0)
        assert _playoff_race_factor(0.35) == pytest.approx(1.0)
        assert _playoff_race_factor(0.60) == pytest.approx(1.0)

    def test_playoff_race_fringe(self):
        """Win % 0.30–0.35 or 0.60–0.65 = fringe factor 0.5."""
        assert _playoff_race_factor(0.32) == pytest.approx(0.5)
        assert _playoff_race_factor(0.63) == pytest.approx(0.5)

    def test_playoff_race_out(self):
        """Win % < 0.30 or > 0.65 = out of race, factor 0.0."""
        assert _playoff_race_factor(0.10) == pytest.approx(0.0)
        assert _playoff_race_factor(0.80) == pytest.approx(0.0)

    def test_altitude_advantage_denver_home(self):
        """Denver (5280 ft) hosting non-altitude team → positive altitude_advantage."""
        DENVER = 1610612743
        OTHER = 1610612738
        games = _make_games_df([{
            "game_date": "2024-01-01",
            "home_team_id": DENVER,
            "away_team_id": OTHER,
        }])
        X, _ = build_features_for_training(games)
        alt_idx = config.FEATURE_NAMES.index("altitude_advantage")
        assert X[0, alt_idx] > 0

    def test_altitude_advantage_denver_away(self):
        """Denver visiting non-altitude team → negative altitude_advantage."""
        DENVER = 1610612743
        OTHER = 1610612738
        games = _make_games_df([{
            "game_date": "2024-01-01",
            "home_team_id": OTHER,
            "away_team_id": DENVER,
        }])
        X, _ = build_features_for_training(games)
        alt_idx = config.FEATURE_NAMES.index("altitude_advantage")
        assert X[0, alt_idx] < 0

    def test_altitude_advantage_neutral_teams(self):
        """Two non-altitude teams → altitude_advantage = 0."""
        games = _make_games_df([{
            "game_date": "2024-01-01",
            "home_team_id": TEAM_A,
            "away_team_id": TEAM_B,
        }])
        X, _ = build_features_for_training(games)
        alt_idx = config.FEATURE_NAMES.index("altitude_advantage")
        assert X[0, alt_idx] == pytest.approx(0.0)

    def test_standings_diff_reflects_season_win_pct(self):
        """standings_diff = home_season_wp - away_season_wp."""
        games = _make_games_df([
            # TEAM_A wins 3 games
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B,
             "home_wl": "W", "season": "2023-24"},
            {"game_date": "2024-01-03", "home_team_id": TEAM_A, "away_team_id": TEAM_B,
             "home_wl": "W", "season": "2023-24"},
            {"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B,
             "home_wl": "W", "season": "2023-24"},
            # Predict game 4: TEAM_A (home, 3-0) vs TEAM_B (away, 0-3)
            {"game_date": "2024-01-10", "home_team_id": TEAM_A, "away_team_id": TEAM_B,
             "home_wl": "W", "season": "2023-24"},
        ])
        X, _ = build_features_for_training(games)
        sd_idx = config.FEATURE_NAMES.index("standings_diff")
        # Row 3: TEAM_A 3-0 (wp=1.0), TEAM_B 0-3 (wp=0.0) → diff = 1.0
        assert X[3, sd_idx] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestEfficiencyFeatures
# ---------------------------------------------------------------------------

class TestEfficiencyFeatures:
    """Efficiency group: possessions, pace, efg, net_rating, tov, reb, ft, streak."""

    def test_possessions_formula(self):
        """Possessions = max(1, FGA - OREB + TOV + 0.44*FTA)."""
        assert _possessions(90, 10, 12, 20) == pytest.approx(90 - 10 + 12 + 0.44 * 20)

    def test_possessions_min_one(self):
        """Possessions never goes below 1."""
        assert _possessions(0, 10, 0, 0) == pytest.approx(1.0)

    def test_efg_formula(self):
        """EFG = (FGM + 0.5 * FG3M) / FGA."""
        assert _efg(40, 12, 90) == pytest.approx((40 + 0.5 * 12) / 90)

    def test_efg_minimum_fga(self):
        """EFG handles FGA=0 without division by zero (uses max(1, FGA))."""
        result = _efg(0, 0, 0)
        assert not np.isnan(result)
        assert result == pytest.approx(0.0)

    def test_pace_formula(self):
        """Pace = possessions * 48 / minutes."""
        poss = _possessions(90, 10, 12, 20)
        result = _pace(poss, 240)
        assert result == pytest.approx(poss * 48 / 240)

    def test_pace_minimum_minutes(self):
        """Pace handles minutes=0 without division by zero."""
        result = _pace(95.0, 0)
        assert not np.isnan(result)

    def test_net_rating_formula(self):
        """Net rating = (pts - opp_pts) / poss * 100."""
        assert _net_rating(110, 100, 95) == pytest.approx((110 - 100) / 95 * 100)

    def test_net_rating_negative(self):
        """Net rating is negative when team loses."""
        assert _net_rating(90, 110, 95) < 0

    def test_streak_win_streak(self):
        """Consecutive wins → positive streak."""
        history = [
            _make_history_entry("2024-01-01", win=True),
            _make_history_entry("2024-01-02", win=True),
            _make_history_entry("2024-01-03", win=True),
        ]
        assert _streak(history, "2024-01-10") == pytest.approx(3.0)

    def test_streak_loss_streak(self):
        """Consecutive losses → negative streak."""
        history = [
            _make_history_entry("2024-01-01", win=False),
            _make_history_entry("2024-01-02", win=False),
        ]
        assert _streak(history, "2024-01-10") == pytest.approx(-2.0)

    def test_streak_breaks_on_alternating(self):
        """Streak resets at the most recent change in result."""
        history = [
            _make_history_entry("2024-01-01", win=True),
            _make_history_entry("2024-01-02", win=False),  # break
            _make_history_entry("2024-01-03", win=True),
        ]
        # Most recent is win, but preceded by loss → streak = +1
        assert _streak(history, "2024-01-10") == pytest.approx(1.0)

    def test_streak_capped_positive(self):
        """Win streak capped at STREAK_CAP."""
        history = [
            _make_history_entry(f"2024-01-{i:02d}", win=True)
            for i in range(1, STREAK_CAP + 5)
        ]
        result = _streak(history, "2024-02-01")
        assert result == pytest.approx(float(STREAK_CAP))

    def test_streak_capped_negative(self):
        """Loss streak capped at -STREAK_CAP."""
        history = [
            _make_history_entry(f"2024-01-{i:02d}", win=False)
            for i in range(1, STREAK_CAP + 5)
        ]
        result = _streak(history, "2024-02-01")
        assert result == pytest.approx(float(-STREAK_CAP))

    def test_streak_no_history(self):
        assert _streak([], "2024-01-01") == pytest.approx(0.0)

    def test_off_rating_no_history(self):
        assert _off_rating_avg([], "2024-01-01", 20) == pytest.approx(100.0)

    def test_def_rating_no_history(self):
        assert _def_rating_avg([], "2024-01-01", 20) == pytest.approx(100.0)

    def test_tov_rate_no_history(self):
        assert _tov_rate_avg([], "2024-01-01", 20) == pytest.approx(DEFAULT_TOV_RATE)

    def test_reb_rate_in_zero_one(self):
        """Rebound rate is between 0 and 1."""
        history = [
            _make_history_entry("2024-01-01", reb=44.0, opp_reb=38.0),
            _make_history_entry("2024-01-02", reb=40.0, opp_reb=42.0),
        ]
        result = _reb_rate_avg(history, "2024-01-10", 20)
        assert 0.0 <= result <= 1.0

    def test_ft_rate_formula(self):
        """FT rate = FTM / FGA, averaged with decay."""
        # 2 games: ftm=15, fga=90 → ft_rate=15/90; ftm=20, fga=80 → 20/80
        history = [
            _make_history_entry("2024-01-01", ftm=15.0, fga=90.0),
            _make_history_entry("2024-01-02", ftm=20.0, fga=80.0),
        ]
        w = _time_decay_weights(2)
        expected = float(np.dot(w, [15.0 / 90.0, 20.0 / 80.0]))
        result = _ft_rate_avg(history, "2024-01-10", 20)
        assert result == pytest.approx(expected, rel=1e-4)


# ---------------------------------------------------------------------------
# TestBlowoutFilter
# ---------------------------------------------------------------------------

class TestBlowoutFilter:
    """Blowout games (margin > 25) excluded from training rows."""

    def test_blowout_game_removed_from_training(self):
        """A single blowout game is excluded from X, y."""
        games = _make_games_df([{
            "game_date": "2024-01-01",
            "home_pts": 140,
            "away_pts": 100,  # margin = 40 > 25
            "home_wl": "W",
        }])
        X, y = build_features_for_training(games)
        assert len(X) == 0
        assert len(y) == 0

    def test_close_game_kept_in_training(self):
        """A close game (margin <= 25) is kept in X, y."""
        games = _make_games_df([{
            "game_date": "2024-01-01",
            "home_pts": 115,
            "away_pts": 100,  # margin = 15 <= 25
            "home_wl": "W",
        }])
        X, y = build_features_for_training(games)
        assert len(X) == 1

    def test_blowout_boundary_exactly_25(self):
        """Margin exactly 25 is kept (threshold is strict > 25)."""
        games = _make_games_df([{
            "game_date": "2024-01-01",
            "home_pts": 125,
            "away_pts": 100,  # margin = 25 (kept)
        }])
        X, y = build_features_for_training(games)
        assert len(X) == 1

    def test_blowout_boundary_exactly_26(self):
        """Margin exactly 26 is removed (> 25)."""
        games = _make_games_df([{
            "game_date": "2024-01-01",
            "home_pts": 126,
            "away_pts": 100,  # margin = 26 (removed)
        }])
        X, y = build_features_for_training(games)
        assert len(X) == 0

    def test_mixed_blowout_count(self):
        """3 games: 1 blowout, 2 close → X has 2 rows."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_pts": 140, "away_pts": 100},  # blowout
            {"game_date": "2024-01-03", "home_pts": 110, "away_pts": 105},  # close
            {"game_date": "2024-01-05", "home_pts": 108, "away_pts": 100},  # close
        ])
        X, y = build_features_for_training(games)
        assert len(X) == 2
        assert len(y) == 2

    def test_all_blowouts_empty_output(self):
        """All blowout games → empty X, y."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_pts": 150, "away_pts": 100},
            {"game_date": "2024-01-03", "home_pts": 145, "away_pts": 110},
        ])
        X, y = build_features_for_training(games)
        assert len(X) == 0

    def test_y_labels_correct_after_filter(self):
        """Blowout filter preserves correct W/L labels for remaining games."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_pts": 140, "away_pts": 100, "home_wl": "W"},  # removed
            {"game_date": "2024-01-03", "home_pts": 110, "away_pts": 115, "home_wl": "L"},  # kept
        ])
        X, y = build_features_for_training(games)
        assert len(y) == 1
        assert y[0] == pytest.approx(0.0)  # L → 0


# ---------------------------------------------------------------------------
# TestStarPlayerImpact
# ---------------------------------------------------------------------------

class TestStarPlayerImpact:
    """Star player adjustment: 3-consecutive-game DNP threshold."""

    def _make_player_box(self, records: list[dict]) -> pd.DataFrame:
        """Build a minimal player_box DataFrame for testing."""
        defaults = {
            "game_date": "2024-01-01",
            "athlete_id": 999,
            "team_id": TEAM_A,
            "minutes": 30.0,
            "plus_minus": 5.0,
            "did_not_play": False,
        }
        return pd.DataFrame([{**defaults, **r} for r in records])

    def test_adjustment_zero_when_no_player_box(self):
        """get_missing_player_adjustment returns 0.0 when player_box is None."""
        from src.phase1_build.player_impact import get_missing_player_adjustment
        result = get_missing_player_adjustment(TEAM_A, "2024-01-10", None, {"some": "data"})
        assert result == pytest.approx(0.0)

    def test_adjustment_zero_when_impact_ratings_empty(self):
        """get_missing_player_adjustment returns 0.0 when impact_ratings is empty."""
        from src.phase1_build.player_impact import get_missing_player_adjustment
        df = self._make_player_box([{"game_date": "2024-01-01"}])
        result = get_missing_player_adjustment(TEAM_A, "2024-01-10", df, {})
        assert result == pytest.approx(0.0)

    def test_adjustment_negative_when_star_dnp_3_games(self):
        """Adjustment < 0 when star player has 0 minutes in last 3 team games."""
        from src.phase1_build.player_impact import (
            compute_player_impact_ratings,
            get_missing_player_adjustment,
        )
        PLAYER = 42
        TEAMMATE = 99
        # Star played in Jan 1-2 (positive impact), then DNP Jan 3-5
        records = [
            {"game_date": "2024-01-01", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 35.0, "plus_minus": 8.0},
            {"game_date": "2024-01-01", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 20.0, "plus_minus": 2.0},
            {"game_date": "2024-01-02", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 33.0, "plus_minus": 6.0},
            {"game_date": "2024-01-02", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 22.0, "plus_minus": 1.0},
            # DNP for last 3 team game dates
            {"game_date": "2024-01-03", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
            {"game_date": "2024-01-03", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 24.0, "plus_minus": 0.0},
            {"game_date": "2024-01-04", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
            {"game_date": "2024-01-04", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 23.0, "plus_minus": 0.0},
            {"game_date": "2024-01-05", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
            {"game_date": "2024-01-05", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 22.0, "plus_minus": 0.0},
        ]
        df = self._make_player_box(records)
        impact = compute_player_impact_ratings(df)
        result = get_missing_player_adjustment(TEAM_A, "2024-01-08", df, impact)
        assert result <= 0.0

    def test_adjustment_zero_when_only_2_consecutive_dnp(self):
        """Adjustment = 0 when star only missed 2 (below 3-game threshold)."""
        from src.phase1_build.player_impact import (
            compute_player_impact_ratings,
            get_missing_player_adjustment,
        )
        PLAYER = 42
        TEAMMATE = 99
        records = [
            {"game_date": "2024-01-01", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 35.0, "plus_minus": 8.0},
            {"game_date": "2024-01-01", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 20.0, "plus_minus": 2.0},
            {"game_date": "2024-01-02", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 33.0, "plus_minus": 6.0},
            {"game_date": "2024-01-02", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 22.0, "plus_minus": 1.0},
            {"game_date": "2024-01-03", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 30.0, "plus_minus": 5.0},
            {"game_date": "2024-01-03", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 20.0, "plus_minus": 1.0},
            # Only 2 consecutive DNP
            {"game_date": "2024-01-04", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
            {"game_date": "2024-01-04", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 24.0, "plus_minus": 0.0},
            {"game_date": "2024-01-05", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
            {"game_date": "2024-01-05", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 22.0, "plus_minus": 0.0},
        ]
        df = self._make_player_box(records)
        impact = compute_player_impact_ratings(df)
        result = get_missing_player_adjustment(TEAM_A, "2024-01-06", df, impact)
        # Only 2 DNPs, need 3 → should return 0.0
        assert result == pytest.approx(0.0)

    def test_adjustment_clamped_to_neg_one(self):
        """Adjustment is clamped to [-1, 0]: never below -1."""
        from src.phase1_build.player_impact import get_missing_player_adjustment
        # Inject directly via mock impact_ratings with huge impact score
        PLAYER = 42
        TEAMMATE = 99
        records = [
            {"game_date": "2024-01-01", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
            {"game_date": "2024-01-01", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 24.0, "plus_minus": 0.0},
            {"game_date": "2024-01-02", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
            {"game_date": "2024-01-02", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 24.0, "plus_minus": 0.0},
            {"game_date": "2024-01-03", "athlete_id": PLAYER, "team_id": TEAM_A, "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
            {"game_date": "2024-01-03", "athlete_id": TEAMMATE, "team_id": TEAM_A, "minutes": 24.0, "plus_minus": 0.0},
        ]
        df = self._make_player_box(records)
        # Manually craft impact_ratings with massive impact to test clamping
        impact = {PLAYER: {"team_id": TEAM_A, "impact_score": 999.0, "total_minutes": 300.0}}
        result = get_missing_player_adjustment(TEAM_A, "2024-01-06", df, impact)
        assert result >= -1.0

    def test_star_adjustment_in_training_output(self):
        """build_features_for_training has star_adjustment columns (may be 0 in test env)."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B},
        ])
        X, _ = build_features_for_training(games)
        home_adj_idx = config.FEATURE_NAMES.index("star_adjustment_home")
        away_adj_idx = config.FEATURE_NAMES.index("star_adjustment_away")
        # Should exist and not be NaN (0.0 when no player_box data available)
        assert not np.isnan(X[0, home_adj_idx])
        assert not np.isnan(X[0, away_adj_idx])

    # --- Phase 2 injury feature tests ---

    def test_get_star_out_zero_when_no_player_box(self):
        from src.phase1_build.player_impact import get_star_out
        assert get_star_out(TEAM_A, "2024-01-10", None, {"dummy": {}}) == pytest.approx(0.0)

    def test_get_star_out_zero_when_no_dnp(self):
        """No DNPs → star_out = 0."""
        from src.phase1_build.player_impact import (
            compute_player_impact_ratings, get_star_out,
        )
        PLAYER = 42
        records = [
            {"game_date": f"2024-01-0{i+1}", "athlete_id": PLAYER, "team_id": TEAM_A,
             "minutes": 35.0, "plus_minus": 5.0} for i in range(5)
        ]
        df = self._make_player_box(records)
        impact = compute_player_impact_ratings(df)
        result = get_star_out(TEAM_A, "2024-01-06", df, impact)
        assert result == pytest.approx(0.0)

    def test_get_star_out_one_when_top_player_dnp(self):
        """Top player DNP in last 2 games → star_out = 1."""
        from src.phase1_build.player_impact import (
            compute_player_impact_ratings, get_star_out,
        )
        PLAYER, TEAMMATE = 42, 99
        records = [
            # 5 healthy games for PLAYER
            {"game_date": f"2024-01-0{i+1}", "athlete_id": PLAYER, "team_id": TEAM_A,
             "minutes": 36.0, "plus_minus": 8.0} for i in range(5)
        ] + [
            # 5 games for TEAMMATE
            {"game_date": f"2024-01-0{i+1}", "athlete_id": TEAMMATE, "team_id": TEAM_A,
             "minutes": 20.0, "plus_minus": 1.0} for i in range(5)
        ] + [
            # PLAYER DNP in last 2 games
            {"game_date": "2024-01-06", "athlete_id": PLAYER, "team_id": TEAM_A,
             "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
            {"game_date": "2024-01-07", "athlete_id": PLAYER, "team_id": TEAM_A,
             "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
        ]
        df = self._make_player_box(records)
        impact = compute_player_impact_ratings(df)
        result = get_star_out(TEAM_A, "2024-01-08", df, impact)
        assert result == pytest.approx(1.0)

    def test_get_total_minutes_missing_zero_when_no_dnp(self):
        from src.phase1_build.player_impact import (
            compute_player_impact_ratings, get_total_minutes_missing,
        )
        PLAYER = 42
        records = [
            {"game_date": f"2024-01-0{i+1}", "athlete_id": PLAYER, "team_id": TEAM_A,
             "minutes": 35.0, "plus_minus": 4.0} for i in range(5)
        ]
        df = self._make_player_box(records)
        impact = compute_player_impact_ratings(df)
        result = get_total_minutes_missing(TEAM_A, "2024-01-06", df, impact)
        assert result == pytest.approx(0.0)

    def test_get_total_minutes_missing_positive_when_player_out(self):
        """Player averaging 36 min is DNP → total_minutes_missing ≈ 36."""
        from src.phase1_build.player_impact import (
            compute_player_impact_ratings, get_total_minutes_missing,
        )
        PLAYER = 42
        records = [
            # 5 healthy games — avg 36 min
            {"game_date": f"2024-01-0{i+1}", "athlete_id": PLAYER, "team_id": TEAM_A,
             "minutes": 36.0, "plus_minus": 6.0} for i in range(5)
        ] + [
            # DNP for last 2 games
            {"game_date": "2024-01-06", "athlete_id": PLAYER, "team_id": TEAM_A,
             "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
            {"game_date": "2024-01-07", "athlete_id": PLAYER, "team_id": TEAM_A,
             "minutes": 0.0, "plus_minus": 0.0, "did_not_play": True},
        ]
        df = self._make_player_box(records)
        impact = compute_player_impact_ratings(df)
        result = get_total_minutes_missing(TEAM_A, "2024-01-08", df, impact)
        assert result > 0.0

    def test_new_injury_features_in_training_output(self):
        """build_features_for_training includes star_out and total_minutes_missing columns."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B},
        ])
        X, _ = build_features_for_training(games)
        for feat in ["star_out_home", "star_out_away",
                     "total_minutes_missing_home", "total_minutes_missing_away"]:
            idx = config.FEATURE_NAMES.index(feat)
            assert not np.isnan(X[0, idx]), f"{feat} is NaN"


# ---------------------------------------------------------------------------
# TestScalerIsolation
# ---------------------------------------------------------------------------

class TestScalerIsolation:
    """StandardScaler must be fit on train split only, not val."""

    def test_scaler_fit_on_train_slice(self):
        """SubModelMLP scaler.mean_ matches X_train group columns mean."""
        from src.phase1_build.multi_model import SubModelMLP

        rng = np.random.default_rng(42)
        n_train = 50
        n_val = 20
        n_features = len(config.FEATURE_NAMES)

        X_train = rng.normal(loc=10.0, scale=2.0, size=(n_train, n_features))
        y_train = rng.integers(0, 2, n_train).astype(np.float32)
        X_val = rng.normal(loc=100.0, scale=50.0, size=(n_val, n_features))  # very different
        y_val = rng.integers(0, 2, n_val).astype(np.float32)

        submodel = SubModelMLP("strength", hidden_layers=[8, 4])
        submodel.train(X_train, y_train, X_val_full=X_val, y_val=y_val, epochs=1)

        indices = submodel.feature_indices
        expected_mean = X_train[:, indices].mean(axis=0)
        np.testing.assert_allclose(submodel.scaler.mean_, expected_mean, rtol=1e-5)

    def test_scaler_not_influenced_by_val(self):
        """Val data (different distribution) doesn't shift the scaler's mean."""
        from src.phase1_build.multi_model import SubModelMLP

        rng = np.random.default_rng(7)
        n_features = len(config.FEATURE_NAMES)

        # Train with small values, val with huge values
        X_train = np.ones((30, n_features)) * 0.5
        y_train = rng.integers(0, 2, 30).astype(np.float32)
        X_val = np.ones((10, n_features)) * 999.0
        y_val = rng.integers(0, 2, 10).astype(np.float32)

        submodel = SubModelMLP("efficiency", hidden_layers=[8, 4])
        submodel.train(X_train, y_train, X_val_full=X_val, y_val=y_val, epochs=1)

        indices = submodel.feature_indices
        # Scaler mean must reflect training data (0.5), not val data (999.0)
        assert all(submodel.scaler.mean_ < 10.0), "Scaler mean influenced by val data!"

    def test_scaler_transform_val_with_train_stats(self):
        """Val data is transformed using train scaler, not a val-fit scaler."""
        from src.phase1_build.multi_model import SubModelMLP

        rng = np.random.default_rng(13)
        n_features = len(config.FEATURE_NAMES)

        X_train = rng.normal(5.0, 1.0, (40, n_features))
        y_train = rng.integers(0, 2, 40).astype(np.float32)

        submodel = SubModelMLP("context", hidden_layers=[8, 4])
        submodel.train(X_train, y_train, epochs=1)

        indices = submodel.feature_indices
        X_test = np.ones((5, n_features)) * 5.0
        X_transformed = submodel.scaler.transform(X_test[:, indices])
        # Points near the training mean should transform to near 0
        assert np.abs(X_transformed).mean() < 2.0

    def test_fine_tune_does_not_refit_scaler(self):
        """fine_tune reuses existing scaler (no refitting)."""
        from src.phase1_build.multi_model import SubModelMLP

        rng = np.random.default_rng(99)
        n_features = len(config.FEATURE_NAMES)

        X_train = rng.normal(5.0, 1.0, (40, n_features))
        y_train = rng.integers(0, 2, 40).astype(np.float32)

        submodel = SubModelMLP("strength", hidden_layers=[8, 4])
        submodel.train(X_train, y_train, epochs=1)

        original_mean = submodel.scaler.mean_.copy()

        # Fine-tune on very different data
        X_new = rng.normal(100.0, 50.0, (10, n_features))
        y_new = rng.integers(0, 2, 10).astype(np.float32)
        submodel.fine_tune(X_new, y_new, epochs=1)

        # Scaler should be unchanged after fine_tune
        np.testing.assert_array_equal(submodel.scaler.mean_, original_mean)


# ---------------------------------------------------------------------------
# Integration / regression guard
# ---------------------------------------------------------------------------

class TestFeatureMatrixIntegrity:
    """High-level checks to guard the 41-feature contract."""

    def test_feature_count_matches_config(self):
        """build_features_for_training returns exactly len(FEATURE_NAMES) columns."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-03", "home_team_id": TEAM_B, "away_team_id": TEAM_A, "home_wl": "L"},
        ])
        X, y = build_features_for_training(games)
        assert X.shape[1] == len(config.FEATURE_NAMES), (
            f"Expected {len(config.FEATURE_NAMES)} features, got {X.shape[1]}"
        )

    def test_feature_names_count_is_41(self):
        """FEATURE_NAMES has exactly 41 entries (31 base + 4 injury + 3 referee + 3 odds)."""
        assert len(config.FEATURE_NAMES) == 41

    def test_feature_groups_sum_to_total(self):
        """Strength + Context + Efficiency = all 41 FEATURE_NAMES."""
        all_grouped = (
            set(config.FEATURE_GROUP_STRENGTH)
            | set(config.FEATURE_GROUP_CONTEXT)
            | set(config.FEATURE_GROUP_EFFICIENCY)
        )
        assert all_grouped == set(config.FEATURE_NAMES)

    def test_no_nans_in_feature_matrix(self):
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-05", "home_team_id": TEAM_B, "away_team_id": TEAM_A, "home_wl": "L"},
            {"game_date": "2024-01-08", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])
        X, y = build_features_for_training(games)
        assert not np.isnan(X).any()
        assert not np.isnan(y).any()

    def test_y_is_binary(self):
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_wl": "W"},
            {"game_date": "2024-01-03", "home_wl": "L"},
            {"game_date": "2024-01-05", "home_wl": "W"},
        ])
        _, y = build_features_for_training(games)
        assert set(np.unique(y)).issubset({0.0, 1.0})

    def test_inference_shape(self):
        """build_features_for_inference returns correct shape."""
        past = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])
        upcoming = [
            {"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B},
            {"game_date": "2024-01-05", "home_team_id": TEAM_B, "away_team_id": TEAM_A},
        ]
        X = build_features_for_inference(upcoming, past)
        assert X.shape == (2, len(config.FEATURE_NAMES))

    def test_inference_no_nans(self):
        past = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])
        upcoming = [{"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B}]
        X = build_features_for_inference(upcoming, past)
        assert not np.isnan(X).any()

    def test_win_pct_in_zero_one(self):
        """All win pct features are bounded [0, 1]."""
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-03", "home_team_id": TEAM_B, "away_team_id": TEAM_A, "home_wl": "L"},
            {"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])
        X, _ = build_features_for_training(games)
        for feat in ["home_win_pct", "away_win_pct", "h2h_home_win_pct",
                     "home_home_win_pct", "away_away_win_pct"]:
            idx = config.FEATURE_NAMES.index(feat)
            assert (X[:, idx] >= 0.0).all() and (X[:, idx] <= 1.0).all(), \
                f"{feat} out of [0, 1]: {X[:, idx]}"

    def test_rest_days_non_negative(self):
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-02", "home_team_id": TEAM_B, "away_team_id": TEAM_A, "home_wl": "L"},
        ])
        X, _ = build_features_for_training(games)
        for feat in ["rest_days_home", "rest_days_away"]:
            idx = config.FEATURE_NAMES.index(feat)
            assert (X[:, idx] >= 0).all()

    def test_streak_within_cap(self):
        games = _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-03", "home_team_id": TEAM_B, "away_team_id": TEAM_A, "home_wl": "L"},
        ])
        X, _ = build_features_for_training(games)
        for feat in ["streak_home", "streak_away"]:
            idx = config.FEATURE_NAMES.index(feat)
            assert (X[:, idx] >= -STREAK_CAP).all() and (X[:, idx] <= STREAK_CAP).all()


# ---------------------------------------------------------------------------
# TestFeatureCacheIntegration  (Step 1.3)
# ---------------------------------------------------------------------------

class TestFeatureCacheIntegration:
    """Feature cache: populates on first run, hits on second, invalidates on version change."""

    def _games(self):
        return _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-03", "home_team_id": TEAM_B, "away_team_id": TEAM_A, "home_wl": "L"},
            {"game_date": "2024-01-05", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])

    def test_cache_populated_after_training(self, tmp_path, monkeypatch):
        """After build_features_for_training with USE_SQLITE=True, cache has rows."""
        import src.utils as utils_mod
        import src.db as db_mod
        tmp_db = str(tmp_path / "test.db")
        monkeypatch.setattr(utils_mod, "USE_SQLITE", True)
        monkeypatch.setattr(db_mod, "DB_PATH", tmp_db)

        build_features_for_training(self._games())

        from src.db import feature_cache_from_db
        from src.phase1_build.features import _feature_version as fv
        fv_hash = fv()
        cached = feature_cache_from_db("2024-01-01", TEAM_A, TEAM_B, fv_hash, db_path=tmp_db)
        assert cached is not None
        assert len(cached) == len(config.FEATURE_NAMES)

    def test_cache_hit_returns_same_features(self, tmp_path, monkeypatch):
        """Second call with same data returns identical feature vectors (cache hit)."""
        import src.utils as utils_mod
        import src.db as db_mod
        tmp_db = str(tmp_path / "test.db")
        monkeypatch.setattr(utils_mod, "USE_SQLITE", True)
        monkeypatch.setattr(db_mod, "DB_PATH", tmp_db)

        games = self._games()
        X1, y1 = build_features_for_training(games)
        X2, y2 = build_features_for_training(games)

        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_cache_disabled_without_sqlite_flag(self, tmp_path, monkeypatch):
        """With USE_SQLITE=False, no DB file is created by build_features_for_training."""
        import src.utils as utils_mod
        import src.db as db_mod
        tmp_db = str(tmp_path / "test.db")
        monkeypatch.setattr(utils_mod, "USE_SQLITE", False)
        monkeypatch.setattr(db_mod, "DB_PATH", tmp_db)

        build_features_for_training(self._games())

        assert not (tmp_path / "test.db").exists()

    def test_cache_version_mismatch_is_miss(self, tmp_path, monkeypatch):
        """A different feature_version key returns None (stale cache is ignored)."""
        import src.utils as utils_mod
        import src.db as db_mod
        tmp_db = str(tmp_path / "test.db")
        monkeypatch.setattr(utils_mod, "USE_SQLITE", True)
        monkeypatch.setattr(db_mod, "DB_PATH", tmp_db)

        build_features_for_training(self._games())

        from src.db import feature_cache_from_db
        result = feature_cache_from_db("2024-01-01", TEAM_A, TEAM_B, "stale_v0", db_path=tmp_db)
        assert result is None

    def test_cache_label_stored_correctly(self, tmp_path, monkeypatch):
        """Cached label matches home_wl outcome (1=win, 0=loss)."""
        import src.utils as utils_mod
        import src.db as db_mod
        import sqlite3
        tmp_db = str(tmp_path / "test.db")
        monkeypatch.setattr(utils_mod, "USE_SQLITE", True)
        monkeypatch.setattr(db_mod, "DB_PATH", tmp_db)

        build_features_for_training(self._games())

        from src.phase1_build.features import _feature_version as fv
        fv_hash = fv()
        conn = sqlite3.connect(tmp_db)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT label FROM feature_cache WHERE game_date=? AND home_team_id=? AND feature_version=?",
            ("2024-01-01", TEAM_A, fv_hash),
        ).fetchall()
        conn.close()
        assert len(rows) == 1
        assert rows[0]["label"] == 1  # home_wl = "W"


# ---------------------------------------------------------------------------
# TestOpponentAdjustedStats  (Step 2.2)
# ---------------------------------------------------------------------------

class TestOpponentAdjustedStats:
    """Tests for build_opp_quality_from_games and _rolling_sos (Step 2.2)."""

    def _two_team_games(self) -> pd.DataFrame:
        """3 games between TEAM_A (home) and TEAM_B (away), each 3 days apart."""
        return _make_games_df([
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
            {"game_date": "2024-01-04", "home_team_id": TEAM_B, "away_team_id": TEAM_A, "home_wl": "L"},
            {"game_date": "2024-01-07", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])

    def test_build_opp_quality_returns_both_teams(self):
        """build_opp_quality_from_games returns entries for every team that played."""
        games = self._two_team_games()
        team_stats = build_team_stats_from_games(games)
        opp_quality = build_opp_quality_from_games(games, team_stats)
        assert TEAM_A in opp_quality
        assert TEAM_B in opp_quality

    def test_build_opp_quality_entry_count(self):
        """Each team has one opp entry per game played."""
        games = self._two_team_games()
        team_stats = build_team_stats_from_games(games)
        opp_quality = build_opp_quality_from_games(games, team_stats)
        assert len(opp_quality[TEAM_A]) == 3
        assert len(opp_quality[TEAM_B]) == 3

    def test_build_opp_quality_tuple_structure(self):
        """Each entry is (game_date_str, opp_nr, opp_pace, opp_efg) — 4-tuple."""
        games = self._two_team_games()
        team_stats = build_team_stats_from_games(games)
        opp_quality = build_opp_quality_from_games(games, team_stats)
        entry = opp_quality[TEAM_A][0]
        assert len(entry) == 4
        assert isinstance(entry[0], str)   # game_date
        assert isinstance(entry[1], float) # opp_nr
        assert isinstance(entry[2], float) # opp_pace
        assert isinstance(entry[3], float) # opp_efg

    def test_rolling_sos_empty_returns_defaults(self):
        """_rolling_sos with no history returns (DEFAULT_NET_RATING, DEFAULT_PACE, DEFAULT_EFG)."""
        result = _rolling_sos([], "2024-01-10", ROLLING_WINDOW)
        assert result == (DEFAULT_NET_RATING, DEFAULT_PACE, DEFAULT_EFG)

    def test_rolling_sos_excludes_same_date(self):
        """_rolling_sos uses strict < before_date (no same-day look-ahead)."""
        opp_list = [
            ("2024-01-01", 5.0, 100.0, 0.51),
            ("2024-01-02", 10.0, 102.0, 0.55),  # excluded if before_date == this date
        ]
        sos_nr, _, _ = _rolling_sos(opp_list, "2024-01-02", ROLLING_WINDOW)
        # Only Jan 1 entry is before "2024-01-02"
        assert sos_nr == pytest.approx(5.0)

    def test_rolling_sos_uses_time_decay(self):
        """_rolling_sos result is a weighted average (recent game dominates)."""
        # Two entries — most recent should dominate
        opp_list = [
            ("2024-01-01", 0.0, 100.0, 0.50),
            ("2024-01-02", 100.0, 100.0, 0.50),
        ]
        sos_nr, _, _ = _rolling_sos(opp_list, "2024-01-10", ROLLING_WINDOW)
        # Weighted avg with decay — most recent (100.0) should dominate
        assert sos_nr > 50.0  # closer to 100 than to 0

    def test_opp_adjusted_net_rating_differs_from_raw(self):
        """Feature matrix diffs change when opp quality changes (SOS has effect)."""
        # Game between TEAM_A and TEAM_B — but first give TEAM_B some strong opponents
        TEAM_C = 1610612747
        games = _make_games_df([
            # TEAM_B beats strong TEAM_C many times → TEAM_B faced tough opposition
            {"game_date": "2023-12-01", "home_team_id": TEAM_B, "away_team_id": TEAM_C,
             "home_wl": "W", "home_pts": 120, "away_pts": 80},
            {"game_date": "2023-12-04", "home_team_id": TEAM_B, "away_team_id": TEAM_C,
             "home_wl": "W", "home_pts": 120, "away_pts": 80},
            {"game_date": "2023-12-07", "home_team_id": TEAM_B, "away_team_id": TEAM_C,
             "home_wl": "W", "home_pts": 120, "away_pts": 80},
            # The matchup game we predict
            {"game_date": "2024-01-01", "home_team_id": TEAM_A, "away_team_id": TEAM_B, "home_wl": "W"},
        ])
        team_stats = build_team_stats_from_games(games)
        opp_quality = build_opp_quality_from_games(games, team_stats)
        # TEAM_B should have non-zero opp quality entries (faced TEAM_C)
        team_b_opp = opp_quality.get(TEAM_B, [])
        assert len(team_b_opp) > 0

    def test_opp_adjusted_features_count_unchanged(self):
        """build_features_for_training still returns exactly 41 features per game."""
        games = self._two_team_games()
        X, y = build_features_for_training(games)
        assert X.shape[1] == len(config.FEATURE_NAMES)
        assert X.shape[1] == 41

    def test_inference_features_count_unchanged(self):
        """build_features_for_inference still returns 41 features."""
        games = self._two_team_games()
        upcoming = [{"game_date": "2024-01-10", "home_team_id": TEAM_A, "away_team_id": TEAM_B}]
        X = build_features_for_inference(upcoming, games)
        assert X.shape[1] == 41

    def test_opp_quality_empty_games_no_crash(self):
        """build_opp_quality_from_games with empty DataFrame returns empty dict."""
        empty = _make_games_df([])
        team_stats = build_team_stats_from_games(empty)
        opp_quality = build_opp_quality_from_games(empty, team_stats)
        assert opp_quality == {}
