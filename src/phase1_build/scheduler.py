"""
Phase 1: Schedule scraper for upcoming N-day games.

Fetches matchups for the next N days via data.nba.net scoreboard API.
Fallback to nba_api LeagueGameFinder when scoreboard fails.
Used for inference (future games to predict).
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Optional

from src import config

logger = logging.getLogger(__name__)

# data.nba.net scoreboard - try prod/v2 first, fallback to prod/v1
SCOREBOARD_URLS = [
    "https://data.nba.net/prod/v2/{date}/scoreboard.json",
    "https://data.nba.net/data/10s/prod/v1/{date}/scoreboard.json",
]
REQUEST_DELAY = 2.0


def _fetch_scoreboard(date_str: str) -> Optional[dict]:
    """Fetch scoreboard JSON for a date (YYYYMMDD). Returns None on failure."""
    for url_tpl in SCOREBOARD_URLS:
        url = url_tpl.format(date=date_str)
        try:
            import urllib.request
            with urllib.request.urlopen(url, timeout=15) as resp:
                import json
                return json.loads(resp.read().decode())
        except Exception as e:
            logger.debug("Scoreboard fetch failed %s: %s", url, e)
    logger.warning("Scoreboard fetch failed for %s (all URLs)", date_str)
    return None


def _team_id_from_api(api_id: str) -> int:
    """Convert API teamId (may be string) to int. NBA stats uses 16106127xx."""
    try:
        return int(api_id)
    except (ValueError, TypeError):
        return 0


class ScheduleScraper:
    """Fetches upcoming NBA games for the next N days."""

    def __init__(self, start_date: Optional[datetime] = None):
        """
        Args:
            start_date: First day to fetch (default: today). Fetches start_date through start_date+(n-1).
        """
        self.start_date = start_date or datetime.now()

    def fetch_next_3_days(self) -> list[dict]:
        """Fetch games for the next 3 days. Wrapper around fetch_next_n_days(3)."""
        return self.fetch_next_n_days(3)

    def fetch_next_n_days(self, n: int) -> list[dict]:
        """
        Fetch games for the next n days.

        Args:
            n: Number of days to fetch (start_date through start_date + n - 1).

        Returns:
            List of dicts: {game_id, game_date, home_team_id, away_team_id,
                           home_team_abbr, away_team_abbr, home_team_name, away_team_name}
            game_date is YYYY-MM-DD. Includes scheduled and in-progress games (no score/final).
        """
        games = self._fetch_via_scoreboard(n)
        if not games:
            games = self._fetch_via_league_game_finder(n)
        return games

    def _fetch_via_scoreboard(self, n: int = 3) -> list[dict]:
        """Fetch via data.nba.net scoreboard API."""
        games = []
        for i in range(n):
            d = self.start_date + timedelta(days=i)
            date_ymd = d.strftime("%Y-%m-%d")
            date_compact = d.strftime("%Y%m%d")
            data = _fetch_scoreboard(date_compact)
            time.sleep(REQUEST_DELAY)
            if not data:
                continue
            raw_games = data.get("games") or data.get("scoreboard", {}).get("games") or []
            for g in raw_games:
                status = (g.get("gameStatus") or g.get("statusNum") or 0)
                status_text = (g.get("gameStatusText") or "").upper()
                # 3 = Final; skip completed games
                if status == 3 or "FINAL" in status_text:
                    continue
                home = g.get("homeTeam") or {}
                away = g.get("awayTeam") or {}
                home_id = _team_id_from_api(home.get("teamId") or home.get("teamID") or 0)
                away_id = _team_id_from_api(away.get("teamId") or away.get("teamID") or 0)
                if not home_id or not away_id:
                    continue
                home_abbr = home.get("teamTricode") or home.get("tricode") or ""
                away_abbr = away.get("teamTricode") or away.get("tricode") or ""
                home_name = home.get("teamName") or f"{home.get('teamCity', '')} {home.get('teamName', '')}".strip() or ""
                away_name = away.get("teamName") or f"{away.get('teamCity', '')} {away.get('teamName', '')}".strip() or ""
                games.append({
                    "game_id": g.get("gameId") or "",
                    "game_date": date_ymd,
                    "home_team_id": home_id,
                    "away_team_id": away_id,
                    "home_team_abbr": home_abbr,
                    "away_team_abbr": away_abbr,
                    "home_team_name": home_name,
                    "away_team_name": away_name,
                })
        return games

    def _fetch_via_league_game_finder(self, n: int = 3) -> list[dict]:
        """Fallback: try nba_api LeagueGameFinder for next n days (returns completed games only)."""
        try:
            from nba_api.stats.endpoints import LeagueGameFinder
            start = self.start_date
            end = self.start_date + timedelta(days=n - 1)
            date_from = start.strftime("%Y-%m-%d")
            date_to = end.strftime("%Y-%m-%d")
            time.sleep(REQUEST_DELAY)
            finder = LeagueGameFinder(
                player_or_team_abbreviation="T",
                date_from_nullable=date_from,
                date_to_nullable=date_to,
            )
            df = finder.league_game_finder_results.get_data_frame()
        except Exception as e:
            logger.debug("LeagueGameFinder fallback failed: %s", e)
            return []
        if df is None or df.empty:
            return []
        # Two rows per game; group by GAME_ID and parse MATCHUP for home/away
        games = []
        for gid, grp in df.groupby("GAME_ID"):
            if len(grp) < 2:
                continue
            row = grp.iloc[0]
            matchup = str(row.get("MATCHUP", ""))
            if " @ " in matchup:
                away_abbr, home_abbr = [s.strip() for s in matchup.split(" @ ", 1)]
            elif " vs. " in matchup:
                home_abbr, away_abbr = [s.strip() for s in matchup.split(" vs. ", 1)]
            else:
                continue
            gd = str(row.get("GAME_DATE", ""))[:10].replace("T", "-")[:10]
            if len(gd) != 10:
                continue
            home_row = grp[grp["TEAM_ABBREVIATION"] == home_abbr]
            away_row = grp[grp["TEAM_ABBREVIATION"] == away_abbr]
            home_id = int(home_row.iloc[0]["TEAM_ID"]) if not home_row.empty else 0
            away_id = int(away_row.iloc[0]["TEAM_ID"]) if not away_row.empty else 0
            if not home_id or not away_id:
                continue
            home_name = str(home_row.iloc[0].get("TEAM_NAME", "")) if not home_row.empty else ""
            away_name = str(away_row.iloc[0].get("TEAM_NAME", "")) if not away_row.empty else ""
            games.append({
                "game_id": str(gid),
                "game_date": gd,
                "home_team_id": home_id,
                "away_team_id": away_id,
                "home_team_abbr": home_abbr,
                "away_team_abbr": away_abbr,
                "home_team_name": home_name,
                "away_team_name": away_name,
            })
        return games
