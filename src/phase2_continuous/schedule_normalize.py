"""
Canonical schedule normalization: map (game_date, home_abbr_raw, away_abbr_raw) to a
single game dict with canonical home_team_abbr/away_team_abbr and team IDs.

All schedule sources (hoopR schedule parquet, CSV, CHINA_SCHEDULE_URL) should produce
game dicts with the same canonical set so prediction and evaluation align.
"""

from typing import Any

from src.phase0_ingest.phase0_ingest_chineseversion.espn_to_raw_schema import ESPN_ABBR_TO_CANONICAL
from src.team_lookup import ABBR_TO_TEAM_ID, TEAM_ID_TO_ABBR_AND_NAME, display_name_to_abbr


def _to_canonical_abbr(raw: str, use_espn_canonical: bool) -> str:
    """Map raw string to canonical 3-letter abbreviation."""
    if not raw or not isinstance(raw, str):
        return ""
    s = raw.strip()
    if use_espn_canonical:
        key = s.upper()
        return ESPN_ABBR_TO_CANONICAL.get(key, key)
    # Display name (e.g. "Suns", "Jazz") -> abbr via team_lookup
    return display_name_to_abbr(s)


def game_dict_from_schedule_row(
    game_date: str,
    home_raw: str,
    away_raw: str,
    *,
    use_espn_canonical: bool = True,
) -> dict[str, Any] | None:
    """
    Build a game dict with canonical abbreviations and team IDs, or None if unmapped.

    use_espn_canonical: True for hoopR/ESPN-style abbreviations (PHO, UTAH, BRK);
        False for display names (Suns, Jazz, Nets) from CSV/URL.
    """
    home_abbr = _to_canonical_abbr(home_raw, use_espn_canonical)
    away_abbr = _to_canonical_abbr(away_raw, use_espn_canonical)
    if not home_abbr or not away_abbr:
        return None
    home_id = ABBR_TO_TEAM_ID.get(home_abbr)
    away_id = ABBR_TO_TEAM_ID.get(away_abbr)
    if home_id is None or away_id is None:
        return None
    gd = str(game_date)[:10] if game_date else ""
    if not gd:
        return None
    home_name = TEAM_ID_TO_ABBR_AND_NAME.get(home_id, ("", ""))[1]
    away_name = TEAM_ID_TO_ABBR_AND_NAME.get(away_id, ("", ""))[1]
    return {
        "game_id": "",
        "game_date": gd,
        "home_team_id": int(home_id),
        "away_team_id": int(away_id),
        "home_team_abbr": home_abbr,
        "away_team_abbr": away_abbr,
        "home_team_name": home_name,
        "away_team_name": away_name,
    }
