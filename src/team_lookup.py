"""
NBA team ID → abbreviation and full name lookup (stats.nba.com IDs).
Used to enrich raw game CSVs with human-readable team names.
Display-name → abbr mapping for schedule CSV (e.g. Hawks, 76ers, Trail Blazers).
"""

# Official NBA team IDs (stats.nba.com) → (abbreviation, full name)
TEAM_ID_TO_ABBR_AND_NAME: dict[int, tuple[str, str]] = {
    1610612737: ("ATL", "Atlanta Hawks"),
    1610612738: ("BOS", "Boston Celtics"),
    1610612739: ("CLE", "Cleveland Cavaliers"),
    1610612740: ("NOP", "New Orleans Pelicans"),
    1610612741: ("CHI", "Chicago Bulls"),
    1610612742: ("DAL", "Dallas Mavericks"),
    1610612743: ("DEN", "Denver Nuggets"),
    1610612744: ("GSW", "Golden State Warriors"),
    1610612745: ("HOU", "Houston Rockets"),
    1610612746: ("IND", "Indiana Pacers"),
    1610612747: ("LAL", "Los Angeles Lakers"),
    1610612748: ("MIA", "Miami Heat"),
    1610612749: ("MIL", "Milwaukee Bucks"),
    1610612750: ("MIN", "Minnesota Timberwolves"),
    1610612751: ("BKN", "Brooklyn Nets"),
    1610612752: ("NYK", "New York Knicks"),
    1610612753: ("ORL", "Orlando Magic"),
    1610612754: ("PHI", "Philadelphia 76ers"),
    1610612755: ("PHX", "Phoenix Suns"),
    1610612756: ("POR", "Portland Trail Blazers"),
    1610612757: ("SAC", "Sacramento Kings"),
    1610612758: ("SAS", "San Antonio Spurs"),
    1610612759: ("OKC", "Oklahoma City Thunder"),
    1610612760: ("TOR", "Toronto Raptors"),
    1610612761: ("UTA", "Utah Jazz"),
    1610612762: ("MEM", "Memphis Grizzlies"),
    1610612763: ("WAS", "Washington Wizards"),
    1610612764: ("DET", "Detroit Pistons"),
    1610612765: ("CHA", "Charlotte Hornets"),
    1610612766: ("LAC", "LA Clippers"),
}

# Display name (schedule CSV) → 3-letter abbreviation
TEAM_DISPLAY_NAME_TO_ABBR: dict[str, str] = {
    "Hawks": "ATL",
    "Celtics": "BOS",
    "Cavaliers": "CLE",
    "Pelicans": "NOP",
    "Bulls": "CHI",
    "Mavericks": "DAL",
    "Nuggets": "DEN",
    "Denver Nuggets": "DEN",
    "Warriors": "GSW",
    "Rockets": "HOU",
    "Pacers": "IND",
    "Lakers": "LAL",
    "Heat": "MIA",
    "Bucks": "MIL",
    "Timberwolves": "MIN",
    "Nets": "BKN",
    "Knicks": "NYK",
    "Magic": "ORL",
    "76ers": "PHI",
    "Suns": "PHX",
    "Trail Blazers": "POR",
    "Kings": "SAC",
    "Spurs": "SAS",
    "Thunder": "OKC",
    "Raptors": "TOR",
    "Jazz": "UTA",
    "Utah Jazz": "UTA",
    "Grizzlies": "MEM",
    "Wizards": "WAS",
    "Pistons": "DET",
    "Hornets": "CHA",
    "Clippers": "LAC",
}

# Abbreviation → team ID (for simulation / inference)
ABBR_TO_TEAM_ID: dict[str, int] = {abbr: tid for tid, (abbr, _) in TEAM_ID_TO_ABBR_AND_NAME.items()}

# Abbreviation → display name (for building schedule from raw games; schedule CSV uses display names like "Rockets", "Nets")
ABBR_TO_DISPLAY: dict[str, str] = {abbr: display for display, abbr in TEAM_DISPLAY_NAME_TO_ABBR.items()}


def get_team_abbr(team_id: int) -> str:
    """Return team abbreviation for a team ID, or empty string if unknown."""
    tid = int(team_id) if team_id is not None else None
    if tid is None or tid not in TEAM_ID_TO_ABBR_AND_NAME:
        return ""
    return TEAM_ID_TO_ABBR_AND_NAME[tid][0]


def get_team_name(team_id: int) -> str:
    """Return full team name for a team ID, or empty string if unknown."""
    tid = int(team_id) if team_id is not None else None
    if tid is None or tid not in TEAM_ID_TO_ABBR_AND_NAME:
        return ""
    return TEAM_ID_TO_ABBR_AND_NAME[tid][1]


def display_name_to_abbr(display_name: str) -> str:
    """Map schedule CSV display name (e.g. Hawks, 76ers, Denver Nuggets) to 3-letter abbr."""
    if not display_name or not isinstance(display_name, str):
        return ""
    key = display_name.strip()
    return TEAM_DISPLAY_NAME_TO_ABBR.get(key, "")


def get_team_id_from_abbr(abbr: str) -> int | None:
    """Return team ID for 3-letter abbreviation, or None if unknown."""
    if not abbr:
        return None
    return ABBR_TO_TEAM_ID.get(abbr.strip().upper(), None)
