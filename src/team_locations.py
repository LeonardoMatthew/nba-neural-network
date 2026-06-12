"""
Arena coordinates (lat, lon) for all 30 NBA teams. Used for travel burden (haversine miles).
Team IDs from src.team_lookup.TEAM_ID_TO_ABBR_AND_NAME.
"""

import math
from typing import Tuple

# team_id -> (latitude, longitude) approximate arena location
TEAM_ARENAS: dict[int, Tuple[float, float]] = {
    1610612737: (33.757, -84.396),   # ATL
    1610612738: (42.366, -71.062),   # BOS
    1610612739: (41.496, -81.688),   # CLE
    1610612740: (29.949, -90.082),   # NOP
    1610612741: (41.881, -87.674),   # CHI
    1610612742: (32.790, -96.810),   # DAL
    1610612743: (39.749, -105.010),  # DEN
    1610612744: (37.768, -122.388),  # GSW
    1610612745: (29.751, -95.362),   # HOU
    1610612746: (39.764, -86.156),   # IND
    1610612747: (34.043, -118.267),  # LAL
    1610612748: (25.781, -80.187),   # MIA
    1610612749: (43.045, -87.917),   # MIL
    1610612750: (44.979, -93.276),   # MIN
    1610612751: (40.683, -73.975),   # BKN
    1610612752: (40.751, -73.994),   # NYK
    1610612753: (28.539, -81.384),   # ORL
    1610612754: (39.901, -75.172),   # PHI
    1610612755: (33.446, -112.071),  # PHX
    1610612756: (45.532, -122.667),  # POR
    1610612757: (38.580, -121.500),  # SAC
    1610612758: (29.427, -98.438),   # SAS
    1610612759: (35.463, -97.515),   # OKC
    1610612760: (43.643, -79.379),   # TOR
    1610612761: (40.768, -111.901),  # UTA
    1610612762: (35.138, -90.051),   # MEM
    1610612763: (38.898, -77.021),   # WAS
    1610612764: (42.341, -83.055),   # DET
    1610612765: (35.225, -80.839),   # CHA
    1610612766: (34.043, -118.267),  # LAC
}


def haversine_miles(
    lat1: float, lon1: float,
    lat2: float, lon2: float,
) -> float:
    """Haversine distance between two (lat, lon) points in miles."""
    R = 3958.8  # Earth radius in miles
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c
