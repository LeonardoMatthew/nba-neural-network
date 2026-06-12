"""
China-only config: used by Chinese-version modules (schedule helper, runner, cycle).
Set CHINA_MODE when --china is passed; Chinese-version code reads this.
"""

import os

# Set by main when --china is passed; or via env USE_CHINA_SOURCES=1
CHINA_MODE = os.environ.get("USE_CHINA_SOURCES", "").lower() in ("1", "true", "yes")

# Optional: URL to a schedule CSV (same format as schedule/schedule_2026_jan_feb.csv: Date, Home_Team, Away_Team)
CHINA_SCHEDULE_URL = os.environ.get("CHINA_SCHEDULE_URL", "")

# hoopR schedule parquet (future windows): base URL and year for nba_schedule_YYYY.parquet
# Same repo as team_box; use for schedule when window is in the future (d3 >= today).
HOOPR_SCHEDULE_PARQUET_BASE_URL = os.environ.get(
    "HOOPR_SCHEDULE_PARQUET_BASE_URL",
    "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/schedules/parquet",
)
# Optional: Gitee or other mirror base for nba_schedule_YYYY.parquet (used when primary fetch fails, e.g. in China).
HOOPR_SCHEDULE_MIRROR_BASE_URL = os.environ.get("HOOPR_SCHEDULE_MIRROR_BASE_URL", "").strip()
HOOPR_SCHEDULE_YEAR = int(os.environ.get("HOOPR_SCHEDULE_YEAR", "2026"))

# Whether to run China ingest at start of cycle to refresh data/raw/ for evaluation
CHINA_REFRESH_RAW_BEFORE_CYCLE = os.environ.get("CHINA_REFRESH_RAW_BEFORE_CYCLE", "1").lower() in ("1", "true", "yes")

# Dates for which schedule is derived from hoopR (single source for schedule + results).
# Default: Feb 10-12. Override via HOOPR_SCHEDULE_DATES (comma-separated: 2026-02-10,2026-02-11,2026-02-12).
_default_hoopr_dates = {"2026-02-10", "2026-02-11", "2026-02-12"}
_env_dates = os.environ.get("HOOPR_SCHEDULE_DATES", "")
HOOPR_SCHEDULE_WINDOW_DATES = (
    frozenset(d.strip() for d in _env_dates.split(",") if d.strip())
    if _env_dates.strip()
    else frozenset(_default_hoopr_dates)
)


def set_china_mode(on: bool) -> None:
    """Called by main when --china is passed."""
    global CHINA_MODE
    CHINA_MODE = on
