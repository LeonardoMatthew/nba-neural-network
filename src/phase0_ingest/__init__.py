# Phase 0: Historical data ingestion
from src.phase0_ingest.ingester import (
    enrich_raw_games_with_team_names,
    run_ingest,
    run_ingest_with_fallback,
)

__all__ = ["enrich_raw_games_with_team_names", "run_ingest", "run_ingest_with_fallback"]
