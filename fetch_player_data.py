#!/usr/bin/env python3
"""
Standalone script to download player_box parquet files from hoopR GitHub.
Run this WITHOUT VPN (hoopR GitHub is accessible directly from China).

Usage:
    python fetch_player_data.py

Files saved to:
    data/raw/player_box_2024.parquet
    data/raw/player_box_2025.parquet
    data/raw/player_box_2026.parquet

Once downloaded, the holdout eval (and all other model runs) will use
these local files automatically — no network calls needed.
"""

import io
import os
import sys

import requests

YEARS = [2024, 2025, 2026]
BASE_URL = "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/player_box/parquet"
RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
TIMEOUT = 60  # generous timeout for large parquet files


def fetch_year(year: int) -> bool:
    out_path = os.path.join(RAW_DIR, f"player_box_{year}.parquet")
    if os.path.isfile(out_path):
        size_mb = os.path.getsize(out_path) / 1e6
        print(f"  player_box_{year}.parquet already exists ({size_mb:.1f} MB) — skipping.")
        return True

    url = f"{BASE_URL}/player_box_{year}.parquet"
    print(f"  Downloading player_box_{year}.parquet from {url} ...")
    try:
        r = requests.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        # Verify it's a valid parquet before saving
        import pandas as pd
        df = pd.read_parquet(io.BytesIO(r.content))
        df.to_parquet(out_path, index=False)
        size_mb = len(r.content) / 1e6
        print(f"  Saved player_box_{year}.parquet ({size_mb:.1f} MB, {len(df):,} rows)")
        return True
    except Exception as e:
        print(f"  FAILED for {year}: {e}")
        return False


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    print(f"Saving to: {RAW_DIR}\n")

    success = 0
    for year in YEARS:
        ok = fetch_year(year)
        if ok:
            success += 1

    print(f"\n{success}/{len(YEARS)} files downloaded.")
    if success < len(YEARS):
        print("Some files failed. Make sure VPN is OFF and try again.")
        sys.exit(1)
    else:
        print("All player box files cached. You can now run:")
        print("  python main.py --holdout-eval")


if __name__ == "__main__":
    main()
