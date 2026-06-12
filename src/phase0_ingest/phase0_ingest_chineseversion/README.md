# Phase 0 China Version / 中国版数据获取

When the NBA Stats API (stats.nba.com) is blocked or unreachable from China, use this module to fetch full box score data from alternative sources.

当 NBA 官方 API 在中国无法访问时，使用本模块从备用数据源获取完整的比赛统计数据。

## Data Sources (Strategy Order)

The ingester tries, in order:

1. **hoopR GitHub parquet** – Pre-built data on GitHub (often works in China; ~4–12% block rate)
2. **Configurable URL mirror** – Gitee or any China-accessible host with pre-converted CSVs
3. **Kaggle API** – If credentials exist and Kaggle is reachable
4. **Local files** – Use existing CSVs in a configurable folder

## Usage

```bash
python main.py --phase0 --china
```

## Configuration

In `src/config.py` or via environment variables:

| Option | Description | Example |
|--------|-------------|---------|
| `CHINA_DATA_BASE_URL` | Base URL for Gitee or other mirror (raw CSV/parquet) | `https://gitee.com/user/repo/raw/main/nba_data/` |
| `CHINA_LOCAL_DATA_DIR` | Local folder with `games_{season}.csv` | `data/china_mirror` |
| `HOOPR_BASE_URL` | hoopR parquet base URL (default: GitHub raw) | (default set in config) |

## Gitee Mirror Setup (When GitHub is Blocked)

1. Run this ingester once with GitHub accessible (e.g., via VPN) to produce `games_2023-24.csv`, `games_2024-25.csv`, `games_2025-26.csv`
2. Create a Gitee repo and upload those CSV files
3. Set `CHINA_DATA_BASE_URL` to the Gitee raw base URL, e.g. `https://gitee.com/your_username/nba_data/raw/main/`
4. Ensure filenames are `games_2023-24.csv`, `games_2024-25.csv`, `games_2025-26.csv`

## Kaggle Setup

1. Create a Kaggle account and go to Account → API to create a token
2. Place `kaggle.json` in `~/.kaggle/` (or set `KAGGLE_USERNAME` and `KAGGLE_KEY` env vars)
3. The ingester will try to download from `wyattowalsh/basketball` when other strategies fail (schema conversion may be needed)

## Dependencies

```bash
conda activate CS-ENV
pip install pyarrow
```

`pyarrow` is required for reading parquet files from hoopR.
