"""Project paths in one place.

Every module imports paths from here instead of hard-coding them, so moving the data
folder (for example to an external drive) is a one-line change.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # files exactly as downloaded
CLEAN_DIR = DATA_DIR / "clean"  # validated parquet, partitioned by day
BARS_DIR = DATA_DIR / "bars"  # 1m bars with delta / CVD / OI
LIVE_DIR = DATA_DIR / "live"  # recorded live streams (liquidations); irreplaceable, backed up
PARAMS_FILE = CONFIG_DIR / "params.yaml"
