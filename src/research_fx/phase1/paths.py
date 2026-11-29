from pathlib import Path
import os

def resolve_base_dir() -> Path:
    """
    Finds the data folder.
    1. Checks environment variable (use this in Colab).
    2. Checks Google Drive path (default Colab mount).
    3. Falls back to local folder (for local testing).
    """
    # 1. Env variable (e.g. export FOXE_BASE_DIR="/content/drive/MyDrive/foxe_processed")
    if env_path := os.environ.get("FOXE_BASE_DIR"):
        return Path(env_path)
    
    # 2. Default Colab Drive path
    colab_path = Path("/content/drive/MyDrive/foxe_processed")
    if colab_path.exists():
        return colab_path
        
    # 3. Local fallback
    return Path("foxe_processed")

# Base paths locked here
BASE_DIR = resolve_base_dir()
DIR_15M = BASE_DIR / "15m_clean"
DIR_4H = BASE_DIR / "4h"
DIR_WEEKLY = BASE_DIR / "weekly"
DIR_FEATURES = BASE_DIR / "features"

# Ensure the output directory exists
DIR_FEATURES.mkdir(parents=True, exist_ok=True)

def list_symbols() -> list[str]:
    """Finds all symbols that have a weekly parquet file."""
    if not DIR_WEEKLY.exists():
        return []
    return sorted(
        p.stem.replace("_weekly", "") 
        for p in DIR_WEEKLY.glob("*_weekly.parquet")
    )