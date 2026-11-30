import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# Tests never touch the real Box or the real data folder.
os.environ.setdefault("CONFIG_PATH", str(ROOT / "config.example.json"))
os.environ.setdefault("DATA_DIR", str(ROOT / "tests" / "_data"))
