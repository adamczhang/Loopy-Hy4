"""Make the cloud scripts importable when pytest is run from an extracted tree."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
