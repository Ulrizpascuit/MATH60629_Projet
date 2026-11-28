"""Rend les modules du projet importables par les tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "Code" / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
