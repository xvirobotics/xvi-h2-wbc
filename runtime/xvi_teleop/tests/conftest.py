"""Ensure repository runtime/ directory is on sys.path for pytest."""

from pathlib import Path
import sys

RUNTIME_DIR = Path(__file__).resolve().parents[2]
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))
