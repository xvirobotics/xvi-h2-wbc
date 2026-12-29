#!/usr/bin/env python3
"""Repository CLI wrapper for the holographic teleoperation service (``xvi_teleop``)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))

from xvi_teleop.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
