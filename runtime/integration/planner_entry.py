"""Run the planner bridge with clean exit on launcher-requested SIGINT."""

from pathlib import Path
import runpy
import sys

planner_dir = Path(__file__).resolve().parents[1] / "planner"
sys.path.insert(0, str(planner_dir))
sys.path.insert(0, str(planner_dir.parent / "sidecar"))
try:
    runpy.run_path(str(planner_dir / "bridge.py"), run_name="__main__")
except KeyboardInterrupt:
    print("[planner] Planner bridge exited", flush=True)
