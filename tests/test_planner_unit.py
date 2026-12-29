"""Pure-Python / NumPy unit tests for H2 locomotion planner schedule and publication ledger."""

from pathlib import Path
import sys

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "runtime/planner"))
import schedule


def test_initial_hold_csv() -> None:
    """Verify H2 initial hold CSV is finite and sagittally symmetric."""
    h2 = np.loadtxt(R / "runtime/planner/initial_hold_h2.csv", delimiter=",", max_rows=1)
    assert h2.shape == (38,) and np.isfinite(h2).all()
    assert abs(h2[7 + 2]) < 1e-6 and abs(h2[7 + 8]) < 1e-6
    assert abs(h2[7 + 20] - h2[7 + 27]) < 1e-4


def test_publication_ledger() -> None:
    """Verify PublicationLedger accepts monotonic smooth holds and rejects gaps."""
    h2 = np.loadtxt(R / "runtime/planner/initial_hold_h2.csv", delimiter=",", max_rows=1)
    traj = np.repeat(h2[None, :], 160, axis=0)
    ledger = schedule.PublicationLedger()
    merged, checks = ledger.prepare(traj, 0, 99, playback=0)
    assert checks["root_step_m"] == 0.0 and checks["joint_step_rad"] == 0.0
    ledger.accept(merged, 0, 99)
    merged2, _ = ledger.prepare(traj, 20, 119, playback=20)
    ledger.accept(merged2, 20, 119)
    try:
        ledger.prepare(traj, 125, 159, playback=125)
    except schedule.PublicationError:
        pass
    else:
        raise AssertionError("expected PublicationError on trajectory gap")


def main() -> None:
    test_initial_hold_csv()
    test_publication_ledger()
    print("PLANNER_UNIT_TESTS_PASS")


if __name__ == "__main__":
    main()
