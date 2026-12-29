"""Run the actual shadow CLI lifecycle, substituting only the input device with the capture."""

from pathlib import Path
import sys
from unittest.mock import patch

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "runtime/integration"))
import one_command

native_popen = one_command.subprocess.Popen


def launch(args, *rest, **kw):
    args = list(args)
    if str(R / "runtime/integration/input_entry.py") in args and "--manager" in args:
        args[args.index(str(R / "runtime/integration/input_entry.py"))] = str(
            R / "tests/replay_manager.py"
        )
    is_live_controller = (
        any("launch.py" in str(x) for x in args)
        and "--dry-run" not in args
        and "--verify-only" not in args
    )
    assert not is_live_controller and "--operator-live" not in args
    return native_popen(args, *rest, **kw)


sys.argv = ["teleop-wuji", "--input-check"]
with patch.object(one_command.subprocess, "Popen", launch):
    one_command.main()
