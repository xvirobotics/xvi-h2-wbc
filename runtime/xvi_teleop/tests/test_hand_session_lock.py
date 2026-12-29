"""Wuji2 single-owner lock (shared with ./h2wbc teleop wuji live) and reconnect backoff."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

from xvi_teleop.core.clock import ManualClock
from xvi_teleop.core.config import HandsConfig, HandSideConfig
from xvi_teleop.hands import service as hs
from xvi_teleop.hands.service import DualHandSupervisor, Wuji2HandAdapter


def _cfg(serial: str = "") -> HandsConfig:
    return HandsConfig(
        enabled=True,
        left=HandSideConfig(enabled=True, serial=serial),
        right=HandSideConfig(enabled=True, serial=serial),
    )


class _CountingAdapter(Wuji2HandAdapter):
    """Real adapter type (so the lock applies) that never touches hardware."""

    def __init__(self, side: str, config: HandSideConfig) -> None:
        super().__init__(side, config)
        self.attempts = 0

    def connect(self) -> bool:
        self.attempts += 1
        self._last_error = f"{self.side} hand not present"
        return False


def test_teleop_wuji_lock_blocks_xvi_hands(tmp_path: Path, monkeypatch) -> None:
    lock_path = tmp_path / "wuji.lock"
    monkeypatch.setenv("XVI_WUJI_SESSION_LOCK", str(lock_path))
    # Simulate ./h2wbc teleop wuji live holding the hands.
    with open(lock_path, "ab") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = _cfg()
        left = _CountingAdapter("left", cfg.left)
        right = _CountingAdapter("right", cfg.right)
        sup = DualHandSupervisor(
            cfg, left_adapter=left, right_adapter=right, clock=ManualClock(), threaded_io=False
        )
        status = sup.connect_all()
        assert status == {"left": False, "right": False}
        assert left.attempts == 0 and right.attempts == 0  # never reached the USB/SDK layer
        tel = sup.step(None)
        assert not tel.left.online and not tel.right.online
        sup.close()
    # Once released, xvi_teleop may own the hands, and holds the lock until close().
    clk = ManualClock()
    cfg = _cfg()
    left = _CountingAdapter("left", cfg.left)
    right = _CountingAdapter("right", cfg.right)
    sup = DualHandSupervisor(
        cfg, left_adapter=left, right_adapter=right, clock=clk, threaded_io=False
    )
    sup.connect_all()
    assert left.attempts == 1 and right.attempts == 1
    fd = os.open(str(lock_path), os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise AssertionError(
                "./h2wbc teleop wuji could take the hands while xvi_teleop owns them"
            )
        except BlockingIOError:
            pass
        sup.close()
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # released on close()
    finally:
        os.close(fd)


def test_offline_hand_reconnect_is_backed_off(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("XVI_WUJI_SESSION_LOCK", str(tmp_path / "wuji.lock"))
    clk = ManualClock(monotonic_ns=1_000_000_000)
    cfg = _cfg()
    left = _CountingAdapter("left", cfg.left)
    right = _CountingAdapter("right", cfg.right)
    sup = DualHandSupervisor(
        cfg, left_adapter=left, right_adapter=right, clock=clk, threaded_io=False
    )
    sup.connect_all()
    for _ in range(50):  # 1 s of 50 Hz ticks
        clk.advance_ms(20)
        sup.step(None)
    assert left.attempts == 1 and right.attempts == 1
    clk.advance_ns(hs.RECONNECT_BACKOFF_NS)
    sup.step(None)
    assert left.attempts == 2 and right.attempts == 2
    sup.close()


def test_default_hand_lock_matches_host_config(monkeypatch) -> None:
    """Ensure CLI host defaults and xvi_teleop hand service share the exact same lock path."""
    import sys

    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from runtime.cli import host as host_cfg

    monkeypatch.delenv("XVI_WUJI_SESSION_LOCK", raising=False)
    assert hs._wuji_session_lock_path() == Path(host_cfg.DEFAULTS["XVI_WUJI_SESSION_LOCK"])
