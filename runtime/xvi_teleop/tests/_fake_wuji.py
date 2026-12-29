"""Fake wuji_sdk 2026.11.9 Wuji Hand 2 for offline hand-safety tests (no hardware).

Models a position-mode hand: when enabled, measured q follows the last command.
Records enable/disable/emergency_stop/send events with monotonic timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import threading
import time
from typing import Any


class FakeControlMode(IntEnum):
    Idle = 0
    Position = 2


@dataclass
class _Header:
    seq: int
    timestamp_us: int


@dataclass
class _JointState:
    nid: int
    position: float
    velocity: float = 0.0
    effort: float = 0.0


@dataclass
class _StatusWord:
    ext_state: int


@dataclass
class _JointDiag:
    nid: int
    error_code_current: int
    status_word: _StatusWord


@dataclass
class FakeJointCommand:
    position: float
    velocity: float = 0.0
    effort: float = 0.0


class _Prop:
    def __init__(self, value: Any) -> None:
        self.value = value

    def get(self) -> Any:
        return self.value

    def set(self, value: Any) -> None:
        self.value = value


class _Sub:
    """Each read_new() drain sees exactly one fresh frame, then None."""

    def __init__(self, make_frame) -> None:
        self._make = make_frame
        self._seq = 0
        self._give = True
        self.closed = False

    def recv(self) -> Any:
        if not self._give:
            self._give = True
            return None
        self._give = False
        self._seq += 1
        return self._make(self._seq)

    def close(self) -> None:
        self.closed = True


class FakeWujiHand2:
    @staticmethod
    def nid_to_joint_index(nid: int) -> int:
        return nid - 1

    def __init__(self, sn: str, side: str, *, q0: float = 0.05) -> None:
        self.info = type("Info", (), {"serial_number": sn, "firmware_version": "3.2.1"})()
        self.side = side
        self.mode = _Prop(FakeControlMode.Idle)
        self.effort = _Prop([2.0] * 20)
        self.q = [q0] * 20
        self.enabled = False
        self.disconnected = True
        self.fault_code = 0
        self.events: list[tuple[str, float]] = []
        self.commands: list[tuple[float, list[float]]] = []
        self.enabled_at_command: list[bool] = []
        self._lock = threading.Lock()

    # --- SDK surface -------------------------------------------------------
    def handedness(self) -> _Prop:
        return _Prop(self.side)

    def control_mode(self) -> _Prop:
        return self.mode

    def effort_limit(self) -> _Prop:
        return self.effort

    def get(self, resource: str) -> float:
        if resource.endswith("/soft_limit_enabled"):
            return 1
        if resource.endswith("/soft_pos_min"):
            return -1.0
        if resource.endswith("/soft_pos_max"):
            return 1.5
        raise KeyError(resource)

    def _state(self, seq: int) -> Any:
        with self._lock:
            q = list(self.q)
        joints = [_JointState(nid=i + 1, position=q[i]) for i in range(20)]
        return type("S", (), {"header": _Header(seq, seq * 1000), "joints": joints})()

    def _diag(self, seq: int) -> Any:
        ext = 2 if self.enabled else 1
        joints = [_JointDiag(i + 1, self.fault_code, _StatusWord(ext_state=ext)) for i in range(20)]
        return type("D", (), {"header": _Header(seq, seq * 1000), "joints": joints})()

    def joint_states(self) -> Any:
        return type("St", (), {"subscribe": lambda _s: _Sub(self._state)})()

    def joint_diagnostics(self) -> Any:
        return type("Dg", (), {"subscribe": lambda _s: _Sub(self._diag)})()

    def joint_command(self) -> Any:
        hand = self

        class _Pub:
            def send(self, cmds: list[FakeJointCommand]) -> None:
                q = [float(c.position) for c in cmds]
                with hand._lock:
                    hand.commands.append((time.monotonic(), q))
                    hand.enabled_at_command.append(hand.enabled)
                    if hand.enabled:
                        hand.q = q

            def close(self) -> None:
                pass

        return type("Cmd", (), {"publish": lambda _s: _Pub()})()

    def enable(self) -> None:
        self.enabled = True
        self.events.append(("enable", time.monotonic()))

    def disable(self) -> None:
        self.enabled = False
        self.events.append(("disable", time.monotonic()))

    def emergency_stop(self) -> None:
        self.enabled = False
        self.events.append(("estop", time.monotonic()))

    def disconnect(self) -> None:
        self.disconnected = True

    # --- helpers -----------------------------------------------------------
    def count(self, name: str) -> int:
        return sum(1 for e in self.events if e[0] == name)


class FakeManager:
    def __init__(self, hands: dict[str, FakeWujiHand2], connect_delay_s: float = 0.0) -> None:
        self.hands = hands
        self.connect_delay_s = connect_delay_s
        self.connect_calls = 0

    def connect(self, sn: str, device_name: str) -> FakeWujiHand2:
        self.connect_calls += 1
        time.sleep(self.connect_delay_s)
        hand = self.hands.get(sn)
        if hand is None:
            raise RuntimeError("Device not found")
        hand.disconnected = False
        return hand


FAKE_SDK = type(
    "FakeWujiSdk",
    (),
    {
        "WujiHand2": FakeWujiHand2,
        "ControlMode": FakeControlMode,
        "JointCommand": FakeJointCommand,
    },
)()
