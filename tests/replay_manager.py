"""Exercise the real manager against the previous PICO capture, with scripted operator buttons."""

import gzip
import json
import math
from pathlib import Path
import runpy
import sys
import time
import types


class Replay(types.ModuleType):
    def __init__(self):
        super().__init__("xrobotoolkit_sdk")
        self.start = None
        self.tick = -1
        self.raw = "{}"
        self.inits = 0
        self.buttons_start = None
        with gzip.open(Path(__file__).with_name("input.jsonl.gz"), "rt") as f:
            packets = [json.loads(row)["value"] for row in f]
        self.controller = [v for v in packets if v["Input"] == 1]
        self.hands = [
            v
            for v in packets
            if v["Input"] == 2
            and all(v["Hand"][s + "Hand"]["isActive"] == 1 for s in ("left", "right"))
        ]

    def init(self):
        self.inits += 1
        assert self.inits == 1

    def close(self):
        print("REPLAY_SINGLE_XR", self.inits, flush=True)

    def is_body_data_available(self):
        return True

    def get_input_snapshot_json(self):
        now = time.monotonic()
        if self.start is None:
            self.start = now
        t = now - self.start
        idx = math.floor(t * 68)
        if idx == self.tick:
            return self.raw
        self.tick = idx
        t = now - self.buttons_start if self.buttons_start is not None else -1.0
        samples = self.hands if 5.3 <= t < 10.0 else self.controller
        v = (
            samples[(idx - int(5.3 * 68)) % len(samples)]
            if samples is self.hands
            else samples[idx % len(samples)]
        )
        v["timeStampNs"] = 1_000_000_000_000 + round(idx * 1e9 / 68)
        for side, c in v["Controller"].items():
            c.update(
                dict(
                    axisX=0.0,
                    axisY=0.0,
                    grip=0.0,
                    trigger=0.0,
                    menuButton=False,
                    axisClick=False,
                    primaryButton=False,
                    secondaryButton=False,
                )
            )
            if 1.1 < t < 1.55 or 13.5 < t < 14.2:
                c["primaryButton"] = c["secondaryButton"] = True
            if 2.2 < t < 2.55 or 12.35 < t < 12.75:
                c["primaryButton"] = True
            if side == "right" and (3.6 < t < 4.9 or 11.35 < t < 11.6):
                c["trigger"] = 1.0
        self.raw = json.dumps(
            dict(seq=idx + 1, received_monotonic_ns=time.monotonic_ns(), value=v),
            separators=(",", ":"),
        )
        return self.raw


replay = Replay()
sys.modules["xrobotoolkit_sdk"] = replay
from live_integration import ManagerGate

original_init = ManagerGate.__init__


def initialize_gate(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    replay.buttons_start = time.monotonic()


ManagerGate.__init__ = initialize_gate
runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "runtime/integration/input_entry.py"),
    run_name="__main__",
)
