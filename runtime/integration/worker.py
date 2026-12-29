"""One selected Wuji2 on the common snapshot stream. Never opens PICO."""

import argparse
import json
import os
from pathlib import Path
import signal
import time

from hand_follow import ROOT, SERIALS, Gesture, TracedHand, TrackingLost, run, sdk
from stream import Receiver


class Released(RuntimeError):
    pass


class Session:
    def __init__(self, side):
        self.side = side
        self.receiver = Receiver(os.environ["WUJI_STREAM"])
        self.stop_path = Path(os.environ["WUJI_RUN"]) / "STOP"
        self.stopping = False
        self.parent = int(os.environ["WUJI_PARENT_PID"])
        self.epoch = -1
        self.raw = None
        self.value = {}
        self.gesture = Gesture(side, self.packet)

    def stop(self, *_):
        self.stopping = True

    def packet(self):
        rx = self.receiver
        if (
            os.getppid() != self.parent
            or self.stopping
            or self.stop_path.exists()
            or not rx.poll()
            or rx.epoch != self.epoch
        ):
            raise Released("hand authorization released or input interrupted")
        if self.raw is not rx.raw:
            self.value = json.loads(rx.raw)
            self.raw = rx.raw
        return self.value

    def shadow(self):
        count = 0
        last_seq = -1
        try:
            while True:
                q = self.gesture.read(allow_gap=True)
                if q is not None and self.gesture.seq != last_seq:
                    last_seq = self.gesture.seq
                    count += 1
                    if count == 1:
                        print(
                            f"SHADOW_TARGET {self.side} epoch={self.epoch} seq={last_seq} joints={q.size}",
                            flush=True,
                        )
                time.sleep(0.008)
        finally:
            print(f"SHADOW_END {self.side} epoch={self.epoch} targets={count}", flush=True)

    def live(self):
        b = TracedHand(
            sdk.SdkManager.instance(),
            SERIALS[self.side],
            self.side,
            ROOT / f"bounds_{self.side}.json",
            sdk,
        )
        try:
            self.packet()
            run(b, self.gesture, self.side, True)
        finally:
            try:
                was_armed = b.armed
                receipt = b.stop(emergency=False)
                if was_armed and not receipt["stop_confirmed"]:
                    receipt = b.stop(emergency=True)
                if receipt["errors"]:
                    raise OSError(f"hand stop or parameter restore unconfirmed: {receipt}")
                b.restore_control_mode()
                print(
                    f"HAND_RELEASED {self.side} epoch={self.epoch} armed={was_armed} receipt={receipt}",
                    flush=True,
                )
            finally:
                try:
                    if b.publisher is not None:
                        b.publisher.close()
                    b.states.sub.close()
                    b.diags.sub.close()
                finally:
                    try:
                        b.hand.disconnect()
                    finally:
                        b.save_trace(True, b.stop_receipt)

    def loop(self, live):
        signal.signal(signal.SIGINT, self.stop)
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGHUP, self.stop)
        print(f'HAND_WAIT {self.side} mode={"live" if live else "shadow"}', flush=True)
        faulted = None
        ever_faulted = False
        retry = False
        while os.getppid() == self.parent and not self.stopping and not self.stop_path.exists():
            if not self.receiver.poll() or (
                self.epoch == self.receiver.epoch and (not retry or faulted)
            ):
                time.sleep(0.008)
                continue
            if self.epoch != self.receiver.epoch:
                self.epoch = self.receiver.epoch
                faulted = None  # a new authorization retries a faulted hand (e.g. not found)
            retry = False
            self.gesture.reset()
            try:
                if live:
                    self.live()
                else:
                    self.shadow()
            except Released as exc:
                print(
                    f"HAND_IDLE {self.side} {exc}; hold right trigger again to re-authorize.",
                    flush=True,
                )
            except TrackingLost as exc:
                # Authority is still held by the gate: re-engage automatically once
                # this hand is tracked again for 0.5 s (blend from measured pose).
                print(
                    f"HAND_LOST {self.side} {exc}; hand released, will auto-reengage after 0.5 s in view.",
                    flush=True,
                )
                retry = True
                time.sleep(0.2)
            except Exception as exc:
                msg = str(exc).lower()
                is_fatal_hw = any(
                    k in msg
                    for k in (
                        "device requires stop",
                        "firmware 3.0.0",
                        "torque limit readback mismatch",
                        "original control mode restore mismatch",
                    )
                )
                is_recoverable = (not is_fatal_hw) and any(
                    k in msg
                    for k in (
                        "outside selected model limits",
                        "invalid readback",
                        "disconnected",
                        "heartbeat",
                        "timed out",
                        "timeout",
                        "unavailable",
                    )
                )
                if is_recoverable and not self.stopping and not self.stop_path.exists():
                    print(
                        f"HAND_RECOVER {self.side} {exc!r}; safely released, retrying in 1 s (body unaffected).",
                        flush=True,
                    )
                    retry = True
                    time.sleep(1.0)
                else:
                    faulted = repr(exc)
                    ever_faulted = True
                    print(
                        f"HAND_FAULT {self.side} {exc!r}: hand disabled for this cycle "
                        "(body unaffected); hold right trigger to retry.",
                        flush=True,
                    )
        self.receiver.socket.close(0)
        return 3 if ever_faulted else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=SERIALS)
    ap.add_argument("--operator-live", action="store_true")
    args = ap.parse_args()
    raise SystemExit(Session(args.side).loop(args.operator_live))
