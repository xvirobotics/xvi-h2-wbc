#!/usr/bin/env python3
"""Motor-free read-only Wuji2 hand discovery & probe helper.

Never changes control mode, effort limits, or enable state.
Run with the teleop Python env:
  $(python3 runtime/cli/host.py XVI_TELEOP_PYTHON) scripts/probe_wuji_hand.py
"""

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("WUJI_TELEMETRY_DISABLE", "1")

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from runtime.cli import host as X  # noqa: E402

for p in (R / "runtime/hands", R / "runtime/hands/src", X.wuji_pkg_dir()):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import wuji_sdk as sdk  # noqa: E402

from hand_backend import HandBackend  # noqa: E402


def check_usb_permissions() -> list[dict]:
    """Inspect any connected 0483:2000 USB devices in sysfs for r/w access."""
    found = []
    sys_usb = Path("/sys/bus/usb/devices")
    if not sys_usb.is_dir():
        return found
    for dev in sorted(sys_usb.iterdir()):
        vid_p, pid_p = dev / "idVendor", dev / "idProduct"
        if not (vid_p.is_file() and pid_p.is_file()):
            continue
        vid = vid_p.read_text().strip().lower()
        pid = pid_p.read_text().strip().lower()
        if (vid, pid) != ("0483", "2000"):
            continue
        bus = int((dev / "busnum").read_text().strip())
        num = int((dev / "devnum").read_text().strip())
        node = Path(f"/dev/bus/usb/{bus:03d}/{num:03d}")
        serial = (dev / "serial").read_text().strip() if (dev / "serial").is_file() else ""
        found.append(
            {
                "sysfs": str(dev),
                "node": str(node),
                "serial": serial,
                "readable": os.access(node, os.R_OK),
                "writable": os.access(node, os.W_OK),
            }
        )
    return found


def main() -> None:
    print(f"wuji_sdk loaded from: {sdk.__file__}")
    print(f"configured XVI_WUJI_RIGHT_SN = {X.WUJI_RIGHT_SN}")
    print(f"configured XVI_WUJI_LEFT_SN  = {X.WUJI_LEFT_SN}")

    usb_nodes = check_usb_permissions()
    print(f"\nUSB 0483:2000 devices in sysfs: {len(usb_nodes)}")
    for item in usb_nodes:
        print(" ", json.dumps(item, ensure_ascii=False))
        if not (item["readable"] and item["writable"]):
            print(
                "  [WARN] Missing USB r/w permission! Install udev rule:\n"
                "    sudo cp scripts/99-wujihand-usb.rules /etc/udev/rules.d/ && "
                "sudo udevadm control --reload-rules && sudo udevadm trigger"
            )

    mgr = sdk.SdkManager.instance()
    devs = mgr.scan()
    print(f"\nSdkManager.scan() found {len(devs)} device(s):")
    for d in devs:
        print(f"  sn={d.sn!r} type={d.device_type} transport={d.transport_type} addr={d.address!r}")

    hands = [d for d in devs if d.device_type == sdk.DeviceType.WujiHand2]
    if not hands:
        print(
            "\nNo Wuji Hand 2 discovered yet (plug USB + power on hand, ensure udev rule installed)."
        )
        return

    for d in hands:
        print(f"\nProbing Wuji Hand 2 sn={d.sn} (read-only, motor-free)...")
        h = mgr.connect(sn=d.sn, device_name=f"probe_{d.sn}")
        try:
            side = h.handedness().get()
        finally:
            h.disconnect()
        profile = R / "runtime/hands" / f"bounds_{side}.json"
        b = HandBackend(mgr, d.sn, side, profile, sdk)
        try:
            receipt = b.probe()
        finally:
            b.close()
        configured = X.WUJI_RIGHT_SN if side == "right" else X.WUJI_LEFT_SN
        receipt["matches_configured_sn"] = d.sn == configured
        receipt["configured_sn"] = configured
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
        if d.sn != configured:
            key = "XVI_WUJI_RIGHT_SN" if side == "right" else "XVI_WUJI_LEFT_SN"
            print(
                f"\n[ACTION] Update host.env with:\n  {key}={d.sn}\n"
                f"  (or pass {key}={d.sn} before ./h2wbc teleop wuji live --hands {side})"
            )


if __name__ == "__main__":
    main()
