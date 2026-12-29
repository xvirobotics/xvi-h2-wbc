#!/usr/bin/env python3
"""Read the factory calibration (644 bytes) of the H2Plus head camera, SENSING Astra S56C. Read-only, no sudo.

  python3 scripts/read_stereo_eeprom.py ~/.config/xvi-teleop/stereo-eeprom.bin

Works whether or not the camera driver is loaded. Reads twice and checks the three CRC-32 values in the data.
"""

import hashlib
import pathlib
import struct
import subprocess
import sys
import zlib

BUS, ADDR, SIZE = "3", "0x50", 644
CRC_BLOCKS = {"left": (0x60, 0x11C), "right": (0x160, 0x217), "extrinsic": (0x220, 0x280)}


def read_once():
    data = b""
    for off in range(0, SIZE, 32):
        n = min(32, SIZE - off)
        cmd = ["i2ctransfer", "-y", BUS, f"w2@{ADDR}", hex(off >> 8), hex(off & 255), f"r{n}"]
        data += bytes(int(x, 16) for x in subprocess.check_output(cmd, text=True).split())
    return data


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    a, b = read_once(), read_once()
    if a != b or len(a) != SIZE:
        sys.exit("FAIL: two reads differ; do not use this data")
    for name, (start, end) in CRC_BLOCKS.items():
        if zlib.crc32(a[start:end]) != struct.unpack_from("<I", a, end)[0]:
            sys.exit(f"FAIL: {name} CRC mismatch (different camera model or damaged data)")
    if sys.argv[1] != "-":
        out = pathlib.Path(sys.argv[1]).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(a)
    print("OK", hashlib.sha256(a).hexdigest())


if __name__ == "__main__":
    main()
