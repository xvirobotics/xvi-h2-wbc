#!/usr/bin/env python3
"""Build a stereo rectification profile from a SENSING Astra S56C 644-byte factory EEPROM dump.
usage: gen_optics.py <eeprom.bin> <robot-tag> <hfov_deg> <out.json> [pitch_trim_deg [evidence text]]
Read the EEPROM (read-only, no sudo) in 32-byte chunks: i2ctransfer -y 3 w2@0x50 <hi> <lo> r32
pitch_trim_deg: measured left/right relative pitch residual after factory values
(split half/half between the eyes).
Layout (little endian): 0x00 header+size; 0x60 left {w,h,fx,fy,cx,cy @0x65, D @0xc5, crc @0x11c}; 0x120 module id;
0x160 right {fx.. @0x160, D @0x1c0, crc @0x217}; 0x220 R(9), T(3, mm), crc @0x280. Fisheye (Kannala-Brandt) model.
"""

import hashlib
import json
import math
import struct
import sys
import zlib

import cv2
import numpy as np


def parse(b):
    assert len(b) == 644, len(b)
    crc = {}
    for n, s, e in (("left", 0x60, 0x11C), ("right", 0x160, 0x217), ("extrinsic", 0x220, 0x280)):
        want = struct.unpack_from("<I", b, e)[0]
        assert zlib.crc32(b[s:e]) == want, f"{n} CRC mismatch"
        crc[n] = f"{want:08x}"
    assert struct.unpack_from("<2H", b, 0x60) == (2560, 1984)

    def d(o, n):
        return np.array(struct.unpack_from(f"<{n}d", b, o))

    def K(f):
        return np.array([[f[0], 0, f[2]], [0, f[1], f[3]], [0, 0, 1.0]])

    R = d(0x220, 9).reshape(3, 3)
    assert np.abs(R @ R.T - np.eye(3)).max() < 1e-6 and abs(np.linalg.det(R) - 1) < 1e-6
    return dict(
        KL=K(d(0x65, 4)),
        DL=d(0xC5, 4),
        KR=K(d(0x160, 4)),
        DR=d(0x1C0, 4),
        R=R,
        T=d(0x268, 3),
        crc=crc,
        module=b[0x120:0x129].decode("ascii", "replace"),
        sha=hashlib.sha256(b).hexdigest(),
    )


def build(b, tag, hfov, trim=0.0, evidence=""):
    p = parse(b)
    W, H = 2560, 1984
    RL, RR = cv2.fisheye.stereoRectify(
        p["KL"],
        p["DL"],
        p["KR"],
        p["DR"],
        (W, H),
        p["R"],
        p["T"].reshape(3, 1),
        cv2.CALIB_ZERO_DISPARITY,
    )[:2]
    Rm = cv2.Rodrigues(np.array([math.radians(trim) / 2, 0.0, 0.0]))[0]
    RL, RR = (Rm @ RL, Rm.T @ RR) if trim else (RL, RR)
    f = W / 2 / math.tan(math.radians(hfov / 2))

    def eye(K, D, R):
        return {"K": K.tolist(), "D": D.tolist(), "R": R.tolist()}

    s8 = p["sha"][:8]
    return {
        "schema": "robot.stereo-calibration/1",
        "calibration_id": f"{tag}-s56c-eeprom-{s8}-{hfov:g}deg"
        + (f"-trim{trim:.3f}" if trim else ""),
        "model": "fisheye",
        "input_size": [W, H],
        "output_size": [W, H],
        "rectified_K": [[f, 0.0, (W - 1) / 2], [0.0, f, (H - 1) / 2], [0.0, 0.0, 1.0]],
        "left": eye(p["KL"], p["DL"], RL),
        "right": eye(p["KR"], p["DR"], RR),
        "provenance": {
            "origin": "device-measured" if trim else "factory-eeprom",
            "camera_model": "SENSING Astra S56C (VB1940, BR24H128 I2C 3@0x50)",
            "device_ids": {
                "left": f"{tag}-sensor0-eeprom-{p['sha'][:12]}-L",
                "right": f"{tag}-sensor1-eeprom-{p['sha'][:12]}-R",
            },
            "evidence": f"Double-read verified 644B EEPROM sha256={p['sha']}, module={p['module']}, CRC32={p['crc']}, HFOV={hfov:.1f}deg"  # noqa: E501
            + (f", relative pitch trim {trim:.3f}deg" if trim else "")
            + (f", {evidence}" if evidence else ""),
        },
    }


if __name__ == "__main__":
    b = open(sys.argv[1], "rb").read()
    json.dump(
        build(
            b,
            sys.argv[2],
            float(sys.argv[3]),
            float(sys.argv[5]) if len(sys.argv) > 5 else 0.0,
            " ".join(sys.argv[6:]),
        ),
        open(sys.argv[4], "w"),
        indent=2,
    )
