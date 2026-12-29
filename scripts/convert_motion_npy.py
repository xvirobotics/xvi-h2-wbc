#!/usr/bin/env python3
"""Convert 75-D H2 reference motion .npy clips into MotionDataReader CSV folders.

Input .npy shape: (T, 75) float32/float64 at 50 Hz:
  [0:3]   root position (world XYZ, m)
  [3:7]   root quaternion (world WXYZ)
  [7:10]  root linear velocity (world XYZ, m/s)
  [10:13] root angular velocity (world XYZ, rad/s)
  [13:44] 31 joint positions (MuJoCo / H2 hardware order, rad)
  [44:75] 31 joint velocities (MuJoCo / H2 hardware order, rad/s)

Output directory layout under <out_dir>/<clip_name>/ matches C++ MotionDataReader:
  body_pos.csv, body_quat.csv, body_lin_vel.csv, body_ang_vel.csv,
  joint_pos.csv (IsaacLab order), joint_vel.csv (IsaacLab order),
  info.txt, metadata.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# Maps MuJoCo/hardware index -> IsaacLab CSV column index (matches policy_parameters.hpp)
ISAACLAB_TO_MUJOCO = [
    0,
    3,
    6,
    9,
    14,
    19,
    1,
    4,
    7,
    10,
    15,
    20,
    2,
    5,
    8,
    11,
    16,
    12,
    17,
    21,
    23,
    25,
    27,
    29,
    13,
    18,
    22,
    24,
    26,
    28,
    30,
]


def _write_csv(path: Path, header: list[str], arr: np.ndarray) -> None:
    lines = [",".join(header)]
    for row in arr:
        lines.append(",".join(f"{float(v):.9f}" for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def convert_one(npy_path: Path, out_root: Path, name: str | None = None) -> Path:
    arr = np.asarray(np.load(npy_path, allow_pickle=False), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 75 or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite (T, 75) array in {npy_path}, got {arr.shape}")
    T = arr.shape[0]
    clip = name or npy_path.stem
    dst = out_root / clip
    dst.mkdir(parents=True, exist_ok=True)

    # Normalize root quaternions (wxyz)
    quat = arr[:, 3:7].copy()
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)

    q_mj = arr[:, 13:44]
    dq_mj = arr[:, 44:75]
    q_il = np.empty_like(q_mj)
    dq_il = np.empty_like(dq_mj)
    for mj_idx, il_idx in enumerate(ISAACLAB_TO_MUJOCO):
        q_il[:, il_idx] = q_mj[:, mj_idx]
        dq_il[:, il_idx] = dq_mj[:, mj_idx]

    _write_csv(dst / "body_pos.csv", ["body_0_x", "body_0_y", "body_0_z"], arr[:, 0:3])
    _write_csv(dst / "body_quat.csv", ["body_0_w", "body_0_x", "body_0_y", "body_0_z"], quat)
    _write_csv(dst / "body_lin_vel.csv", ["body_0_x", "body_0_y", "body_0_z"], arr[:, 7:10])
    _write_csv(dst / "body_ang_vel.csv", ["body_0_x", "body_0_y", "body_0_z"], arr[:, 10:13])
    _write_csv(dst / "joint_pos.csv", [f"joint_{i}" for i in range(31)], q_il)
    _write_csv(dst / "joint_vel.csv", [f"joint_{i}" for i in range(31)], dq_il)

    (dst / "info.txt").write_text(
        f"Motion Information: {clip}\n"
        + "=" * 50
        + f"\n\njoint_pos: ({T}, 31)\njoint_vel: ({T}, 31)\n"
        + f"body_pos: ({T}, 1, 3)\nbody_quat: ({T}, 1, 4)\n",
        encoding="utf-8",
    )
    (dst / "metadata.txt").write_text(
        f"Metadata for: {clip}\n" + "=" * 30 + "\n\nBody part indexes:\n[0]\n",
        encoding="utf-8",
    )
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path, help=".npy file(s) or directory of .npy files")
    ap.add_argument(
        "--out", type=Path, default=Path("reference"), help="Output reference/ directory"
    )
    args = ap.parse_args()
    files: list[Path] = []
    for p in args.inputs:
        if p.is_dir():
            files.extend(sorted(p.glob("*.npy")))
        else:
            files.append(p)
    for f in files:
        dst = convert_one(f, args.out)
        print(f"converted {f.name} -> {dst}")


if __name__ == "__main__":
    main()
