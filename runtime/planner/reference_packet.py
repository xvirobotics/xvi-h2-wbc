"""ZMQ reference packet encoder for Unitree H2 planner trajectories."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from schedule import FPS

TOPIC = b"pose"
HEADER_BYTES = 1280


def backward_root_velocity(root: np.ndarray, xyzw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame linear and angular root velocities by backward difference.

    Args:
        root: Root positions of shape ``(T, 3)``.
        xyzw: Root quaternions in ``xyzw`` order of shape ``(T, 4)``.

    Returns:
        Tuple of ``(linear_vel, angular_vel)``, each float64 of shape ``(T, 3)``,
        with frame 0 set to zero.
    """
    position = np.asarray(root, dtype=np.float32)
    quat = np.asarray(xyzw, dtype=np.float32)[:, [3, 0, 1, 2]]
    quat = quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), np.float32(1e-12))
    previous = np.concatenate([quat[:1], quat[:-1]])
    w = quat[:, :1] * previous[:, :1] + np.sum(
        quat[:, 1:] * previous[:, 1:], axis=-1, keepdims=True
    )
    v = (
        -quat[:, :1] * previous[:, 1:]
        + previous[:, :1] * quat[:, 1:]
        - np.cross(quat[:, 1:], previous[:, 1:])
    )
    sign = np.where(w < 0, np.float32(-1), np.float32(1))
    w = w * sign
    v = v * sign
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    angular = (
        v
        * (2 * np.arctan2(norm, np.maximum(w, 0)) / np.maximum(norm, np.float32(1e-12)))
        / np.float32(0.02)
    )
    linear = (position - np.concatenate([position[:1], position[:-1]])) / np.float32(0.02)
    angular[0] = 0
    linear[0] = 0
    return linear.astype(np.float64), angular.astype(np.float64)


class ReferencePacket:
    """Serializes H2 MuJoCo qpos windows into packed ZMQ reference messages."""

    def __init__(self, xml: Path, joint_order_config: Path):
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        meta = json.loads(joint_order_config.read_text())
        names = meta["joint_order"]
        if self.model.nq != 38 or meta["fps"] != 50 or len(names) != 31:
            raise ValueError("H2 XML and joint order config mismatch")
        self.columns = []
        for name in names:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"missing joint {name}")
            self.columns.append(int(self.model.jnt_qposadr[jid]))
        if len(set(self.columns)) != 31:
            raise ValueError("joint mapping is not bijective")
        self.names = names

    def encode(self, qpos: np.ndarray, first_index: int, prefix: np.ndarray | None = None) -> bytes:
        """Encode 50..100 H2 qpos frames into a ZMQ ``pose`` payload."""
        if (
            qpos.ndim != 2
            or qpos.shape[1] != 38
            or not 50 <= len(qpos) <= 100
            or not np.isfinite(qpos).all()
        ):
            raise ValueError(f"stream requires 50..100 finite H2 frames, got {qpos.shape}")
        window = qpos
        drop = 0
        if prefix is not None:
            if prefix.shape != (1, 38) or not np.isfinite(prefix).all():
                raise ValueError("velocity prefix must be one finite H2 frame")
            window = np.vstack([prefix, qpos])
            drop = 1
        n = len(qpos)
        root = window[:, :3]
        xyzw = window[:, 3:7]
        if np.max(np.abs(np.linalg.norm(xyzw, axis=1) - 1.0)) > 0.02:
            raise ValueError("reference root quaternion invalid")
        joint = window[:, self.columns]
        delta = np.diff(joint, axis=0) * FPS
        joint_vel = np.concatenate([delta, delta[-1:]])[drop:]
        lin, ang = backward_root_velocity(root, xyzw)
        lin, ang = lin[drop:], ang[drop:]
        root, xyzw, joint = root[drop:], xyzw[drop:], joint[drop:]
        arrays = [
            ("joint_pos", "f32", joint.astype("<f4")),
            ("joint_vel", "f32", joint_vel.astype("<f4")),
            ("body_quat", "f32", xyzw[:, [3, 0, 1, 2]][:, None, :].astype("<f4")),
            ("body_pos", "f32", root[:, None, :].astype("<f4")),
            ("body_lin_vel", "f32", lin[:, None, :].astype("<f4")),
            ("body_ang_vel", "f32", ang[:, None, :].astype("<f4")),
            ("frame_index", "i64", np.arange(first_index, first_index + n, dtype="<i8")),
        ]
        header = {
            "v": 5,
            "endian": "le",
            "count": n,
            "fields": [
                {"name": name, "dtype": dtype, "shape": list(arr.shape)}
                for name, dtype, arr in arrays
            ],
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode()
        if len(header_bytes) > HEADER_BYTES:
            raise ValueError("packet header exceeds 1280 bytes")
        return (
            TOPIC
            + header_bytes.ljust(HEADER_BYTES, b"\0")
            + b"".join(arr.tobytes(order="C") for _, _, arr in arrays)
        )
