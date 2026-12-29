"""Pure-NumPy Unitree H2 31-DOF kinematics, analytical L/R mirror, and batched FK.

Zero PyTorch dependency; matches ``H2Rig.fk_mujoco`` bit-accurately for ONNX deployment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Exact reflection across XZ plane (y -> -y) in canonical 31-DOF MJCF joint order.
MIRROR_PERM = np.array(
    [
        6,
        7,
        8,
        9,
        10,
        11,  # left leg <- right leg
        0,
        1,
        2,
        3,
        4,
        5,  # right leg <- left leg
        12,
        13,
        14,
        15,
        16,  # waist + head
        24,
        25,
        26,
        27,
        28,
        29,
        30,  # left arm <- right arm
        17,
        18,
        19,
        20,
        21,
        22,
        23,  # right arm <- left arm
    ],
    dtype=np.int64,
)

MIRROR_SIGN = np.array(
    [
        1,
        -1,
        -1,
        1,
        -1,
        1,  # left leg
        1,
        -1,
        -1,
        1,
        -1,
        1,  # right leg
        -1,
        -1,
        1,
        1,
        -1,  # waist yaw(-), roll(-), pitch(+), head pitch(+), yaw(-)
        1,
        -1,
        -1,
        1,
        -1,
        1,
        -1,  # left arm
        1,
        -1,
        -1,
        1,
        -1,
        1,
        -1,  # right arm
    ],
    dtype=np.float64,
)

NUM_ROBOT_BODIES = 32


def wrap_angle(a: np.ndarray | float) -> np.ndarray | float:
    """Wrap radians into ``[-pi, pi)``."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def quat_xyzw_to_yaw(q: np.ndarray) -> np.ndarray:
    """Extract heading yaw around ``+Z`` from ``xyzw`` quaternion(s)."""
    q = np.asarray(q, dtype=np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w * z)
    return np.arctan2(fy, fx)


def rp_yaw_to_quat_xyzw(
    roll: np.ndarray | float, pitch: np.ndarray | float, yaw: np.ndarray | float
) -> np.ndarray:
    """Compose ``Rz(yaw) * Ry(pitch) * Rx(roll)`` into ``xyzw`` quaternion(s)."""
    r = np.asarray(roll, dtype=np.float64)
    p = np.asarray(pitch, dtype=np.float64)
    y = np.asarray(yaw, dtype=np.float64)
    cr, sr = np.cos(0.5 * r), np.sin(0.5 * r)
    cp, sp = np.cos(0.5 * p), np.sin(0.5 * p)
    cy, sy = np.cos(0.5 * y), np.sin(0.5 * y)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return np.stack([qx, qy, qz, qw], axis=-1)


def mirror_dof(dof: np.ndarray) -> np.ndarray:
    """Exact left-right mirror of 31-DOF MJCF joint angles."""
    dof = np.asarray(dof, dtype=np.float64)
    return dof[..., MIRROR_PERM] * MIRROR_SIGN


def mirror_quat_xyzw(q: np.ndarray) -> np.ndarray:
    """Exact mirror across XZ plane (``y -> -y``) for ``xyzw`` quaternion(s)."""
    q = np.asarray(q, dtype=np.float64).copy()
    q[..., 0] = -q[..., 0]
    q[..., 2] = -q[..., 2]
    return q


def mirror_qpos_xyzw(qpos: np.ndarray) -> np.ndarray:
    """Exact left-right mirror of 38D H2 ``qpos`` (``[pos(3), xyzw(4), dof(31)]``)."""
    out = np.asarray(qpos, dtype=np.float64).copy()
    out[..., 1] = -out[..., 1]
    out[..., 3:7] = mirror_quat_xyzw(out[..., 3:7])
    out[..., 7:38] = mirror_dof(out[..., 7:38])
    return out


def _quat_wxyz_to_matrix_np(q: np.ndarray) -> np.ndarray:
    """Convert WXYZ quaternion(s) ``(..., 4)`` to rotation matrices ``(..., 3, 3)``."""
    n = np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    q = q / n
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack(
        (
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ),
        axis=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def load_h2_rig_arrays(npz_path: Path | str) -> dict[str, np.ndarray]:
    """Load pre-extracted H2 rigid-body kinematics constants from ``h2_rig_params.npz``."""
    with np.load(Path(npz_path), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def fk_mujoco_np(qpos_xyzw: np.ndarray, rig_arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Exact pure-NumPy FK for 36 H2 joints (32 bodies + 4 foot sole sites) in MuJoCo Z-up.

    Args:
        qpos_xyzw: ``(..., 38)`` array ``[root_pos(3), root_quat_xyzw(4), dof(31)]``.
        rig_arrays: Dict loaded from ``h2_rig_params.npz``.

    Returns:
        ``p_mj`` of shape ``(..., 36, 3)`` in float64.
    """
    q = np.asarray(qpos_xyzw, dtype=np.float32)
    root_p = q[..., :3]
    root_r = _quat_wxyz_to_matrix_np(q[..., [6, 3, 4, 5]])
    dofs = q[..., 7:38]

    jnt_axis = rig_arrays["jnt_axis"].astype(np.float32)
    body_pos = rig_arrays["body_pos"].astype(np.float32)
    body_rot = rig_arrays["body_rot"].astype(np.float32)
    parents = rig_arrays["parents"].tolist()
    foot_site_parents = rig_arrays["foot_site_parents"].tolist()
    foot_site_offsets = rig_arrays["foot_site_offsets"].astype(np.float32)

    half = 0.5 * dofs
    q_hinge = np.concatenate((np.cos(half)[..., None], np.sin(half)[..., None] * jnt_axis), axis=-1)
    r_hinge = _quat_wxyz_to_matrix_np(q_hinge)
    r_local = body_rot[1:] @ r_hinge

    positions = [root_p]
    rotations = [root_r]
    for j in range(1, NUM_ROBOT_BODIES):
        p_idx = parents[j]
        pos_j = positions[p_idx] + np.einsum("...ij,j->...i", rotations[p_idx], body_pos[j])
        rot_j = rotations[p_idx] @ r_local[..., j - 1, :, :]
        positions.append(pos_j)
        rotations.append(rot_j)

    for s_idx, p_idx in enumerate(foot_site_parents):
        pos_s = positions[p_idx] + np.einsum(
            "...ij,j->...i", rotations[p_idx], foot_site_offsets[s_idx]
        )
        positions.append(pos_s)

    return np.stack(positions, axis=-2).astype(np.float64)
