# Modified by XVI Robotics from NVIDIA GR00T-WholeBodyControl (Apache-2.0).
"""Zero-PyTorch Pure-ONNX H2 Locomotion Planner.

Drop-in production planner for Unitree H2 Jetson AGX Thor (runs in system Python +
``.deps/planner`` using only ``numpy``, ``scipy``, ``mujoco``, and ``onnxruntime``).
Standalone NumPy/ONNX Runtime 3-stage MaskGIT inference with zero-snap
startup from ``initial_hold_h2.csv``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from kinematics import (
    fk_mujoco_np,
    load_h2_rig_arrays,
    mirror_qpos_xyzw,
    quat_xyzw_to_yaw,
    rp_yaw_to_quat_xyzw,
    wrap_angle,
)
from pivot_ik import H2HumanPivotGenerator
from ref_bank import H2FullCycleBank

# 7-tap zero-phase low-pass FIR filter (NVIDIA MotionBricks / GR00T-WholeBodyControl) for 30 Hz root pos.
ROOT_POSITION_FILTER = np.array(
    [-0.0465, 0.0639, 0.2827, 0.3998, 0.2827, 0.0639, -0.0465], dtype=np.float64
)
MODEL_SAMPLE_RATE = 30.0
MODEL_BOUNDARY_FRAMES = 3
JOINT_ANGLE_FADE_SECONDS = 0.30
MIN_TOKENS = 6
MAX_TOKENS = 16


def _quadratic_fade_weight(u: float) -> float:
    """Official H2 Locomotion Planner smooth quadratic fade from 1.0 at u=0 to 0.0 at u>=1."""
    u = min(max(float(u), 0.0), 1.0)
    return 1.0 - 2.0 * u * u if u < 0.5 else 2.0 * (1.0 - u) ** 2


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def _quat_inv_xyzw(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., :3] = -out[..., :3]
    return out


def _quat_slerp_xyzw(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = q0 / max(float(np.linalg.norm(q0)), 1e-8)
    q1 = q1 / max(float(np.linalg.norm(q1)), 1e-8)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9999:
        out = (1.0 - alpha) * q0 + alpha * q1
        return out / max(float(np.linalg.norm(out)), 1e-8)
    theta = math.acos(min(1.0, dot))
    s0 = math.sin((1.0 - alpha) * theta) / math.sin(theta)
    s1 = math.sin(alpha * theta) / math.sin(theta)
    return s0 * q0 + s1 * q1


def _transform_qpos_xy_yaw(qpos: np.ndarray, tx: float, ty: float, yaw: float) -> np.ndarray:
    out = qpos.copy()
    c, s = math.cos(yaw), math.sin(yaw)
    x = out[..., 0].copy()
    y = out[..., 1].copy()
    out[..., 0] = c * x - s * y + tx
    out[..., 1] = s * x + c * y + ty
    qz = np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64)
    out[..., 3:7] = _quat_mul_xyzw(qz, out[..., 3:7])
    return out


def _inv_transform_qpos_xy_yaw(qpos: np.ndarray, tx: float, ty: float, yaw: float) -> np.ndarray:
    out = qpos.copy()
    c, s = math.cos(-yaw), math.sin(-yaw)
    dx = out[..., 0] - tx
    dy = out[..., 1] - ty
    out[..., 0] = c * dx - s * dy
    out[..., 1] = s * dx + c * dy
    qz = np.array([0.0, 0.0, math.sin(-0.5 * yaw), math.cos(-0.5 * yaw)], dtype=np.float64)
    out[..., 3:7] = _quat_mul_xyzw(qz, out[..., 3:7])
    return out


@dataclass
class PlannerState:
    """Complete serializable snapshot of ``H2LocomotionOnnxPlanner`` for branching/splicing."""

    history_30: np.ndarray
    raw_clip_30: np.ndarray
    current_clip_30: np.ndarray
    current_contacts_30: np.ndarray
    last_raw_50: np.ndarray
    last_pose_50: np.ndarray
    playback_time: float
    time_since_replan: float
    last_cmd_sig: tuple[int, float, float, float] | None
    record_accum_t: float
    last_flip: bool = False
    phase_parity: int = 0
    is_pivot_chunk: bool = False
    pivot_turn_sign: float = 0.0
    is_strafe_chunk: bool = False
    strafe_sign: float = 0.0
    is_settle_chunk: bool = False
    generation_count: int = 0
    has_moved: bool = False

    def copy(self) -> "PlannerState":
        return PlannerState(
            history_30=self.history_30.copy(),
            raw_clip_30=self.raw_clip_30.copy(),
            current_clip_30=self.current_clip_30.copy(),
            current_contacts_30=self.current_contacts_30.copy(),
            last_raw_50=self.last_raw_50.copy(),
            last_pose_50=self.last_pose_50.copy(),
            playback_time=self.playback_time,
            time_since_replan=self.time_since_replan,
            last_cmd_sig=self.last_cmd_sig,
            record_accum_t=self.record_accum_t,
            last_flip=self.last_flip,
            phase_parity=self.phase_parity,
            is_pivot_chunk=self.is_pivot_chunk,
            pivot_turn_sign=self.pivot_turn_sign,
            is_strafe_chunk=self.is_strafe_chunk,
            strafe_sign=self.strafe_sign,
            is_settle_chunk=self.is_settle_chunk,
            generation_count=self.generation_count,
            has_moved=self.has_moved,
        )


@dataclass
class PlannerConfig:
    lead_seconds: float = 0.933
    allowed_tokens: tuple[int, ...] = (7, 8, 9, 10, 11, 12)
    allowed_tokens_walk: tuple[int, ...] = (8, 9)
    allowed_tokens_stop: tuple[int, ...] = (7, 8)
    allowed_tokens_pivot: tuple[int, ...] = (9, 10)
    transition_early_frames: int = 6
    pivot_early_frames: int = 1
    strafe_early_frames: int = 2
    settle_early_frames: int = 1
    overlap_crossfade_frames: int = 5
    stance_slip_lock_alpha: float = 0.55
    use_fullcycle_ref_bank: bool = True
    replan_min_interval_s: float = 0.14
    replan_vel_thr: float = 0.14
    replan_angle_deg_thr: float = 15.0
    max_yaw_per_chunk_walk_deg: float = 32.0
    max_yaw_per_chunk_pivot_deg: float = 30.0
    pivot_fresh_yaw_thr_deg: float = 4.0
    max_vel_mps: float = 1.05
    canonical_mirror_fold: bool = True
    clamp_joint_limits: bool = True
    use_root_fir_filter: bool = True
    start_fade_seconds: float = JOINT_ANGLE_FADE_SECONDS
    standard_wbc_profile: bool = True
    athletic_hold_flexed: bool = True
    strafe_mode: str = "ik"
    strafe_lat_thr: float = 0.78
    arm_swing_scale: float = 0.92
    arm_pitch_soft_cap_deg: float = 20.0
    back_arm_swing_scale: float = 0.82
    back_arm_pitch_soft_cap_deg: float = 15.0
    soft_knee_min_deg: float = 15.0
    soft_limit_margin_deg: float = 2.0
    fwd_hip_abduction_deg: float = 1.8
    min_long_walk_ankle_dy_m: float = 0.190
    swing_clearance_target_fwd_m: float = 0.100
    swing_clearance_target_bwd_m: float = 0.112
    dc_roll_bias_threshold_deg: float = 3.0
    min_knee_dist_m: float = 0.175
    min_thigh_dist_m: float = 0.175
    min_ankle_dist_m: float = 0.175
    min_cross_ankle_dist_m: float = 0.200
    min_wrist_hip_dist_m: float = 0.155


class _TrtSessionShim:
    """ORT-compatible TensorRT GPU runner backed by build/libh2wbc_planner_trt.so."""

    def __init__(self, lib_path: Path, engine_path: Path) -> None:
        # Match scripts/prepare.py trtexec build env so TensorRT Myelin accepts the cached FP16 plan.
        os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
        lib = ctypes.CDLL(str(lib_path))
        lib.h2wbc_planner_trt_create.argtypes = [ctypes.c_char_p]
        lib.h2wbc_planner_trt_create.restype = ctypes.c_void_p
        lib.h2wbc_planner_trt_destroy.argtypes = [ctypes.c_void_p]
        lib.h2wbc_planner_trt_destroy.restype = None
        lib.h2wbc_planner_trt_infer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.h2wbc_planner_trt_infer.restype = ctypes.c_int
        handle = lib.h2wbc_planner_trt_create(str(engine_path).encode("utf-8"))
        if not handle:
            raise RuntimeError(f"failed to load TensorRT engine: {engine_path}")
        self._lib = lib
        self._handle = handle
        self._pq = np.empty((1, 64, 38), dtype=np.float32)
        self._pn = np.empty((1,), dtype=np.int32)
        self._pc = np.empty((1, 64, 4), dtype=np.float32)

    def run(self, _output_names, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        cq = np.ascontiguousarray(feed["context_qpos"], dtype=np.float32)
        tq = np.ascontiguousarray(feed["target_qpos"], dtype=np.float32)
        hg = np.ascontiguousarray(feed["has_global_root_values"], dtype=np.int32)
        hl = np.ascontiguousarray(feed["has_local_root_values"], dtype=np.int32)
        hp = np.ascontiguousarray(feed["has_local_poses"], dtype=np.int32)
        at = np.ascontiguousarray(feed["allowed_pred_num_tokens"], dtype=np.int32)
        rc = self._lib.h2wbc_planner_trt_infer(
            self._handle,
            cq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            tq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            hg.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            hl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            hp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            at.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._pq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._pn.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._pc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"h2wbc_planner_trt_infer failed with code {rc}")
        return [self._pq.copy(), self._pn.copy(), self._pc.copy()]

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            try:
                lib.h2wbc_planner_trt_destroy(handle)
            except Exception:
                pass
            self._handle = None


def _try_trt_session(onnx_path: Path) -> tuple[_TrtSessionShim | None, str | None]:
    env_lib = os.environ.get("H2WBC_PLANNER_TRT_LIB", "").strip()
    lib_path = (
        Path(env_lib)
        if env_lib
        else Path(__file__).resolve().parents[2] / "build/libh2wbc_planner_trt.so"
    )
    env_eng = os.environ.get("H2WBC_PLANNER_TRT_ENGINE", "").strip()
    if env_eng:
        eng_path = Path(env_eng)
    else:
        cand_fp16 = onnx_path.with_suffix(".fp16.trt")
        cand_trt = onnx_path.with_suffix(".trt")
        eng_path = cand_fp16 if cand_fp16.is_file() else cand_trt
    if not (lib_path.is_file() and eng_path.is_file()):
        return None, f"missing TRT artifact (lib={lib_path.is_file()}, engine={eng_path.is_file()})"
    try:
        return _TrtSessionShim(lib_path, eng_path), None
    except Exception as exc:
        return None, str(exc)


def _select_ort_session(
    onnx_path: Path,
    provider: str = "auto",
    intra_threads: int = 4,
):
    """Create TensorRT GPU or ONNX Runtime session with safe provider fallback."""
    req = provider.strip().lower()
    if req in ("auto", "trt", "tensorrt"):
        trt_sess, trt_err = _try_trt_session(onnx_path)
        if trt_sess is not None:
            return trt_sess, "TensorRTExecutionProvider"
        if req in ("trt", "tensorrt"):
            raise RuntimeError(f"TensorRT H2 Planner session requested but unavailable: {trt_err}")
        if trt_err and not trt_err.startswith("missing TRT artifact"):
            print(
                f"[onnx_planner] WARN: TensorRT unavailable ({trt_err}), falling back to ORT",
                file=sys.stderr,
                flush=True,
            )

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(intra_threads))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    avail = ort.get_available_providers()
    if req == "cuda" and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif req == "auto" and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
    active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    return sess, active


class H2LocomotionOnnxPlanner:
    """Zero-PyTorch real-time H2 Locomotion Planner + H2HumanPivotGenerator online planner."""

    def __init__(
        self,
        asset_dir: Path | str,
        h2_xml_path: Path | str,
        cfg: PlannerConfig | None = None,
        onnx_path: Path | str | None = None,
        ort_provider: str | None = None,
        intra_threads: int | None = None,
    ):
        self.cfg = cfg or PlannerConfig()
        # Optional runtime profile override:
        #   H2WBC_PLANNER_PROFILE=standard (default): tuned knee/clearance/IK-strafe profile for H2 WBC
        #   H2WBC_PLANNER_PROFILE=native: pure H2 Locomotion Planner ONNX kinematics for raw kinematics capture
        env_profile = os.environ.get("H2WBC_PLANNER_PROFILE", "").strip().lower()
        if env_profile == "native":
            self.cfg.standard_wbc_profile = False
            self.cfg.strafe_mode = "native"
            self.cfg.soft_knee_min_deg = 7.5
            self.cfg.fwd_hip_abduction_deg = 0.0
        elif env_profile == "standard":
            self.cfg.standard_wbc_profile = True
        env_hold = os.environ.get("H2WBC_PLANNER_HOLD_MODE", "").strip().lower()
        if env_hold == "neutral":
            self.cfg.athletic_hold_flexed = False
        elif env_hold == "flexed":
            self.cfg.athletic_hold_flexed = True
        env_strafe = os.environ.get("H2WBC_PLANNER_STRAFE_MODE", "").strip().lower()
        if env_strafe in ("ik", "native"):
            self.cfg.strafe_mode = env_strafe
        self.mb_profile = "standard" if self.cfg.standard_wbc_profile else "native"
        asset_dir = Path(asset_dir)
        model_path = (
            Path(onnx_path) if onnx_path is not None else asset_dir / "h2_locomotion_planner.onnx"
        )
        if not model_path.is_file():
            raise FileNotFoundError(f"missing H2 Locomotion Planner ONNX model: {model_path}")

        req_provider = ort_provider or os.environ.get("H2WBC_PLANNER_ORT_PROVIDER", "auto")
        req_threads = (
            int(intra_threads)
            if intra_threads is not None
            else int(os.environ.get("H2WBC_PLANNER_ORT_THREADS", "4"))
        )
        self.session, self.ort_provider = _select_ort_session(
            model_path, provider=req_provider, intra_threads=req_threads
        )
        self.rig_arrays = load_h2_rig_arrays(asset_dir / "h2_rig_params.npz")
        self.neutral_stand_qpos = np.load(asset_dir / "neutral_stand_qpos.npy").astype(np.float64)
        if self.neutral_stand_qpos.shape != (38,):
            raise ValueError(f"invalid neutral_stand_qpos shape: {self.neutral_stand_qpos.shape}")
        self.init_hold_qpos = self.neutral_stand_qpos.copy()

        self.ref_bank = H2FullCycleBank(asset_dir / "h2_ref_bank.npz", self.neutral_stand_qpos)
        self.pivot_gen = H2HumanPivotGenerator(
            self.neutral_stand_qpos,
            xml_path=h2_xml_path,
            athletic_hold_flexed=self.cfg.athletic_hold_flexed,
        )
        self.hold_stand_qpos = (
            self.pivot_gen.athletic_stand_qpos.copy()
            if self.cfg.athletic_hold_flexed
            else self.neutral_stand_qpos.copy()
        )
        self.hold = self.hold_stand_qpos.copy()

        # Runtime playback state
        self.history_30: np.ndarray = np.repeat(self.neutral_stand_qpos[None, :], 4, axis=0)
        self.raw_clip_30: np.ndarray = np.repeat(self.neutral_stand_qpos[None, :], 12, axis=0)
        self.current_clip_30: np.ndarray = np.repeat(self.neutral_stand_qpos[None, :], 12, axis=0)
        self.current_contacts_30: np.ndarray = np.ones((12, 4), dtype=np.float64)
        self.last_raw_50: np.ndarray = self.neutral_stand_qpos.copy()
        self.last_pose_50: np.ndarray = self.neutral_stand_qpos.copy()
        self.playback_time: float = 0.0
        self.time_since_replan: float = 999.0
        self.last_cmd_sig: tuple[int, float, float, float] | None = None
        self.record_accum_t: float = 0.0
        self.last_flip: bool = False
        self.phase_parity: int = 0
        self.is_pivot_chunk: bool = False
        self.pivot_turn_sign: float = 0.0
        self.is_strafe_chunk: bool = False
        self.strafe_sign: float = 0.0
        self.is_settle_chunk: bool = False
        self.generation_count: int = 0
        self.has_moved: bool = False
        self.reset()

    def reset(self, init_qpos: np.ndarray | None = None) -> None:
        if init_qpos is None:
            q = self.neutral_stand_qpos.copy()
            self.init_hold_qpos = self.neutral_stand_qpos.copy()
        else:
            q = np.asarray(init_qpos, dtype=np.float64).copy()
            self.init_hold_qpos = q.copy()
        self.history_30 = np.repeat(q[None, :], 4, axis=0)
        self.raw_clip_30 = np.repeat(q[None, :], 12, axis=0)
        self.current_clip_30 = np.repeat(q[None, :], 12, axis=0)
        self.current_contacts_30 = np.ones((12, 4), dtype=np.float64)
        self.last_raw_50 = q.copy()
        self.last_pose_50 = q.copy()
        self.playback_time = 0.0
        self.time_since_replan = 999.0
        self.last_cmd_sig = None
        self.record_accum_t = 0.0
        self.last_flip = False
        self.phase_parity = 0
        self.is_pivot_chunk = False
        self.pivot_turn_sign = 0.0
        self.is_strafe_chunk = False
        self.strafe_sign = 0.0
        self.is_settle_chunk = False
        self.generation_count = 0
        self.has_moved = False

    def _apply_soft_posture_polish(
        self,
        qpos_seq: np.ndarray,
        long_walk_weight: float = 0.0,
        back_walk_weight: float = 0.0,
        is_pivot: bool = False,
    ) -> np.ndarray:
        """Exact pure-NumPy replica of ``H2LocomotionOnnxPlanner._apply_soft_posture_polish``."""
        out = qpos_seq.copy()
        dof = out[:, 7:38]
        k5 = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)

        def _smooth1d(arr: np.ndarray) -> np.ndarray:
            if len(arr) >= 5:
                return np.convolve(np.pad(arr, 2, mode="edge"), k5, mode="valid")
            return arr

        def _softplus(x: np.ndarray) -> np.ndarray:
            return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -30.0, 20.0))))

        # 1. Upper-body uprightness (strictly L/R mirror symmetric)
        eul = Rotation.from_quat(out[:, 3:7]).as_euler("ZYX", degrees=False)
        rot_changed = False
        if is_pivot:
            eul[:, 1] *= 0.20
            eul[:, 2] *= 0.40
            rot_changed = True
            wp_ref = math.radians(1.5)
            dof[:, 14] = wp_ref + 0.22 * (dof[:, 14] - wp_ref)
            dof[:, 13] *= 0.30
        else:
            pel_roll_mean = float(np.mean(eul[:, 2]))
            wst_roll_mean = float(np.mean(dof[:, 13]))
            thr = math.radians(self.cfg.dc_roll_bias_threshold_deg)

            def _dc_excess(m_val: float) -> float:
                mag = abs(m_val)
                if mag <= thr:
                    return 0.0
                return math.copysign((mag - thr) * 0.85, m_val)

            pel_corr = _dc_excess(pel_roll_mean)
            wst_corr = _dc_excess(wst_roll_mean)
            if abs(pel_corr) > 1e-6:
                eul[:, 2] -= pel_corr
                rot_changed = True
            if abs(wst_corr) > 1e-6:
                dof[:, 13] -= wst_corr

            wp_thr = math.radians(6.5)
            wp_s = math.radians(2.0)
            wp_exc = wp_s * _softplus((dof[:, 14] - wp_thr) / wp_s)
            dof[:, 14] -= 0.60 * wp_exc

        if rot_changed:
            q_new_rot = Rotation.from_euler("ZYX", eul, degrees=False).as_quat()
            dots = (q_new_rot * out[:, 3:7]).sum(axis=-1, keepdims=True)
            out[:, 3:7] = np.where(dots < 0.0, -q_new_rot, q_new_rot)

        # 1b. Gentle straight-walk extreme-duck guard
        lw = float(np.clip(long_walk_weight, 0.0, 1.0))
        if (not is_pivot) and lw > 0.10:
            hy_thr = math.radians(10.0)
            hy_s = math.radians(2.5)
            l_hy_exc = hy_s * _softplus((dof[:, 2] - hy_thr) / hy_s)
            r_hy_exc = hy_s * _softplus((-dof[:, 8] - hy_thr) / hy_s)
            dof[:, 2] -= lw * 0.60 * l_hy_exc
            dof[:, 8] += lw * 0.60 * r_hy_exc

            hr_thr = math.radians(11.0)
            hr_s = math.radians(2.5)
            l_hr_exc = lw * 0.55 * hr_s * _softplus((dof[:, 1] - hr_thr) / hr_s)
            r_hr_exc = lw * 0.55 * hr_s * _softplus((-dof[:, 7] - hr_thr) / hr_s)
            dof[:, 1] -= l_hr_exc
            dof[:, 7] += r_hr_exc
            dof[:, 4] += 0.65 * l_hr_exc
            dof[:, 10] -= 0.65 * r_hr_exc

        # 2. Smooth arm swing scaling
        arm_ref = self.neutral_stand_qpos[7 + 17 : 7 + 31]
        delta = dof[:, 17:31] - arm_ref[None, :]
        bw = float(np.clip(back_walk_weight, 0.0, 1.0))
        a_scale = (1.0 - bw) * self.cfg.arm_swing_scale + bw * self.cfg.back_arm_swing_scale
        a_cap_deg = (
            1.0 - bw
        ) * self.cfg.arm_pitch_soft_cap_deg + bw * self.cfg.back_arm_pitch_soft_cap_deg
        cap = math.radians(a_cap_deg)
        for rel_i in (0, 7):
            delta[:, rel_i] = cap * np.tanh((a_scale * delta[:, rel_i]) / cap)
        for rel_i in (3, 10):
            delta[:, rel_i] = a_scale * delta[:, rel_i]
        dof[:, 17:31] = arm_ref[None, :] + delta
        dof[:, [21, 22, 23, 28, 29, 30]] *= 0.12

        # 3. Optional hip abduction
        if long_walk_weight > 1e-4 and self.cfg.fwd_hip_abduction_deg > 0.0:
            ab = math.radians(self.cfg.fwd_hip_abduction_deg) * float(
                np.clip(long_walk_weight, 0.0, 1.0)
            )
            dof[:, 1] += ab
            dof[:, 7] -= ab
            dof[:, 4] -= 0.75 * ab
            dof[:, 10] += 0.75 * ab
            out[:, 7:38] = np.clip(dof, self.rig_arrays["jnt_lo"], self.rig_arrays["jnt_hi"])

        # 4. 3D Body-local anti-self-collision clearance guard (pure NumPy FK)
        for _ in range(3):
            p_np = fk_mujoco_np(out, self.rig_arrays)
            d_thigh = np.linalg.norm(p_np[:, 3] - p_np[:, 9], axis=-1)
            d_knee = np.linalg.norm(p_np[:, 4] - p_np[:, 10], axis=-1)
            d_ank = np.linalg.norm(p_np[:, 6] - p_np[:, 12], axis=-1)
            d_sole = np.minimum.reduce(
                [
                    np.linalg.norm(p_np[:, 32] - p_np[:, 34], axis=-1),
                    np.linalg.norm(p_np[:, 32] - p_np[:, 35], axis=-1),
                    np.linalg.norm(p_np[:, 33] - p_np[:, 34], axis=-1),
                    np.linalg.norm(p_np[:, 33] - p_np[:, 35], axis=-1),
                ]
            )
            qxyzw = out[:, 3:7]
            yw = np.arctan2(
                2.0 * (qxyzw[:, 3] * qxyzw[:, 2] + qxyzw[:, 0] * qxyzw[:, 1]),
                1.0 - 2.0 * (qxyzw[:, 1] ** 2 + qxyzw[:, 2] ** 2),
            )
            dw = p_np[:, 6, :2] - p_np[:, 12, :2]
            c_y, s_y = np.cos(-yw), np.sin(-yw)
            dp_x = c_y * dw[:, 0] - s_y * dw[:, 1]
            dp_y = s_y * dw[:, 0] + c_y * dw[:, 1]
            dp_z = p_np[:, 6, 2] - p_np[:, 12, 2]

            if is_pivot:
                s_p = 0.015
                def_th_p = s_p * _softplus((0.165 - d_thigh) / s_p)
                def_kn_p = s_p * _softplus((0.165 - d_knee) / s_p)
                def_ft_p = s_p * _softplus((0.150 - np.minimum(d_ank, d_sole)) / s_p)
                d_hr = _smooth1d(
                    np.clip(
                        np.maximum.reduce([1.40 * def_th_p, 1.20 * def_kn_p, 1.10 * def_ft_p]),
                        0.0,
                        0.16,
                    )
                )
                if float(d_hr.max()) > 1e-4:
                    dof[:, 1] += d_hr
                    dof[:, 7] -= d_hr
                    dof[:, 4] -= 0.70 * d_hr
                    dof[:, 10] += 0.70 * d_hr
            else:
                s_d = 0.012
                def_thigh = s_d * _softplus((self.cfg.min_thigh_dist_m - d_thigh) / s_d)
                def_knee = s_d * _softplus((self.cfg.min_knee_dist_m - d_knee) / s_d)
                d_foot_unc_metric = d_ank if lw > 0.5 else np.minimum(d_ank, d_sole)
                thr_unc = self.cfg.min_ankle_dist_m if lw > 0.5 else self.cfg.min_cross_ankle_dist_m
                def_foot_unc = s_d * _softplus((thr_unc - d_foot_unc_metric) / s_d)
                def_foot_cross = s_d * _softplus(
                    (self.cfg.min_cross_ankle_dist_m - np.minimum(d_ank, d_sole)) / s_d
                )

                w_cross = 1.0 / (1.0 + np.exp(np.clip((dp_y - 0.12) / 0.035, -30.0, 30.0)))
                d_hr_unc = (1.0 - w_cross) * 1.15 * def_foot_unc
                d_hr_list = [1.60 * def_thigh, 1.35 * def_knee, d_hr_unc]
                # H2 WBC longitudinal lateral-spacing guard: prevent tightrope catwalk (dp_y -> 0)
                # in forward/backward walking so real H2 ankles never graze/clip each other.
                if self.cfg.standard_wbc_profile and lw > 0.25:
                    s_lat = 0.015
                    def_lat = (
                        lw * s_lat * _softplus((self.cfg.min_long_walk_ankle_dy_m - dp_y) / s_lat)
                    )
                    d_hr_list.append(1.15 * def_lat)
                d_hr = np.maximum.reduce(d_hr_list)
                d_hr = _smooth1d(np.clip(d_hr, 0.0, 0.20))
                if float(d_hr.max()) > 1e-4:
                    dof[:, 1] += d_hr
                    dof[:, 7] -= d_hr
                    dof[:, 4] -= 0.72 * d_hr
                    dof[:, 10] += 0.72 * d_hr

                s_x = np.tanh(dp_x / 0.045)
                d_hp = _smooth1d(np.clip(w_cross * 0.85 * def_foot_cross * s_x, -0.15, 0.15))
                w_l_up = 1.0 / (1.0 + np.exp(np.clip(-dp_z / 0.015, -30.0, 30.0)))
                d_kn_l = _smooth1d(np.clip(w_cross * 0.80 * def_foot_cross * w_l_up, 0.0, 0.18))
                d_kn_r = _smooth1d(
                    np.clip(w_cross * 0.80 * def_foot_cross * (1.0 - w_l_up), 0.0, 0.18)
                )
                if (
                    float(np.max(np.abs(d_hp))) > 1e-4
                    or float(max(d_kn_l.max(), d_kn_r.max())) > 1e-4
                ):
                    dof[:, 0] -= d_hp + 0.55 * d_kn_l
                    dof[:, 6] += d_hp - 0.55 * d_kn_r
                    dof[:, 3] += d_kn_l
                    dof[:, 9] += d_kn_r
                    dof[:, 5] += 0.65 * d_hp - 0.45 * d_kn_l
                    dof[:, 11] -= 0.65 * d_hp + 0.45 * d_kn_r

            s_w = 0.012
            wh_thr = 0.175 if is_pivot else self.cfg.min_wrist_hip_dist_m
            d_wl = np.minimum(
                np.linalg.norm(p_np[:, 24] - p_np[:, 2], axis=-1),
                np.linalg.norm(p_np[:, 24] - p_np[:, 3], axis=-1),
            )
            d_wr = np.minimum(
                np.linalg.norm(p_np[:, 31] - p_np[:, 8], axis=-1),
                np.linalg.norm(p_np[:, 31] - p_np[:, 9], axis=-1),
            )
            d_srl = _smooth1d(np.clip(1.6 * s_w * _softplus((wh_thr - d_wl) / s_w), 0.0, 0.20))
            d_srr = _smooth1d(np.clip(1.6 * s_w * _softplus((wh_thr - d_wr) / s_w), 0.0, 0.20))
            dof[:, 18] += d_srl
            dof[:, 25] -= d_srr
            out[:, 7:38] = np.clip(dof, self.rig_arrays["jnt_lo"], self.rig_arrays["jnt_hi"])

        # 5. Soft knee minimum floor (kinematically coupled hip_pitch/knee/ankle_pitch in standard mode
        #    so adding athletic knee flexion keeps the shoe sole level instead of tilting toes down!)
        k_floor = math.radians(self.cfg.soft_knee_min_deg)
        k_soft = math.radians(4.0 if self.cfg.standard_wbc_profile else 3.0)
        for hp_idx, k_idx, ap_idx in ((0, 3, 5), (6, 9, 11)):
            x = (dof[:, k_idx] - k_floor) / k_soft
            k_new = k_floor + k_soft * _softplus(x)
            dk = k_new - dof[:, k_idx]
            dof[:, k_idx] = k_new
            if self.cfg.standard_wbc_profile:
                dof[:, hp_idx] -= 0.50 * dk
                dof[:, ap_idx] -= 0.50 * dk

        # 6. Soft all-31-joint limit cushion
        margin = math.radians(self.cfg.soft_limit_margin_deg)
        s = math.radians(1.5)
        lo_safe = self.rig_arrays["jnt_lo"].astype(np.float64) + margin
        hi_safe = self.rig_arrays["jnt_hi"].astype(np.float64) - margin
        q_j = lo_safe[None, :] + s * _softplus((dof - lo_safe[None, :]) / s)
        dof[:, :] = hi_safe[None, :] - s * _softplus((hi_safe[None, :] - q_j) / s)
        out[:, 7:38] = np.clip(dof, self.rig_arrays["jnt_lo"], self.rig_arrays["jnt_hi"])

        # 7. Exact smooth pelvis-Z ground-contact guard
        p_old = fk_mujoco_np(qpos_seq, self.rig_arrays)
        p_new = fk_mujoco_np(out, self.rig_arrays)
        z_old = p_old[:, 32:36, 2].min(axis=-1)
        z_new = p_new[:, 32:36, 2].min(axis=-1)
        dz = _smooth1d(
            (z_old - z_new) + np.maximum(0.0, -z_old) * 0.85 - np.maximum(0.0, z_old - 0.006) * 0.85
        )
        out[:, 2] += dz
        return out

    def _apply_stance_foot_lock(self, qpos_seq: np.ndarray, contacts_seq: np.ndarray) -> np.ndarray:
        """Contact-weighted horizontal anti-slip root lock (pure NumPy FK)."""
        alpha = float(self.cfg.stance_slip_lock_alpha)
        if alpha <= 1e-4 or len(qpos_seq) < 3:
            return qpos_seq
        out = qpos_seq.copy()
        sole = fk_mujoco_np(out, self.rig_arrays)[:, 32:36, :]  # (T, 4, 3)

        z_mid = 0.5 * (sole[:-1, :, 2] + sole[1:, :, 2])
        c_mid = 0.5 * (contacts_seq[:-1] + contacts_seq[1:])
        w_z = 1.0 / (1.0 + np.exp(np.clip((z_mid - 0.024) / 0.005, -30.0, 30.0)))
        w_c = 1.0 / (1.0 + np.exp(np.clip((0.45 - c_mid) / 0.10, -30.0, 30.0)))
        w_s = w_z * w_c
        w_sum = np.sum(w_s, axis=-1, keepdims=True)

        d_sole_xy = sole[1:, :, :2] - sole[:-1, :, :2]
        slip_xy = np.sum(w_s[:, :, None] * d_sole_xy, axis=1) / np.maximum(w_sum, 1e-4)
        w_act = np.clip(w_sum, 0.0, 1.0)
        corr_xy = np.clip(w_act * alpha * slip_xy, -0.015, 0.015)

        if len(corr_xy) >= 5:
            k5 = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
            for ax in range(2):
                corr_xy[:, ax] = np.convolve(
                    np.pad(corr_xy[:, ax], 2, mode="edge"), k5, mode="valid"
                )
        out[1:, :2] -= np.cumsum(corr_xy, axis=0)
        return out

    def _sample_array_30(self, clip: np.ndarray, t_sec: float) -> np.ndarray:
        """C1-smooth Catmull-Rom cubic Hermite 30 Hz -> 50 Hz resampling."""
        N = len(clip)
        u = max(0.0, min(t_sec * MODEL_SAMPLE_RATE, float(N - 1)))
        i1 = int(math.floor(u))
        i2 = min(i1 + 1, N - 1)
        a = u - i1
        if i1 == i2 or a < 1e-6:
            return clip[i1].copy()
        i0 = max(0, i1 - 1)
        i3 = min(N - 1, i2 + 1)
        p0, p1, p2, p3 = clip[i0], clip[i1], clip[i2], clip[i3]
        a2 = a * a
        a3 = a2 * a
        out = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * a
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * a2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * a3
        )
        out[3:7] = _quat_slerp_xyzw(p1[3:7], p2[3:7], a)
        if self.cfg.clamp_joint_limits:
            out[7:38] = np.clip(out[7:38], self.rig_arrays["jnt_lo"], self.rig_arrays["jnt_hi"])
        return out

    def _sample_clip_30(self, t_sec: float) -> tuple[np.ndarray, np.ndarray]:
        out = self._sample_array_30(self.current_clip_30, t_sec)
        N = len(self.current_contacts_30)
        u = max(0.0, min(t_sec * MODEL_SAMPLE_RATE, float(N - 1)))
        i0 = int(math.floor(u))
        i1 = min(i0 + 1, N - 1)
        a = u - i0
        cnt = (1.0 - a) * self.current_contacts_30[i0] + a * self.current_contacts_30[i1]
        return out, cnt

    def _apply_swing_clearance_boost(
        self,
        qpos_seq: np.ndarray,
        contacts_seq: np.ndarray,
        long_walk_weight: float,
        back_walk_weight: float,
    ) -> np.ndarray:
        """Contact-guided coupled swing-foot clearance boost for H2 WBC WBC.

        Eliminates shallow 0-3 cm start-step & backward-step floor scuffing while preserving
        exact C0 continuity at frame 0 (frame 0 is never modified) and exact stance grounding.
        """
        if (not self.cfg.standard_wbc_profile) or len(qpos_seq) < 5 or long_walk_weight <= 0.15:
            return qpos_seq
        out = qpos_seq.copy()
        n = len(out)
        k5 = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)

        def _sm(arr: np.ndarray) -> np.ndarray:
            return (
                np.convolve(np.pad(arr, 2, mode="edge"), k5, mode="valid") if len(arr) >= 5 else arr
            )

        p = fk_mujoco_np(out, self.rig_arrays)
        z_l = p[:, 32:34, 2].min(axis=-1)
        z_r = p[:, 34:36, 2].min(axis=-1)

        c_l = np.clip(contacts_seq[:n, 0:2].mean(axis=-1), 0.0, 1.0)
        c_r = np.clip(contacts_seq[:n, 2:4].mean(axis=-1), 0.0, 1.0)
        # Active single-support swing envelope for each foot
        w_l = _sm(np.clip((1.0 - c_l) * np.clip(c_r + 0.15, 0.0, 1.0), 0.0, 1.0))
        w_r = _sm(np.clip((1.0 - c_r) * np.clip(c_l + 0.15, 0.0, 1.0), 0.0, 1.0))

        # Preserve exact C0 continuity at frame 0 (ramp 0 -> 1 over frames 0..2)
        ramp = np.ones(n, dtype=np.float64)
        ramp[0] = 0.0
        if n > 1:
            ramp[1] = 0.35
        if n > 2:
            ramp[2] = 0.75
        w_l *= ramp
        w_r *= ramp

        lw = float(np.clip(long_walk_weight, 0.0, 1.0))
        bw = float(np.clip(back_walk_weight, 0.0, 1.0))
        z_tgt = (
            1.0 - bw
        ) * self.cfg.swing_clearance_target_fwd_m + bw * self.cfg.swing_clearance_target_bwd_m

        cur_clear_l = np.maximum(0.0, z_l - z_r)
        cur_clear_r = np.maximum(0.0, z_r - z_l)
        def_l = np.maximum(0.0, z_tgt * w_l - cur_clear_l) * w_l * lw
        def_r = np.maximum(0.0, z_tgt * w_r - cur_clear_r) * w_r * lw

        # ~3.4 rad knee lift per meter of sole height deficit on H2 (~0.42 m thigh/shank)
        d_sw_l = _sm(np.clip(3.4 * def_l, 0.0, 0.42)) * ramp
        d_sw_r = _sm(np.clip(3.4 * def_r, 0.0, 0.42)) * ramp
        if float(max(d_sw_l.max(), d_sw_r.max())) <= 1e-4:
            return qpos_seq

        dof = out[:, 7:38]
        # Coupled lift: flex knee, flex hip forward (lifted straight up), slight dorsiflexion (toe up!)
        dof[:, 3] += d_sw_l
        dof[:, 0] -= 0.62 * d_sw_l
        dof[:, 5] -= 0.38 * d_sw_l

        dof[:, 9] += d_sw_r
        dof[:, 6] -= 0.62 * d_sw_r
        dof[:, 11] -= 0.38 * d_sw_r

        if self.cfg.clamp_joint_limits:
            out[:, 7:38] = np.clip(dof, self.rig_arrays["jnt_lo"], self.rig_arrays["jnt_hi"])

        # Re-ground pelvis Z smoothly without disturbing frame 0
        p_new = fk_mujoco_np(out, self.rig_arrays)
        z_old_min = np.minimum(z_l, z_r)
        z_new_min = p_new[:, 32:36, 2].min(axis=-1)
        dz = _sm(z_old_min - z_new_min) * ramp
        out[:, 2] += dz
        return out

    @property
    def playback_duration(self) -> float:
        if self.is_pivot_chunk:
            early = self.cfg.pivot_early_frames
        elif self.is_strafe_chunk:
            early = self.cfg.strafe_early_frames
        elif self.is_settle_chunk:
            early = self.cfg.settle_early_frames
        else:
            early = self.cfg.transition_early_frames
        end_frame = max(1, len(self.current_clip_30) - 1 - early)
        return end_frame / MODEL_SAMPLE_RATE

    @property
    def time_to_transition(self) -> float:
        return max(0.0, self.playback_duration - self.playback_time)

    def _build_root_target_canon(
        self,
        context_canon: np.ndarray,
        mode: int,
        target_vel_mps: float,
        move_dir_canon: np.ndarray,
        face_yaw_canon: float,
    ) -> tuple[np.ndarray, float, bool]:
        dt = 1.0 / MODEL_SAMPLE_RATE
        v_cur = (context_canon[3, :2] - context_canon[0, :2]) * (MODEL_SAMPLE_RATE / 3.0)
        v_mag = float(target_vel_mps) if mode != 0 else 0.0
        v_cmd = move_dir_canon[:2] * v_mag

        use_pose_cond = False
        if v_mag < 0.05:
            max_yaw = math.radians(self.cfg.max_yaw_per_chunk_pivot_deg)
            yaw_goal = float(np.clip(face_yaw_canon, -max_yaw, max_yaw))
            v_cur_mag = float(np.linalg.norm(v_cur))
            if v_cur_mag > 0.08 or abs(yaw_goal) < math.radians(8.0):
                T_lead = 0.733
                if v_cur_mag > 0.08:
                    d_brake = min(0.24, 0.28 * v_cur_mag)
                    disp = (v_cur / v_cur_mag) * d_brake
                else:
                    disp = np.zeros(2, dtype=np.float64)
                if abs(yaw_goal) < math.radians(10.0):
                    yaw_goal = 0.0
                v_end = np.zeros(2, dtype=np.float64)
                wz_end = 0.0
                tgt = self.ref_bank.idle_4.copy()
                use_pose_cond = bool(self.cfg.use_fullcycle_ref_bank)
            else:
                T_lead = float(np.clip(abs(yaw_goal) / 0.88, 0.78, 1.02))
                disp = np.zeros(2, dtype=np.float64)
                v_end = np.zeros(2, dtype=np.float64)
                wz_end = yaw_goal / T_lead
                tgt = self.ref_bank.idle_4.copy()
                use_pose_cond = bool(self.cfg.use_fullcycle_ref_bank)
        else:
            max_yaw = math.radians(self.cfg.max_yaw_per_chunk_walk_deg)
            yaw_goal = float(np.clip(face_yaw_canon, -max_yaw, max_yaw))
            v_cur_mag = float(np.linalg.norm(v_cur))
            # Rotate movement vector into end-of-chunk heading frame so forward+turn selects
            # clean straight-forward RefBank gait (not diagonal crab-walk) and traces a smooth arc.
            cy_g, sy_g = math.cos(-yaw_goal), math.sin(-yaw_goal)
            mv_end = np.array(
                [
                    cy_g * float(move_dir_canon[0]) - sy_g * float(move_dir_canon[1]),
                    sy_g * float(move_dir_canon[0]) + cy_g * float(move_dir_canon[1]),
                ],
                dtype=np.float64,
            )
            is_sharp_switch = (v_cur_mag > 0.25) and (
                float(np.dot(v_cur, v_cmd)) / max(v_cur_mag * v_mag, 1e-6) < 0.25
            )
            T_lead = self.cfg.lead_seconds
            if (
                (not is_sharp_switch)
                and abs(yaw_goal) > math.radians(5.0)
                and abs(float(mv_end[0])) > 0.70
            ):
                # Circular-arc midpoint chord for silky forward/backward + turn
                chord_yaw = 0.5 * yaw_goal
                sgn_arc = 1.0 if float(mv_end[0]) >= 0.0 else -1.0
                v_arc = 0.25 * v_cur_mag + 0.75 * v_mag
                disp = (sgn_arc * v_arc * T_lead) * np.array(
                    [math.cos(chord_yaw), math.sin(chord_yaw)], dtype=np.float64
                )
                v_end = (sgn_arc * v_mag) * np.array(
                    [math.cos(yaw_goal), math.sin(yaw_goal)], dtype=np.float64
                )
            else:
                v_avg = (
                    (0.30 * v_cur + 0.70 * v_cmd)
                    if is_sharp_switch
                    else (0.20 * v_cur + 0.80 * v_cmd)
                )
                disp = v_avg * T_lead
                v_end = v_cmd
            wz_end = yaw_goal / T_lead if abs(yaw_goal) > math.radians(5.0) else 0.0

            if self.cfg.use_fullcycle_ref_bank:
                base = self.ref_bank.select_target_window(context_canon, mv_end, v_mag, T_lead)
                w_mv = min(1.0, v_mag / 0.38)
                if w_mv < 0.999:
                    tgt = (1.0 - w_mv) * self.ref_bank.idle_4 + w_mv * base
                    for k in range(4):
                        tgt[k, 3:7] = _quat_slerp_xyzw(
                            self.ref_bank.idle_4[k, 3:7], base[k, 3:7], w_mv
                        )
                else:
                    tgt = base.copy()
                use_pose_cond = True
            else:
                tgt = self.ref_bank.idle_4.copy()
                tgt[:, 2] = float(np.clip(context_canon[3, 2], 0.96, 1.05))
                use_pose_cond = False

        for k in range(4):
            off_t = (k - 3) * dt
            xy = disp + v_end * off_t
            yk = wrap_angle(yaw_goal + wz_end * off_t)
            tgt[k, 0] = xy[0]
            tgt[k, 1] = xy[1]
            if use_pose_cond:
                dy = yk - float(quat_xyzw_to_yaw(tgt[k, 3:7]))
                tgt[k, 3:7] = _transform_qpos_xy_yaw(tgt[k : k + 1], 0.0, 0.0, dy)[0, 3:7]
            else:
                tgt[k, 3:7] = rp_yaw_to_quat_xyzw(0.0, 0.0, yk)
        return tgt, T_lead, use_pose_cond

    def _seam_blend_ik_clip(
        self, world_clip: np.ndarray, p_ref: np.ndarray, fade_frames: float = 3.5
    ) -> np.ndarray:
        """Hermite seam-blend opening frames of an IK clip from ``p_ref`` with exact sole grounding."""
        out = world_clip.copy()
        n_p = len(out)
        dp0 = p_ref[:3] - out[0, :3]
        q_err = _quat_mul_xyzw(p_ref[3:7], _quat_inv_xyzw(out[0, 3:7]))
        if q_err[3] < 0.0:
            q_err = -q_err
        q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        dd0 = p_ref[7:38] - out[0, 7:38]
        fade_p = min(fade_frames, 0.35 * max(1, n_p - 1))
        for f in range(n_p):
            u = min(1.0, float(f) / max(fade_p, 1.0))
            w_f = (1.0 - u) * (1.0 - u) * (1.0 + 2.0 * u)
            out[f, :3] += dp0 * w_f
            out[f, 3:7] = _quat_mul_xyzw(_quat_slerp_xyzw(q_id, q_err, w_f), out[f, 3:7])
            out[f, 7:38] += dd0 * w_f
            if f < 6:
                self.pivot_gen._set_xyzw(out[f])
                zl, zr = self.pivot_gen._sole_z_min()
                out[f, 2] -= min(zl, zr)
        if self.cfg.clamp_joint_limits:
            out[:, 7:38] = np.clip(
                out[:, 7:38], self.rig_arrays["jnt_lo"], self.rig_arrays["jnt_hi"]
            )
        return out

    def generate_segment(
        self,
        mode: int,
        target_vel_mps: float,
        movement_direction: np.ndarray,
        facing_direction: np.ndarray,
        force_settle: bool = False,
    ) -> None:
        """Generate a new 30 Hz motion segment via ONNX Runtime, Pivot/Strafe/Settle IK, or IDLE hold."""
        eff_vel = (
            0.0
            if (int(mode) == 0 or float(target_vel_mps) < 0.0)
            else min(float(target_vel_mps), self.cfg.max_vel_mps)
        )
        eff_mode = 0 if eff_vel < 0.05 else int(mode)

        ref = self.history_30[3]
        align_tx, align_ty = float(ref[0]), float(ref[1])
        align_yaw = float(quat_xyzw_to_yaw(ref[3:7]))
        ctx_canon = _inv_transform_qpos_xy_yaw(self.history_30, align_tx, align_ty, align_yaw)

        mv = np.asarray(movement_direction[:2], dtype=np.float64)
        mv_n = float(np.linalg.norm(mv))
        mv = mv / mv_n if mv_n > 1e-6 else np.array([math.cos(align_yaw), math.sin(align_yaw)])
        fc = np.asarray(facing_direction[:2], dtype=np.float64)
        fc_n = float(np.linalg.norm(fc))
        fc = fc / fc_n if fc_n > 1e-6 else np.array([math.cos(align_yaw), math.sin(align_yaw)])

        c, s = math.cos(-align_yaw), math.sin(-align_yaw)
        mv_canon = np.array([c * mv[0] - s * mv[1], s * mv[0] + c * mv[1]], dtype=np.float64)
        fc_canon = np.array([c * fc[0] - s * fc[1], s * fc[0] + c * fc[1]], dtype=np.float64)
        face_yaw_canon = float(math.atan2(fc_canon[1], fc_canon[0]))

        v_cur_c = (ctx_canon[3, :2] - ctx_canon[0, :2]) * (MODEL_SAMPLE_RATE / 3.0)
        wz_cur_c = wrap_angle(
            float(quat_xyzw_to_yaw(ctx_canon[3, 3:7])) - float(quat_xyzw_to_yaw(ctx_canon[0, 3:7]))
        ) * (MODEL_SAMPLE_RATE / 3.0)
        v_lin_cur = float(np.linalg.norm(v_cur_c))
        is_moving = (v_lin_cur > 0.08) or (abs(wz_cur_c) > 0.08)
        is_asymmetric = (
            float(np.max(np.abs(ctx_canon[3, 7:38] - mirror_qpos_xyzw(ctx_canon[3])[7:38]))) > 0.02
        )
        piv_yaw_thr = math.radians(2.5 if self.is_pivot_chunk else self.cfg.pivot_fresh_yaw_thr_deg)
        is_pure_idle = (eff_mode == 0 or eff_vel < 0.05) and (
            (abs(face_yaw_canon) < piv_yaw_thr)
            or (force_settle and abs(face_yaw_canon) <= math.radians(14.0))
        )
        is_calm_rest = is_pure_idle and (not is_moving) and (not is_asymmetric)

        # Clean grounded IK settle when releasing stick from Pivot or Strafe IK
        if is_pure_idle and (self.is_pivot_chunk or self.is_strafe_chunk or force_settle):
            p_ref = self.last_pose_50
            p_tx, p_ty = float(p_ref[0]), float(p_ref[1])
            p_yaw = float(quat_xyzw_to_yaw(p_ref[3:7]))
            fc_p = np.array(
                [
                    math.cos(-p_yaw) * fc[0] - math.sin(-p_yaw) * fc[1],
                    math.sin(-p_yaw) * fc[0] + math.cos(-p_yaw) * fc[1],
                ],
                dtype=np.float64,
            )
            fy_p = float(math.atan2(fc_p[1], fc_p[0]))
            start_c = _inv_transform_qpos_xy_yaw(p_ref[None, :], p_tx, p_ty, p_yaw)[0]
            set_canon, set_cnt = self.pivot_gen.generate_settle_canon(start_c, target_yaw_rad=fy_p)
            set_world = _transform_qpos_xy_yaw(set_canon, p_tx, p_ty, p_yaw)
            set_world = self._seam_blend_ik_clip(set_world, p_ref, fade_frames=4.5)
            self.raw_clip_30 = set_world
            self.current_clip_30 = set_world
            self.current_contacts_30 = set_cnt
            self.is_pivot_chunk = False
            self.pivot_turn_sign = 0.0
            self.is_strafe_chunk = False
            self.strafe_sign = 0.0
            self.is_settle_chunk = True
            self.playback_time = 0.0
            self.time_since_replan = 0.0
            self.generation_count += 1
            return

        # Dead-still zero-jitter idle hold once velocity settled OR right after settle landing
        if is_pure_idle and ((not is_moving) or self.is_settle_chunk):
            hx, hy = float(self.last_pose_50[0]), float(self.last_pose_50[1])
            hyaw = float(quat_xyzw_to_yaw(self.last_pose_50[3:7]))
            hold_base = self.init_hold_qpos if (not self.has_moved) else self.hold_stand_qpos
            hold_world = _transform_qpos_xy_yaw(hold_base[None, :], hx, hy, hyaw)[0]
            N_hold = 30
            raw_hold = np.empty((N_hold, 38), dtype=np.float64)
            pol_hold = np.empty((N_hold, 38), dtype=np.float64)
            settle_f = 12
            for f in range(N_hold):
                u = min(1.0, float(f) / float(settle_f))
                a = u * u * (3.0 - 2.0 * u)
                raw_hold[f, :3] = (1.0 - a) * self.last_raw_50[:3] + a * hold_world[:3]
                raw_hold[f, 3:7] = _quat_slerp_xyzw(self.last_raw_50[3:7], hold_world[3:7], a)
                raw_hold[f, 7:38] = (1.0 - a) * self.last_raw_50[7:38] + a * hold_world[7:38]
                pol_hold[f, :3] = (1.0 - a) * self.last_pose_50[:3] + a * hold_world[:3]
                pol_hold[f, 3:7] = _quat_slerp_xyzw(self.last_pose_50[3:7], hold_world[3:7], a)
                pol_hold[f, 7:38] = (1.0 - a) * self.last_pose_50[7:38] + a * hold_world[7:38]
            self.raw_clip_30 = raw_hold
            self.current_clip_30 = pol_hold
            self.current_contacts_30 = np.ones((N_hold, 4), dtype=np.float64)
            self.is_pivot_chunk = False
            self.pivot_turn_sign = 0.0
            self.is_strafe_chunk = False
            self.strafe_sign = 0.0
            self.is_settle_chunk = False
            self.playback_time = 0.0
            self.time_since_replan = 0.0
            self.generation_count += 1
            return

        flip = False
        if self.cfg.canonical_mirror_fold:
            v_lat = float(mv_canon[1]) * (eff_vel if eff_mode != 0 else 0.0)
            if v_lat < -1e-5:
                flip = True
            elif v_lat > 1e-5:
                flip = False
            elif face_yaw_canon < -1e-4:
                flip = True
            elif face_yaw_canon > 1e-4:
                flip = False
            elif is_moving or is_asymmetric:
                flip = bool(self.last_flip)
            else:
                flip = False
        self.last_flip = flip

        if flip:
            ctx_in = mirror_qpos_xyzw(ctx_canon)
            mv_in = np.array([mv_canon[0], -mv_canon[1]], dtype=np.float64)
            fy_in = -face_yaw_canon
        else:
            ctx_in = ctx_canon
            mv_in = mv_canon
            fy_in = face_yaw_canon

        # High-cadence sole-grounded alternating-foot in-place pivot
        allow_pivot = self.is_pivot_chunk or self.is_settle_chunk or (v_lin_cur <= 0.16)
        if (eff_vel < 0.05) and allow_pivot and (abs(face_yaw_canon) >= piv_yaw_thr):
            p_ref = self.last_pose_50
            p_tx, p_ty = float(p_ref[0]), float(p_ref[1])
            p_yaw = float(quat_xyzw_to_yaw(p_ref[3:7]))
            fc_p = np.array(
                [
                    math.cos(-p_yaw) * fc[0] - math.sin(-p_yaw) * fc[1],
                    math.sin(-p_yaw) * fc[0] + math.cos(-p_yaw) * fc[1],
                ],
                dtype=np.float64,
            )
            fy_p = float(math.atan2(fc_p[1], fc_p[0]))
            p_flip = fy_p < -1e-4 if self.cfg.canonical_mirror_fold else False
            self.last_flip = p_flip
            start_c = _inv_transform_qpos_xy_yaw(p_ref[None, :], p_tx, p_ty, p_yaw)[0]
            if p_flip:
                start_c = mirror_qpos_xyzw(start_c)
                fy_use = -fy_p
            else:
                fy_use = fy_p

            piv_canon, piv_cnt = self.pivot_gen.generate_canon(
                start_c,
                fy_use,
                continuous_turn=(abs(fy_use) >= math.radians(15.0)),
            )
            if p_flip:
                piv_canon = mirror_qpos_xyzw(piv_canon)
                piv_cnt = piv_cnt[:, [2, 3, 0, 1]]

            piv_world = _transform_qpos_xy_yaw(piv_canon, p_tx, p_ty, p_yaw)
            piv_world = self._seam_blend_ik_clip(piv_world, p_ref, fade_frames=4.5)

            self.raw_clip_30 = piv_world
            self.current_clip_30 = piv_world
            self.current_contacts_30 = piv_cnt
            self.is_pivot_chunk = True
            self.pivot_turn_sign = 1.0 if fy_p >= 0.0 else -1.0
            self.is_strafe_chunk = False
            self.strafe_sign = 0.0
            self.is_settle_chunk = False
            self.playback_time = 0.0
            self.time_since_replan = 0.0
            self.generation_count += 1
            self.has_moved = True
            return

        # Zero-crossover symmetric lateral side-stepping IK (bit-exact L/R mirrored).
        # Check lateral component relative to facing_direction so forward+turn never triggers strafe IK.
        cf_c, sf_c = math.cos(-face_yaw_canon), math.sin(-face_yaw_canon)
        mv_face_lat = sf_c * float(mv_canon[0]) + cf_c * float(mv_canon[1])
        if (
            self.cfg.strafe_mode == "ik"
            and eff_vel >= 0.05
            and abs(mv_face_lat) > self.cfg.strafe_lat_thr
        ):
            p_ref = self.last_pose_50
            p_tx, p_ty = float(p_ref[0]), float(p_ref[1])
            p_yaw = float(quat_xyzw_to_yaw(p_ref[3:7]))
            cp, sp = math.cos(-p_yaw), math.sin(-p_yaw)
            mv_p = np.array([cp * mv[0] - sp * mv[1], sp * mv[0] + cp * mv[1]], dtype=np.float64)
            fc_p = np.array([cp * fc[0] - sp * fc[1], sp * fc[0] + cp * fc[1]], dtype=np.float64)
            fy_p = float(math.atan2(fc_p[1], fc_p[0]))
            s_flip = float(mv_p[1]) < 0.0
            self.last_flip = s_flip
            start_c = _inv_transform_qpos_xy_yaw(p_ref[None, :], p_tx, p_ty, p_yaw)[0]
            if s_flip:
                start_c = mirror_qpos_xyzw(start_c)
                mv_use = np.array([mv_p[0], -mv_p[1]], dtype=np.float64)
                fy_use = -fy_p
            else:
                mv_use = mv_p
                fy_use = fy_p

            str_canon, str_cnt = self.pivot_gen.generate_strafe_canon(
                start_c,
                mv_use,
                speed_mps=eff_vel,
                yaw_goal_rad=fy_use,
            )
            if s_flip:
                str_canon = mirror_qpos_xyzw(str_canon)
                str_cnt = str_cnt[:, [2, 3, 0, 1]]

            str_world = _transform_qpos_xy_yaw(str_canon, p_tx, p_ty, p_yaw)
            str_world = self._seam_blend_ik_clip(str_world, p_ref, fade_frames=4.5)

            self.raw_clip_30 = str_world
            self.current_clip_30 = str_world
            self.current_contacts_30 = str_cnt
            self.is_pivot_chunk = False
            self.pivot_turn_sign = 0.0
            self.is_strafe_chunk = True
            self.strafe_sign = 1.0 if float(mv_p[1]) >= 0.0 else -1.0
            self.is_settle_chunk = False
            self.playback_time = 0.0
            self.time_since_replan = 0.0
            self.generation_count += 1
            self.has_moved = True
            return

        tgt_in, _, use_pose_cond = self._build_root_target_canon(
            ctx_in, eff_mode, eff_vel, mv_in, fy_in
        )
        self.phase_parity = (self.phase_parity + 1) % 2

        # ONNX Runtime inference (batched H2Rig encoder + MaskGIT + VQ-VAE + analytical decoder)
        has_g = np.ones((1, 8), dtype=np.int32)
        has_l = np.ones((1, 8), dtype=np.int32)
        if use_pose_cond:
            has_p = np.ones((1, 8), dtype=np.int32)
        else:
            has_p = np.array([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=np.int32)

        allowed = np.zeros((1, MAX_TOKENS - MIN_TOKENS + 1), dtype=np.int32)
        is_piv_pre = (eff_vel < 0.05) and (abs(face_yaw_canon) >= math.radians(10.0))
        if eff_vel >= 0.05:
            tok_set = self.cfg.allowed_tokens_walk
        elif is_moving:
            tok_set = self.cfg.allowed_tokens_stop
        elif is_piv_pre:
            tok_set = self.cfg.allowed_tokens_pivot
        else:
            tok_set = self.cfg.allowed_tokens
        for tk in tok_set:
            if MIN_TOKENS <= tk <= MAX_TOKENS:
                allowed[0, tk - MIN_TOKENS] = 1

        pred_qpos_arr, pred_nt_arr, pred_cnt_arr = self.session.run(
            None,
            {
                "context_qpos": ctx_in[None].astype(np.float32),
                "target_qpos": tgt_in[None].astype(np.float32),
                "has_global_root_values": has_g,
                "has_local_root_values": has_l,
                "has_local_poses": has_p,
                "allowed_pred_num_tokens": allowed,
            },
        )
        raw_count = int(pred_nt_arr[0]) * 4
        raw_qpos = np.asarray(pred_qpos_arr[0, :raw_count], dtype=np.float64)
        raw_cnt = np.clip(np.asarray(pred_cnt_arr[0, :raw_count], dtype=np.float64), 0.0, 1.0)
        if not np.isfinite(raw_qpos).all():
            raise RuntimeError("H2 Locomotion Planner ONNX produced non-finite qpos")

        # 7-tap root FIR filter + boundary trim
        valid_count = max(2, raw_count - 2 * MODEL_BOUNDARY_FRAMES)
        valid_qpos = raw_qpos[MODEL_BOUNDARY_FRAMES : MODEL_BOUNDARY_FRAMES + valid_count].copy()
        valid_cnt = raw_cnt[MODEL_BOUNDARY_FRAMES : MODEL_BOUNDARY_FRAMES + valid_count].copy()

        if self.cfg.use_root_fir_filter:
            radius = len(ROOT_POSITION_FILTER) // 2
            filt_pos = np.zeros((valid_count, 3), dtype=np.float64)
            for f in range(valid_count):
                rf = f + MODEL_BOUNDARY_FRAMES
                acc = np.zeros(3, dtype=np.float64)
                for tap, w in enumerate(ROOT_POSITION_FILTER):
                    src = min(max(rf + tap - radius, 0), raw_count - 1)
                    acc += w * raw_qpos[src, :3]
                filt_pos[f] = acc
            valid_qpos[:, :3] = filt_pos

        if flip:
            valid_qpos = mirror_qpos_xyzw(valid_qpos)
            valid_cnt = valid_cnt[:, [2, 3, 0, 1]]
        elif self.cfg.canonical_mirror_fold and is_calm_rest:
            vm = mirror_qpos_xyzw(valid_qpos)
            q_avg = 0.5 * (valid_qpos + vm)
            for f in range(len(valid_qpos)):
                q_avg[f, 3:7] = _quat_slerp_xyzw(valid_qpos[f, 3:7], vm[f, 3:7], 0.5)
            valid_qpos = q_avg
            valid_cnt = 0.5 * (valid_cnt + valid_cnt[:, [2, 3, 0, 1]])

        world_qpos = _transform_qpos_xy_yaw(valid_qpos, align_tx, align_ty, align_yaw)

        def _seam_blend(
            traj: np.ndarray, guide: np.ndarray, fade_sec: float | None = None
        ) -> np.ndarray:
            out_t = traj.copy()
            dp0 = guide[:3] - out_t[0, :3]
            q_err = _quat_mul_xyzw(guide[3:7], _quat_inv_xyzw(out_t[0, 3:7]))
            if q_err[3] < 0.0:
                q_err = -q_err
            q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            dd0 = guide[7:38] - out_t[0, 7:38]
            f_sec = self.cfg.start_fade_seconds if fade_sec is None else float(fade_sec)
            fade_f = min(f_sec * MODEL_SAMPLE_RATE, 0.5 * (len(out_t) - 1))
            for f in range(len(out_t)):
                w_r = 1.0 - float(f) / float(len(out_t) - 1)
                out_t[f, :3] += dp0 * w_r
                out_t[f, 3:7] = _quat_mul_xyzw(_quat_slerp_xyzw(q_id, q_err, w_r), out_t[f, 3:7])
                w_a = _quadratic_fade_weight(f / max(fade_f, 1.0))
                out_t[f, 7:38] += dd0 * w_a
            if self.cfg.clamp_joint_limits:
                out_t[:, 7:38] = np.clip(
                    out_t[:, 7:38], self.rig_arrays["jnt_lo"], self.rig_arrays["jnt_hi"]
                )
            return out_t

        def _overlap_crossfade(
            new_traj: np.ndarray, old_clip: np.ndarray, t_now: float
        ) -> np.ndarray:
            K_max = int(self.cfg.overlap_crossfade_frames)
            if K_max <= 0 or self.generation_count == 0 or len(old_clip) < 3:
                return new_traj
            avail_s = (len(old_clip) - 1) / MODEL_SAMPLE_RATE - t_now
            K = min(K_max, int(math.floor(avail_s * MODEL_SAMPLE_RATE)), len(new_traj) - 2)
            if K < 2:
                return new_traj
            out_t = new_traj.copy()
            for f in range(K):
                u = float(f) / float(K)
                a = u * u * (3.0 - 2.0 * u)
                q_old = self._sample_array_30(old_clip, t_now + float(f) / MODEL_SAMPLE_RATE)
                out_t[f, :3] = (1.0 - a) * q_old[:3] + a * out_t[f, :3]
                out_t[f, 3:7] = _quat_slerp_xyzw(q_old[3:7], out_t[f, 3:7], a)
                out_t[f, 7:38] = (1.0 - a) * q_old[7:38] + a * out_t[f, 7:38]
            if self.cfg.clamp_joint_limits:
                out_t[:, 7:38] = np.clip(
                    out_t[:, 7:38], self.rig_arrays["jnt_lo"], self.rig_arrays["jnt_hi"]
                )
            return out_t

        def _hermite_c1_blend(
            traj: np.ndarray, guide_q: np.ndarray, guide_dq: np.ndarray, fade_sec: float = 0.30
        ) -> np.ndarray:
            out_t = traj.copy()
            out_t[:, :2] += (guide_q[:2] - out_t[0, :2])[None, :]
            N = len(out_t)
            dt = 1.0 / MODEL_SAMPLE_RATE
            v_new_z = (out_t[1, 2] - out_t[0, 2]) / dt if N > 1 else 0.0
            v_new_dof = (
                (out_t[1, 7:38] - out_t[0, 7:38]) / dt if N > 1 else np.zeros(31, dtype=np.float64)
            )

            dz0 = float(guide_q[2] - out_t[0, 2])
            dv_z = float(np.clip(guide_dq[2] - v_new_z, -0.35, 0.35))
            dd0 = guide_q[7:38] - out_t[0, 7:38]
            dv_dof = np.clip(guide_dq[7:38] - v_new_dof, -3.5, 3.5)

            q_err = _quat_mul_xyzw(guide_q[3:7], _quat_inv_xyzw(out_t[0, 3:7]))
            if q_err[3] < 0.0:
                q_err = -q_err
            q_id = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

            T_f = min(fade_sec, 0.45 * (N - 1) * dt)
            for f in range(N):
                u = min(1.0, (f * dt) / max(T_f, dt))
                om = 1.0 - u
                h00 = om * om * (1.0 + 2.0 * u)
                h10 = u * om * om * T_f
                out_t[f, 2] += dz0 * h00 + dv_z * h10
                w_r = 1.0 - float(f) / float(max(N - 1, 1))
                out_t[f, 3:7] = _quat_mul_xyzw(_quat_slerp_xyzw(q_id, q_err, w_r), out_t[f, 3:7])
                out_t[f, 7:38] += dd0 * h00 + dv_dof * h10
            if self.cfg.clamp_joint_limits:
                out_t[:, 7:38] = np.clip(
                    out_t[:, 7:38], self.rig_arrays["jnt_lo"], self.rig_arrays["jnt_hi"]
                )
            return out_t

        # Shorter fade on idle -> walk startup prevents flattening the first step's knee lift
        seam_fade_s = 0.16 if ((not is_moving) and eff_vel >= 0.05) else self.cfg.start_fade_seconds
        raw_blended = _seam_blend(world_qpos, self.last_raw_50, fade_sec=seam_fade_s)
        is_pivot_now = (eff_vel < 0.05) and (abs(face_yaw_canon) >= math.radians(1.5))
        long_w = float(np.clip(eff_vel / 0.35, 0.0, 1.0)) * float(abs(mv_canon[0]) ** 2)
        back_w = float(np.clip(eff_vel / 0.35, 0.0, 1.0)) * float(max(0.0, -mv_canon[0]) ** 2)
        polished = self._apply_soft_posture_polish(
            raw_blended, long_walk_weight=long_w, back_walk_weight=back_w, is_pivot=is_pivot_now
        )
        if (not is_calm_rest) and (not is_pivot_now):
            polished = self._apply_stance_foot_lock(polished, valid_cnt)
        if is_pivot_now:
            dt_fd = 0.01
            if self.generation_count > 0 and self.playback_time > 1e-4:
                q_a = self._sample_array_30(
                    self.current_clip_30, max(0.0, self.playback_time - dt_fd)
                )
                q_b = self._sample_array_30(self.current_clip_30, self.playback_time)
                dq_cur = (q_b - q_a) / dt_fd
            else:
                dq_cur = np.zeros(38, dtype=np.float64)
            polished_blended = _hermite_c1_blend(polished, self.last_pose_50, dq_cur, fade_sec=0.30)
        else:
            polished[:, :2] += (self.last_pose_50[:2] - polished[0, :2])[None, :]
            polished_blended = _seam_blend(polished, self.last_pose_50, fade_sec=seam_fade_s)
            polished_blended = _overlap_crossfade(
                polished_blended, self.current_clip_30, self.playback_time
            )
            # Contact-guided swing-foot clearance boost AFTER seam/crossfade (exact frame-0 C0 preserved)
            if (not is_calm_rest) and long_w > 0.15:
                polished_blended = self._apply_swing_clearance_boost(
                    polished_blended, valid_cnt, long_walk_weight=long_w, back_walk_weight=back_w
                )
            # Post-crossfade emergency leg-clearance shield: zero effect when legs are clear
            # (>= 17.0 cm), smoothly prevents transient knee/ankle contact on abrupt L<->R reversals.
            if len(polished_blended) >= 4:
                k5 = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
                for _ in range(3):
                    p_chk = fk_mujoco_np(polished_blended, self.rig_arrays)
                    d_th = np.linalg.norm(p_chk[:, 3] - p_chk[:, 9], axis=-1)
                    d_kn = np.linalg.norm(p_chk[:, 4] - p_chk[:, 10], axis=-1)
                    d_ak = np.linalg.norm(p_chk[:, 6] - p_chk[:, 12], axis=-1)
                    d_min = np.minimum.reduce([d_th, d_kn, d_ak])
                    if float(d_min[1:].min()) >= 0.172:
                        break
                    deficit = np.maximum(0.0, 0.185 - d_min)
                    deficit[0] = 0.0  # preserve exact frame-0 C0 continuity
                    if len(deficit) >= 5:
                        deficit = np.convolve(np.pad(deficit, 2, mode="edge"), k5, mode="valid")
                        deficit[0] = 0.0
                    d_hr = np.clip(2.2 * deficit, 0.0, 0.24)
                    polished_blended[:, 7 + 1] += d_hr
                    polished_blended[:, 7 + 7] -= d_hr
                    polished_blended[:, 7 + 4] -= 0.70 * d_hr
                    polished_blended[:, 7 + 10] += 0.70 * d_hr
                    if self.cfg.clamp_joint_limits:
                        polished_blended[:, 7:38] = np.clip(
                            polished_blended[:, 7:38],
                            self.rig_arrays["jnt_lo"],
                            self.rig_arrays["jnt_hi"],
                        )

        self.raw_clip_30 = raw_blended
        self.current_clip_30 = polished_blended
        self.current_contacts_30 = valid_cnt
        self.is_pivot_chunk = is_pivot_now
        self.pivot_turn_sign = 0.0
        self.is_strafe_chunk = False
        self.strafe_sign = 0.0
        self.is_settle_chunk = False
        self.playback_time = 0.0
        self.time_since_replan = 0.0
        self.generation_count += 1
        if eff_vel >= 0.05 or is_pivot_now:
            self.has_moved = True

    def _should_replan(
        self,
        mode: int,
        target_vel_mps: float,
        movement_direction: np.ndarray,
        facing_direction: np.ndarray,
        dt: float,
    ) -> bool:
        eff_vel = (
            0.0
            if (int(mode) == 0 or float(target_vel_mps) < 0.0)
            else min(float(target_vel_mps), self.cfg.max_vel_mps)
        )
        eff_mode = 0 if eff_vel < 0.05 else int(mode)
        if self.last_cmd_sig is None:
            return True
        if self.time_to_transition <= dt:
            return True
        prev_mode, prev_vel, prev_mv, prev_fc = self.last_cmd_sig
        if eff_mode != prev_mode:
            return True
        if self.time_since_replan < self.cfg.replan_min_interval_s:
            return False

        mv_ang = math.atan2(float(movement_direction[1]), float(movement_direction[0]))
        fc_ang = math.atan2(float(facing_direction[1]), float(facing_direction[0]))
        if abs(eff_vel - prev_vel) > self.cfg.replan_vel_thr:
            return True
        if self.is_pivot_chunk and (eff_mode == 0 or eff_vel < 0.05):
            cur_yaw = float(quat_xyzw_to_yaw(self.last_pose_50[3:7]))
            cur_err = wrap_angle(fc_ang - cur_yaw)
            # Replan immediately on turn reversal OR when stick released (cur_err small -> settle!)
            if abs(cur_err) < math.radians(3.0):
                return True
            if (
                self.pivot_turn_sign != 0.0
                and (cur_err * self.pivot_turn_sign < 0.0)
                and abs(cur_err) > math.radians(8.0)
            ):
                return True
            return False
        if self.is_strafe_chunk and eff_mode != 0:
            cur_yaw = float(quat_xyzw_to_yaw(self.last_pose_50[3:7]))
            cp, sp = math.cos(-cur_yaw), math.sin(-cur_yaw)
            mv_lat = sp * float(movement_direction[0]) + cp * float(movement_direction[1])
            # Stay smoothly in current side-step cycle unless leaving strafe or reversing L<->R
            if abs(mv_lat) <= self.cfg.strafe_lat_thr or (mv_lat * self.strafe_sign < 0.0):
                return True
            return False
        if abs(wrap_angle(mv_ang - prev_mv)) > math.radians(self.cfg.replan_angle_deg_thr):
            return True
        fc_thr = 25.0 if (eff_mode != 0 and eff_vel >= 0.05) else self.cfg.replan_angle_deg_thr
        if abs(wrap_angle(fc_ang - prev_fc)) > math.radians(fc_thr):
            return True
        return False

    def step(
        self,
        mode: int,
        target_vel_mps: float,
        movement_direction: np.ndarray | list[float],
        facing_direction: np.ndarray | list[float],
        dt: float = 0.02,
        force_settle: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance planner by ``dt`` (50 Hz = 0.02s) and return ``(qpos_xyzw[38], foot_contacts[4])``."""
        eff_vel = (
            0.0
            if (int(mode) == 0 or float(target_vel_mps) < 0.0)
            else min(float(target_vel_mps), self.cfg.max_vel_mps)
        )
        eff_mode = 0 if eff_vel < 0.05 else int(mode)
        mv = np.asarray(movement_direction, dtype=np.float64)
        fc = np.asarray(facing_direction, dtype=np.float64)
        if force_settle or self._should_replan(eff_mode, eff_vel, mv, fc, dt):
            self.generate_segment(eff_mode, eff_vel, mv, fc, force_settle=force_settle)
            mv_ang = math.atan2(float(mv[1]), float(mv[0]))
            fc_ang = math.atan2(float(fc[1]), float(fc[0]))
            self.last_cmd_sig = (int(eff_mode), float(eff_vel), mv_ang, fc_ang)

        self.playback_time += dt
        self.time_since_replan += dt
        qpos, cnt = self._sample_clip_30(self.playback_time)
        self.last_pose_50 = qpos.copy()
        self.last_raw_50 = self._sample_array_30(self.raw_clip_30, self.playback_time)

        self.record_accum_t += dt
        dt_30 = 1.0 / MODEL_SAMPLE_RATE
        while self.record_accum_t >= dt_30 - 1e-9:
            self.record_accum_t -= dt_30
            t_tick = max(0.0, self.playback_time - self.record_accum_t)
            q_tick = self._sample_array_30(self.raw_clip_30, t_tick)
            self.history_30 = np.concatenate([self.history_30[1:], q_tick[None, :]], axis=0)

        return qpos, cnt

    def get_state(self) -> PlannerState:
        return PlannerState(
            history_30=self.history_30.copy(),
            raw_clip_30=self.raw_clip_30.copy(),
            current_clip_30=self.current_clip_30.copy(),
            current_contacts_30=self.current_contacts_30.copy(),
            last_raw_50=self.last_raw_50.copy(),
            last_pose_50=self.last_pose_50.copy(),
            playback_time=self.playback_time,
            time_since_replan=self.time_since_replan,
            last_cmd_sig=self.last_cmd_sig,
            record_accum_t=self.record_accum_t,
            last_flip=self.last_flip,
            phase_parity=self.phase_parity,
            is_pivot_chunk=self.is_pivot_chunk,
            pivot_turn_sign=self.pivot_turn_sign,
            is_strafe_chunk=self.is_strafe_chunk,
            strafe_sign=self.strafe_sign,
            is_settle_chunk=self.is_settle_chunk,
            generation_count=self.generation_count,
            has_moved=self.has_moved,
        )

    def set_state(self, st: PlannerState) -> None:
        self.history_30 = st.history_30.copy()
        self.raw_clip_30 = st.raw_clip_30.copy()
        self.current_clip_30 = st.current_clip_30.copy()
        self.current_contacts_30 = st.current_contacts_30.copy()
        self.last_raw_50 = st.last_raw_50.copy()
        self.last_pose_50 = st.last_pose_50.copy()
        self.playback_time = st.playback_time
        self.time_since_replan = st.time_since_replan
        self.last_cmd_sig = st.last_cmd_sig
        self.record_accum_t = st.record_accum_t
        self.last_flip = st.last_flip
        self.phase_parity = st.phase_parity
        self.is_pivot_chunk = st.is_pivot_chunk
        self.pivot_turn_sign = st.pivot_turn_sign
        self.is_strafe_chunk = st.is_strafe_chunk
        self.strafe_sign = st.strafe_sign
        self.is_settle_chunk = st.is_settle_chunk
        self.generation_count = st.generation_count
        self.has_moved = st.has_moved

    def warmup(self, hold_h2: np.ndarray | None = None) -> float:
        """Run one neural walk + one pivot IK warm-up and return single-chunk ONNX latency (ms)."""
        import time

        self.reset(hold_h2)
        self.generate_segment(1, 0.55, np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
        # Run a second timed inference after ORT memory arena warm-up
        self.reset(hold_h2)
        t1 = time.perf_counter()
        self.generate_segment(1, 0.55, np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
        onnx_ms = (time.perf_counter() - t1) * 1000.0
        # Also warm up pivot generator MuJoCo IK
        self.reset(hold_h2)
        self.generate_segment(
            0, -1.0, np.array([0.0, 0.0, 0.0]), np.array([math.cos(0.45), math.sin(0.45), 0.0])
        )
        self.reset(hold_h2)
        return float(onnx_ms)
