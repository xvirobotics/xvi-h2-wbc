# Modified by XVI Robotics from NVIDIA GR00T-WholeBodyControl (Apache-2.0).
"""Input source readers for body tracking data.

PicoReader         -- pulls data from XRoboToolkit SDK (Pico headset).
IsaacTeleopReader  -- in-process IsaacTeleop / CloudXR DeviceIO session.
"""

import logging
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from h2wbc_teleop.utils.teleop.body_pose_guard import read_xrt_controller_snapshot

logger = logging.getLogger(__name__)

XROBOT_BODY_NAMES = (
    "Pelvis",
    "Left_Hip",
    "Right_Hip",
    "Spine1",
    "Left_Knee",
    "Right_Knee",
    "Spine2",
    "Left_Ankle",
    "Right_Ankle",
    "Spine3",
    "Left_Foot",
    "Right_Foot",
    "Neck",
    "Left_Collar",
    "Right_Collar",
    "Head",
    "Left_Shoulder",
    "Right_Shoulder",
    "Left_Elbow",
    "Right_Elbow",
    "Left_Wrist",
    "Right_Wrist",
    "Left_Hand",
    "Right_Hand",
)

try:
    import xrobotoolkit_sdk as xrt
except ImportError:
    xrt = None

IsaacTeleopClient = None  # Isaac teleop client omitted in H2 release


def decode_msgpack_byte_multi_array(
    byte_chunks: list[bytes], *, msgpack_module: Any, msgpack_numpy_module: Any
) -> dict[str, Any]:
    """Decode a msgpack payload represented as one-byte or multi-byte chunks."""
    payload = b"".join(
        bytes([chunk]) if isinstance(chunk, int) else bytes(chunk) for chunk in byte_chunks
    )
    return msgpack_module.unpackb(
        payload,
        object_hook=msgpack_numpy_module.decode,
        raw=False,
    )


def build_body_pose_sample(
    payload: dict[str, Any], *, prev_stamp_ns: int | None, fps_ema: float
) -> tuple[dict[str, Any] | None, int | None, float]:
    """Convert decoded joint position/orientation arrays to the Pico 24x7 sample schema."""
    positions = np.asarray(payload.get("joint_positions", []), dtype=np.float64)
    orientations = np.asarray(payload.get("joint_orientations", []), dtype=np.float64)
    if (
        positions.ndim != 2
        or orientations.ndim != 2
        or positions.shape[1:] != (3,)
        or orientations.shape[1:] != (4,)
        or positions.shape[0] != orientations.shape[0]
        or positions.shape[0] == 0
        or positions.shape[0] > 24
    ):
        return None, prev_stamp_ns, fps_ema

    body_poses = np.zeros((24, 7), dtype=np.float64)
    body_poses[:, 6] = 1.0
    body_poses[: positions.shape[0], :3] = positions
    body_poses[: orientations.shape[0], 3:] = orientations

    stamp_ns = int(payload.get("timestamp", 0))
    dt = max(0.0, (stamp_ns - prev_stamp_ns) / 1e9) if prev_stamp_ns is not None else 0.0
    if dt > 0.0:
        instantaneous_fps = 1.0 / dt
        fps_ema = (
            instantaneous_fps
            if fps_ema == 0.0
            else 0.9 * fps_ema + 0.1 * instantaneous_fps
        )

    sample = {
        "body_poses_np": body_poses,
        "timestamp_realtime": time.time(),
        "timestamp_monotonic": time.monotonic(),
        "timestamp_ns": stamp_ns,
        "dt": dt,
        "fps": fps_ema,
    }
    return sample, stamp_ns, fps_ema


class PicoReader:
    """Background reader that pulls Pico/XRT data and computes dt/FPS."""

    STALE_TIMEOUT = 5.0

    def __init__(self, max_queue_size: int = 15):
        del max_queue_size
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._fps_ema = 0.0
        self._last_stamp_ns = None
        self._last_ctrl_stamp_ns = 0
        self._latest = None
        self._lock = threading.Lock()
        self._last_new_data_time = time.monotonic()
        self._disconnected = threading.Event()

    def start(self):
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def get_latest(self):
        with self._lock:
            return self._latest

    @property
    def disconnected(self) -> bool:
        return self._disconnected.is_set()

    def clear_disconnect(self):
        self._disconnected.clear()
        self._last_new_data_time = time.monotonic()
        self._last_stamp_ns = None
        self._fps_ema = 0.0

    def get_timestamp_ns(self) -> int:
        if xrt is None:
            return 0
        ts = int(xrt.get_time_stamp_ns())
        return max(ts, int(self._last_ctrl_stamp_ns))

    def _run(self):
        last_report = time.time()
        last_ctrl_report = 0.0
        while not self._stop.is_set():
            if xrt is None or not xrt.is_body_data_available():
                ctrl_ts, ctrl_alive = read_xrt_controller_snapshot(xrt)
                if ctrl_alive and ctrl_ts > 0:
                    if ctrl_ts != self._last_ctrl_stamp_ns:
                        self._last_ctrl_stamp_ns = ctrl_ts
                        self._last_new_data_time = time.monotonic()
                        if self._disconnected.is_set():
                            self._disconnected.clear()
                        now_c = time.time()
                        if now_c - last_ctrl_report >= 5.0:
                            print(
                                "[PicoController] live (no body tracking; PLANNER only)",
                                flush=True,
                            )
                            last_ctrl_report = now_c
                    time.sleep(0.005)
                    continue
                if (
                    time.monotonic() - self._last_new_data_time > self.STALE_TIMEOUT
                    and not self._disconnected.is_set()
                ):
                    logger.warning(
                        "[PicoReader] No new data for %.1fs, flagging disconnect",
                        self.STALE_TIMEOUT,
                    )
                    self._disconnected.set()
                time.sleep(0.001)
                continue

            stamp_ns = xrt.get_time_stamp_ns()
            prev_stamp_ns = self._last_stamp_ns
            if prev_stamp_ns is not None and stamp_ns == prev_stamp_ns:
                if (
                    time.monotonic() - self._last_new_data_time > self.STALE_TIMEOUT
                    and not self._disconnected.is_set()
                ):
                    logger.warning(
                        "[PicoReader] Timestamps stale for %.1fs, flagging disconnect",
                        self.STALE_TIMEOUT,
                    )
                    self._disconnected.set()
                time.sleep(0.000001)
                continue

            self._last_new_data_time = time.monotonic()
            if self._disconnected.is_set():
                logger.info("[PicoReader] Fresh data received, connection restored")
                self._disconnected.clear()

            device_dt = ((stamp_ns - prev_stamp_ns) * 1e-9) if prev_stamp_ns is not None else 0.0
            if device_dt > 0.0:
                inst = 1.0 / device_dt
                self._fps_ema = inst if self._fps_ema == 0.0 else (0.9 * self._fps_ema + 0.1 * inst)
            self._last_stamp_ns = stamp_ns

            try:
                body_poses = xrt.get_body_joints_pose()
                sample = {
                    "body_poses_np": np.array(body_poses),
                    "timestamp_realtime": time.time(),
                    "timestamp_monotonic": time.monotonic(),
                    "timestamp_ns": stamp_ns,
                    "dt": device_dt,
                    "fps": self._fps_ema,
                }
                with self._lock:
                    self._latest = sample

                now = time.time()
                if now - last_report >= 5.0:
                    logger.info(
                        "[PicoReader] dt_ts: %.2f ms, fps: %.2f",
                        device_dt * 1000.0,
                        self._fps_ema,
                    )
                    last_report = now
            except Exception:
                logger.exception("[PicoReader] read error")


def _attr_or_item(obj: Any, name: str, default: Any = None) -> Any:
    """Return ``obj.<name>`` if present, else ``obj[<name>]`` if dict-like, else ``default``."""
    if obj is None:
        return default
    sentinel = object()
    val = getattr(obj, name, sentinel)
    if val is not sentinel:
        return val
    if hasattr(obj, "get"):
        try:
            return obj.get(name, default)
        except Exception:
            return default
    return default


def _vec3(point: Any) -> tuple[float, float, float] | None:
    """Extract (x, y, z) from a point-like (.x/.y/.z attrs or 3-sequence)."""
    if point is None:
        return None
    x = _attr_or_item(point, "x")
    y = _attr_or_item(point, "y")
    z = _attr_or_item(point, "z")
    if x is not None and y is not None and z is not None:
        return float(x), float(y), float(z)
    try:
        return float(point[0]), float(point[1]), float(point[2])
    except Exception:
        return None


def _quat_xyzw(orientation: Any) -> tuple[float, float, float, float] | None:
    """Extract (qx, qy, qz, qw) from an orientation-like."""
    if orientation is None:
        return None
    qx = _attr_or_item(orientation, "x")
    qy = _attr_or_item(orientation, "y")
    qz = _attr_or_item(orientation, "z")
    qw = _attr_or_item(orientation, "w")
    if all(v is not None for v in (qx, qy, qz, qw)):
        return float(qx), float(qy), float(qz), float(qw)
    try:
        return (
            float(orientation[0]),
            float(orientation[1]),
            float(orientation[2]),
            float(orientation[3]),
        )
    except Exception:
        return None


# Number of joints in the IsaacTeleop FullBodyPosePicoT (XR_BD_body_tracking).
# Mirrors core.BodyJointPico.NUM_JOINTS in IsaacTeleop's schema bindings.
_NUM_BODY_JOINTS = 24

_UNRECOGNISED_SCHEMA_LOGGED: set[str] = set()


def _log_unrecognised_schema_once(body_data: Any) -> None:
    """One-shot diagnostic if ``body_data`` doesn't look like either schema we
    expect. Logs the type once per process so it doesn't flood the streamer.
    """
    type_name = type(body_data).__name__
    if type_name in _UNRECOGNISED_SCHEMA_LOGGED:
        return
    _UNRECOGNISED_SCHEMA_LOGGED.add(type_name)
    attrs = sorted(a for a in dir(body_data) if not a.startswith("_"))[:25]
    logger.warning(
        "[IsaacTeleopReader] Unrecognised body_data schema: type=%s attrs=%s. "
        "Update _body_data_to_24x7() to handle this layout.",
        type_name,
        attrs,
    )


def _body_data_to_24x7(body_data: Any) -> np.ndarray | None:
    """Convert ``FullBodyTrackerPico.get_body_pose().data`` to a (24, 7) array.

    Returns ``None`` while no joint is valid (typical when the headset isn't
    connected yet — every ``BodyJointPose.is_valid`` is False, the streamer
    keeps polling and the C++ deploy doesn't see fake zero pose).

    Two accepted schemas:

    Schema A — IsaacTeleop ``FullBodyPosePicoT`` (DeviceIO direct).
        Defined in IsaacTeleop's ``schema/full_body.fbs`` /
        ``schema/python/full_body_bindings.h``::

            FullBodyPosePicoT.joints                → BodyJointsPico (attr)
            BodyJointsPico.joints(index)            → BodyJointPose  (METHOD; index 0..23)
            BodyJointPose.is_valid                  → bool
            BodyJointPose.pose.position             → Point (.x .y .z)
            BodyJointPose.pose.orientation          → Quaternion (.x .y .z .w)

    Schema B — msgpack wire format published by ``teleop_ros2_ref`` (kept for
        compatibility with ROS2 bridges; consumed when ``body_data`` already
        looks like a dict with ``joint_positions`` / ``joint_orientations``).
    """
    if body_data is None:
        return None

    # Schema B: msgpack wire format (teleop_ros2_ref-compatible).
    positions = _attr_or_item(body_data, "joint_positions")
    orientations = _attr_or_item(body_data, "joint_orientations")
    if positions is not None and orientations is not None:
        n = min(len(positions), len(orientations), _NUM_BODY_JOINTS)
        if n == 0:
            return None
        body_poses = np.zeros((_NUM_BODY_JOINTS, 7), dtype=np.float32)
        for i in range(n):
            pos = _vec3(positions[i])
            quat = _quat_xyzw(orientations[i])
            if pos is None or quat is None:
                continue
            body_poses[i, :3] = pos
            body_poses[i, 3:] = quat
        return body_poses

    # Schema A: native FullBodyPosePicoT — joints exposed via
    # BodyJointsPico.joints(index) method (one BodyJointPose per call).
    joints_container = getattr(body_data, "joints", None)
    if joints_container is None:
        _log_unrecognised_schema_once(body_data)
        return None
    get_joint = getattr(joints_container, "joints", None)
    if not callable(get_joint):
        _log_unrecognised_schema_once(body_data)
        return None

    body_poses = np.zeros((_NUM_BODY_JOINTS, 7), dtype=np.float32)
    any_valid = False
    for i in range(_NUM_BODY_JOINTS):
        try:
            joint = get_joint(i)
        except Exception:
            continue
        if joint is None:
            continue
        # Older builds may omit is_valid — default to True so we don't drop
        # samples on schema drift; per-field validity falls out below.
        if not getattr(joint, "is_valid", True):
            continue
        pose = getattr(joint, "pose", None)
        if pose is None:
            continue
        pos = _vec3(getattr(pose, "position", None))
        quat = _quat_xyzw(getattr(pose, "orientation", None))
        if pos is None or quat is None:
            continue
        body_poses[i, :3] = pos
        body_poses[i, 3:] = quat
        any_valid = True

    return body_poses if any_valid else None


def _controller_inputs_to_dict_side(snapshot: Any) -> dict[str, Any] | None:
    """Project one ControllerSnapshot.inputs into the dict shape consumed by helpers."""
    if snapshot is None:
        return None
    inputs = _attr_or_item(snapshot, "inputs")
    if inputs is None:
        return None
    return {
        "trigger_value": float(_attr_or_item(inputs, "trigger_value", 0.0) or 0.0),
        "squeeze_value": float(_attr_or_item(inputs, "squeeze_value", 0.0) or 0.0),
        "thumbstick_x": float(_attr_or_item(inputs, "thumbstick_x", 0.0) or 0.0),
        "thumbstick_y": float(_attr_or_item(inputs, "thumbstick_y", 0.0) or 0.0),
        "thumbstick_click": float(_attr_or_item(inputs, "thumbstick_click", 0.0) or 0.0),
        "primary_click": float(_attr_or_item(inputs, "primary_click", 0.0) or 0.0),
        "secondary_click": float(_attr_or_item(inputs, "secondary_click", 0.0) or 0.0),
    }


def _build_controller_dict(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert ``IsaacTeleopClient._get_tracker_data()`` into the controller dict
    schema that ``pico_manager_thread_server`` consumes (left/right trigger,
    squeeze, thumbstick, click, primary/secondary click)."""
    if raw is None:
        return None

    left = _controller_inputs_to_dict_side(raw.get("left_controller"))
    right = _controller_inputs_to_dict_side(raw.get("right_controller"))
    if left is None and right is None:
        return None

    out: dict[str, Any] = {}
    if left is not None:
        out["left_trigger_value"] = left["trigger_value"]
        out["left_squeeze_value"] = left["squeeze_value"]
        out["left_thumbstick"] = [left["thumbstick_x"], left["thumbstick_y"]]
        out["left_thumbstick_click"] = left["thumbstick_click"]
        out["left_primary_click"] = left["primary_click"]
        out["left_secondary_click"] = left["secondary_click"]
    if right is not None:
        out["right_trigger_value"] = right["trigger_value"]
        out["right_squeeze_value"] = right["squeeze_value"]
        out["right_thumbstick"] = [right["thumbstick_x"], right["thumbstick_y"]]
        out["right_thumbstick_click"] = right["thumbstick_click"]
        out["right_primary_click"] = right["primary_click"]
        out["right_secondary_click"] = right["secondary_click"]
    return out


class XRobotReplayReader:
    """Replay a recorded 24-body XRobot NPZ through the live reader contract."""

    def __init__(
        self,
        input_path: str | Path,
        *,
        loop: bool = True,
        playback_rate: float = 1.0,
        auto_start: bool = True,
    ) -> None:
        path = Path(input_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if playback_rate <= 0.0:
            raise ValueError("playback_rate must be positive")
        with np.load(path, allow_pickle=True) as npz:
            self.poses = np.asarray(npz["poses"], dtype=np.float32)
            if self.poses.ndim != 3 or self.poses.shape[1:] != (24, 7):
                raise ValueError(f"Replay poses must have shape (N, 24, 7), got {self.poses.shape}")
            if self.poses.shape[0] == 0:
                raise ValueError("Replay input contains no poses")
            if "body_joint_names" in npz.files:
                body_names = tuple(str(name) for name in npz["body_joint_names"])
                if body_names != XROBOT_BODY_NAMES:
                    raise ValueError("Replay body_joint_names does not match XRobot ordering")
            self.fps = float(npz["fps"]) if "fps" in npz.files else 50.0
            self._controller_stream = self._load_controller_stream(npz)
        if not np.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError(f"Replay FPS must be positive, got {self.fps}")

        self.path = path
        self.loop = bool(loop)
        self.period = 1.0 / (self.fps * float(playback_rate))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="xrobot-replay", daemon=True)
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._latest_controller: dict[str, Any] | None = None
        self._auto_start_pending = bool(auto_start)
        self._sequence = 0

    def _load_controller_stream(self, npz: Any) -> dict[str, np.ndarray]:
        frame_count = self.poses.shape[0]

        def scalar(name: str) -> np.ndarray:
            if name not in npz.files:
                return np.zeros(frame_count, dtype=np.float32)
            values = np.asarray(npz[name], dtype=np.float32).reshape(-1)
            output = np.zeros(frame_count, dtype=np.float32)
            output[: min(frame_count, values.shape[0])] = values[:frame_count]
            return output

        def axis(name: str) -> np.ndarray:
            if name not in npz.files:
                return np.zeros((frame_count, 2), dtype=np.float32)
            values = np.asarray(npz[name], dtype=np.float32).reshape(-1, 2)
            output = np.zeros((frame_count, 2), dtype=np.float32)
            output[: min(frame_count, values.shape[0])] = values[:frame_count]
            return output

        return {
            "left_key_one": scalar("left_key_one"),
            "left_key_two": scalar("left_key_two"),
            "left_axis_click": scalar("left_axis_click"),
            "left_index_trig": scalar("left_index_trig"),
            "left_grip": scalar("left_grip"),
            "left_axis": axis("left_axis"),
            "right_key_one": scalar("right_key_one"),
            "right_key_two": scalar("right_key_two"),
            "right_axis_click": scalar("right_axis_click"),
            "right_index_trig": scalar("right_index_trig"),
            "right_grip": scalar("right_grip"),
            "right_axis": axis("right_axis"),
        }

    def _controller_at(self, frame_index: int) -> dict[str, Any]:
        stream = self._controller_stream
        return {
            "left_trigger_value": float(stream["left_index_trig"][frame_index]),
            "right_trigger_value": float(stream["right_index_trig"][frame_index]),
            "left_squeeze_value": float(stream["left_grip"][frame_index]),
            "right_squeeze_value": float(stream["right_grip"][frame_index]),
            "left_thumbstick": stream["left_axis"][frame_index].tolist(),
            "right_thumbstick": stream["right_axis"][frame_index].tolist(),
            "left_thumbstick_click": float(stream["left_axis_click"][frame_index]),
            "right_thumbstick_click": float(stream["right_axis_click"][frame_index]),
            "left_primary_click": float(stream["left_key_one"][frame_index]),
            "left_secondary_click": float(stream["left_key_two"][frame_index]),
            "right_primary_click": float(stream["right_key_one"][frame_index]),
            "right_secondary_click": float(stream["right_key_two"][frame_index]),
        }

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def get_latest(self) -> dict[str, Any] | None:
        with self._lock:
            return self._latest

    def get_controller_data(self) -> dict[str, Any] | None:
        with self._lock:
            controller = (
                None if self._latest_controller is None else dict(self._latest_controller)
            )
            if controller is not None and self._auto_start_pending:
                controller.update(
                    {
                        "left_primary_click": 1.0,
                        "left_secondary_click": 1.0,
                        "right_primary_click": 1.0,
                        "right_secondary_click": 1.0,
                    }
                )
                self._auto_start_pending = False
            return controller

    @property
    def disconnected(self) -> bool:
        return False

    def clear_disconnect(self) -> None:
        return None

    def get_timestamp_ns(self) -> int:
        with self._lock:
            return int(self._latest["timestamp_ns"]) if self._latest is not None else 0

    def _run(self) -> None:
        next_deadline = time.monotonic()
        while not self._stop.is_set():
            frame_index = self._sequence % self.poses.shape[0]
            if not self.loop and self._sequence >= self.poses.shape[0]:
                frame_index = self.poses.shape[0] - 1
            timestamp_ns = 1_000_000_000 + int(self._sequence * self.period * 1.0e9)
            sample = {
                "body_poses_np": self.poses[frame_index].copy(),
                "timestamp_realtime": time.time(),
                "timestamp_monotonic": time.monotonic(),
                "timestamp_ns": timestamp_ns,
                "dt": self.period,
                "fps": 1.0 / self.period,
            }
            with self._lock:
                self._latest = sample
                self._latest_controller = self._controller_at(frame_index)
            self._sequence += 1
            next_deadline += self.period
            sleep_seconds = next_deadline - time.monotonic()
            if sleep_seconds > 0.0:
                self._stop.wait(sleep_seconds)
            else:
                next_deadline = time.monotonic()


class IsaacTeleopReader:
    """Background reader using the in-process IsaacTeleop / CloudXR DeviceIO session.

    Drop-in alternative to ``PicoReader`` — same ``get_latest()`` /
    ``get_controller_data()`` contract. Hosts the CloudXR runtime in-process
    via :class:`IsaacTeleopClient` (no separate publisher container, no host
    ``~/.cloudxr`` sharing required).
    """

    STALE_TIMEOUT = 5.0

    def __init__(
        self,
        max_queue_size: int = 15,
        use_adb: bool = False,
        poll_hz: float = 90.0,
    ):
        del max_queue_size

        if IsaacTeleopClient is None:
            raise RuntimeError(
                "isaacteleop is required for --input-source isaac-teleop but was not "
                "found. Install via install_scripts/install_pico.sh, which runs:\n"
                "  uv pip install 'isaacteleop[cloudxr]~=1.3.0' --prerelease=allow "
                "--extra-index-url https://pypi.nvidia.com"
            )

        self._client = IsaacTeleopClient(use_adb=use_adb)
        self._period = 1.0 / max(1.0, float(poll_hz))

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._latest_controller: dict[str, Any] | None = None
        self._fps_ema = 0.0
        self._last_stamp_ns: int | None = None
        self._last_new_data_time = time.monotonic()
        self._disconnected = threading.Event()
        self._unrecognised_logged = False

    def start(self) -> None:
        self._client.start_streaming()
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        try:
            self._client.close()
        except Exception:
            logger.exception("Failed to close IsaacTeleopClient cleanly")

    def get_latest(self) -> dict[str, Any] | None:
        with self._lock:
            return self._latest

    def get_controller_data(self) -> dict[str, Any] | None:
        with self._ctrl_lock:
            return self._latest_controller

    @property
    def disconnected(self) -> bool:
        return self._disconnected.is_set()

    def clear_disconnect(self) -> None:
        self._disconnected.clear()
        self._last_new_data_time = time.monotonic()
        self._last_stamp_ns = None
        self._fps_ema = 0.0

    def get_timestamp_ns(self) -> int:
        with self._lock:
            sample = self._latest
        return int(sample["timestamp_ns"]) if sample else 0

    def _run(self) -> None:
        last_report = time.time()
        while not self._stop.is_set():
            try:
                raw = self._client._get_tracker_data()  # noqa: SLF001 — internal API by design
            except Exception:
                logger.exception("[IsaacTeleopReader] DeviceIO update failed")
                time.sleep(self._period)
                continue

            if raw is None:
                if (
                    time.monotonic() - self._last_new_data_time > self.STALE_TIMEOUT
                    and not self._disconnected.is_set()
                ):
                    logger.warning(
                        "[IsaacTeleopReader] No DeviceIO data for %.1fs, flagging disconnect",
                        self.STALE_TIMEOUT,
                    )
                    self._disconnected.set()
                time.sleep(self._period)
                continue

            controller = _build_controller_dict(raw)
            if controller is not None:
                with self._ctrl_lock:
                    self._latest_controller = controller

            body_poses = _body_data_to_24x7(raw.get("full_body"))
            if body_poses is None:
                if not self._unrecognised_logged and not _attr_or_item(
                    raw.get("full_body"), "joint_positions"
                ):
                    self._unrecognised_logged = True
                time.sleep(self._period)
                continue

            stamp_ns = int(self._client.get_timestamp_ns())
            prev_stamp_ns = self._last_stamp_ns
            device_dt = ((stamp_ns - prev_stamp_ns) * 1e-9) if prev_stamp_ns is not None else 0.0
            if device_dt > 0.0:
                inst = 1.0 / device_dt
                self._fps_ema = inst if self._fps_ema == 0.0 else (0.9 * self._fps_ema + 0.1 * inst)
            self._last_stamp_ns = stamp_ns
            self._last_new_data_time = time.monotonic()
            if self._disconnected.is_set():
                logger.info("[IsaacTeleopReader] Fresh data received, connection restored")
                self._disconnected.clear()

            sample = {
                "body_poses_np": body_poses,
                "timestamp_realtime": time.time(),
                "timestamp_monotonic": time.monotonic(),
                "timestamp_ns": stamp_ns,
                "dt": device_dt,
                "fps": self._fps_ema,
            }
            with self._lock:
                self._latest = sample

            now = time.time()
            if now - last_report >= 5.0:
                logger.info(
                    "[IsaacTeleopReader] dt: %.2f ms, fps: %.2f",
                    device_dt * 1000.0,
                    self._fps_ema,
                )
                last_report = now

            time.sleep(self._period)
