"""Native I420/BGR side-by-side stitching and calibrated stereo optical rectification."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from xvi_teleop.video.pairer import StereoPair

_CHROMA_SITE_OFFSETS: dict[str, tuple[float, float]] = {
    "jpeg": (0.5, 0.5),
    "mpeg2": (0.0, 0.5),
    "cosited": (0.0, 0.0),
}


def validate_calibration_provenance(profile: dict[str, Any]) -> dict[str, Any]:
    """Verifies that a stereo calibration file declares real hardware provenance."""
    provenance = profile.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Calibration profile missing provenance object")
    origin = provenance.get("origin")
    if origin not in ("factory-eeprom", "device-measured"):
        raise ValueError(f"Unsupported calibration provenance origin: {origin!r}")
    if not provenance.get("camera_model") or not provenance.get("evidence"):
        raise ValueError("Calibration provenance requires camera_model and evidence")
    device_ids = provenance.get("device_ids")
    if (
        not isinstance(device_ids, dict)
        or set(device_ids.keys()) != {"left", "right"}
        or not all(isinstance(v, str) and v.strip() for v in device_ids.values())
    ):
        raise ValueError("Calibration provenance requires non-empty left/right device_ids")
    return provenance


def stitch_i420_side_by_side(
    left_i420: np.ndarray,
    right_i420: np.ndarray,
    *,
    eye_width: int,
    eye_height: int,
) -> np.ndarray:
    """Stitches two native I420 eyes ``(H*3//2, W)`` into one SBS I420 ``(H*3//2, 2*W)``."""
    expected_shape = (eye_height * 3 // 2, eye_width)
    if left_i420.shape != expected_shape or right_i420.shape != expected_shape:
        raise ValueError(
            f"Expected I420 eye shape {expected_shape}, got {left_i420.shape} / {right_i420.shape}"
        )
    if left_i420.dtype != np.uint8 or right_i420.dtype != np.uint8:
        raise ValueError("I420 eyes must be uint8 arrays")

    output = np.empty(eye_width * eye_height * 3, dtype=np.uint8)
    left_flat = left_i420.ravel()
    right_flat = right_i420.ravel()
    src_offset = 0
    dst_offset = 0
    for scale in (1, 2, 2):
        pw, ph = eye_width // scale, eye_height // scale
        plane_bytes = pw * ph
        dst = output[dst_offset : dst_offset + 2 * plane_bytes].reshape(ph, 2 * pw)
        dst[:, :pw] = left_flat[src_offset : src_offset + plane_bytes].reshape(ph, pw)
        dst[:, pw:] = right_flat[src_offset : src_offset + plane_bytes].reshape(ph, pw)
        src_offset += plane_bytes
        dst_offset += 2 * plane_bytes
    return output.reshape(eye_height * 3 // 2, 2 * eye_width)


def stitch_bgr_side_by_side(left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
    """Concatenates two exact-size BGR8 eyes horizontally into a side-by-side frame."""
    if left_bgr.shape != right_bgr.shape or left_bgr.ndim != 3 or left_bgr.shape[2] != 3:
        raise ValueError("BGR8 eyes must share identical (H, W, 3) shapes")
    if left_bgr.dtype != np.uint8 or right_bgr.dtype != np.uint8:
        raise ValueError("BGR8 eyes must be uint8 arrays")
    return np.concatenate([left_bgr, right_bgr], axis=1)


def _even_size(raw: Any, name: str) -> tuple[int, int]:
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != 2
        or any(type(v) is not int or v < 2 or v % 2 != 0 for v in raw)
    ):
        raise ValueError(f"{name} must be an [even_width, even_height] pair")
    return int(raw[0]), int(raw[1])


class StereoOpticsProcessor:
    """Produces side-by-side stereo images with honest calibration verification.

    Supports both zero-OpenCV uncalibrated passthrough (``calibration_verified=False``)
    and full OpenCV ``pinhole`` / ``fisheye`` / ``rectified`` stereo calibration
    profiles with chroma-site-accurate native I420 plane remapping.
    """

    def __init__(
        self,
        *,
        input_size: tuple[int, int],
        output_size: tuple[int, int],
        calibration_id: str,
        calibration_verified: bool,
        horizontal_fov_deg: float = 90.0,
        kind: str = "passthrough",
        maps: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        chroma_maps: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        cv2_module: Any = None,
        mono_eye: str = "",
    ) -> None:
        self.input_size = input_size
        self.output_size = output_size
        self.calibration_id = calibration_id
        self.calibration_verified = bool(calibration_verified)
        self.horizontal_fov_deg = float(horizontal_fov_deg)
        self.kind = kind
        if mono_eye not in ("", "left", "right"):
            raise ValueError(f"Unsupported mono_eye: {mono_eye!r}")
        self._maps = maps or {}
        self._chroma_maps = chroma_maps or {}
        self._cv2 = cv2_module
        self._mono_eye = mono_eye
        self._grade: Any = None
        self._gpu: Any = None

    def enable_gpu(self) -> bool:
        """Rectifies and corrects I420 on the GPU from now on; if that is not possible, says why and
        stays on OpenCV."""
        if not self._maps:
            return False
        try:
            from xvi_teleop.video.gpu import GpuPipeline

            sides = (self._mono_eye,) if self._mono_eye else ("left", "right")
            gpu = GpuPipeline(
                self.input_size,
                self.output_size,
                [self._maps[s] for s in sides],
                [self._chroma_maps[s] for s in sides],
            )
            self._check_gpu(gpu, sides)
        except Exception as exc:
            print(f"[holo-optics] CPU ({type(exc).__name__}: {exc})", flush=True)
            return False
        self._gpu = gpu
        print("[holo-optics] GPU", flush=True)
        return True

    def _check_gpu(self, gpu: Any, sides: tuple[str, ...]) -> None:
        """The GPU must give the OpenCV result on a smooth test picture before it is trusted."""
        iw, ih = self.input_size
        x, y = np.meshgrid(
            np.arange(iw, dtype=np.float32), np.arange(ih * 3 // 2, dtype=np.float32)
        )
        eyes = [
            (128 + 50 * np.sin(x / (31 + 4 * i)) + 50 * np.cos(y / 37)).astype(np.uint8)
            for i in range(len(sides))
        ]
        got, _ = gpu.process(eyes, None, 0.0, 1.0)
        want = self._process_cpu(dict(zip(sides, eyes)), None)
        if np.percentile(self._cv2.absdiff(want, got), 99.9) > 2:
            raise RuntimeError("result differs from OpenCV")

    def attach_grade(self, grade: Any) -> None:
        """Optional live colour correction (``LiveGrade``), applied to calibrated I420 pictures only."""
        self._grade = grade

    @classmethod
    def uncalibrated_passthrough(
        cls,
        *,
        eye_width: int,
        eye_height: int,
        horizontal_fov_deg: float = 90.0,
        calibration_id: str = "uncalibrated",
        mono_eye: str = "",
    ) -> StereoOpticsProcessor:
        """Creates an explicit uncalibrated side-by-side stitcher (no OpenCV required)."""
        return cls(
            input_size=(eye_width, eye_height),
            output_size=(eye_width, eye_height),
            calibration_id=calibration_id,
            calibration_verified=False,
            horizontal_fov_deg=horizontal_fov_deg,
            kind="passthrough",
            mono_eye=mono_eye,
        )

    @classmethod
    def from_calibration_profile(
        cls,
        path: str | Path,
        *,
        chroma_site: str = "jpeg",
        remap_threads: int = 2,
        output_size_override: tuple[int, int] | None = None,
        mono_eye: str = "",
    ) -> StereoOpticsProcessor:
        """Builds a verified optical rectifier from a calibration JSON profile."""
        if chroma_site not in _CHROMA_SITE_OFFSETS:
            raise ValueError(f"Unsupported chroma_site: {chroma_site!r}")
        profile = json.loads(Path(path).read_text(encoding="utf-8"))
        validate_calibration_provenance(profile)

        kind = str(profile.get("model", ""))
        if kind not in ("rectified", "pinhole", "fisheye"):
            raise ValueError(f"Unsupported optical calibration model: {kind!r}")

        in_size = _even_size(profile.get("input_size"), "input_size")
        out_size = _even_size(profile.get("output_size"), "output_size")
        cal_id = str(profile.get("calibration_id", "")).strip()
        if not cal_id:
            raise ValueError("Calibration profile requires non-empty calibration_id")

        rect_k = np.asarray(profile["rectified_K"], dtype=np.float64)
        if rect_k.shape != (3, 3) or not np.isfinite(rect_k).all() or rect_k[0, 0] <= 0.0:
            raise ValueError("Invalid rectified_K intrinsic matrix")
        if output_size_override is not None:
            ovr = _even_size(output_size_override, "output_size_override")
            if ovr != out_size:
                if kind == "rectified":
                    raise ValueError(
                        "output_size_override requires fisheye or pinhole calibration model"
                    )
                sx = float(ovr[0]) / float(out_size[0])
                sy = float(ovr[1]) / float(out_size[1])
                scale_mat = np.array(
                    [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
                )
                rect_k = scale_mat @ rect_k
                out_size = ovr
        hfov_deg = float(math.degrees(2.0 * math.atan(out_size[0] / (2.0 * rect_k[0, 0]))))

        if kind == "rectified":
            if in_size != out_size:
                raise ValueError("rectified model requires input_size == output_size")
            return cls(
                input_size=in_size,
                output_size=out_size,
                calibration_id=cal_id,
                calibration_verified=True,
                horizontal_fov_deg=hfov_deg,
                kind="rectified",
                mono_eye=mono_eye,
            )

        import cv2  # type: ignore[import-not-found]

        # Bound OpenCV's internal worker pool so stereo rectification never starves
        # real-time WBC / XR threads on the shared host.
        if remap_threads >= 1:
            cv2.setNumThreads(int(remap_threads))

        ox, oy = _CHROMA_SITE_OFFSETS[chroma_site]
        half = np.array([[0.5, 0.0, -ox / 2.0], [0.0, 0.5, -oy / 2.0], [0.0, 0.0, 1.0]])
        maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        chroma_maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for side in ("left", "right"):
            eye = profile[side]
            src_k = np.asarray(eye["K"], dtype=np.float64)
            dist = np.asarray(eye["D"], dtype=np.float64)
            rot = np.asarray(eye["R"], dtype=np.float64)
            if (
                src_k.shape != (3, 3)
                or rot.shape != (3, 3)
                or not np.isfinite(src_k).all()
                or not np.isfinite(dist).all()
                or not np.isfinite(rot).all()
                or not np.allclose(rot @ rot.T, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-5)
            ):
                raise ValueError(f"Invalid {side} intrinsic/extrinsic calibration")
            make_maps = (
                cv2.fisheye.initUndistortRectifyMap
                if kind == "fisheye"
                else cv2.initUndistortRectifyMap
            )
            luma_f1, luma_f2 = make_maps(src_k, dist, rot, rect_k, out_size, cv2.CV_32FC1)
            maps[side] = cv2.convertMaps(luma_f1, luma_f2, cv2.CV_16SC2)
            chroma_f1, chroma_f2 = make_maps(
                half @ src_k,
                dist,
                rot,
                half @ rect_k,
                (out_size[0] // 2, out_size[1] // 2),
                cv2.CV_32FC1,
            )
            chroma_maps[side] = cv2.convertMaps(chroma_f1, chroma_f2, cv2.CV_16SC2)

        return cls(
            input_size=in_size,
            output_size=out_size,
            calibration_id=cal_id,
            calibration_verified=True,
            horizontal_fov_deg=hfov_deg,
            kind=kind,
            maps=maps,
            chroma_maps=chroma_maps,
            cv2_module=cv2,
            mono_eye=mono_eye,
        )

    def _process_cpu(self, eyes: dict[str, np.ndarray], grade: Any) -> np.ndarray:
        """OpenCV rectification of one eye (shown twice) or two eyes into one side-by-side picture."""
        (iw, ih), (ow, oh) = self.input_size, self.output_size
        output = np.empty((oh * 3 // 2, 2 * ow), dtype=np.uint8)
        src_offset = dst_offset = 0
        halves: list[np.ndarray] = []
        planes: list[np.ndarray] = []
        for plane, scale in enumerate((1, 2, 2)):
            sw, sh, tw, th = iw // scale, ih // scale, ow // scale, oh // scale
            both = output.reshape(-1)[dst_offset : dst_offset + 2 * tw * th].reshape(th, 2 * tw)
            target = both if len(eyes) == 2 else np.empty((th, tw), np.uint8)
            for idx, (side, arr) in enumerate(eyes.items()):
                target[:, idx * tw : (idx + 1) * tw] = self._cv2.remap(
                    arr.reshape(-1)[src_offset : src_offset + sw * sh].reshape(sh, sw),
                    *(self._maps if plane == 0 else self._chroma_maps)[side],
                    self._cv2.INTER_LINEAR,
                    borderMode=self._cv2.BORDER_CONSTANT,
                    borderValue=16 if plane == 0 else 128,
                )
            halves.append(both)
            planes.append(target)
            src_offset += sw * sh
            dst_offset += 2 * tw * th
        if grade is not None:
            grade.apply(*planes)  # one estimate for both eyes, so they always match
        if len(eyes) == 1:
            for both, target in zip(halves, planes):
                both[:, : target.shape[1]] = target
                both[:, target.shape[1] :] = target
        return output

    def process_pair_i420(self, pair: StereoPair) -> np.ndarray:
        """Rectifies (if calibrated) and stitches a native I420 stereo pair."""
        iw, ih = self.input_size
        ow, oh = self.output_size
        left_arr = np.frombuffer(pair.left.payload, dtype=np.uint8).reshape(ih * 3 // 2, iw)
        right_arr = np.frombuffer(pair.right.payload, dtype=np.uint8).reshape(ih * 3 // 2, iw)
        if self.kind in ("passthrough", "rectified"):
            if self._mono_eye == "left":
                return stitch_i420_side_by_side(left_arr, left_arr, eye_width=iw, eye_height=ih)
            if self._mono_eye == "right":
                return stitch_i420_side_by_side(right_arr, right_arr, eye_width=iw, eye_height=ih)
            return stitch_i420_side_by_side(left_arr, right_arr, eye_width=iw, eye_height=ih)

        if iw % 8 != 0 or ow % 8 != 0:
            raise ValueError("Calibrated I420 rectification requires widths divisible by 8")
        eyes = {"left": left_arr, "right": right_arr}
        if self._mono_eye:
            eyes = {self._mono_eye: eyes[self._mono_eye]}
        if self._gpu is not None:
            try:
                return self._process_gpu(list(eyes.values()))
            except Exception as exc:
                self._gpu = None
                print(
                    f"[holo-optics] GPU failed, back to CPU: {type(exc).__name__}: {exc}",
                    flush=True,
                )
        return self._process_cpu(eyes, self._grade)

    def _process_gpu(self, eyes: list[np.ndarray]) -> np.ndarray:
        grade = self._grade
        if grade is None:
            return self._gpu.process(eyes, None, 0.0, 1.0)[0]
        if grade.needs_first_sample():
            grade.observe(self._gpu.process(eyes, None, 0.0, 1.0)[1])
        output, sample = self._gpu.process(eyes, *grade.gpu_settings())
        grade.observe(sample)
        return output

    def process_pair_bgr(self, pair: StereoPair) -> np.ndarray:
        """Rectifies (if calibrated) and stitches a BGR8 stereo pair."""
        iw, ih = self.input_size
        left_arr = np.frombuffer(pair.left.payload, dtype=np.uint8).reshape(ih, iw, 3)
        right_arr = np.frombuffer(pair.right.payload, dtype=np.uint8).reshape(ih, iw, 3)
        if self.kind in ("passthrough", "rectified"):
            if self._mono_eye == "left":
                return stitch_bgr_side_by_side(left_arr, left_arr)
            if self._mono_eye == "right":
                return stitch_bgr_side_by_side(right_arr, right_arr)
            return stitch_bgr_side_by_side(left_arr, right_arr)
        if self._mono_eye:
            side = self._mono_eye
            arr = left_arr if side == "left" else right_arr
            rect = self._cv2.remap(
                arr,
                *self._maps[side],
                self._cv2.INTER_LINEAR,
                borderMode=self._cv2.BORDER_CONSTANT,
            )
            return stitch_bgr_side_by_side(rect, rect)
        left_rect = self._cv2.remap(
            left_arr,
            *self._maps["left"],
            self._cv2.INTER_LINEAR,
            borderMode=self._cv2.BORDER_CONSTANT,
        )
        right_rect = self._cv2.remap(
            right_arr,
            *self._maps["right"],
            self._cv2.INTER_LINEAR,
            borderMode=self._cv2.BORDER_CONSTANT,
        )
        return stitch_bgr_side_by_side(left_rect, right_rect)
