"""ctypes access to ``build/libholo_gpu.so`` (source ``holo_gpu.cu``): rectify + colour on the Thor GPU."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).resolve().parents[3] / "build" / "libholo_gpu.so"
ABI = 1
MapPair = tuple[np.ndarray, np.ndarray]


def absolute_map(pair: MapPair) -> np.ndarray:
    """OpenCV fixed-point (CV_16SC2 + 5-bit fraction) map -> float32 (x, y) source coordinates."""
    whole, fraction = pair
    out = np.empty((*whole.shape[:2], 2), np.float32)
    out[..., 0] = whole[..., 0] + (fraction & 31) / 32.0
    out[..., 1] = whole[..., 1] + ((fraction >> 5) & 31) / 32.0
    return out


class GpuPipeline:
    """One or two I420 eyes in, one side-by-side I420 picture out (one eye is shown twice)."""

    def __init__(
        self,
        input_size: tuple[int, int],
        output_size: tuple[int, int],
        luma_maps: list[MapPair],
        chroma_maps: list[MapPair],
        library: Path = LIBRARY,
    ) -> None:
        self._handle: int | None = None
        lib = ctypes.CDLL(str(library))
        if lib.hg_abi() != ABI:
            raise RuntimeError(
                "libholo_gpu.so is from another version; run scripts/build_holo_gpu.sh"
            )
        ptr, i32, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.hg_create.restype, lib.hg_create.argtypes = ptr, [i32] * 5 + [ptr] * 2
        lib.hg_destroy.restype, lib.hg_destroy.argtypes = None, [ptr]
        lib.hg_error.restype = ctypes.c_char_p
        lib.hg_sample_bytes.argtypes = [ptr]
        lib.hg_process.argtypes = [ptr, ptr, ptr, ptr, f32, f32, ptr, ptr]
        self._lib = lib
        (iw, ih), (ow, oh) = input_size, output_size
        luma = np.ascontiguousarray(np.stack([absolute_map(m) for m in luma_maps]))
        chroma = np.ascontiguousarray(np.stack([absolute_map(m) for m in chroma_maps]))
        eyes = len(luma_maps)
        if luma.shape != (eyes, oh, ow, 2) or chroma.shape != (eyes, oh // 2, ow // 2, 2):
            raise ValueError("map sizes do not match the output size")
        self._handle = lib.hg_create(iw, ih, ow, oh, eyes, luma.ctypes.data, chroma.ctypes.data)
        if not self._handle:
            raise RuntimeError(lib.hg_error().decode(errors="replace"))
        self._eyes, self._in_bytes, self._out_shape = eyes, iw * ih * 3 // 2, (oh * 3 // 2, 2 * ow)
        self._sample = np.empty(lib.hg_sample_bytes(self._handle), np.uint8)

    def process(
        self, eyes: list[np.ndarray], curves: np.ndarray | None, strength: float, saturation: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns the picture and a sparse (eyes, 3, n) Y/U/V sample taken before colour correction."""
        if len(eyes) != self._eyes or any(
            e.nbytes != self._in_bytes or not e.flags.c_contiguous for e in eyes
        ):
            raise ValueError("unexpected input picture")
        if curves is not None and (
            curves.shape != (3, 256) or curves.dtype != np.float32 or not curves.flags.c_contiguous
        ):
            raise ValueError("unexpected colour curves")
        out = np.empty(self._out_shape, np.uint8)
        status = self._lib.hg_process(
            self._handle,
            eyes[0].ctypes.data,
            eyes[-1].ctypes.data,
            None if curves is None else curves.ctypes.data,
            strength,
            saturation,
            out.ctypes.data,
            self._sample.ctypes.data,
        )
        if status:
            raise RuntimeError(self._lib.hg_error().decode(errors="replace"))
        return out, self._sample.reshape(self._eyes, 3, -1).copy()

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            self._lib.hg_destroy(handle)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
