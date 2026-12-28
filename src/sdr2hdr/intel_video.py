from __future__ import annotations

from math import ceil
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    import torch

from sdr2hdr._omz import load_model

INTEL_SR_DEVICE_OPTIONS = ("AUTO", "CPU", "GPU")
INTEL_SR_MODEL_OPTIONS = ("sr-1032", "sr-1033")

_SCALES = {"sr-1032": 4, "sr-1033": 3}
_TILE = 256
_HALO = 16  # LR pixels, wider than either model's receptive radius.


def ensure_openvino_available() -> None:
    """Check that the ``openvino`` runtime is importable."""
    try:
        import openvino as ov  # noqa: F401
    except ImportError as exc:
        raise ValueError(
            "OpenVINO is not installed. Run 'pip install openvino' to enable Intel super resolution."
        ) from exc


class OpenVINOUpscaler:
    """Infer on native SDR samples with one reusable, bounded OpenVINO request."""

    def __init__(
        self, output_width: int, output_height: int, model: str = "sr-1032", device: str = "AUTO",
    ) -> None:
        if model not in _SCALES or device not in INTEL_SR_DEVICE_OPTIONS:
            raise ValueError(f"Unsupported OpenVINO SR configuration: {model}, {device}")
        ensure_openvino_available()
        import openvino as ov

        self._core = ov.Core()
        self._model = self._core.read_model(*load_model(model.removeprefix("sr-")))
        self._device = device
        self._scale = _SCALES[model]
        self._width, self._height = output_width, output_height
        self._shape = None
        self._request = None

    def _compile(self, h: int, w: int) -> None:
        if self._shape == (h, w):
            return
        if self._model is None:
            raise RuntimeError("OpenVINO session is closed")
        # OMZ names these inputs '0' and '1'. Port order is not guaranteed.
        self._model.reshape({"0": [1, 3, h, w], "1": [1, 3, h * self._scale, w * self._scale]})
        compiled = self._core.compile_model(self._model, self._device, {"PERFORMANCE_HINT": "LATENCY"})
        self._request = compiled.create_infer_request()
        self._shape = (h, w)

    def _infer(self, tile: np.ndarray) -> np.ndarray:
        # Both inputs are BGR, float [0,255]. Normalization is IN the graph.
        # Use request-owned buffers to avoid a second copy of NCHW inputs.
        assert self._request is not None
        enlarged = cv2.resize(tile, None, fx=self._scale, fy=self._scale, interpolation=cv2.INTER_CUBIC)
        np.clip(enlarged, 0, 255, out=enlarged)
        self._request.get_tensor("0").data[0] = tile.transpose(2, 0, 1)
        self._request.get_tensor("1").data[0] = enlarged.transpose(2, 0, 1)
        self._request.infer(share_outputs=True)
        return self._request.get_output_tensor().data[0].transpose(1, 2, 0)

    def _upscale_bgr(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype not in (np.uint8, np.uint16):
            raise ValueError("Expected a uint8 or uint16 BGR image.")
        h, w = frame.shape[:2]
        if min(h, w) <= 0 or h > self._height or w > self._width:
            raise ValueError("Intel SR requires a nonempty input no larger than the output.")
        # Balance tiles so a 257-pixel frame does not compute two 256-wide tiles.
        th, tw = (ceil(size / ceil(size / _TILE)) for size in (h, w))
        halo, s = _HALO, self._scale
        self._compile(th + 2 * halo, tw + 2 * halo)
        padded = cv2.copyMakeBorder(frame, halo, halo, halo, halo, cv2.BORDER_REFLECT_101)
        out = np.empty((self._height, self._width, 3), np.float32)
        # Fractional target sizes must have a single sampling phase across
        # all tiles. Precompute positions in the native SR output lattice.
        sx, sy = w * s / self._width, h * s / self._height
        xs = ((np.arange(self._width) + 0.5) * sx - 0.5).astype(np.float32)
        ys = ((np.arange(self._height) + 0.5) * sy - 0.5).astype(np.float32)
        for row in range(0, h, th):
            y = min(row, h - th)
            y0, y1 = row * self._height // h, (y + th) * self._height // h
            for col in range(0, w, tw):
                x = min(col, w - tw)
                x0, x1 = col * self._width // w, (x + tw) * self._width // w
                tile = padded[y:y + th + 2 * halo, x:x + tw + 2 * halo].astype(np.float32)
                if frame.dtype == np.uint16:
                    tile *= 255 / 65535
                result = self._infer(tile)
                if sx.is_integer() and sy.is_integer() and s % sx == s % sy == 0:
                    a, b = (row - y + halo) * s, (col - x + halo) * s
                    native = result[a:a + int((y1 - y0) * sy), b:b + int((x1 - x0) * sx)]
                    sample = native if sx == sy == 1 else cv2.resize(
                        native, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA
                    )
                else:
                    if max(sx, sy) > 1:
                        # Suppress aliases before resampling below native size.
                        sig_x = max(0.01, max(sx * sx - 1, 0) ** 0.5 * 0.45)
                        sig_y = max(0.01, max(sy * sy - 1, 0) ** 0.5 * 0.45)
                        result = cv2.GaussianBlur(result, (0, 0), sig_x, sigmaY=sig_y)
                    grid = np.meshgrid(xs[x0:x1] - (x - halo) * s, ys[y0:y1] - (y - halo) * s)
                    sample = cv2.remap(result, *grid, interpolation=cv2.INTER_CUBIC)
                out[y0:y1, x0:x1] = sample
        if not np.isfinite(out).all():
            raise RuntimeError("OpenVINO produced non-finite SDR values.")
        return np.clip(out, 0, 1, out=out)

    def upscale(self, frame_bgr8: np.ndarray) -> np.ndarray:
        value = self._upscale_bgr(frame_bgr8)
        return np.rint(value * np.iinfo(frame_bgr8.dtype).max).astype(frame_bgr8.dtype)

    def upscale_tensor(self, frame_bgr8: np.ndarray) -> torch.Tensor:
        import torch

        return torch.from_numpy(np.ascontiguousarray(self._upscale_bgr(frame_bgr8)[..., ::-1]))

    def close(self) -> None:
        self._request = self._shape = self._model = self._core = None

    def __enter__(self) -> "OpenVINOUpscaler":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
