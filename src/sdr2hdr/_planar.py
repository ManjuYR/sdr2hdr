"""Read common planar SDR formats without an intermediate 8-bit RGB rounding."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from sdr2hdr.io import VideoInfo, is_interlaced_video, yuv_matrix

if TYPE_CHECKING:
    import torch

_DEPTHS = {"yuv420p": 8, "yuvj420p": 8, "yuv420p10le": 10, "yuv420p12le": 12, "yuv420p16le": 16}
_OFFSETS = {
    "left": (0, 0.5), "center": (0.5, 0.5), "topleft": (0, 0), "top": (0.5, 0),
    "bottomleft": (0, 1), "bottom": (0.5, 1),
}
_KR_KB = {"bt709": (0.2126, 0.0722), "bt601": (0.299, 0.114), "bt2020": (0.2627, 0.0593)}


def supports_planar(info: VideoInfo) -> bool:
    return (
        not info.rgb and info.pix_fmt in _DEPTHS and not info.rotation and not is_interlaced_video(info)
        and not (info.width % 2 or info.height % 2) and yuv_matrix(info) in _KR_KB
        and (info.chroma_location in _OFFSETS or info.chroma_location in {None, "unknown", "unspecified"})
    )


class Planar420:
    """One set of sampling coordinates per stream, using bicubic a=-0.75."""

    def __init__(self, info: VideoInfo, *, cuda: bool = False) -> None:
        if not supports_planar(info):
            raise ValueError("Expected a progressive, even-sized planar 4:2:0 source")
        self.h, self.w = info.height, info.width
        depth = _DEPTHS[info.pix_fmt]
        step = 1 << (depth - 8)
        jpeg = info.pix_fmt == "yuvj420p"
        full = jpeg or info.color_range in {"pc", "full"}
        self.black = 0 if full else 16 * step
        self.neutral = 128 * step
        self.y_scale = 1 / ((1 << depth) - 1 if full else 219 * step)
        c_scale = 1 / ((1 << depth) - 1 if full else 224 * step)
        kr, kb = _KR_KB[yuv_matrix(info)]
        kg = 1 - kr - kb
        self.rv, self.bu = 2 * (1 - kr) * c_scale, 2 * (1 - kb) * c_scale
        self.gu, self.gv = -self.bu * kb / kg, -self.rv * kr / kg
        dx, dy = _OFFSETS.get(info.chroma_location, _OFFSETS["center" if jpeg else "left"])
        if cuda:
            import torch

            # grid_sample with align_corners=False expects normalized pixel centres.
            x = torch.arange(self.w, dtype=torch.float32, device="cuda")
            y = torch.arange(self.h, dtype=torch.float32, device="cuda")
            yy, xx = torch.meshgrid((y + 1 - dy) * (2 / self.h) - 1, (x + 1 - dx) * (2 / self.w) - 1, indexing="ij")
            self.grid = torch.stack((xx, yy), dim=-1)[None]
            dtype = torch.uint8 if depth == 8 else getattr(torch, "uint16", torch.float32)
            self.pinned = torch.empty((self.h * 3 // 2, self.w), dtype=dtype, pin_memory=True)
            self.uploaded = torch.cuda.Event()
        else:
            x = (np.arange(self.w, dtype=np.float32) - dx) / 2
            y = (np.arange(self.h, dtype=np.float32) - dy) / 2
            self.maps = cv2.convertMaps(*np.meshgrid(x, y), cv2.CV_16SC2)

    def bgr16(self, frame: np.ndarray) -> np.ndarray:
        y = (frame[:self.h].astype(np.float32) - self.black) * self.y_scale
        uv = frame[self.h:].reshape(2, self.h // 2, self.w // 2).astype(np.float32) - self.neutral
        u, v = (cv2.remap(p, *self.maps, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for p in uv)
        bgr = cv2.merge((y + self.bu * u, y + self.gu * u + self.gv * v, y + self.rv * v))
        np.clip(bgr, 0, 1, out=bgr)
        np.rint(bgr * 65535.0, out=bgr)
        return bgr.astype(np.uint16)

    def rgb_tensor(self, frame: np.ndarray) -> torch.Tensor:
        import torch

        # The writer can still be waiting for the preceding output. Only
        # wait for its input copy before reusing this one host allocation.
        self.uploaded.synchronize()
        np.copyto(self.pinned.numpy(), frame)
        data = self.pinned.to("cuda", non_blocking=True)
        self.uploaded.record()
        y = (data[:self.h].float() - self.black) * self.y_scale
        uv = data[self.h:].reshape(1, 2, self.h // 2, self.w // 2).float() - self.neutral
        u, v = torch.nn.functional.grid_sample(
            uv, self.grid, mode="bicubic", padding_mode="border", align_corners=False,
        )[0].unbind()
        return torch.stack((y + self.rv * v, y + self.gu * u + self.gv * v, y + self.bu * u), dim=-1)
