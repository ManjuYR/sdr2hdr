from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sdr2hdr.constants import LUMA_B, LUMA_G, LUMA_R
from sdr2hdr.masks import compute_chroma, compute_luma

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    F = None


@dataclass
class EnhancementMaps:
    expansion: np.ndarray
    contrast: np.ndarray
    protection: np.ndarray


def estimate_heuristic_maps(frame_linear: np.ndarray) -> EnhancementMaps:
    return heuristic_maps(np.clip(compute_luma(frame_linear), 0.0, 1.0), compute_chroma(frame_linear))


def heuristic_maps(luminance: np.ndarray, chroma_spread: np.ndarray) -> EnhancementMaps:
    smooth = cv2.blur(luminance, (11, 11), borderType=cv2.BORDER_REPLICATE)
    detail = np.clip(luminance - smooth, -0.2, 0.2)
    expansion = np.clip((luminance - 0.55) / 0.45, 0.0, 1.0)
    local_contrast = np.clip(np.abs(detail) * 6.0, 0.0, 1.0)
    protection = np.clip(1.0 - chroma_spread * 1.2, 0.0, 1.0)
    return EnhancementMaps(expansion=expansion, contrast=local_contrast, protection=protection)


def heuristic_maps_torch(
    luminance: torch.Tensor, chroma_spread: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    padded = F.pad(luminance[None, None], (5, 5, 5, 5), mode="replicate")
    smooth = F.avg_pool2d(padded, 11, stride=1)[0, 0]
    detail = torch.clamp(luminance - smooth, -0.2, 0.2)
    expansion = torch.clamp((luminance - 0.55) / 0.45, 0.0, 1.0)
    local_contrast = torch.clamp(torch.abs(detail) * 6.0, 0.0, 1.0)
    protection = torch.clamp(1.0 - chroma_spread * 1.2, 0.0, 1.0)
    return expansion, local_contrast, protection


class BaseEnhancer:
    def estimate(self, frame_linear: np.ndarray) -> EnhancementMaps:
        raise NotImplementedError


class HeuristicEnhancer(BaseEnhancer):
    """Fallback enhancer that approximates highlight/detail recovery maps."""

    def estimate(self, frame_linear: np.ndarray) -> EnhancementMaps:
        return estimate_heuristic_maps(frame_linear)


def _model_source(model_path: str) -> str | io.BytesIO:
    """Only the bundled export is known to tolerate layout changes and CUDA replay."""
    path = Path(model_path)
    # Avoid hashing or buffering large third-party models. The digest, not
    # the path or size, identifies the graph. Load the actual bytes checked.
    if path.stat().st_size == 2_299_548:
        with path.open("rb") as stream:
            data = stream.read(2_299_549)
        if hashlib.sha256(data).hexdigest() == "993df9cc9801bec1bdcd70f191af90876a933b5d09fa9ef8002b58e46c9aad55":
            return io.BytesIO(data)
    return str(path)


class TorchMapEnhancer(BaseEnhancer):
    """A trusted TorchScript model predicting signed residuals on linear BT.709 RGB."""

    def __init__(
        self, model_path: str, device: str = "cpu", inference_scale: float = 0.5,
        *, precision: str = "fp32",
    ) -> None:
        if torch is None:  # pragma: no cover - optional dependency
            raise RuntimeError("torch is not installed; install sdr2hdr[ai] to use model inference")
        if not callable(getattr(getattr(torch, "jit", None), "load", None)):
            raise RuntimeError("This PyTorch build lacks torch.jit.load. Install sdr2hdr[ai] with torch>=2.2,<2.16.")
        self.device = torch.device(device)
        if not 0.0 < inference_scale <= 1.0:
            raise ValueError("Invalid inference scale")
        if precision not in {"fp32", "fp16"} or (precision == "fp16" and self.device.type != "cuda"):
            raise ValueError("FP16 inference requires a CUDA model device.")
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        try:
            source = _model_source(model_path)
            self.bundled = isinstance(source, io.BytesIO)
            self.model = torch.jit.load(source, map_location=self.device).eval()
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Cannot load TorchScript enhancement model {model_path}: {exc}") from exc
        self.model.to(dtype=self.dtype)
        if self.bundled and self.device.type in {"cpu", "cuda"}:
            # Preserve the HWC input layout at the convolution boundary.
            self.model.to(memory_format=torch.channels_last)
        self.inference_scale = inference_scale

    def _target_size(self, height: int, width: int) -> tuple[int, int]:
        if self.inference_scale >= 0.999:
            return height, width
        return (
            max(64, int(round(height * self.inference_scale))),
            max(64, int(round(width * self.inference_scale))),
        )

    def _run_model(self, tensor: torch.Tensor) -> torch.Tensor:
        assert F is not None
        _, _, height, width = tensor.shape
        target_height, target_width = self._target_size(height, width)
        if (target_height, target_width) != (height, width):
            tensor = F.interpolate(
                tensor,
                size=(target_height, target_width),
                mode="bilinear",
                align_corners=False,
            )
        if not self.bundled:
            tensor = tensor.contiguous()
        with torch.inference_mode():
            output = self.model(tensor.to(dtype=self.dtype))
        if (not isinstance(output, torch.Tensor) or output.ndim != 4 or output.shape[:2] != (1, 3)
                or not output.is_floating_point() or min(output.shape[-2:]) < 1):
            raise ValueError("Enhancement model must return a floating tensor shaped [1, 3, H, W].")
        # A non-finite residual falls back to the heuristic for that component.
        output = torch.nan_to_num(output.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if tuple(output.shape[-2:]) != (height, width):
            output = F.interpolate(output, size=(height, width), mode="bilinear", align_corners=False)
        return output

    def estimate_torch(
        self, frame_linear_t: torch.Tensor, *, strength: float = 1.0,
        analysis: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not 0 <= strength <= 1:
            raise ValueError("AI strength must be in [0, 1]")
        frame = frame_linear_t.to(self.device, dtype=torch.float32)
        if analysis is None or frame.device != frame_linear_t.device:
            luma = (frame[..., 0] * LUMA_R + frame[..., 1] * LUMA_G + frame[..., 2] * LUMA_B).clamp_(0, 1)
            analysis = luma, frame.amax(dim=2) - frame.amin(dim=2)
        base_expansion, base_contrast, base_protection = heuristic_maps_torch(*analysis)
        if strength == 0:
            return base_expansion, base_contrast, base_protection
        tensor = frame.permute(2, 0, 1).unsqueeze(0)
        output = self._run_model(tensor).squeeze(0) * strength
        expansion = torch.clamp(base_expansion + output[0], 0.0, 1.0)
        contrast = torch.clamp(base_contrast + output[1], 0.0, 1.0)
        protection = torch.clamp(base_protection + output[2], 0.0, 1.0)
        return expansion, contrast, protection

    def estimate(
        self, frame_linear: np.ndarray, *, strength: float = 1.0,
        analysis: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> EnhancementMaps:
        if not 0 <= strength <= 1:
            raise ValueError("AI strength must be in [0, 1]")
        maps = heuristic_maps(*analysis) if analysis is not None else estimate_heuristic_maps(frame_linear)
        if strength == 0:
            return maps
        tensor = torch.from_numpy(np.ascontiguousarray(frame_linear)).to(self.device, dtype=torch.float32)
        with torch.inference_mode():
            residual = self._run_model(tensor.permute(2, 0, 1)[None])[0].cpu().numpy()
        for base, delta in zip((maps.expansion, maps.contrast, maps.protection), residual):
            np.clip(base + strength * delta, 0.0, 1.0, out=base)
        return maps
