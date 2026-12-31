from __future__ import annotations

import platform
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import cv2
import numpy as np

from sdr2hdr.ai import BaseEnhancer, HeuristicEnhancer, TorchMapEnhancer, heuristic_maps, heuristic_maps_torch
from sdr2hdr.color import (
    DEFAULT_INPUT_EOTF,
    INPUT_EOTF_OPTIONS,
    POWER_EOTFS,
    decode_bgr,
    fit_rec2020,
    infer_sdr_eotf,
    linear_to_pq,
    pack_cpu_yuv420p10,
    rgb_matrix,
    yuv420p10_planes,
)
from sdr2hdr.color import REC709_TO_REC2020 as REC709_TO_REC2020
from sdr2hdr.color import bt1886_to_linear as bt1886_to_linear
from sdr2hdr.color import srgb_to_linear as srgb_to_linear
from sdr2hdr.constants import (
    GRAY_B,
    GRAY_G,
    GRAY_R,
    LUMA_B,
    LUMA_G,
    LUMA_R,
    PQ_C1,
    PQ_C2,
    PQ_C3,
    PQ_M1,
    PQ_M2,
)
from sdr2hdr.masks import (
    apply_near_white_rolloff,
    build_ai_gate,
    compute_adaptive_highlight_boost,
    compute_chroma,
    compute_luma,
    estimate_clipped_white_mask,
    estimate_high_chroma_mask,
    estimate_memory_color_mask,
    estimate_noise_mask,
    estimate_skin_mask,
    estimate_sky_mask,
    estimate_specular_mask,
    estimate_subtitle_mask,
    estimate_subtitle_mask_fast,
    limit_ai_highlight_expansion,
    max_rgb,
)

if TYPE_CHECKING:
    from sdr2hdr._cuda_graph import FrameGraph
    from sdr2hdr._cuda_pack import CudaPacker

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    F = None


def apply_matrix(frame: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return np.maximum(cv2.transform(frame, matrix), 0.0)


def bilateral_detail_boost(luma: np.ndarray, amount: float, scale: float = 1.0) -> np.ndarray:
    sigma_space = 5.0 * scale
    base = cv2.bilateralFilter(luma.astype(np.float32), d=0, sigmaColor=0.08, sigmaSpace=sigma_space)
    detail = luma - base
    return np.clip(luma + detail * amount, 0.0, 2.0)


def fast_detail_boost(luma: np.ndarray, amount: float, scale: float = 1.0) -> np.ndarray:
    sigma = 1.2 * scale
    base = cv2.GaussianBlur(luma.astype(np.float32), (0, 0), sigma)
    detail = luma - base
    return np.clip(luma + detail * amount, 0.0, 2.0)


@dataclass
class ProcessorConfig:
    peak_nits: float = 1000.0
    ai_strength: float = 0.35
    detail_boost: float = 0.25
    scene_smoothing: float = 0.88
    scene_cut_threshold: float = 0.16
    highlight_boost: float = 1.2
    subtitle_protection: float = 0.85
    shadow_noise_floor: float = 0.075
    skin_protection: float = 0.55
    shadow_rolloff: float = 0.45
    processing_scale: float = 1.0
    fast_mode: bool = False
    backend: str = "auto"
    clipped_white_protection: float = 0.65
    near_white_rolloff_start: float = 0.78
    near_white_rolloff_strength: float = 0.6
    adaptive_highlight: bool = True
    adaptive_highlight_min: float = 0.55
    adaptive_highlight_max: float = 1.05
    temporal_stability_strength: float = 0.72
    shadow_lift_limit: float = 0.55
    diffuse_white_nits: float | None = None
    input_eotf: str = DEFAULT_INPUT_EOTF
    dither_strength: float = 1.0
    input_primaries: str = "bt709"
    output_yuv420: bool = False

    def validate(self) -> None:
        if self.input_eotf not in INPUT_EOTF_OPTIONS:
            raise ValueError(f"Unsupported input EOTF: {self.input_eotf}")
        if not 0 < self.peak_nits <= 10000:
            raise ValueError("Peak luminance must be in (0, 10000] cd/m²")
        if self.diffuse_white_nits is not None and not 0 < self.diffuse_white_nits <= self.peak_nits:
            raise ValueError("Diffuse white must be positive and no higher than peak luminance")
        if not 0.0 < self.processing_scale <= 1.0 or not 0.0 <= self.ai_strength <= 1.0:
            raise ValueError("Invalid processing scale or AI strength")
        if not np.isfinite(self.dither_strength) or self.dither_strength < 0:
            raise ValueError("Dither strength must be finite and non-negative")
        if any(isinstance(v, (float, np.floating)) and not np.isfinite(v) for v in vars(self).values()):
            raise ValueError("Processor parameters must be finite")


class TemporalState:
    def __init__(self) -> None:
        self.prev_luma_mean: float | None = None
        self.exposure_gain: float = 1.0
        self.prev_luma_small: np.ndarray | None = None
        self.prev_chroma_small: np.ndarray | None = None
        self.prev_rgb_grid: np.ndarray | None = None
        self.scene_highlight_boost: float | None = None
        self.prev_gain_small: np.ndarray | None = None
        self.prev_gain_small_t: torch.Tensor | None = None
        self.prev_scene_t: torch.Tensor | None = None
        self.prev_rgb_grid_t: torch.Tensor | None = None
        self.exposure_t: torch.Tensor | None = None
        self.scene_boost_t: torch.Tensor | None = None

    def reset(self, luma_mean: float, luma_small: np.ndarray, chroma_small: np.ndarray) -> float:
        self.prev_luma_mean = luma_mean
        self.prev_luma_small = luma_small
        self.prev_chroma_small = chroma_small
        self.exposure_gain = np.clip(0.22 / max(luma_mean, 1e-4), 0.85, 1.35)
        self.scene_highlight_boost = None
        self.prev_gain_small = None
        self.prev_rgb_grid = self.prev_rgb_grid_t = None
        self.prev_gain_small_t = self.prev_scene_t = self.exposure_t = self.scene_boost_t = None
        return float(self.exposure_gain)

    def scene_change_score(self, luma_small: np.ndarray, chroma_small: np.ndarray) -> float:
        if self.prev_luma_small is None or self.prev_chroma_small is None:
            return 0.0
        luma_delta = float(np.mean(np.abs(luma_small - self.prev_luma_small)))
        chroma_delta = float(np.mean(np.abs(chroma_small - self.prev_chroma_small)))
        return luma_delta * 0.7 + chroma_delta * 0.3

    def update(
        self,
        luma_mean: float,
        smoothing: float,
        luma_small: np.ndarray,
        chroma_small: np.ndarray,
        scene_cut_threshold: float,
        rgb_mean: np.ndarray | None = None,
    ) -> tuple[float, bool]:
        target = float(np.clip(0.22 / max(luma_mean, 1e-4), 0.85, 1.35))
        scene_cut = self.scene_change_score(luma_small, chroma_small) >= scene_cut_threshold
        if rgb_mean is not None and self.prev_rgb_grid is not None:
            # Take the spread of signed RGB changes in each spatial bin
            # before averaging. Opposing hue shifts would otherwise cancel.
            shift = np.ptp(rgb_mean - self.prev_rgb_grid, axis=-1)
            scene_cut |= float(np.mean(shift)) * 0.3 >= scene_cut_threshold
        self.prev_rgb_grid = rgb_mean
        if self.prev_luma_mean is None or scene_cut:
            self.exposure_gain = target
        else:
            alpha = float(np.clip(smoothing, 0.0, 0.99))
            self.exposure_gain = self.exposure_gain * alpha + target * (1.0 - alpha)
        self.prev_luma_mean = luma_mean
        self.prev_luma_small = luma_small
        self.prev_chroma_small = chroma_small
        return self.exposure_gain, scene_cut

    def stabilize_gain_map(
        self,
        gain_map: np.ndarray,
        strength: float,
        scene_cut: bool,
        motion: np.ndarray | None = None,
    ) -> np.ndarray:
        if strength <= 0.0:
            return gain_map
        small = downsample_map(gain_map)
        if self.prev_gain_small is None or scene_cut:
            self.prev_gain_small = small
            return gain_map
        # Smooth only the low-frequency correction. Preserve the spatial detail
        # of the current frame and reject stale history in moving regions.
        alpha = min(strength, 0.99) * (1.0 if motion is None else 1.0 - motion)
        correction = np.clip((self.prev_gain_small - small) * alpha, -0.025, 0.025)
        self.prev_gain_small = small + correction
        return gain_map + cv2.resize(correction, (gain_map.shape[1], gain_map.shape[0]))


def downsample_map(image: np.ndarray, size: int = 32) -> np.ndarray:
    # Match torch adaptive average pooling: each bin includes pixels between
    # floor(i*n/size) and ceil((i+1)*n/size). INTER_AREA uses fractional
    # weights instead, which made moving edges trigger different exposure maps.
    height, width = image.shape[:2]
    if not (height % size or width % size):
        return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    indices = np.arange(size)
    x0, x1 = indices * width // size, ((indices + 1) * width + size - 1) // size
    if image.ndim == 3:
        # Sum complete row bands first. A full RGB integral would require
        # another 190 MiB of float64 storage for a single UHD picture.
        y0, y1 = indices * height // size, ((indices + 1) * height + size - 1) // size
        bands = np.concatenate([cv2.reduce(image[a:b], 0, cv2.REDUCE_AVG, dtype=cv2.CV_64F)
                                for a, b in zip(y0, y1)])
        integral = cv2.integral(bands, sdepth=cv2.CV_64F)
        sums = np.diff(integral[:, x1] - integral[:, x0], axis=0)
        return (sums / (x1 - x0)[None, :, None]).astype(np.float32)
    rows = indices[:, None]
    y0, y1 = rows * height // size, ((rows + 1) * height + size - 1) // size
    integral = cv2.integral(image, sdepth=cv2.CV_64F)
    total = integral[y1, x1] - integral[y1, x0] - integral[y0, x1] + integral[y0, x0]
    return (total / ((y1 - y0) * (x1 - x0))).astype(np.float32)


def limit_shadow_lift(relight: np.ndarray, luma: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return relight
    shadow = 1.0 - np.clip(luma / 0.32, 0.0, 1.0)
    capped = np.minimum(relight, 1.0 + strength)
    return np.clip(relight * (1.0 - shadow) + capped * shadow, 0.0, 4.0)


def _xpu_is_available() -> bool:
    if torch is None:
        return False
    xpu = getattr(torch, "xpu", None)
    is_available = getattr(xpu, "is_available", None)
    if not callable(is_available):
        return False
    try:
        return bool(is_available())
    except Exception:
        return False


@dataclass
class PendingFrame:
    """Pinned storage belongs to the writer until it has consumed the frame."""

    array: np.ndarray
    ready: torch.cuda.Event

    def wait(self) -> np.ndarray:
        self.ready.synchronize()
        return self.array


class SDRToHDRProcessor:
    def __init__(self, config: ProcessorConfig, enhancer: BaseEnhancer | None = None) -> None:
        config.validate()
        if config.input_eotf == "auto":
            # File conversion resolves the stream tags first. Direct RGB/BGR frames have no tags.
            config = replace(config, input_eotf=infer_sdr_eotf(None, rgb=True))
        self.config = config
        self._to_2020 = rgb_matrix(config.input_primaries, "bt2020")
        self._fit_gamut = bool(self._to_2020.min() < -1e-7)
        self._to_709 = None if config.input_primaries == "bt709" else rgb_matrix(config.input_primaries, "bt709")
        self.enhancer = enhancer or HeuristicEnhancer()
        self.state = TemporalState()
        self.torch_device = self._resolve_torch_device()
        self._rec2020_t: torch.Tensor | None = None
        self._laplacian_kernel_t: torch.Tensor | None = None
        self._sky_gradient_t: torch.Tensor | None = None
        self._sky_gradient_height: int | None = None
        self._scaled_shape_cache: dict[tuple[int, int], tuple[int, int]] = {}
        self._light_levels: tuple[float, float] = (0.0, 0.0)
        self._light_levels_t: torch.Tensor | None = None
        self._dither_noise: np.ndarray | None = None
        self._dither_noise_t: torch.Tensor | None = None
        self._to_709_t: torch.Tensor | None = None
        self._pinned_rgb_t: torch.Tensor | None = None
        self.frame_graph: FrameGraph | None = None
        self.cuda_packer: CudaPacker | None = None
        if torch is not None and self.torch_device is not None:
            self._rec2020_t = torch.from_numpy(self._to_2020).to(self.torch_device)
            if self._to_709 is not None:
                self._to_709_t = torch.from_numpy(self._to_709).to(self.torch_device)
            self._laplacian_kernel_t = torch.tensor(
                [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                device=self.torch_device,
                dtype=torch.float32,
            )

    def get_measured_max_cll(self) -> tuple[int, int]:
        """MaxRGB peak and maximum frame-average MaxRGB, before dither and coding."""
        levels = self._light_levels if self._light_levels_t is None else self._light_levels_t.tolist()
        white = self.config.diffuse_white_nits or self.config.peak_nits
        return round(levels[0] * white), round(levels[1] * white)

    def _update_light_levels(self, maximum: np.ndarray) -> None:
        peak, fall = self._light_levels
        self._light_levels = max(peak, float(maximum.max())), max(fall, float(maximum.mean(dtype=np.float64)))

    def _torch_update_light_levels(self, maximum: torch.Tensor) -> None:
        levels = torch.stack((maximum.amax(), maximum.mean()))
        if self._light_levels_t is not None:
            levels = torch.maximum(levels, self._light_levels_t)
        self._light_levels_t = levels

    def _resolve_torch_device(self) -> str | None:
        if torch is None:
            return None
        if self.config.backend == "numpy":
            return None
        if self.config.backend == "directml":
            return None
        if self.config.backend == "torch-cpu":
            return "cpu"
        if self.config.backend == "cuda":
            return "cuda" if torch.cuda.is_available() else None
        if self.config.backend == "xpu":
            return "xpu" if _xpu_is_available() else None
        if self.config.backend == "mps":
            return "mps" if torch.backends.mps.is_available() else None
        if platform.system() == "Windows":
            if torch.cuda.is_available():
                return "cuda"
            if _xpu_is_available():
                return "xpu"
            return None
        if platform.system() == "Darwin" and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        if _xpu_is_available():
            return "xpu"
        return None

    @property
    def _is_cuda(self) -> bool:
        return self.torch_device is not None and str(self.torch_device).startswith("cuda")

    @property
    def _is_xpu(self) -> bool:
        return self.torch_device is not None and str(self.torch_device).startswith("xpu")

    @property
    def _is_mps(self) -> bool:
        return self.torch_device is not None and str(self.torch_device) == "mps"

    def _scene_highlight_boost(
        self,
        skin_ratio: float,
        specular_ratio: float,
        sky_ratio: float,
        clipped_white_ratio: float,
        scene_cut: bool,
    ) -> float:
        if not self.config.adaptive_highlight:
            return self.config.highlight_boost
        if self.state.scene_highlight_boost is None or scene_cut:
            self.state.scene_highlight_boost = compute_adaptive_highlight_boost(
                self.config.highlight_boost,
                clipped_white_ratio,
                skin_ratio,
                specular_ratio,
                sky_ratio,
                self.config.adaptive_highlight_min,
                self.config.adaptive_highlight_max,
            )
        return self.state.scene_highlight_boost

    def _tensor_from_bgr(self, frame: np.ndarray) -> torch.Tensor:
        """Transfer packed integers once, keeping RGB conversion on the device."""
        if self._is_cuda:
            dtype = torch.uint8 if frame.dtype == np.uint8 else getattr(torch, "uint16", torch.float32)
            buf = self._pinned_rgb_t
            if buf is None or buf.shape != frame.shape or buf.dtype != dtype:
                buf = self._pinned_rgb_t = torch.empty(frame.shape, dtype=dtype, pin_memory=True)
            np.copyto(buf.numpy(), frame)
            packed = buf.to(self.torch_device, non_blocking=True)
        else:
            if frame.dtype == np.uint16 and (self._is_mps or not hasattr(torch, "uint16")):
                frame = frame.astype(np.float32)
            packed = torch.from_numpy(np.ascontiguousarray(frame)).to(self.torch_device, dtype=torch.float32)
        return packed.float().flip(-1).div_(255.0 if frame.dtype == np.uint8 else 65535.0)

    def _torch_compute_luma(self, frame_linear: torch.Tensor) -> torch.Tensor:
        return frame_linear[..., 0] * LUMA_R + frame_linear[..., 1] * LUMA_G + frame_linear[..., 2] * LUMA_B

    def _torch_srgb_to_linear(self, frame: torch.Tensor) -> torch.Tensor:
        return torch.where(
            frame <= 0.04045,
            frame / 12.92,
            torch.pow((frame + 0.055) / 1.055, 2.4),
        )

    def _torch_bt1886_to_linear(self, frame: torch.Tensor) -> torch.Tensor:
        return torch.pow(torch.clamp(frame, 0.0, 1.0), 2.4)

    def _torch_decode_to_linear(self, frame: torch.Tensor) -> torch.Tensor:
        if self.config.input_eotf == "linear":
            return frame
        if self.config.input_eotf in POWER_EOTFS:
            return torch.pow(frame, POWER_EOTFS[self.config.input_eotf])
        if self.config.input_eotf == "bt1886":
            return self._torch_bt1886_to_linear(frame)
        return self._torch_srgb_to_linear(frame)

    def _torch_linear_to_pq(self, frame: torch.Tensor) -> torch.Tensor:
        white = self.config.diffuse_white_nits or self.config.peak_nits
        normalized = torch.clamp(frame * (white / 10000.0), 0.0, self.config.peak_nits / 10000.0)
        power = torch.pow(normalized, PQ_M1)
        return torch.pow((PQ_C1 + PQ_C2 * power) / (1.0 + PQ_C3 * power), PQ_M2)

    def _noise(self, height: int, width: int) -> np.ndarray:
        # One stationary achromatic TPDF field per resolution avoids chroma
        # speckle and visible shimmer on static regions. Do not touch global RNG.
        if self._dither_noise is None or self._dither_noise.shape != (height, width, 1):
            rng = np.random.default_rng(0)
            shape = (height, width, 1)
            noise = rng.random(shape, dtype=np.float32)
            noise -= rng.random(shape, dtype=np.float32)
            noise *= self.config.dither_strength / 1023.0
            self._dither_noise = noise
        return self._dither_noise

    def _torch_noise(self, frame: torch.Tensor) -> torch.Tensor | None:
        if self.config.dither_strength <= 0.0:
            return None
        if self._dither_noise_t is None or self._dither_noise_t.shape[:2] != frame.shape[:2]:
            self._dither_noise_t = torch.from_numpy(self._noise(*frame.shape[:2])).to(frame.device)
        return self._dither_noise_t

    def _torch_apply_dither(self, frame_pq: torch.Tensor) -> torch.Tensor:
        noise = self._torch_noise(frame_pq)
        return frame_pq if noise is None else frame_pq + noise * torch.clamp(frame_pq * 1023.0, max=1.0)

    def _apply_dither_np(self, frame_pq: np.ndarray) -> np.ndarray:
        if self.config.dither_strength <= 0.0:
            return frame_pq
        return frame_pq + self._noise(*frame_pq.shape[:2]) * np.minimum(frame_pq * 1023.0, 1.0)

    def _torch_downsample(self, image: torch.Tensor, size: int = 32) -> torch.Tensor:
        assert F is not None
        if image.ndim == 3:
            if self._is_mps and any(length % size for length in image.shape[:2]):
                return torch.stack([self._torch_downsample(c, size) for c in image.unbind(-1)], -1)
            return F.adaptive_avg_pool2d(image.permute(2, 0, 1), size).permute(1, 2, 0)
        if self._is_mps and any(length % size for length in image.shape):
            # MPS adaptive pooling requires divisible sizes on some builds.
            # Keep every pixel in each pooling bin, including moving thin lines.
            # Separable sums avoid subtracting large 2D float32 integrals.
            def pool_rows(x):
                width = x.shape[1]
                i = torch.arange(size, device=x.device, dtype=torch.int32)
                starts = i * width // size
                stops = ((i + 1) * width + size - 1) // size
                prefix = F.pad(x.cumsum(dim=1), (1, 0))
                sums = prefix.index_select(1, stops) - prefix.index_select(1, starts)
                return sums / (stops - starts).to(x.dtype)

            return pool_rows(pool_rows(image).T.contiguous()).T.contiguous()
        return F.adaptive_avg_pool2d(image[None, None], size)[0, 0]

    def _torch_blur(self, image: torch.Tensor, kernel: int = 5) -> torch.Tensor:
        assert F is not None
        padding = kernel // 2
        padded = F.pad(image[None, None], (padding,) * 4, mode="replicate")
        return F.avg_pool2d(padded, kernel, stride=1)[0, 0]

    def _torch_resize_map(self, image: torch.Tensor, height: int, width: int) -> torch.Tensor:
        assert F is not None
        return F.interpolate(image[None, None], size=(height, width), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)

    def _torch_laplacian(self, image: torch.Tensor) -> torch.Tensor:
        assert F is not None
        assert self._laplacian_kernel_t is not None
        padded = F.pad(image[None, None], (1, 1, 1, 1), mode="replicate")
        return F.conv2d(padded, self._laplacian_kernel_t[None, None])[0, 0]

    def _torch_dilate(self, image: torch.Tensor, kernel: int = 3) -> torch.Tensor:
        assert F is not None
        padding = kernel // 2
        return F.max_pool2d(image[None, None], kernel, stride=1, padding=padding).squeeze(0).squeeze(0)

    @staticmethod
    def _torch_clipped_white_mask(
        luma_unit: torch.Tensor, neutral: torch.Tensor, detail: torch.Tensor,
    ) -> torch.Tensor:
        bright = torch.clamp((luma_unit - 0.72) / 0.22, 0.0, 1.0)
        flat = 1.0 - torch.clamp(detail / 0.035, 0.0, 1.0)
        return torch.clamp(bright * (0.5 + 0.5 * neutral) * flat, 0.0, 1.0)

    @staticmethod
    def _torch_high_chroma_mask(
        maximum: torch.Tensor, chroma: torch.Tensor, luma_unit: torch.Tensor,
    ) -> torch.Tensor:
        saturation = chroma / maximum.clamp_min(1e-4)
        midtone = 1.0 - torch.clamp(torch.abs(luma_unit - 0.45) / 0.45, 0.0, 1.0)
        vivid = torch.clamp((saturation - 0.18) / 0.42, 0.0, 1.0)
        return torch.clamp(vivid * (0.35 + 0.65 * midtone), 0.0, 1.0)

    def _torch_memory_color_mask(self, frame_linear_t: torch.Tensor, luma_unit: torch.Tensor) -> torch.Tensor:
        dt = frame_linear_t.dtype
        r = frame_linear_t[..., 0]
        g = frame_linear_t[..., 1]
        b = frame_linear_t[..., 2]
        sum_rgb = torch.clamp(r + g + b, min=1e-6)
        rn = r / sum_rgb
        gn = g / sum_rgb
        bn = b / sum_rgb
        foliage = ((gn > rn) & (gn > bn) & (gn > 0.34)).to(dt) * torch.clamp((gn - bn) * 3.2, 0.0, 1.0)
        warm = ((rn > gn) & (gn > bn) & (rn > 0.38)).to(dt) * torch.clamp((rn - bn) * 2.8, 0.0, 1.0)
        cyan_blue = ((bn > rn) & (bn > 0.32)).to(dt) * torch.clamp((bn - rn) * 3.0, 0.0, 1.0)
        valid_luma = torch.clamp((luma_unit - 0.08) / 0.22, 0.0, 1.0) * (
            1.0 - torch.clamp((luma_unit - 0.92) / 0.08, 0.0, 1.0)
        )
        return torch.clamp(torch.maximum(torch.maximum(foliage, warm), cyan_blue) * valid_luma, 0.0, 1.0)

    def _torch_near_white_rolloff(self, luma_unit: torch.Tensor) -> torch.Tensor:
        if self.config.near_white_rolloff_strength <= 0.0:
            return torch.ones_like(luma_unit)
        ramp = torch.clamp(
            (luma_unit - self.config.near_white_rolloff_start)
            / max(1.0 - self.config.near_white_rolloff_start, 1e-4),
            0.0,
            1.0,
        )
        return 1.0 - ramp * self.config.near_white_rolloff_strength

    def _torch_limit_ai_highlight_expansion(
        self,
        expansion: torch.Tensor,
        luma_unit: torch.Tensor,
        clipped_white_mask: torch.Tensor,
        rolloff: torch.Tensor,
    ) -> torch.Tensor:
        near_white = torch.clamp((luma_unit - 0.7) / 0.25, 0.0, 1.0)
        suppression = torch.clamp(clipped_white_mask * 0.85 + near_white * (1.0 - rolloff) * 0.75, 0.0, 0.95)
        return torch.clamp(expansion * (1.0 - suppression), 0.0, 1.0)

    def _torch_limit_shadow_lift(self, relight: torch.Tensor, luma: torch.Tensor) -> torch.Tensor:
        if self.config.shadow_lift_limit <= 0.0:
            return relight
        shadow = 1.0 - torch.clamp(luma / 0.32, 0.0, 1.0)
        capped = torch.minimum(relight, torch.full_like(relight, 1.0 + self.config.shadow_lift_limit))
        return torch.clamp(relight * (1.0 - shadow) + capped * shadow, 0.0, 4.0)

    def _torch_scene(
        self, luma: torch.Tensor, chroma: torch.Tensor, linear: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Keep scene statistics, cut detection and exposure on the compute device."""
        rgb_grid = self._torch_downsample(linear)
        scene = torch.stack((self._torch_compute_luma(rgb_grid), self._torch_downsample(chroma)))
        target = (0.22 / luma.mean().clamp_min(1e-4)).clamp(0.85, 1.35)
        state = self.state
        if state.prev_scene_t is None:
            cut = torch.ones((), dtype=torch.bool, device=luma.device)
            motion = torch.ones_like(scene[0])
        else:
            diff = (scene - state.prev_scene_t).abs()
            score = diff[0] * 0.7 + diff[1] * 0.3
            cut = score.mean() >= self.config.scene_cut_threshold
            if state.prev_rgb_grid_t is not None:
                shift = rgb_grid - state.prev_rgb_grid_t
                hue = shift.amax(dim=-1) - shift.amin(dim=-1)
                cut = cut | (hue.mean() * 0.3 >= self.config.scene_cut_threshold)
                score = torch.maximum(score, hue * 0.3)
            motion = (score * 10.0).clamp(0.0, 1.0)
        if state.exposure_t is not None:
            smooth = min(max(self.config.scene_smoothing, 0.0), 0.99)
            target = torch.where(cut, target, state.exposure_t * smooth + target * (1.0 - smooth))
        state.prev_scene_t = scene
        state.prev_rgb_grid_t = rgb_grid
        state.exposure_t = target
        return target, cut, motion, scene[0]

    def _torch_stabilize_gain_map(
        self, gain_map: torch.Tensor, strength: float, scene_cut: torch.Tensor, motion: torch.Tensor,
    ) -> torch.Tensor:
        if strength <= 0.0:
            return gain_map
        small = self._torch_downsample(gain_map)
        prev = self.state.prev_gain_small_t
        if prev is None:
            self.state.prev_gain_small_t = small
            return gain_map
        alpha = min(strength, 0.99) * (1.0 - motion)
        correction = torch.where(scene_cut, 0.0, ((prev - small) * alpha).clamp(-0.025, 0.025))
        self.state.prev_gain_small_t = small + correction
        return gain_map + self._torch_resize_map(correction, *gain_map.shape)

    def _torch_skin_mask(self, frame_linear_t: torch.Tensor) -> torch.Tensor:
        r = frame_linear_t[..., 0]
        g = frame_linear_t[..., 1]
        b = frame_linear_t[..., 2]
        sum_rgb = torch.clamp(r + g + b, min=1e-6)
        rn = r / sum_rgb
        gn = g / sum_rgb
        skin = (
            (rn > 0.32)
            & (rn < 0.55)
            & (gn > 0.24)
            & (gn < 0.42)
            & (r > b)
            & (g > b * 0.85)
        )
        return skin.to(frame_linear_t.dtype)

    def _torch_subtitle_mask(self, frame_rgb_t: torch.Tensor, luma_unit: torch.Tensor) -> torch.Tensor:
        height = frame_rgb_t.shape[0]
        band_start = int(height * 0.68)
        band_full = int(height * 0.76)
        # Include the context row for both the Laplacian and the dilation.
        top = max(0, band_start - 1)
        band = frame_rgb_t[top:]
        gray = band[..., 0] * GRAY_R + band[..., 1] * GRAY_G + band[..., 2] * GRAY_B
        fade = gray.new_ones(height - top)
        fade[:band_start - top] = 0
        if band_full > band_start:
            fade[band_start - top:band_full - top] = torch.linspace(
                0.0, 1.0, band_full - band_start, device=gray.device, dtype=gray.dtype,
            )
        bright = gray > 0.82
        low_chroma = torch.std(band, dim=2, unbiased=False) < 0.08
        edge = self._torch_laplacian(gray).abs() > 0.12
        mask = torch.zeros_like(luma_unit)
        mask[top:] = self._torch_dilate((bright & low_chroma & edge) * fade[:, None], 3)
        return mask

    def _torch_subtitle_mask_fast(self, frame_rgb_t: torch.Tensor, luma_unit: torch.Tensor) -> torch.Tensor:
        assert F is not None
        height, width = luma_unit.shape
        band_start = int(height * 0.68)
        rgb_band = frame_rgb_t[band_start:]
        gray_band = rgb_band[..., 0] * GRAY_R + rgb_band[..., 1] * GRAY_G + rgb_band[..., 2] * GRAY_B
        small_width = max(64, width // 2)
        small_height = max(16, gray_band.shape[0] // 2)
        gray_small = F.interpolate(
            gray_band[None, None],
            size=(small_height, small_width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
        rgb_small = F.interpolate(
            rgb_band.permute(2, 0, 1)[None],
            size=(small_height, small_width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).permute(1, 2, 0)
        bright = (gray_small > 0.82).to(torch.float32)
        low_chroma = (torch.std(rgb_small, dim=2, unbiased=False) < 0.08).to(torch.float32)
        edge = (torch.abs(gray_small - self._torch_blur(gray_small, 3)) > 0.035).to(torch.float32)
        mask_small = bright * low_chroma * edge
        mask_small = self._torch_dilate(mask_small, 3)
        mask_band = F.interpolate(
            mask_small[None, None],
            size=(height - band_start, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
        band_full = int(height * 0.76)
        ramp_rows = band_full - band_start
        fade = gray_band.new_ones(height - band_start)
        if ramp_rows > 0:
            fade[:ramp_rows] = torch.linspace(0.0, 1.0, ramp_rows, device=fade.device, dtype=fade.dtype)
        mask = torch.zeros_like(luma_unit)
        mask[band_start:, :] = torch.clamp(mask_band * fade[:, None], 0.0, 1.0)
        return mask

    def _get_scaled_shape(self, original_height: int, original_width: int) -> tuple[int, int]:
        cache_key = (original_height, original_width)
        if cache_key not in self._scaled_shape_cache:
            scaled_width = min(original_width, max(64, round(original_width * self.config.processing_scale)))
            scaled_height = min(original_height, max(64, round(original_height * self.config.processing_scale)))
            self._scaled_shape_cache[cache_key] = (scaled_height, scaled_width)
        return self._scaled_shape_cache[cache_key]

    def _get_sky_gradient(self, height: int) -> torch.Tensor:
        assert torch is not None
        if self._sky_gradient_t is None or self._sky_gradient_height != height:
            self._sky_gradient_t = torch.linspace(1.0, 0.0, height, device=self.torch_device)[:, None]
            self._sky_gradient_height = height
        return self._sky_gradient_t

    def process_frame_tensor(
        self, frame_rgb_t: torch.Tensor, *, defer_readback: bool = False,
    ) -> np.ndarray | PendingFrame:
        """Consume normalized HWC RGB, including CPU OpenVINO outputs on an accelerator."""
        if torch is None or self.torch_device is None:
            raise ValueError("Tensor processing requires a torch backend")
        if frame_rgb_t.ndim != 3 or frame_rgb_t.shape[-1] != 3 or min(frame_rgb_t.shape) < 1 or not frame_rgb_t.is_floating_point():
            raise ValueError("Expected a non-empty HWC RGB floating point tensor")
        with torch.inference_mode():
            rgb = frame_rgb_t.to(self.torch_device, dtype=torch.float32)
            rgb = torch.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
            return self._process_device_tensor(rgb, defer_readback=defer_readback)

    def _gain(
        self, luma, blur, neighborhood, exposure, scene_boost, highlight_mask, rolloff,
        limited_expansion, protection, noise, contrast, ai_gate,
    ):
        """A scalar gain in linear light, shared by NumPy and torch.

        Masks are estimated at working resolution. Only the correction is
        interpolated, never the source image. A neutral gain at black avoids
        dark history leaking into the next frame.
        """
        highlight = (scene_boost * highlight_mask + 0.4 * limited_expansion) * rolloff
        highlight *= (1.0 - noise * self.config.shadow_rolloff) * (1.0 - protection * self.config.shadow_rolloff)
        if self.config.diffuse_white_nits is not None:
            # Flat diffuse surfaces stay at their reference brightness. Reserve
            # expansion for highlights above the local white threshold.
            highlight *= ((luma - neighborhood - 0.04) / 0.36).clip(0.0, 1.0)
        else:
            # Vivid may adapt the midtones. Fade exposure at white and limit
            # the total change at full resolution in _finish_*.
            highlight += (exposure - 1.0) * (1.0 - luma)
        detail = ((luma - blur) / (luma + 0.04)).clip(-0.35, 0.35)
        detail *= self.config.detail_boost * (0.35 + 0.65 * contrast * ai_gate)
        detail *= (1.0 - noise) * (1.0 - 0.7 * protection)
        return (1.0 + highlight + detail).clip(0.5, 1.9)

    def _highlight_threshold(self, small, height: int, width: int):
        """Reject edges of broad bright areas while keeping isolated lights.

        In a two-level patch with background B and highlight H covering a
        fraction f, mean - B = f * (H - B). Extrapolating this contrast by
        four suppresses expansion at f >= 1/4, including half-plane edges.
        Evaluate on the existing 32x32 scene grid for resolution independence.
        """
        if self.config.diffuse_white_nits is None:
            return None
        if isinstance(small, np.ndarray):
            floor = cv2.erode(small, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_REPLICATE)
            average = cv2.blur(small, (7, 7), borderType=cv2.BORDER_REPLICATE)
            return cv2.resize(average + 3.0 * (average - floor), (width, height))
        floor = -self._torch_dilate(-small, 7)
        average = self._torch_blur(small, 7)
        return self._torch_resize_map(average + 3.0 * (average - floor), height, width)

    def _process_device_tensor(
        self, frame_rgb_t: torch.Tensor, *, defer_readback: bool = False,
    ) -> np.ndarray | PendingFrame:
        if self.frame_graph is not None:
            # Don't leave host work waiting on an event during graph capture.
            defer_readback &= self.frame_graph.graph is not None
            packed = self.frame_graph.render(self, frame_rgb_t)
        else:
            packed = self._render_torch(frame_rgb_t)
        if self._is_cuda and packed.dtype != torch.float32:
            return self._to_pinned_output(packed, defer_readback)
        return packed.cpu().numpy().astype(np.uint16, copy=False)

    def _render_torch(self, frame_rgb_t: torch.Tensor) -> torch.Tensor:
        assert torch is not None and self._rec2020_t is not None
        original = self._torch_decode_to_linear(frame_rgb_t)
        gain = self._torch_gain_map(frame_rgb_t, original)
        return self._finish_torch(original, gain)

    def _torch_masks(self, frame_linear_t, luma_unit, chroma, maximum, blur):
        vertical = self._get_sky_gradient(frame_linear_t.shape[0])
        if self.cuda_packer is not None:
            masks = self.cuda_packer.masks(frame_linear_t, luma_unit, chroma, maximum, blur, vertical,
                                           self.config.shadow_noise_floor)
            if masks is not None:
                return masks
        skin_mask = self._torch_skin_mask(frame_linear_t)
        residual = torch.abs(luma_unit - blur)
        noise_mask = torch.clamp(residual / torch.clamp(luma_unit + 0.05, min=0.05) * 6.0, 0.0, 1.0)
        noise_mask = noise_mask * torch.clamp(
            (self.config.shadow_noise_floor - luma_unit) / max(self.config.shadow_noise_floor, 1e-4),
            0.0,
            1.0,
        )
        neutral = 1.0 - torch.clamp(chroma / torch.clamp(luma_unit, min=1e-4), 0.0, 1.0)
        specular_mask = torch.clamp(torch.clamp((luma_unit - 0.58) / 0.42, 0.0, 1.0) * (0.45 + 0.55 * neutral), 0.0, 1.0)
        r = frame_linear_t[..., 0]
        g = frame_linear_t[..., 1]
        b = frame_linear_t[..., 2]
        blue = ((b > g) & (g > r))
        hue_strength = torch.clamp((b - r) * 2.4, 0.0, 1.0)
        sky_mask = blue * hue_strength * vertical
        clipped_white_mask = self._torch_clipped_white_mask(luma_unit, neutral, residual)
        high_chroma_mask = self._torch_high_chroma_mask(maximum, chroma, luma_unit)
        memory_color_mask = self._torch_memory_color_mask(frame_linear_t, luma_unit)
        return (skin_mask, noise_mask, specular_mask, sky_mask, clipped_white_mask,
                high_chroma_mask, memory_color_mask)

    def _torch_gain_map(self, frame_rgb_t: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
        # Keep analysis intermediates local. Release them before full-size
        # gamut conversion, PQ encoding and chroma reconstruction.
        original_height, original_width = frame_rgb_t.shape[:2]
        frame_linear_t = original
        work_height, work_width = self._get_scaled_shape(original_height, original_width)
        if (work_height, work_width) != (original_height, original_width):
            def resize(frame):
                return F.interpolate(
                    frame.permute(2, 0, 1)[None], size=(work_height, work_width),
                    mode="bilinear", align_corners=False,
                )[0].permute(1, 2, 0)
            frame_linear_t = resize(original)
            frame_rgb_t = resize(frame_rgb_t)
        if self._to_709_t is not None:
            frame_linear_t = (frame_linear_t @ self._to_709_t.T).clamp_(0.0, 1.0)
        luma_unit = self._torch_compute_luma(frame_linear_t).clamp_(0.0, 1.0)
        maximum = frame_linear_t.amax(dim=2)
        chroma = maximum - frame_linear_t.amin(dim=2)
        exposure, scene_cut, motion, small = self._torch_scene(luma_unit, chroma, frame_linear_t)

        if isinstance(self.enhancer, HeuristicEnhancer) or self.config.ai_strength == 0.0:
            maps_expansion, maps_contrast, maps_protection = heuristic_maps_torch(luma_unit, chroma)
        elif isinstance(self.enhancer, TorchMapEnhancer):
            maps_expansion, maps_contrast, maps_protection = self.enhancer.estimate_torch(
                frame_linear_t, strength=self.config.ai_strength, analysis=(luma_unit, chroma)
            )
            if maps_expansion.device != frame_linear_t.device:
                maps_expansion = maps_expansion.to(frame_linear_t.device)
                maps_contrast = maps_contrast.to(frame_linear_t.device)
                maps_protection = maps_protection.to(frame_linear_t.device)
        else:
            frame_linear_np = frame_linear_t.cpu().numpy()
            maps = self.enhancer.estimate(frame_linear_np)
            maps_expansion = torch.from_numpy(maps.expansion).to(self.torch_device, dtype=torch.float32)
            maps_contrast = torch.from_numpy(maps.contrast).to(self.torch_device, dtype=torch.float32)
            maps_protection = torch.from_numpy(maps.protection).to(self.torch_device, dtype=torch.float32)

        # Keep masks in float32 so thresholds and low light behavior agree
        # with CPU. Only the explicitly selected model may use reduced precision.
        subtitle_mask = (
            self._torch_subtitle_mask_fast(frame_rgb_t, luma_unit)
            if self.config.fast_mode
            else self._torch_subtitle_mask(frame_rgb_t, luma_unit)
        )
        blur = self._torch_blur(luma_unit, 5)
        (skin_mask, noise_mask, specular_mask, sky_mask, clipped_white_mask,
         high_chroma_mask, memory_color_mask) = self._torch_masks(frame_linear_t, luma_unit, chroma, maximum, blur)

        highlight_mask = torch.clamp(specular_mask * 0.75 + sky_mask * 0.35 + maps_expansion * 0.25, 0.0, 1.0)
        highlight_mask = highlight_mask * (1.0 - clipped_white_mask * self.config.clipped_white_protection)
        rolloff = self._torch_near_white_rolloff(luma_unit)
        limited_maps_expansion = self._torch_limit_ai_highlight_expansion(
            maps_expansion,
            luma_unit,
            clipped_white_mask,
            rolloff,
        )
        ai_gate = torch.clamp(
            1.0
            - torch.maximum(
                torch.maximum(skin_mask * 0.95, subtitle_mask),
                torch.maximum(
                    torch.maximum(noise_mask * 0.65, clipped_white_mask * 0.95),
                    torch.maximum(
                        torch.maximum(high_chroma_mask * 0.75, memory_color_mask * 0.85),
                        maps_protection * 0.60,
                    ),
                ),
            ),
            0.0,
            1.0,
        )
        limited_maps_expansion = limited_maps_expansion * ai_gate
        protected = torch.clamp(
            self.config.skin_protection * skin_mask
            + 0.25 * maps_protection
            + self.config.subtitle_protection * subtitle_mask
            + 0.35 * noise_mask,
            0.0,
            1.0,
        )
        protected = torch.clamp(protected + clipped_white_mask * self.config.clipped_white_protection, 0.0, 1.0)

        scene_boost = self.config.highlight_boost
        if self.config.adaptive_highlight:
            adaptive = (scene_boost - clipped_white_mask.mean() * 0.45 - skin_mask.mean() * 0.18
                        - sky_mask.mean() * 0.10 + specular_mask.mean() * 0.22)
            adaptive = adaptive.clamp(self.config.adaptive_highlight_min, self.config.adaptive_highlight_max)
            if self.state.scene_boost_t is not None:
                adaptive = torch.where(scene_cut, adaptive, self.state.scene_boost_t)
            self.state.scene_boost_t = scene_boost = adaptive
        neighborhood = self._highlight_threshold(small, work_height, work_width)
        gain = self._gain(
            luma_unit, blur, neighborhood, exposure, scene_boost, highlight_mask, rolloff,
            limited_maps_expansion, protected, noise_mask, maps_contrast, ai_gate,
        )
        gain = self._torch_limit_shadow_lift(gain, luma_unit)
        gain = self._torch_stabilize_gain_map(gain, self.config.temporal_stability_strength, scene_cut, motion)
        if (work_height, work_width) != (original_height, original_width):
            gain = self._torch_resize_map(gain, original_height, original_width)
        return gain

    def _finish_torch(self, original: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        frame = original @ self._rec2020_t.T
        frame = fit_rec2020(frame) if self._fit_gamut else frame.clamp_min_(0.0)
        maximum = frame.amax(dim=2)
        if self.config.diffuse_white_nits is None:
            gain = 1.0 + (gain - 1.0) * (1.0 - maximum)
        else:
            gain = torch.minimum(gain, (self.config.peak_nits / self.config.diffuse_white_nits) / maximum.clamp_min(1e-6))
        self._torch_update_light_levels(maximum * gain)
        frame.mul_(gain[..., None])
        if self.config.output_yuv420 and self.cuda_packer is not None:
            return self.cuda_packer(frame, self._torch_noise(frame))
        pq = self._torch_linear_to_pq(frame)
        if self.config.output_yuv420:
            if self.torch_device == "cpu":
                return pack_cpu_yuv420p10(pq, self._torch_noise(pq), self.config.peak_nits)
            planes = yuv420p10_planes(pq, self._torch_noise(pq), compensate=True, peak_nits=self.config.peak_nits)
            quantized = torch.cat([plane.reshape(-1) for plane in planes]).view(-1, frame.shape[1])
        else:
            quantized = self._torch_apply_dither(pq).mul_(65535.0).round_().clamp_(0, 65535)
        if self._is_mps or not hasattr(torch, "uint16"):
            # Older torch and some MPS versions lack uint16 kernels.
            return quantized
        return quantized.to(torch.uint16).contiguous()

    @staticmethod
    def _to_pinned_output(frame_16_t: torch.Tensor, defer_readback: bool = False) -> np.ndarray | PendingFrame:
        # The NumPy view retains its owning tensor. Let PyTorch's pinned
        # allocator recycle storage only once the last consumer releases it.
        buf = torch.empty(frame_16_t.shape, dtype=torch.uint16, pin_memory=True)
        buf.copy_(frame_16_t, non_blocking=defer_readback)
        if defer_readback:
            ready = torch.cuda.Event()
            ready.record()
            return PendingFrame(buf.numpy(), ready)
        return buf.numpy()

    def process_frame(self, frame_bgr8: np.ndarray) -> np.ndarray:
        """Return RGB16 PQ by default or packed planar 4:2:0 for the encoder."""
        if (frame_bgr8.ndim != 3 or frame_bgr8.shape[-1] != 3 or min(frame_bgr8.shape) < 1
                or frame_bgr8.dtype not in (np.uint8, np.uint16)):
            raise ValueError("Expected a non-empty HWC BGR uint8 or uint16 frame")
        if self.torch_device is not None:
            with torch.inference_mode():
                return self._process_device_tensor(self._tensor_from_bgr(frame_bgr8))
        original = decode_bgr(frame_bgr8, self.config.input_eotf)
        gain = self._numpy_gain_map(frame_bgr8, original)
        return self._finish_numpy(original, gain)

    def _numpy_gain_map(self, frame_bgr8: np.ndarray, original: np.ndarray) -> np.ndarray:
        height, width = frame_bgr8.shape[:2]
        work_h, work_w = self._get_scaled_shape(height, width)
        work = original
        if (height, width) != (work_h, work_w):
            work = cv2.resize(original, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
            frame_bgr8 = cv2.resize(frame_bgr8, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
        if self._to_709 is not None:
            work = np.clip(cv2.transform(work, self._to_709), 0.0, 1.0)
        luma = np.clip(compute_luma(work), 0.0, 1.0)
        chroma = compute_chroma(work)
        rgb_grid = downsample_map(work)
        small = compute_luma(rgb_grid)
        chroma_small = downsample_map(chroma)
        motion = None
        if self.state.prev_luma_small is not None:
            motion = np.clip(7.0 * np.abs(small - self.state.prev_luma_small)
                             + 3.0 * np.abs(chroma_small - self.state.prev_chroma_small), 0.0, 1.0)
            if self.state.prev_rgb_grid is not None:
                hue = np.ptp(rgb_grid - self.state.prev_rgb_grid, axis=-1)
                motion = np.maximum(motion, np.minimum(3.0 * hue, 1.0))
        exposure, scene_cut = self.state.update(
            float(luma.mean()), self.config.scene_smoothing, small, chroma_small, self.config.scene_cut_threshold,
            rgb_mean=rgb_grid,
        )

        if self.config.ai_strength == 0.0 or type(self.enhancer) is HeuristicEnhancer:
            maps = heuristic_maps(luma, chroma)
        elif isinstance(self.enhancer, TorchMapEnhancer):
            maps = self.enhancer.estimate(work, strength=self.config.ai_strength, analysis=(luma, chroma))
        else:
            maps = self.enhancer.estimate(work)
        skin = estimate_skin_mask(work)
        subtitle = (estimate_subtitle_mask_fast if self.config.fast_mode else estimate_subtitle_mask)(frame_bgr8, luma)
        blur = cv2.blur(luma, (5, 5), borderType=cv2.BORDER_REPLICATE)
        noise = estimate_noise_mask(luma, self.config.shadow_noise_floor, blur=blur)
        specular = estimate_specular_mask(work, luma, chroma)
        sky = estimate_sky_mask(work)
        clipped = estimate_clipped_white_mask(work, luma, detail_base=blur, chroma=chroma)
        high_chroma = estimate_high_chroma_mask(work, luma, chroma)
        memory = estimate_memory_color_mask(work, luma)
        highlight = np.clip(specular * 0.75 + sky * 0.35 + maps.expansion * 0.25, 0.0, 1.0)
        highlight *= 1.0 - clipped * self.config.clipped_white_protection
        rolloff = apply_near_white_rolloff(
            luma, self.config.near_white_rolloff_start, self.config.near_white_rolloff_strength,
        )
        ai_gate = build_ai_gate(skin, subtitle, noise, clipped, high_chroma, memory, maps.protection)
        expansion = limit_ai_highlight_expansion(maps.expansion, luma, clipped, rolloff) * ai_gate
        protected = np.clip(
            self.config.skin_protection * skin + 0.25 * maps.protection
            + self.config.subtitle_protection * subtitle + 0.35 * noise
            + self.config.clipped_white_protection * clipped, 0.0, 1.0,
        )
        scene_boost = self._scene_highlight_boost(
            float(skin.mean()), float(specular.mean()), float(sky.mean()), float(clipped.mean()), scene_cut,
        )
        neighborhood = self._highlight_threshold(small, work_h, work_w)
        gain = self._gain(
            luma, blur, neighborhood, exposure, scene_boost, highlight, rolloff, expansion, protected,
            noise, maps.contrast, ai_gate,
        )
        gain = limit_shadow_lift(gain, luma, self.config.shadow_lift_limit)
        gain = self.state.stabilize_gain_map(gain, self.config.temporal_stability_strength, scene_cut, motion)
        if (height, width) != (work_h, work_w):
            gain = cv2.resize(gain, (width, height), interpolation=cv2.INTER_LINEAR)
        return gain

    def _finish_numpy(self, original: np.ndarray, gain: np.ndarray) -> np.ndarray:
        if self._fit_gamut:
            frame = fit_rec2020(cv2.transform(original, self._to_2020))
        else:
            frame = apply_matrix(original, self._to_2020)
        maximum = max_rgb(frame)
        if self.config.diffuse_white_nits is None:
            gain = 1.0 + (gain - 1.0) * (1.0 - maximum)
        else:
            gain = np.minimum(gain, (self.config.peak_nits / self.config.diffuse_white_nits) / np.maximum(maximum, 1e-6))
        self._update_light_levels(maximum * gain)
        frame *= gain[..., None]
        pq = linear_to_pq(frame, self.config.peak_nits, self.config.diffuse_white_nits)
        if self.config.output_yuv420:
            noise = self._noise(*pq.shape[:2]) if self.config.dither_strength > 0 else None
            return pack_cpu_yuv420p10(pq, noise, self.config.peak_nits)
        pq = self._apply_dither_np(pq)
        np.rint(pq * 65535.0, out=pq)
        return np.clip(pq, 0, 65535, out=pq).astype(np.uint16)
