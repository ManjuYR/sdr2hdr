"""Optional CUDA implementations of masks, PQ encoding and planar packing."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import torch

from sdr2hdr.color import chroma_ceiling, yuv420p10_planes

if TYPE_CHECKING:
    from sdr2hdr.core import SDRToHDRProcessor


@lru_cache(maxsize=8)
def _compile(device_index: int, source: str, entry: str):
    # The compiled module belongs to the device's current CUDA context.
    with torch.cuda.device(device_index):
        return torch.cuda._compile_kernel(
            Path(__file__).with_name(source).read_text(encoding="utf-8"),
            entry, cuda_include_dirs=[], nvcc_options=["--fmad=false"],
        )


class CudaPacker:
    """Launch on the current PyTorch stream, including during graph capture."""

    def __init__(self, processor: SDRToHDRProcessor) -> None:
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.kernel = _compile(self.device.index, "_pack.cu", "convert")
        self.mask_kernel = None
        cfg = processor.config
        self.scale = (cfg.diffuse_white_nits or cfg.peak_nits) / 10000.0
        self.top = cfg.peak_nits / 10000.0
        self.ceiling = chroma_ceiling(cfg.peak_nits)

    def masks(self, frame, luma, chroma, maximum, blur, vertical, noise_floor):
        h, w, channels = frame.shape
        count = h * w
        if (self.mask_kernel is None or channels != 3 or not 0 < count <= 35_651_584
                or torch.cuda.current_device() != self.device.index
                or any(t.shape != (h, w) for t in (luma, chroma, maximum, blur))
                or vertical.shape != (h, 1)):
            return None
        # Interpolation frequently returns an HWC view of planar CHW storage.
        # Pass the physical layout; do not copy three full-sized planes.
        planar = not frame.is_contiguous()
        storage = frame.permute(2, 0, 1) if planar else frame
        inputs = (storage, luma, chroma, maximum, blur, vertical)
        if any(t.device != self.device or t.dtype != torch.float32 or not t.is_contiguous() for t in inputs):
            return None
        out = frame.new_empty((7, h, w))
        self.mask_kernel(grid=((count + 255) // 256, 1, 1), block=(256, 1, 1),
                         args=[w, h, int(planar), *inputs, float(noise_floor), out])
        return out.unbind()

    def __call__(self, frame: torch.Tensor, noise: torch.Tensor | None) -> torch.Tensor:
        h, w, channels = frame.shape
        count = h * w
        if channels != 3 or h % 2 or w % 2 or not 0 < count <= 35_651_584:
            raise ValueError("Expected even HWC RGB dimensions within HEVC limits")
        if noise is not None and noise.shape != (h, w, 1):
            raise ValueError("Expected HWC dither with one channel")
        for tensor in (frame, noise):
            if tensor is not None and (
                tensor.device != self.device or tensor.dtype != torch.float32 or not tensor.is_contiguous()
            ):
                raise ValueError("CUDA packing requires contiguous float32 tensors on the selected GPU")
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError("CUDA device changed during conversion")
        full = frame.new_empty((h, w, 4))
        low = frame.new_empty((h // 2, w // 2, 2))
        corrected = torch.empty_like(low)
        output = frame.new_empty((h * 3 // 2, w), dtype=torch.uint16)
        # This torch launcher passes Python int as int32 and float as double.
        args = [w, h, frame, full, low, corrected, noise if noise is not None else frame,
                output, float(self.scale), float(self.top), self.ceiling, int(noise is not None)]
        for stage, size in enumerate((count, count // 4, count // 4, count // 4, count)):
            self.kernel(grid=((size + 255) // 256, 1, 1), block=(256, 1, 1), args=[stage, *args])
        return output


def prepare_packer(processor: SDRToHDRProcessor, report: Callable[[str], None]) -> CudaPacker | None:
    # The private launcher is optional. Limit its ABI to the tested torch
    # series and verify the device's math against ordinary torch before use.
    if not torch.__version__.startswith("2.14.") or not torch.version.cuda or not hasattr(torch.cuda, "_compile_kernel"):
        return None
    try:
        packer = CudaPacker(processor)
    except Exception as exc:  # Missing NVRTC, driver incompatibility, or omitted package data.
        report(f"CUDA packing unavailable ({type(exc).__name__}), using PyTorch")
        return None
    with torch.inference_mode():
        ramp = torch.arange(34 * 66 * 3, device=packer.device, dtype=torch.float32).view(34, 66, 3)
        sample = (ramp * 151 % 1024) / 1023
        noise = (sample[..., :1] - 0.5).contiguous() / 1023
        pq = processor._torch_linear_to_pq(sample)
        planes = yuv420p10_planes(pq, noise, compensate=True, peak_nits=processor.config.peak_nits)
        expected = torch.cat([p.flatten() for p in planes]).to(torch.uint16)
        if not torch.equal(packer(sample, noise).flatten(), expected):
            report("CUDA packing self-test differed, using PyTorch")
            return None
        # Keep packing available even when only the mask kernel is unsupported.
        # Test the configured shadow threshold before any CUDA graph capture.
        try:
            packer.mask_kernel = _compile(packer.device.index, "_masks.cu", "masks")
            linear = ((ramp * (ramp + 77)) % 509 / 508).square()
            y = processor._torch_compute_luma(linear)
            maximum = linear.amax(dim=2)
            inputs = (linear, y, maximum - linear.amin(dim=2), maximum, processor._torch_blur(y))
            reference = processor._torch_masks(*inputs)
            for frame in (linear, linear.permute(2, 0, 1).contiguous().permute(1, 2, 0)):
                actual = packer.masks(frame, *inputs[1:], processor._get_sky_gradient(y.shape[0]),
                                      processor.config.shadow_noise_floor)
                if actual is None or not torch.equal(torch.stack(actual), torch.stack(reference)):
                    packer.mask_kernel = None
                    report("CUDA masks self-test differed, using PyTorch masks")
                    break
        except (RuntimeError, OSError, AttributeError, TypeError, ValueError) as exc:
            packer.mask_kernel = None
            report(f"CUDA masks unavailable ({type(exc).__name__}), using PyTorch masks")
    report("Using fused CUDA PQ and 10-bit chroma packing")
    return packer
