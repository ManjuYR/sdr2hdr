from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:  # optional for NumPy conversion
    torch = None

RTX_VIDEO_QUALITY_OPTIONS = ("low", "medium", "high", "ultra")


def ensure_rtx_video_available() -> None:
    try:
        import nvvfx  # noqa: F401
    except ImportError as exc:
        raise ValueError(
            "RTX Video SDK is not installed. Run 'pip install nvidia-vfx' on a machine with an RTX GPU."
        ) from exc
    if torch is None or not torch.cuda.is_available():
        raise ValueError("RTX Video SDK requires a CUDA-capable NVIDIA GPU.")


def _pack_rgb10(bgr: torch.Tensor) -> torch.Tensor:
    """Normalized uint16 BGR to packed little-endian R10G10B10A2."""
    b, g, r = (bgr.float() * (1023 / 65535)).round().to(torch.int32).unbind(-1)
    return (r | (g << 10) | (b << 20) | (-1 << 30)).contiguous().view(torch.uint32)


def _unpack_rgb10(packed: torch.Tensor) -> torch.Tensor:
    pixels = packed.view(torch.int32)
    return torch.stack([((pixels >> shift) & 1023) for shift in (0, 10, 20)], dim=-1).float().div_(1023)


class RtxVideoUpscaler:
    """Wraps a single nvvfx.VideoSuperRes session for an entire conversion job.

    NGX bootstraps its feature models on load(). Recreating the session per
    frame or per chunk (as an external-CLI-per-chunk design would) re-triggers
    that bootstrap every time, which is what caused nvngx_update.exe to spawn
    without bound. Loading once and reusing it via run() for every frame keeps
    NGX initialization to a single call for the whole job.
    """

    def __init__(
        self,
        output_width: int,
        output_height: int,
        quality: str = "high",
        device: int = 0,
        *,
        high_depth: bool = False,
    ) -> None:
        ensure_rtx_video_available()
        import nvvfx
        from nvvfx.effects import QualityLevel

        quality_map = {
            "low": QualityLevel.LOW,
            "medium": QualityLevel.MEDIUM,
            "high": QualityLevel.HIGH,
            "ultra": QualityLevel.ULTRA,
        }
        if quality not in quality_map:
            raise ValueError(f"Unknown RTX Video quality: {quality}")
        self._device = torch.device("cuda", device)
        self._stream = torch.cuda.default_stream(self._device)
        self._high_depth = high_depth
        kwargs = {}
        if high_depth:
            if not hasattr(torch, "uint16") or not hasattr(torch, "uint32"):
                raise ValueError("High bit depth RTX SR requires PyTorch with uint16 and uint32 support.")
            try:
                from nvvfx.effects import ImageEncoding
            except ImportError as exc:
                raise ValueError("High bit depth RTX SR requires nvidia-vfx with RGB10A2 support.") from exc
            kwargs["image_encoding"] = ImageEncoding.RGB10A2
        self._sr = nvvfx.VideoSuperRes(quality_map[quality], device=device, **kwargs)
        self._pinned: torch.Tensor | None = None
        try:
            self._sr.output_width = output_width
            self._sr.output_height = output_height
            with torch.cuda.stream(self._stream):
                self._sr.load()
        except Exception:
            self.close()
            raise

    def upscale_tensor(self, frame_bgr8: np.ndarray) -> torch.Tensor:
        """Return HWC RGB float32 on CUDA, avoiding a host round trip."""
        expected = np.uint16 if self._high_depth else np.uint8
        if frame_bgr8.dtype != expected or frame_bgr8.ndim != 3 or frame_bgr8.shape[-1] != 3:
            raise ValueError(f"Expected HWC BGR {np.dtype(expected)} for this RTX session.")
        shape = frame_bgr8.shape
        if self._pinned is None or self._pinned.shape != shape:
            dtype = torch.uint16 if self._high_depth else torch.uint8
            self._pinned = torch.empty(shape, dtype=dtype, pin_memory=True)
        np.copyto(self._pinned.numpy(), frame_bgr8)
        # The binding defaults to stream 0. run() waits for the input transfer
        # before the next upload reuses the pinned buffer. Keep the output copy
        # on that stream too, before another call can overwrite SDK memory.
        with torch.inference_mode(), torch.cuda.stream(self._stream):
            bgr = self._pinned.to(self._device, non_blocking=True)
            if self._high_depth:
                image = _pack_rgb10(bgr)
            else:
                image = bgr.flip(-1).permute(2, 0, 1).float().div_(255.0).contiguous()
            output = torch.from_dlpack(self._sr.run(image).image).clone()
            result = _unpack_rgb10(output) if self._high_depth else output.clamp_(0, 1).permute(1, 2, 0)
        consumer = torch.cuda.current_stream(self._device)
        if consumer != self._stream:
            consumer.wait_stream(self._stream)
            result.record_stream(consumer)
        return result

    def upscale(self, frame_bgr8: np.ndarray) -> np.ndarray:
        rgb = self.upscale_tensor(frame_bgr8)
        dtype = torch.uint16 if self._high_depth else torch.uint8
        upscaled = rgb.mul(np.iinfo(frame_bgr8.dtype).max).round().to(dtype).cpu().numpy()
        return np.ascontiguousarray(upscaled[..., ::-1])

    def close(self) -> None:
        self._stream.synchronize()
        self._sr.close()
        self._pinned = None

    def __enter__(self) -> "RtxVideoUpscaler":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool:
        self.close()
        return False
