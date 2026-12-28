"""Replay the static, GPU-only part of a single-stream conversion."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

if TYPE_CHECKING:
    from sdr2hdr.core import SDRToHDRProcessor


class FrameGraph:
    """Owned by a single processor. The caller keeps other CUDA work idle."""

    def __init__(self, report: Callable[[str], None]) -> None:
        self.report = report
        self.warmup = 3
        self.graph = None
        self.stream = torch.cuda.Stream()

    def render(self, processor: SDRToHDRProcessor, rgb: torch.Tensor) -> torch.Tensor:
        if self.warmup:
            # Warm up kernels on the same side stream used for capture.
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                result = processor._render_torch(rgb)
            current.wait_stream(self.stream)
            self.warmup -= 1
            return result

        if self.graph is None:
            try:
                self._capture(processor, rgb)
            except RuntimeError as exc:
                # Capture doesn't execute the frame. State references have been
                # restored, so the same frame can be processed eagerly once.
                processor.frame_graph = None
                self.report(f"CUDA graph capture unavailable, continuing in eager mode: {exc}")
                return processor._render_torch(rgb)
            self.report("Replaying CUDA graph")
        else:
            if rgb.shape != self.input.shape:
                raise ValueError("CUDA graph input size changed during conversion")
            self.input.copy_(rgb)
        self.graph.replay()
        return self.output

    def _capture(self, processor: SDRToHDRProcessor, rgb: torch.Tensor) -> None:
        graph = torch.cuda.CUDAGraph()
        self.input = rgb
        state = processor.state
        fields = [(processor, "_light_levels_t")]
        fields.extend((state, name) for name in (
            "prev_scene_t", "prev_rgb_mean_t", "exposure_t", "prev_gain_small_t", "scene_boost_t",
        ))
        previous = [(owner, key, getattr(owner, key)) for owner, key in fields]
        try:
            with torch.cuda.graph(graph, stream=self.stream):
                self.output = processor._render_torch(self.input)
                # Replay uses fixed addresses. Feed back the new temporal and
                # light-level state for the next frame inside the graph.
                for owner, key, value in previous:
                    if value is not None:
                        value.copy_(getattr(owner, key))
        finally:
            for owner, key, value in previous:
                setattr(owner, key, value)
        self.graph = graph
