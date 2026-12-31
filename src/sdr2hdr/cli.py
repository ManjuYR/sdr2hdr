from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path

from .app import (
    DEFAULT_INPUT_EOTF,
    HDR_STYLE_DEFAULTS,
    INPUT_EOTF_OPTIONS,
    INTEL_SR_DEVICE_OPTIONS,
    INTEL_SR_MODEL_OPTIONS,
    PRESETS,
    RTX_VIDEO_QUALITY_OPTIONS,
    SCALER_OPTIONS,
    TONE_DIFFUSE_WHITE,
    UPSCALE_ENGINE_OPTIONS,
    X265_PROFILE_DEFAULTS,
    CancelToken,
    ConversionCallbacks,
    ConversionRequest,
    build_output_path,
    run_conversion,
)
from .io import ENCODERS, NVENC_MODES


def parse_resolution(value: str) -> tuple[int, int]:
    try:
        width_text, height_text = value.lower().split("x", maxsplit=1)
        width = int(width_text)
        height = int(height_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Resolution must be WIDTHxHEIGHT, for example 3840x2160.") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("Resolution dimensions must be positive.")
    return width, height


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert SDR video to HDR10.")
    parser.add_argument("input_path", help="Input SDR video path")
    parser.add_argument("output_path", nargs="?", help="Output HDR video path")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="portrait")
    parser.add_argument("--encoder", choices=ENCODERS, default="libx265")
    parser.add_argument(
        "--nvenc-mode", choices=NVENC_MODES, default="balanced",
        help="NVENC balanced uses CQ 18 with a 25 Mbps ceiling for outputs such as 4K30. "
             "Final uses CQ 14, High tier and a 90 Mbps ceiling for larger files.",
    )
    parser.add_argument("--x265-mode", choices=sorted(X265_PROFILE_DEFAULTS), default="balanced")
    parser.add_argument("--backend", choices=["auto", "numpy", "torch-cpu", "cuda", "xpu", "mps"], default="auto")
    parser.add_argument("--hdr-style", choices=sorted(HDR_STYLE_DEFAULTS), default="natural")
    parser.add_argument(
        "--tone",
        choices=sorted(TONE_DIFFUSE_WHITE),
        default="vivid",
        help="Brightness anchoring: vivid maps SDR white to peak nits, reference anchors it at 203 nits (BT.2408)",
    )
    parser.add_argument(
        "--input-eotf",
        choices=sorted(INPUT_EOTF_OPTIONS),
        default=DEFAULT_INPUT_EOTF,
        help="SDR decoding (default %(default)s). Auto uses source tags and pixel format.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-path", required=True, help="Path to a trusted TorchScript .pt enhancement model")
    parser.add_argument("--ai-strength", type=float, help="Residual weight, 0..1 (default from preset, portrait 0.25)")
    parser.add_argument("--inference-precision", choices=("fp32", "fp16"), default="fp32",
                        help="Use fp16 only for CUDA model inference. HDR processing stays in float32.")
    parser.add_argument("--peak-nits", type=float, help="Target peak luminance in cd/m^2 (default from preset)")
    parser.add_argument("--no-cuda-graphs", action="store_true",
                        help="Disable CUDA graph replay on eligible single-GPU jobs")
    parser.add_argument("--no-cuda-fusion", action="store_true",
                        help="Use PyTorch for input interpolation, masks, PQ encoding and chroma packing")
    parser.add_argument("--measure-decoded", action="store_true",
                        help="Measure MaxCLL and MaxFALL by decoding the complete HEVC output (extra pass).")
    parser.add_argument("--max-frames", type=int, help="Limit the output frame count and trim audio for previews")
    parser.add_argument(
        "--upscale-engine",
        choices=UPSCALE_ENGINE_OPTIONS,
        default="ffmpeg",
        help="High-resolution engine: ffmpeg uses final encode scaling; rtx-video uses RTX Video SDK; intel-vino uses Intel OpenVINO super resolution.",
    )
    parser.add_argument(
        "--output-scale",
        type=float,
        default=1.0,
        help="Scale the output, e.g. 2.0 for 1080p to 4K. FFmpeg scales after HDR conversion, RTX and OpenVINO before.",
    )
    parser.add_argument(
        "--target-resolution",
        type=parse_resolution,
        help="Exact even output resolution as WIDTHxHEIGHT. Cannot be combined with --output-scale other than 1.0.",
    )
    parser.add_argument(
        "--scaler",
        choices=SCALER_OPTIONS,
        default="lanczos",
        help="FFmpeg scaler used for high-resolution output.",
    )
    parser.add_argument(
        "--rtx-video-quality",
        choices=RTX_VIDEO_QUALITY_OPTIONS,
        default="high",
        help="RTX Video SDK super resolution quality when --upscale-engine rtx-video is used.",
    )
    parser.add_argument(
        "--intel-sr-model",
        choices=INTEL_SR_MODEL_OPTIONS,
        default="sr-1032",
        help="Intel OpenVINO super resolution model: sr-1032 (4x) or sr-1033 (3x).",
    )
    parser.add_argument(
        "--intel-sr-device",
        choices=INTEL_SR_DEVICE_OPTIONS,
        default="AUTO",
        help="Intel OpenVINO inference device: AUTO, CPU, or GPU (Intel iGPU/Arc).",
    )
    parser.add_argument(
        "--no-fallback-to-x265-on-hardware-error",
        action="store_true",
        help="Disable automatic fallback to libx265 when hardware encoding fails",
    )
    parser.add_argument(
        "--discard-partial-output-on-cancel",
        action="store_true",
        help="Remove partial output instead of keeping it when cancellation happens",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path = args.output_path or build_output_path(args.input_path)
    model_path = str(Path(args.model_path))
    if Path(model_path).suffix.lower() != ".pt":
        parser.error("--model-path must point to a .pt TorchScript model.")
    target_width = None
    target_height = None
    if args.target_resolution is not None:
        target_width, target_height = args.target_resolution

    request = ConversionRequest(
        input_path=str(Path(args.input_path)),
        output_path=output_path,
        preset=args.preset,
        encoder=args.encoder,
        nvenc_mode=args.nvenc_mode,
        x265_mode=args.x265_mode,
        backend=args.backend,
        hdr_style=args.hdr_style,
        tone=args.tone,
        input_eotf=args.input_eotf,
        upscale_engine=args.upscale_engine,
        output_scale=args.output_scale,
        target_width=target_width,
        target_height=target_height,
        scaler=args.scaler,
        rtx_video_quality=args.rtx_video_quality,
        intel_sr_model=args.intel_sr_model,
        intel_sr_device=args.intel_sr_device,
        device=args.device,
        model_path=model_path,
        ai_strength=args.ai_strength,
        inference_precision=args.inference_precision,
        peak_nits=args.peak_nits,
        max_frames=args.max_frames,
        measure_decoded=args.measure_decoded,
        cuda_graphs=not args.no_cuda_graphs,
        cuda_fusion=not args.no_cuda_fusion,
        fallback_to_x265_on_hardware_error=not args.no_fallback_to_x265_on_hardware_error,
        keep_partial_output_on_cancel=not args.discard_partial_output_on_cancel,
    )
    token = CancelToken()
    last_update = 0.0

    def progress(n: int, total: int | None, fps: float | None) -> None:
        nonlocal last_update
        now = time.monotonic()
        if n in (1, total) or now - last_update >= 0.5:
            rate = f" ({fps:.1f} fps)" if fps else ""
            _print(f"{n}/{total or '?'} frames{rate}")
            last_update = now

    def interrupt(signum, frame):
        if token.cancel_requested:
            signal.default_int_handler(signum, frame)
        token.cancel()

    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGINT, interrupt)
    try:
        result = run_conversion(request, ConversionCallbacks(on_status=_print, on_progress=progress), token)
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, OSError) as exc:
        _print(f"Conversion failed: {exc}", error=True)
        return 1
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    if result.cancelled:
        suffix = f". Partial output saved to {result.output_path}" if result.partial_saved else ""
        _print(f"Cancelled after {result.processed_frames} frames{suffix}")
        return 130
    _print(f"Wrote {result.processed_frames} frames to {result.output_path}")
    return 0


def _print(message: str, *, error: bool = False) -> None:
    stream = sys.stderr if error else sys.stdout
    try:
        print(message, file=stream, flush=True)
    except UnicodeEncodeError:
        # Windows pipes may use a legacy encoding even when paths are Unicode.
        print(message.encode(stream.encoding, "backslashreplace").decode(stream.encoding), file=stream, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
