from __future__ import annotations

import math
import os
import platform
import queue
import re
import tempfile
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Callable

from sdr2hdr._planar import Planar420, supports_planar
from sdr2hdr.ai import HeuristicEnhancer, TorchMapEnhancer
from sdr2hdr.color import DEFAULT_INPUT_EOTF, INPUT_EOTF_OPTIONS, infer_sdr_eotf
from sdr2hdr.core import PendingFrame, ProcessorConfig, SDRToHDRProcessor
from sdr2hdr.files import FileState, file_state, paths_overlap, publish_file, publish_new
from sdr2hdr.hdr10 import measure_decoded_light_levels, mux_hdr10
from sdr2hdr.intel_video import (
    INTEL_SR_DEVICE_OPTIONS,
    INTEL_SR_MODEL_OPTIONS,
    OpenVINOUpscaler,
    ensure_openvino_available,
)
from sdr2hdr.io import (
    ENCODERS,
    NVENC_MODES,
    OUTPUT_CONTAINERS,
    abort_process,
    check_decoder_format,
    ffprobe_audio_input,
    ffprobe_video,
    finalize_process,
    has_expected_hdr_metadata,
    open_decoder,
    open_encoder,
    read_frame,
    start_stderr_drain,
)
from sdr2hdr.rtx_video import (
    RTX_VIDEO_QUALITY_OPTIONS,
    RtxVideoUpscaler,
    ensure_rtx_video_available,
)

PRESETS = {
    "poc": ProcessorConfig(
        peak_nits=600.0,
        ai_strength=0.15,
        detail_boost=0.12,
        scene_smoothing=0.82,
        processing_scale=0.75,
        fast_mode=True,
    ),
    "balanced": ProcessorConfig(
        peak_nits=1000.0,
        ai_strength=0.30,
        detail_boost=0.20,
        scene_smoothing=0.88,
        fast_mode=True,
    ),
    "high": ProcessorConfig(peak_nits=1000.0, ai_strength=0.42, detail_boost=0.28, scene_smoothing=0.92),
    "portrait": ProcessorConfig(
        peak_nits=800.0,
        ai_strength=0.18,
        detail_boost=0.12,
        scene_smoothing=0.93,
        scene_cut_threshold=0.14,
        highlight_boost=0.72,
        subtitle_protection=0.90,
        shadow_noise_floor=0.10,
        skin_protection=0.82,
        shadow_rolloff=0.62,
        processing_scale=0.85,
        fast_mode=True,
        clipped_white_protection=0.78,
        near_white_rolloff_start=0.74,
        near_white_rolloff_strength=0.72,
    ),
}

X265_PROFILE_DEFAULTS = {
    "preview": {"preset": "veryfast", "crf": 20},
    "balanced": {"preset": "medium", "crf": 16},
    "final": {"preset": "slow", "crf": 14},
}

HDR_STYLE_DEFAULTS = {
    "natural": {
        "highlight_boost": 0.95,
        "shadow_lift_limit": 0.45,
        "temporal_stability_strength": 0.82,
        "detail_boost_scale": 0.95,
    },
    "cinematic": {
        "highlight_boost": 1.12,
        "shadow_lift_limit": 0.55,
        "temporal_stability_strength": 0.70,
        "detail_boost_scale": 1.05,
    },
    "night": {
        "highlight_boost": 0.86,
        "shadow_lift_limit": 0.32,
        "temporal_stability_strength": 0.88,
        "detail_boost_scale": 0.90,
    },
}


TONE_DIFFUSE_WHITE = {
    # SDR diffuse white anchor in nits. "vivid" keeps the legacy behavior of
    # anchoring SDR white at peak_nits; "reference" follows BT.2408 (~203 nits)
    # and reserves the range above for expanded highlights.
    "vivid": None,
    "reference": 203.0,
}

SCALER_OPTIONS = ("lanczos", "bicubic", "bilinear")
UPSCALE_ENGINE_OPTIONS = ("ffmpeg", "rtx-video", "intel-vino")


@dataclass
class ConversionRequest:
    input_path: str
    output_path: str
    preset: str = "portrait"
    encoder: str = "libx265"
    x265_mode: str = "balanced"
    x265_preset: str | None = None
    x265_crf: int | None = None
    peak_nits: float | None = None
    ai_strength: float | None = None
    highlight_boost: float | None = None
    detail_boost: float | None = None
    processing_scale: float | None = None
    fast_mode: bool = False
    backend: str = "auto"
    hdr_style: str = "natural"
    tone: str = "vivid"
    input_eotf: str = DEFAULT_INPUT_EOTF
    upscale_engine: str = "ffmpeg"
    output_scale: float = 1.0
    target_width: int | None = None
    target_height: int | None = None
    scaler: str = "lanczos"
    rtx_video_quality: str = "high"
    intel_sr_model: str = "sr-1032"
    intel_sr_device: str = "AUTO"
    audio_source_path: str | None = None
    model_path: str | None = None
    device: str = "auto"
    max_frames: int | None = None
    fallback_to_x265_on_hardware_error: bool = False
    keep_partial_output_on_cancel: bool = True
    verify_hdr_metadata: bool = True
    inference_precision: str = "fp32"
    nvenc_mode: str = "balanced"
    measure_decoded: bool = False
    # Enable only if no other CUDA work runs in this process during capture.
    cuda_graphs: bool = False
    cuda_fusion: bool = True


@dataclass
class ConversionResult:
    output_path: str
    processed_frames: int
    total_frames: int | None
    cancelled: bool = False
    partial_saved: bool = False
    max_cll: tuple[int, int] | None = None


def input_paths(request: ConversionRequest) -> tuple[Path, ...]:
    return tuple(Path(p) for p in (request.input_path, request.audio_source_path, request.model_path) if p)


@dataclass(frozen=True)
class ConversionFiles:
    """Identities at queue admission (or CLI start), before any long-running work."""

    output: Path
    original: FileState | None
    sources: tuple[tuple[Path, FileState | None], ...]

    @classmethod
    def capture(cls, request: ConversionRequest) -> ConversionFiles:
        output = Path(request.output_path).absolute()
        sources = tuple((path.absolute(), file_state(path, follow_symlinks=True)) for path in input_paths(request))
        return cls(output, file_state(output), sources)

    def check_sources(self) -> None:
        # Probe, decoder and mux reopen the paths independently. Inspect
        # actual files behind symbolic links, including the selected model.
        for path, initial in self.sources:
            if initial is None or file_state(path, follow_symlinks=True) != initial:
                raise RuntimeError("An input file changed during conversion. Output was not published.")


@dataclass
class ConversionCallbacks:
    on_status: Callable[[str], None] | None = None
    on_progress: Callable[[int, int | None, float | None], None] | None = None
    on_complete: Callable[[ConversionResult], None] | None = None
    on_error: Callable[[str], None] | None = None


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    @property
    def cancel_requested(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()


def build_output_path(input_path: str) -> str:
    path = Path(input_path)
    # WebM cannot carry HEVC. Matroska preserves Opus without transcoding.
    suffix = path.suffix.lower()
    output_suffix = path.suffix if suffix in {".mkv", ".mov", ".mp4", ".m4v"} else ".mp4"
    if suffix == ".webm":
        output_suffix = ".mkv"
    return str(path.with_name(f"{path.stem}_hdr{output_suffix}"))


def build_request_config(request: ConversionRequest) -> tuple[ProcessorConfig, str, int]:
    config = replace(PRESETS[request.preset])
    if request.preset == "portrait" and request.model_path and request.ai_strength is None:
        config.ai_strength = 0.25
    if request.peak_nits is not None:
        config.peak_nits = request.peak_nits
    if request.ai_strength is not None:
        config.ai_strength = request.ai_strength
    if request.highlight_boost is not None:
        config.highlight_boost = request.highlight_boost
        # The scene estimator otherwise forces even an explicit zero up
        # to its preset minimum. Keep the style multiplier, as for detail.
        config.adaptive_highlight = False
    if request.detail_boost is not None:
        config.detail_boost = request.detail_boost
    if request.processing_scale is not None:
        config.processing_scale = request.processing_scale
    if request.fast_mode:
        config.fast_mode = True
    style = HDR_STYLE_DEFAULTS[request.hdr_style]
    config.highlight_boost *= style["highlight_boost"]
    config.shadow_lift_limit = style["shadow_lift_limit"]
    config.temporal_stability_strength = style["temporal_stability_strength"]
    config.detail_boost *= style["detail_boost_scale"]
    config.diffuse_white_nits = TONE_DIFFUSE_WHITE[request.tone]
    config.input_eotf = request.input_eotf
    config.backend = request.backend
    profile = X265_PROFILE_DEFAULTS[request.x265_mode]
    x265_preset = request.x265_preset or profile["preset"]
    x265_crf = request.x265_crf if request.x265_crf is not None else profile["crf"]
    return config, x265_preset, x265_crf


def _even_dimension(value: int) -> int:
    return max(2, value if value % 2 == 0 else value - 1)


def resolve_output_dimensions(info: object, request: ConversionRequest) -> tuple[int, int]:
    width = int(getattr(info, "width"))
    height = int(getattr(info, "height"))
    if request.target_width is not None or request.target_height is not None:
        if request.target_width is None or request.target_height is None:
            raise ValueError("Both target width and target height are required.")
        return request.target_width, request.target_height
    if abs(request.output_scale - 1.0) < 1e-6:
        # HEVC 4:2:0 needs even dimensions. Keep the entire active picture.
        return width + width % 2, height + height % 2
    return (
        _even_dimension(int(round(width * request.output_scale))),
        _even_dimension(int(round(height * request.output_scale))),
    )


def validate_request(request: ConversionRequest) -> None:
    input_path = Path(request.input_path)
    output_path = Path(request.output_path)
    if not input_path.is_file():
        raise ValueError(f"Input file does not exist: {input_path}")
    if not request.output_path.strip():
        raise ValueError("Output path is required.")
    if paths_overlap(input_path, output_path):
        raise ValueError("Input and output paths must be different.")
    if output_path.suffix.lower() not in OUTPUT_CONTAINERS:
        raise ValueError("Use a HEVC-compatible output such as .mp4, .mov or .mkv.")
    if output_path.is_symlink() or (output_path.exists() and not output_path.is_file()):
        raise ValueError("Output must be a regular file.")
    if request.audio_source_path:
        audio = Path(request.audio_source_path)
        if not audio.is_file() or paths_overlap(audio, output_path):
            raise ValueError("Select an existing audio source distinct from the output file.")
    if not request.model_path or not request.model_path.strip():
        raise ValueError("AI model is required. Select a model from the models folder.")
    model_path = Path(request.model_path)
    if paths_overlap(model_path, output_path):
        raise ValueError("The output path would overwrite the AI model.")
    suffix = model_path.suffix.lower()
    if suffix != ".pt":
        raise ValueError(f"Unsupported model format: {model_path.suffix}")
    if request.preset not in PRESETS:
        raise ValueError(f"Unknown preset: {request.preset}")
    if request.hdr_style not in HDR_STYLE_DEFAULTS:
        raise ValueError(f"Unknown HDR style: {request.hdr_style}")
    if request.tone not in TONE_DIFFUSE_WHITE:
        raise ValueError(f"Unknown tone mode: {request.tone}")
    if request.input_eotf not in INPUT_EOTF_OPTIONS:
        raise ValueError(f"Unknown input EOTF: {request.input_eotf}")
    if request.upscale_engine not in UPSCALE_ENGINE_OPTIONS:
        raise ValueError(f"Unknown upscale engine: {request.upscale_engine}")
    if request.scaler not in SCALER_OPTIONS:
        raise ValueError(f"Unknown scaler: {request.scaler}")
    if request.encoder not in ENCODERS:
        raise ValueError(f"Unknown encoder: {request.encoder}")
    if request.nvenc_mode not in NVENC_MODES:
        raise ValueError(f"Unknown NVENC mode: {request.nvenc_mode}")
    if request.backend not in {"auto", "numpy", "torch-cpu", "cuda", "mps", "xpu"}:
        raise ValueError(f"Unknown backend: {request.backend}")
    if not re.fullmatch(r"auto|cpu|(?:cuda|xpu|mps)(?::[0-9]+)?", request.device):
        raise ValueError(f"Unknown model device: {request.device}")
    if request.inference_precision not in {"fp16", "fp32"}:
        raise ValueError("Inference precision must be fp32 or fp16.")
    if request.x265_preset is not None and request.x265_preset not in {
        "ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow", "placebo"
    }:
        raise ValueError(f"Unknown x265 preset: {request.x265_preset}")
    if request.max_frames is not None and (type(request.max_frames) is not int or request.max_frames < 1):
        raise ValueError("max_frames must be a positive integer.")
    if request.x265_crf is not None and (type(request.x265_crf) is not int or not 0 <= request.x265_crf <= 51):
        raise ValueError("x265 CRF must be an integer in [0, 51].")
    for name, value, low, high in (
        ("AI strength", request.ai_strength, 0, 1),
        ("Peak luminance", request.peak_nits, 203 if request.tone == "reference" else 1, 10000),
        ("Processing scale", request.processing_scale, 0.0, 1),
        ("Detail boost", request.detail_boost, 0, 4),
        ("Highlight boost", request.highlight_boost, 0, 4),
    ):
        if value is not None and (not math.isfinite(value) or not low <= value <= high):
            raise ValueError(f"{name} must be between {low} and {high}.")
    if request.processing_scale == 0:
        raise ValueError("Processing scale must be positive.")
    if not math.isfinite(request.output_scale) or request.output_scale <= 0.0:
        raise ValueError("Output scale must be greater than 0.")
    if request.output_scale > 4.0:
        raise ValueError("Output scale must be 4.0 or lower.")
    if (request.target_width is None) != (request.target_height is None):
        raise ValueError("Both target width and target height are required.")
    if request.target_width is not None and request.target_height is not None:
        if abs(request.output_scale - 1.0) >= 1e-6:
            raise ValueError("Use either output scale or target resolution, not both.")
        if type(request.target_width) is not int or type(request.target_height) is not int:
            raise ValueError("Target resolution must use integers.")
        if request.target_width < 2 or request.target_height < 2:
            raise ValueError("Target resolution must be at least 2x2.")
        if request.target_width % 2 or request.target_height % 2:
            raise ValueError("Target width and height must be even for 4:2:0 HEVC output.")
    if request.upscale_engine == "rtx-video":
        if request.rtx_video_quality not in RTX_VIDEO_QUALITY_OPTIONS:
            raise ValueError(f"Unknown RTX Video quality: {request.rtx_video_quality}")
        ensure_rtx_video_available()
    if request.upscale_engine == "intel-vino":
        if request.intel_sr_model not in INTEL_SR_MODEL_OPTIONS:
            raise ValueError(f"Unknown Intel SR model: {request.intel_sr_model}")
        if request.intel_sr_device not in INTEL_SR_DEVICE_OPTIONS:
            raise ValueError(f"Unknown Intel SR device: {request.intel_sr_device}")
        ensure_openvino_available()
    if request.x265_mode not in X265_PROFILE_DEFAULTS:
        raise ValueError(f"Unknown x265 mode: {request.x265_mode}")
    if not model_path.is_file():
        raise ValueError(f"Model file does not exist: {request.model_path}")


def resolve_model_device(request: ConversionRequest, torch_device: str | None) -> str:
    if request.device != "auto":
        return request.device
    return torch_device or "cpu"


def resolve_model_backend(request: ConversionRequest, torch_device: str | None) -> str:
    if request.backend == "auto":
        if torch_device is not None:
            return torch_device
        return "numpy"
    if request.backend == "numpy":
        return "torch-cpu"
    return request.backend


def build_enhancer(request: ConversionRequest, torch_device: str | None) -> TorchMapEnhancer:
    model_backend = resolve_model_backend(request, torch_device)
    return TorchMapEnhancer(
        request.model_path or "",
        device=resolve_model_device(request, torch_device if model_backend != "torch-cpu" else "cpu"),
        precision=request.inference_precision,
    )


def _emit_status(callbacks: ConversionCallbacks | None, message: str) -> None:
    if callbacks and callbacks.on_status:
        callbacks.on_status(message)


def _emit_progress(callbacks: ConversionCallbacks | None, processed: int, total: int | None, fps: float | None) -> None:
    if callbacks and callbacks.on_progress:
        callbacks.on_progress(processed, total, fps)


def _emit_complete(callbacks: ConversionCallbacks | None, result: ConversionResult) -> None:
    if callbacks and callbacks.on_complete:
        callbacks.on_complete(result)


def _emit_error(callbacks: ConversionCallbacks | None, message: str) -> None:
    if callbacks and callbacks.on_error:
        callbacks.on_error(message)


def is_hardware_encoder_failure(message: str) -> bool:
    lowered = message.lower()
    # Disk failures can include an encoder name in FFmpeg's stream prefix.
    # A second encode would hit the same error and consume more space.
    if any(error in lowered for error in (
        "no space left on device", "disk full", "not enough space on the disk",
        "permission denied", "read-only file system", "access is denied",
    )):
        return False
    return (
        "videotoolbox" in lowered
        or "compression session" in lowered
        or "nvenc" in lowered
        or "qsv" in lowered
        or "mfx" in lowered
        or "nvidia" in lowered
        or "no capable devices found" in lowered
        or "cannot load nvcuda" in lowered
        or "unsupported device" in lowered
    )


def is_videotoolbox_failure(message: str) -> bool:
    lowered = message.lower()
    return "videotoolbox" in lowered or "compression session" in lowered


def default_encoder_for_platform(system_name: str | None = None) -> str:
    system_name = system_name or platform.system()
    if system_name == "Darwin":
        return "hevc_videotoolbox"
    if system_name == "Windows":
        return "hevc_nvenc"
    return "libx265"


class EncoderError(RuntimeError):
    """An encoder failure, distinct from model, decoder and muxing errors."""


def _cancelled(token: CancelToken | None) -> bool:
    return token is not None and token.cancel_requested


def _accelerator_retry_reason(message: str) -> str | None:
    lowered = message.lower()
    if "out of memory" in lowered and any(word in lowered for word in ("cuda", "mps", "xpu", "gpu")):
        return "Accelerator out of memory"
    # Availability checks can succeed before the first real allocation or
    # kernel launch. Match known runtime errors, not arbitrary model errors.
    for reason in (
        "CUDA driver initialization failed", "CUDA driver version is insufficient",
        "CUDA error: initialization error", "CUDA error: no kernel image is available",
        "Found no NVIDIA driver", "XPU is not available", "MPS backend is not available",
        "not currently implemented for the MPS device",
    ):
        if reason.lower() in lowered:
            return reason
    return None


def run_conversion(
    request: ConversionRequest,
    callbacks: ConversionCallbacks | None = None,
    cancel_token: CancelToken | None = None,
    *,
    queued_files: ConversionFiles | None = None,
) -> ConversionResult:
    try:
        # The caller (including a UI callback) retains a mutable request.
        # Take one snapshot for the entire job, including hardware retries.
        current = replace(request)
        validate_request(current)
        requested_output = Path(current.output_path)
        files = ConversionFiles.capture(current)
        if queued_files is not None and files != queued_files:
            raise RuntimeError("An input, model or output changed while queued. Check the files and queue the job again.")
        # Keep relative paths bound to the initial working directory even if
        # callbacks change the process directory part way through the job.
        current = replace(
            current, input_path=str(Path(current.input_path).absolute()),
            output_path=str(files.output),
            audio_source_path=str(Path(current.audio_source_path).absolute()) if current.audio_source_path else None,
            model_path=str(Path(current.model_path).absolute()) if current.model_path else None,
        )
        while True:
            files.check_sources()
            try:
                result = _run_conversion_once(current, callbacks, cancel_token, files)
                break
            except EncoderError as exc:
                if (_cancelled(cancel_token) or not current.fallback_to_x265_on_hardware_error
                        or current.encoder == "libx265" or not is_hardware_encoder_failure(str(exc))):
                    raise
                _emit_status(callbacks, f"{current.encoder} failed, retrying with libx265: {exc}")
                current = replace(current, encoder="libx265")
            except RuntimeError as exc:
                # A failed attempt is isolated in its own temporary directory.
                # Retry from frame zero so temporal and luminance state are clean.
                reason = _accelerator_retry_reason(str(exc))
                if (_cancelled(cancel_token) or current.backend != "auto" or current.device != "auto"
                        or current.inference_precision != "fp32" or current.upscale_engine == "rtx-video"
                        or reason is None):
                    raise
                _emit_status(callbacks, f"{reason}, restarting on CPU")
                current = replace(current, backend="numpy")
    except Exception as exc:
        _emit_error(callbacks, str(exc))
        raise
    if not requested_output.is_absolute() and requested_output.absolute() == files.output:
        result.output_path = str(requested_output.with_name(Path(result.output_path).name))
    if not result.cancelled:
        _emit_status(callbacks, "Completed")
    _emit_complete(callbacks, result)
    return result


def _publish(staged: Path, output: Path, original: FileState | None, partial: bool) -> Path:
    if partial:
        # Keep any complete result (and any older partial) untouched.
        for index in range(10000):
            suffix = "" if index == 0 else ".partial" if index == 1 else f".partial-{index}"
            candidate = output.with_name(output.stem + suffix + output.suffix)
            try:
                publish_new(staged, candidate)
            except FileExistsError:
                continue
            return candidate
        raise RuntimeError("Too many existing partial outputs.")
    publish_file(staged, output, original)
    return output


def _run_conversion_once(
    request: ConversionRequest,
    callbacks: ConversionCallbacks | None,
    cancel_token: CancelToken | None,
    source_files: ConversionFiles,
) -> ConversionResult:
    if _cancelled(cancel_token):
        return ConversionResult(request.output_path, 0, None, cancelled=True)
    destination = Path(request.output_path)
    config, x265_preset, x265_crf = build_request_config(request)
    info = ffprobe_video(request.input_path)
    if info.color_transfer in {"smpte2084", "arib-std-b67"}:
        raise ValueError("PQ and HLG inputs are already HDR. Supply an SDR source.")
    codecs, audio_offset = info.audio_codecs, info.audio_input_offset
    if request.audio_source_path:
        codecs, audio_offset = ffprobe_audio_input(request.audio_source_path)
        if not codecs:
            raise ValueError("The selected audio source contains no audio streams.")
    if info.color_primaries not in {None, "unknown", "unspecified"}:
        config.input_primaries = info.color_primaries
    elif info.color_space == "bt2020nc":
        config.input_primaries = "bt2020"
    if config.input_eotf == "auto":
        config.input_eotf = infer_sdr_eotf(info.color_transfer, info.rgb)
    _emit_status(callbacks, f"SDR input: {info.color_space or 'untagged'}, {info.color_range or 'default range'}, "
                            f"{config.input_eotf}, {info.frame_rate} fps")
    total_frames = info.frames
    if request.max_frames:
        total_frames = min(total_frames or request.max_frames, request.max_frames)
    width, height = resolve_output_dimensions(info, request)
    for w, h in ((info.width, info.height), (width, height)):
        if max(w, h) > 16384 or w * h > 35_651_584:
            raise ValueError(f"Resolution exceeds HEVC picture limits: {w}x{h}")
    if min(width, height) < 16:
        raise ValueError("HEVC requires an output of at least 16x16.")
    use_sr = request.upscale_engine != "ffmpeg" and (width, height) != (info.width, info.height)
    if use_sr and (width < info.width or height < info.height):
        raise ValueError("Use the FFmpeg scaler to reduce resolution.")
    config.output_yuv420 = use_sr or (info.width, info.height) == (width, height)
    processor = SDRToHDRProcessor(config, enhancer=HeuristicEnhancer())
    if processor.torch_device is None and request.backend in {"cuda", "mps", "xpu", "torch-cpu"}:
        raise ValueError(f"Requested backend '{request.backend}' is unavailable. Try auto or numpy.")
    if config.ai_strength:
        device = resolve_model_device(request, processor.torch_device)
        _emit_status(callbacks, f"Loading AI model ({device}, {request.inference_precision})")
        source_files.check_sources()
        processor.enhancer = build_enhancer(request, processor.torch_device)
    else:
        _emit_status(callbacks, "AI strength 0, using heuristic maps")
    # Avoid paying for compilation on short previews. Prepare the kernel
    # before any capture, so a missing compiler simply selects eager ops.
    if (request.cuda_fusion and processor.torch_device == "cuda" and config.output_yuv420
            and (total_frames is None or total_frames * width * height >= 200_000_000)):
        from sdr2hdr._cuda_pack import prepare_packer
        processor.cuda_packer = prepare_packer(processor, lambda message: _emit_status(callbacks, message))
    if (request.cuda_graphs and processor.torch_device == "cuda" and request.device in {"auto", "cuda"}
            and not use_sr and info.width * info.height <= 2560 * 1440
            and (total_frames is None or total_frames >= 12)):
        from sdr2hdr._cuda_graph import FrameGraph
        if not config.ai_strength or (isinstance(processor.enhancer, TorchMapEnhancer) and processor.enhancer.bundled):
            try:
                processor.frame_graph = FrameGraph(lambda message: _emit_status(callbacks, message))
            except RuntimeError as exc:
                _emit_status(callbacks, f"CUDA graph setup unavailable, continuing in eager mode: {exc}")
    if _cancelled(cancel_token):
        return ConversionResult(request.output_path, 0, total_frames, cancelled=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep all work on the destination volume for an atomic final replacement.
    with ExitStack() as files:
        directory = files.enter_context(tempfile.TemporaryDirectory(prefix=".sdr2hdr-", dir=destination.parent))
        video = Path(directory) / "video.mp4"
        staged = Path(directory) / ("result" + destination.suffix)
        if os.name == "nt":
            # Moving from a private TemporaryDirectory retains its restrictive
            # Windows ACL. Create the final file under the destination's ACL.
            with tempfile.NamedTemporaryFile(prefix=".sdr2hdr-", suffix=destination.suffix,
                                             dir=destination.parent, delete=False) as handle:
                staged = Path(handle.name)
            files.callback(staged.unlink, missing_ok=True)
        with ExitStack() as stack:
            upscaler = None
            encode_info = info
            if use_sr:
                if request.upscale_engine == "rtx-video":
                    _emit_status(callbacks, "Loading RTX Video SDK")
                    upscaler = RtxVideoUpscaler(
                        width, height, quality=request.rtx_video_quality, high_depth=info.high_depth
                    )
                else:
                    _emit_status(callbacks, "Loading Intel OpenVINO SR model")
                    upscaler = OpenVINOUpscaler(width, height, model=request.intel_sr_model, device=request.intel_sr_device)
                stack.callback(upscaler.close)
                sar = info.sar * Fraction(info.width * height, info.height * width)
                encode_info = replace(info, width=width, height=height, sar=sar)

            planar = None
            if not use_sr and supports_planar(info):
                fused = processor.cuda_packer is not None
                planar = Planar420(info, cuda=processor.torch_device == "cuda", fused=fused)
                if fused and planar.unpack is None:
                    _emit_status(callbacks, "CUDA unpacking unavailable, using PyTorch interpolation")
            decoder = open_decoder(request.input_path, info, max_frames=request.max_frames, planar=planar is not None)
            stack.callback(abort_process, decoder)
            start_stderr_drain(decoder)
            encoder = open_encoder(
                str(video), request.input_path, encode_info, config.peak_nits, encoder=request.encoder,
                x265_preset=x265_preset, x265_crf=x265_crf, output_width=width, output_height=height,
                scaler=request.scaler, input_yuv420=config.output_yuv420, nvenc_mode=request.nvenc_mode,
            )
            stack.callback(abort_process, encoder)
            start_stderr_drain(encoder)
            _emit_status(callbacks, "Preparing conversion")
            processed, cancelled = _pump_frames(
                decoder, encoder, info, processor, upscaler, total_frames, request, callbacks, cancel_token, planar
            )

        if cancelled and (processed == 0 or not request.keep_partial_output_on_cancel):
            return ConversionResult(request.output_path, processed, total_frames, cancelled=True)
        if not processed:
            raise RuntimeError("No frames were processed. Check the input path and video stream.")
        measured = processor.get_measured_max_cll()
        if request.measure_decoded:
            _emit_status(callbacks, "Measuring light levels from decoded HEVC")
            decoded_levels = measure_decoded_light_levels(video, processed, lambda: _cancelled(cancel_token))
            if decoded_levels is None:
                cancelled = True
                if not request.keep_partial_output_on_cancel:
                    return ConversionResult(request.output_path, processed, total_frames, cancelled=True)
                _emit_status(callbacks, "Partial output uses light levels measured before encoding")
            else:
                measured = decoded_levels
        _emit_status(callbacks, f"Muxing HDR10 (MaxCLL {measured[0]}, MaxFALL {measured[1]} cd/m^2)")
        source_files.check_sources()
        cancelled |= _cancelled(cancel_token)
        if cancelled and not request.keep_partial_output_on_cancel:
            return ConversionResult(request.output_path, processed, total_frames, cancelled=True)
        mux_hdr10(
            video, staged, request.audio_source_path or request.input_path, info, config.peak_nits, measured,
            processed, trim_audio=cancelled or request.max_frames is not None,
            audio_codecs=codecs, audio_input_offset=audio_offset,
        )
        if request.verify_hdr_metadata and not has_expected_hdr_metadata(
            str(staged), max_cll=measured, peak_nits=config.peak_nits
        ):
            raise RuntimeError("Output did not pass HEVC Main10, limited-range PQ/BT.2020 and HDR10 metadata checks.")
        # A cancellation or source replacement can also arrive during the
        # final audio mux. Never replace a good result in that case.
        cancelled |= _cancelled(cancel_token)
        if cancelled and not request.keep_partial_output_on_cancel:
            return ConversionResult(request.output_path, processed, total_frames, cancelled=True)
        source_files.check_sources()
        published = _publish(staged, destination, source_files.original, cancelled)
    return ConversionResult(str(published), processed, total_frames, cancelled, cancelled, measured)


def _pump_frames(
    decoder, encoder, info, processor, upscaler, total_frames, request, callbacks, cancel_token,
    planar: Planar420 | None = None,
):
    """Bound in-flight memory. Only the caller owns temporal state and callbacks."""
    sentinel = object()
    depth = 1 if info.width * info.height >= 3840 * 2160 else 3
    # CPU 4:2:0 interpolation is independent of the model and temporal
    # state. Overlap it with rendering, but queue at most one BGR16 image.
    unpack_on_read = planar is not None and processor.torch_device != "cuda"
    decoded: queue.Queue = queue.Queue(maxsize=1 if unpack_on_read else depth)
    encoded: queue.Queue = queue.Queue(maxsize=depth)
    errors: queue.SimpleQueue = queue.SimpleQueue()
    stop = threading.Event()
    broken = threading.Event()

    def decode() -> None:
        try:
            while not stop.is_set() and not _cancelled(cancel_token):
                frame = read_frame(decoder, info.width, info.height, info.high_depth, planar=planar is not None)
                if unpack_on_read and frame is not None:
                    frame = planar.bgr16(frame)
                while not stop.is_set():
                    try:
                        decoded.put(sentinel if frame is None else frame, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if frame is None:
                    break
        except Exception as exc:
            errors.put(exc)

    def encode() -> None:
        try:
            assert encoder.stdin is not None
            while True:
                try:
                    item = encoded.get(timeout=0.1)
                except queue.Empty:
                    # A final put can land between timeout and this handler.
                    # stop means the producer finished, not that we drained it.
                    if stop.is_set() and encoded.empty():
                        return
                    continue
                if item is sentinel:
                    return
                if isinstance(item, PendingFrame):
                    item = item.wait()
                view = memoryview(item).cast("B")
                while view:
                    count = encoder.stdin.write(view)
                    if not count:
                        raise BrokenPipeError("Could not write encoder frame")
                    view = view[count:]
        except OSError:
            broken.set()
        except Exception as exc:
            errors.put(exc)

    reader = threading.Thread(target=decode, daemon=True, name="sdr2hdr-decode")
    writer = threading.Thread(target=encode, daemon=True, name="sdr2hdr-encode")
    reader.start()
    writer.start()
    processed = 0
    start = last_progress = time.monotonic()
    cancelled = False
    try:
        while not broken.is_set() and errors.empty():
            if _cancelled(cancel_token):
                cancelled = True
                _emit_status(callbacks, "Cancelling")
                break
            try:
                frame = decoded.get(timeout=0.1)
            except queue.Empty:
                # The reader may queue its final frame and EOF after the
                # timeout but before this check. Drain both in that case.
                if not reader.is_alive() and decoded.empty():
                    cancelled = _cancelled(cancel_token)
                    break
                if time.monotonic() - last_progress > 120:
                    raise RuntimeError("Decoder stalled")
                continue
            if frame is sentinel:
                break
            if planar is not None and not unpack_on_read:
                hdr = processor.process_frame_tensor(planar.rgb_tensor(frame), defer_readback=True)
            elif upscaler is not None and processor.torch_device and (
                request.upscale_engine == "intel-vino" or processor.torch_device.startswith("cuda")
            ):
                hdr = processor.process_frame_tensor(upscaler.upscale_tensor(frame))
            else:
                hdr = processor.process_frame(upscaler.upscale(frame) if upscaler is not None else frame)
            last_progress = time.monotonic()
            while writer.is_alive():
                try:
                    encoded.put(hdr, timeout=0.1)
                    break
                except queue.Full:
                    if _cancelled(cancel_token) and not request.keep_partial_output_on_cancel:
                        return processed, True
                    if time.monotonic() - last_progress > 120:
                        raise EncoderError("Encoder stalled")
            else:
                break
            processed += 1
            last_progress = time.monotonic()
            if processed == 1:
                _emit_status(callbacks, "Converting")
            _emit_progress(callbacks, processed, total_frames, processed / max(last_progress - start, 1e-6))

        cancelled |= _cancelled(cancel_token)
        stop.set()
        # A dead writer must never block a producer trying to put a sentinel.
        try:
            encoded.put_nowait(sentinel)
        except queue.Full:
            pass  # the writer drains the queue, then exits on stop
        if cancelled or broken.is_set() or not errors.empty():
            abort_process(decoder)
            check_decoder_format(decoder)
        reader.join(timeout=5)
        if cancelled and (processed == 0 or not request.keep_partial_output_on_cancel):
            abort_process(encoder)
            return processed, True
        writer.join(timeout=120)
        if writer.is_alive() or reader.is_alive():
            raise RuntimeError("FFmpeg pipe worker did not finish")
        if not errors.empty() and not cancelled:
            raise errors.get()
        if not cancelled and not broken.is_set():
            finalize_process(decoder, "decoder")
        try:
            finalize_process(encoder, "encoder")
        except RuntimeError as exc:
            raise EncoderError(str(exc)) from exc
        if broken.is_set():
            raise EncoderError("Encoder closed the input pipe before all frames were written")
        return processed, cancelled
    finally:
        stop.set()
        if reader.is_alive():
            abort_process(decoder)
            reader.join(timeout=5)
        if writer.is_alive():
            abort_process(encoder)
            writer.join(timeout=5)
