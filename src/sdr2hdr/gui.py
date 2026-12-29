from __future__ import annotations

import os
import platform
import queue
import subprocess
import threading
import time
import tkinter as tk
from dataclasses import dataclass, replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from sdr2hdr.app import (
    DEFAULT_INPUT_EOTF,
    HDR_STYLE_DEFAULTS,
    INPUT_EOTF_OPTIONS,
    INTEL_SR_DEVICE_OPTIONS,
    INTEL_SR_MODEL_OPTIONS,
    NVENC_MODES,
    PRESETS,
    SCALER_OPTIONS,
    TONE_DIFFUSE_WHITE,
    UPSCALE_ENGINE_OPTIONS,
    CancelToken,
    ConversionCallbacks,
    ConversionFiles,
    ConversionRequest,
    build_output_path,
    default_encoder_for_platform,
    input_paths,
    paths_overlap,
    run_conversion,
    validate_request,
)

X265_MODE_OPTIONS = {
    "preview": "Preview (Fast)",
    "balanced": "Balanced",
    "final": "Final (Best Quality)",
}
OUTPUT_SCALE_OPTIONS = {
    "Source": 1.0,
    "2x": 2.0,
    "4x": 4.0,
    "Custom": 1.0,
}
SCALER_LABELS = {
    "lanczos": "Lanczos (Sharp)",
    "bicubic": "Bicubic",
    "bilinear": "Bilinear (Fast)",
}
UPSCALE_ENGINE_LABELS = {
    "ffmpeg": "FFmpeg Scaler",
    "rtx-video": "RTX Video SDK",
    "intel-vino": "Intel OpenVINO SR",
}
RTX_VIDEO_QUALITY_LABELS = {
    "low": "Low (Fast)",
    "medium": "Medium",
    "high": "High (Recommended)",
    "ultra": "Ultra (Slowest)",
}

def resolve_models_dir() -> Path:
    """Locate the models folder without depending on the launch directory.

    Order: SDR2HDR_MODELS_DIR env var, ./models relative to the current
    directory, then the repository checkout next to this package.
    """
    env_dir = os.environ.get("SDR2HDR_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    cwd_models = Path.cwd() / "models"
    if cwd_models.is_dir():
        return cwd_models
    repo_models = Path(__file__).resolve().parents[2] / "models"
    if repo_models.is_dir():
        return repo_models
    return cwd_models


MODELS_DIR = resolve_models_dir()


def describe_mode_hint(
    encoder: str,
    mode: str,
    backend: str,
    preset: str,
    model_path: str,
    output_scale: float = 1.0,
    scaler: str = "lanczos",
    target_width: int | None = None,
    target_height: int | None = None,
    upscale_engine: str = "ffmpeg",
) -> str:
    engine_names = {"rtx-video": "RTX Video SDK", "intel-vino": "Intel OpenVINO SR"}
    engine_name = engine_names.get(upscale_engine, "FFmpeg")
    if target_width is not None and target_height is not None:
        upscale_hint = f" {engine_name} output {target_width}x{target_height}."
    elif output_scale > 1.0001:
        if upscale_engine in ("rtx-video", "intel-vino"):
            upscale_hint = f" {engine_name} {output_scale:g}x."
        else:
            upscale_hint = f" Output scaled {output_scale:g}x with {scaler}."
    else:
        upscale_hint = ""
    if encoder == "hevc_videotoolbox":
        return "Fastest on supported Macs. Falls back to libx265 if VideoToolbox fails." + upscale_hint
    if encoder == "hevc_nvenc":
        if mode == "final":
            return "NVENC CQ 14, up to 90 Mbps. Larger files need High tier playback support." + upscale_hint
        return "NVENC CQ 18. Falls back to libx265 on an encoder failure." + upscale_hint
    if encoder == "hevc_qsv":
        return "Fast on supported Intel GPUs. Falls back to libx265 if QSV fails." + upscale_hint
    if mode == "preview":
        speed = "Fastest x265 mode, lower compression efficiency."
    elif mode == "final":
        speed = "Slowest x265 mode, best compression quality."
    else:
        speed = "Balanced x265 mode for daily use."
    if model_path.strip():
        if backend == "cuda":
            return speed + " Learned-map mode enabled on NVIDIA GPU." + upscale_hint
        if backend == "xpu":
            return speed + " Learned-map mode enabled on Intel GPU." + upscale_hint
        if backend == "mps":
            return speed + " Learned-map mode enabled on Apple GPU." + upscale_hint
        return speed + " Learned-map mode enabled." + upscale_hint
    if backend == "mps":
        return speed + " Uses Apple GPU." + upscale_hint
    if backend == "cuda":
        return speed + " Uses NVIDIA GPU for processing." + upscale_hint
    if backend == "xpu":
        return speed + " Uses Intel GPU for processing." + upscale_hint
    return speed + upscale_hint


def format_ai_strength(value: float) -> str:
    return f"{value:.2f}"

def build_encoder_options(system_name: str | None = None) -> dict[str, str]:
    system_name = system_name or platform.system()
    options = {"libx265": "libx265 (Quality)"}
    if system_name == "Darwin":
        options["hevc_videotoolbox"] = "VideoToolbox (Fast on Mac)"
    elif system_name in {"Windows", "Linux"}:
        options["hevc_nvenc"] = "NVENC (Fast on NVIDIA)"
        options["hevc_qsv"] = "QSV (Fast on Intel)"
    return options


def build_backend_options(system_name: str | None = None) -> dict[str, str]:
    system_name = system_name or platform.system()
    options = {"auto": "Auto (Recommended)"}
    if system_name == "Darwin":
        options["mps"] = "MPS (Apple GPU)"
    if system_name in {"Windows", "Linux"}:
        options["cuda"] = "CUDA (NVIDIA GPU)"
        options["xpu"] = "XPU (Intel GPU)"
    options["numpy"] = "CPU / NumPy"
    options["torch-cpu"] = "CPU / PyTorch"
    return options


def open_path(path: str) -> None:
    system_name = platform.system()
    if system_name == "Windows":
        os.startfile(path)  # type: ignore[attr-defined]
        return
    if system_name == "Darwin":
        subprocess.run(["open", path], check=False)
        return
    subprocess.run(["xdg-open", path], check=False)


class Tooltip:
    """Minimal hover tooltip for Tk widgets."""

    def __init__(self, widget: tk.Widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self.window: tk.Toplevel | None = None
        widget.bind("<Enter>", self._show, add="+")
        widget.bind("<Leave>", self._hide, add="+")

    def _show(self, _event: object) -> None:
        if self.window is not None:
            return
        x = self.widget.winfo_rootx() + 16
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.window = tk.Toplevel(self.widget)
        self.window.wm_overrideredirect(True)
        self.window.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            self.window,
            text=self.text,
            justify="left",
            background="#ffffe0",
            foreground="#202020",
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=4,
            wraplength=420,
        )
        label.pack()

    def _hide(self, _event: object) -> None:
        if self.window is not None:
            self.window.destroy()
            self.window = None


CONTROL_TOOLTIPS = {
    "preset": "Content profile: sets peak nits, protection strength, and processing scale.\n'portrait' is tuned for footage of people.",
    "hdr_style": "Highlight/shadow character of the result:\nnatural (balanced), cinematic (stronger highlights), night (restrained shadows).",
    "tone": "Vivid maps white to the selected peak. Reference places diffuse white at 203 nits and reserves headroom for small highlights.",
    "peak_nits": "Leave blank to use the preset. Enter 1–10000 nits for vivid or 203–10000 for reference.",
    "input_eotf": "Auto uses each video's tags and pixel format. Choose a specific value to override detection.",
    "upscale_engine": "High-resolution engine.\nFFmpeg scales after HDR conversion.\nRTX Video SDK or Intel OpenVINO SR run super resolution before HDR conversion.",
    "output_scale": "Output resolution scaling.\nSource keeps the original size. 2x turns 1080p into 4K. Custom uses Target Size.",
    "target_size": "Exact output resolution for Custom output size.\nUse even dimensions for HEVC, for example 3840 x 2160.",
    "scaler": "FFmpeg resize algorithm for high-resolution output.\nLanczos is sharpest, bilinear is fastest.",
    "rtx_video_quality": "RTX Video Super Resolution quality.\nHigher levels favor detail preservation over speed. Requires an RTX GPU with the NVIDIA RTX Video SDK (nvidia-vfx) installed.",
}


class AppState:
    IDLE = "idle"
    RUNNING = "running"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class QueueJob:
    request: ConversionRequest
    status: str = "queued"
    files: ConversionFiles | None = None


STATUS_LABELS = {
    "queued": "QUEUED",
    "starting": "STARTING",
    "running": "RUNNING",
    "cancelling": "CANCELLING",
    "completed": "OK",
    "failed": "FAILED",
    "cancelled": "CANCELLED",
}


def list_available_models(models_dir: Path | None = None) -> list[Path]:
    models_dir = models_dir or MODELS_DIR
    if not models_dir.exists():
        return []
    return sorted(path for path in models_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pt")


def filter_models_for_backend(models: list[Path], backend: str, system_name: str | None = None) -> list[Path]:
    return [path for path in models if path.suffix.lower() == ".pt"]


class SDR2HDRGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("sdr2hdr")
        width = min(1160, self.root.winfo_screenwidth() - 32)
        height = min(820, self.root.winfo_screenheight() - 80)
        self.root.geometry(f"{width}x{height}")
        self.state = AppState.IDLE
        self.event_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.cancel_token: CancelToken | None = None
        self.last_output_path: str | None = None
        self._suggested_output: str | None = None
        self._closing = False
        self._file_buttons: list[ttk.Button] = []
        self.queue_jobs: list[QueueJob] = []
        self.current_job_index: int | None = None

        self.system_name = platform.system()
        self.encoder_options = build_encoder_options(self.system_name)
        self.backend_options = build_backend_options(self.system_name)
        self.available_models = list_available_models()
        self.filtered_models = filter_models_for_backend(self.available_models, "auto", self.system_name)
        default_encoder = default_encoder_for_platform(self.system_name)
        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.preset_var = tk.StringVar(value="portrait")
        self.hdr_style_var = tk.StringVar(value="natural")
        self.tone_var = tk.StringVar(value="vivid")
        self.peak_nits_var = tk.StringVar()
        self.input_eotf_var = tk.StringVar(value=DEFAULT_INPUT_EOTF)
        self.upscale_engine_var = tk.StringVar(value=UPSCALE_ENGINE_LABELS["ffmpeg"])
        self.output_scale_var = tk.StringVar(value="Source")
        self.target_width_var = tk.StringVar(value="3840")
        self.target_height_var = tk.StringVar(value="2160")
        self.scaler_var = tk.StringVar(value=SCALER_LABELS["lanczos"])
        self.rtx_video_quality_var = tk.StringVar(value=RTX_VIDEO_QUALITY_LABELS["high"])
        self.intel_sr_model_var = tk.StringVar(value="sr-1032")
        self.intel_sr_device_var = tk.StringVar(value="AUTO")
        self.precision_var = tk.StringVar(value="fp32")
        self.measure_decoded_var = tk.BooleanVar(value=False)
        self.encoder_var = tk.StringVar(value=self.encoder_options[default_encoder])
        self.x265_mode_var = tk.StringVar(value=X265_MODE_OPTIONS["balanced"])
        self.nvenc_mode_var = tk.StringVar(value="balanced")
        self.backend_var = tk.StringVar(value=self.backend_options["auto"])
        default_model = self.filtered_models[0].name if self.filtered_models else ""
        self.model_name_var = tk.StringVar(value=default_model)
        self.model_path_var = tk.StringVar(value=str(self.filtered_models[0]) if self.filtered_models else "")
        self.ai_strength_var = tk.DoubleVar(value=0.25)
        self.ai_strength_label_var = tk.StringVar(value=format_ai_strength(0.25))
        self.status_var = tk.StringVar(value="Idle")
        self.progress_var = tk.StringVar(value="0 frames")
        self.mode_hint_var = tk.StringVar(value="")

        self._build()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self._set_state(AppState.IDLE)
        self.root.after(100, self._drain_events)

    def _build(self) -> None:
        outer = ttk.Frame(self.root, padding=16)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=3)
        outer.columnconfigure(1, weight=2)
        outer.rowconfigure(2, weight=1)

        title = ttk.Label(outer, text="SDR to HDR10 Converter", font=("Helvetica", 18, "bold"))
        title.grid(row=0, column=0, columnspan=2, sticky="w")
        subtitle = ttk.Label(
            outer,
            text="Choose a source, check the input transfer function, then start or queue a conversion.",
            font=("Helvetica", 11),
        )
        subtitle.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 16))

        left = ttk.Frame(outer)
        left.grid(row=2, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(0, weight=1)

        right = ttk.Frame(outer)
        right.grid(row=2, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=2)
        right.rowconfigure(4, weight=1)

        form = ttk.Frame(left)
        form.grid(row=0, column=0, sticky="ew")
        form.columnconfigure(1, weight=1)

        self.input_entry = self._add_path_row(form, 0, "Input", self.input_var, self._browse_input)
        self.output_entry = self._add_path_row(form, 1, "Output", self.output_var, self._browse_output)

        self.preset_combo = self._add_combo_row(form, 2, "Preset", self.preset_var, list(PRESETS))
        self.hdr_style_combo = self._add_combo_row(form, 3, "HDR Style", self.hdr_style_var, list(HDR_STYLE_DEFAULTS))
        ttk.Label(form, text="Tone").grid(row=4, column=0, sticky="w", pady=6, padx=(0, 12))
        tone_row = ttk.Frame(form)
        tone_row.grid(row=4, column=1, columnspan=2, sticky="ew", pady=4)
        tone_row.columnconfigure(0, weight=1)
        self.tone_combo = ttk.Combobox(
            tone_row, textvariable=self.tone_var, values=list(TONE_DIFFUSE_WHITE), state="readonly", width=11,
        )
        self.tone_combo.grid(row=0, column=0, sticky="ew")
        ttk.Label(tone_row, text="Peak Nits").grid(row=0, column=1, padx=(12, 6))
        self.peak_nits_entry = ttk.Entry(tone_row, textvariable=self.peak_nits_var, width=8)
        self.peak_nits_entry.grid(row=0, column=2)
        self.peak_nits_hint = ttk.Label(tone_row)
        self.peak_nits_hint.grid(row=0, column=3, padx=(8, 0))
        self.input_eotf_combo = self._add_combo_row(form, 5, "Input EOTF", self.input_eotf_var, list(INPUT_EOTF_OPTIONS))
        self.upscale_engine_combo = self._add_combo_row(
            form,
            6,
            "Upscale Engine",
            self.upscale_engine_var,
            [UPSCALE_ENGINE_LABELS[key] for key in UPSCALE_ENGINE_OPTIONS],
        )
        self.output_scale_combo = self._add_combo_row(
            form,
            7,
            "Output Size",
            self.output_scale_var,
            list(OUTPUT_SCALE_OPTIONS),
        )
        target_row = ttk.Frame(form)
        target_row.grid(row=8, column=1, sticky="w", pady=6)
        self.target_width_entry = ttk.Entry(target_row, textvariable=self.target_width_var, width=8)
        self.target_width_entry.grid(row=0, column=0, sticky="w")
        ttk.Label(target_row, text="x").grid(row=0, column=1, padx=6)
        self.target_height_entry = ttk.Entry(target_row, textvariable=self.target_height_var, width=8)
        self.target_height_entry.grid(row=0, column=2, sticky="w")
        ttk.Label(form, text="Target Size").grid(row=8, column=0, sticky="w", pady=6, padx=(0, 12))
        self.scaler_combo = self._add_combo_row(
            form,
            9,
            "Scaler",
            self.scaler_var,
            [SCALER_LABELS[key] for key in SCALER_OPTIONS],
        )
        ttk.Label(form, text="SR Settings").grid(row=10, column=0, sticky="w", pady=4)
        sr = ttk.Frame(form)
        sr.grid(row=10, column=1, sticky="w", pady=4)
        self.rtx_video_quality_combo = ttk.Combobox(
            sr, textvariable=self.rtx_video_quality_var, values=list(RTX_VIDEO_QUALITY_LABELS.values()), width=25,
        )
        self.rtx_video_quality_combo.grid(row=0, column=0)
        self.intel_model_combo = ttk.Combobox(sr, textvariable=self.intel_sr_model_var,
                                             values=INTEL_SR_MODEL_OPTIONS, width=12)
        self.intel_device_combo = ttk.Combobox(sr, textvariable=self.intel_sr_device_var,
                                              values=INTEL_SR_DEVICE_OPTIONS, width=9)
        self.intel_model_combo.grid(row=0, column=0)
        self.intel_device_combo.grid(row=0, column=1, padx=(8, 0))
        Tooltip(self.intel_model_combo, "OpenVINO model. Native scale is 4x for sr-1032 and 3x for sr-1033.")
        Tooltip(self.intel_device_combo, "OpenVINO execution device for super resolution.")
        Tooltip(self.preset_combo, CONTROL_TOOLTIPS["preset"])
        Tooltip(self.hdr_style_combo, CONTROL_TOOLTIPS["hdr_style"])
        Tooltip(self.tone_combo, CONTROL_TOOLTIPS["tone"])
        Tooltip(self.peak_nits_entry, CONTROL_TOOLTIPS["peak_nits"])
        Tooltip(self.input_eotf_combo, CONTROL_TOOLTIPS["input_eotf"])
        Tooltip(self.upscale_engine_combo, CONTROL_TOOLTIPS["upscale_engine"])
        Tooltip(self.output_scale_combo, CONTROL_TOOLTIPS["output_scale"])
        Tooltip(self.target_width_entry, CONTROL_TOOLTIPS["target_size"])
        Tooltip(self.target_height_entry, CONTROL_TOOLTIPS["target_size"])
        Tooltip(self.scaler_combo, CONTROL_TOOLTIPS["scaler"])
        Tooltip(self.rtx_video_quality_combo, CONTROL_TOOLTIPS["rtx_video_quality"])
        self.encoder_combo = self._add_combo_row(form, 11, "Encoder", self.encoder_var, list(self.encoder_options.values()))
        self.x265_combo = self._add_combo_row(form, 12, "Speed/Quality", self.x265_mode_var, list(X265_MODE_OPTIONS.values()))
        self.backend_combo = self._add_combo_row(form, 13, "Backend", self.backend_var, list(self.backend_options.values()))
        self.precision_combo = ttk.Combobox(form, textvariable=self.precision_var, values=("fp32", "fp16"), width=7)
        self.precision_combo.grid(row=13, column=2, padx=(8, 0))
        Tooltip(self.precision_combo, "AI model precision. FP16 requires a CUDA model device.")
        self.model_combo = self._add_combo_row(
            form,
            14,
            "AI Model",
            self.model_name_var,
            [path.name for path in self.filtered_models] or ["No compatible models"],
        )
        self.refresh_button = ttk.Button(form, text="Refresh", command=self._refresh_available_models)
        self.refresh_button.grid(row=14, column=2, padx=(8, 0))
        ttk.Label(form, text="AI Strength").grid(row=15, column=0, sticky="w", pady=6, padx=(0, 12))
        slider_row = ttk.Frame(form)
        slider_row.grid(row=15, column=1, sticky="ew", pady=6)
        slider_row.columnconfigure(0, weight=1)
        self.ai_strength_scale = ttk.Scale(
            slider_row,
            from_=0.0,
            to=1.0,
            orient="horizontal",
            variable=self.ai_strength_var,
            command=self._sync_ai_strength_label,
        )
        self.ai_strength_scale.grid(row=0, column=0, sticky="ew")
        ttk.Label(slider_row, textvariable=self.ai_strength_label_var, width=5).grid(row=0, column=1, padx=(8, 0))
        ttk.Label(form, textvariable=self.mode_hint_var, wraplength=470).grid(
            row=16, column=0, columnspan=3, sticky="w", pady=(4, 0)
        )

        self.measure_decoded_check = ttk.Checkbutton(
            form, text="Measure MaxCLL and MaxFALL after encoding (extra decode pass)",
            variable=self.measure_decoded_var,
        )
        self.measure_decoded_check.grid(row=17, column=0, columnspan=3, sticky="w", pady=(4, 0))

        controls = ttk.Frame(left)
        controls.grid(row=1, column=0, sticky="ew", pady=(16, 12))
        self.start_button = ttk.Button(controls, text="Start Queue", command=self._start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(controls, text="Stop Current", command=self._stop)
        self.stop_button.pack(side="left", padx=(8, 0))
        self.open_output_button = ttk.Button(controls, text="Open Output", command=self._open_output)
        self.open_output_button.pack(side="left", padx=(8, 0))
        self.open_folder_button = ttk.Button(controls, text="Open Folder", command=self._open_folder)
        self.open_folder_button.pack(side="left", padx=(8, 0))

        status_frame = ttk.Frame(left)
        status_frame.grid(row=2, column=0, sticky="ew")
        ttk.Label(status_frame, textvariable=self.status_var, font=("Helvetica", 11, "bold"),
                  wraplength=470).pack(anchor="w")
        ttk.Label(status_frame, textvariable=self.progress_var, wraplength=470).pack(anchor="w", pady=(4, 8))
        self.progress = ttk.Progressbar(status_frame, mode="determinate", maximum=100)
        self.progress.pack(fill="x")

        ttk.Label(right, text="Log").grid(row=3, column=0, sticky="w", pady=(12, 6))
        self.log = tk.Text(right, height=8, width=40, wrap="word", state="disabled")
        self.log.grid(row=4, column=0, sticky="nsew")
        log_scroll = ttk.Scrollbar(right, command=self.log.yview)
        log_scroll.grid(row=4, column=1, sticky="ns")
        self.log.configure(yscrollcommand=log_scroll.set)

        queue_controls = ttk.Frame(right)
        queue_controls.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.add_queue_button = ttk.Button(queue_controls, text="Add To Queue", command=self._enqueue_current)
        self.add_queue_button.pack(side="left")
        self.add_files_button = ttk.Button(queue_controls, text="Add Files", command=self._enqueue_files)
        self.add_files_button.pack(side="left", padx=(8, 0))
        self.remove_queue_button = ttk.Button(queue_controls, text="Remove Selected", command=self._remove_selected_job)
        self.remove_queue_button.pack(side="left", padx=(8, 0))
        self.clear_queue_button = ttk.Button(queue_controls, text="Clear Queue", command=self._clear_queue)
        self.clear_queue_button.pack(side="left", padx=(8, 0))

        ttk.Label(right, text="Queue").grid(row=1, column=0, sticky="w", pady=(8, 6))
        self.queue_view = ttk.Treeview(right, columns=("status", "input", "output"), show="headings", height=14)
        self.queue_view.heading("status", text="Status")
        self.queue_view.heading("input", text="Input")
        self.queue_view.heading("output", text="Output")
        self.queue_view.column("status", width=90, anchor="w")
        self.queue_view.column("input", width=170, anchor="w")
        self.queue_view.column("output", width=220, anchor="w")
        self.queue_view.grid(row=2, column=0, sticky="nsew")
        queue_scroll = ttk.Scrollbar(right, command=self.queue_view.yview)
        queue_scroll.grid(row=2, column=1, sticky="ns")
        self.queue_view.configure(yscrollcommand=queue_scroll.set)

        self.input_var.trace_add("write", self._sync_output_path)
        self.encoder_var.trace_add("write", self._sync_encoder_ui)
        self.x265_mode_var.trace_add("write", self._sync_mode_hint)
        self.nvenc_mode_var.trace_add("write", self._sync_mode_hint)
        self.backend_var.trace_add("write", self._sync_mode_hint)
        self.backend_var.trace_add("write", self._refresh_model_choices)
        self.upscale_engine_var.trace_add("write", self._sync_upscale_ui)
        self.output_scale_var.trace_add("write", self._sync_resolution_ui)
        self.target_width_var.trace_add("write", self._sync_mode_hint)
        self.target_height_var.trace_add("write", self._sync_mode_hint)
        self.scaler_var.trace_add("write", self._sync_mode_hint)
        self.rtx_video_quality_var.trace_add("write", self._sync_mode_hint)
        self.preset_var.trace_add("write", self._sync_preset)
        self.hdr_style_var.trace_add("write", self._sync_mode_hint)
        self.model_name_var.trace_add("write", self._sync_selected_model)
        self.model_path_var.trace_add("write", self._sync_model_controls)
        self._sync_encoder_ui()
        self._sync_preset()
        self._refresh_model_choices()
        self._sync_selected_model()
        self._sync_model_controls()
        self._sync_upscale_ui()
        self._sync_resolution_ui()
        self._sync_mode_hint()
        self._refresh_job_list()

    def _add_path_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        browse_command: object,
    ) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=6, padx=(0, 12))
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", pady=6)
        button = ttk.Button(parent, text="Browse", command=browse_command)
        button.grid(row=row, column=2, padx=(8, 0))
        self._file_buttons.append(button)
        return entry

    def _add_combo_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        values: list[str],
    ) -> ttk.Combobox:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=6, padx=(0, 12))
        combo = ttk.Combobox(parent, textvariable=variable, values=values, state="readonly", width=26)
        combo.grid(row=row, column=1, sticky="ew", pady=4)
        return combo

    def _sync_output_path(self, *_: object) -> None:
        if not self.input_var.get():
            return
        current = self.output_var.get().strip()
        if not current or current == self._suggested_output:
            try:
                self._suggested_output = build_output_path(self.input_var.get())
            except ValueError:
                return  # The user may still be typing a drive or directory.
            self.output_var.set(self._suggested_output)

    def _sync_preset(self, *_: object) -> None:
        name = self.preset_var.get()
        self.peak_nits_hint.configure(text=f"Blank uses {PRESETS[name].peak_nits:g}")
        self.ai_strength_var.set(0.25 if name == "portrait" else PRESETS[name].ai_strength)
        self._sync_ai_strength_label()
        self._sync_mode_hint()

    def _sync_encoder_ui(self, *_: object) -> None:
        encoder = self._selected_encoder()
        nvenc = encoder == "hevc_nvenc"
        editable = (nvenc or encoder == "libx265") and self.state not in {AppState.RUNNING, AppState.CANCELLING}
        self.x265_combo.configure(
            state="readonly" if editable else "disabled",
            textvariable=self.nvenc_mode_var if nvenc else self.x265_mode_var,
            values=NVENC_MODES if nvenc else list(X265_MODE_OPTIONS.values()),
        )
        self._sync_mode_hint()

    def _sync_mode_hint(self, *_: object) -> None:
        target_width, target_height = self._target_resolution_preview()
        self.mode_hint_var.set(
            describe_mode_hint(
                self._selected_encoder(),
                self.nvenc_mode_var.get() if self._selected_encoder() == "hevc_nvenc" else self._selected_x265_mode(),
                self._selected_backend(),
                self.preset_var.get(),
                self.model_path_var.get(),
                self._selected_output_scale(),
                self._selected_scaler(),
                target_width,
                target_height,
                self._selected_upscale_engine(),
            )
        )

    def _sync_upscale_ui(self, *_: object) -> None:
        running = getattr(self, "state", AppState.IDLE) in {AppState.RUNNING, AppState.CANCELLING}
        engine = self._selected_upscale_engine()
        resize = self.output_scale_var.get() != "Source" and not running
        if engine == "intel-vino":
            self.rtx_video_quality_combo.grid_remove()
            self.intel_model_combo.grid()
            self.intel_device_combo.grid()
        else:
            self.intel_model_combo.grid_remove()
            self.intel_device_combo.grid_remove()
            self.rtx_video_quality_combo.grid()
        for widget, owner in (
            (self.rtx_video_quality_combo, "rtx-video"), (self.scaler_combo, "ffmpeg"),
            (self.intel_model_combo, "intel-vino"), (self.intel_device_combo, "intel-vino"),
        ):
            widget.configure(state="readonly" if resize and engine == owner else "disabled")
        self._sync_mode_hint()

    def _sync_resolution_ui(self, *_: object) -> None:
        running = getattr(self, "state", AppState.IDLE) in {AppState.RUNNING, AppState.CANCELLING}
        entry_state = "normal" if self._uses_custom_output_size() and not running else "disabled"
        self.target_width_entry.configure(state=entry_state)
        self.target_height_entry.configure(state=entry_state)
        self._sync_upscale_ui()

    def _sync_selected_model(self, *_: object) -> None:
        selected_name = self.model_name_var.get().strip()
        selected_path = next((path for path in self.filtered_models if path.name == selected_name), None)
        self.model_path_var.set(str(selected_path) if selected_path else "")
        self._sync_mode_hint()

    def _sync_ai_strength_label(self, *_: object) -> None:
        self.ai_strength_label_var.set(format_ai_strength(self.ai_strength_var.get()))

    def _sync_model_controls(self, *_: object) -> None:
        has_model = bool(self.model_path_var.get().strip())
        running = self.state in {AppState.RUNNING, AppState.CANCELLING}
        scale_state = "normal" if has_model and not running else "disabled"
        self.ai_strength_scale.configure(state=scale_state)
        can_use_half = self._selected_backend() in ("cuda", "auto")
        if not can_use_half:
            self.precision_var.set("fp32")
        self.precision_combo.configure(state="readonly" if can_use_half and not running else "disabled")
        self._sync_ai_strength_label()
        self._sync_mode_hint()
        combo_state = "disabled" if running else "readonly"
        self.model_combo.configure(state=combo_state if self.filtered_models else "disabled")

    def _selected_encoder(self) -> str:
        for key, label in self.encoder_options.items():
            if self.encoder_var.get() == label:
                return key
        return "libx265"

    def _selected_x265_mode(self) -> str:
        for key, label in X265_MODE_OPTIONS.items():
            if self.x265_mode_var.get() == label:
                return key
        return "balanced"

    def _selected_backend(self) -> str:
        for key, label in self.backend_options.items():
            if self.backend_var.get() == label:
                return key
        return "auto"

    def _selected_upscale_engine(self) -> str:
        selected = self.upscale_engine_var.get()
        for key, label in UPSCALE_ENGINE_LABELS.items():
            if selected == label:
                return key
        return "ffmpeg"

    def _selected_output_scale(self) -> float:
        if self._uses_custom_output_size():
            return 1.0
        return OUTPUT_SCALE_OPTIONS.get(self.output_scale_var.get(), 1.0)

    def _uses_custom_output_size(self) -> bool:
        return self.output_scale_var.get() == "Custom"

    def _parse_target_resolution(self, strict: bool) -> tuple[int | None, int | None]:
        if not self._uses_custom_output_size():
            return None, None
        width_text = self.target_width_var.get().strip()
        height_text = self.target_height_var.get().strip()
        try:
            width = int(width_text)
            height = int(height_text)
        except ValueError as exc:
            if strict:
                raise ValueError("Target size must be numeric.") from exc
            return None, None
        return width, height

    def _selected_target_resolution(self) -> tuple[int | None, int | None]:
        return self._parse_target_resolution(strict=True)

    def _target_resolution_preview(self) -> tuple[int | None, int | None]:
        return self._parse_target_resolution(strict=False)

    def _selected_scaler(self) -> str:
        selected = self.scaler_var.get()
        for key, label in SCALER_LABELS.items():
            if selected == label:
                return key
        return "lanczos"

    def _selected_rtx_video_quality(self) -> str:
        selected = self.rtx_video_quality_var.get()
        for key, label in RTX_VIDEO_QUALITY_LABELS.items():
            if selected == label:
                return key
        return "high"

    def _browse_input(self) -> None:
        path = filedialog.askopenfilename(title="Select input video")
        if path:
            self.input_var.set(path)

    def _browse_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Select output video",
            defaultextension=".mp4",
            filetypes=[("MP4 files", "*.mp4"), ("Matroska", "*.mkv"), ("QuickTime", "*.mov"), ("All files", "*.*")],
        )
        if path:
            self.output_var.set(path)

    def _refresh_available_models(self) -> None:
        self.available_models = list_available_models()
        self._refresh_model_choices()

    def _refresh_model_choices(self, *_: object) -> None:
        self.filtered_models = filter_models_for_backend(self.available_models, self._selected_backend(), self.system_name)
        values = [path.name for path in self.filtered_models] or ["No compatible models"]
        self.model_combo.configure(values=values)
        if self.filtered_models:
            current = self.model_name_var.get().strip()
            if current not in values:
                self.model_name_var.set(values[0])
            else:
                self._sync_selected_model()
        else:
            self.model_name_var.set("No compatible models")
            self.model_path_var.set("")
        self._sync_model_controls()

    def _log(self, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        self.log.configure(state="normal")
        self.log.insert("end", f"[{timestamp}] {message}\n")
        if int(self.log.index("end-1c").split(".")[0]) > 2500:
            self.log.delete("1.0", "501.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _build_request(self) -> ConversionRequest:
        target_width, target_height = self._selected_target_resolution()
        peak_text = self.peak_nits_var.get().strip()
        try:
            peak_nits = float(peak_text) if peak_text else None
        except ValueError as exc:
            raise ValueError("Enter a number for Peak Nits or leave it blank to use the preset.") from exc
        return ConversionRequest(
            input_path=self.input_var.get().strip(),
            output_path=self.output_var.get().strip(),
            preset=self.preset_var.get(),
            hdr_style=self.hdr_style_var.get(),
            tone=self.tone_var.get(),
            peak_nits=peak_nits,
            input_eotf=self.input_eotf_var.get(),
            encoder=self._selected_encoder(),
            nvenc_mode=self.nvenc_mode_var.get() if self._selected_encoder() == "hevc_nvenc" else "balanced",
            x265_mode=self._selected_x265_mode(),
            backend=self._selected_backend(),
            upscale_engine=self._selected_upscale_engine(),
            output_scale=self._selected_output_scale(),
            target_width=target_width,
            target_height=target_height,
            scaler=self._selected_scaler(),
            rtx_video_quality=self._selected_rtx_video_quality(),
            intel_sr_model=self.intel_sr_model_var.get(),
            intel_sr_device=self.intel_sr_device_var.get(),
            inference_precision=self.precision_var.get(),
            measure_decoded=self.measure_decoded_var.get(),
            cuda_graphs=True,
            model_path=self.model_path_var.get().strip() or None,
            ai_strength=self.ai_strength_var.get() if self.model_path_var.get().strip() else None,
            device="auto",
            fallback_to_x265_on_hardware_error=True,
            keep_partial_output_on_cancel=True,
        )

    def _validate_request(self, request: ConversionRequest) -> None:
        if not request.input_path:
            raise ValueError("Input path is required.")
        if not request.output_path:
            raise ValueError("Output path is required.")
        validate_request(request)

    def _refresh_job_list(self) -> None:
        self.queue_view.delete(*self.queue_view.get_children())
        for index, job in enumerate(self.queue_jobs):
            self.queue_view.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    STATUS_LABELS.get(job.status, job.status.upper()),
                    Path(job.request.input_path).name,
                    Path(job.request.output_path).name,
                ),
            )

    def _set_job_status(self, index: int | None, status: str) -> None:
        if index is None:
            return
        if 0 <= index < len(self.queue_jobs):
            self.queue_jobs[index].status = status
            self._refresh_job_list()

    def _enqueue_requests(self, requests: list[ConversionRequest]) -> None:
        # Validate a whole batch before adding the first item. An automatically
        # named output (a_hdr.mp4) may be another selected input.
        pending = [job.request for job in self.queue_jobs if job.status == "queued"]
        additions = []
        for original in requests:
            request = replace(original)
            self._validate_request(request)
            for other in pending:
                dest, previous = Path(request.output_path), Path(other.output_path)
                if (paths_overlap(dest, previous)
                        or any(paths_overlap(dest, source) for source in input_paths(other))
                        or any(paths_overlap(previous, source) for source in input_paths(request))):
                    raise ValueError(f"Queue path conflict: {request.output_path} / {other.output_path}")
            pending.append(request)
            additions.append(QueueJob(request, files=ConversionFiles.capture(request)))
        self.queue_jobs.extend(additions)
        for job in additions:
            self._log(f"Queued: {Path(job.request.input_path).name}")
        self._refresh_job_list()

    def _enqueue_current(self) -> None:
        try:
            self._enqueue_requests([self._build_request()])
        except (ValueError, OSError) as exc:
            messagebox.showerror("Cannot queue", str(exc))

    def _enqueue_files(self) -> None:
        paths = filedialog.askopenfilenames(title="Select input videos")
        if not paths:
            return
        try:
            settings = self._build_request()
            self._enqueue_requests([
                replace(settings, input_path=str(path), output_path=build_output_path(str(path))) for path in paths
            ])
        except (ValueError, OSError) as exc:
            messagebox.showerror("Cannot queue", str(exc))

    def _selected_job_indices(self) -> list[int]:
        return sorted((int(item_id) for item_id in self.queue_view.selection()), reverse=True)

    def _remove_selected_job(self) -> None:
        if self.state in {AppState.RUNNING, AppState.CANCELLING}:
            return
        removed = False
        for index in self._selected_job_indices():
            if 0 <= index < len(self.queue_jobs):
                del self.queue_jobs[index]
                removed = True
        if removed:
            self._refresh_job_list()
            self._log("Removed selected queue items")

    def _clear_queue(self) -> None:
        if self.state in {AppState.RUNNING, AppState.CANCELLING}:
            return
        self.queue_jobs.clear()
        self.current_job_index = None
        self._refresh_job_list()
        self._log("Cleared queue")

    def _next_pending_job_index(self) -> int | None:
        for index, job in enumerate(self.queue_jobs):
            if job.status == "queued":
                return index
        return None

    def _start_job(self, index: int) -> None:
        job = self.queue_jobs[index]
        request = job.request
        self.current_job_index = index
        self._set_job_status(index, "starting")
        self.cancel_token = CancelToken()
        self.last_output_path = None
        self.progress.configure(mode="indeterminate", value=0)
        self.progress.start(10)
        self.status_var.set("Starting")
        self.progress_var.set("Loading AI model")
        self._log(f"Starting conversion: {Path(request.input_path).name}")
        self._set_state(AppState.RUNNING)

        token = self.cancel_token
        last_update = 0.0

        def progress(processed: int, total: int | None, fps: float | None) -> None:
            nonlocal last_update
            now = time.monotonic()
            if processed in (1, total) or now - last_update >= 0.1:
                self.event_queue.put(("progress", (processed, total, fps)))
                last_update = now

        callbacks = ConversionCallbacks(
            on_status=lambda message: self.event_queue.put(("detail_status", message)),
            on_progress=progress,
        )

        def worker() -> None:
            try:
                result = run_conversion(request, callbacks=callbacks, cancel_token=token, queued_files=job.files)
                self.event_queue.put(("complete", result))
            except Exception as exc:
                self.event_queue.put(("failed", str(exc)))

        self.worker = threading.Thread(target=worker, name="sdr2hdr-job")
        self.worker.start()

    def _start(self) -> None:
        if self.state in {AppState.RUNNING, AppState.CANCELLING}:
            return
        if self._next_pending_job_index() is None:
            try:
                self._enqueue_requests([self._build_request()])
            except (ValueError, OSError) as exc:
                messagebox.showerror("Cannot start", str(exc))
                return
        next_index = self._next_pending_job_index()
        if next_index is None:
            return
        self._start_job(next_index)

    def _stop(self) -> None:
        if self.cancel_token is not None:
            self.cancel_token.cancel()
            self._set_job_status(self.current_job_index, "cancelling")
            self.status_var.set("Cancelling")
            self.progress_var.set("Stopping current job")
            self._set_state(AppState.CANCELLING)
            self._log("Stop requested")

    def _close(self) -> None:
        if self.worker is None:
            self.root.destroy()
            return
        self._closing = True
        self._stop()

    def _open_output(self) -> None:
        if not self.last_output_path:
            return
        open_path(self.last_output_path)

    def _open_folder(self) -> None:
        if not self.last_output_path:
            return
        open_path(str(Path(self.last_output_path).parent))

    def _set_state(self, state: str) -> None:
        self.state = state
        running = state in {AppState.RUNNING, AppState.CANCELLING}
        idle_like = state in {AppState.IDLE, AppState.COMPLETED, AppState.FAILED, AppState.CANCELLED}
        field_state = "disabled" if running else "normal"
        combo_state = "disabled" if running else "readonly"
        for button in [*self._file_buttons, self.refresh_button, self.measure_decoded_check]:
            button.configure(state=field_state)
        self.input_entry.configure(state=field_state)
        self.output_entry.configure(state=field_state)
        self.start_button.configure(state="disabled" if running else "normal")
        self.stop_button.configure(state="normal" if state == AppState.RUNNING else "disabled")
        self.add_queue_button.configure(state="disabled" if running else "normal")
        self.add_files_button.configure(state="disabled" if running else "normal")
        self.remove_queue_button.configure(state="disabled" if running else "normal")
        self.clear_queue_button.configure(state="disabled" if running else "normal")
        self.open_output_button.configure(state="normal" if idle_like and self.last_output_path else "disabled")
        self.open_folder_button.configure(state="normal" if idle_like and self.last_output_path else "disabled")
        self.preset_combo.configure(state=combo_state)
        self.hdr_style_combo.configure(state=combo_state)
        self.tone_combo.configure(state=combo_state)
        self.peak_nits_entry.configure(state=field_state)
        self.input_eotf_combo.configure(state=combo_state)
        self.upscale_engine_combo.configure(state=combo_state)
        self.output_scale_combo.configure(state=combo_state)
        self._sync_resolution_ui()
        self.encoder_combo.configure(state=combo_state)
        self.backend_combo.configure(state=combo_state)
        self._sync_encoder_ui()
        self._sync_model_controls()

    def _finish_current_job(self) -> None:
        self.cancel_token = None
        self.worker = None
        self.current_job_index = None

    def _drain_events(self) -> None:
        while True:
            try:
                kind, payload = self.event_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "detail_status":
                if self.state != AppState.CANCELLING:
                    self.status_var.set(str(payload).splitlines()[0][:90] if payload else "")
                    self.progress_var.set("")
                self._log(str(payload))
            elif kind == "progress":
                if self.state == AppState.CANCELLING:
                    continue
                processed, total, fps = payload
                if self.current_job_index is not None:
                    current_status = self.queue_jobs[self.current_job_index].status
                    if current_status == "starting":
                        self._set_job_status(self.current_job_index, "running")
                if total:
                    self.progress.stop()
                    self.progress.configure(mode="determinate", maximum=100, value=min(100, (processed / total) * 100))
                if self.state == AppState.RUNNING:
                    self.status_var.set("Converting")
                fps_text = f"{fps:.1f} fps" if fps else "n/a"
                self.progress_var.set(f"{processed}/{total or '?'} frames, {fps_text}")
            elif kind in ("complete", "failed"):
                self.progress.stop()
                advance = self.state != AppState.CANCELLING and not self._closing
                self.progress.configure(mode="determinate", maximum=100, value=0)
                if kind == "failed":
                    state = AppState.FAILED
                    self.status_var.set("Failed")
                    self.progress_var.set("Conversion failed")
                    self._log(f"Conversion failed: {payload}")
                elif payload.cancelled:
                    state = AppState.CANCELLED
                    self.status_var.set("Cancelled")
                    message = f"Cancelled after {payload.processed_frames} frames"
                    if payload.partial_saved:
                        self.last_output_path = payload.output_path
                        message += f". Partial output saved to {payload.output_path}"
                    self.progress_var.set(message)
                    self._log(message)
                    advance = False
                else:
                    state = AppState.COMPLETED
                    self.last_output_path = payload.output_path
                    self.progress.configure(value=100)
                    self.status_var.set("Completed")
                    self.progress_var.set(f"{payload.processed_frames} frames written")
                    self._log(f"Completed: {payload.output_path}")
                self._set_job_status(self.current_job_index, state)
                self._finish_current_job()
                if self._closing:
                    self.root.destroy()
                    return
                next_index = self._next_pending_job_index() if advance else None
                if next_index is not None:
                    self._start_job(next_index)
                else:
                    self._set_state(state)
        self.root.after(100, self._drain_events)


def main() -> int:
    root = tk.Tk()
    app = SDR2HDRGUI(root)
    app._log("Ready")
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
