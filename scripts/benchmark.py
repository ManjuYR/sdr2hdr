"""Measure run_conversion including setup, drain and metadata, excluding module imports."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import threading
from pathlib import Path
from time import perf_counter

import psutil
import torch

import sdr2hdr.core as core
from sdr2hdr import app
from sdr2hdr.io import ffprobe_video

try:
    import pynvml as nv

    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
except Exception:
    gpu = None

MB = 1024**2


class Meter:
    def __init__(self):
        self.process = psutil.Process()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.main_before = sum(self.process.cpu_times()[:2])
        self.cpu = {}
        self.rss = self.tree_rss = self.vram = 0
        self.busy = []

    def sample(self):
        while not self.stopped.is_set():
            rss = self.process.memory_info().rss
            self.rss = max(self.rss, rss)
            for child in self.process.children():
                try:
                    rss += child.memory_info().rss
                    self.cpu[child.pid] = sum(child.cpu_times()[:2])
                except psutil.Error:
                    pass
            self.tree_rss = max(self.tree_rss, rss)
            if gpu is not None:
                self.busy.append(nv.nvmlDeviceGetUtilizationRates(gpu).gpu)
                self.vram = max(self.vram, nv.nvmlDeviceGetMemoryInfo(gpu).used)
            self.stopped.wait(0.05)


def profile_calls(cuda):
    """Instrument a standalone run. Nested measurements overlap. Use eager mode for per-op events."""
    from functools import wraps

    timings = {}
    events = {}

    def instrument(cls, name, device=False):
        if not hasattr(cls, name):
            return
        original = getattr(cls, name)

        @wraps(original)
        def timed(*args, **kwargs):
            if cuda and device:
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
            start = perf_counter()
            result = original(*args, **kwargs)
            timings.setdefault(name, []).append(perf_counter() - start)
            if cuda and device:
                end.record()
                events.setdefault(name, []).append((begin, end))
            return result

        if isinstance(cls, type) and isinstance(vars(cls).get(name), staticmethod):
            timed = staticmethod(timed)
        setattr(cls, name, timed)

    # Timings are for host calls (including waiting) and GPU stream events
    # separately. FFmpeg runs concurrently. Its stdin write time reflects
    # backpressure, not the duration of the encoder kernels.
    original_encoder = app.open_encoder

    @wraps(original_encoder)
    def wrap_encoder(*args, **kwargs):
        process = original_encoder(*args, **kwargs)
        instrument(process.stdin, "write")
        return process

    app.open_encoder = wrap_encoder
    if hasattr(app, "Planar420"):
        instrument(app.Planar420, "rgb_tensor", True)
        instrument(app.Planar420, "bgr16")
    for name in (
        "open_decoder",
        "open_encoder",
        "read_frame",
        "finalize_process",
        "measure_decoded_light_levels",
        "restamp_hdr_metadata",
        "build_enhancer",
        "mux_hdr10",
    ):
        instrument(app, name)
    for name in (
        "process_frame",
        "process_frame_tensor",
        "_process_device_tensor",
        "_torch_gain_map",
        "_numpy_gain_map",
        "_finish_numpy",
        "_tensor_from_rgb",
        "_tensor_from_bgr",
        "_update_pq_stats",
        "_to_pinned_output",
        "_torch_linear_to_pq",
        "_torch_apply_dither",
        "_torch_decode_to_linear",
        "_finish_torch",
        "_torch_update_light_levels",
        "_torch_scene",
        "_torch_masks",
        "_torch_stabilize_gain_map",
    ):
        instrument(core.SDRToHDRProcessor, name, True)
    for name in ("estimate", "estimate_torch", "_run_model"):
        instrument(app.TorchMapEnhancer, name, True)
    for cls in (app.RtxVideoUpscaler, app.OpenVINOUpscaler):
        for name in ("upscale", "upscale_tensor"):
            instrument(cls, name, True)
    return timings, events


def measure(req, cuda):
    times = []
    status = []
    meter = Meter()
    meter.thread.start()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    try:
        result = app.run_conversion(
            req,
            callbacks=app.ConversionCallbacks(
                on_status=lambda msg: status.append((msg, round(perf_counter() - start, 4))),
                on_progress=lambda *args: times.append(perf_counter() - start),
            ),
        )
        if cuda:
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
    finally:
        meter.stopped.set()
        meter.thread.join()
    cpu = sum(meter.process.cpu_times()[:2]) - meter.main_before + sum(meter.cpu.values())
    n = result.processed_frames
    data = dict(
        frames=n,
        seconds=elapsed,
        fps=n / elapsed,
        ms_frame=elapsed * 1000 / n,
        first_s=times[0],
        drain_s=elapsed - times[-1],
        status=status,
        bytes=Path(result.output_path).stat().st_size,
        cpu_pct=cpu / elapsed / psutil.cpu_count() * 100,
        rss_mib=meter.rss / MB,
        tree_mib=meter.tree_rss / MB,
        cuda_mib=torch.cuda.max_memory_allocated() / MB if cuda else None,
        gpu_pct=sum(meter.busy) / len(meter.busy) if meter.busy else None,
        device_mib=meter.vram / MB if meter.busy else None,
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--backend", choices=["cuda", "numpy", "torch-cpu", "xpu", "mps"], default="cuda")
    p.add_argument("--encoder", default="hevc_nvenc")
    p.add_argument("--nvenc-mode", choices=["balanced", "final"], default="balanced")
    p.add_argument("--measure-decoded", action="store_true", help="Include the extra HEVC light-level scan")
    p.add_argument("--mode", default="balanced")
    p.add_argument("--model", default="models/enhancement_model_reuse_v1.pt")
    p.add_argument("--preset", default="portrait")
    p.add_argument("--tone", default="vivid")
    # This script can also import earlier revisions of the conversion API.
    p.add_argument("--input-eotf", choices=app.INPUT_EOTF_OPTIONS, default=app.ConversionRequest.input_eotf,
                   help="SDR decoding (default %(default)s in the loaded version)")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--engine", default="ffmpeg")
    p.add_argument("--frames", type=int)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--no-cuda-fusion", action="store_true")
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    p.add_argument("--intel-device", default="AUTO")
    p.add_argument("--intel-model", default="sr-1032")
    args = p.parse_args()
    report = args.out.with_suffix(".json")
    if args.out.exists() or report.exists() or args.out.is_symlink() or report.is_symlink():
        p.error("Choose a new output name for both the video and .json report")
    if args.warmup < 0 or args.runs < 1:
        p.error("Set --warmup >= 0 and --runs >= 1")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    req = app.ConversionRequest(
        input_path=str(args.source),
        output_path=str(args.out),
        model_path=args.model,
        device="auto",
        backend=args.backend,
        encoder=args.encoder,
        x265_mode=args.mode,
        preset=args.preset,
        ai_strength=0.25,
        input_eotf=args.input_eotf,
        tone=args.tone,
        max_frames=args.frames,
        output_scale=args.scale,
        upscale_engine=args.engine,
    )
    if hasattr(req, "cuda_graphs"):
        req.cuda_graphs = not args.eager and not args.profile
        req.measure_decoded = args.measure_decoded
        req.intel_sr_device = args.intel_device
        req.intel_sr_model = args.intel_model
        req.inference_precision = args.precision
    elif args.measure_decoded or args.precision != "fp32":
        p.error("This version does not support decoded measurement or FP16 selection")
    if hasattr(req, "cuda_fusion"):
        req.cuda_fusion = not args.no_cuda_fusion
    if hasattr(req, "nvenc_mode"):
        req.nvenc_mode = args.nvenc_mode
    elif args.nvenc_mode != "balanced":
        p.error("This version has no NVENC final mode")
    info = ffprobe_video(str(args.source))
    cuda = args.backend == "cuda"
    print(app.__file__, args.out, flush=True)
    data = dict(
        input=str(args.source),
        rate=info.fps,
        settings=vars(req),
        samples=[],
        warmup=[],
        system=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True, errors="replace").splitlines()[0],
        gpu=torch.cuda.get_device_name() if cuda else None,
        cuda=torch.version.cuda if cuda else None,
        logical_cpus=psutil.cpu_count(),
    )
    for i in range(args.warmup):
        data["warmup"].append(measure(req, cuda))
        print("warm", data["warmup"][-1], flush=True)
    if args.profile:
        timings, events = profile_calls(cuda)
    for i in range(args.runs):
        record = measure(req, cuda)
        record["realtime"] = record["fps"] / info.fps
        data["samples"].append(record)
        print("run", i + 1, record, flush=True)
    if args.profile:
        data["cpu_ms_call"] = {k: 1000 * sum(v) / len(v) for k, v in timings.items()}
        data["stream_ms_call"] = {k: sum(s.elapsed_time(e) for s, e in v) / len(v) for k, v in events.items()}
        print(data["cpu_ms_call"], data["stream_ms_call"])
    data["median_fps"] = statistics.median(sample["fps"] for sample in data["samples"])
    with report.open("x", encoding="utf8") as output:
        json.dump(data, output, indent=2)
    print(f"Median {data['median_fps']:.2f} fps", flush=True)


if __name__ == "__main__":
    main()
