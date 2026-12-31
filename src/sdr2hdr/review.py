from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from sdr2hdr.color import REC2020_TO_REC709, linear_to_srgb, pq_to_nits
from sdr2hdr.constants import REC2020_LUMA
from sdr2hdr.files import paths_overlap, staged_file
from sdr2hdr.io import VideoInfo, ffprobe_video, input_scale_filter


def parse_times(raw: str | None) -> list[float]:
    if not raw:
        return []
    times = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not times or any(t < 0 or not np.isfinite(t) for t in times):
        raise ValueError("Supply finite, nonnegative sample times.")
    return times


def default_sample_times(duration: float | None, count: int) -> list[float]:
    if count <= 0:
        return []
    if duration is None or duration <= 0.0:
        return [float(index) for index in range(count)]
    edge = min(duration * 0.1, 3.0)
    start = edge
    end = max(duration - edge, start)
    if count == 1:
        return [min(duration * 0.5, end)]
    return np.linspace(start, end, count).round(3).tolist()


def pq_to_relative_linear(frame: np.ndarray, peak_nits: float) -> np.ndarray:
    if not 0 < peak_nits <= 10000:
        raise ValueError("Invalid peak luminance.")
    return pq_to_nits(frame) / peak_nits


def tone_map_hdr_preview(frame_2020_pq: np.ndarray, peak_nits: float = 1000.0) -> np.ndarray:
    frame_2020_linear = pq_to_relative_linear(frame_2020_pq, peak_nits)
    return tone_map_linear_preview(frame_2020_linear)


def tone_map_linear_preview(frame_2020_linear: np.ndarray) -> np.ndarray:
    # A fixed exposure across the sequence makes pumping visible. A single
    # multiplier per pixel maintains channel ratios after gamut clipping.
    linear = np.maximum(cv2.transform(frame_2020_linear, REC2020_TO_REC709), 0.0)
    mapped = linear / (0.1 + linear.max(axis=-1, keepdims=True))
    return np.rint(linear_to_srgb(mapped) * 255).astype(np.uint8)


def _write_image(path: str | Path, image: np.ndarray) -> None:
    dest = Path(path)
    ok, data = cv2.imencode(dest.suffix, image)
    if not ok:
        raise RuntimeError(f"Failed to encode {dest}")
    with staged_file(dest) as temp:
        data.tofile(temp)


def _read_image(path: str | Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to decode {path}")
    return image


def _check_pq(info: VideoInfo) -> None:
    if info.color_transfer != "smpte2084" or info.color_primaries != "bt2020":
        raise ValueError("HDR review expects a PQ/BT.2020 source.")


def extract_frame(input_path: str, time_sec: float, output_path: str) -> None:
    info = ffprobe_video(input_path)
    frame = extract_raw_frame(input_path, time_sec, info.width, info.height, "rgb24", info=info)
    _write_image(output_path, frame[..., ::-1])


def extract_raw_frame(
    input_path: str, time_sec: float, width: int, height: int, pix_fmt: str, *, info: VideoInfo | None = None,
) -> np.ndarray:
    """Return the picture on screen at a time relative to the first video PTS."""
    if pix_fmt not in {"rgb24", "rgb48le"} or not np.isfinite(time_sec) or time_sec < 0:
        raise ValueError("Invalid review sample format or time.")
    info = info or ffprobe_video(input_path)
    # Seeking can land *after* the requested picture in transport streams.
    # Reject these late starts, try a preceding GOP, then decode from zero.
    seeks = []
    if info.seek_origin is not None and time_sec:
        seeks.append(time_sec)
        if time_sec > 12:
            seeks.append(time_sec - 12)
    seeks.append(0.0)
    for seek in seeks:
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]
        filters = []
        if seek:
            cmd += ["-copyts", "-ss", f"{info.start_offset + seek:.9f}", "-noaccurate_seek"]
            target = info.seek_origin + time_sec
            # ffprobe reports start times to the nearest microsecond.
            filters.extend([f"setpts=PTS-floor({target + 0.0000005:.9f}/TB)", "trim=end=1",
                            "select='lte(start_pts,0)'"])
        else:
            # Keep an exact boundary such as 1001/30000 s on its own
            # picture. Truncating to nanoseconds can move it one tick back.
            filters.append(f"setpts=PTS-STARTPTS-floor(({time_sec:.12f}+1e-10)/TB)")
        # Round timestamps up on a one-second grid. At zero the fps filter
        # keeps the last picture at or before the target, including VFR holds.
        filters += ["fps=1:round=up:start_time=0:eof_action=pass", input_scale_filter(info)]
        cmd += [*info.input_rate_args, "-i", str(Path(input_path).absolute()), "-map", "0:V:0", "-frames:v", "1",
                "-vf", ",".join(filters), "-fps_mode", "passthrough", "-pix_fmt", pix_fmt, "-f", "rawvideo", "-"]
        result = subprocess.run(cmd, check=True, capture_output=True, timeout=90)
        if result.stdout:
            break
    dtype = np.dtype("<u2" if pix_fmt == "rgb48le" else "u1")
    expected = width * height * 3 * dtype.itemsize
    if len(result.stdout) != expected:
        raise RuntimeError(f"Unexpected raw frame at {time_sec:g}s: got {len(result.stdout)}, expected {expected} bytes")
    return np.frombuffer(result.stdout, dtype=dtype).reshape(height, width, 3)


def save_hdr_tiff(input_path: str, time_sec: float, output_path: str, width: int, height: int) -> None:
    frame = extract_raw_frame(input_path, time_sec, width, height, "rgb48le")
    _write_image(output_path, frame[..., ::-1])


def save_hdr_preview_png(input_path: str, time_sec: float, output_path: str, width: int, height: int) -> None:
    frame = extract_raw_frame(input_path, time_sec, width, height, "rgb48le")
    preview = tone_map_hdr_preview(frame.astype(np.float32) / 65535.0)
    _write_image(output_path, preview[..., ::-1])


def save_hdr_exr(input_path: str, time_sec: float, output_path: str, width: int, height: int) -> None:
    frame = extract_raw_frame(input_path, time_sec, width, height, "rgb48le")
    _write_exr(Path(output_path), pq_to_relative_linear(frame.astype(np.float32) / 65535.0, 1000.0))


def _write_exr(path: Path, linear_rgb: np.ndarray) -> None:
    """Linear BT.2020 half-float EXR, 1.0 = 1000 cd/m²."""
    height, width = linear_rgb.shape[:2]
    planes = np.ascontiguousarray(linear_rgb.transpose(2, 0, 1)[[1, 2, 0]], dtype="<f4")
    cmd = [
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gbrpf32le",
        "-s", f"{width}x{height}", "-i", "-", "-frames:v", "1", "-c:v", "exr",
        "-compression", "zip1", "-format", "half", "-f", "image2pipe", "-",
    ]
    with staged_file(path) as temp, temp.open("wb") as handle:
        subprocess.run(cmd, input=memoryview(planes).cast("B"), stdout=handle, check=True, timeout=90)


def add_label_band(image: np.ndarray, label: str, band_color: tuple[int, int, int]) -> np.ndarray:
    height, width = image.shape[:2]
    band_height = max(36, height // 12)
    band = np.full((band_height, width, 3), band_color, dtype=np.uint8)
    cv2.putText(
        band,
        label,
        (16, band_height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([band, image])


def save_side_by_side(left_path: str, right_path: str, output_path: str, title: str) -> None:
    _write_comparison(_read_image(left_path), _read_image(right_path), output_path, title)


def _write_comparison(left: np.ndarray, right: np.ndarray, output_path: str | Path, title: str) -> None:
    if left.shape[:2] != right.shape[:2]:
        right = cv2.resize(right, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_AREA)
    left_labeled = add_label_band(left, "SDR", (48, 74, 96))
    right_labeled = add_label_band(right, "HDR Preview", (88, 92, 44))
    gap = np.full((left_labeled.shape[0], 24, 3), 18, dtype=np.uint8)
    combined = np.hstack([left_labeled, gap, right_labeled])
    title_height = max(44, combined.shape[0] // 14)
    header = np.full((title_height, combined.shape[1], 3), 12, dtype=np.uint8)
    cv2.putText(
        header,
        title,
        (16, title_height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    _write_image(output_path, np.vstack([header, combined]))


def save_contact_sheet(image_paths: list[Path], output_path: Path, columns: int = 2) -> None:
    if not image_paths:
        return
    images = []
    for path in image_paths:
        image = _read_image(path)
        scale = min(1.0, 1280 / image.shape[1])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        images.append(image)
    cell_h = max(image.shape[0] for image in images if image is not None)
    cell_w = max(image.shape[1] for image in images if image is not None)
    rows = (len(images) + columns - 1) // columns
    canvas = np.full((rows * cell_h, columns * cell_w, 3), 8, dtype=np.uint8)
    for index, image in enumerate(images):
        assert image is not None
        row = index // columns
        col = index % columns
        y = row * cell_h
        x = col * cell_w
        if image.shape[:2] != (cell_h, cell_w):
            image = cv2.resize(image, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        canvas[y : y + cell_h, x : x + cell_w] = image
    _write_image(output_path, canvas)


def _image_luma(image: np.ndarray) -> np.ndarray:
    image_f = image.astype(np.float32) / 255.0
    return 0.2126 * image_f[..., 2] + 0.7152 * image_f[..., 1] + 0.0722 * image_f[..., 0]


def compute_frame_metrics(sdr_image: np.ndarray, hdr_preview_image: np.ndarray) -> dict[str, float]:
    if sdr_image.shape[:2] != hdr_preview_image.shape[:2]:
        hdr_preview_image = cv2.resize(hdr_preview_image, sdr_image.shape[1::-1], interpolation=cv2.INTER_AREA)
    sdr_luma = _image_luma(sdr_image)
    hdr_luma = _image_luma(hdr_preview_image)
    sdr_shadow = sdr_luma < 0.18
    hdr_shadow = hdr_luma < 0.18
    sdr_sat = np.max(sdr_image.astype(np.float32), axis=2)
    hdr_sat = np.max(hdr_preview_image.astype(np.float32), axis=2)
    return {
        "sdr_highlight_clip_ratio": float(np.mean(sdr_sat > 250.0)),
        "hdr_highlight_clip_ratio": float(np.mean(hdr_sat > 250.0)),
        "sdr_shadow_detail_std": float(np.std(sdr_luma[sdr_shadow])) if np.any(sdr_shadow) else 0.0,
        "hdr_shadow_detail_std": float(np.std(hdr_luma[hdr_shadow])) if np.any(hdr_shadow) else 0.0,
        "mean_luma_gain": float(np.mean(hdr_luma - sdr_luma)),
        "mean_chroma_delta": float(
            np.mean(
                np.abs(
                    np.std(hdr_preview_image.astype(np.float32) / 255.0, axis=2)
                    - np.std(sdr_image.astype(np.float32) / 255.0, axis=2)
                )
            )
        ),
    }


def save_metrics_report(metrics: list[dict[str, float]], output_path: Path) -> None:
    summary: dict[str, object] = {
        "frames": metrics,
        "units": "Fields ending in _nits use decoded linear BT.2020. Other image metrics use SDR previews.",
    }
    if metrics:
        keys = [key for key in metrics[0] if key != "time_sec"]
        for key in keys:
            values = [frame[key] for frame in metrics]
            summary[f"{key}_mean"] = float(np.mean(values))
        if len(metrics) > 1:
            hdr_deltas = [
                abs(metrics[index]["mean_luma_gain"] - metrics[index - 1]["mean_luma_gain"])
                for index in range(1, len(metrics))
            ]
            summary["temporal_luma_delta_mean"] = float(np.mean(hdr_deltas))
    with staged_file(output_path) as path:
        path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


def build_frames_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract preview frames from a video.")
    parser.add_argument("input", help="Input video path")
    parser.add_argument("output_dir", help="Directory to write PNG frames")
    parser.add_argument("--times", help="Comma-separated seconds from the first video frame")
    parser.add_argument("--count", type=int, default=4, help="Number of evenly spaced frames when --times is omitted")
    parser.add_argument("--prefix", default="frame", help="Output file prefix")
    parser.add_argument("--hdr-preview", action="store_true", help="Apply a simple HDR-to-SDR preview tone map")
    parser.add_argument("--hdr-tiff", action="store_true", help="Write 16-bit TIFF frames for HDR sources")
    parser.add_argument("--hdr-exr", action="store_true", help="Write linear OpenEXR frames for HDR sources")
    return parser


def build_compare_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate side-by-side SDR/HDR comparison frames.")
    parser.add_argument("sdr_input", help="Original SDR video path")
    parser.add_argument("hdr_input", help="Converted HDR10 video path")
    parser.add_argument("output_dir", help="Directory to write comparison PNG files")
    parser.add_argument("--times", help="Comma-separated seconds from each video's first frame")
    parser.add_argument("--count", type=int, default=4, help="Number of evenly spaced frames when --times is omitted")
    parser.add_argument("--metrics-json", help="Optional path to write comparison metrics as JSON")
    return parser


def _check_destinations(parser: argparse.ArgumentParser, inputs: list[Path], outputs: list[Path]) -> None:
    """Check the whole extraction plan before writing even the first image."""
    seen: set[Path] = set()
    for output in outputs:
        if any(paths_overlap(source, output) for source in inputs):
            parser.error(f"Review output would replace the input: {output}")
        resolved = output.resolve()
        if resolved in seen:
            parser.error(f"Multiple review outputs target the same path: {output}")
        if output.is_symlink() or (output.exists() and not output.is_file()):
            parser.error(f"Review output must be a regular file: {output}")
        seen.add(resolved)


def frames_main(argv: list[str] | None = None) -> int:
    parser = build_frames_parser()
    args = parser.parse_args(argv)
    info = ffprobe_video(args.input)
    if sum((args.hdr_exr, args.hdr_tiff, args.hdr_preview)) > 1:
        parser.error("Select only one HDR output format.")
    if args.hdr_exr or args.hdr_tiff or args.hdr_preview:
        _check_pq(info)
    if Path(args.prefix).name != args.prefix or not args.prefix or args.count < 1:
        parser.error("Use a filename prefix without directories and a positive count.")
    times = parse_times(args.times) or default_sample_times(info.duration, args.count)
    output_dir = Path(args.output_dir)
    ext = "exr" if args.hdr_exr else "tiff" if args.hdr_tiff else "png"
    outputs = [output_dir / f"{args.prefix}_{i:02d}_{t:06.3f}s.{ext}" for i, t in enumerate(times)]
    _check_destinations(parser, [Path(args.input)], outputs)
    output_dir.mkdir(parents=True, exist_ok=True)
    for time_sec, output_path in zip(times, outputs):
        if args.hdr_exr:
            save_hdr_exr(args.input, time_sec, str(output_path), info.width, info.height)
        elif args.hdr_tiff:
            save_hdr_tiff(args.input, time_sec, str(output_path), info.width, info.height)
        elif args.hdr_preview:
            save_hdr_preview_png(args.input, time_sec, str(output_path), info.width, info.height)
        else:
            extract_frame(args.input, time_sec, str(output_path))
        print(output_path)
    return 0


def compare_main(argv: list[str] | None = None) -> int:
    parser = build_compare_parser()
    args = parser.parse_args(argv)
    sdr_info = ffprobe_video(args.sdr_input)
    hdr_info = ffprobe_video(args.hdr_input)
    _check_pq(hdr_info)
    if args.count < 1:
        parser.error("Sample count must be positive.")
    if args.times:
        times = parse_times(args.times)
    else:
        duration_candidates = [value for value in [sdr_info.duration, hdr_info.duration] if value is not None]
        compare_duration = min(duration_candidates) if duration_candidates else None
        times = default_sample_times(compare_duration, args.count)
    output_dir = Path(args.output_dir)
    comparison_paths = [output_dir / f"compare_{i:02d}_{t:06.3f}s.png" for i, t in enumerate(times)]
    exr_paths = [output_dir / f"hdr_{i:02d}_{t:06.3f}s.exr" for i, t in enumerate(times)]
    sheet_path = output_dir / "contact_sheet.png"
    outputs = [*comparison_paths, *exr_paths, sheet_path]
    if args.metrics_json:
        outputs.append(Path(args.metrics_json))
    _check_destinations(parser, [Path(args.sdr_input), Path(args.hdr_input)], outputs)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, float]] = []
    for time_sec, comparison_path, hdr_exr_path in zip(times, comparison_paths, exr_paths):
        sdr = extract_raw_frame(args.sdr_input, time_sec, sdr_info.width, sdr_info.height,
                                "rgb24", info=sdr_info)[..., ::-1]
        hdr = extract_raw_frame(args.hdr_input, time_sec, hdr_info.width, hdr_info.height,
                                "rgb48le", info=hdr_info)
        nits = pq_to_nits(hdr.astype(np.float32) / 65535)
        linear = nits / 1000.0
        preview = tone_map_linear_preview(linear)[..., ::-1]
        _write_exr(hdr_exr_path, linear)
        _write_comparison(sdr, preview, comparison_path, f"t={time_sec:.3f}s")
        if args.metrics_json:
            row = compute_frame_metrics(sdr, preview)
            luma = nits @ np.asarray(REC2020_LUMA, np.float32)
            row.update(time_sec=time_sec, hdr_max_rgb_nits=float(nits.max()),
                       hdr_average_max_rgb_nits=float(nits.max(axis=-1).mean()),
                       hdr_mean_luminance_nits=float(luma.mean()),
                       hdr_p99_luminance_nits=float(np.percentile(luma, 99)))
            metrics_rows.append(row)
        print(comparison_path)
        print(hdr_exr_path)
    save_contact_sheet(comparison_paths, sheet_path)
    print(sheet_path)
    if args.metrics_json:
        save_metrics_report(metrics_rows, Path(args.metrics_json))
        print(Path(args.metrics_json))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review helpers for sdr2hdr outputs.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    frames_parser = subparsers.add_parser("frames", help="Extract preview frames")
    for action in build_frames_parser()._actions[1:]:
        frames_parser._add_action(action)
    compare_parser = subparsers.add_parser("compare", help="Generate side-by-side comparisons")
    for action in build_compare_parser()._actions[1:]:
        compare_parser._add_action(action)

    args = parser.parse_args(argv)
    if args.command == "frames":
        forwarded = []
        if args.times:
            forwarded.extend(["--times", args.times])
        forwarded.extend([args.input, args.output_dir, "--count", str(args.count), "--prefix", args.prefix])
        if args.hdr_preview:
            forwarded.append("--hdr-preview")
        if args.hdr_tiff:
            forwarded.append("--hdr-tiff")
        if args.hdr_exr:
            forwarded.append("--hdr-exr")
        return frames_main(forwarded)

    forwarded = [args.sdr_input, args.hdr_input, args.output_dir, "--count", str(args.count)]
    if args.times:
        forwarded.extend(["--times", args.times])
    if args.metrics_json:
        forwarded.extend(["--metrics-json", args.metrics_json])
    return compare_main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
