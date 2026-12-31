from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from sdr2hdr.color import linear_to_pq

ENCODERS = ("libx265", "hevc_nvenc", "hevc_qsv", "hevc_videotoolbox")
NVENC_MODES = ("balanced", "final")
MOV_CONTAINERS = {".mp4", ".m4v", ".mov"}
OUTPUT_CONTAINERS = MOV_CONTAINERS | {".mkv", ".ts", ".m2ts"}
# Only the CLI should receive the terminal's first Ctrl+C. The conversion
# then closes the encoder cleanly and can still mux a playable partial file.
MEDIA_PROCESS_OPTIONS = (
    {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
)
# FFmpeg's scale filter uses a different spelling for some ffprobe matrix tags.
_MATRIX = {"bt709": "bt709", "bt2020nc": "bt2020", "bt470bg": "bt601",
           "smpte170m": "bt601", "smpte240m": "smpte240m", "fcc": "fcc"}


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int | None
    pix_fmt: str | None
    duration: float | None
    field_order: str | None
    rate: Fraction | None = None
    sar: Fraction = Fraction(1)
    start_offset: float = 0.0
    color_space: str | None = None
    color_primaries: str | None = None
    color_transfer: str | None = None
    color_range: str | None = None
    audio_codecs: tuple[str, ...] = ()
    rotation: int = 0
    chroma_location: str | None = None
    audio_input_offset: float = 0.0
    seek_origin: float | None = None
    force_input_rate: bool = False
    raw_timing: bool = False

    @property
    def frame_rate(self) -> Fraction:
        return self.rate or Fraction(str(self.fps)).limit_denominator(1_000_000)

    @property
    def input_rate_args(self) -> list[str]:
        # For elementary streams with a known cadence we already decoded
        # the header. Re-probing can override changing per-picture SAR with
        # the first value before showinfo sees the frames.
        args = ["-nofind_stream_info"] if self.raw_timing else []
        if self.force_input_rate:
            args += ["-r", str(self.frame_rate)]
        return args

    @property
    def high_depth(self) -> bool:
        return bool(re.search(r"(?:9|10|12|14|16|48|64)(?:le|be)$|f32", self.pix_fmt or ""))

    @property
    def rgb(self) -> bool:
        return self.color_space == "gbr" or "rgb" in (self.pix_fmt or "") or "bgr" in (self.pix_fmt or "") or (
            self.pix_fmt or ""
        ).startswith("gbr")


def _probe(path: str, *options: str) -> dict:
    cmd = ["ffprobe", "-v", "error", *options, "-of", "json", "-i", str(Path(path).absolute())]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=60, **MEDIA_PROCESS_OPTIONS)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffprobe timed out: {path}") from exc
    if result.returncode:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr.decode('utf-8', 'replace').strip()}")
    return json.loads(result.stdout.decode("utf-8", "replace"))


def _fraction(value: str | None) -> Fraction | None:
    try:
        result = Fraction(str(value).replace(":", "/"))
        return result if result > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _number(value: object) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _audio_input(data: dict) -> tuple[tuple[str, ...], float]:
    audio = [s for s in data.get("streams", ()) if s.get("codec_type") == "audio"]
    codecs = tuple(s.get("codec_name", "unknown") for s in audio)
    fmt = data.get("format", {})
    origin = _number(fmt.get("start_time"))
    # When only audio is mapped from MPEG-TS, FFmpeg moves the input
    # origin to the first selected stream (correct_input_start_times).
    # Restore the shared delay once, keeping inter-track offsets intact.
    if origin is not None and fmt.get("format_name") == "mpegts":
        starts = (_number(s.get("start_time")) for s in audio)
        first = min((t for t in starts if t is not None), default=origin)
        return codecs, max(0.0, first - origin)
    return codecs, 0.0


def ffprobe_audio_input(path: str) -> tuple[tuple[str, ...], float]:
    data = _probe(path, "-select_streams", "a", "-show_entries",
                  "stream=codec_type,codec_name,start_time:format=format_name,start_time")
    return _audio_input(data)


def ffprobe_audio_codecs(path: str) -> tuple[str, ...]:
    return ffprobe_audio_input(path)[0]


def ffprobe_first_audio_codec(path: str) -> str | None:
    return next(iter(ffprobe_audio_codecs(path)), None)


_STANDARD_RATES = tuple(Fraction(i) for i in (24, 25, 30, 48, 50, 60, 100, 120)) + tuple(
    Fraction(i * 1000, 1001) for i in (24, 30, 48, 60, 120)
)


def _check_estimated_rate(path: str, rate: Fraction) -> Fraction:
    """Check an imprecise container estimate against actual presentation times.

    Some Matroska muxers write e.g. 19203/800 for a 24 fps VP9 stream whose
    source PTS were rounded to milliseconds. A blind fps filter duplicates a
    frame every ~267 seconds. Keep genuine custom rates and VFR estimates.
    """
    candidate = min(_STANDARD_RATES, key=lambda r: abs(r - rate))
    if rate == candidate or abs(float(rate / candidate) - 1) > 0.0004:
        return rate
    sample = _probe(path, "-select_streams", "V:0", "-read_intervals", "%+#2048",
                    "-show_entries", "packet=pts_time")
    pts = sorted(t for p in sample.get("packets", []) if (t := _number(p.get("pts_time"))) is not None)
    # The last GOP can still have outstanding reordered frames.
    if len(pts) < 64:
        return rate
    pts = pts[:-16]

    def spread(fps: Fraction) -> float:
        delta = [t - i / float(fps) for i, t in enumerate(pts)]
        return max(delta) - min(delta)

    # Require strong evidence of drift in the estimate. Do not guess on
    # short or irregular clips, or snap e.g. a real 23.976 stream to 24.
    if spread(candidate) <= 0.0015 and spread(rate) > 0.002:
        return candidate
    return rate


def _elementary_timing(
    path: str, time_base: Fraction, nominal: Fraction | None,
) -> tuple[Fraction | None, bool]:
    """Return the raw picture rate and whether the decoder's durations disagree."""
    # The demuxer can report a default average of 25 fps. H.264's nominal
    # rate can count fields instead of frames. Check the displayed pictures.
    sample = _probe(path, "-select_streams", "V:0", "-read_intervals", "%+#32",
                    "-show_entries", "frame=best_effort_timestamp,duration,pkt_duration,sample_aspect_ratio")
    frames = sample.get("frames", [])
    # Some FFmpeg versions always expose a fixed SAR to the filter graph.
    ratios = {_fraction(f.get("sample_aspect_ratio")) for f in frames}
    if len(ratios - {None}) > 1:
        raise ValueError("Video sample aspect ratio changed. Split the video at the change.")
    durations = {f.get("duration", f.get("pkt_duration")) for f in frames}
    # A bounded probe can flush an I/P picture while the B pictures
    # preceding it are still outside the sample. Leave reordering room.
    pts = [f.get("best_effort_timestamp") for f in frames[:16]]
    if len(pts) == 1 and isinstance(pts[0], int) and durations <= {None, 0}:
        # There is no cadence to infer. Give the lone picture one period
        # at the demuxer's fallback rate, or FFmpeg 7.1 can drop it at EOF.
        return None, True
    if len(pts) > 1 and all(isinstance(t, int) for t in pts):
        steps = {b - a for a, b in zip(pts, pts[1:])}
    else:
        steps = durations
    if (not steps or not all(isinstance(t, int) and t > 0 for t in steps)
            or max(steps) - min(steps) > 1):
        return None, False
    # For e.g. 27 fps, one picture alternates between 44444 and 44445
    # ticks. Accept a nominal frame or field rate only within rounding.
    if nominal:
        for rate in (nominal, nominal / 2):
            period = 1 / (rate * time_base)
            if all(abs(t - period) <= 1 for t in steps):
                return rate, durations != {period}
    if len(steps) != 1:
        return None, False
    return 1 / (next(iter(steps)) * time_base), durations != steps


def ffprobe_video(path: str) -> VideoInfo:
    data = _probe(
        path, "-show_entries",
        "stream=codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,pix_fmt,"
        "duration,field_order,start_time,time_base,sample_aspect_ratio,color_range,color_space,color_transfer,"
        "color_primaries,chroma_location:stream_disposition=attached_pic,timed_thumbnails,still_image:"
        "stream_side_data=rotation:stream_tags=DURATION:format=format_name,start_time,duration",
    )
    streams = data.get("streams", [])
    # Match -map 0:V:0, even when a large album cover precedes the actual video.
    video = next((s for s in streams if s.get("codec_type") == "video" and not any(
        s.get("disposition", {}).get(flag) for flag in ("attached_pic", "timed_thumbnails")
    )), None)
    if not video:
        raise ValueError(f"No video stream found in {path}")
    fmt = data.get("format", {})
    width, height = int(video.get("width", 0)), int(video.get("height", 0))
    if min(width, height) < 1:
        raise ValueError(f"Invalid video dimensions: {width}x{height}")
    sar = _fraction(video.get("sample_aspect_ratio")) or Fraction(1)
    rotation = next((float(s["rotation"]) for s in video.get("side_data_list", ()) if "rotation" in s), 0)
    if not math.isfinite(rotation) or rotation % 90 != 0:
        raise ValueError(f"Unsupported display rotation: {rotation} degrees")
    if rotation % 180:
        width, height, sar = height, width, 1 / sar
    frames = int(video["nb_frames"]) if str(video.get("nb_frames", "")).isdigit() else None
    duration = _number(video.get("duration"))
    rate = _fraction(video.get("avg_frame_rate"))
    force_input_rate = False
    measured = None
    time_base = _fraction(video.get("time_base"))
    if time_base and fmt.get("format_name") in {"h264", "hevc", "mpegvideo", "m4v"}:
        # Regenerate timestamps when the decoder steps by rounded or
        # missing durations (e.g. MPEG-4 Part 2 advancing 50, not 50050,
        # ticks per frame). Never override timestamps in a container.
        measured, force_input_rate = _elementary_timing(path, time_base, _fraction(video.get("r_frame_rate")))
        rate = measured or rate
    if not rate and frames and duration and duration > 0:
        rate = (frames / Fraction(str(duration))).limit_denominator(1_000_000)
    rate = rate or _fraction(video.get("r_frame_rate"))
    if not rate or rate > 1000 or max(rate.numerator, rate.denominator) > 2**31 - 1:
        raise ValueError(f"No usable video frame rate in {path}")
    if not frames and not duration:
        rate = _check_estimated_rate(path, rate)
    start = _number(video.get("start_time"))
    origin = _number(fmt.get("start_time"))
    audio_codecs, audio_input_offset = _audio_input(data)
    matroska = "matroska" in fmt.get("format_name", "")
    if (audio_codecs and origin is not None and not frames
            and (start is None or (start == origin and duration is not None and matroska))):
        # On short Matroska streams ffprobe may substitute the container
        # start and duration for the video track's unknown values. Use the
        # same first displayed picture as setpts=PTS-STARTPTS, even with
        # reordered packets. Keep the stream estimate if no frame has a PTS.
        sample = _probe(path, "-select_streams", "V:0", "-read_intervals", "%+#32",
                        "-show_entries", "frame=best_effort_timestamp_time")
        if sample.get("frames"):
            first = _number(sample["frames"][0].get("best_effort_timestamp_time"))
            if first is not None:
                start = first
    offset = max(0.0, start - origin) if start is not None and origin is not None else 0.0
    container_duration = _number(fmt.get("duration"))
    if matroska and (not duration or duration == container_duration):
        # FFmpeg's Matroska DURATION tag records the end timestamp. Audio
        # can continue well past the last picture, even for one-frame clips.
        tag = video.get("tags", {}).get("DURATION", "")
        match = re.fullmatch(r"([0-9]{1,6}):([0-5][0-9]):([0-5][0-9](?:\.[0-9]+)?)", tag)
        if match:
            end = int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])
            length = end - (start or 0.0)
            if 0 < length and (not container_duration or length <= container_duration + 0.001):
                duration = length
    if frames and 1 < frames <= 512 and rate != _fraction(video.get("r_frame_rate")):
        # Short VFR files with reordered pictures can report a decode
        # duration extending beyond the last displayed frame. Only replace
        # the estimate when the bounded probe covers the complete track.
        packets = _probe(path, "-select_streams", "V:0", "-read_intervals", "%+#513",
                         "-show_entries", "packet=pts_time,duration_time").get("packets", [])
        spans = [(_number(p.get("pts_time")), _number(p.get("duration_time"))) for p in packets]
        if len(spans) == frames and all(pts is not None for pts, _ in spans):
            last, length = max(spans, key=lambda span: span[0])
            if length and length > 0:
                duration = last + length - min(pts for pts, _ in spans)
    if not duration and container_duration and container_duration > offset:
        duration = container_duration - offset
    # Raw MPEG-4 Part 2 has no seek index. Input-side -ss can return a
    # later GOP with reset timestamps, indistinguishable from an early frame.
    seek_origin = None if fmt.get("format_name") == "m4v" else start
    return VideoInfo(
        width, height, float(rate), frames, video.get("pix_fmt"), duration,
        video.get("field_order"), rate=rate, sar=sar,
        start_offset=offset, seek_origin=seek_origin, force_input_rate=force_input_rate, raw_timing=measured is not None,
        color_space=video.get("color_space"), color_primaries=video.get("color_primaries"),
        color_transfer=video.get("color_transfer"), color_range=video.get("color_range"),
        audio_codecs=audio_codecs, audio_input_offset=audio_input_offset,
        rotation=int(rotation), chroma_location=video.get("chroma_location"),
    )


def is_interlaced_video(info: VideoInfo) -> bool:
    return (info.field_order or "").lower() in {"tt", "bb", "tb", "bt"}


def yuv_matrix(info: VideoInfo) -> str:
    if info.color_space not in {None, "unknown", "unspecified"}:
        if info.color_space not in _MATRIX:
            raise ValueError(f"Unsupported YCbCr matrix: {info.color_space}")
        return _MATRIX[info.color_space]
    if info.color_primaries == "bt2020":
        return "bt2020"
    matrix = _MATRIX.get(info.color_primaries or "")
    return matrix or ("bt709" if max(info.width, info.height) >= 1280 or min(info.width, info.height) > 576 else "bt601")


def input_scale_filter(info: VideoInfo) -> str:
    """Expand Y'CbCr to full-range nonlinear RGB before the selected EOTF."""
    limited = info.color_range in {"tv", "limited"}
    gray = re.fullmatch(r"gray((?:9|10|12|14|16)(?:le|be))?", info.pix_fmt or "")
    prefix = "setparams=range=full,"
    if gray:
        # swscale can pass studio-range gray through unchanged and shift
        # 10/12-bit values rather than map full white to 65535. Replicate
        # plane zero at the native depth, then use the RGB path exactly once.
        prefix += f"mergeplanes=format=gbrp{gray[1] or ''},"
        if not limited:
            return prefix + ("format=bgr48le" if info.high_depth else "format=bgr24")
    if (info.rgb or gray) and limited:
        # RGB -> RGB swscale can pass TV codes through unchanged, even
        # with explicit range options. Expand all three channels once.
        if not info.high_depth:
            expr = "(val-16)*255/219+0.5"
            return prefix + "format=bgr24,lutrgb=" + ":".join(f"{c}='{expr}'" for c in "rgb")
        match = re.search(r"(9|10|12|14)(?:le|be)$", info.pix_fmt or "")
        depth = int(match[1]) if match else 16
        step = (1 << (depth - 8)) / ((1 << depth) - 1)
        levels = ":".join(f"{c}imin={16 * step}:{c}imax={235 * step}" for c in "rgb")
        return f"{prefix}format=bgr48le,colorlevels={levels}"
    full = info.color_range in {"pc", "full"} or (info.pix_fmt or "").startswith("yuvj")
    in_range = "pc" if full or (info.rgb and not limited) else "tv"
    options = [f"in_range={in_range}", "out_range=pc", "flags=bicubic+accurate_rnd+full_chroma_int"]
    if not info.rgb:
        matrix = yuv_matrix(info)
        if info.high_depth and (info.pix_fmt or "").startswith("yuv") and has_zscale():
            z_matrix = {"bt709": "709", "bt601": "170m", "bt2020": "2020_ncl",
                        "smpte240m": "240m", "fcc": "fcc"}[matrix]
            z_range = "full" if in_range == "pc" else "limited"
            return (f"zscale=matrixin={z_matrix}:matrix=gbr:rangein={z_range}:range=full:"
                    "filter=bicubic,format=gbrp16le")
        options.append(f"in_color_matrix={matrix}")
    return "scale=" + ":".join(options)


_GRAPH_KEY = "sdr2hdr.filtergraph"
_GRAPH_MARKER = f"{_GRAPH_KEY}=initialized".encode("ascii")
_TIMELINE_ERROR = b"non monotonically increasing dts"
_FRAME_PROPERTIES = re.compile(rb"\b(fmt|cl|sar|s|color_range|color_space|color_primaries|color_trc):(\S+)")
_LOG_ERROR = re.compile(rb"(?:\[[^\]\r\n]+ @ [^\]\s]+\] )*\[(?:error|fatal|panic)\]")


def check_decoder_format(process: subprocess.Popen[bytes]) -> None:
    if getattr(process, "_format_changed", False):
        raise RuntimeError(
            "Video format changed or the decoder timeline restarted. Split the video at the change "
            "or normalize its resolution, pixel format and colour tags before conversion."
        )


def open_decoder(
    path: str, info: VideoInfo, *, max_frames: int | None = None, sample_every: int | None = None,
    planar: bool = False,
) -> subprocess.Popen[bytes]:
    filters = []
    available = _ffmpeg_filters()
    log_frames = b" showinfo " in available
    # Primaries and transfer characteristics can change without a graph
    # restart. Observe decoded frames before deinterlacing or sampling.
    if log_frames:
        filters.append("showinfo@sdr2hdr=checksum=0")
    # Reinitializing the filter graph resets STARTPTS, fps and the frame
    # counter used for training samples. FFmpeg can lose buffered pictures
    # and still exit successfully. Emit one marker per graph, before fps.
    if b" metadata " in available:
        filters += [
            f"metadata=mode=add:key={_GRAPH_KEY}:value=initialized:enable='eq(n,0)'",
            rf"metadata=mode=print:key={_GRAPH_KEY}:file='pipe\:2':direct=1:enable='eq(n,0)'",
        ]
    if is_interlaced_video(info):
        filters.append("bwdif=mode=send_frame:parity=auto:deint=all")
    # Make a single CFR decision using input timestamps. Restore the original
    # video delay relative to the audio at mux time, without padding frame 0.
    if sample_every is None:
        filters += ["setpts=PTS-STARTPTS", f"fps=fps={info.frame_rate}:start_time=0:round=near"]
    else:
        if sample_every <= 0:
            raise ValueError("Sampling interval must be positive.")
        # Dataset creation samples original decoded frames, without CFR repeats.
        filters.append(f"select='not(mod(n,{sample_every}))'")
    if planar:
        pixel_format = info.pix_fmt
    else:
        filters.append(input_scale_filter(info))
        pixel_format = "bgr48le" if info.high_depth else "bgr24"
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-v", "level+info" if log_frames else "error",
        "-xerror", *info.input_rate_args, "-i", str(Path(path).absolute()),
        "-map", "0:V:0", "-vf", ",".join(filters), "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", pixel_format,
    ]
    if max_frames is not None:
        cmd += ["-frames:v", str(max_frames)]
    # Keep the log prefixes machine-readable even when terminal colours
    # are forced in the parent environment.
    process = subprocess.Popen(
        cmd + ["pipe:1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "AV_LOG_FORCE_NOCOLOR": "1"}, **MEDIA_PROCESS_OPTIONS,
    )
    process._watch_decoder = True  # type: ignore[attr-defined]
    process._log_frames = log_frames  # type: ignore[attr-defined]
    return process


def build_audio_output_args(output_path: str, source_path: str, codecs: tuple[str, ...] | None = None) -> list[str]:
    if codecs is None:
        codecs = ffprobe_audio_codecs(source_path)
    if not codecs:
        return []
    suffix = Path(output_path).suffix.lower()
    if suffix in MOV_CONTAINERS:
        safe = {"aac", "mp3", "ac3", "eac3", "alac"}
        if suffix == ".mov":
            safe.update(codec for codec in codecs if codec.startswith("pcm_"))
    elif suffix in {".ts", ".m2ts"}:
        safe = {"aac", "mp2", "mp3", "ac3", "eac3", "dts"}
    else:
        return ["-c:a", "copy"]
    unsafe = [i for i, codec in enumerate(codecs) if codec not in safe]
    if len(unsafe) == len(codecs):
        return ["-c:a", "aac", "-b:a", "192k"]
    args = ["-c:a", "copy"]
    for i in unsafe:
        args += [f"-c:a:{i}", "aac", f"-b:a:{i}", "192k"]
    return args


@lru_cache(maxsize=1)
def _ffmpeg_filters() -> bytes:
    result = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, timeout=15,
                            **MEDIA_PROCESS_OPTIONS)
    return result.stdout


def has_zscale() -> bool:
    return b" zscale " in _ffmpeg_filters()


def supports_maxrgb_filter() -> bool:
    return has_zscale() and all(tag in _ffmpeg_filters() for tag in (b" extractplanes ", b" blend "))


def open_maxrgb_decoder(path: Path, info: VideoInfo) -> subprocess.Popen[bytes]:
    """Extract one 16-bit plane from the HEVC intermediate without changing presentation times."""
    # For opaque 16-bit planes 'lighten' selects max(a, b) exactly. PQ is
    # monotone, so we can transfer just one channel and decode to nits later.
    graph = (
        f"[0:V:0]{input_scale_filter(info)},extractplanes=r+g+b[r][g][b];"
        "[r][g]blend=all_mode=lighten[rg];[rg][b]blend=all_mode=lighten[maximum]"
    )
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path.absolute()),
        "-filter_complex", graph, "-map", "[maximum]", "-fps_mode", "passthrough",
        "-pix_fmt", "gray16le", "-f", "rawvideo", "pipe:1",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **MEDIA_PROCESS_OPTIONS)


def build_hdr_scale_filter(
    source_width: int,
    source_height: int,
    output_width: int | None = None,
    output_height: int | None = None,
    scaler: str = "lanczos",
    include_color_matrix: bool = True,
) -> str | None:
    options = []
    if output_width and output_height and (source_width, source_height) != (output_width, output_height):
        options += [str(output_width), str(output_height), f"flags={scaler}+accurate_rnd+full_chroma_inp"]
    if include_color_matrix:
        # Raw RGB is always full range. The HEVC stream and VUI use limited
        # range BT.2020 non-constant luminance, including unscaled libx265.
        options += ["in_range=pc", "out_range=tv", "out_color_matrix=bt2020"]
    return "scale=" + ":".join(options) if options else None


def _linear_downscale(width: int, height: int, scaler: str, peak_nits: float) -> list[str]:
    """Integrate light, not PQ codes, when reducing the picture size."""
    rgb = "matrixin=gbr:matrix=gbr:primariesin=2020:primaries=2020:rangein=full:range=full:npl=10000"
    filters = [
        f"zscale={rgb}:transferin=smpte2084:transfer=linear", "format=gbrpf32le",
        f"zscale=w={width}:h={height}:filter={scaler}", "format=gbrpf32le",
        f"zscale={rgb}:transferin=linear:transfer=smpte2084", "format=gbrp16le",
    ]
    # Negative lobes of the filter can overshoot at high-contrast edges.
    # Limit RGB before conversion to non-constant luminance Y'CbCr.
    if scaler != "bilinear" and b" limiter " in _ffmpeg_filters():
        ceiling = round(float(linear_to_pq(np.array(1.0), peak_nits)) * 65535)
        filters.append(f"limiter=min=0:max={ceiling}:planes=7")
    return filters


def open_encoder(
    output_path: str,
    source_path: str,
    info: VideoInfo,
    peak_nits: float,
    encoder: str = "hevc_videotoolbox",
    x265_preset: str = "medium",
    x265_crf: int = 16,
    output_width: int | None = None,
    output_height: int | None = None,
    scaler: str = "lanczos",
    *,
    input_yuv420: bool = False,
    nvenc_mode: str = "balanced",
) -> subprocess.Popen[bytes]:
    """Encode a video-only intermediate. Audio and measured SEI are muxed after EOF."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    width, height = output_width or info.width, output_height or info.height
    sar = (info.sar * Fraction(info.width * height, info.height * width)).limit_denominator(65535)
    filters = []
    if input_yuv420:
        if (width, height) != (info.width, info.height):
            raise ValueError("Resize RGB before chroma subsampling")
    elif has_zscale():
        # zimg avoids a multi-code luma bias seen converting RGB48 with some
        # libswscale versions. Keep RGB precision until the final resize.
        filters.append("format=gbrp16le")
        if width < info.width or height < info.height:
            filters.extend(_linear_downscale(width, height, scaler, peak_nits))
        filters.extend([f"zscale=w={width}:h={height}:filter={scaler}:"
                        "matrix=2020_ncl:rangein=full:range=limited:chromal=left", "format=yuv420p10le"])
    else:
        filters.append(build_hdr_scale_filter(info.width, info.height, width, height, scaler))
    filters.append(f"setsar={sar.numerator}/{sar.denominator}:max=65535")
    pix_fmt = "yuv420p10le" if encoder == "libx265" else "p010le"
    # Tag raw YUV on both sides. With only output tags, FFmpeg can silently
    # re-matrix already converted BT.2020 samples as if they were BT.601.
    tags = ["-color_range", "tv", "-color_primaries", "bt2020", "-color_trc", "smpte2084",
            "-colorspace", "bt2020nc", "-chroma_sample_location", "left"]
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-xerror", "-f", "rawvideo",
        "-pix_fmt", "yuv420p10le" if input_yuv420 else "rgb48le", "-s", f"{info.width}x{info.height}",
        "-framerate", str(info.frame_rate), *(tags if input_yuv420 else []), "-i", "pipe:0", "-map", "0:v:0",
        "-vf", ",".join(filters),
        "-pix_fmt", pix_fmt, "-c:v", encoder, "-profile:v", "main10",
        *tags,
        "-tag:v", "hvc1", "-bsf:v",
        "hevc_metadata=video_full_range_flag=0:colour_primaries=9:transfer_characteristics=16:"
        "matrix_coefficients=9:chroma_sample_loc_type=0",
    ]
    if encoder == "libx265":
        params = "hdr10-opt=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:cll=0"
        cmd += ["-preset", x265_preset, "-crf", str(x265_crf), "-x265-params", params]
    elif encoder == "hevc_nvenc":
        if nvenc_mode not in NVENC_MODES:
            raise ValueError(f"Unknown NVENC mode: {nvenc_mode}")
        cmd += ["-preset", "p5", "-tune", "hq", "-rc", "vbr", "-b:v", "0"]
        if nvenc_mode == "final":
            # A low implicit rate ceiling can dominate CQ in complex UHD
            # scenes. High tier needs a compatible player and more storage.
            cmd += ["-cq", "14", "-tier", "high", "-maxrate", "90M"]
        else:
            cmd += ["-cq", "18"]
            # The implicit NVENC limit can bind well before CQ 18 in UHD.
            # Use the Main tier Level 5 budget only above the 4.1 picture
            # limit and within the Level 5 picture and sample-rate bounds.
            # Leave level selection and the actual bitrate to the encoder.
            pixels = width * height
            if 2_228_224 < pixels <= 8_912_896 and pixels * info.frame_rate <= 267_386_880:
                cmd += ["-maxrate", "25M"]
    elif encoder == "hevc_qsv":
        cmd += ["-preset", "slow", "-global_quality", "18"]
    elif encoder == "hevc_videotoolbox":
        cmd += ["-allow_sw", "1", "-prio_speed", "true"]
    else:
        raise ValueError(f"Unknown encoder: {encoder}")
    return subprocess.Popen(cmd + [output_path], stdin=subprocess.PIPE, stderr=subprocess.PIPE, **MEDIA_PROCESS_OPTIONS)


def read_frame(
    process: subprocess.Popen[bytes], width: int, height: int, high_depth: bool = False, *, planar: bool = False,
) -> np.ndarray | None:
    shape = (height * 3 // 2, width) if planar else (height, width, 3)
    frame = np.empty(shape, dtype="<u2" if high_depth else np.uint8)
    return frame if read_frame_into(process, frame) else None


def read_frame_into(process: subprocess.Popen[bytes], frame: np.ndarray) -> bool:
    """Fill a caller-owned frame, distinguishing clean EOF from a short read."""
    if getattr(process, "_log_frames", False):
        # Direct read_frame users also need to drain the per-frame log.
        start_stderr_drain(process)
    check_decoder_format(process)
    assert process.stdout is not None
    view = memoryview(frame).cast("B")
    received = 0
    while received < len(view):
        count = process.stdout.readinto(view[received:])
        if not count:
            if not received:
                return False
            raise RuntimeError(f"Truncated raw frame: {received} of {len(view)} bytes")
        received += count
    return True


def start_stderr_drain(process: subprocess.Popen[bytes]) -> None:
    """Drain continuously while retaining just the last 64 KiB of diagnostics."""
    stream = process.stderr
    if stream is None or getattr(process, "_stderr_drain_thread", None) is not None:
        return
    chunks: deque[bytes] = deque(maxlen=16)

    def _drain() -> None:
        watch = getattr(process, "_watch_decoder", False)
        log_frames = getattr(process, "_log_frames", False)
        read = getattr(stream, "read1", stream.read) if watch else stream.read
        if log_frames:
            read = stream.readline
        properties: dict[bytes, bytes] = {}
        tail = b""
        graphs = 0
        continuation = False
        try:
            while chunk := read(4096):
                if log_frames:
                    # A title or filename can contain the marker or a log
                    # prefix. Only recognize them at the start of a real
                    # line, including when readline splits long metadata.
                    at_start = not continuation
                    continuation = not chunk.endswith(b"\n")
                    if not at_start:
                        continue
                    if chunk.startswith(b"[showinfo@sdr2hdr ") and (b" color_range:" in chunk or b" fmt:" in chunk):
                        for key, value in _FRAME_PROPERTIES.findall(chunk):
                            if properties.setdefault(key, value) != value:
                                process._format_changed = True  # type: ignore[attr-defined]
                        continue
                    if chunk.rstrip(b"\r\n") == _GRAPH_MARKER:
                        graphs += 1
                    elif _LOG_ERROR.match(chunk):
                        chunks.append(chunk)
                    else:
                        continue
                    block = chunk
                else:
                    chunks.append(chunk)
                    if not watch:
                        continue
                    # With no per-frame logs we read raw blocks. Markers or
                    # DTS errors may straddle reads or fall out of the log.
                    block = tail + chunk
                    graphs += block.count(_GRAPH_MARKER) - tail.count(_GRAPH_MARKER)
                    tail = block[1 - max(len(_GRAPH_MARKER), len(_TIMELINE_ERROR)):]
                if graphs > 1 or _TIMELINE_ERROR in block:
                    process._format_changed = True  # type: ignore[attr-defined]
        except (OSError, ValueError):
            pass

    thread = threading.Thread(target=_drain, daemon=True, name="sdr2hdr-stderr")
    process._stderr_drain_chunks = chunks  # type: ignore[attr-defined]
    process._stderr_drain_thread = thread  # type: ignore[attr-defined]
    thread.start()


def abort_process(process: subprocess.Popen[bytes]) -> None:
    """Kill before closing buffered pipes so that blocked reads/writes can return."""
    if process.poll() is None:
        try:
            process.terminate()
            process.wait(timeout=3)
        except (subprocess.TimeoutExpired, OSError):
            process.kill()
            process.wait(timeout=5)
    # Consume any pending format change before a cancellation can publish
    # a partial file. The child is gone, so its stderr can drain to EOF.
    thread = getattr(process, "_stderr_drain_thread", None)
    if thread is not None:
        thread.join(timeout=2)
    for handle in (process.stdout, process.stdin, process.stderr):
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass


def finalize_process(process: subprocess.Popen[bytes], name: str, allow_broken_pipe: bool = False) -> None:
    start_stderr_drain(process)
    broken = False
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            broken = True
    if process.stdout is not None:
        process.stdout.close()
    try:
        code = process.wait(timeout=120)
    except subprocess.TimeoutExpired as exc:
        abort_process(process)
        raise RuntimeError(f"{name} timed out while finishing") from exc
    thread = getattr(process, "_stderr_drain_thread", None)
    if thread is not None:
        thread.join(timeout=5)
    if process.stderr is not None:
        process.stderr.close()
    check_decoder_format(process)
    stderr = b"".join(getattr(process, "_stderr_drain_chunks", ())).decode("utf-8", "replace").strip()
    if allow_broken_pipe and "broken pipe" in stderr.lower():
        return
    if code or broken:
        raise RuntimeError(f"{name} failed with code {code}: {stderr or 'pipe closed prematurely'}")


def quote_command(args: list[str]) -> str:
    return " ".join(shlex.quote(arg) for arg in args)


def has_expected_hdr_metadata(
    path: str, *, max_cll: tuple[int, int] | None = None, peak_nits: float | None = None
) -> bool:
    if not Path(path).is_file():
        return False
    payload = _probe(
        path, "-select_streams", "V:0", "-read_intervals", "%+#1", "-show_entries",
        "stream=codec_name,profile,pix_fmt,color_space,color_transfer,color_primaries,color_range,"
        "chroma_location,codec_tag_string:frame_side_data=side_data_type,max_content,max_average,"
        "max_luminance,min_luminance,red_x,red_y,green_x,green_y,blue_x,blue_y,white_point_x,white_point_y",
    )
    stream = next(iter(payload.get("streams", [])), {})
    if not all(stream.get(key) == value for key, value in {
        "codec_name": "hevc", "profile": "Main 10", "pix_fmt": "yuv420p10le", "color_range": "tv",
        "color_space": "bt2020nc", "color_transfer": "smpte2084", "color_primaries": "bt2020",
        "chroma_location": "left",
    }.items()):
        return False
    if Path(path).suffix.lower() in MOV_CONTAINERS and stream.get("codec_tag_string") != "hvc1":
        return False
    side = {s.get("side_data_type"): s for frame in payload.get("frames", ()) for s in frame.get("side_data_list", ())}
    if max_cll is not None:
        cll = side.get("Content light level metadata", {})
        if (cll.get("max_content"), cll.get("max_average")) != max_cll:
            return False
    if peak_nits is not None:
        mastering = side.get("Mastering display metadata", {})
        if _fraction(mastering.get("max_luminance")) != Fraction(round(peak_nits * 10000), 10000):
            return False
        if _fraction(mastering.get("min_luminance")) != Fraction(1, 10000):
            return False
        for key, coord in {"red_x": 35400, "red_y": 14600, "green_x": 8500, "green_y": 39850,
                           "blue_x": 6550, "blue_y": 2300, "white_point_x": 15635, "white_point_y": 16450}.items():
            if _fraction(mastering.get(key)) != Fraction(coord, 50000):
                return False
    return True
