"""Add measured HDR10 light levels without a second encode.

The two numbers are only known after the last frame. FFmpeg's hevc_metadata
filter sets VUI fields but cannot insert these SEI messages on many releases.
Work only on the encoder's own video-only MP4. Keep its decode/presentation
timestamps, including B-frame reordering, and stream the packets to FFmpeg.
"""

from __future__ import annotations

import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Callable

import av
import cv2
import numpy as np

from sdr2hdr.color import pq_to_nits
from sdr2hdr.io import (
    MEDIA_PROCESS_OPTIONS,
    MOV_CONTAINERS,
    VideoInfo,
    abort_process,
    build_audio_output_args,
    ffprobe_video,
    finalize_process,
    open_decoder,
    open_maxrgb_decoder,
    read_frame_into,
    start_stderr_drain,
    supports_maxrgb_filter,
)

# Nominal BT.2020/D65 target, G B R W, in 1/50000 units (ST 2086).
_PRIMARIES = (8500, 39850, 6550, 2300, 35400, 14600, 15635, 16450)
_MIN_LUMINANCE = 1  # 0.0001 cd/m²


def _average_maxrgb(maximum: np.ndarray, table: np.ndarray) -> float:
    """Average *linear* light using every 16-bit code, without an HxW float64 image."""
    if maximum.size < 256 * 1024 or not maximum.dtype.isnative:
        return float(table[maximum].mean())
    # calcHist returns float32. Count in strips so a solid 8K frame cannot
    # exceed its exact integer range, then accumulate in double precision.
    rows = max(1, (1 << 24) // maximum.shape[1])
    total = 0.0
    for start in range(0, maximum.shape[0], rows):
        counts = cv2.calcHist([maximum[start:start + rows]], [0], None, [65536], [0, 65536])
        total += float(np.sum(counts.reshape(-1) * table, dtype=np.float64))
    return total / maximum.size


def measure_decoded_light_levels(
    video: Path, expected_frames: int, cancelled: Callable[[], bool],
) -> tuple[int, int] | None:
    """MaxRGB light levels after resize, subsampling and lossy compression.

    Use the actual decoded presentation frames, without CFR correction. This
    optional extra pass includes codec overshoots. Peaks depend on the chroma
    reconstruction filter and may exceed the nominal mastering display peak.
    """
    if cancelled():
        return None
    info = ffprobe_video(str(video))
    if not info.high_depth or info.color_transfer != "smpte2084" or info.color_space != "bt2020nc":
        raise RuntimeError("Expected a high bit-depth HEVC PQ/BT.2020 intermediate.")
    # ST 2084 is monotone. Max in the integer domain requires only one
    # transfer-function lookup per pixel, instead of three floating powers.
    table = pq_to_nits(np.arange(65536, dtype=np.float64) / 65535)
    peak = count = 0
    fall = 0.0
    filtered = supports_maxrgb_filter() and info.pix_fmt == "yuv420p10le"
    shape = (info.height, info.width)
    frame = np.empty(shape if filtered else (*shape, 3), dtype="<u2")
    spare = np.empty_like(frame)
    if not filtered:
        maximum = np.empty(shape, dtype="<u2")
    # Overlap the pipe transfer with the histogram on the preceding picture.
    # A single read may be outstanding. Abort the child before joining the
    # reader so cancellation also works while FFmpeg is blocked.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sdr2hdr-scan") as reader:
        decoder = open_maxrgb_decoder(video, info) if filtered else open_decoder(str(video), info, sample_every=1)
        try:
            start_stderr_drain(decoder)
            pending = reader.submit(read_frame_into, decoder, spare)
            deadline = time.monotonic() + 120
            while not cancelled():
                if not pending.done() and not wait([pending], timeout=0.1).done:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Light level decoder stalled")
                    continue
                if not pending.result():
                    break
                frame, spare = spare, frame
                pending = reader.submit(read_frame_into, decoder, spare)
                deadline = time.monotonic() + 120
                if filtered:
                    maximum = frame
                else:
                    np.maximum(frame[..., 0], frame[..., 1], out=maximum)
                    np.maximum(maximum, frame[..., 2], out=maximum)
                peak = max(peak, int(maximum.max()))
                fall = max(fall, _average_maxrgb(maximum, table))
                count += 1
            else:
                return None
            finalize_process(decoder, "light level decoder")
        finally:
            abort_process(decoder)
    if count != expected_frames:
        raise RuntimeError(f"Decoded {count} frames while measuring light levels, expected {expected_frames}")
    return round(float(table[peak])), round(fall)


def _prefix_sei(peak: int, cll: tuple[int, int]) -> bytes:
    # H.265 Annex D. Prefix SEI NAL, layer 0, temporal_id_plus1 = 1.
    # Payload sizes exclude emulation-prevention bytes.
    rbsp = struct.pack(
        ">BB8H2IBB2HB", 137, 24, *_PRIMARIES, peak, _MIN_LUMINANCE, 144, 4, *cll, 0x80
    )
    nal = bytearray((39 << 1, 1))
    for value in rbsp:
        if value <= 3 and nal[-2:] == b"\x00\x00":
            nal.append(3)
        nal.append(value)
    return struct.pack(">I", len(nal)) + nal


def _insert_sei(packet: av.Packet, sei: bytes) -> av.Packet:
    data = bytes(packet)
    pos = 0
    # An access unit delimiter or parameter sets must precede prefix SEI.
    while pos + 6 <= len(data):
        size = int.from_bytes(data[pos:pos + 4], "big")
        if size < 2 or pos + size + 4 > len(data):
            break
        if (data[pos + 4] >> 1) & 63 not in (32, 33, 34, 35):
            updated = av.Packet(data[:pos] + sei + data[pos:])
            updated.pts, updated.dts = packet.pts, packet.dts
            updated.time_base, updated.duration = packet.time_base, packet.duration
            updated.is_keyframe = True
            return updated
        pos += size + 4
    raise RuntimeError("Invalid length-prefixed HEVC access unit")


def _copy_video(source: Path, pipe: BinaryIO, sei: bytes, expected_frames: int) -> None:
    # Fragmented MP4 permits non-seekable output and bounds the muxer's buffer.
    options = {"movflags": "frag_keyframe+empty_moov+default_base_moof", "frag_duration": "1000000"}
    count = keys = 0
    with av.open(str(source)) as src, av.open(
        pipe, "w", format="mp4",
        options={**options, "video_track_timescale": str(src.streams.video[0].time_base.denominator)},
    ) as dst:
        video = src.streams.video[0]
        config = video.codec_context.extradata
        if not config or len(config) < 23 or config[0] != 1 or config[21] & 3 != 3:
            raise RuntimeError("Expected a four-byte NAL length in the HEVC configuration")
        # PyAV 14 defaults to reopening an encoder for video unless opaque
        # is explicit. Its replacement VPS/SPS may not describe these packets.
        output = dst.add_stream_from_template(video, opaque=True)
        for packet in src.demux(video):
            if not packet.size:
                continue
            if packet.is_keyframe:
                packet = _insert_sei(packet, sei)
                keys += 1
            packet.stream = output
            dst.mux(packet)
            count += 1
    if not keys or count != expected_frames:
        raise RuntimeError(f"Encoded {count} frames ({keys} keyframes), expected {expected_frames}")


@lru_cache(maxsize=1)
def _supports_container_hdr() -> bool:
    result = subprocess.run(["ffmpeg", "-hide_banner", "-h", "long"], capture_output=True, timeout=15,
                            **MEDIA_PROCESS_OPTIONS)
    return b"-mastering_display" in result.stdout and b"-content_light" in result.stdout


def mux_hdr10(
    video: Path,
    destination: Path,
    source_path: str,
    info: VideoInfo,
    peak_nits: float,
    max_cll: tuple[int, int],
    frames: int,
    *,
    trim_audio: bool,
    audio_codecs: tuple[str, ...],
    audio_input_offset: float = 0.0,
) -> None:
    peak = round(peak_nits * 10000)
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-xerror"]
    if _supports_container_hdr():
        coords = "G({},{})B({},{})R({},{})WP({},{})".format(*_PRIMARIES)
        cmd += ["-mastering_display", f"{coords}L({peak},{_MIN_LUMINANCE})",
                "-content_light", f"{max_cll[0]},{max_cll[1]}"]
    if info.start_offset:
        cmd += ["-itsoffset", f"{info.start_offset:.9f}"]
    cmd += ["-i", "pipe:0"]
    if audio_codecs:
        if audio_input_offset:
            cmd += ["-itsoffset", f"{audio_input_offset:.9f}"]
        if trim_audio:
            # Input-side -t avoids cutting reordered pictures from the video.
            cmd += ["-t", f"{info.start_offset + float(frames / info.frame_rate):.9f}"]
        cmd += ["-i", str(Path(source_path).absolute()), "-map", "0:v:0", "-map", "1:a"]
        cmd += build_audio_output_args(str(destination), source_path, audio_codecs)
    else:
        cmd += ["-map", "0:v:0"]
    cmd += ["-map_chapters", "-1", "-c:v", "copy"]
    if destination.suffix.lower() in MOV_CONTAINERS:
        # FFmpeg infers the HEVC-incompatible iPod muxer for .m4v.
        fmt = "mov" if destination.suffix.lower() == ".mov" else "mp4"
        cmd += ["-f", fmt, "-tag:v", "hvc1", "-movflags", "+faststart+write_colr"]
    proc = subprocess.Popen(cmd + [str(destination)], stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                            **MEDIA_PROCESS_OPTIONS)
    try:
        start_stderr_drain(proc)
        assert proc.stdin is not None
        try:
            _copy_video(video, proc.stdin, _prefix_sei(peak, max_cll), frames)
        except OSError:
            # Prefer FFmpeg's diagnostic over the broken pipe it caused.
            finalize_process(proc, "muxer")
            raise
        finalize_process(proc, "muxer")
    finally:
        abort_process(proc)
