"""Real FFmpeg fixtures, decoded signal checks and failure-path regressions."""

from __future__ import annotations

import io
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sdr2hdr import app
from sdr2hdr import hdr10
from sdr2hdr import io as video_io
from sdr2hdr.app import (
    CancelToken,
    ConversionCallbacks,
    ConversionRequest,
    EncoderError,
    run_conversion,
    validate_request,
)

MODEL = Path(__file__).parents[1] / "models" / "enhancement_model_reuse_v1.pt"
ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")


def _ff(*args, stdin=None):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-y", *map(str, args)],
        input=stdin, stdout=subprocess.PIPE, check=True, timeout=30,
    ).stdout


def _probe(path):
    data = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_name,profile,color_range,color_space,color_transfer,color_primaries,pix_fmt,"
         "codec_tag_string,sample_aspect_ratio,width,height,nb_frames,avg_frame_rate,chroma_location:"
         "stream_tags=language:packet=stream_index,pts_time,dts_time,duration_time",
         "-of", "json", str(path)], timeout=20,
    )
    return json.loads(data)


def _times(probe, index, key="pts_time"):
    return [float(p[key]) for p in probe["packets"] if p["stream_index"] == index and key in p]


def _request(path, dest, **kwargs):
    request = ConversionRequest(str(path), str(dest), model_path=str(MODEL), backend="numpy",
                                ai_strength=0, x265_preset="veryfast", tone="reference")
    return replace(request, **kwargs)


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "検証 #1 [短い] 75%.mp4"
    _ff("-f", "lavfi", "-itsoffset", "0.25", "-i", "testsrc2=s=128x80:r=24:d=1",
        "-f", "lavfi", "-i", "sine=r=48000:d=1.25", "-vf", "setsar=4/3", "-fps_mode", "passthrough",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:v", "libx264", "-c:a", "aac", path)
    return path


@ffmpeg
def test_default_transfer_uses_video_tag_and_respects_override(video, tmp_path):
    request = _request(video, tmp_path / "auto.mp4", peak_nits=1200.5, max_frames=2)
    assert request.input_eotf == "auto"
    manual = replace(request, input_eotf="srgb", output_path=str(tmp_path / "manual.mp4"))
    for job, expected in ((request, "bt1886"), (manual, "srgb")):
        messages = []
        run_conversion(job, ConversionCallbacks(on_status=messages.append))
        assert any(m.startswith("SDR input:") and expected in m for m in messages)
        assert video_io.has_expected_hdr_metadata(job.output_path, peak_nits=1200.5)
    assert request.input_eotf == "auto"


@ffmpeg
def test_real_model_vui_sei_survive_removing_container_and_video_decodes(tmp_path):
    path = tmp_path / "white.mkv"
    # Supply exact codes. Some color-source conversions silently turn
    # nominal limited white into Y'=937 when asked for 10-bit.
    white = np.full((120, 128), 512, dtype="<u2")
    white[:80] = 940
    _ff("-f", "rawvideo", "-s", "128x80", "-pix_fmt", "yuv420p10le", "-framerate", "24000/1001",
        "-i", "-", "-c:v", "ffv1", "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv", path, stdin=white.tobytes() * 3)
    out = tmp_path / "HDR 結果.m4v"
    result = run_conversion(_request(path, out, ai_strength=0.25))
    assert result.processed_frames == 3
    assert result.max_cll == (203, 203)
    probe = _probe(out)
    stream, = probe["streams"]
    assert stream["codec_tag_string"] == "hvc1"
    assert Fraction(stream["avg_frame_rate"]) == Fraction(24000, 1001)
    raw = tmp_path / "no-container.hevc"
    _ff("-i", out, "-map", "0:v", "-c", "copy", "-bsf:v", "hevc_mp4toannexb", raw)
    stream, = _probe(raw)["streams"]
    assert tuple(stream[k] for k in ("codec_name", "profile", "pix_fmt", "color_range", "color_space",
                                     "color_transfer", "color_primaries", "chroma_location")) == (
        "hevc", "Main 10", "yuv420p10le", "tv", "bt2020nc", "smpte2084", "bt2020", "left"
    )
    data = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_frames", "-of", "json", str(raw)], timeout=15,
    ))
    side = {e["side_data_type"]: e for e in data["frames"][0]["side_data_list"]}
    levels = side["Content light level metadata"]
    assert (levels["max_content"], levels["max_average"]) == (203, 203)
    mastering = side["Mastering display metadata"]
    assert Fraction(mastering["max_luminance"]) == 800
    assert Fraction(mastering["min_luminance"]) == Fraction(1, 10000)
    assert [float(Fraction(mastering[k])) for k in ("green_x", "green_y", "blue_x", "blue_y", "red_x", "red_y",
                                                    "white_point_x", "white_point_y")] == pytest.approx(
        [0.170, 0.797, 0.131, 0.046, 0.708, 0.292, 0.3127, 0.3290]
    )
    decoded = _ff("-i", raw, "-pix_fmt", "yuv420p10le", "-f", "rawvideo", "-")
    codes = np.frombuffer(decoded, "<u2").reshape(3, 120, 128)
    # 203 nits -> PQ 0.580689 -> limited-range Y' code 573.
    np.testing.assert_allclose(codes[:, :80].mean((1, 2)), 573, atol=1.5)
    np.testing.assert_allclose(codes[:, 80:].mean((1, 2)), 512, atol=1)
    with pytest.raises(ValueError, match="already HDR"):
        run_conversion(_request(out, tmp_path / "double.mp4"))


@ffmpeg
@pytest.mark.parametrize("depth,fmt", [(8, "bgr0"), (10, "gbrp10le"), (16, "gbrp16le")])
def test_rgb_studio_levels_and_linear_input(tmp_path, depth, fmt):
    src, out = tmp_path / "studio.mkv", tmp_path / "out.mp4"
    # RGB TV levels differ from the full-range codes of most RGB video.
    row = np.repeat([16, 32, 128, 220, 235], 16) * (1 << (depth - 8))
    mono = np.tile(row, (64, 1))
    raw = np.stack([mono] * 4, axis=-1).astype("u1") if depth == 8 else np.stack([mono] * 3).astype("<u2")
    tags = ["-color_range", "tv", "-colorspace", "rgb", "-color_trc", "linear", "-color_primaries", "bt709"]
    _ff("-f", "rawvideo", "-pix_fmt", fmt, "-s", "80x64", *tags, "-i", "-", *tags, "-c:v", "ffv1", src,
        stdin=raw.tobytes())
    info = video_io.ffprobe_video(str(src))
    assert info.rgb and info.color_range == "tv" and info.color_transfer == "linear"
    with video_io.open_decoder(str(src), info) as proc:
        frame = video_io.read_frame(proc, info.width, info.height, info.high_depth)
        assert proc.wait(timeout=10) == 0
    values = frame[10, 8::16, 0] / np.iinfo(frame.dtype).max
    np.testing.assert_allclose(values, (np.array([16, 32, 128, 220, 235]) - 16) / 219,
                               atol=0.51 / 255 if depth == 8 else 2 / 65535)
    if depth == 10:
        result = run_conversion(_request(src, out, detail_boost=0, highlight_boost=0))
        assert result.max_cll[0] == 203
        # Linear middle patch is 112/219 * 203 nits. Wrong gamma would
        # significantly darken this even if black and white were correct.
        codes = np.frombuffer(_ff("-i", out, "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"), "<u2")
        mean = codes[:80 * 64].reshape(64, 80)[10:54, 36:44].mean()
        assert mean == pytest.approx(512, abs=3)


@ffmpeg
def test_single_black_frame_and_odd_size(tmp_path):
    path, out = tmp_path / "odd.mkv", tmp_path / "black.mkv"
    _ff("-f", "rawvideo", "-s", "129x81", "-pix_fmt", "bgr24", "-framerate", "25", "-i", "-",
        "-c:v", "ffv1", path, stdin=bytes(129 * 81 * 3))
    result = run_conversion(_request(path, out))
    assert result.processed_frames == 1
    assert result.max_cll == (0, 0)
    info = video_io.ffprobe_video(str(out))
    assert (info.width, info.height) == (130, 82)
    assert float(info.width * info.sar / info.height) == pytest.approx(129 / 81, abs=1e-3)


@pytest.mark.parametrize("mode,cq", [("balanced", "18"), ("final", "14")])
def test_nvenc_rate_control(monkeypatch, tmp_path, mode, cq):
    monkeypatch.setattr(video_io.subprocess, "Popen", lambda cmd, **kw: cmd)
    info = video_io.VideoInfo(1920, 1080, 30, 10, "yuv420p", None, None)
    cmd = video_io.open_encoder(str(tmp_path / "v.mp4"), "in", info, 800, "hevc_nvenc",
                                input_yuv420=True, nvenc_mode=mode)
    assert cmd[cmd.index("-cq") + 1] == cq
    if mode == "final":
        assert cmd[cmd.index("-maxrate") + 1] == "90M"
        assert cmd[cmd.index("-tier") + 1] == "high"
    else:
        assert "-tier" not in cmd and "-maxrate" not in cmd


@ffmpeg
def test_av_timing_sar_b_frames_trimming_and_non_ascii_path(video, tmp_path):
    out = tmp_path / "出力 [1] 100%.mp4"
    input_bytes = video.read_bytes()
    result = run_conversion(_request(video, out, max_frames=8))
    assert result.processed_frames == 8 and not result.cancelled
    assert input_bytes == video.read_bytes()
    probe = _probe(out)
    assert probe["streams"][0]["sample_aspect_ratio"] == "4:3"
    pts = sorted(_times(probe, 0))
    np.testing.assert_allclose(pts, 0.25 + np.arange(8) / 24, atol=0.001)
    assert np.all(np.diff(_times(probe, 0, "dts_time")) > 0)
    audio = [p for p in probe["packets"] if p["stream_index"] == 1]
    end = float(audio[-1]["pts_time"]) + float(audio[-1]["duration_time"])
    assert abs(end - (0.25 + 8 / 24)) < 0.023
    assert _times(probe, 1)[0] == pytest.approx(_times(_probe(video), 1)[0], abs=0.001)
    assert not list(tmp_path.glob(".sdr2hdr-*"))


@ffmpeg
def test_rotation_and_pixel_aspect_are_applied_once(video, tmp_path):
    path, out = tmp_path / "rot.mp4", tmp_path / "rotated.mp4"
    options = subprocess.check_output(["ffmpeg", "-hide_banner", "-h", "full"], timeout=20)
    if b"-display_rotation" in options:
        _ff("-display_rotation:v:0", "90", "-i", video, "-c", "copy", path)
    else:
        _ff("-i", video, "-metadata:s:v:0", "rotate=90", "-c", "copy", path)
    source = video_io.ffprobe_video(str(path))
    assert abs(source.rotation) == 90
    run_conversion(_request(path, out, max_frames=3))
    info = video_io.ffprobe_video(str(out))
    assert (info.width, info.height, info.sar, info.rotation) == (80, 128, Fraction(3, 4), 0)


@ffmpeg
def test_vfr_and_mixed_audio_tracks(tmp_path):
    path, out = tmp_path / "mixed.mov", tmp_path / "mixed.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=s=128x80:r=24:d=1", "-f", "lavfi", "-i", "sine=d=1",
        "-map", "0:v", "-map", "1:a", "-map", "1:a", "-c:v", "libx264",
        "-vf", "select='not(between(n,4,7))'", "-fps_mode", "passthrough",
        "-c:a:0", "aac", "-c:a:1", "pcm_s16le", "-metadata:s:a:0", "language=eng",
        "-metadata:s:a:1", "language=jpn", path)
    before = _probe(path)
    assert max(np.diff(sorted(_times(before, 0)))) > 0.2
    run_conversion(_request(path, out))
    after = _probe(out)
    assert [s["codec_name"] for s in after["streams"]] == ["hevc", "aac", "aac"]
    assert [s["tags"]["language"] for s in after["streams"][1:]] == ["eng", "jpn"]
    np.testing.assert_allclose(sorted(_times(after, 0)), np.arange(20) / 20, atol=0.001)
    assert _times(before, 1) == pytest.approx(_times(after, 1), abs=0.0001)
    _ff("-i", out, "-map", "0", "-f", "null", "-")


@ffmpeg
@pytest.mark.parametrize("external,limit", [(False, None), (True, 19)])
def test_transport_stream_delayed_audio_keeps_all_track_offsets(tmp_path, external, limit):
    src, out = tmp_path / "source.ts", tmp_path / "sync.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=s=128x80:r=24:d=1.5",
        "-f", "lavfi", "-itsoffset", "0.4", "-i", "sine=f=250:r=48000:d=1.1",
        "-f", "lavfi", "-itsoffset", "0.65", "-i", "sine=f=500:r=48000:d=1.1",
        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "libx264", "-c:a", "aac", src)
    before = _probe(src)
    video = src
    if external:
        video = tmp_path / "video.mp4"
        _ff("-i", src, "-map", "0:v", "-c", "copy", video)
    result = run_conversion(_request(video, out, audio_source_path=str(src) if external else None, max_frames=limit))
    after = _probe(out)
    assert len(after["streams"]) == 3
    assert result.processed_frames == (limit or 36)
    for index in (1, 2):
        offset = min(_times(before, index)) - min(_times(before, 0))
        assert offset > 0.35
        assert min(_times(after, index)) - min(_times(after, 0)) == pytest.approx(offset, abs=0.002)
        if limit:
            packets = [p for p in after["packets"] if p["stream_index"] == index]
            end = max(float(p["pts_time"]) + float(p["duration_time"]) for p in packets)
            assert end == pytest.approx(limit / 24, abs=0.023)


@ffmpeg
@pytest.mark.parametrize("keep", [True, False])
def test_cancel_preserves_both_existing_outputs_and_releases_workers(video, tmp_path, keep):
    out, existing = tmp_path / "test.mp4", tmp_path / "test.partial.mp4"
    out.write_bytes(b"good")
    existing.write_bytes(b"previous")
    token = CancelToken()
    done = []
    request = _request(video, out, keep_partial_output_on_cancel=keep)
    result = run_conversion(request, ConversionCallbacks(
        on_progress=lambda n, *args: token.cancel() if n == 3 else None,
        on_complete=done.append,
    ), token)
    assert done == [result] and result.cancelled and result.processed_frames == 3
    assert result.partial_saved is keep
    assert out.read_bytes() == b"good" and existing.read_bytes() == b"previous"
    if keep:
        assert Path(result.output_path).name == "test.partial-2.mp4"
        assert len(_times(_probe(result.output_path), 0)) == 3
    assert not list(tmp_path.glob(".sdr2hdr-*"))
    assert not [t for t in threading.enumerate() if t.name.startswith("sdr2hdr-")]


@ffmpeg
@pytest.mark.parametrize("failure", ["exception", "validation", "changed", "corrupt", "late-cancel"])
def test_failure_does_not_publish_or_leave_files(video, tmp_path, failure, monkeypatch):
    out = tmp_path / "result.mp4"
    out.write_bytes(b"original")
    token = CancelToken()
    errors = []
    if failure == "validation":
        monkeypatch.setattr(app, "has_expected_hdr_metadata", lambda *a, **kw: False)
    if failure == "corrupt":
        video.write_bytes(b"invalid")
    def progress(n, *args):
        if n == 1 and failure == "changed":
            out.write_bytes(b"newer version")
        if failure == "exception":
            raise RuntimeError("callback failed")

    def status(text):
        if failure == "late-cancel" and "Muxing" in text:
            token.cancel()

    request = _request(video, out, max_frames=4, keep_partial_output_on_cancel=False)
    callbacks = ConversionCallbacks(on_status=status, on_progress=progress, on_error=errors.append)
    if failure == "late-cancel":
        result = run_conversion(request, callbacks, token)
        assert result.cancelled and not result.partial_saved
    else:
        with pytest.raises(RuntimeError):
            run_conversion(request, callbacks, token)
        assert len(errors) == 1
    assert out.read_bytes() == (b"newer version" if failure == "changed" else b"original")
    assert not list(tmp_path.glob(".sdr2hdr-*"))
    assert not [t for t in threading.enumerate() if t.name.startswith("sdr2hdr-")]


def test_hard_links_and_nonfinite_options(tmp_path):
    src, dest = tmp_path / "a.mp4", tmp_path / "b.mp4"
    src.touch()
    os.link(src, dest)
    with pytest.raises(ValueError, match="different"):
        validate_request(_request(src, dest))
    for kw in (dict(output_scale=np.nan), dict(peak_nits=np.inf), dict(max_frames=-1),
               dict(ai_strength=np.nan), dict(x265_crf=-1), dict(processing_scale=0),
               dict(encoder="oops"), dict(device="typo")):
        with pytest.raises(ValueError):
            validate_request(_request(src, tmp_path / "c.mp4", **kw))


def test_retries_are_isolated_and_limited(tmp_path, monkeypatch):
    src = tmp_path / "src.mp4"
    src.touch()
    attempts, errors, results = [], [], []

    def attempt(request, *args):
        attempts.append((request.backend, request.encoder))
        if len(attempts) == 1:
            raise EncoderError("hevc_qsv: Error initializing an MFX session")
        if len(attempts) == 2:
            raise RuntimeError("CUDA out of memory")
        return app.ConversionResult(request.output_path, 5, 5)

    monkeypatch.setattr(app, "_run_conversion_once", attempt)
    req = _request(src, tmp_path / "out.mp4", backend="auto", encoder="hevc_qsv",
                   fallback_to_x265_on_hardware_error=True)
    run_conversion(req, ConversionCallbacks(on_complete=results.append, on_error=errors.append))
    assert attempts == [("auto", "hevc_qsv"), ("auto", "libx265"), ("numpy", "libx265")]
    assert req.encoder == "hevc_qsv" and len(results) == 1 and not errors


@pytest.mark.parametrize("failure,backend,should_retry", [
    (RuntimeError("CUDA driver initialization failed"), "auto", True),
    (RuntimeError("CUDA error: no kernel image is available for execution"), "auto", True),
    (NotImplementedError("op not currently implemented for the MPS device"), "auto", True),
    (RuntimeError("XPU is not available"), "auto", True),
    (RuntimeError("CUDA out of memory"), "cuda", False),
    (RuntimeError("Invalid CUDA model output"), "auto", False),
    (EncoderError("[hevc_nvenc] No space left on device"), "auto", False),
    (EncoderError("[hevc_qsv] Permission denied"), "auto", False),
])
def test_only_retry_recoverable_auto_failures(tmp_path, monkeypatch, failure, backend, should_retry):
    src = tmp_path / "src.mp4"
    src.touch()
    attempts = []

    def attempt(request, *args):
        attempts.append(request.backend)
        if len(attempts) == 1:
            raise failure
        return app.ConversionResult(request.output_path, 1, 1)

    monkeypatch.setattr(app, "_run_conversion_once", attempt)
    req = _request(src, tmp_path / "out.mp4", backend=backend, encoder="hevc_nvenc",
                   fallback_to_x265_on_hardware_error=True)
    if should_retry:
        run_conversion(req)
        assert attempts == ["auto", "numpy"]
    else:
        with pytest.raises(RuntimeError):
            run_conversion(req)
        assert attempts == [backend]


@pytest.mark.parametrize("name", ["input_path", "audio_source_path", "model_path", "symlink"])
def test_retry_rejects_changed_source(name, tmp_path, monkeypatch):
    source, model, audio = tmp_path / "src.mp4", tmp_path / "m.pt", tmp_path / "sound.wav"
    for file in (source, model, audio):
        file.touch()
    req = _request(source, tmp_path / "out.mp4", model_path=str(model), audio_source_path=str(audio),
                   backend="auto", ai_strength=0.25)
    if name == "symlink":
        link = tmp_path / "link.mp4"
        try:
            link.symlink_to(source)
        except OSError:
            pytest.skip("Creating symlinks is not permitted")
        req.input_path = str(link)
        changed = source
    else:
        changed = Path(getattr(req, name))

    def attempt(request, *args):
        assert request.backend == "auto"
        changed.write_bytes(b"changed during conversion")
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(app, "_run_conversion_once", attempt)
    with pytest.raises(RuntimeError, match="input file changed"):
        run_conversion(req)


@ffmpeg
def test_status_callback_cannot_redirect_a_running_job(video, tmp_path):
    out = tmp_path / "result.mp4"
    req = _request(video, out, max_frames=2)

    def change_request(_message):
        req.input_path = req.output_path
        req.audio_source_path = str(tmp_path / "nonexistent.wav")
        req.max_frames = 1

    result = run_conversion(req, ConversionCallbacks(on_status=change_request))
    assert result.processed_frames == 2 and out.is_file()


def test_near_unit_scale_rounds_odd_dimensions_consistently():
    info = SimpleNamespace(width=63, height=45)
    for scale in (1.0, 1.0000001, 0.9999999):
        assert app.resolve_output_dimensions(info, _request("a", "b", output_scale=scale)) == (64, 46)


@ffmpeg
@pytest.mark.parametrize("scaler", ["bilinear", "bicubic", "lanczos"])
def test_downscale_averages_light_not_pq_codes(tmp_path, scaler):
    if not video_io.has_zscale():
        pytest.skip("Linear light resize requires zscale")
    out = tmp_path / "downsampled.mp4"
    info = video_io.VideoInfo(256, 128, 24, 4, "rgb48le", None, "progressive")
    encoder = video_io.open_encoder(
        str(out), "", info, 800.0, encoder="libx265", x265_preset="veryfast",
        output_width=128, output_height=64, scaler=scaler,
    )
    # ST 2084 code for 203 cd/m² is approximately 0.580689.
    y, x = np.indices((128, 256))
    mask = np.where(x < 128, (x + y) % 2 == 0, (x % 2 == 0) & (y % 2 == 0))
    frame = np.broadcast_to((mask * round(0.580689 * 65535))[..., None], (128, 256, 3)).astype("<u2")
    try:
        video_io.start_stderr_drain(encoder)
        for _ in range(4):
            encoder.stdin.write(frame.tobytes())
        video_io.finalize_process(encoder, "encoder")
    finally:
        video_io.abort_process(encoder)
    raw = _ff("-i", out, "-vf", video_io.input_scale_filter(video_io.ffprobe_video(str(out))),
              "-pix_fmt", "rgb48le", "-f", "rawvideo", "-")
    nits = hdr10.pq_to_nits(np.frombuffer(raw, "<u2").reshape(4, 64, 128, 3).astype(np.float64) / 65535)
    assert nits[:, 12:-12, 12:52].mean() == pytest.approx(203 / 2, abs=3)
    assert nits[:, 12:-12, 76:-12].mean() == pytest.approx(203 / 4, abs=2)


@pytest.mark.parametrize("shape", [(32, 16), (512, 512), (4097, 4096)])
def test_maxrgb_histogram_matches_linear_mean_including_endpoints(shape):
    table = hdr10.pq_to_nits(np.arange(65536, dtype=np.float64) / 65535)
    if shape[0] > 4096:
        # One more than 2**24 pixels in a single bin cannot be represented
        # exactly in float32. Avoid a second large image in this test.
        values = np.full(shape, 65535, np.uint16)
        values[-1, 1:] = 0
        expected = table[-1] * (2**24 + 1) / values.size
    else:
        values = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
        expected = table[values].mean()
    assert hdr10._average_maxrgb(values, table) == pytest.approx(expected, rel=1e-13)


def test_partial_raw_reads_and_truncation():
    class Stream(io.BytesIO):
        def readinto(self, buf):
            return super().readinto(buf[:5])

    p = SimpleNamespace(stdout=Stream(bytes(range(24))))
    frame = video_io.read_frame(p, 2, 2, True)
    assert frame.dtype == np.uint16 and frame.tobytes() == bytes(range(24))
    assert video_io.read_frame(p, 2, 2, True) is None
    with pytest.raises(RuntimeError, match="Truncated"):
        video_io.read_frame(SimpleNamespace(stdout=Stream(b"123")), 2, 2)


def test_decode_timeout_racing_with_eof_keeps_last_frame(monkeypatch):
    class TimedOutOnce(queue.Queue):
        timed_out = False

        def get(self, *args, **kwargs):
            if not self.timed_out:
                self.timed_out = True
                # Model the context switch between a timeout and its handler.
                for thread in threading.enumerate():
                    if thread.name == "sdr2hdr-decode":
                        thread.join(timeout=2)
                raise queue.Empty
            return super().get(*args, **kwargs)

    queues = iter((TimedOutOnce(3), queue.Queue(3)))
    monkeypatch.setattr(app, "queue", SimpleNamespace(
        Queue=lambda **kwargs: next(queues), SimpleQueue=queue.SimpleQueue, Empty=queue.Empty, Full=queue.Full
    ))
    monkeypatch.setattr(app, "finalize_process", lambda *args: None)
    raw = bytes(range(12))
    decoder = SimpleNamespace(stdout=io.BytesIO(raw))
    encoder = SimpleNamespace(stdin=io.BytesIO())
    processor = SimpleNamespace(process_frame=lambda frame: frame)
    info = video_io.VideoInfo(2, 2, 24.0, 1, "bgr24", None, None)
    count, cancelled = app._pump_frames(decoder, encoder, info, processor, None, 1, None, None, None)
    assert (count, cancelled) == (1, False)
    assert encoder.stdin.getvalue() == raw


@pytest.mark.parametrize("capacity", [1, 3])
def test_encoder_timeout_racing_with_stop_drains_last_frame(monkeypatch, capacity):
    class LateTimeout(queue.Queue):
        def __init__(self):
            super().__init__(capacity)
            self.stopping = threading.Event()
            self.timed_out = False

        def get(self, *args, **kwargs):
            if not self.timed_out:
                self.timed_out = True
                # Resume the timeout handler only after the producer has
                # queued its last frame, set stop and attempted to send EOF.
                assert self.stopping.wait(5)
                raise queue.Empty
            return super().get(*args, **kwargs)

        def put_nowait(self, item):
            try:
                super().put_nowait(item)
            finally:
                self.stopping.set()

    queues = iter((queue.Queue(3), LateTimeout()))
    monkeypatch.setattr(app, "queue", SimpleNamespace(
        Queue=lambda **kwargs: next(queues), SimpleQueue=queue.SimpleQueue, Empty=queue.Empty, Full=queue.Full
    ))
    monkeypatch.setattr(app, "finalize_process", lambda *args: None)
    raw = bytes(range(12))
    decoder = SimpleNamespace(stdout=io.BytesIO(raw))
    encoder = SimpleNamespace(stdin=io.BytesIO())
    processor = SimpleNamespace(process_frame=lambda frame: frame)
    info = video_io.VideoInfo(2, 2, 24.0, 1, "bgr24", None, None)
    result = app._pump_frames(decoder, encoder, info, processor, None, 1, None, None, None)
    assert result == (1, False) and encoder.stdin.getvalue() == raw


@ffmpeg
def test_media_processes_isolated_from_terminal_interrupt(video, tmp_path, monkeypatch):
    started = []
    popen = subprocess.Popen

    def observe(command, *args, **kwargs):
        if command[0] in ("ffmpeg", "ffprobe"):
            started.append((command[0], kwargs))
        return popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", observe)
    run_conversion(_request(video, tmp_path / "result.mp4", max_frames=3, measure_decoded=True))
    assert sum(prog == "ffmpeg" for prog, _ in started) >= 4
    assert any(prog == "ffprobe" for prog, _ in started)
    for _, kwargs in started:
        if os.name == "nt":
            assert kwargs["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            assert kwargs["start_new_session"]


def test_drain_cannot_deadlock_or_grow_unbounded():
    p = subprocess.Popen([sys.executable, "-c", "import sys; sys.stderr.write('x'*2000000+'END'); sys.exit(3)"],
                         stderr=subprocess.PIPE)
    with pytest.raises(RuntimeError, match="END") as exc:
        video_io.finalize_process(p, "test")
    assert len(str(exc.value)) < 66000 and p.returncode == 3 and p.stderr.closed


@pytest.mark.parametrize("fps,irregular,expected", [(24.0, False, 24), (24.0, True, None), (24.00375, False, None)])
def test_estimated_fps_corrected_only_with_consistent_timestamps(monkeypatch, fps, irregular, expected):
    rate = Fraction(19203, 800)
    sample = [{"pts_time": f"{round(i / fps, 3) + (0.004 if i == 250 and irregular else 0)}"}
              for i in range(1600)]
    monkeypatch.setattr(video_io, "_probe", lambda *args: {"packets": sample})
    assert video_io._check_estimated_rate("video.mkv", rate) == (expected or rate)

@ffmpeg
def test_decoded_light_level_mode_matches_all_presentation_frames(video, tmp_path, monkeypatch):
    from sdr2hdr.color import pq_to_nits
    from sdr2hdr.hdr10 import measure_decoded_light_levels

    out = tmp_path / "resized.mp4"
    result = run_conversion(_request(video, out, max_frames=8, output_scale=2, measure_decoded=True))
    info = video_io.ffprobe_video(str(out))
    raw = _ff("-i", out, "-map", "0:v:0", "-vf", video_io.input_scale_filter(info),
              "-fps_mode", "passthrough", "-pix_fmt", "rgb48le", "-f", "rawvideo", "-")
    rgb16 = np.frombuffer(raw, "<u2").reshape(8, 160, 256, 3)
    max_rgb = pq_to_nits(rgb16.astype(np.float64) / 65535).max(axis=-1)
    expected = round(max_rgb.max()), round(max_rgb.mean(axis=(1, 2)).max())
    assert result.max_cll == expected
    if video_io.supports_maxrgb_filter():
        # Verify every channel reduction, including B frames, before
        # checking that the generic path yields identical metadata.
        with video_io.open_maxrgb_decoder(out, info) as decoder:
            plane = np.empty((160, 256), "<u2")
            for rgb in rgb16:
                assert video_io.read_frame_into(decoder, plane)
                np.testing.assert_array_equal(plane, rgb.max(axis=-1))
            assert not video_io.read_frame_into(decoder, plane)
            assert decoder.wait(timeout=10) == 0
        monkeypatch.setattr("sdr2hdr.hdr10.supports_maxrgb_filter", lambda: False)
        assert measure_decoded_light_levels(out, 8, lambda: False) == expected
    assert video_io.has_expected_hdr_metadata(str(out), max_cll=expected, peak_nits=800)
    assert not video_io.has_expected_hdr_metadata(str(out), max_cll=(1, 1))
    assert measure_decoded_light_levels(out, 8, lambda: True) is None
    with pytest.raises(RuntimeError, match="expected 9"):
        measure_decoded_light_levels(out, 9, lambda: False)


@ffmpeg
def test_encoder_pipe_failure_is_reported_without_deadlock(video, tmp_path, monkeypatch):
    def fail_encoder(*args, **kwargs):
        return subprocess.Popen([sys.executable, "-c", "import sys;sys.stderr.write('fake QSV failure');sys.exit(1)"],
                                stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    monkeypatch.setattr(app, "open_encoder", fail_encoder)
    out = tmp_path / "out.mp4"
    with pytest.raises(EncoderError, match="fake QSV failure"):
        run_conversion(_request(video, out))
    assert not out.exists() and not list(tmp_path.glob(".sdr2hdr-*"))
    assert not [t for t in threading.enumerate() if t.name.startswith("sdr2hdr-")]
