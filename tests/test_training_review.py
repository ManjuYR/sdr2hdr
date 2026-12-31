"""Training and review use the same signal conventions as conversion."""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import export_model, prepare_data
from scripts.prepare_data import _prepare_video
from scripts.train import (
    _compute_heuristic_base_maps,
    _compute_luma,
    split_train_val_indices,
)
from sdr2hdr import review
from sdr2hdr.ai import estimate_heuristic_maps
from sdr2hdr.dataset import HDRSDRPairDataset
from sdr2hdr.files import staged_file
from sdr2hdr.review import (
    _write_exr,
    compute_frame_metrics,
    parse_times,
    tone_map_linear_preview,
)


def test_training_and_inference_agree_on_luma_and_filter_boundary():
    rgb = np.random.default_rng(43).random((35, 48, 3), dtype=np.float32)
    rgb[:, :8] = [1.0, 0.0, 0.0]
    reference = estimate_heuristic_maps(rgb)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None]
    assert _compute_luma(tensor)[0, 0, 0, 0].item() == pytest.approx(0.2126)
    exp, contrast = _compute_heuristic_base_maps(tensor)
    np.testing.assert_allclose(exp[0, 0], reference.expansion, atol=2e-6)
    np.testing.assert_allclose(contrast[0, 0], reference.contrast, atol=3e-6)


def test_single_source_split_never_shares_frame_variants():
    paths = [Path(f"city_frame_demo_frame_{i:06d}_{profile}_v00.npz")
             for i in range(5) for profile in ("natural", "night", "clipped")]
    with pytest.warns(UserWarning, match="held-out"):
        train, val = split_train_val_indices(paths, val_fraction=0.4)
    assert train == list(range(9)) and val == list(range(9, 15))
    for samples in ([], paths[:3]):
        with pytest.raises(ValueError, match="two distinct"):
            split_train_val_indices(samples)


def test_single_clip_split_uses_recorded_frame_instead_of_sampling_counter(tmp_path):
    paths = [tmp_path / f"clip_frame_{i:06d}_{profile}.npz"
             for i, profile in ((1, "night"), (2, "night"), (2, "natural"), (3, "natural"))]
    # Sampling two profiles with different intervals can put frame 48
    # under different counters. It must never appear on both sides.
    for path, frame in zip(paths, (0, 48, 24, 48)):
        np.savez(path, source_frame=frame)
    with pytest.warns(UserWarning, match="held-out"):
        train, val = split_train_val_indices(paths, val_fraction=0.25)
    assert train == [0, 2] and val == [1, 3]
    np.savez(paths[0], source_frame=-1)
    with pytest.raises(ValueError, match="Invalid source_frame"):
        split_train_val_indices(paths)
    np.savez(paths[0], peak_nits=1000)
    with pytest.raises(ValueError, match="Mixed source_frame"):
        split_train_val_indices(paths)


def test_legacy_single_clip_tail_is_chronological():
    paths = [Path(f"clip_frame_{i}_night.npz") for i in (1, 10, 2)]
    with pytest.warns(UserWarning, match="held-out"):
        assert split_train_val_indices(paths) == ([0, 2], [1])


def test_reproducible_epoch_variation_and_small_images(tmp_path):
    rgb = np.random.default_rng(562).random((21, 26, 3), dtype=np.float32)
    np.savez(tmp_path / "sample.npz", sdr_linear=rgb, hdr_linear=rgb)
    data = HDRSDRPairDataset(tmp_path, patch_size=32, training=True, seed=52)
    first = data[0]["sdr_linear"]
    assert first.shape == (3, 32, 32)
    data.set_epoch(1)
    assert not torch.equal(first, data[0]["sdr_linear"])
    data.set_epoch(0)
    assert torch.equal(first, data[0]["sdr_linear"])


@pytest.mark.parametrize("bad", ["shape", "inf", "nan", "negative", "object", "missing"])
def test_invalid_training_pairs_rejected(tmp_path, bad):
    src = np.zeros((32, 48, 3), np.float32)
    hdr = src.copy()
    if bad == "shape":
        hdr = hdr[1:]
    elif bad == "object":
        hdr = np.array([object()], dtype=object)
    elif bad in ("inf", "nan", "negative"):
        hdr[4, 9, 0] = -1 if bad == "negative" else float(bad)
    pair = {} if bad == "missing" else {"hdr_linear": hdr}
    np.savez(tmp_path / "sample.npz", sdr_linear=src, **pair)
    with pytest.raises(ValueError):
        HDRSDRPairDataset(tmp_path)[0]


def test_incomplete_checkpoint_not_published(tmp_path):
    target = tmp_path / "best.pt"
    target.write_bytes(b"valid")
    with pytest.raises(OSError):
        with staged_file(target) as staged:
            staged.write_bytes(b"bad")
            raise OSError("disk full")
    assert list(tmp_path.iterdir()) == [target] and target.read_bytes() == b"valid"


@pytest.mark.parametrize("exists", [True, False])
def test_concurrent_output_preserved(tmp_path, exists):
    target = tmp_path / "best.pt"
    if exists:
        target.write_bytes(b"old")
    with pytest.raises(RuntimeError, match="Output changed"):
        with staged_file(target) as staged:
            staged.write_bytes(b"staged")
            target.write_bytes(b"concurrent output")
    assert list(tmp_path.iterdir()) == [target] and target.read_bytes() == b"concurrent output"


def test_second_export_failure_preserves_both_outputs(tmp_path, monkeypatch):
    model = export_model.EnhancementUNet()
    src = tmp_path / "last.pt"
    torch.save(model.state_dict(), src)
    pt, onnx = tmp_path / "result.pt", tmp_path / "result.onnx"
    pt.write_bytes(b"original-pt")
    onnx.write_bytes(b"original-onnx")
    monkeypatch.setattr(sys, "argv", ["export", "--checkpoint", str(src), "--output", str(pt), "--format", "both"])
    monkeypatch.setattr(export_model, "export_torchscript", lambda m, path: path.write_bytes(b"new"))

    def fail(*args):
        raise RuntimeError("ONNX unavailable")

    monkeypatch.setattr(export_model, "export_onnx", fail)
    with pytest.raises(RuntimeError, match="ONNX unavailable"):
        export_model.main()
    assert pt.read_bytes() == b"original-pt" and onnx.read_bytes() == b"original-onnx"
    assert not list(tmp_path.glob(".sdr2hdr-*"))


def test_review_plan_cannot_replace_an_input_or_reuse_image_for_metrics(tmp_path, monkeypatch):
    info = SimpleNamespace(color_transfer="smpte2084", color_primaries="bt2020", duration=2)
    monkeypatch.setattr(review, "ffprobe_video", lambda _: info)
    src = tmp_path / "frame_01_01.000s.png"
    src.write_bytes(b"original")
    with pytest.raises(SystemExit):
        review.frames_main([str(src), str(tmp_path), "--times", "0,1"])
    for output in (src, tmp_path / "contact_sheet.png", tmp_path / "hdr_00_00.000s.exr"):
        with pytest.raises(SystemExit):
            review.compare_main([str(src), "hdr.mp4", str(tmp_path), "--times", "0", "--metrics-json", str(output)])
    assert list(tmp_path.iterdir()) == [src] and src.read_bytes() == b"original"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_training_rejects_transfer_change_even_between_samples(tmp_path, monkeypatch, capsys):
    def segment(trc):
        tags = f"format=yuv420p10le,setparams=range=tv:colorspace=bt2020nc:color_primaries=bt2020:color_trc={trc}"
        return subprocess.check_output([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=96x64:r=25:d=0.4",
            "-vf", tags, "-c:v", "libx265", "-bf", "0", "-g", "10", "-color_range", "tv",
            "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", trc, "-f", "hevc", "-",
        ], timeout=30)

    raw = tmp_path / "source"
    raw.mkdir()
    (raw / "mixed.hevc").write_bytes(segment("smpte2084") + segment("arib-std-b67"))
    output = tmp_path / "samples"
    output.mkdir()
    original = output / "previous.npz"
    original.write_bytes(b"previous")
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--input-dir", str(raw), "--out-dir", str(output),
                                      "--sample-every", "24", "--degradation-profiles", "natural"])
    with pytest.raises(SystemExit) as exc:
        prepare_data.main()
    assert exc.value.code == 2
    assert "format changed" in capsys.readouterr().err
    assert list(output.iterdir()) == [original] and original.read_bytes() == b"previous"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_sample_original_pq_timestamps_precision_and_metadata(tmp_path):
    src = tmp_path / "検証.mkv"
    codes = np.full((5, 96, 96), 512, "<u2")
    codes[:, :64] = np.array([64, 100, 573, 640, 723])[:, None, None]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", "96x64",
         "-framerate", "24", "-i", "-", "-vf",
         "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv",
         "-c:v", "ffv1", "-color_primaries", "bt2020",
         "-colorspace", "bt2020nc", "-color_trc", "smpte2084", "-color_range", "tv", str(src)],
        input=codes.tobytes(), check=True, timeout=20,
    )
    assert _prepare_video(src, tmp_path, 2, 1000.0, ["natural", "night"], 1) == 6
    actual = []
    for file in sorted(tmp_path.glob("*natural*.npz")):
        with np.load(file, allow_pickle=False) as sample:
            actual.append((int(sample["source_frame"]), float(sample["hdr_linear"].mean(dtype=np.float64))))
    assert [index for index, _ in actual] == [0, 2, 4]
    np.testing.assert_allclose([value for _, value in actual], [0, 0.203, 1], atol=0.006)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_half_exr_roundtrip_preserves_rgb_layout_and_superwhite(tmp_path):
    path = tmp_path / "色 #1.exr"
    rgb = np.full((48, 63, 3), [0.1875, 0.75, 1.25], np.float32)
    rgb[:12, :12] = [1, 0.0625, 0.25]
    _write_exr(path, rgb)
    # Request the decoder's native planes. A swscale conversion to another
    # float format can clip superwhite values to 1 on some FFmpeg builds.
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-"], timeout=10)
    # ffprobe and ffmpeg can be from different releases. Older decoders
    # return float32 for half EXR, newer ones preserve native float16.
    dtype = {rgb.size * 2: "<f2", rgb.size * 4: "<f4"}[len(raw)]
    decoded = np.frombuffer(raw, dtype=dtype).reshape(3, 48, 63)[[2, 0, 1]].transpose(1, 2, 0)
    np.testing.assert_allclose(decoded, rgb, atol=0.0005)


def test_review_is_fixed_exposure_and_handles_resized_outputs():
    linear = np.full((64, 48, 3), 0.203, np.float32)
    preview = tone_map_linear_preview(linear)
    linear[:40] = 1.0
    np.testing.assert_array_equal(preview[40:], tone_map_linear_preview(linear)[40:])
    row = compute_frame_metrics(preview[::2, ::2], preview)
    assert row["mean_luma_gain"] == 0 and row["mean_chroma_delta"] == 0
    for raw in ("nan", "inf", "-1"):
        with pytest.raises(ValueError):
            parse_times(raw)


def test_large_frame_sampling_matches_full_image_score():
    import random

    from sdr2hdr.dataset import _crop_importance, random_crop_pair

    rng = np.random.default_rng(70)
    sdr = rng.random((383, 511, 3), dtype=np.float32)
    hdr = rng.random(sdr.shape, dtype=np.float32)
    hdr[:150, 320:] = 1
    score = _crop_importance(sdr, hdr)
    for seed in range(12):
        r = random.Random(seed)
        locations = [(r.randint(0, 383 - 64), r.randint(0, 511 - 64)) for _ in range(6)]
        top, left = max(locations, key=lambda pos: score[pos[0]:pos[0]+64, pos[1]:pos[1]+64].mean())
        actual_sdr, actual_hdr = random_crop_pair(sdr, hdr, 64, random.Random(seed))
        np.testing.assert_array_equal(actual_sdr, sdr[top:top+64, left:left+64])
        np.testing.assert_array_equal(actual_hdr, hdr[top:top+64, left:left+64])


def test_validation_patch_does_not_retain_full_frame_storage(tmp_path):
    image = np.full((512, 1024, 3), 0.5, np.float16)
    np.savez(tmp_path / "still.npz", sdr_linear=image, hdr_linear=image)
    sample = HDRSDRPairDataset(tmp_path, patch_size=64, training=False)[0]
    for key in ("sdr_linear", "hdr_linear"):
        tensor = sample[key]
        assert tensor.is_contiguous()
        assert tensor.untyped_storage().nbytes() == 3 * 64 * 64 * 4


def test_resume_signature_tracks_split_and_array_contents(tmp_path):
    from scripts.train import _split_signature

    paths = [tmp_path / "first.npz", tmp_path / "second.npz"]
    for path in paths:
        np.savez(path, hdr_linear=np.zeros((2, 2), np.float32))
    original = _split_signature(paths, [1])
    assert original != _split_signature(paths, [0])
    np.savez(paths[0], hdr_linear=np.ones((2, 2), np.float32))
    assert original != _split_signature(paths, [1])


@pytest.mark.parametrize("peak", [np.nan, -1, 0, 10001, 4000, [1000, 1000]])
def test_training_rejects_incompatible_normalization(tmp_path, peak):
    from scripts.train import _split_signature

    paths = [tmp_path / "a.npz", tmp_path / "b.npz"]
    np.savez(paths[0], peak_nits=1000)
    np.savez(paths[1], peak_nits=peak)
    with pytest.raises(ValueError, match="peak_nits"):
        _split_signature(paths, [1])


@pytest.mark.parametrize("change", ["input", "sample"])
def test_data_preparation_checks_entire_batch_before_replacement(tmp_path, monkeypatch, change):
    from scripts import prepare_data

    src, out = tmp_path / "sources", tmp_path / "samples"
    src.mkdir()
    out.mkdir()
    (src / "clip.mkv").write_bytes(b"old")
    (out / "first.npz").write_bytes(b"known-good")

    def prepare(path, staging, *args):
        (staging / "first.npz").write_bytes(b"new")
        (staging / "second.npz").write_bytes(b"new")
        changed = path if change == "input" else out / "second.npz"
        changed.write_bytes(b"concurrent")
        return 2

    monkeypatch.setattr(prepare_data, "_prepare_video", prepare)
    monkeypatch.setattr(sys, "argv", ["prepare", "--input-dir", str(src), "--out-dir", str(out)])
    with pytest.raises(SystemExit):
        prepare_data.main()
    assert (out / "first.npz").read_bytes() == b"known-good"
    if change == "sample":
        assert (out / "second.npz").read_bytes() == b"concurrent"
    else:
        assert not (out / "second.npz").exists()
