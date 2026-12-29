"""Signal expectations are independent of the processor's own probe and preview."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from sdr2hdr.ai import TorchMapEnhancer
from sdr2hdr.app import ConversionRequest, build_request_config
from sdr2hdr.color import (
    REC709_TO_REC2020,
    decode_bgr,
    fit_rec2020,
    infer_sdr_eotf,
    linear_to_pq,
    pq_to_nits,
    rgb_matrix,
    yuv420p10_planes,
)
from sdr2hdr.core import ProcessorConfig, SDRToHDRProcessor
from sdr2hdr.masks import compute_luma


def test_display_p3_gamut_mapping_preserves_luminance_and_chroma_direction():
    p3 = np.array([[1, 0, 0], [0, 1, 1], [.7, .4, .2], [1, 1, 1], [0, 0, 0]], np.float32)
    raw = p3 @ rgb_matrix("smpte432", "bt2020").T
    assert raw[0, 2] < 0 and raw[1, 2] > 1
    fitted = fit_rec2020(raw)
    assert fitted.min() >= 0 and fitted.max() <= 1
    np.testing.assert_array_equal(fitted[2:], raw[2:])
    luma = np.array([.2627, .6780, .0593])
    center = raw @ luma
    np.testing.assert_allclose(fitted @ luma, center, atol=2e-7)
    # Neutral-axis compression scales all three deviations equally.
    factors = (fitted[:2] - center[:2, None]) / (raw[:2] - center[:2, None])
    np.testing.assert_allclose(np.ptp(factors, axis=1), 0, atol=1e-6)
    np.testing.assert_allclose(fit_rec2020(torch.from_numpy(raw)).numpy(), fitted, atol=1e-7)


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu", "cuda"])
def test_p3_cyan_never_reports_more_than_mastering_peak(backend):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    processor = SDRToHDRProcessor(ProcessorConfig(
        input_primaries="smpte432", backend=backend, peak_nits=800, diffuse_white_nits=None, dither_strength=0,
    ))
    cyan = np.full((64, 96, 3), [255, 255, 0], dtype=np.uint8)
    output = processor.process_frame(cyan)
    assert processor.get_measured_max_cll() == (800, 800)
    assert pq_to_nits(output.astype(float) / 65535).max() == pytest.approx(800, abs=.12)


@pytest.mark.parametrize("tag,power", [("linear", 1.0), ("bt470m", 2.2), ("bt470bg", 2.8), ("bt709", 2.4)])
def test_tagged_eotfs_match_on_numpy_and_torch(tag, power):
    eotf = infer_sdr_eotf(tag, rgb=True)
    p = SDRToHDRProcessor(ProcessorConfig(input_eotf=eotf, backend="torch-cpu"))
    bgr = np.array([[[255, 127, 12]]], dtype=np.uint8)
    expected = (bgr[..., ::-1] / 255.0) ** power
    np.testing.assert_allclose(decode_bgr(bgr, eotf), expected, atol=1e-7)
    np.testing.assert_allclose(p._torch_decode_to_linear(p._tensor_from_bgr(bgr)).numpy(), expected, atol=1e-7)


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
def test_untagged_frame_default_matches_srgb_without_changing_the_config(backend):
    frame = np.full((48, 64, 3), [80, 128, 170], dtype=np.uint8)
    config = ProcessorConfig(backend=backend, dither_strength=0)
    auto = SDRToHDRProcessor(config)
    srgb = SDRToHDRProcessor(ProcessorConfig(backend=backend, dither_strength=0, input_eotf="srgb"))
    assert config.input_eotf == "auto"
    np.testing.assert_array_equal(auto.process_frame(frame), srgb.process_frame(frame))


def test_auto_transfer_avoids_guessing_a_camera_log_curve():
    assert infer_sdr_eotf("iec61966-2-1", False) == "srgb"
    assert infer_sdr_eotf("unspecified", True) == "srgb"
    assert infer_sdr_eotf(None, False) == "bt1886"
    with pytest.raises(ValueError, match="log100"):
        infer_sdr_eotf("log100", False)


def test_colour_reference_values():
    np.testing.assert_allclose(compute_luma(np.eye(3)[None, ...]), [[0.2126, 0.7152, 0.0722]])
    np.testing.assert_allclose(REC709_TO_REC2020, [
        [0.627404, 0.329283, 0.043313],
        [0.069097, 0.919540, 0.011362],
        [0.016391, 0.088013, 0.895595],
    ], atol=6e-7)
    for name in ("smpte170m", "bt470bg", "bt2020", "smpte432"):
        np.testing.assert_allclose(rgb_matrix(name, "bt2020").sum(axis=1), 1.0, atol=1e-7)
    samples = np.array([0, 0.0001, 1, 100, 203, 1000, 10000], np.float64)
    pq = linear_to_pq(samples / 10000, 10000)
    np.testing.assert_allclose(pq, [0.00000073, 0.001667, 0.149946, 0.508078, 0.580689, 0.751827, 1.0], atol=1e-6)
    np.testing.assert_allclose(pq_to_nits(pq), samples, atol=1e-7)
    assert linear_to_pq(np.array([5.0]), 800)[0] == pytest.approx(0.727525, abs=1e-6)


def test_limited_range_matrix_and_chroma_phase():
    for color, y, u, v in (
        ((0, 0, 0), 64, 512, 512),
        ((1, 1, 1), 940, 512, 512),
        ((1, 0, 0), 294, 387, 960),
        ((0, 0, 1), 116, 960, 476),
    ):
        frame = np.full((4, 6, 3), color, np.float32)
        actual = yuv420p10_planes(frame)
        assert [a.shape for a in actual] == [(4, 6), (2, 3), (2, 3)]
        for plane, code in zip(actual, (y, u, v)):
            np.testing.assert_array_equal(plane, code)
    frame = np.zeros((2, 6, 3), np.float32)
    frame[0, 2, 2] = 1
    _, cb, _ = yuv420p10_planes(frame)
    np.testing.assert_array_equal(cb, [[512, 624, 512]])
    with pytest.raises(ValueError):
        yuv420p10_planes(frame[:, :3])


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
@pytest.mark.parametrize("preset", ["poc", "portrait", "balanced", "high"])
def test_reference_preserves_flat_patch_after_black_and_cut(backend, preset):
    config = build_request_config(ConversionRequest("in", "out", preset=preset, backend=backend,
                                                    tone="reference", input_eotf="bt1886"))[0]
    config.dither_strength = 0
    processor = SDRToHDRProcessor(config)
    for level in (0, 128, 255, 255, 0, 32, 235, 235):
        raw = np.full((80, 160, 3), level, dtype=np.uint8)
        nits = pq_to_nits(processor.process_frame(raw).astype(np.float64) / 65535)
        np.testing.assert_allclose(nits, 203 * (level / 255) ** 2.4, atol=0.05)
    assert processor.get_measured_max_cll() == (203, 203)


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
def test_maxfall_is_peak_of_frame_means_not_mean_of_sequence_or_pq(backend):
    p = SDRToHDRProcessor(ProcessorConfig(backend=backend, diffuse_white_nits=203, detail_boost=0,
                                         highlight_boost=0, adaptive_highlight=False, ai_strength=0))
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    p.process_frame(frame)
    assert p.get_measured_max_cll() == (0, 0)
    frame[:, :32, 2] = 255
    p.process_frame(frame)
    p.process_frame(np.zeros_like(frame))
    # Half black and half pure Rec.709 red -> maxRGB=0.627404, mean=0.313702.
    assert p.get_measured_max_cll() == (127, 64)


def test_subsampled_analysis_preserves_source_detail_and_dither_is_static():
    frame = np.repeat(np.array([50, 180] * 160, np.uint8)[None, :, None], 3, 2).repeat(128, 0)
    config = ProcessorConfig(backend="numpy", diffuse_white_nits=203, processing_scale=0.5)
    p = SDRToHDRProcessor(config)
    first = p.process_frame(frame)
    np.testing.assert_array_equal(first, p.process_frame(frame))
    np.testing.assert_allclose(first[..., 0], first[..., 1], atol=1)
    np.testing.assert_allclose(first[..., 1], first[..., 2], atol=1)
    assert np.mean(first[:, 1::2].astype(float) - first[:, ::2]) > 15000


def test_high_bit_depth_input_is_not_rounded_to_eight_bits():
    p = SDRToHDRProcessor(ProcessorConfig(backend="numpy", dither_strength=0, diffuse_white_nits=203))
    frame = np.full((64, 64, 3), 32768, dtype=np.uint16)
    frame[:, 32:] += 64
    out = p.process_frame(frame)
    assert out[32, 48, 0] > out[32, 16, 0]


@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
@pytest.mark.parametrize("background", [35, 140])
def test_reference_highlights_respect_edges_and_follow_a_small_light(backend, background):
    config = ProcessorConfig(backend=backend, dither_strength=0, input_eotf="bt1886", diffuse_white_nits=203,
                             ai_strength=0, detail_boost=0, processing_scale=0.85)
    proc = SDRToHDRProcessor(config)
    h, w = 216, 384
    # A small change in alignment with the analysis grid used to cause
    # bright bands along the edge of an otherwise flat white wall.
    for x in (187, 192, 195):
        step = np.full((h, w, 3), background, np.uint8)
        step[:, x:] = 225
        output = pq_to_nits(proc.process_frame(step).astype(np.float64) / 65535)
        np.testing.assert_allclose(output[:, x:], 203 * (225 / 255) ** 2.4, atol=0.08)
    peaks = []
    for x in (95, 117, 135, 155):
        frame = np.full((h, w, 3), background, np.uint8)
        frame[88:100, x:x + 12] = 240
        output = pq_to_nits(proc.process_frame(frame).astype(np.float64) / 65535)
        peaks.append(output[88:100, x:x + 12].mean())
        assert abs(output[94, x - 14, 0] - 203 * (background / 255) ** 2.4) < 0.5
    assert min(peaks) > 203
    assert np.ptp(peaks) < 10


@pytest.mark.parametrize("bad", [np.empty((16, 16)), np.zeros((20, 20, 4), np.uint8),
                                  np.empty((0, 20, 3), np.uint8), np.zeros((2, 2, 3), float)])
def test_bad_bgr_shape_or_dtype(bad):
    with pytest.raises(ValueError):
        SDRToHDRProcessor(ProcessorConfig(backend="numpy")).process_frame(bad)


def test_tensor_entry_handles_nonfinite_and_hwc_layout():
    cfg = ProcessorConfig(backend="torch-cpu", dither_strength=0)
    frame = torch.zeros(64, 64, 3)
    frame[0, 0] = torch.tensor([float("nan"), float("-inf"), float("inf")])
    p = SDRToHDRProcessor(cfg)
    actual = p.process_frame_tensor(frame)
    assert actual[0, 0, 2] > actual[0, 0, 1]
    assert np.max(actual[1:]) == 0
    with pytest.raises(ValueError):
        p.process_frame_tensor(frame.permute(2, 0, 1))


def test_unsupported_torch_reports_missing_model_api(monkeypatch):
    monkeypatch.delattr(torch.jit, "load", raising=False)
    with pytest.raises(RuntimeError, match="torch.jit.load"):
        TorchMapEnhancer("unused.pt")


@pytest.mark.parametrize("layout", ["volume", "view"])
def test_external_model_keeps_its_weight_layout(tmp_path, layout):
    class CustomModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv3d(3, 3, 1) if layout == "volume" else torch.nn.Conv2d(3, 3, 3)

        def forward(self, frame):
            if layout == "volume":
                return self.conv(frame.unsqueeze(2)).squeeze(2)
            return frame.view(-1).view_as(frame) * self.conv.weight.view(-1)[0]

    path = tmp_path / "enhancement_model_reuse_v1.pt"
    model = CustomModel().eval()
    sample = torch.ones(1, 3, 64, 80)
    torch.jit.save(torch.jit.trace(model, sample), str(path))
    enhancer = TorchMapEnhancer(str(path), inference_scale=1)
    assert not enhancer.bundled
    with torch.inference_mode():
        torch.testing.assert_close(enhancer._run_model(sample.contiguous(memory_format=torch.channels_last)),
                                   model(sample))


@pytest.mark.parametrize("tone,y,spread", [("vivid", 0.45, 0.38), ("reference", 0.58, 0.32)])
@pytest.mark.parametrize("backend", ["numpy", "torch-cpu"])
def test_isoluminant_colour_cut_drops_old_gain(tone, y, spread, backend):
    def create(colour):
        # Use opposite hue directions with the same Rec.709 Y and max-min.
        k = np.array(colour, np.float32)
        grid = np.full((96, 192, 1), y, np.float32)
        if tone == "reference":
            grid[::8, ::6] = 0.85
        rgb = grid + spread * (k - k @ np.array([0.2126, 0.7152, 0.0722], np.float32))
        assert rgb.min() >= 0 and rgb.max() <= 1
        return np.rint(rgb[..., ::-1] * 65535).astype(np.uint16)

    cfg = build_request_config(ConversionRequest("a", "b", backend=backend, input_eotf="linear",
                                                tone=tone, ai_strength=0))[0]
    first, second = create([1.0, 0.45, 0.0]), create([0.0, 0.7, 1.0])
    sequence = SDRToHDRProcessor(cfg)
    sequence.process_frame(first)
    expected = SDRToHDRProcessor(cfg).process_frame(second)
    np.testing.assert_array_equal(sequence.process_frame(second), expected)


@pytest.mark.parametrize("shape", [(360, 640), (19, 31), (213, 357)])
def test_mps_pooling_math_on_cpu_averages_all_rows(monkeypatch, shape):
    # Explicit simulation of the MPS branch. No Apple GPU is required.
    processor = SDRToHDRProcessor(ProcessorConfig(backend="torch-cpu"))
    monkeypatch.setattr(SDRToHDRProcessor, "_is_mps", property(lambda self: True))
    frame = torch.rand(shape, generator=torch.Generator().manual_seed(123))
    if shape == (360, 640):
        frame.fill_(0.01)
        for y in range(32):
            row = int((y + 0.5) * 360 / 32 - 0.5)
            frame[row:row + 2] = 0.86
    for image in (frame, frame.roll(2, dims=0)):
        expected = torch.nn.functional.adaptive_avg_pool2d(image[None, None], 32)[0, 0]
        torch.testing.assert_close(processor._torch_downsample(image), expected, rtol=1e-5, atol=5e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("white,dither", [(None, 0.0), (203.0, 0.8)])
def test_fused_cuda_matches_all_three_planes_and_measurement(white, dither):
    from sdr2hdr._cuda_pack import prepare_packer

    if not torch.__version__.startswith("2.14.") or not torch.version.cuda:
        pytest.skip("Optional torch 2.14 CUDA compiler required")
    config = ProcessorConfig(backend="cuda", output_yuv420=True, peak_nits=800.0,
                             diffuse_white_nits=white, dither_strength=dither)
    eager, fused = SDRToHDRProcessor(config), SDRToHDRProcessor(config)
    messages = []
    fused.cuda_packer = prepare_packer(fused, messages.append)
    if fused.cuda_packer is None and any("unavailable" in s for s in messages):
        pytest.skip("NVRTC unavailable")
    assert fused.cuda_packer is not None, messages
    generator = torch.Generator(device="cuda").manual_seed(521)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(side):
        for h, w in [(2, 2), (2, 130), (38, 2), (74, 110), (360, 640)]:
            frame = torch.rand((h, w, 3), generator=generator, device="cuda") ** 2.4
            frame[0, 0] = 0
            frame[-1, -1] = 1
            gain = torch.rand((h, w), generator=generator, device="cuda") * 4 if white else torch.ones_like(frame[..., 0])
            assert torch.equal(fused._finish_torch(frame, gain), eager._finish_torch(frame, gain))
        assert fused.get_measured_max_cll() == eager.get_measured_max_cll()
        with pytest.raises(ValueError, match="even"):
            fused.cuda_packer(frame[:3], None)
        with pytest.raises(ValueError, match="contiguous"):
            fused.cuda_packer(frame.transpose(0, 1), None)
        with pytest.raises(ValueError, match="dither"):
            fused.cuda_packer(frame, frame)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_deferred_planar_reads_keep_the_right_input_and_output():
    from sdr2hdr._cuda_graph import FrameGraph
    from sdr2hdr._planar import Planar420
    from sdr2hdr.core import PendingFrame
    from sdr2hdr.io import VideoInfo

    cfg = ProcessorConfig(backend="cuda", output_yuv420=True, ai_strength=0)
    eager, queued = SDRToHDRProcessor(cfg), SDRToHDRProcessor(cfg)
    queued.frame_graph = FrameGraph(lambda _: None)
    planar = Planar420(VideoInfo(320, 192, 24, 11, "yuv420p", None, "progressive"), cuda=True)
    rng = np.random.default_rng(604)
    frames = [rng.integers(16, 236, (288, 320), dtype=np.uint8) for _ in range(11)]
    expected = [eager.process_frame_tensor(planar.rgb_tensor(frame)) for frame in frames]
    pending = [queued.process_frame_tensor(planar.rgb_tensor(frame), defer_readback=True) for frame in frames]
    assert isinstance(pending[-1], PendingFrame)
    # Delay the host reads until every graph replay has overwritten its static output.
    for actual, reference in zip(reversed(pending), reversed(expected)):
        np.testing.assert_array_equal(actual.wait() if isinstance(actual, PendingFrame) else actual, reference)
    assert queued.get_measured_max_cll() == eager.get_measured_max_cll()


def test_shipped_torchscript_model_is_portable_and_strength_blends_residuals():
    model = Path(__file__).parents[1] / "models" / "enhancement_model_reuse_v1.pt"
    enhancer = TorchMapEnhancer(str(model))
    rgb = torch.rand((71, 103, 3), generator=torch.Generator().manual_seed(26))
    maps = []
    for strength in (0.0, 0.25, 1.0):
        maps.append(torch.stack(enhancer.estimate_torch(rgb, strength=strength)))
    assert maps[0].shape == (3, 71, 103)
    assert torch.isfinite(maps[2]).all()
    assert (maps[2] - maps[0]).abs().max() > 0.001
    assert ((maps[1] - maps[0]).abs() <= (maps[2] - maps[0]).abs() + 1e-6).all()


@pytest.mark.parametrize("backend", ["torch-cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
)])
def test_numerical_parity_with_numpy_across_motion_and_cut(backend):
    def make(device):
        return SDRToHDRProcessor(ProcessorConfig(backend=device, processing_scale=0.85, fast_mode=True,
                                                 diffuse_white_nits=203.0, input_eotf="bt1886"))
    ref, other = make("numpy"), make(backend)
    for offset in (8, 16, 80, 88):
        image = np.full((120, 200, 3), (51, 87, 138), np.uint8)
        image[:, offset:offset + 80] = 245
        error = np.abs(ref.process_frame(image).astype(float) - other.process_frame(image)) * (876 / 65535)
        assert np.mean(error) < 0.15
        assert np.quantile(error, 0.99) < 1.5


def test_compensated_chroma_preserves_neutrals_and_limits_pq_leakage():
    # White graphics over saturated BT.709 blue. Upsample with OpenCV as an
    # independent model of a left-sited, bilinear player.
    import cv2

    lin = np.full((20, 34, 3), (0, 0, 1), np.float32)
    lin[5:16, 7:24] = 1
    pq = linear_to_pq(lin @ REC709_TO_REC2020.T, 800)
    x, y = np.meshgrid(np.arange(34, dtype=np.float32) / 2, np.arange(20, dtype=np.float32) / 2 - 0.25)

    def blue_peak(compensate):
        luma, cb, _ = yuv420p10_planes(pq, compensate=compensate)
        cb = cv2.remap(cb, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = (luma - 64) / 876 + (cb - 512) / 896 * 2 * (1 - 0.0593)
        nits = pq_to_nits(b.astype(float))
        assert nits[10, 16] == pytest.approx(800, abs=5)
        return nits.max()

    assert blue_peak(True) < 0.65 * blue_peak(False)
    for shape in [(2, 2, 3), (4, 18, 3), (16, 2, 3)]:
        rgb = np.full(shape, 0.5, np.float32)
        luma, cb, cr = yuv420p10_planes(rgb, compensate=True)
        np.testing.assert_array_equal(luma, 502)
        np.testing.assert_array_equal(cb, 512)
        np.testing.assert_array_equal(cr, 512)


def test_compensated_quantization_agrees_on_cpu():
    rgb = np.random.default_rng(7).uniform(0, 0.8, size=(128, 180, 3)).astype(np.float32)
    for plane, tensor in zip(yuv420p10_planes(rgb, compensate=True),
                             yuv420p10_planes(torch.from_numpy(rgb), compensate=True)):
        error = np.abs(plane - tensor.numpy())
        assert error.max() <= 1 and error.mean() < 0.001


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("tone,precision", [("reference", "fp32"), ("vivid", "fp16")])
def test_cuda_graph_matches_sequential_frames_and_temporal_state(tone, precision):
    from sdr2hdr._cuda_graph import FrameGraph

    model = Path(__file__).parents[1] / "models" / "enhancement_model_reuse_v1.pt"
    cfg = build_request_config(ConversionRequest("in", "out", backend="cuda", tone=tone, ai_strength=0.25))[0]
    cfg.output_yuv420 = True
    enhancer = TorchMapEnhancer(str(model), "cuda", precision=precision)
    assert enhancer.bundled
    eager = SDRToHDRProcessor(cfg, enhancer)
    replay = SDRToHDRProcessor(cfg, enhancer)
    messages = []
    replay.frame_graph = FrameGraph(messages.append)
    held = []
    rng = np.random.default_rng(7)
    for level in [255, 192, 190, 187, 186, 20, 17, 255, 0, 64, 64]:
        frame = rng.integers(0, level + 1, size=(144, 200, 3), dtype=np.uint8)
        output = replay.process_frame(frame)
        expected = eager.process_frame(frame)
        held.append((output, expected.copy()))
        assert replay.get_measured_max_cll() == eager.get_measured_max_cll()
        torch.testing.assert_close(replay.state.prev_scene_t, eager.state.prev_scene_t)
        torch.testing.assert_close(replay.state.prev_gain_small_t, eager.state.prev_gain_small_t)
    assert messages == ["Replaying CUDA graph"]
    for output, expected in held:
        np.testing.assert_array_equal(output, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_capture_failure_keeps_state_and_processes_once(monkeypatch):
    from sdr2hdr._cuda_graph import FrameGraph

    def fail(*args, **kwargs):
        raise RuntimeError("capture unavailable")

    cfg = ProcessorConfig(backend="cuda", output_yuv420=True, ai_strength=0)
    replay, eager = SDRToHDRProcessor(cfg), SDRToHDRProcessor(cfg)
    messages = []
    replay.frame_graph = FrameGraph(messages.append)
    monkeypatch.setattr(torch.cuda, "graph", fail)
    for level in (0, 30, 90, 100, 130, 255):
        x = np.full((96, 160, 3), level, np.uint8)
        np.testing.assert_array_equal(replay.process_frame(x), eager.process_frame(x))
        assert replay.get_measured_max_cll() == eager.get_measured_max_cll()
    assert replay.frame_graph is None and len(messages) == 1


def test_fast_image_pq_against_float64_analytic_curve():
    # Include exact black, subnormal light, several stops beyond peak and a
    # dense linear ramp. The input must stay intact for the caller.
    image = np.geomspace(1e-42, 20, 64 * 256 * 3, dtype=np.float32).reshape(64, 256, 3)
    image[0] = 0
    image[-8:] = np.linspace(0, 5, 256, dtype=np.float32)[None, :, None]
    copy = image.copy()
    expected = linear_to_pq(image.astype(np.float64), 1000, 203)
    actual = linear_to_pq(image, 1000, 203)
    np.testing.assert_array_equal(image, copy)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.01 / 876)
