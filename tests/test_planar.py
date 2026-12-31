"""Reference values for direct Y'CbCr conversion, before the SDR EOTF."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from sdr2hdr._planar import Planar420, supports_planar
from sdr2hdr.io import VideoInfo, yuv_matrix


def _info(**kwargs):
    return replace(VideoInfo(12, 8, 24, 1, "yuv420p", None, "progressive", color_space="bt709"), **kwargs)


@pytest.mark.parametrize("pix,depth", [
    ("yuv420p", 8), ("yuv420p10le", 10), ("yuv420p12le", 12), ("yuv420p16le", 16),
])
@pytest.mark.parametrize("full", [False, True])
def test_planar_black_white_neutral_and_fractional_codes(pix, depth, full):
    converter = Planar420(_info(pix_fmt=pix, color_range="pc" if full else "tv"))
    step = 1 << (depth - 8)
    frame = np.full((12, 12), 128 * step, np.uint8 if depth == 8 else np.uint16)
    black, white = (0, 2**depth - 1) if full else (16 * step, 235 * step)
    frame[:2] = black
    frame[2:4] = white
    frame[4:8] = black + 35 * step + 1
    bgr = converter.bgr16(frame)
    np.testing.assert_array_equal(bgr[:2], 0)
    np.testing.assert_array_equal(bgr[2:4], 65535)
    np.testing.assert_allclose(bgr[4:], 65535 * (35 * step + 1) / (white - black), atol=0.51)


@pytest.mark.parametrize("matrix,kr,kb", [
    ("bt709", 0.2126, 0.0722), ("smpte170m", 0.299, 0.114), ("bt2020nc", 0.2627, 0.0593),
])
def test_matrix_and_uv_order(matrix, kr, kb):
    raw = np.full((12, 12), 100, np.uint8)
    raw[8:10] = 119
    raw[10:] = 172
    y, cb, cr = 84 / 219, -9 / 224, 44 / 224
    b = y + 2 * (1 - kb) * cb
    r = y + 2 * (1 - kr) * cr
    g = (y - kr * r - kb * b) / (1 - kr - kb)
    out = Planar420(_info(color_space=matrix)).bgr16(raw)
    np.testing.assert_allclose(out[0, 0] / 65535, [b, g, r], atol=1 / 65535)


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
def test_planar_saturates_after_matrix_and_preserves_input(depth):
    # At top-left chroma sites no interpolation is necessary. Exercise both
    # sides of the video range, including values outside displayable RGB.
    info = _info(width=128, height=36, pix_fmt="yuv420p" if depth == 8 else f"yuv420p{depth}le",
                 chroma_location="topleft")
    raw = np.random.default_rng(5).integers(0, 1 << depth, (54, 128),
                                            dtype=np.uint8 if depth == 8 else np.uint16)
    raw.setflags(write=False)
    result = Planar420(info).bgr16(raw)
    assert result.dtype == np.uint16
    step = 1 << (depth - 8)
    y = (raw[:36:2, ::2].astype(float) / step - 16) / 219
    cb, cr = (raw[36:].reshape(2, 18, 64).astype(float) / step - 128) / 224
    b, r = y + 1.8556 * cb, y + 1.5748 * cr
    g = (y - .0722 * b - .2126 * r) / .7152
    expected = np.clip(np.stack([b, g, r], axis=-1), 0, 1) * 65535
    np.testing.assert_allclose(result[::2, ::2], expected, rtol=0, atol=.52)


def test_chroma_location_and_unsupported_layouts():
    raw = np.full((12, 12), 128, np.uint8)
    raw[8:10].reshape(4, 6)[:, 2] += 40
    left = Planar420(_info(chroma_location="left")).bgr16(raw)
    center = Planar420(_info(chroma_location="center")).bgr16(raw)
    assert left[2, 4, 0] > center[2, 4, 0] == center[2, 5, 0] > left[2, 5, 0]
    assert yuv_matrix(_info(color_primaries="bt2020", color_space=None)) == "bt2020"
    for info in (_info(width=11), _info(field_order="tt"), _info(rotation=90), _info(pix_fmt="nv12")):
        assert not supports_planar(info)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("location", ["left", "center", "topleft", "bottom"])
def test_cpu_gpu_chroma_phase_and_range_agree(location):
    info = _info(width=268, height=130, pix_fmt="yuv420p10le", chroma_location=location)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 1024, size=(195, 268), dtype=np.uint16)
    numpy_rgb = Planar420(info).bgr16(x)[..., ::-1] / 65535
    gpu_rgb = Planar420(info, cuda=True).rgb_tensor(x).clamp_(0, 1).cpu().numpy()
    np.testing.assert_allclose(gpu_rgb, numpy_rgb, atol=5e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.__version__.startswith("2.14."),
                    reason="Optional CUDA kernel launcher unavailable")
@pytest.mark.parametrize("depth", [8, 10, 12, 16])
@pytest.mark.parametrize("location", ["left", "center", "topleft", "top", "bottomleft", "bottom"])
def test_fused_unpack_keeps_exact_quarter_samples_at_uhd_width(depth, location):
    # A normalized float32 grid can be off by >20 RGB16 codes at this width.
    from sdr2hdr._cuda_pack import _compile

    try:
        _compile(torch.cuda.current_device(), "_pack.cu", "convert")
    except (AttributeError, OSError, RuntimeError) as exc:
        pytest.skip(f"NVRTC unavailable ({type(exc).__name__})")
    info = _info(width=3840, height=14, pix_fmt="yuv420p" if depth == 8 else f"yuv420p{depth}le",
                 chroma_location=location, color_range="pc" if depth in (8, 16) else "tv")
    x = np.random.default_rng(317).integers(0, 1 << depth, size=(21, 3840),
                                            dtype=np.uint8 if depth == 8 else np.uint16)
    converter = Planar420(info, cuda=True, fused=True)
    assert converter.unpack is not None
    actual = converter.rgb_tensor(x).clamp_(0, 1).cpu().numpy()
    np.testing.assert_allclose(actual * 65535, Planar420(info).bgr16(x)[..., ::-1], atol=0.55, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_unsuitable_unpack_kernel_falls_back_to_pytorch(monkeypatch):
    from sdr2hdr import _cuda_pack

    def corrupt(**kwargs):
        kwargs["args"][-1].zero_()

    monkeypatch.setattr(_cuda_pack, "_compile", lambda *args: corrupt)
    info = _info(width=18, height=14)
    x = np.arange(21 * 18, dtype=np.int32).astype(np.uint8).reshape(21, 18)
    converter = Planar420(info, cuda=True, fused=True)
    assert converter.unpack is None
    torch.testing.assert_close(converter.rgb_tensor(x), Planar420(info, cuda=True).rgb_tensor(x))
