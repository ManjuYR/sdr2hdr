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
