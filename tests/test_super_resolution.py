import hashlib
import io
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from sdr2hdr import _omz, intel_video
from sdr2hdr.intel_video import OpenVINOUpscaler
from sdr2hdr.rtx_video import _pack_rgb10, _unpack_rgb10


@pytest.mark.skipif(not hasattr(torch, "uint16") or not hasattr(torch, "uint32"),
                    reason="The RTX high-depth path requires uint16 and uint32 support")
def test_rgb10a2_channel_order_and_precision():
    bgr = torch.tensor([[[65535, 32768, 0], [0, 0, 65535]]], dtype=torch.uint16)
    words = _pack_rgb10(bgr)
    assert words.tolist() == [[0xC0000000 | 1023 << 20 | 512 << 10, 0xC00003FF]]
    assert words.dtype == torch.uint32 and words.is_contiguous()
    torch.testing.assert_close(_unpack_rgb10(words), bgr.float().flip(-1) / 65535, atol=0.5 / 1023, rtol=0)


@pytest.fixture
def model_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SDR2HDR_INTEL_MODELS_DIR", str(tmp_path))
    for ext in ("bin", "xml"):
        data = ext.encode()
        monkeypatch.setitem(_omz._MANIFEST, ("1032", "FP16", ext), (len(data), hashlib.sha384(data).hexdigest()))
    return tmp_path


def test_install_pair_and_read_verified_bytes_offline(model_cache, monkeypatch):
    def download(url, timeout):
        assert url.startswith("https://storage.openvinotoolkit.org/") and timeout > 0
        return io.BytesIO(url[-3:].encode())

    monkeypatch.setattr(_omz.urllib.request, "urlopen", download)
    expected = (b"xml", b"bin")
    assert _omz.load_model("1032") == expected
    assert len([p for p in model_cache.rglob("*") if p.is_file()]) == 2
    monkeypatch.setattr(_omz.urllib.request, "urlopen", lambda *a, **k: pytest.fail("Offline cache miss"))
    assert _omz.load_model("1032") == expected
    next(model_cache.rglob("*.bin")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-384"):
        _omz.load_model("1032")


def test_unverified_download_never_published(model_cache, monkeypatch):
    monkeypatch.setattr(_omz.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"xml-junk"))
    with pytest.raises(ValueError, match="SHA-384"):
        _omz.load_model("1032")
    assert not list(model_cache.rglob("*"))


def test_concurrent_model_cache_creation_does_not_overwrite_another_file(model_cache, monkeypatch):
    def concurrent_install(url, timeout):
        path = model_cache / "intel" / "single-image-super-resolution-1032" / "FP16" / url.split("/")[-1]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"bad")
        return io.BytesIO(b"xml")

    monkeypatch.setattr(_omz.urllib.request, "urlopen", concurrent_install)
    with pytest.raises(ValueError, match="SHA-384"):
        _omz.load_model("1032")
    assert next(model_cache.rglob("*.xml")).read_bytes() == b"bad"


def test_infer_uses_bgr_255_and_native_bicubic():
    class FakeRequest:
        def __init__(self):
            self.inputs = {key: np.empty(shape, np.float32) for key, shape in (
                ("0", (1, 3, 4, 6)), ("1", (1, 3, 12, 18))
            )}

        def get_tensor(self, key):
            return SimpleNamespace(data=self.inputs[key])

        def infer(self, **kwargs):
            pass

        def get_output_tensor(self):
            return SimpleNamespace(data=self.inputs["1"] / 255)

    obj = object.__new__(OpenVINOUpscaler)
    obj._scale, obj._request = 3, FakeRequest()
    image = np.full((4, 6, 3), [17, 128, 238], np.float32)
    result = obj._infer(image)
    np.testing.assert_allclose(obj._request.inputs["0"][0, :, 1, 2], [17, 128, 238])
    np.testing.assert_allclose(result[0, 0] * 255, [17, 128, 238], atol=0.001)


@pytest.mark.parametrize("scale,shape", [(4, (78, 62)), (3, (74, 58)), (4, (156, 124)), (3, (117, 93))])
def test_sr_tiles_keep_sampling_phase_and_high_bit_depth(monkeypatch, scale, shape):
    obj = object.__new__(OpenVINOUpscaler)
    obj._width, obj._height = shape
    obj._scale = scale
    obj._compile = lambda h, w: None
    obj._infer = lambda tile: cv2.resize(tile / 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    src = np.random.default_rng(42).integers(0, 256, size=(31, 39, 3), dtype=np.uint8)
    ref = obj._upscale_bgr(src)
    monkeypatch.setattr(intel_video, "_TILE", 16)
    result = obj.upscale_tensor(src.astype(np.uint16) * 257).numpy()
    assert result.shape == (shape[1], shape[0], 3)
    np.testing.assert_allclose(result[..., ::-1], ref, atol=0.0001)


@pytest.mark.parametrize("model", ["sr-1032", "sr-1033"])
def test_local_openvino_models_when_available(model, monkeypatch):
    root = os.getenv("SDR2HDR_INTEL_MODELS_DIR")
    name = "single-image-super-resolution-" + model[-4:]
    if not root or not all((Path(root) / "intel" / name / "FP16" / f"{name}.{ext}").is_file()
                           for ext in ("xml", "bin")):
        pytest.skip("Set SDR2HDR_INTEL_MODELS_DIR to verified local OMZ fixtures")
    pytest.importorskip("openvino")
    monkeypatch.setattr(_omz.urllib.request, "urlopen", lambda *a, **k: pytest.fail("Network access"))
    with OpenVINOUpscaler(138, 82, model, "CPU") as sr:
        source = np.full((41, 69, 3), [25, 128, 240], np.uint8)
        out = sr.upscale_tensor(source).numpy()
        np.testing.assert_allclose(out * 255, np.broadcast_to([240, 128, 25], out.shape), atol=1)
        request = sr._request
        sr.upscale(source)
        assert request is sr._request
    assert sr._request is None
