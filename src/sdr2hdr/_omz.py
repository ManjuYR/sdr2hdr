"""Load the exact Open Model Zoo SR graphs and weights, including offline caches."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from sdr2hdr.files import publish_new

# Sizes and SHA-384 from openvinotoolkit/open_model_zoo, models/intel/
# single-image-super-resolution-{1032,1033}/model.yml. Only download FP16.
_BASE = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1"
_MANIFEST = {
    ("1032", "FP32", "xml"): (78485,
        "4f355965e070341e1f1df5b954213e0ecca5d43faf8a0c9770efdf04c7442c88fb0aaeb825fc8091b30f0a674c808446"),
    ("1032", "FP32", "bin"): (119436,
        "ec5a759c2d43eebf679040638ad765bc6ce5c16253421ddeb8acafd1ab6c8cb406f9f85b274771d9f670efc3d824e926"),
    ("1032", "FP16", "xml"): (91475,
        "7b9f3995adf3a713295de26ff2a77b4375dc27975d44abf45e88d2bd2fede1cdcbdd04ee108e5845ed776cb0fd72d37d"),
    ("1032", "FP16", "bin"): (59762,
        "4cee28140fe9e171c023690dec8376eff8937d7cae39998ebcad317b96268fa8c9e8ec226af088ea45a7664a920a7d92"),
    ("1033", "FP32", "xml"): (55094,
        "04ae81d3d67f1a489890328f187cb571d6530a7f9788c03c46a81a1f4cef7dc6350f3baedab8b49e9c17ae3860fbb5a7"),
    ("1033", "FP32", "bin"): (121780,
        "ba809c5bcdf67287975b31efaf20c65a91e7697eb557614d4b695a4ce5fbb7b8a273923caa28de5b2f6a6b0b77cb5d9e"),
    ("1033", "FP16", "xml"): (67003,
        "1ca894012bb7c8c9d7a6402d243535acea330c072b6330b6360f13594261c3ac5486fc926ddf266917cbd86288022237"),
    ("1033", "FP16", "bin"): (60938,
        "a944b9287810c9d054a1fe7614f6e827fca275c956c1c0e1f32e17bb1daf9a32463bbc1a13f6f2dca1c8b9ccb0334795"),
}


def _verify(data: bytes, size: int, digest: str, path: Path) -> bytes:
    if len(data) != size or hashlib.sha384(data).hexdigest() != digest:
        raise ValueError(f"Invalid Open Model Zoo file (size/SHA-384): {path}. Check the model cache.")
    return data


def _read_part(model_id: str, precision: str, extension: str, path: Path) -> bytes:
    size, digest = _MANIFEST[model_id, precision, extension]
    if path.is_file():
        with path.open("rb") as handle:
            return _verify(handle.read(size + 1), size, digest, path)
    url = f"{_BASE}/{path.stem}/{precision}/{path.name}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = _verify(response.read(size + 1), size, digest, path)
    except OSError as exc:
        raise ValueError(f"Could not fetch {url}. For offline use install the verified file at {path}.") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    # Readers only ever see complete files, including during concurrent installs.
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        try:
            publish_new(temp, path)
        except FileExistsError:
            # Another installer won the race. Keep its file intact, and
            # accept that copy only if it passes the same manifest checks.
            with path.open("rb") as current:
                return _verify(current.read(size + 1), size, digest, path)
    finally:
        temp.unlink(missing_ok=True)
    return data


def load_model(model_id: str) -> tuple[bytes, bytes]:
    """Verify the very bytes passed to OpenVINO, without reopening either file."""
    root = Path(os.getenv("SDR2HDR_INTEL_MODELS_DIR") or Path.home() / ".cache" / "sdr2hdr" / "intel_models")
    name = f"single-image-super-resolution-{model_id}"
    base = root / "intel" / name
    precision = next((p for p in ("FP16", "FP32")
                      if all((base / p / f"{name}.{ext}").is_file() for ext in ("xml", "bin"))), "FP16")
    xml = _read_part(model_id, precision, "xml", base / precision / f"{name}.xml")
    weights = _read_part(model_id, precision, "bin", base / precision / f"{name}.bin")
    return xml, weights
