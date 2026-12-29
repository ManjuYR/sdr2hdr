"""Display-referred SDR decoding and linear-light RGB gamut conversion."""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from sdr2hdr.constants import PQ_C1, PQ_C2, PQ_C3, PQ_M1, PQ_M2, REC2020_LUMA

# CIE xy chromaticities. All of these use a D65 white point.
_PRIMARIES = {
    "bt709": ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
    "bt2020": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
    "bt470bg": ((0.640, 0.330), (0.290, 0.600), (0.150, 0.060)),
    "smpte170m": ((0.630, 0.340), (0.310, 0.595), (0.155, 0.070)),
    "smpte432": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
}


def _rgb_to_xyz(name: str) -> np.ndarray:
    if name == "smpte240m":
        name = "smpte170m"
    if name not in _PRIMARIES:
        raise ValueError(f"Unsupported SDR color primaries: {name}")
    xy = np.array(_PRIMARIES[name], dtype=np.float64).T
    xyz = np.vstack((xy, 1 - xy.sum(axis=0)))
    d65 = np.array([0.3127, 0.3290, 0.3583]) / 0.3290
    return xyz * np.linalg.solve(xyz, d65)


def rgb_matrix(source: str, target: str) -> np.ndarray:
    return np.linalg.solve(_rgb_to_xyz(target), _rgb_to_xyz(source)).astype(np.float32)


REC709_TO_REC2020 = rgb_matrix("bt709", "bt2020")
REC2020_TO_REC709 = rgb_matrix("bt2020", "bt709")

POWER_EOTFS = {"gamma22": 2.2, "gamma28": 2.8}
SDR_EOTFS = ("srgb", "bt1886", "linear", *POWER_EOTFS)
DEFAULT_INPUT_EOTF = "auto"
INPUT_EOTF_OPTIONS = (DEFAULT_INPUT_EOTF, *SDR_EOTFS)


def fit_rec2020(rgb):
    """Bring out-of-gamut linear RGB toward neutral at constant BT.2020 Y.

    A small part of Display P3 lies outside the BT.2020 triangle. Move
    only as far as the first channel boundary. This keeps the direction
    of the chroma vector and leaves in-gamut samples untouched.
    """
    kr, kg, kb = REC2020_LUMA
    y = (kr * rgb[..., 0] + kg * rgb[..., 1] + kb * rgb[..., 2]).clip(0.0, 1.0)
    if isinstance(rgb, np.ndarray):
        low, high = rgb.min(axis=-1), rgb.max(axis=-1)
    else:
        low, high = rgb.amin(dim=-1), rgb.amax(dim=-1)
    # The larger correction brings both ends of the interval into range.
    dark = (-low).clip(0.0, None) / (y - low).clip(1e-8, None)
    bright = (high - 1.0).clip(0.0, None) / (high - y).clip(1e-8, None)
    amount = np.maximum(dark, bright) if isinstance(rgb, np.ndarray) else dark.maximum(bright)
    return (rgb + amount[..., None] * (y[..., None] - rgb)).clip(0.0, 1.0)


def infer_sdr_eotf(transfer: str | None, rgb: bool) -> str:
    """Resolve auto explicitly. A log camera signal needs a separate transform."""
    if transfer in {None, "unknown", "unspecified"}:
        return "srgb" if rgb else "bt1886"
    if transfer in {"bt709", "smpte170m", "smpte240m", "bt2020-10", "bt2020-12", "iec61966-2-4", "bt1361e"}:
        return "bt1886"
    known = {"iec61966-2-1": "srgb", "linear": "linear", "bt470m": "gamma22", "bt470bg": "gamma28"}
    if transfer in known:
        return known[transfer]
    raise ValueError(f"Cannot select an SDR EOTF for transfer '{transfer}'. Check the source colour tags.")


def srgb_to_linear(frame: np.ndarray) -> np.ndarray:
    frame = np.clip(frame, 0.0, 1.0)
    return np.where(frame <= 0.04045, frame / 12.92, ((frame + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(frame: np.ndarray) -> np.ndarray:
    frame = np.clip(frame, 0.0, 1.0)
    return np.where(frame <= 0.0031308, frame * 12.92, 1.055 * np.power(frame, 1.0 / 2.4) - 0.055)


def bt1886_to_linear(frame: np.ndarray) -> np.ndarray:
    """BT.1886 with zero black luminance, normalized to SDR white."""
    return np.power(np.clip(frame, 0.0, 1.0), 2.4)


@lru_cache(maxsize=4)
def _decode_lut(eotf: str, levels: int) -> np.ndarray:
    values = np.linspace(0, 1, levels, dtype=np.float32)
    if eotf == "linear":
        return values
    if eotf == "bt1886":
        return bt1886_to_linear(values)
    if eotf == "srgb":
        return srgb_to_linear(values)
    if eotf in POWER_EOTFS:
        return np.power(values, POWER_EOTFS[eotf])
    raise ValueError(f"Unsupported input EOTF: {eotf}")


def decode_bgr(frame: np.ndarray, eotf: str) -> np.ndarray:
    if frame.dtype == np.uint8:
        return cv2.LUT(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), _decode_lut(eotf, 256))
    return _decode_lut(eotf, 65536)[frame[..., ::-1]]


def linear_to_pq(frame: np.ndarray, peak_nits: float, diffuse_white_nits: float | None = None) -> np.ndarray:
    """Encode relative linear light with ST 2084's fixed 10,000 cd/m² scale."""
    white = peak_nits if diffuse_white_nits is None else diffuse_white_nits
    normalized = np.clip(frame * (white / 10000.0), 0.0, min(peak_nits, 10000.0) / 10000.0)
    if normalized.ndim == 3 and normalized.shape[-1] == 3 and normalized.dtype == np.float32:
        # Use OpenCV's vectorized power kernel for RGB images. Keep the
        # general NumPy path for scalar, LUT and double-precision evaluation.
        power = cv2.pow(normalized, PQ_M1, dst=normalized)
        numerator = PQ_C1 + PQ_C2 * power
        power *= PQ_C3
        power += 1.0
        numerator /= power
        return cv2.pow(numerator, PQ_M2, dst=numerator)
    power = np.power(normalized, PQ_M1)
    return np.power((PQ_C1 + PQ_C2 * power) / (1.0 + PQ_C3 * power), PQ_M2)


def pq_to_nits(frame: np.ndarray) -> np.ndarray:
    power = np.power(np.clip(frame, 0.0, 1.0), 1.0 / PQ_M2)
    return 10000.0 * np.power(np.maximum(power - PQ_C1, 0.0) / (PQ_C2 - PQ_C3 * power), 1.0 / PQ_M1)


def _chroma_420(plane):
    """Half-band downsampling, left-sited horizontally and centered vertically.

    Average each row pair, then use a horizontal [1, 2, 1] / 4 filter about
    the even sample. Replicate the first column instead of wrapping the edge.
    """
    rows = (plane[::2] + plane[1::2]) * 0.5
    even, odd = rows[:, ::2], rows[:, 1::2]
    result = 0.5 * even + 0.25 * odd
    result[:, 1:] += 0.25 * odd[:, :-1]
    result[:, 0] += 0.25 * even[:, 0]
    return result


def _expand_left(plane):
    """Bilinear 4:2:0 reconstruction at (2x, 2y + 0.5) with edge replication."""
    h, w = plane.shape

    def allocate(shape):
        return np.empty(shape, dtype=plane.dtype) if isinstance(plane, np.ndarray) else plane.new_empty(shape)

    rows = allocate((2 * h, w))
    rows[0], rows[-1] = plane[0], plane[-1]
    rows[1:-1:2] = plane[:-1] * 0.75 + plane[1:] * 0.25
    rows[2::2] = plane[:-1] * 0.25 + plane[1:] * 0.75
    result = allocate((2 * h, 2 * w))
    result[:, ::2] = rows
    result[:, 1:-1:2] = (rows[:, :-1] + rows[:, 1:]) * 0.5
    result[:, -1] = rows[:, -1]
    return result


def _compensated_chroma(y, blue, red):
    """Reduce colour leakage across bright edges in non-constant-luminance PQ.

    Numerical design choices below are for the 4:4:4 -> 4:2:0 approximation,
    independent of the normative PQ curve, matrix and quantization ranges.
    """
    use_numpy = isinstance(y, np.ndarray)
    exp = np.exp if use_numpy else lambda a: a.exp()
    log = np.log if use_numpy else lambda a: a.log()
    # A 0.18 increase in PQ luma roughly doubles the weight. A stronger
    # bias removes more peak excursions but loses dark-side edge saturation.
    weights = exp(y * (5.5 * math.log(2.0)))
    denominator = _chroma_420(weights)

    def reduce(plane):
        def sample(src):
            return _chroma_420(src * weights) / denominator

        low = sample(plane)
        # One residual step counteracts colour blur introduced by a player
        # reconstructing left-sited chroma. Bound it to avoid ringing.
        return low + (low - sample(_expand_left(low))).clip(-0.03, 0.03)

    cb, cr = reduce(blue), reduce(red)
    kr, kg, kb = REC2020_LUMA

    def light(db, dr):
        # Relative linear luminance at a fixed Y'. A local log slope of
        # about 10 approximates PQ over the most visible SDR/HDR midtones.
        dg = -(kb * db + kr * dr) / kg
        return kb * exp(10 * db) + kr * exp(10 * dr) + kg * exp(10 * dg)

    before = light(blue, red)
    after = light(_expand_left(cb), _expand_left(cr))
    y = y + log(before / after).clip(-1, 1) * 0.1
    return y, cb, cr


def yuv420p10_planes(pq_rgb, noise=None, *, compensate=False):
    """BT.2100 non-constant luminance Y'CbCr, limited-range 10-bit code values.

    Accept HWC arrays or tensors. Quantize once, after chroma filtering. The
    shared RGB dither is equivalent to luma dither and leaves neutrals neutral.
    """
    if pq_rgb.shape[0] % 2 or pq_rgb.shape[1] % 2:
        raise ValueError("4:2:0 requires even dimensions")
    kr, kg, kb = REC2020_LUMA
    r, g, b = pq_rgb[..., 0], pq_rgb[..., 1], pq_rgb[..., 2]
    y = kr * r + kg * g + kb * b
    if compensate:
        y, cb, cr = _compensated_chroma(y, b - y, r - y)
    else:
        cb, cr = _chroma_420(b - y), _chroma_420(r - y)
    cb = 512.0 + (448.0 / (1.0 - kb)) * cb
    cr = 512.0 + (448.0 / (1.0 - kr)) * cr
    if noise is not None:
        y += noise[..., 0] * (y * 1023.0).clip(0.0, 1.0)
    return (64.0 + 876.0 * y).clip(64, 940).round(), cb.clip(64, 960).round(), cr.clip(64, 960).round()
