"""Generate a lossless SDR stimulus or measure its decoded HDR10 result.

Use --generate source.mkv, convert with BT.1886 at original size and 24 fps,
then pass the result with --white 203 (reference) or the vivid preset peak.
The comparison target is a display transform, not a graded HDR original.
"""

import argparse
import json
import subprocess as sp
from fractions import Fraction
from pathlib import Path

import numpy as np

W, H = 768, 384
COLOURS = np.array(
    [
        [0, 0, 0],
        [8, 8, 8],
        [32, 32, 32],
        [64, 64, 64],
        [128, 128, 128],
        [192, 192, 192],
        [235, 235, 235],
        [255, 255, 255],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 0],
        [255, 0, 255],
        [0, 255, 255],
        [229, 144, 105],
        [105, 62, 45],
        [172, 114, 88],
        [65, 111, 185],
        [72, 142, 56],
        [205, 175, 142],
        [170, 20, 15],
        [231, 111, 11],
        [12, 18, 45],
        [124, 85, 164],
        [0, 0, 0],
        [2, 2, 2],
        [4, 4, 4],
        [12, 12, 12],
        [16, 16, 16],
        [24, 24, 24],
        [220, 220, 220],
        [254, 254, 254],
    ],
    dtype=np.uint8,
).reshape(4, 8, 3)
MAT = np.array(
    [
        [0.627403895934699, 0.329283038377884, 0.043313065687417],
        [0.069097289358232, 0.919540395075459, 0.011362315566309],
        [0.016391438875150, 0.088013307877226, 0.895595253247624],
    ]
)
LMS = np.array([[1688, 2146, 262], [683, 2951, 462], [99, 309, 3688]]) / 4096
ITP = np.array([[2048, 2048, 0], [6610, -13613, 7003], [17933, -17390, -543]]) / 4096
M1, M2, C1, C2, C3 = 2610 / 16384, 2523 / 32, 3424 / 4096, 2413 / 128, 2392 / 128


def pq(nits):
    y = np.clip(nits / 10000, 0, 1) ** M1
    return ((C1 + C2 * y) / (1 + C3 * y)) ** M2


def nits(pq):
    e = np.clip(pq, 0, 1) ** (1 / M2)
    return 10000 * (np.maximum(e - C1, 0) / (C2 - C3 * e)) ** (1 / M1)


def itp(nits):
    return (pq(nits @ LMS.T) @ ITP.T) * [1, 0.5, 1]


def patterns():
    for v in [0, 128, 255, 255, 255]:
        yield np.full((H, W, 3), v, np.uint8)
    for _ in range(5):
        yield np.repeat(COLOURS.repeat(96, 0), 96, 1)
    for _ in range(5):
        yield np.broadcast_to(np.arange(256, dtype=np.uint8).repeat(3)[None, :, None], (H, W, 3)).copy()
    for i in range(12):
        m = np.full((H, W, 3), 32, np.uint8)
        m[:, i * 64 : i * 64 + 64] = 255
        m[:80, :] = (115, 85, 65)
        yield m
    for v in [255, 255, 255, 0, 0, 0, 230, 230, 230]:
        yield np.full((H, W, 3), v, np.uint8)
    x = np.arange(W)
    for i in range(4):
        bars = np.where((x // (i + 1)) % 2, 180, 50)
        yield np.broadcast_to(bars[None, :, None], (H, W, 3)).astype(np.uint8)


def generate(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        "24",
        "-i",
        "-",
        "-pix_fmt",
        "bgr0",
        "-c:v",
        "ffv1",
        "-color_range",
        "pc",
        "-colorspace",
        "rgb",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        str(path.absolute()),
    ]
    sp.run(cmd, check=True, input=b"".join(a.tobytes() for a in patterns()))


def check_stream(info):
    expected = {
        "width": W, "height": H, "codec_name": "hevc", "profile": "Main 10",
        "pix_fmt": "yuv420p10le", "color_transfer": "smpte2084", "color_space": "bt2020nc",
        "color_primaries": "bt2020", "color_range": "tv", "chroma_location": "left",
    }
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f"Expected {key}={value} for the HDR10 signal test, got {info.get(key)}")
    try:
        rate = Fraction(info.get("avg_frame_rate") or "0")
    except (ValueError, ZeroDivisionError):
        rate = None
    if rate != 24:
        raise ValueError("Expected the 24 fps signal test")


def decode(path):
    # Only read the 40 frames plus a single excess-frame sentinel.
    info = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "V:0",
                "-show_entries",
                "stream=width,height,codec_name,profile,pix_fmt,color_transfer,color_space,color_primaries,"
                "color_range,chroma_location,avg_frame_rate",
                "-of",
                "json",
                str(path.absolute()),
            ],
            timeout=20,
        )
    ).get("streams", [])
    if not info:
        raise ValueError("No video stream for the HDR10 signal test")
    check_stream(info[0])
    yuv = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path.absolute()),
            "-frames:v",
            "41",
            "-map",
            "0:V:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p10le",
            "-",
        ],
        timeout=90,
    )
    for raw in np.frombuffer(yuv, dtype="<u2").reshape(-1, H * W * 3 // 2):
        codes = raw[: W * H].reshape(H, W).astype(np.float64)
        y = (codes - 64) / 876
        u, v = (raw[H * W :].reshape(2, H // 2, W // 2).astype(np.float64) - 512) / 896
        # Point expansion is sufficient for the flat patch interiors. The
        # sequence extrema below are diagnostic only and depend on the filter.
        b = y + 2 * (1 - 0.0593) * u.repeat(2, 0).repeat(2, 1)
        r = y + 2 * (1 - 0.2627) * v.repeat(2, 0).repeat(2, 1)
        g = (y - 0.2627 * r - 0.0593 * b) / 0.6780
        yield nits(np.stack([r, g, b], axis=2)), codes


def chart_chroma(center, reference):
    # Exclude the two rows of neutral greys, where hue is undefined.
    def chroma(rgb):
        _, t, p = np.moveaxis(itp(rgb)[1:3], -1, 0)
        return 2 * t + 1j * p

    original = chroma(reference)
    actual = chroma(center)
    visible = np.abs(actual) > 1e-8
    if not visible.any():
        raise ValueError("The reconstructed colour chart has no measurable chroma")
    offset = np.angle((actual * np.conjugate(original))[visible], deg=True)
    return np.mean(np.abs(offset)), np.mean(np.abs(actual) / np.abs(original))


def assess(path, white):
    reference = (COLOURS.astype(np.float64) / 255) ** 2.4 @ MAT.T * white
    means, fixed, peaks, frames = [], [], [], []
    peak_y, outside = 0.0, 0
    ramp, bars, chroma, illum = [], [], [], []
    for i, (img, codes) in enumerate(decode(path)):
        means.append(img.mean())
        peaks.append(img.max())
        frames.append(img.max(axis=2).mean())
        peak_y = max(peak_y, float((img @ [0.2627, 0.6780, 0.0593]).max()))
        outside += int(np.count_nonzero((codes < 64) | (codes > 940)))
        if i == 7:
            center = img.reshape(4, 96, 8, 96, 3)[:, 24:-24, :, 24:-24].mean(axis=(1, 3))
            delta = 720 * np.linalg.norm(itp(center) - itp(reference), axis=-1)
            diff = np.abs(center - reference)
            print("SDR white patch in chart", center[0, -1], "dE", delta.round(1))
            print("neutrals", center[0].mean(axis=1).round(3))
        if 10 <= i <= 14:
            # Sum integer codes before averaging to make exact half-code
            # ties independent of the floating Y' normalization.
            ramp.append(codes.reshape(H, 256, 3).sum(axis=(0, 2)))
            chroma.append(img[:, ::6].std(axis=2).mean())
        if 15 <= i <= 26:
            fixed.append(img[20:60].mean())
            illum.append(img[120:300, (i - 15) * 64 + 24 : (i - 15) * 64 + 40].mean())
        if i >= 36:
            bars.append(np.abs(np.diff(codes, axis=1)).max(axis=1).mean())
    if len(means) != 40:
        raise ValueError(f"frame count {len(means)}")
    code = np.sum(ramp, axis=0) / (len(ramp) * H * 3)
    ideal = 64 + 876 * pq(white * (np.arange(256) / 255) ** 2.4)
    hue_error, chroma_ratio = chart_chroma(center, reference)
    record = dict(
        white=white,
        flat_white_nits=means[4],
        gray128_nits=means[1],
        black_nits=means[0],
        white_patch=center[0, -1].mean(),
        deITP_mean=delta.mean(),
        deITP_max=delta.max(),
        hue_mae_deg=hue_error,
        chroma_ratio=chroma_ratio,
        skin_de=delta[1, 6:].mean(),
        grey_mae=diff[0].mean(),
        peak_maxRGB=max(peaks),
        maxfall_maxRGB=max(frames),
        peak_Y=peak_y,
        luma_outside_nominal=outside,
        ramp_inversions=int(np.count_nonzero(np.diff(code) < 0)),
        ramp_min_step=np.min(np.diff(code)),
        ramp_levels=int(np.unique(np.rint(code)).size),
        ramp_target_levels=int(np.unique(np.rint(ideal)).size),
        ramp_mae_codes=np.abs(code - ideal).mean(),
        ramp_temporal_sd=np.std(ramp, axis=0).mean() / (H * 3),
        ramp_channel_std_nits=np.mean(chroma),
        cut_jump_nits=abs(means[27] - means[28]),
        static_skin_range=np.ptp(fixed),
        moving_white_range=np.ptp(illum),
        one_px_contrast_codes=bars[0],
        four_px_contrast_codes=bars[-1],
    )
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--white", type=int, default=203)
    p.add_argument("--report", type=Path, help="New JSON file (default: replace the video suffix with .signals.json)")
    a = p.parse_args()
    if a.generate:
        if a.report:
            p.error("--report applies to measurement only")
        generate(a.path)
    else:
        if not 1 <= a.white <= 10000:
            p.error("--white must be between 1 and 10000 cd/m²")
        report = a.report or a.path.with_suffix(".signals.json")
        if report.exists() or report.is_symlink():
            p.error("Choose a new filename with --report to keep previous measurements")
        data = assess(a.path, a.white)
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open("x", encoding="utf8") as out:
            json.dump(data, out, indent=2)
        print(report, {k: round(float(v), 4) for k, v in data.items()})
