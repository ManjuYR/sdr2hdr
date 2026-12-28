from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sdr2hdr.color import REC2020_TO_REC709, pq_to_nits
from sdr2hdr.files import file_state, publish_file
from sdr2hdr.io import (
    abort_process,
    ffprobe_video,
    finalize_process,
    open_decoder,
    read_frame,
    start_stderr_drain,
)


@dataclass(frozen=True)
class SDRDegradationProfile:
    exposure_bias: float
    shoulder_strength: float
    toe_strength: float
    saturation_scale: float
    warmth_shift: float


DEGRADATION_PROFILES = {
    "natural": SDRDegradationProfile(1.0, 1.0, 1.0, 1.0, 0.0),
    "clipped": SDRDegradationProfile(1.08, 1.28, 1.05, 0.94, 0.02),
    "compressed": SDRDegradationProfile(0.94, 1.15, 1.12, 0.88, -0.01),
    "night": SDRDegradationProfile(0.88, 1.08, 1.35, 0.82, -0.03),
}


def _apply_color_temperature(frame_709_linear: np.ndarray, warmth_shift: float) -> np.ndarray:
    if abs(warmth_shift) < 1e-6:
        return frame_709_linear
    gains = np.array([1.0 + warmth_shift, 1.0, 1.0 - warmth_shift], dtype=np.float32)
    return np.clip(frame_709_linear * gains[None, None, :], 0.0, None)


def _apply_sdr_degradation(
    frame_709_linear: np.ndarray,
    profile: SDRDegradationProfile,
    variant_seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(variant_seed)
    frame = _apply_color_temperature(frame_709_linear, profile.warmth_shift + rng.uniform(-0.01, 0.01))
    luma = np.clip(
        0.2126 * frame[..., 0] + 0.7152 * frame[..., 1] + 0.0722 * frame[..., 2],
        0.0,
        None,
    )
    white = max(float(np.percentile(luma, 99.7)), 0.5)
    exposure = frame / white * profile.exposure_bias
    shoulder = np.power(np.clip(exposure, 0.0, None), np.clip(profile.shoulder_strength, 0.8, 1.6))
    mapped = shoulder / (1.0 + shoulder)
    if profile == DEGRADATION_PROFILES["clipped"]:
        mapped = np.minimum(mapped * 2.0, 1.0)
    if profile.toe_strength != 1.0:
        mapped = np.power(np.clip(mapped, 0.0, 1.0), np.clip(profile.toe_strength, 0.7, 1.6))
    mapped = np.clip(mapped, 0.0, 1.0)
    mapped_luma = np.clip(
        0.2126 * mapped[..., 0] + 0.7152 * mapped[..., 1] + 0.0722 * mapped[..., 2],
        1e-5,
        1.0,
    )
    saturation_scale = np.clip(profile.saturation_scale + rng.uniform(-0.06, 0.06), 0.72, 1.08)
    mapped = np.clip(mapped_luma[..., None] + (mapped - mapped_luma[..., None]) * saturation_scale, 0.0, 1.0)
    return mapped.astype(np.float32)


def tone_map_hdr_linear_to_sdr_linear(
    frame_709_linear: np.ndarray,
    profile_name: str = "natural",
    variant_seed: int = 0,
) -> np.ndarray:
    # One exposure/shoulder in linear BT.709. Do not apply a second
    # percentile normalization or an sRGB round trip to already-linear data.
    return _apply_sdr_degradation(frame_709_linear, DEGRADATION_PROFILES[profile_name], variant_seed)


def _prepare_video(
    source: Path, out_dir: Path, sample_every: int, peak_nits: float, profiles: list[str], variants: int,
) -> int:
    info = ffprobe_video(str(source))
    if (info.color_transfer != "smpte2084" or info.color_primaries != "bt2020"
            or (not info.rgb and info.color_space != "bt2020nc") or not info.high_depth):
        raise ValueError("expected tagged high-bit-depth PQ/BT.2020 RGB or non-constant luminance YCbCr")
    if max(info.width, info.height) > 16384 or info.width * info.height > 35_651_584:
        raise ValueError("input exceeds the supported picture size")
    source_id = hashlib.sha256(source.name.encode("utf-8")).hexdigest()[:12]
    process = open_decoder(str(source), info, sample_every=sample_every)
    count = 0
    try:
        start_stderr_drain(process)
        while (frame := read_frame(process, info.width, info.height, True)) is not None:
            count += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535
            linear = pq_to_nits(rgb) / peak_nits
            hdr = np.clip(cv2.transform(linear, REC2020_TO_REC709), 0.0, 1.5)
            hdr_half = hdr.astype(np.float16)
            for profile in profiles:
                for variant in range(variants):
                    key = f"{source_id}/{count}/{profile}/{variant}".encode()
                    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
                    sdr = tone_map_hdr_linear_to_sdr_linear(hdr, profile, seed)
                    name = f"{source.stem[:80]}_frame_{count:06d}_{profile}_v{variant:02d}_{source_id}.npz"
                    np.savez_compressed(out_dir / name, sdr_linear=sdr.astype(np.float16), hdr_linear=hdr_half,
                                        peak_nits=peak_nits, source_frame=(count - 1) * sample_every)
        finalize_process(process, "HDR decoder")
    finally:
        abort_process(process)
    if not count:
        raise ValueError("no frames decoded")
    return count * len(profiles) * variants


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare SDR/HDR training pairs from HDR videos.")
    parser.add_argument("--input-dir", required=True, help="Directory containing HDR videos")
    parser.add_argument("--out-dir", required=True, help="Directory to save .npz training samples")
    parser.add_argument("--sample-every", type=int, default=24, help="Sample every N frames")
    parser.add_argument("--peak-nits", type=float, default=1000.0, help="Peak nits used for relative linear decode")
    parser.add_argument(
        "--degradation-profiles",
        default="natural,clipped,compressed",
        help=f"Comma-separated SDR degradation profiles: {', '.join(sorted(DEGRADATION_PROFILES))}",
    )
    parser.add_argument("--variants-per-profile", type=int, default=1, help="Number of randomized SDR variants per profile")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    profile_names = [name.strip() for name in args.degradation_profiles.split(",") if name.strip()]
    unknown_profiles = [name for name in profile_names if name not in DEGRADATION_PROFILES]
    if unknown_profiles:
        raise ValueError(f"unknown degradation profile(s): {', '.join(unknown_profiles)}")

    if not input_dir.is_dir() or input_dir.resolve() == out_dir.resolve():
        parser.error("Choose separate source and sample directories.")
    if not profile_names or len(set(profile_names)) != len(profile_names):
        parser.error("Choose at least one degradation profile without duplicates.")
    if min(args.sample_every, args.variants_per_profile) <= 0 or not 0 < args.peak_nits <= 10000:
        parser.error("Sampling interval and variants must be positive, peak must be in (0, 10000].")
    out_dir.mkdir(parents=True, exist_ok=True)
    previous = {path: file_state(path) for path in out_dir.glob("*.npz")}
    count = 0
    for source in sorted(input_dir.iterdir()):
        if not source.is_file():
            continue
        try:
            # A decoder failure late in one file must not leave a partially
            # prepared video in the dataset or contaminate the next clip.
            with tempfile.TemporaryDirectory(dir=out_dir, prefix=".sdr2hdr-") as directory:
                staging = Path(directory)
                initial = file_state(source, follow_symlinks=True)
                written = _prepare_video(source, staging, args.sample_every, args.peak_nits,
                                         profile_names, args.variants_per_profile)
                if initial is None or file_state(source, follow_symlinks=True) != initial:
                    raise ValueError("Input changed during sample preparation")
                samples = [(sample, out_dir / sample.name) for sample in staging.glob("*.npz")]
                for _, target in samples:
                    if target.is_symlink() or file_state(target) != previous.get(target):
                        raise ValueError(f"Sample path changed or is a symlink: {target}")
                for sample, target in samples:
                    publish_file(sample, target, previous.get(target))
                count += written
        except (ValueError, RuntimeError) as exc:
            print(f"Skipped {source.name}: {exc}", file=sys.stderr)
    if not count:
        parser.error("No usable PQ/BT.2020 video frames were found.")
    print(f"Wrote {count} SDR/HDR samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
