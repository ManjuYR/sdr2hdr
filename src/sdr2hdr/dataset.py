from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sdr2hdr.ai import estimate_heuristic_maps
from sdr2hdr.color import linear_to_srgb, srgb_to_linear
from sdr2hdr.constants import LUMA_B, LUMA_G, LUMA_R
from sdr2hdr.masks import (
    build_ai_gate,
    estimate_clipped_white_mask,
    estimate_high_chroma_mask,
    estimate_memory_color_mask,
    estimate_noise_mask,
    estimate_skin_mask,
    estimate_subtitle_mask,
)

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - optional dependency
    torch = None
    Dataset = object  # type: ignore[assignment]


@dataclass
class TargetMaps:
    expansion: np.ndarray
    contrast: np.ndarray
    protection: np.ndarray
    clip_mask: np.ndarray
    near_white_mask: np.ndarray
    shadow_mask: np.ndarray
    memory_color_mask: np.ndarray
    region_weight: np.ndarray


def _compute_luma(frame: np.ndarray) -> np.ndarray:
    return LUMA_R * frame[..., 0] + LUMA_G * frame[..., 1] + LUMA_B * frame[..., 2]


def _compute_chroma(frame: np.ndarray) -> np.ndarray:
    return np.max(frame, axis=2) - np.min(frame, axis=2)


def derive_target_maps(sdr_linear: np.ndarray, hdr_linear: np.ndarray) -> TargetMaps:
    base_maps = estimate_heuristic_maps(sdr_linear)
    luma_sdr = np.clip(_compute_luma(sdr_linear), 0.0, 1.0)
    luma_hdr = np.clip(_compute_luma(hdr_linear), 0.0, 1.5)
    expansion_abs = np.clip((luma_hdr - luma_sdr) / np.maximum(1.0 - luma_sdr, 1e-4), 0.0, 1.0)

    hdr_luma_unit = np.clip(luma_hdr, 0.0, 1.0).astype(np.float32)
    contrast_abs = np.clip(np.abs(hdr_luma_unit - cv2.GaussianBlur(hdr_luma_unit, (0, 0), 5.0)) * 6.0, 0.0, 1.0)

    clip_mask = (luma_sdr > 0.95).astype(np.float32)
    chroma_spread_hdr = _compute_chroma(hdr_linear)
    neutral_protection = np.clip(1.0 - chroma_spread_hdr * 1.2, 0.0, 1.0)
    skin_target = estimate_skin_mask(hdr_linear)
    clipped_white = estimate_clipped_white_mask(hdr_linear, np.clip(luma_hdr, 0.0, 1.0))
    noise_target = estimate_noise_mask(np.clip(luma_sdr, 0.0, 1.0), 0.08)
    high_chroma_target = estimate_high_chroma_mask(hdr_linear, np.clip(luma_hdr, 0.0, 1.0))
    memory_color_target = estimate_memory_color_mask(hdr_linear, np.clip(luma_hdr, 0.0, 1.0))
    sdr_rgb8 = np.clip(np.round(linear_to_srgb(sdr_linear) * 255.0), 0, 255).astype(np.uint8)
    subtitle_target = estimate_subtitle_mask(sdr_rgb8[..., ::-1], np.clip(luma_sdr, 0.0, 1.0))
    near_white_mask = np.clip((luma_sdr - 0.72) / 0.20, 0.0, 1.0).astype(np.float32)
    shadow_mask = np.clip((0.22 - luma_sdr) / 0.22, 0.0, 1.0).astype(np.float32)
    protection_abs = np.maximum.reduce(
        [
            neutral_protection,
            skin_target,
            subtitle_target,
            noise_target,
            high_chroma_target * 0.85,
            memory_color_target,
            clipped_white * 0.9,
        ]
    ).astype(np.float32)
    expansion = np.clip(expansion_abs - base_maps.expansion, -1.0, 1.0)
    contrast = np.clip(contrast_abs - base_maps.contrast, -1.0, 1.0)
    protection = np.clip(protection_abs - base_maps.protection, -1.0, 1.0)
    ai_gate = build_ai_gate(
        skin_target,
        subtitle_target,
        noise_target,
        clipped_white,
        high_chroma_target,
        memory_color_target,
        protection_abs,
    )
    expansion *= ai_gate
    contrast *= np.clip(ai_gate + 0.15, 0.0, 1.0)
    region_weight = np.clip(
        1.0
        + skin_target * 0.45
        + clipped_white * 0.65
        + near_white_mask * 0.50
        + shadow_mask * 0.55
        + memory_color_target * 0.45,
        1.0,
        3.0,
    ).astype(np.float32)
    return TargetMaps(
        expansion=expansion,
        contrast=contrast,
        protection=protection,
        clip_mask=clip_mask,
        near_white_mask=near_white_mask,
        shadow_mask=shadow_mask,
        memory_color_mask=memory_color_target.astype(np.float32),
        region_weight=region_weight,
    )


def _crop_importance(sdr: np.ndarray, hdr: np.ndarray) -> np.ndarray:
    luma = np.clip(_compute_luma(hdr), 0.0, 1.0)
    return np.clip(
        estimate_memory_color_mask(hdr, luma)
        + estimate_clipped_white_mask(hdr, luma) * 1.15
        + np.clip((0.22 - _compute_luma(sdr)) / 0.22, 0.0, 1.0) * 0.85,
        0.0, 3.0,
    )


def random_crop_pair(
    sdr_linear: np.ndarray,
    hdr_linear: np.ndarray,
    crop_size: int,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = sdr_linear.shape[:2]
    crop_h = min(crop_size, height)
    crop_w = min(crop_size, width)
    if height == crop_h and width == crop_w:
        return sdr_linear, hdr_linear
    attempts = 6
    # Scoring full-resolution frames creates dozens of 4K temporaries in
    # each DataLoader worker. Score just the candidates when they cover less
    # area. Keep the neighbours used by the sigma=1.4 clipped-white blur.
    halo = 8
    importance = None
    if height * width <= attempts * (crop_h + 2 * halo) * (crop_w + 2 * halo):
        importance = _crop_importance(sdr_linear, hdr_linear)
    best_top = best_left = 0
    best_score = -1.0
    for _ in range(attempts):
        top = 0 if height == crop_h else rng.randint(0, height - crop_h)
        left = 0 if width == crop_w else rng.randint(0, width - crop_w)
        if importance is None:
            y, x = max(0, top - halo), max(0, left - halo)
            region = np.s_[y : top + crop_h + halo, x : left + crop_w + halo]
            local = _crop_importance(sdr_linear[region], hdr_linear[region])
            scores = local[top - y : top - y + crop_h, left - x : left - x + crop_w]
        else:
            scores = importance[top : top + crop_h, left : left + crop_w]
        score = float(np.mean(scores))
        if score > best_score:
            best_score = score
            best_top = top
            best_left = left
    return (
        sdr_linear[best_top : best_top + crop_h, best_left : best_left + crop_w],
        hdr_linear[best_top : best_top + crop_h, best_left : best_left + crop_w],
    )


def center_crop_pair(
    sdr_linear: np.ndarray,
    hdr_linear: np.ndarray,
    crop_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = sdr_linear.shape[:2]
    crop_h = min(crop_size, height)
    crop_w = min(crop_size, width)
    top = max((height - crop_h) // 2, 0)
    left = max((width - crop_w) // 2, 0)
    return (
        sdr_linear[top : top + crop_h, left : left + crop_w],
        hdr_linear[top : top + crop_h, left : left + crop_w],
    )


def augment_sdr(sdr_linear: np.ndarray, rng: random.Random) -> np.ndarray:
    augmented = np.clip(sdr_linear, 0.0, 1.35).astype(np.float32, copy=True)
    if rng.random() < 0.3:
        threshold = rng.uniform(0.75, 1.0)
        luma = _compute_luma(augmented)
        clip_region = luma > threshold
        augmented[clip_region] *= threshold / np.maximum(luma[clip_region, None], 1e-4)
    gamma = rng.uniform(0.85, 1.15)
    augmented = np.power(np.clip(augmented, 0.0, 1.0), gamma)
    if rng.random() < 0.4:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 0.02, size=augmented.shape).astype(np.float32)
        augmented = np.clip(augmented + noise, 0.0, 1.0)
    if rng.random() < 0.2:
        quality = rng.randint(70, 95)
        srgb_u8 = np.clip(np.round(linear_to_srgb(augmented) * 255.0), 0, 255).astype(np.uint8)
        ok, encoded = cv2.imencode(".jpg", srgb_u8[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else None
        if decoded is None:
            raise RuntimeError("JPEG augmentation failed")
        augmented = srgb_to_linear(decoded[..., ::-1].astype(np.float32) / 255.0)
    return augmented


class HDRSDRPairDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        patch_size: int = 256,
        training: bool = True,
        seed: int = 0,
    ) -> None:
        if torch is None:  # pragma: no cover - optional dependency
            raise RuntimeError("torch is required to use HDRSDRPairDataset")
        if patch_size < 0 or (training and not patch_size):
            raise ValueError("Training requires a positive patch size.")
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.training = training
        self.paths = sorted(self.data_dir.glob("*.npz"))
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _item_rng(self, index: int) -> random.Random:
        # Independent of scheduling and worker count, including num_workers=0.
        return random.Random(f"{self.seed}/{self.epoch}/{index}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path = self.paths[index]
        with np.load(path, allow_pickle=False) as sample:
            if not {"sdr_linear", "hdr_linear"}.issubset(sample.files):
                raise ValueError(f"Missing SDR/HDR pair: {path}")
            sdr_linear, hdr_linear = sample["sdr_linear"], sample["hdr_linear"]
            if any(frame.dtype.kind not in "fiu" for frame in (sdr_linear, hdr_linear)):
                raise ValueError(f"Expected real numeric RGB samples: {path}")
            sdr_linear = sdr_linear.astype(np.float32, copy=False)
            hdr_linear = hdr_linear.astype(np.float32, copy=False)
        if (sdr_linear.shape != hdr_linear.shape or sdr_linear.ndim != 3
                or sdr_linear.shape[2] != 3 or min(sdr_linear.shape) <= 0):
            raise ValueError(f"Expected matching nonempty HWC RGB arrays: {path}")
        for frame in (sdr_linear, hdr_linear):
            if not np.isfinite(frame).all() or frame.min() < 0:
                raise ValueError(f"Expected finite nonnegative linear RGB: {path}")
        if sdr_linear.max() > 1:
            raise ValueError(f"SDR linear RGB outside [0, 1]: {path}")
        # Return fixed-size tensors even when mixing smaller source videos.
        h, w = sdr_linear.shape[:2]
        if min(h, w) < self.patch_size:
            dh, dw = max(0, self.patch_size - h), max(0, self.patch_size - w)
            border = (dh // 2, dh - dh // 2, dw // 2, dw - dw // 2, cv2.BORDER_REFLECT_101)
            sdr_linear = cv2.copyMakeBorder(sdr_linear, *border)
            hdr_linear = cv2.copyMakeBorder(hdr_linear, *border)
        if self.training:
            rng = self._item_rng(index)
            sdr_linear, hdr_linear = random_crop_pair(sdr_linear, hdr_linear, self.patch_size, rng)
            if rng.random() < 0.5:
                sdr_linear = np.ascontiguousarray(sdr_linear[:, ::-1])
                hdr_linear = np.ascontiguousarray(hdr_linear[:, ::-1])
            sdr_linear = augment_sdr(sdr_linear, rng)
        elif self.patch_size > 0:
            sdr_linear, hdr_linear = center_crop_pair(sdr_linear, hdr_linear, self.patch_size)
        targets = derive_target_maps(sdr_linear, hdr_linear)
        # A transposed NumPy view would keep the entire decoded image alive
        # until collation, multiplying memory by batch size and worker count.
        return {
            "sdr_linear": torch.from_numpy(np.ascontiguousarray(sdr_linear.transpose(2, 0, 1), dtype=np.float32)),
            "hdr_linear": torch.from_numpy(np.ascontiguousarray(hdr_linear.transpose(2, 0, 1), dtype=np.float32)),
            "target_maps": torch.from_numpy(
                np.stack([targets.expansion, targets.contrast, targets.protection], axis=0)
            ).to(torch.float32),
            "clip_mask": torch.from_numpy(targets.clip_mask[None]).to(torch.float32),
            "near_white_mask": torch.from_numpy(targets.near_white_mask[None]).to(torch.float32),
            "shadow_mask": torch.from_numpy(targets.shadow_mask[None]).to(torch.float32),
            "memory_color_mask": torch.from_numpy(targets.memory_color_mask[None]).to(torch.float32),
            "region_weight": torch.from_numpy(targets.region_weight[None]).to(torch.float32),
        }
