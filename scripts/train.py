from __future__ import annotations

import argparse
import hashlib
import math
import warnings
from copy import copy
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from sdr2hdr.constants import LUMA_B, LUMA_G, LUMA_R
from sdr2hdr.dataset import HDRSDRPairDataset
from sdr2hdr.files import staged_file
from sdr2hdr.model import EnhancementUNet


def resolve_training_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return torch.device("xpu")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def total_variation_loss(tensor: torch.Tensor) -> torch.Tensor:
    dx = torch.abs(tensor[:, :, :, 1:] - tensor[:, :, :, :-1]).mean()
    dy = torch.abs(tensor[:, :, 1:, :] - tensor[:, :, :-1, :]).mean()
    return dx + dy


def _frame_numbers(paths: list[Path]) -> list[int]:
    """Read just the scalar source index, without decompressing the RGB planes."""
    recorded = []
    for path in paths:
        if path.is_file():
            with np.load(path, allow_pickle=False) as pair:
                if "source_frame" in pair.files:
                    value = pair["source_frame"]
                    if value.shape != () or value.dtype.kind not in "iu" or int(value) < 0:
                        raise ValueError(f"Invalid source_frame in training pair: {path}")
                    recorded.append(int(value))
    if recorded:
        if len(recorded) != len(paths):
            raise ValueError("Mixed source_frame metadata for one video. Prepare all variants together.")
        return recorded
    # Older datasets only have the sample counter. A tail split must be
    # numeric even when those filenames don't contain leading zeroes.
    counters = [path.stem.rpartition("_frame_")[2].split("_", 1)[0] for path in paths]
    if all(value.isdecimal() for value in counters):
        return [int(value) for value in counters]
    order = {label: index for index, label in enumerate(sorted(set(counters)))}
    return [order[value] for value in counters]


def split_train_val_indices(paths: list[Path], val_fraction: float = 0.1) -> tuple[list[int], list[int]]:
    """Split samples by source video so near-duplicate frames and degradation
    variants of the same clip never land in both train and val."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("Validation fraction must be between zero and one.")
    groups: dict[str, list[int]] = {}
    for index, path in enumerate(paths):
        key = path.stem.rsplit("_frame_", 1)[0]
        groups.setdefault(key, []).append(index)
    keys = sorted(groups)
    if len(keys) < 2:
        # Keep every degradation of the same frame on one side. A single
        # sample cannot be used as both training and validation data.
        frames: dict[int, list[int]] = {}
        for index, frame in enumerate(_frame_numbers(paths)):
            frames.setdefault(frame, []).append(index)
        if len(frames) < 2:
            raise ValueError("Training requires at least two distinct source frames.")
        warnings.warn("One source video: validation is a held-out tail, not independent footage.", stacklevel=2)
        ordered = [frames[key] for key in sorted(frames)]
    else:
        ordered = [groups[key] for key in keys]
    val_count = min(len(ordered) - 1, max(1, round(len(ordered) * val_fraction)))
    train_indices = [index for group in ordered[:-val_count] for index in group]
    val_indices = [index for group in ordered[-val_count:] for index in group]
    return train_indices, val_indices


def _split_signature(paths: list[Path], val_indices: list[int]) -> str:
    """Detect changed samples or validation membership without inflating the arrays."""
    validation = set(val_indices)
    digest = hashlib.sha256()
    normalization = None
    for index, path in enumerate(paths):
        with ZipFile(path) as archive:
            parts = sorted((entry.filename, entry.file_size, entry.CRC) for entry in archive.infolist())
            # Legacy pairs may lack the tag. For tagged pairs, do not train
            # contradictory targets normalized to different peak luminances.
            if "peak_nits.npy" in archive.namelist():
                with archive.open("peak_nits.npy") as member:
                    peak = np.load(member, allow_pickle=False)
                if peak.shape != () or peak.dtype.kind not in "fiu" or not 0 < float(peak) <= 10000:
                    raise ValueError(f"Invalid peak_nits in training pair: {path}")
                if normalization is not None and not math.isclose(float(peak), normalization, rel_tol=1e-6):
                    raise ValueError("Mixed peak_nits in training data. Prepare all pairs with the same --peak-nits.")
                normalization = float(peak)
        digest.update(repr((path.name, index in validation, parts)).encode("utf-8"))
    return digest.hexdigest()


def _init_worker(worker_id: int) -> None:
    # Each worker is already a separate process. Limit only its OpenCV pool.
    cv2.setNumThreads(1)


def _compute_luma(frame: torch.Tensor) -> torch.Tensor:
    return frame[:, 0:1] * LUMA_R + frame[:, 1:2] * LUMA_G + frame[:, 2:3] * LUMA_B


def _compute_heuristic_base_maps(sdr_linear: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sdr_luma = torch.clamp(_compute_luma(sdr_linear), 0.0, 1.0)
    padded = torch.nn.functional.pad(sdr_luma, (5, 5, 5, 5), mode="replicate")
    smooth = torch.nn.functional.avg_pool2d(padded, 11, stride=1)
    detail = torch.clamp(sdr_luma - smooth, -0.2, 0.2)
    base_exp = torch.clamp((sdr_luma - 0.55) / 0.45, 0.0, 1.0)
    base_con = torch.clamp(torch.abs(detail) * 6.0, 0.0, 1.0)
    return base_exp, base_con


def compute_loss(
    pred: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    target_maps = batch["target_maps"]
    clip_mask = batch["clip_mask"]
    near_white_mask = batch["near_white_mask"]
    shadow_mask = batch["shadow_mask"]
    memory_color_mask = batch["memory_color_mask"]
    region_weight = batch["region_weight"]
    sdr_linear = batch["sdr_linear"]
    confidence = 1.0 - clip_mask * 0.8
    pred_exp, pred_con, pred_pro = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
    tgt_exp, tgt_con, tgt_pro = target_maps[:, 0:1], target_maps[:, 1:2], target_maps[:, 2:3]
    base_exp, base_con = _compute_heuristic_base_maps(sdr_linear)
    pred_exp_abs = torch.clamp(base_exp + pred_exp, 0.0, 1.0)
    tgt_exp_abs = torch.clamp(base_exp + tgt_exp, 0.0, 1.0)
    pred_con_abs = torch.clamp(base_con + pred_con, 0.0, 1.0)
    tgt_con_abs = torch.clamp(base_con + tgt_con, 0.0, 1.0)
    sdr_luma = torch.clamp(_compute_luma(sdr_linear), 0.0, 1.0)
    pred_tone = sdr_luma + pred_exp_abs * (1.0 - sdr_luma)
    tgt_tone = sdr_luma + tgt_exp_abs * (1.0 - sdr_luma)
    # Protection targets are signed residuals too. Weight using the
    # reconstructed absolute protection, including the neutral base map.
    chroma = sdr_linear.amax(dim=1, keepdim=True) - sdr_linear.amin(dim=1, keepdim=True)
    base_pro = (1.0 - chroma * 1.2).clamp(0, 1)
    protection = (base_pro + tgt_pro).clamp(0, 1)
    protected_weight = 1.0 + protection * 1.5
    overdrive = torch.clamp(pred_exp - tgt_exp, min=0.0)
    weighted_confidence = confidence * region_weight
    l_exp = (weighted_confidence * protected_weight * torch.abs(pred_exp - tgt_exp)).mean()
    l_exp = l_exp + (protected_weight * overdrive).mean() * 0.5
    l_con = (weighted_confidence * (1.0 + protection) * torch.abs(pred_con - tgt_con)).mean()
    l_pro = torch.abs(pred_pro - tgt_pro).mean()
    l_tone = torch.abs(pred_tone - tgt_tone).mean()
    l_memory = (memory_color_mask * torch.abs(pred_exp_abs - tgt_exp_abs)).mean()
    l_memory = l_memory + 0.35 * (memory_color_mask * torch.abs(pred_con_abs - tgt_con_abs)).mean()
    shadow_overdrive = torch.clamp(pred_exp_abs - tgt_exp_abs, min=0.0)
    l_shadow = (shadow_mask * shadow_overdrive).mean() + 0.2 * (shadow_mask * torch.clamp(pred_con_abs - tgt_con_abs, min=0.0)).mean()
    l_rolloff = (near_white_mask * torch.clamp(pred_exp_abs - tgt_exp_abs, min=0.0)).mean()
    l_tv = total_variation_loss(pred_exp) * 0.01
    total = 1.0 * l_exp + 0.5 * l_con + 0.75 * l_pro + 0.6 * l_tone + 0.45 * l_memory + 0.35 * l_shadow + 0.4 * l_rolloff + l_tv
    return total, {
        "exp": l_exp,
        "con": l_con,
        "pro": l_pro,
        "tone": l_tone,
        "memory": l_memory,
        "shadow": l_shadow,
        "rolloff": l_rolloff,
        "tv": l_tv,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train enhancement map estimator.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--resume", help="Path to a last.pt checkpoint to resume training from")
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0 or args.num_workers < 0 or args.patch_size < 32:
        parser.error("Use positive epochs/batches, patch size >= 32, and nonnegative workers.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be finite and positive.")
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_source = HDRSDRPairDataset(args.data_dir, patch_size=args.patch_size, training=True, seed=args.seed)
    # A second directory scan can give the same index a different meaning.
    val_source = copy(train_source)
    val_source.training = False
    train_indices, val_indices = split_train_val_indices(train_source.paths, args.val_fraction)
    split_signature = _split_signature(train_source.paths, val_indices)
    train_dataset = Subset(train_source, train_indices)
    val_dataset = Subset(val_source, val_indices)

    device = resolve_training_device(args.device)
    generator = torch.Generator()
    loader_args = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda",
                       worker_init_fn=_init_worker)
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)
    model = EnhancementUNet().to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = LinearLR(optimizer, start_factor=0.2, total_iters=3)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - 3))
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[3])
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler(device=device.type, enabled=amp_enabled)
    best_val = float("inf")
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("seed", args.seed) != args.seed:
            raise ValueError("Use the original --seed when resuming training.")
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        # CPU checkpoints contain an empty scaler state. CUDA initializes
        # a fresh scale when continuing from one of these checkpoints.
        if amp_enabled and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_val = float(checkpoint.get("best_val", checkpoint.get("val_loss", float("inf"))))
        if (checkpoint.get("split_signature", split_signature) != split_signature
                or checkpoint.get("patch_size", args.patch_size) != args.patch_size):
            warnings.warn("Training data, validation split or patch size changed. Resetting best validation loss.")
            best_val = float("inf")
        if "scheduler" in checkpoint and cosine.T_max != max(1, args.epochs - 3):
            # A longer run would otherwise pass the old minimum and increase
            # the LR again. Retain the completed step on the new cosine curve.
            warnings.warn("Epoch budget changed. Adjusting the remaining cosine schedule.")
            cosine.T_max = max(1, args.epochs - 3)
            if start_epoch >= 3 and start_epoch < args.epochs:
                factor = 0.5 * (1 + math.cos(math.pi * (start_epoch - 3) / cosine.T_max))
                for group, base in zip(optimizer.param_groups, cosine.base_lrs):
                    group["lr"] = base * factor

    if start_epoch >= args.epochs:
        parser.error("--epochs must exceed the last completed epoch in the checkpoint.")

    def transfer(batch):
        return {key: value.to(device, non_blocking=amp_enabled)
                for key, value in batch.items() if key != "hdr_linear"}

    with SummaryWriter(log_dir=str(output_dir / "tensorboard")) as writer:
        for epoch in range(start_epoch, args.epochs):
            train_source.set_epoch(epoch)
            generator.manual_seed(args.seed + epoch)
            model.train()
            lr = optimizer.param_groups[0]["lr"]
            train_loss = 0.0
            for batch in tqdm(train_loader, desc=f"train {epoch+1}/{args.epochs}"):
                inputs = transfer(batch)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    pred = model(inputs["sdr_linear"])
                # Small residuals, weights and the loss reduction stay FP32.
                loss, _ = compute_loss(pred.float(), inputs)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Training loss is not finite.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=not amp_enabled)
                scaler.step(optimizer)
                scaler.update()
                train_loss += float(loss.detach()) * len(pred)
            scheduler.step()

            model.eval()
            val_loss = 0.0
            val_components: dict[str, float] = {}
            with torch.inference_mode():
                for batch in tqdm(val_loader, desc=f"val {epoch+1}/{args.epochs}"):
                    inputs = transfer(batch)
                    pred = model(inputs["sdr_linear"])
                    loss, losses = compute_loss(pred, inputs)
                    val_loss += float(loss) * len(pred)
                    for name, value in losses.items():
                        val_components[name] = val_components.get(name, 0.0) + float(value) * len(pred)
            train_loss /= len(train_dataset)
            val_loss /= len(val_dataset)
            if not math.isfinite(val_loss):
                raise FloatingPointError("Validation loss is not finite.")
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("lr", lr, epoch)
            for name, total_value in val_components.items():
                writer.add_scalar(f"loss_component/{name}", total_value / len(val_dataset), epoch)
            payload = {"model": model.state_dict(), "epoch": epoch, "seed": args.seed,
                       "split_signature": split_signature, "patch_size": args.patch_size,
                       "train_loss": train_loss, "val_loss": val_loss}
            if val_loss < best_val:
                best_val = val_loss
                with staged_file(output_dir / "best.pt") as path:
                    torch.save(payload, path)
            with staged_file(output_dir / "last.pt") as path:
                torch.save({**payload, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict(), "best_val": best_val}, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
