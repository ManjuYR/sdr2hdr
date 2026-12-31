# Training the enhancement maps

同梱の変換用モデルはそのまま利用できます。この手順は新しい学習候補を作る場合のものです。同梱モデルの重みは差し替えていません。小規模な通し試験と実写での画質評価は[監査記録](docs/AUDIT.md)で区別しています。

## Objective and model contract

Reduce excessive highlight expansion in skin, text, near-white areas and noisy shadows while preserving useful local contrast. The learned output is a correction to three heuristic maps. The application handles HDR rendering, gamut conversion, temporal stabilization and PQ encoding.

- The input tensor is `[N, 3, H, W]` in **linear BT.709 RGB** in [0, 1]. No BGR, PQ, sRGB coding or ImageNet normalization enters the network. The converter uses one frame at a time.
- The outputs are signed expansion, local contrast and protection residuals in that order. The application resizes each map to its analysis resolution, multiplies the residual by AI Strength, adds the heuristic base and clips each map to [0, 1]. Zero strength uses the base maps.
- Luminance uses 0.2126 R + 0.7152 G + 0.0722 B. The baseline local contrast uses an 11×11 replicated-border mean. The model normally runs at half the analysis dimensions with a 64-pixel minimum per dimension. The gain is applied at full resolution.
- The bundled `enhancement_model_reuse_v1.pt` is a three-level TorchScript export. The current `EnhancementUNet` in `src/sdr2hdr/model.py` has four levels, a depthwise bottleneck and a tanh head. Both satisfy the residual interface. Keep the bundled export for comparisons. Its serialized graph is not a resumable checkpoint for the current network.

## Source selection

Use high-bit-depth PQ/BT.2020 masters that you have permission to use. The preparation tool accepts tagged RGB or BT.2020 non-constant-luminance YCbCr. Check the tags against the actual recording. Set aside complete productions before making any clips, including alternate edits and encodes of the same material. Keep related shots in one split.

The original plan proposed LG Cymatic Jazz, Sony Bravia OLED, `videoplayback (1).webm` and `videoplayback.webm` for development. It reserved `videoplayback (2).webm` for an independent evaluation and excluded Life Untouched and `videoplayback (3).webm` due to persistent graphics. Those local masters were unavailable during this audit. The names are historical candidates, with availability, rights and signal properties to be checked before training.

Include a range of skin tones, foliage, skies, dark gradients, indoor lighting, specular highlights, subtitles, fine texture and moving subjects. Keep consecutive shots for a separate temporal test. Existing SDR-only validation clips can help assess artifacts, but cannot supply a ground-truth HDR grade.

## Prepare pairs

Install a suitable PyTorch build, FFmpeg and the project from the repository root. The paths below are examples. Use a fresh sample directory for each extraction configuration so older NPZ files cannot enter a new experiment.

```powershell
python -m pip install -e ".[train]"
python scripts/prepare_data.py --input-dir data/hdr_train --out-dir data/pairs_v1 --sample-every 120 --peak-nits 1000 --degradation-profiles natural,clipped,compressed,night --variants-per-profile 1
```

Use PyTorch 2.6 or newer and below 2.16. Model export and verification require `torch.jit.script` and `torch.jit.load`. Both were absent in the tested 2.16.0 CPU build.

The command scans files directly inside the source directory. It skips unsupported videos with a diagnostic. Check the output count and the skipped inputs. It samples decoded frames 0, 120, 240, … in this example. It does not duplicate frames for CFR conversion. One sample is stored per selected frame, degradation profile and variant.

1. Expand the source range, reconstruct nonlinear RGB, apply inverse PQ in absolute cd/m² and divide by `--peak-nits`. Use the same normalization across a training run.
2. Convert linear BT.2020 to BT.709 and clip channels to [0, 1.5]. This loses out-of-gamut colors and brighter samples, so the labels cannot teach unrestricted wide-gamut reconstruction.
3. Synthesize SDR in linear light with one exposure and shoulder stage. The profiles vary clipping, exposure, saturation, toe and color balance. Randomization is seeded by source name, sample index, profile and variant. Frame-dependent exposure makes the pairs unsuitable as a temporally coherent sequence.
4. Save HWC `sdr_linear` and `hdr_linear` arrays as float16 with `peak_nits` and zero-based `source_frame`. The dataset reads float32 and checks shape, finite values and range. Two 3840×2160 RGB float16 arrays occupy about 95 MiB before compression. Start with short clips and check actual storage use.

At startup the trainer checks that tagged pairs use the same scalar `peak_nits` in (0, 10000]. It rejects incompatible values across the training and validation split. Legacy pairs without a tag still load. Confirm their original normalization before mixing them with newer samples.

Training considers six crop positions, giving extra attention to sensitive colors, flat whites and shadows. Scoring large frames uses local neighborhoods around the candidates. Images smaller than the patch use reflected borders. Horizontal flipping is paired. SDR-only augmentation includes exposure clipping, gamma, noise and JPEG in sRGB. Validation uses a center crop without augmentation.

## Train, resume and export

```powershell
python scripts/train.py --data-dir data/pairs_v1 --output-dir runs/v1 --device cuda --epochs 50 --batch-size 8 --patch-size 256 --num-workers 4 --seed 17 --val-fraction 0.1
tensorboard --logdir runs/v1/tensorboard
```

The example is a starting point. Reduce batch size or worker count if memory is limited. `--device auto` checks CUDA, XPU, MPS and CPU. The code uses AdamW, gradient norm clipping at 1, a three-epoch linear warm-up and a cosine decay. On CUDA the model forward pass uses automatic mixed precision, and the loss and validation run in float32.

Validation groups samples by source stem before `_frame_` and holds out the last groups in sorted order. For one source the fallback holds out the last distinct `source_frame` values with all their variants and warns about the lack of independence. The file counter can refer to different frames at different sampling intervals. An entirely legacy clip uses numeric filename counters. If a single clip mixes tagged and untagged frames, prepare all variants together in a fresh directory. A single distinct frame is insufficient. The script cannot identify related videos under different filenames. Verify assignments manually and keep the final test set entirely outside `--data-dir`.

Targets come from the relative linear brightness difference, detail in the HDR target, and heuristics for skin, clipped whites, low light, text and sensitive colors. Subtract the base maps to obtain residual labels. Protection is reconstructed before weighting the other losses. The tone term is a luminance proxy. The loss does not simulate HEVC, viewer tone mapping or the full temporal pipeline.

| Loss component | Multiplier |
| --- | ---: |
| Expansion, with asymmetric penalty on overshoot | 1.00 |
| Local contrast | 0.50 |
| Protection | 0.75 |
| Tone proxy | 0.60 |
| Sensitive colors | 0.45 |
| Shadows | 0.35 |
| Near-white roll-off | 0.40 |
| Spatial total variation of expansion | 0.01 |

`last.pt` includes model, optimizer, schedule, scaler, epoch and best validation loss. `best.pt` is for export. Each is staged before replacement. For an interrupted run, pass the same total epoch budget, seed and data settings. The per-item augmentations and loader shuffle use the epoch number. Worker count can change. A changed dataset, split or patch size invalidates the previous best-loss comparison in new checkpoints. Extending the total budget adjusts the cosine schedule. Neither change reproduces the uninterrupted experiment. GPU kernels and library versions may also affect exact reproducibility.

```powershell
python scripts/train.py --data-dir data/pairs_v1 --output-dir runs/v1 --device cuda --epochs 50 --batch-size 8 --patch-size 256 --num-workers 4 --seed 17 --val-fraction 0.1 --resume runs/v1/last.pt
python scripts/export_model.py --checkpoint runs/v1/best.pt --output models/candidate_v1.pt --format torchscript
```

Only use trusted checkpoints. The exporter loads weights on CPU and checks the serialized TorchScript graph on a non-square input. For optional ONNX export, install `python -m pip install -e ".[train,onnx]"` and select `--format both`. This writes a CPU-portable TorchScript file and an opset 17 ONNX graph with dynamic height and width. The application loads the TorchScript file.

Keep the checkpoint and both export targets at distinct paths. The exporter prepares both formats before replacing either output, so a missing ONNX dependency leaves the earlier TorchScript file intact. The final two file replacements happen separately. Use a new output name for each experiment and verify both files before adopting them.

## Decide whether to replace the model

Compare the bundled model, the candidate and AI Strength 0 on identical clips. Hold the encoder, EOTF, tone, preset, resolution and precision constant for each comparison. Test both `reference` and `vivid` and inspect native-size crops on an HDR display. Record peak and average MaxRGB, CIE Y, clipping, edge halos and errors in neutral and skin patches. Use ΔE ITP against an aligned, appropriately graded reference where one exists. Record speed and memory as well as losses.

Inspect scene boundaries, stationary backgrounds and moving edges for residual flicker, lag and trails. The current training objective is per-frame and total variation is spatial. Before adding a temporal loss, prepare aligned sequences with consistent degradation, scene-cut labels, motion compensation and occlusion masks. Compare a motion-compensated consistency term against the current single-frame baseline. A lower synthetic validation loss alone does not establish a visual improvement.
