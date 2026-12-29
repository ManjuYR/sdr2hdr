> [!IMPORTANT]
> **フォーク元の作者からのお知らせ / A message from the upstream author**
>
> Due to the weakening Japanese yen, it has become increasingly difficult to afford not only the equipment needed to continue development, but even basic daily necessities. If you find this project useful, please consider supporting its development. Your help would mean a great deal.
>
> [Support this project on Buy Me a Coffee](https://buymeacoffee.com/eaglejp2b)

# sdr2hdr

[日本語](#日本語) · [クイックスタート](#quick-start) · [English](#english) · [Quick Start](#quick-start-1) · [変更履歴 / Changelog](docs/changelog/0.2.0.md)

## 日本語

SDR 動画を HDR10 向けに変換する Python ツールです。GUI と CLI の両方を備えています。

同梱の学習済みモデル `models/enhancement_model_reuse_v1.pt` を使って、手元の PC で変換できます。GUI では `AI Model` から選び、CLI では `--model-path` で指定します。

### Overview

[jpneagle/sdr2hdr](https://github.com/jpneagle/sdr2hdr) をもとに、画質、変換速度、保存時の安全性を改善したフォークです。

- 入力は通常の SDR 動画です。PQ・HLG の HDR 動画は対象外です。
- 出力は HDR10 メタデータ付きの HEVC Main 10（10 ビット）動画です。
- GUI は複数の動画を順番に変換するキューに対応しています。
- AI モデルは `models/` フォルダ内の `.pt` ファイルを使用します。

### Differences

[フォーク元の `e88923d`](https://github.com/jpneagle/sdr2hdr/tree/e88923d7e777b402db3fb3b188c803f57ddf747f) と同じモデルを使い、以下を改善しました。

- **画質** — 髪の毛や細い線を保つため、元の解像度で明るさを補正します。場面の切り替わりで前のシーンの明るさを引きずりにくくしました。
- **HDR10 と音声** — 映像から明るさの情報を測定します。音声と映像の開始時刻の差を反映し、音ずれを抑えます。
- **速度** — CPU と NVIDIA GPU の両方で変換を高速化しました。[検証済み環境とパフォーマンス](#検証済み環境とパフォーマンス) に実測値を掲載しています。
- **ファイル保護** — 保存前に変換結果を検査します。失敗やキャンセルで既存の出力を上書きしません。

### Requirements

- Python 3.11 以上。GUI には Tkinter が必要です。
- 同じビルドの [FFmpeg と ffprobe](https://ffmpeg.org/download.html) を PATH に追加してください。`-fps_mode`、`hevc_metadata` と、10 ビット HEVC を出力できるエンコーダー（`libx265` 推奨）が必要です。
- 既定の AI 処理には PyTorch 2.2 以上 2.16 未満が必要です。
- RTX Video SDK 超解像を使う場合は、対応する NVIDIA RTX GPU と `nvidia-vfx` が必要です。
- Intel OpenVINO 超解像を使う場合は、`openvino` と初回のモデル取得用のインターネット接続が必要です。
- ハードウェアエンコードには、対応する GPU、ドライバーと、使用するエンコーダーに対応した FFmpeg が必要です。

GUI の `Backend` は映像の処理方法、`Encoder` は動画の圧縮方法を選ぶ項目です。

| OS | Backend | Encoder |
| --- | --- | --- |
| Windows | Auto、CUDA、XPU、CPU / NumPy、CPU / PyTorch | NVENC（既定）、QSV、libx265 |
| macOS | Auto、MPS、CPU / NumPy、CPU / PyTorch | VideoToolbox（既定）、libx265 |
| Linux | Auto、CUDA、XPU、CPU / NumPy、CPU / PyTorch | libx265（既定）、NVENC、QSV |
| その他 | Auto、CPU / NumPy、CPU / PyTorch | libx265 |

`Auto` は利用可能な GPU を優先します。CUDA や XPU を使う場合は、対応する [PyTorch](https://pytorch.org/get-started/locally/) を選んでください。GPU がない場合は `CPU / NumPy` と `libx265` の組み合わせで変換できます。

対応する Intel GPU では `QSV (Fast on Intel)` で Quick Sync Video を使えます。ハードウェアエンコーダーの初期化失敗などを検出すると、既定では `libx265` で再試行します。

### Setup

[ソースの ZIP](https://github.com/ManjuYR/sdr2hdr/archive/refs/heads/main.zip) を展開するか Git で取得し、`pyproject.toml` があるフォルダで実行します。以下は Windows PowerShell の例です。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ai]"
ffmpeg -version
ffprobe -version
```

macOS と Linux では 2 行目を `source .venv/bin/activate` に置き換えます。GPU 用の PyTorch を導入する場合は、仮想環境を有効にしてから 3 行目の前にインストールします。

RTX Video SDK 超解像も使う場合は、3 行目を次のコマンドに置き換えます。`nvidia-vfx` も導入されます。

```powershell
python -m pip install -e ".[ai,rtx]"
```

Intel OpenVINO 超解像も使う場合は、3 行目を次のコマンドに置き換えます。

```powershell
python -m pip install -e ".[ai,intel]"
```

同梱モデルは次の場所にあります。

```text
models/
  enhancement_model_reuse_v1.pt
```

### Quick Start

#### GUI

```powershell
python -m sdr2hdr.gui
```

インストール後は `sdr2hdr-gui` でも起動できます。元の映像と明るさを比較したい場合は、`Tone` を `reference` にして試してください。

- `Input` に元の動画、`Output` に新しい保存先を指定
- `Preset` は既定で `portrait`
- `Tone` は既定で `vivid`、`Input EOTF` は既定で `auto`（動画ごとに自動判定）
- `Peak Nits` は空欄でプリセットの目標ピーク輝度を使用。`portrait` では 800 nits
- `Output Size` は既定で `Source`。高解像度出力が必要な場合は `2x`、`4x`、または `Custom`
- `Custom` では `Target Size` に `3840 x 2160` のような偶数解像度を指定
- `Upscale Engine` は既定で `FFmpeg Scaler`。RTX Video SDK を使う場合は `RTX Video SDK`、Intel OpenVINO 超解像を使う場合は `Intel OpenVINO SR` を選択
- `AI Model` で `models/` 内の `.pt` を選択
- `AI Strength` の既定値は `portrait` の場合 `0.25`
- `Add To Queue` または `Add Files` でキューへ追加
- `Start Queue` で順次変換
- 完了後は `Open Output` で動画を、`Open Folder` で保存先を開く

#### CLI

`input.mp4` を手元のファイル名に置き換えます。空白を含むパスは `"C:\My Videos\input.mp4"` のように引用符で囲みます。まずはテレビ向け SDR 動画の冒頭を最大 120 フレームだけ変換してみましょう。

```powershell
python -m sdr2hdr.cli input.mp4 preview.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --tone reference --max-frames 120
```

同じ設定で全編を変換するには `--max-frames 120` を外し、出力名を変更します。次は既定の設定（`vivid`、`auto`）で全編を変換する例です。

```powershell
python -m sdr2hdr.cli input.mp4 output_hdr.mp4 --model-path models\enhancement_model_reuse_v1.pt
```

`output_path` を省略した場合は、入力ファイル名の末尾に `_hdr` を付けた名前が自動生成されます。次の例では `input_hdr.mp4` に保存されます。

```powershell
python -m sdr2hdr.cli input.mp4 --model-path models\enhancement_model_reuse_v1.pt
```

**既存の出力先を指定すると、変換成功時にファイルが置き換わります。** 元動画と異なる名前を使い、一時動画と完成品の両方を置ける空き容量を確保してください。

### Sample Video

フォーク元の比較サンプルです。左が元の SDR 映像、右が `sdr2hdr` で変換した HDR 映像です。

[![SDR→HDR 比較サンプル](https://img.youtube.com/vi/2OFI6urxHxI/maxresdefault.jpg)](https://youtu.be/2OFI6urxHxI)

このフォークの画質を確認するには、手元の動画を短く変換し、HDR10 対応の画面とプレーヤーで再生してください。

### GUI

#### Main Controls

- `Preset`
  - 既定値は `portrait`。ほかに `poc`、`balanced`、`high` を選択可能
- `HDR Style`
  - `natural`（既定）は標準、`cinematic` はハイライトと細部を強調、`night` は暗部の持ち上げを抑える設定
- `Tone`
  - `vivid`（既定）は SDR の白を目標ピークまで明るくする設定。`reference` は均一な白を 203 nits に置き、それ以上の明るさをハイライト用に確保
- `Peak Nits`
  - `Tone` の横に目標ピーク輝度を入力。`vivid` は 1〜10,000 nits、`reference` は 203〜10,000 nits
  - 入力した数値はプリセットを変えても維持されます。空欄に戻すと、欄の横に表示されたプリセット値を使います。
- `Input EOTF`
  - `auto`（既定）は元動画のタグと画素形式から判定。手動で指定する場合は、テレビ向け動画なら `bt1886`、sRGB の画面収録なら `srgb`
- `Upscale Engine`
  - `FFmpeg Scaler`（既定）、`RTX Video SDK`、または `Intel OpenVINO SR`
  - `FFmpeg Scaler` は拡大と縮小に対応。超解像を使うには `Output Size` を `2x` などに変更。`RTX Video SDK` と `Intel OpenVINO SR` は HDR 変換前に SDR 映像を拡大
- `Output Size`
  - `Source`（既定）、`2x`、`4x`、`Custom` から出力解像度を選択
- `Target Size`
  - `Output Size` が `Custom` の場合に使用する明示的な偶数解像度
- `Scaler`
  - 既定値は `Lanczos`。`FFmpeg Scaler` で拡大・縮小する方法を選択
- `SR Settings`
  - RTX Video SDK では品質を `Low`、`Medium`、`High`（既定）、`Ultra` から選択
  - Intel OpenVINO SR ではモデル（`sr-1032` または `sr-1033`）と処理先（`AUTO`、`CPU`、`GPU`）を選択
- `Encoder`
  - 環境に応じて `libx265`、`NVENC`、`QSV`、`VideoToolbox` を選択
- `Speed/Quality`
  - `libx265` は `Preview`、`Balanced`（既定）、`Final`。`NVENC` は `balanced`（既定）、`final`
  - `final` はファイルが大きくなる場合があります。NVENC の `final` には High tier 対応の再生環境が必要です。
- `Backend`
  - 通常は `Auto`。隣の精度設定は `fp32` が既定で、CUDA での AI 推論には `fp16` も選択可能
- `AI Model`
  - `models/` 直下の `.pt` をプルダウン表示
- `Refresh`
  - `models/` を再スキャン
- `AI Strength`
  - 0〜1 で AI による補正の強さを調整。プリセットを変えるとその既定値に戻ります。
- `Measure MaxCLL and MaxFALL after encoding (extra decode pass)`
  - 映像の最大輝度（MaxCLL）と、各フレームの平均輝度の最大値（MaxFALL）を測ります。既定では圧縮前に測ります。オンにすると圧縮後の映像を全編読み直すため、処理時間が延びます。

#### Preset / HDR Style / Tone の使い分け

3 つとも絵に影響しますが、役割が異なります。

- `Preset` は **何を変換するか** で選びます。人物中心なら `portrait` から試してください。
- `HDR Style` は **仕上がりの雰囲気** で選びます。迷ったら `natural` がおすすめです。
- `Tone` は **明るさの基準** です。明るさの変化を強く出すなら `vivid`、白い服や雲が明るすぎると感じたら `reference` を試してください。

**GUI と CLI の `Input EOTF` はどちらも `auto` が既定です。** 伝達関数のタグがない場合は RGB 映像を `srgb`、一般的な YUV 映像を `bt1886` として扱います。タグが誤っている場合は手動で指定してください。

GUI ではこれらの項目にマウスを乗せると説明が表示されます。

#### Queue

GUI は複数ジョブの連続実行に対応しています。

- `Add To Queue`
  - 現在の入力と設定をキューに追加
- `Add Files`
  - 同じ設定で複数ファイルを追加。出力名は入力ごとに自動生成
- `Remove Selected`
  - 選択中の項目をキューから削除
- `Clear Queue`
  - キューを全削除
- `Start Queue`
  - キューを順に処理。待機中の項目がなければ現在の設定で変換を開始
- `Stop Current`
  - 実行中のジョブを中止し、残りのキューを一時停止

#### Queue Status

キューには次の 7 種類の状態が表示されます。

- `QUEUED` 待機中
- `STARTING` 準備中
- `RUNNING` 変換中
- `CANCELLING` 中止処理中
- `OK` 完了
- `FAILED` 失敗
- `CANCELLED` 中止済み

`Stop Current` を押した場合は、まず `CANCELLING` になり、終了時に `CANCELLED` へ確定します。

ジョブが `FAILED` になると、原因が `Log` に記録され、通常は次のジョブに進みます。登録後に入力動画、モデル、出力先の変更を検出した場合は、そのジョブを実行しません。ファイルを確認して登録し直してください。

#### Cancel Behavior

- 処理済みのフレームがあれば、変換できたところまで保存を試みます。保存先に同名のファイルがある場合は `output.partial.mp4` などの別名を使います。
- 部分保存に成功すると `Partial output saved to` に続いて実際の保存先が表示されます。
- 残りのジョブは `Start Queue` で再開できます。中止したジョブを最初からやり直す場合は、もう一度キューに追加します。

### CLI

`python -m sdr2hdr.cli --help` で全オプションを確認できます。インストール後は `sdr2hdr` コマンドでも起動できます。

- `input_path` は必須
- `output_path` は省略可能。MP4、M4V、MOV、MKV は元の拡張子、WebM は MKV、その他は MP4 を使用
- `--model-path` は必須。信頼できる TorchScript モデル（`.pt`）を指定
- `--preset` の既定値は `portrait`
- `--hdr-style` は `natural`（既定）、`cinematic`、`night`
- `--backend` は `auto`（既定）、`numpy`、`torch-cpu`、`cuda`、`xpu`、`mps`
- `--encoder` は `libx265`（CLI の既定）、`hevc_nvenc`、`hevc_qsv`、`hevc_videotoolbox`
- `--x265-mode` は `preview`、`balanced`（既定）、`final`。`--nvenc-mode` は `balanced`（既定）、`final`
- `--ai-strength` は 0〜1。省略時はプリセットに従い、`portrait` では `0.25`
- `--tone` は `vivid`（既定）または `reference`。`--peak-nits` で目標ピークを変更可能
- `--input-eotf` は `auto`（既定）、`srgb`、`bt1886`、`linear`、`gamma22`、`gamma28`
- `--max-frames 120` は先頭から最大 120 フレームを出力。`--measure-decoded` は圧縮後の明るさ情報を測定
- `--upscale-engine` は `ffmpeg`（既定）、`rtx-video`、または `intel-vino`
- `--output-scale` は出力の拡大・縮小倍率（既定 `1.0`、最大 `4.0`）。`2.0` で 1080p から 4K へ拡大
- `--target-resolution` は `3840x2160` のように偶数の幅と高さを指定。倍率を変える場合はどちらか一方を使用
- `--scaler` は `lanczos`（既定）、`bicubic`、`bilinear`
- `--rtx-video-quality` は RTX Video SDK 使用時の超解像品質。`low`、`medium`、`high`（既定）、`ultra`
- `--intel-sr-model` は Intel OpenVINO 超解像モデル。`sr-1032`（既定、4 倍）または `sr-1033`（3 倍）
- `--intel-sr-device` は Intel OpenVINO 推論デバイス。`AUTO`（既定）、`CPU`、`GPU`

1080p の動画を `libx265` と Lanczos で 4K に拡大する例です。

```powershell
python -m sdr2hdr.cli input.mp4 output_4k.mp4 `
  --preset portrait `
  --backend auto `
  --encoder libx265 `
  --x265-mode balanced `
  --model-path models\enhancement_model_reuse_v1.pt `
  --ai-strength 0.25 `
  --output-scale 2.0 `
  --scaler lanczos
```

NVIDIA GPU で映像を処理し、NVENC で圧縮した映像の明るさを測定する例です。

```powershell
python -m sdr2hdr.cli input.mp4 output_nvenc.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --backend cuda --encoder hevc_nvenc `
  --tone reference --input-eotf bt1886 --measure-decoded
```

RTX Video SDK 超解像で幅と高さを 2 倍にする例です。

```powershell
python -m sdr2hdr.cli input.mp4 output_rtx.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --upscale-engine rtx-video `
  --output-scale 2.0 `
  --rtx-video-quality high
```

Intel OpenVINO 超解像で 1080p から 4K に拡大する例です。処理先は `AUTO` で自動選択します。

```powershell
python -m sdr2hdr.cli input.mp4 output_intel.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --upscale-engine intel-vino `
  --intel-sr-model sr-1032 `
  --intel-sr-device AUTO `
  --target-resolution 3840x2160
```

Intel OpenVINO 超解像は、初回に必要な Open Model Zoo のモデルを `~/.cache/sdr2hdr/intel_models/` にダウンロードします。保存先は `SDR2HDR_INTEL_MODELS_DIR` で変更できます。

CLI で中止するときは `Ctrl+C` を 1 回押し、中止処理が終わるまで待ちます。部分保存に成功すると保存先が表示されます。部分保存が不要な場合は `--discard-partial-output-on-cancel` を指定してください。

### Models

- GUI は `models/` フォルダを参照します。
- 参照先は環境変数 `SDR2HDR_MODELS_DIR` で上書きできます。
- 読み込むのは `.pt` ファイルのみです。
- CLI では `--model-path` に明示指定します。

モデルが一覧にないときは、配置先を確認して `Refresh` を押してください。出所の分からないモデルは読み込まないでください。

複数のモデルを使う場合は、ファイル名に日付やバージョンを入れると見分けやすくなります。

### Notes

- 画面全体が明るすぎる場合は `reference` を試し、暗部のノイズが目立つ場合は `HDR Style` を `night` に変更して比較してください。SDR で白飛びした模様は復元できません。
- 目標ピークを 1,000 nits にするには、GUI の `Peak Nits` に `1000` と入力するか、CLI で `--peak-nits 1000` を指定します。
- 可変フレームレート（VFR）の動画は、平均フレームレートに合わせた固定フレームレート（CFR）に変換します。
- 空や暗部のグラデーションに段差が出にくいよう、ディザリングを適用します。
- 音声は可能な限りコピーし、保存形式に応じて一部を AAC に変換します。字幕トラック、チャプター、添付ファイルは引き継ぎません。字幕の保護は映像に焼き込まれた文字が対象です。
- `.onnx` や学習途中のチェックポイントは変換用モデルに使えません。`--backend numpy --ai-strength 0` で AI 推論を省く場合も `.pt` の指定は必要です。

### Benchmarks

Windows 11、Ryzen 9 9950X3D、GeForce RTX 5080、Python 3.13、PyTorch 2.14.1（CUDA 13.0）で測定しました。原寸、同じモデル、`portrait`、`natural`、`vivid`、BT.1886、FP32 で、ウォームアップ 1 回を除く 5 回の中央値です。

| 入力と処理方法 | フォーク元（`e88923d`） | このフォーク |
| --- | ---: | ---: |
| 1080p・CUDA / NVENC | 25.99 fps | 99.07 fps |
| 2160p・CUDA / NVENC | 6.77 fps | 22.61 fps |
| 360p・CPU / x265 | 9.70 fps | 31.95 fps |

短い動画での実測値です。4K では 30 fps に届かず、同じ圧縮設定でも出力ファイルは大きくなりました。別の試験で RTX Video SDK と OpenVINO（CPU）による超解像も確認しました。[測定条件と画質の検証](docs/AUDIT.md)

### Untested

MPS、XPU、VideoToolbox の実機動作と、QSV でのエンコード成功は未確認です。QSV は初期化失敗時に x265 に切り替わることを確認しました。校正済みの HDR 画面での表示や、同じ場面の HDR 原版との一致は評価していません。

### TODO

- 4K 動画の変換時間の短縮
- 暗部のノイズや字幕の縁の色にじみの低減
- 実写映像や、複数の HDR 対応テレビ・プレーヤーでの再生確認

[技術資料](docs/TECHNICAL.md) · [モデルの学習](TRAINING_PLAN.md)

### License

This project is licensed under the MIT License.

## English

`sdr2hdr` is a Python tool for converting SDR video to HDR10. It provides both a GUI and a CLI.

Use the bundled TorchScript model `models/enhancement_model_reuse_v1.pt` to convert video on your computer. Select it under `AI Model` in the GUI or pass its path with `--model-path` in the CLI.

### Overview

This is an enhanced fork of [jpneagle/sdr2hdr](https://github.com/jpneagle/sdr2hdr) with improvements to picture quality, conversion speed and file handling.

- Use ordinary SDR video as input. PQ and HLG sources are already HDR and are rejected.
- Output is 10-bit HEVC Main 10 video with HDR10 metadata.
- The GUI supports queued batch processing.
- AI models are loaded from `.pt` files in the `models/` folder.

### Differences

This fork uses the same model as [upstream `e88923d`](https://github.com/jpneagle/sdr2hdr/tree/e88923d7e777b402db3fb3b188c803f57ddf747f).

- **Picture quality** — Brightness adjustments preserve fine lines and hair by working at source resolution. Scene changes are less likely to carry brightness adjustments from the last shot.
- **HDR10 and audio** — The converter measures light levels from the picture and accounts for the start times of video and audio tracks.
- **Speed** — CPU and NVIDIA GPU conversion are faster in the [tested configurations](#tested-environment-and-performance).
- **File safety** — The converter checks the finished file before replacing the destination. Failed or cancelled jobs leave existing exports intact.

### Requirements

- Python 3.11 or newer, with Tkinter for the GUI.
- Matching [FFmpeg and ffprobe](https://ffmpeg.org/download.html) builds on PATH. Choose a build with `-fps_mode`, `hevc_metadata` and a 10-bit HEVC encoder such as `libx265`.
- PyTorch 2.2 or newer and below 2.16 for the default AI settings.
- A compatible NVIDIA RTX GPU and `nvidia-vfx` for RTX Video SDK super resolution.
- `openvino` and internet access for the initial Intel OpenVINO model download.
- Compatible hardware, drivers and an FFmpeg build with the chosen encoder for hardware encoding.

In the GUI, `Backend` selects how frames are processed. `Encoder` selects how the result is compressed.

| OS | Backend | Encoder |
| --- | --- | --- |
| Windows | Auto, CUDA, XPU, CPU / NumPy, CPU / PyTorch | NVENC (default), QSV, libx265 |
| macOS | Auto, MPS, CPU / NumPy, CPU / PyTorch | VideoToolbox (default), libx265 |
| Linux | Auto, CUDA, XPU, CPU / NumPy, CPU / PyTorch | libx265 (default), NVENC, QSV |
| Other | Auto, CPU / NumPy, CPU / PyTorch | libx265 |

`Auto` prefers a GPU when available. Install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) for CUDA or XPU. On a CPU-only machine, choose `CPU / NumPy` and `libx265`.

On supported Intel GPUs, select `QSV (Fast on Intel)` for Quick Sync Video. By default the converter retries with `libx265` if it detects a hardware encoder failure such as an initialization error.

### Setup

Clone the repository or extract the [source ZIP](https://github.com/ManjuYR/sdr2hdr/archive/refs/heads/main.zip). Run these commands beside `pyproject.toml` in Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ai]"
ffmpeg -version
ffprobe -version
```

On macOS or Linux, replace the second line with `source .venv/bin/activate`. For GPU acceleration, install your GPU build of PyTorch in the virtual environment before running the third line.

For RTX Video SDK super resolution, replace the third line with the following command. It also installs `nvidia-vfx`.

```powershell
python -m pip install -e ".[ai,rtx]"
```

For Intel OpenVINO super resolution, use this command for the third line.

```powershell
python -m pip install -e ".[ai,intel]"
```

The bundled model is here.

```text
models/
  enhancement_model_reuse_v1.pt
```

### Quick Start

#### GUI

```powershell
python -m sdr2hdr.gui
```

You can also launch the installed `sdr2hdr-gui` command. Try `reference` to compare brightness with the source.

- Set `Input` and choose a new path for `Output`
- `Preset` defaults to `portrait`
- `Tone` defaults to `vivid` and `Input EOTF` defaults to `auto` for each video
- Leave `Peak Nits` blank to use the preset's target peak, 800 nits for `portrait`
- `Output Size` defaults to `Source`. Choose `2x`, `4x` or `Custom` to resize the output
- `Custom` uses `Target Size`, such as `3840 x 2160`, and requires even dimensions
- `Upscale Engine` defaults to `FFmpeg Scaler`. Select `RTX Video SDK` or `Intel OpenVINO SR` for super resolution
- Select a `.pt` model from `AI Model`
- `AI Strength` defaults to `0.25` with `portrait`
- Add jobs with `Add To Queue` or `Add Files`
- Run them with `Start Queue`
- Use `Open Output` to play the result or `Open Folder` to see where it was saved

#### CLI

Replace `input.mp4` with your file. Quote paths that contain spaces, such as `"C:\My Videos\input.mp4"`. For a short preview of TV footage, try the first 120 frames.

```powershell
python -m sdr2hdr.cli input.mp4 preview.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --tone reference --max-frames 120
```

To convert the entire file with these settings, remove `--max-frames 120` and choose another output name. The following command uses the default settings (`vivid` and `auto`) for the whole file.

```powershell
python -m sdr2hdr.cli input.mp4 output_hdr.mp4 --model-path models\enhancement_model_reuse_v1.pt
```

If `output_path` is omitted, the tool appends `_hdr` to the name. This example creates `input_hdr.mp4`.

```powershell
python -m sdr2hdr.cli input.mp4 --model-path models\enhancement_model_reuse_v1.pt
```

**A successful conversion replaces an existing destination.** Choose a path separate from the source and reserve enough space for the temporary video and the finished file.

### Sample Video

This example from the upstream project shows the original SDR video on the left and the converted HDR video on the right.

[![SDR to HDR comparison sample](https://img.youtube.com/vi/2OFI6urxHxI/maxresdefault.jpg)](https://youtu.be/2OFI6urxHxI)

To evaluate this fork, convert a short clip and play it on an HDR10 display with an HDR-capable player.

### GUI

#### Main Controls

- `Preset`
  - `portrait` is the default. Other choices are `poc`, `balanced` and `high`
- `HDR Style`
  - Start with `natural` (default). Use `cinematic` to emphasize highlights and detail or `night` to limit shadow lift
- `Tone`
  - `vivid` (default) maps SDR white to the target peak. `reference` places flat white at 203 nits and leaves room for highlights
- `Peak Nits`
  - Enter the target peak beside `Tone`. Use 1–10,000 nits for `vivid` or 203–10,000 nits for `reference`.
  - Changing presets keeps your override. Clear the field to use the preset value shown beside it.
- `Input EOTF`
  - `auto` (default) reads the source tags and pixel format. To override it, choose `bt1886` for TV footage or `srgb` for sRGB screen recordings.
- `Upscale Engine`
  - `FFmpeg Scaler` (default), `RTX Video SDK`, or `Intel OpenVINO SR`
  - Use `FFmpeg Scaler` to enlarge or reduce the image. For super resolution, choose a larger `Output Size` such as `2x`. RTX Video SDK and Intel OpenVINO SR enlarge SDR frames before HDR conversion
- `Output Size`
  - `Source` (default), `2x`, `4x`, or `Custom`
- `Target Size`
  - Exact even output resolution used when `Output Size` is `Custom`
- `Scaler`
  - Select the resampling method for `FFmpeg Scaler`. The default is `Lanczos`
- `SR Settings`
  - RTX Video SDK offers `Low`, `Medium`, `High` (default) and `Ultra` quality
  - Intel OpenVINO SR offers the `sr-1032` and `sr-1033` models and the `AUTO`, `CPU` and `GPU` devices
- `Encoder`
  - `libx265`, `NVENC`, `QSV` or `VideoToolbox` depending on platform
- `Speed/Quality`
  - For `libx265` choose `Preview`, `Balanced` (default) or `Final`. For NVENC choose `balanced` (default) or `final`
  - Final mode can increase file size. NVENC `final` requires High tier playback support
- `Backend`
  - Start with `Auto`. The adjacent precision control defaults to `fp32`. CUDA model inference also supports `fp16`
- `AI Model`
  - Dropdown populated from `.pt` files in `models/`
- `Refresh`
  - Rescans `models/`
- `AI Strength`
  - Adjust the model's contribution from 0 to 1. Changing presets resets the slider to the preset default
- `Measure MaxCLL and MaxFALL after encoding (extra decode pass)`
  - Decode the entire video to measure its peak and maximum frame-average light levels after compression. This takes longer than the default measurement before compression

#### Choosing between Preset, HDR Style, and Tone

All three affect the picture, but they answer different questions.

- Choose `Preset` for **what you are converting**. Start with `portrait` for people.
- Choose `HDR Style` for **the look you want**. Try `natural` if unsure.
- Choose `Tone` for **brightness**. Use `vivid` for a stronger effect or try `reference` if white clothes or clouds look too bright.

**The GUI and CLI both default to `auto` for `Input EOTF`.** Without a transfer tag, RGB video uses `srgb` and typical YUV video uses `bt1886`. If the tags are incorrect, select the transfer function manually.

Hover over these controls in the GUI to see tips.

#### Queue

The GUI supports multi-job queue execution.

- `Add To Queue`
  - Adds the current form values to the queue
- `Add Files`
  - Adds multiple files with the same settings and generates a destination for each input
- `Remove Selected`
  - Removes selected queue items
- `Clear Queue`
  - Clears the queue
- `Start Queue`
  - Processes queued jobs in order. If no jobs are waiting, starts a conversion with the current settings
- `Stop Current`
  - Cancels the current job and pauses the remaining queue

#### Queue Status

The queue displays seven states.

- `QUEUED` Waiting
- `STARTING` Preparing
- `RUNNING` Converting
- `CANCELLING` Stopping
- `OK` Completed
- `FAILED` Failed
- `CANCELLED` Cancelled

If you press `Stop Current`, the job first moves to `CANCELLING` and then settles on `CANCELLED`.

When a job becomes `FAILED`, the error is written to `Log` and the queue normally advances. If the converter detects changes to an input, model or destination while a job is waiting, it skips that job. Check the files and add the job again.

#### Cancel Behavior

- If any frames have been processed, the converter tries to save them. If the destination already exists, it chooses a separate name such as `output.partial.mp4`.
- After a successful partial save, the GUI displays `Partial output saved to` followed by the actual path.
- Click `Start Queue` to continue with the remaining jobs. Add the cancelled job again to restart it from the beginning.

### CLI

Run `python -m sdr2hdr.cli --help` for all options. The installed `sdr2hdr` command also works.

- `input_path` is required
- `output_path` is optional. MP4, M4V, MOV and MKV retain their extensions. WebM becomes MKV. Other inputs default to MP4
- `--model-path` is required and must point to a trusted TorchScript `.pt` model
- `--preset` defaults to `portrait`
- `--hdr-style` is `natural` (default), `cinematic`, or `night`
- `--backend` supports `auto` (default), `numpy`, `torch-cpu`, `cuda`, `xpu` and `mps`
- `--encoder` supports `libx265` (CLI default), `hevc_nvenc`, `hevc_qsv` and `hevc_videotoolbox`
- `--x265-mode` supports `preview`, `balanced` (default) and `final`. `--nvenc-mode` supports `balanced` (default) and `final`
- `--ai-strength` ranges from 0 to 1. The default comes from the preset and is `0.25` for `portrait`
- `--tone` is `vivid` (default) or `reference`. Use `--peak-nits` to change the target peak
- `--input-eotf` supports `auto` (default), `srgb`, `bt1886`, `linear`, `gamma22` and `gamma28`
- `--max-frames 120` limits the output to the first 120 frames. `--measure-decoded` measures light levels after compression
- `--upscale-engine` is `ffmpeg` (default), `rtx-video`, or `intel-vino`
- `--output-scale` sets the output size multiplier (default `1.0`, maximum `4.0`). Use `2.0` for 1080p to 4K
- `--target-resolution` sets an exact even size such as `3840x2160`. Choose either a scale factor or a target size
- `--scaler` is `lanczos` (default), `bicubic`, or `bilinear`
- `--rtx-video-quality` offers `low`, `medium`, `high` (default) and `ultra`
- `--intel-sr-model` selects `sr-1032` (default, 4x) or `sr-1033` (3x)
- `--intel-sr-device` selects `AUTO` (default), `CPU` or `GPU`

Use `libx265` and Lanczos to upscale a 1080p video to 4K.

```powershell
python -m sdr2hdr.cli input.mp4 output_4k.mp4 `
  --preset portrait `
  --backend auto `
  --encoder libx265 `
  --x265-mode balanced `
  --model-path models\enhancement_model_reuse_v1.pt `
  --ai-strength 0.25 `
  --output-scale 2.0 `
  --scaler lanczos
```

Use an NVIDIA GPU for processing, encode with NVENC and measure the compressed video.

```powershell
python -m sdr2hdr.cli input.mp4 output_nvenc.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --backend cuda --encoder hevc_nvenc `
  --tone reference --input-eotf bt1886 --measure-decoded
```

Use RTX Video SDK super resolution to double the width and height.

```powershell
python -m sdr2hdr.cli input.mp4 output_rtx.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --upscale-engine rtx-video `
  --output-scale 2.0 `
  --rtx-video-quality high
```

Use Intel OpenVINO super resolution for 1080p to 4K and let `AUTO` select the device.

```powershell
python -m sdr2hdr.cli input.mp4 output_intel.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --upscale-engine intel-vino `
  --intel-sr-model sr-1032 `
  --intel-sr-device AUTO `
  --target-resolution 3840x2160
```

Intel OpenVINO super resolution downloads the required Open Model Zoo files to `~/.cache/sdr2hdr/intel_models/` on first use. Set `SDR2HDR_INTEL_MODELS_DIR` to change the location.

To cancel in the CLI, press `Ctrl+C` once and wait for the converter to stop. It prints the path if a partial file was saved. Use `--discard-partial-output-on-cancel` to skip the partial save.

### Models

- The GUI scans the `models/` folder
- The location can be overridden with the `SDR2HDR_MODELS_DIR` environment variable
- Only `.pt` files are shown
- The CLI requires an explicit `--model-path`

If the model list is empty, check the folder and click `Refresh`. Only load models you trust.

If you use several models, include a date or version in each filename to tell them apart.

### Notes

- If the whole picture looks too bright, try `reference`. If shadows look noisy, compare `night` with `natural`. Detail clipped in the SDR source cannot be recovered.
- To target 1,000 nits, enter `1000` in the GUI's `Peak Nits` field or pass `--peak-nits 1000` in the CLI.
- Variable frame rate (VFR) video is converted to a constant frame rate (CFR) using the average frame rate.
- Dithering reduces visible banding in gradients such as skies and shadows.
- Compatible audio is copied. Some tracks are converted to AAC depending on the container. Subtitle tracks, chapters and attachments are omitted. Subtitle protection applies to text already visible in the picture.
- ONNX files and training checkpoints cannot be used directly for conversion. The `.pt` path is required even when `--backend numpy --ai-strength 0` skips model inference.

### Benchmarks

Windows 11, Ryzen 9 9950X3D, GeForce RTX 5080, Python 3.13 and PyTorch 2.14.1 with CUDA 13.0. Each result is the median of five conversions following one warm-up at original size with the same model, `portrait`, `natural`, `vivid`, BT.1886 and FP32.

| Input and processing | Upstream (`e88923d`) | This fork |
| --- | ---: | ---: |
| 1080p · CUDA / NVENC | 25.99 fps | 99.07 fps |
| 2160p · CUDA / NVENC | 6.77 fps | 22.61 fps |
| 360p · CPU / x265 | 9.70 fps | 31.95 fps |

These tests used short clips. The 4K test stayed below 30 fps. Output files grew at the same encoder settings. Separate tests also covered RTX Video SDK and OpenVINO (CPU) super resolution. See the [measurement conditions and quality tests](docs/AUDIT.md) in Japanese.

### Untested

Native MPS, XPU, VideoToolbox and successful QSV encoding remain unverified. When QSV failed to initialize, the converter switched to x265. Testing did not include a calibrated HDR display or a matched HDR master.

### TODO

- Reduce conversion time for 4K footage.
- Reduce shadow noise and color bleed along the edges of subtitles.
- Check more live-action footage on a wider range of HDR displays and players.

[Technical guide (Japanese)](docs/TECHNICAL.md) · [Model training](TRAINING_PLAN.md)

### License

This project is licensed under the MIT License.
