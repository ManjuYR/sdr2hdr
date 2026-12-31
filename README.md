> [!IMPORTANT]
> **フォーク元の作者からのお知らせ / A message from the upstream author**
>
> Due to the weakening Japanese yen, it has become increasingly difficult to afford not only the equipment needed to continue development, but even basic daily necessities. If you find this project useful, please consider supporting its development. Your help would mean a great deal.
>
> [Support this project on Buy Me a Coffee](https://buymeacoffee.com/eaglejp2b)

# sdr2hdr

[日本語](#日本語) · [クイックスタート](#quick-start) · [English](#english) · [Quick Start](#quick-start-1) · [変更履歴 / Changelog](docs/changelog/0.2.1.md)

## 日本語

SDR 動画を HDR10 向けに変換する Python ツールです。GUI と CLI の両方を備えています。

現行版は `AI model 前提` の運用です。変換時には同梱の学習済み TorchScript モデル (`.pt`) を指定する必要があります。GUI では `AI Model` プルダウンから選択し、CLI では `--model-path` で指定します。

### Overview

[jpneagle/sdr2hdr](https://github.com/jpneagle/sdr2hdr) をもとに、画質、変換速度、保存時の安全性を改善したフォークです。

- 入力は通常の SDR 動画です。PQ・HLG の HDR 動画は対象外です。
- 出力は HDR10 メタデータ付きの HEVC Main 10（10 ビット）動画です。
- GUI は複数の動画を順番に変換する Queue 実行に対応しています。
- AI モデルは `models/` フォルダ内の `.pt` ファイルを使用します。

### Differences

[jpneagle/sdr2hdr](https://github.com/jpneagle/sdr2hdr/tree/e88923d7e777b402db3fb3b188c803f57ddf747f) と同じ AI モデルを使用し、画質、変換速度、使いやすさ、安定性を改善しました。

- **画質の向上** — 元の解像度で明るさを補正し、髪の毛や肌の質感、アニメの細い線などのディテールを保持します。
- **より自然な色と明るさ** — 入力動画に応じた色変換と高ビット深度処理により、色のずれや階調の劣化を抑えます。
- **映像の安定性向上** — シーンが切り替わった際に、前の場面の明るさの影響が残りにくくなりました。
- **HDR10 の精度向上** — 実際の映像から明るさを測定し、HDR 対応テレビやモニターの表示調整に使われるメタデータをより正確に記録します。
- **音ずれの軽減** — 映像と音声の開始時刻の違いや、可変フレームレートの動画を適切に処理します。
- **変換の高速化** — CPU では入力の読み取りと映像の処理を並行し、対応する NVIDIA GPU では複数の処理をまとめて実行します。
- **ファイル保護と信頼性の向上** — 保存前に変換結果を検査し、失敗やキャンセル時には既存の出力ファイルを保護します。途中まで変換した動画も必要に応じて別名で保存できます。

※ 変換速度は使用環境や動画、設定によって異なります。詳細は [Benchmarks](#benchmarks) を参照してください。

### Requirements

- Python 3.11 以上
- 同じビルドの [FFmpeg と FFprobe](https://ffmpeg.org/download.html) が実行可能であること (`ffmpeg` 7.1 以上) 。10 ビット HEVC 出力に対応したビルドが必要
- PyTorch を含む依存関係 (PyTorch 2.2 以上 2.16 未満)
- RTX Video SDK 超解像を使う場合は、対応する NVIDIA RTX GPU と `nvidia-vfx` (`pip install -e ".[rtx]"`) が必要
- Intel OpenVINO 超解像を使う場合は、`openvino` (`pip install -e ".[intel]"`) 。初回のモデル取得用のインターネット接続も必要
- ハードウェアエンコードを使う場合は、対応する GPU、ドライバー、および、使用するエンコーダーに対応した FFmpeg

GUI の `Backend` は映像の処理方法、`Encoder` は動画の圧縮方法を選ぶ項目です。

| OS | Backend | Encoder |
| --- | --- | --- |
| Windows | Auto、CUDA、XPU、CPU / NumPy、CPU / PyTorch | NVENC（既定）、QSV、libx265 |
| macOS | Auto、MPS、CPU / NumPy、CPU / PyTorch | VideoToolbox（既定）、libx265 |
| Linux | Auto、CUDA、XPU、CPU / NumPy、CPU / PyTorch | libx265（既定）、NVENC、QSV |
| その他 | Auto、CPU / NumPy、CPU / PyTorch | libx265 |

`Auto` は利用可能な GPU Backend を優先し、使えない場合は CPU を利用します。NVIDIA CUDA や Intel XPU を使う場合は、対応する [PyTorch](https://pytorch.org/get-started/locally/) ビルドが必要です。GPU がない場合は `CPU / NumPy` と `libx265` の組み合わせで変換できます。

対応する Intel GPU では `QSV (Fast on Intel)` で Intel Quick Sync Video を使います。ハードウェアエンコーダーの初期化失敗を検出した場合、既定では `libx265` へフォールバックします。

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

RTX Video SDK 超解像も使う場合は、3 行目を次のコマンドに置き換えます。このコマンドで `nvidia-vfx` も導入されます。

```powershell
python -m pip install -e ".[ai,rtx]"
```

Intel OpenVINO 超解像も使う場合は、3 行目を次のコマンドに置き換えます。

```powershell
python -m pip install -e ".[ai,intel]"
```

モデル配置例:

```text
models/
  enhancement_model_reuse_v1.pt
```

### Quick Start

#### GUI

```powershell
python -m sdr2hdr.gui
```

インストール後は `sdr2hdr-gui` でも起動できます。

GUI の基本動作:

- `Input` と `Output` を指定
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

`input.mp4` を変換する動画のファイル名に置き換えます。以下は、テレビ向け SDR 動画の冒頭を最大 120 フレームだけ変換する例です。

```powershell
python -m sdr2hdr.cli input.mp4 preview.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --tone reference --max-frames 120
```

同じ設定で動画全体を変換するには `--max-frames 120` を外します。次は既定の設定（`vivid`、`auto`）で動画全体を変換する例です。

```powershell
python -m sdr2hdr.cli input.mp4 output_hdr.mp4 --model-path models\enhancement_model_reuse_v1.pt
```

`output_path` を省略した場合は、入力ファイル名の末尾に `_hdr` を付けた名前が自動生成されます。次の例では `input_hdr.mp4` に保存されます。

```powershell
python -m sdr2hdr.cli input.mp4 --model-path models\enhancement_model_reuse_v1.pt
```

**既存の出力先を指定すると、変換成功時にファイルが置き換わります。** 元動画と異なる名前を使用してください。

### GUI

#### Main Controls

- `Preset`
  - 既定値は `portrait`。ほかに `poc`、`balanced`、`high` を選択可能
- `HDR Style`
  - `natural`（既定）は標準、`cinematic` はハイライトと細部を強調、`night` は暗部の持ち上げを抑える
- `Tone`
  - 既定値は `vivid`（SDR の白を peak nits に配置する、効果の分かりやすい絵）。`reference` は BT.2408 準拠で白を 203 nits に固定する控えめな絵
- `Peak Nits`
  - `Tone` の横に目標ピーク輝度を入力。`vivid` は 1〜10,000 nits、`reference` は 203〜10,000 nits
  - 入力した数値はプリセットを変えても維持されます。空欄に戻すと、欄の横に表示されたプリセット値を使います。
- `Input EOTF`
  - 既定値は `auto`（元動画のタグと画素形式から判定）。手動で指定する場合は `bt1886`（放送/BT.709 系動画向け）。PC 由来のソースは `srgb`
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
  - 通常は `Auto`。隣の精度設定は `fp32` が既定で、CUDA での AI 推論には `fp16` も選択可能（速度が向上する場合がありますが、精度は下がります）
- `AI Model`
  - `models/` 直下の `.pt` をプルダウン表示
- `Refresh`
  - `models/` を再スキャン
- `AI Strength`
  - 0〜1 で AI による補正の強さを調整。プリセットを変えるとその既定値に戻ります。
- `Measure MaxCLL and MaxFALL after encoding (extra decode pass)`
  - 各画素で最も明るい RGB 成分を使い、映像全体の最大値（MaxCLL）とフレーム平均の最大値（MaxFALL）を測ります。既定では圧縮前に測ります。オンにすると圧縮後の動画全体を読み直すため、処理時間が延びます。圧縮や再生時の色補間で、局所的に `Peak Nits` を超えることがあります。

#### Preset / HDR Style / Tone の使い分け

3 つとも絵に影響しますが、役割が異なります。

- `Preset`: **何を変換するか**で選ぶ（人物中心なら `portrait`）
- `HDR Style`: **仕上がりの雰囲気**で選ぶ（迷ったら `natural`）
- `Tone`: **明るさの基準**。既定の `vivid` は HDR の効果が分かりやすい派手な絵。放送グレーディングに近い控えめな絵にしたい場合は `reference`
- `Input EOTF`: 好みではなく**ソースの種類**で決める（既定は `auto` です。伝達関数のタグがない場合は RGB 映像を `srgb`、一般的な YUV 映像を `bt1886` として扱います。タグが誤っている場合は手動で指定してください。）

GUI ではこれらの項目にマウスを乗せると説明が表示されます。

#### Queue

GUI は複数ジョブの Queue 実行に対応しています。

- `Add To Queue`
  - 現在の入力と設定を Queue に追加
- `Add Files`
  - 同じ設定で複数ファイルを Queue に追加。出力名は入力ごとに自動生成
- `Remove Selected`
  - 選択中の項目を Queue から削除
- `Clear Queue`
  - Queue を全削除
- `Start Queue`
  - Queue を順に処理。待機中の項目がなければ現在の設定で変換を開始
- `Stop Current`
  - 実行中のジョブを中止し、残りの Queue を一時停止

#### Queue Status

Queue の status 表示は現在次の 7 種類です。

- `QUEUED` 待機中
- `STARTING` 準備中
- `RUNNING` 変換中
- `CANCELLING` 中止処理中
- `OK` 完了
- `FAILED` 失敗
- `CANCELLED` 中止済み

`Stop Current` を押した場合は、まず `CANCELLING` になり、終了時に `CANCELLED` へ確定します。

ジョブが `FAILED` になった場合は、原因がログに記録され、Queue の残りはそのまま継続実行されます。登録後に入力動画、モデル、出力先の変更を検出した場合は、そのジョブを実行しません。ファイルを確認して登録し直してください。

#### Cancel Behavior

- 処理済みのフレームがあれば、変換できたところまで保存を試みます。保存先に同名のファイルがある場合は `output.partial.mp4` などの別名を使います。
- 部分保存に成功すると `Partial output saved to` に続いて実際の保存先が表示されます。
- 残りのジョブは `Start Queue` で再開できます。中止したジョブを最初からやり直す場合は、もう一度キューに追加します。

### CLI

`python -m sdr2hdr.cli --help` で全オプションを確認できます。インストール後は `sdr2hdr` コマンドでも起動できます。

現行 CLI の基本仕様:

- `input_path` は必須
- `output_path` は省略可能。MP4、M4V、MOV、MKV は元の拡張子、WebM は MKV、その他は MP4 を使用
- `--model-path` は必須
- `--model-path` は `.pt` モデルを指定
- `--preset` の既定値は `portrait`
- `--hdr-style` は `natural`（既定）、`cinematic`、`night`
- `--backend` は `auto`（既定）、`numpy`、`torch-cpu`、`cuda`、`xpu`、`mps`
- `--encoder` は `libx265`（CLI の既定）、`hevc_nvenc`、`hevc_qsv`、`hevc_videotoolbox`
- `--x265-mode` は `preview`、`balanced`（既定）、`final`。`--nvenc-mode` は `balanced`（既定）、`final`
- `--ai-strength` は 0〜1。省略時はプリセットに従い、`portrait` では `0.25`
- `--tone` は `vivid`（既定。SDR の白を peak nits に配置）または `reference`（BT.2408 準拠で白を 203 nits に固定し、それ以上をハイライト用に確保）
- `--peak-nits` で目標ピークを変更
- `--input-eotf` は `auto`（既定）、`srgb`、`bt1886`、`linear`、`gamma22`、`gamma28`
- `--max-frames 120` は先頭から最大 120 フレームを出力
- `--measure-decoded` は圧縮後の明るさ情報を測定
- `--upscale-engine` は `ffmpeg`（既定）、`rtx-video`、または `intel-vino`
- `--output-scale` は出力の拡大・縮小倍率（既定 `1.0`、最大 `4.0`）。例: `2.0` で 1080p から 4K へ拡大
- `--target-resolution` は `3840x2160` のように偶数の幅と高さを指定。倍率を変える場合はどちらか一方を使用
- `--scaler` は `lanczos`（既定）、`bicubic`、`bilinear`
- `--rtx-video-quality` は RTX Video SDK 使用時の超解像品質。`low`、`medium`、`high`（既定）、`ultra`
- `--intel-sr-model` は Intel OpenVINO 超解像モデル。`sr-1032`（既定、4x）または `sr-1033`（3x）
- `--intel-sr-device` は Intel OpenVINO 推論デバイス。`AUTO`（既定）、`CPU`、`GPU`

1080p の動画を `libx265` と Lanczos で 4K に拡大する例:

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

NVIDIA CUDA で映像を処理し、NVENC で圧縮した映像の明るさを測定する例:

```powershell
python -m sdr2hdr.cli input.mp4 output_nvenc.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --backend cuda --encoder hevc_nvenc `
  --tone reference --input-eotf bt1886 --measure-decoded
```

RTX Video SDK 超解像で幅と高さを 2 倍にする例:

```powershell
python -m sdr2hdr.cli input.mp4 output_rtx.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --upscale-engine rtx-video `
  --output-scale 2.0 `
  --rtx-video-quality high
```

Intel OpenVINO 超解像で 1080p から 4K に拡大する例（処理先は `AUTO` で自動選択）:

```powershell
python -m sdr2hdr.cli input.mp4 output_intel.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --upscale-engine intel-vino `
  --intel-sr-model sr-1032 `
  --intel-sr-device AUTO `
  --target-resolution 3840x2160
```

Intel OpenVINO 超解像は、初回に必要な Open Model Zoo のモデルを `~/.cache/sdr2hdr/intel_models/` に自動でダウンロードします。保存先は `SDR2HDR_INTEL_MODELS_DIR` で変更できます。

CLI で中止するときは `Ctrl+C` を 1 回押し、中止処理が終わるまで待ちます。部分保存に成功すると保存先が表示されます。部分保存が不要な場合は `--discard-partial-output-on-cancel` を指定してください。

### Models

- GUI は `models/` フォルダを参照します。
- 参照先は環境変数 `SDR2HDR_MODELS_DIR` で上書きできます。
- 読み込むのは `.pt` ファイルのみです。
- CLI では `--model-path` に明示指定します。

モデルが一覧にないときは、配置先を確認して `Refresh` を押してください。

推奨:

- 配布用・運用用モデルは `models/` にまとめる
- ファイル名で日付やバージョンを区別する

### Notes

- 画面全体が明るすぎる場合は `reference` を試し、暗部のノイズが目立つ場合は `HDR Style` を `night` に変更して比較してください。SDR で白飛びした模様は復元できません。
- 目標ピークを 1,000 nits にするには、GUI の `Peak Nits` に `1000` と入力するか、CLI で `--peak-nits 1000` を指定します。
- 可変フレームレート（VFR）の動画は、入力から推定した平均フレームレートに合わせて固定フレームレート（CFR）に変換します。
- 映像の途中で解像度、画素の縦横比、色形式が変わる場合は、切り替わる位置で動画を分割してから変換してください。
- 空や暗部のグラデーションに段差が出にくいよう、ディザリングを適用します。
- 音声は可能な限りコピーし、保存形式に応じて一部を AAC に変換します。字幕トラック、チャプター、添付ファイルは引き継ぎません。字幕の保護は映像に焼き込まれた文字が対象です。
- `.onnx` や学習途中のチェックポイントは変換用モデルに使えません。`--backend numpy --ai-strength 0` で AI 推論を省く場合も `.pt` の指定は必要です。
- AI モデルなしでの運用は前提にしていません。

### Benchmarks

フォーク元の [jpneagle/sdr2hdr `e88923d`](https://github.com/jpneagle/sdr2hdr/tree/e88923d7e777b402db3fb3b188c803f57ddf747f) と ManjuYR 版 0.2.1 で、同じ短い動画を原寸で変換しました。表はウォームアップを除く各 6 回の中央値です。

Windows 11、Ryzen 9 9950X3D、GeForce RTX 5080、Python 3.13、PyTorch 2.14.1（CUDA 13.0）を使用しました。両版とも同梱モデル、`portrait`、`natural`、`vivid`、BT.1886（ManjuYR 版は `auto` で判定）、FP32 です。

| 入力と処理方法 | jpneagle 版 | ManjuYR 版 | 速度比 |
| --- | ---: | ---: | ---: |
| 1080p・CUDA / NVENC | 24.17 fps | 100.87 fps | 4.17× |
| 2160p・CUDA / NVENC | 6.46 fps | 24.87 fps | 3.85× |
| 1080p・NumPy / x265 | 0.85 fps | 3.72 fps | 4.37× |
| 360p・NumPy / x265 | 9.94 fps | 32.18 fps | 3.24× |

この試験では、ManjuYR 版の出力ファイルは全条件で大きくなりました。4K での変換速度は 30 fps 未満です。別の試験で RTX Video SDK と OpenVINO（CPU）による超解像も確認しました。[画質の検証](docs/RECHECK.md#実素材の画質とレート制御)

<details>
<summary>測定条件、速度の範囲とファイル容量</summary>

| 入力と処理方法 | 枚数 | jpneagle 版 fps | ManjuYR 版 fps | 出力 MB | 最大 RSS（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p・CUDA / NVENC | 120 | 23.68–25.44 | 98.14–105.82 | 3.873 → 5.182 | 2,308 → 2,162 |
| 2160p・CUDA / NVENC | 60 | 6.25–6.72 | 24.48–25.55 | 5.777 → 7.317 | 4,198 → 3,336 |
| 1080p・NumPy / x265 | 60 | 0.80–0.86 | 3.71–3.80 | 1.215 → 2.230 | 3,032 → 2,457 |
| 360p・NumPy / x265 | 48 | 9.89–10.06 | 31.65–32.45 | 0.144 → 0.223 | 1,132 → 1,104 |

速度の範囲は最小〜最大です。右 2 列は jpneagle 版 → ManjuYR 版の順で、音声込みの MP4 容量と、子プロセスを含む最大メモリ使用量の中央値を示します。

- [合成入力](docs/AUDIT.md#入力と復号検査) は H.264、8 ビット 4:2:0、BT.709、映像レンジ、30000/1001 fps、音声は AAC。目標 800 nits、AI Strength 0.25、圧縮後の光量測定はオフです。
- 各版の `src` を `PYTHONPATH` に指定し、共通の [計測スクリプト](scripts/benchmark.py) で実行順を入れ替えて 2 組測りました。各プロセスで予熱 1 回を除き、変換開始から保存完了まで 3 回計測。速度比は丸める前の中央値から計算しました。
- NVENC は P5 / HQ / CQ 18、x265 は medium / CRF 16。ManjuYR 版はこの表の 2160p で上限 25 Mbps を指定します。変換後の画素値や圧縮条件が異なるため、同じ画質や容量での比較ではありません。

</details>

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

Conversion requires a trained TorchScript model (`.pt`). Select the bundled model from the `AI Model` dropdown in the GUI or specify it with `--model-path` in the CLI.

### Overview

This is an enhanced fork of [jpneagle/sdr2hdr](https://github.com/jpneagle/sdr2hdr) with improvements to picture quality, conversion speed and file handling.

- Use ordinary SDR video as input. PQ and HLG sources are already HDR and are rejected.
- Output is 10-bit HEVC Main 10 video with HDR10 metadata.
- The GUI can queue multiple videos and convert them in order.
- AI models are loaded from `.pt` files in the `models/` folder.

### Differences

This fork uses the same AI model as [jpneagle/sdr2hdr](https://github.com/jpneagle/sdr2hdr/tree/e88923d7e777b402db3fb3b188c803f57ddf747f) and improves picture quality, conversion speed, ease of use, and reliability.

- **Better detail preservation** — Brightness adjustments at source resolution help retain fine details such as hair, skin texture, and thin lines in animation.
- **More accurate colors and brightness** — Source-aware color conversion and high-bit-depth processing help reduce color shifts and preserve smooth gradients.
- **More consistent picture quality** — Brightness adjustments from previous scenes are less likely to carry over after scene changes.
- **More accurate HDR10 metadata** — Light levels are measured from the actual video, helping HDR TVs and monitors adjust brightness appropriately.
- **Improved audio synchronization** — Better handling of different audio and video start times and variable frame rate (VFR) footage helps reduce audio drift.
- **Faster conversion** — On the CPU, the converter reads the next frame while processing the current one. On supported NVIDIA GPUs, it combines several operations in a single pass.
- **Safer and more reliable exports** — Converted files are checked before being saved. Failed or cancelled conversions leave existing exports intact, and partially converted videos can be saved separately.

Actual performance varies depending on hardware, source material, and settings. See [Benchmarks](#benchmarks-1) for details.

### Requirements

- Python 3.11 or newer, with Tkinter for the GUI.
- [FFmpeg and ffprobe](https://ffmpeg.org/download.html) 7.1 or newer from the same build, available on PATH. The build must support 10-bit HEVC output.
- Project dependencies including PyTorch 2.2 or newer and below 2.16.
- For RTX Video SDK super resolution, a compatible NVIDIA RTX GPU and `nvidia-vfx` (`pip install -e ".[rtx]"` after installing the AI dependencies).
- For Intel OpenVINO super resolution, `openvino` (`pip install -e ".[intel]"` after installing the AI dependencies) and internet access for the initial model download.
- Compatible hardware, drivers and an FFmpeg build with the chosen encoder for hardware encoding.

In the GUI, `Backend` selects how frames are processed. `Encoder` selects how the result is compressed.

| OS | Backend | Encoder |
| --- | --- | --- |
| Windows | Auto, CUDA, XPU, CPU / NumPy, CPU / PyTorch | NVENC (default), QSV, libx265 |
| macOS | Auto, MPS, CPU / NumPy, CPU / PyTorch | VideoToolbox (default), libx265 |
| Linux | Auto, CUDA, XPU, CPU / NumPy, CPU / PyTorch | libx265 (default), NVENC, QSV |
| Other | Auto, CPU / NumPy, CPU / PyTorch | libx265 |

`Auto` prefers an available GPU backend and falls back to the CPU. NVIDIA CUDA and Intel XPU require a compatible [PyTorch build](https://pytorch.org/get-started/locally/). On a CPU-only machine, choose `CPU / NumPy` and `libx265`.

On supported Intel GPUs, select `QSV (Fast on Intel)` for Intel Quick Sync Video. By default, the converter falls back to `libx265` if the hardware encoder fails to initialize.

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

The bundled model uses this folder layout.

```text
models/
  enhancement_model_reuse_v1.pt
```

### Quick Start

#### GUI

```powershell
python -m sdr2hdr.gui
```

After installation, you can also start the GUI with `sdr2hdr-gui`.

To convert a video in the GUI, follow these steps.

- Set `Input` and `Output`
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

Replace `input.mp4` with the name of your video. This example converts up to the first 120 frames of an SDR video intended for TV playback.

```powershell
python -m sdr2hdr.cli input.mp4 preview.mp4 `
  --model-path models\enhancement_model_reuse_v1.pt `
  --tone reference --max-frames 120
```

To convert the entire video with the same settings, remove `--max-frames 120`. The following command uses the default settings (`vivid` and `auto`) for the whole file.

```powershell
python -m sdr2hdr.cli input.mp4 output_hdr.mp4 --model-path models\enhancement_model_reuse_v1.pt
```

If `output_path` is omitted, the tool appends `_hdr` to the name. This example creates `input_hdr.mp4`.

```powershell
python -m sdr2hdr.cli input.mp4 --model-path models\enhancement_model_reuse_v1.pt
```

**A successful conversion replaces an existing destination.** Use an output filename that differs from the source.

### GUI

#### Main Controls

- `Preset`
  - `portrait` is the default. Other choices are `poc`, `balanced` and `high`
- `HDR Style`
  - Start with `natural` (default). Use `cinematic` to emphasize highlights and detail or `night` to limit shadow lift
- `Tone`
  - `vivid` (default) maps SDR white to the target peak for a pronounced HDR effect. `reference` uses the BT.2408 reference white of 203 nits for a more restrained look
- `Peak Nits`
  - Enter the target peak beside `Tone`. Use 1–10,000 nits for `vivid` or 203–10,000 nits for `reference`.
  - Changing presets keeps your override. Clear the field to use the preset value shown beside it.
- `Input EOTF`
  - `auto` (default) reads the source tags and pixel format. For manual selection, choose `bt1886` for broadcast or BT.709 footage and `srgb` for sRGB content from a computer.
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
  - Start with `Auto`. The adjacent precision control defaults to `fp32`. CUDA inference also supports `fp16`, which can improve speed at the cost of precision
- `AI Model`
  - Dropdown populated from `.pt` files in `models/`
- `Refresh`
  - Rescans `models/`
- `AI Strength`
  - Adjust the model's contribution from 0 to 1. Changing presets resets the slider to the preset default
- `Measure MaxCLL and MaxFALL after encoding (extra decode pass)`
  - Each pixel contributes its brightest RGB component. MaxCLL is the highest value in the video. MaxFALL is the highest frame average. The default measures both before encoding. This option decodes the entire output and takes longer. Compression and chroma interpolation can produce local peaks above `Peak Nits`.

#### Choosing between Preset, HDR Style, and Tone

- Choose `Preset` for **the subject**. Start with `portrait` for people.
- Choose `HDR Style` for **the look you want**. Try `natural` if unsure.
- Choose `Tone` for **brightness**. The default `vivid` gives a stronger HDR effect. Try `reference` for a more restrained, broadcast-style look.
- Set `Input EOTF` according to **the source**. The default is `auto`. Without a transfer tag, RGB video uses `srgb` and typical YUV video uses `bt1886`. Override this setting if the tags are wrong.

Hover over these controls in the GUI to see tips.

#### Queue

The GUI processes queued jobs in order.

- `Add To Queue`
  - Adds the current input and settings to the queue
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

If a job is marked `FAILED`, the GUI records the error in `Log` and continues with the remaining jobs. If the converter detects changes to an input, model or destination while a job is waiting, it skips that job. Check the files and add the job again.

#### Cancel Behavior

- If any frames have been processed, the converter tries to save them. If the destination already exists, it chooses a separate name such as `output.partial.mp4`.
- After a successful partial save, the GUI displays `Partial output saved to` followed by the actual path.
- Click `Start Queue` to continue with the remaining jobs. Add the cancelled job again to restart it from the beginning.

### CLI

Run `python -m sdr2hdr.cli --help` for all options. The installed `sdr2hdr` command also works.

These are the main CLI options.

- `input_path` is required
- `output_path` is optional. MP4, M4V, MOV and MKV retain their extensions. WebM becomes MKV. Other inputs default to MP4
- `--model-path` is required and must point to a trusted TorchScript `.pt` model
- `--preset` defaults to `portrait`
- `--hdr-style` is `natural` (default), `cinematic`, or `night`
- `--backend` supports `auto` (default), `numpy`, `torch-cpu`, `cuda`, `xpu` and `mps`
- `--encoder` supports `libx265` (CLI default), `hevc_nvenc`, `hevc_qsv` and `hevc_videotoolbox`
- `--x265-mode` supports `preview`, `balanced` (default) and `final`. `--nvenc-mode` supports `balanced` (default) and `final`
- `--ai-strength` ranges from 0 to 1. The default comes from the preset and is `0.25` for `portrait`
- `--tone` defaults to `vivid`, which maps SDR white to the target peak. Choose `reference` to set white to 203 nits as described in BT.2408 and reserve the remaining range for highlights
- `--peak-nits` sets the target peak
- `--input-eotf` supports `auto` (default), `srgb`, `bt1886`, `linear`, `gamma22` and `gamma28`
- `--max-frames 120` limits the output to the first 120 frames
- `--measure-decoded` measures light levels after compression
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

Process frames with NVIDIA CUDA, encode with NVENC and measure light levels after compression.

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

To keep your models organized, follow these recommendations.

- Keep models for distribution or regular use in `models/`
- Include a date or version in each filename

### Notes

- If the whole picture looks too bright, try `reference`. If shadows look noisy, compare `night` with `natural`. Detail clipped in the SDR source cannot be recovered.
- To target 1,000 nits, enter `1000` in the GUI's `Peak Nits` field or pass `--peak-nits 1000` in the CLI.
- Variable frame rate (VFR) video is converted to a constant frame rate (CFR) using the estimated average frame rate of the input.
- If the resolution, sample aspect ratio or color format changes midstream, split the video at that point and convert the parts separately.
- Dithering reduces visible banding in gradients such as skies and shadows.
- Compatible audio is copied. Some tracks are converted to AAC depending on the container. Subtitle tracks, chapters and attachments are omitted. Subtitle protection applies to text already visible in the picture.
- ONNX files and training checkpoints cannot be used directly for conversion. The `.pt` path is required even when `--backend numpy --ai-strength 0` skips model inference.

### Benchmarks

We compared upstream [jpneagle/sdr2hdr `e88923d`](https://github.com/jpneagle/sdr2hdr/tree/e88923d7e777b402db3fb3b188c803f57ddf747f) with ManjuYR version 0.2.1 using the same short clips at their original resolutions. Each value is the median of six runs per version after warm-up.

We used Windows 11, a Ryzen 9 9950X3D, a GeForce RTX 5080, Python 3.13 and PyTorch 2.14.1 with CUDA 13.0. Both versions used the bundled model, `portrait`, `natural`, `vivid`, BT.1886 (detected by `auto` in the ManjuYR version) and FP32.

| Input and processing | jpneagle | ManjuYR | Speedup |
| --- | ---: | ---: | ---: |
| 1080p · CUDA / NVENC | 24.17 fps | 100.87 fps | 4.17× |
| 2160p · CUDA / NVENC | 6.46 fps | 24.87 fps | 3.85× |
| 1080p · NumPy / x265 | 0.85 fps | 3.72 fps | 4.37× |
| 360p · NumPy / x265 | 9.94 fps | 32.18 fps | 3.24× |

The ManjuYR version produced larger files in all four tests. Conversion at 4K stayed below 30 fps. We also tested RTX Video SDK super resolution on the GPU and OpenVINO super resolution on the CPU. See the [image quality analysis](docs/RECHECK.md#実素材の画質とレート制御) in Japanese.

<details>
<summary>Test conditions, speed ranges and file sizes</summary>

| Input and processing | Frames | jpneagle fps | ManjuYR fps | Output MB | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p · CUDA / NVENC | 120 | 23.68–25.44 | 98.14–105.82 | 3.873 → 5.182 | 2,308 → 2,162 |
| 2160p · CUDA / NVENC | 60 | 6.25–6.72 | 24.48–25.55 | 5.777 → 7.317 | 4,198 → 3,336 |
| 1080p · NumPy / x265 | 60 | 0.80–0.86 | 3.71–3.80 | 1.215 → 2.230 | 3,032 → 2,457 |
| 360p · NumPy / x265 | 48 | 9.89–10.06 | 31.65–32.45 | 0.144 → 0.223 | 1,132 → 1,104 |

The speed columns show the minimum and maximum. The last two columns show jpneagle → ManjuYR medians for the MP4 file including audio and for peak memory use including child processes.

- The [synthetic inputs](docs/AUDIT.md#入力と復号検査) used H.264, 8-bit 4:2:0, limited-range BT.709, 30000/1001 fps and AAC audio. We used an 800-nit target, AI strength 0.25 and no extra decode pass.
- We pointed `PYTHONPATH` at each version’s `src` directory and used the same [benchmark script](scripts/benchmark.py) for two pairs in reverse order. Each process ran one warm-up followed by three timed conversions through file finalization. Speedups use the unrounded medians.
- NVENC used P5 / HQ / CQ 18 and x265 used medium / CRF 16. The ManjuYR version sets a 25 Mbps ceiling for the 2160p case in this table. Pixel values and rate control differ, so equal quality and file size are not assumed.

</details>

### Untested

Native MPS, XPU, VideoToolbox and successful QSV encoding remain unverified. When QSV failed to initialize, the converter switched to x265. Testing did not include a calibrated HDR display or a matched HDR master.

### TODO

- Reduce conversion time for 4K footage.
- Reduce shadow noise and color bleed along the edges of subtitles.
- Check more live-action footage on a wider range of HDR displays and players.

[Technical guide (Japanese)](docs/TECHNICAL.md) · [Model training](TRAINING_PLAN.md)

### License

This project is licensed under the MIT License.
