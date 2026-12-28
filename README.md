> [!IMPORTANT]
> Due to the weakening Japanese yen, it has become increasingly difficult to afford not only the equipment needed to continue development, but even basic daily necessities. If you find this project useful, please consider supporting its development. Your help would mean a great deal.
>
> [Support this project on Buy Me a Coffee](https://buymeacoffee.com/eaglejp2b)

# sdr2hdr

[日本語](#日本語) · [English](#english) · [技術監査・測定結果](docs/AUDIT.md) · [Training](TRAINING_PLAN.md)

## 日本語

SDR 動画から 10 ビット HEVC Main 10 の HDR10 動画を作るオフライン変換ツールです。GUI での一括変換と CLI に対応します。入力の階調と色をもとに、線形光で局所的な明るさを調整します。SDR に記録されなかった光や、白飛びで失われた模様は復元できません。

最初は短い範囲で `--tone reference --input-eotf bt1886` を試すと、一般的なテレビ向け SDR と比較しやすくなります。既定の `vivid` では画面全体が大きく明るくなることがあります。

### セットアップ

Python 3.11 以降を使い、同じビルドの `ffmpeg` と `ffprobe` を PATH に置きます。版が違うと音声の開始時刻の解釈がずれることがあります。既定の AI 推論には PyTorch が必要です。GUI は Tkinter を使用します。FFmpeg は `-fps_mode`、`hevc_metadata` と使用する HEVC Main 10 エンコーダーに対応したビルドを用意してください。`zscale` 対応を推奨します。試験したバージョンと環境は[監査記録](docs/AUDIT.md)にあります。

リポジトリのルートで実行します。Windows PowerShell の例です。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ai]"
ffmpeg -version
ffprobe -version
```

macOS と Linux では仮想環境を `source .venv/bin/activate` で有効にします。GPU を使う場合は、環境に合う [PyTorch ビルド](https://pytorch.org/get-started/locally/) を導入してください。パッケージの依存関係には、圧縮済み動画の時刻と HDR メタデータを扱う PyAV 14.2 以降が含まれます。

同梱モデルの推論には `torch.jit.load` が必要です。AI 推論には PyTorch 2.2 以上 2.16 未満、学習・書き出しには 2.6 以上 2.16 未満を使います。2.16.0 の CPU 版では同梱モデルを読み込めませんでした。

GUI と CLI は信頼できる TorchScript モデル `.pt` の指定が必須です。同梱の `models/enhancement_model_reuse_v1.pt` が使えます。`--backend numpy --ai-strength 0` と既定の FFmpeg スケーラーを使う場合は、モデルのパスを確認した後に推論を省くため、PyTorch なしでも変換できます。モデルはコードを実行できるため、出所の分からないファイルを読み込まないでください。学習途中のチェックポイントと ONNX は変換用のモデルとして指定できません。

### 変換する

```powershell
python -m sdr2hdr.gui
```

1. `Input`、`Output`、`AI Model` を選びます。モデル一覧は `models/` 直下の `.pt` を検索します。`SDR2HDR_MODELS_DIR` で場所を変更し、`Refresh` で再読込できます。
2. `Preset`、`Tone`、`Input EOTF` を確認します。`AI Strength` はプリセットの変更時にその既定値へ戻ります。
3. `Add To Queue` で現在の設定を登録します。`Add Files` で複数ファイルの登録、`Remove Selected` と `Clear Queue` で整理ができます。`Start Queue` で順に実行します。
4. `FAILED` の場合はログに原因を記録し、次のジョブへ進みます。`Stop Current` で停止を要求すると `CANCELLING` になり、キャンセル後は残りのキューを停止します。

登録後に入力映像、外部音声、モデル、出力先のファイルが変わったことを検出すると、そのジョブは開始しません。ファイルを確認してから登録し直してください。

CLI の例です。最初のコマンドは最大 120 枚のプレビュー、次は全編の変換です。

```powershell
sdr2hdr input.mp4 preview.mp4 --model-path models/enhancement_model_reuse_v1.pt --tone reference --input-eotf bt1886 --max-frames 120
sdr2hdr input.mp4 output_hdr.mp4 --model-path models/enhancement_model_reuse_v1.pt --tone reference --input-eotf bt1886 --measure-decoded
sdr2hdr --help
```

`python -m sdr2hdr.cli` でも起動できます。出力を省略すると入力名に `_hdr` を付け、WebM は MKV、MP4/M4V/MOV/MKV は元の拡張子、その他は MP4 を使います。

**出力ファイルの扱い**　既存の出力先を指定して完了すると、そのファイルを置き換えます。処理中は出力先と同じボリュームに一時動画と最終ファイルを作るため、両方を置ける空き容量を確保してください。エラー時は既存の出力を保持します。キャンセル時は変換済みのフレームがあれば再生可能な部分出力を保存します。既存ファイルがある場合は `.partial` などを付け、実際の保存先を表示します。

CLI では Ctrl+C を 1 回押し、保存先が表示されるまで待ちます。キャンセルの終了コードは 130 です。保存中にもう一度押すと中断されることがあります。部分出力が不要なら `--discard-partial-output-on-cancel` を指定します。

### 画づくりと色管理

| 設定 | 動作 |
| --- | --- |
| `--input-eotf` | GUI 既定は `bt1886`、CLI 既定は従来通り `srgb`。比較時は同じ値を指定します。`bt1886` は黒を 0 とするガンマ 2.4、`srgb` は sRGB の区分関数を使います。`auto` は sRGB タグまたは伝達タグのない RGB に sRGB、一般的なテレビ用 SDR に BT.1886 を選びます。タグによって `linear`、`gamma22`、`gamma28` にも対応し、解釈できない Log 等は自動選択を中止します。 |
| `--tone` | `reference` は均一な拡散白を 203 cd/m² に配置し、周囲より明るい部分などに余裕を残します。`vivid` は既定の演出モードで白を目標ピークに置き、中間調もシーンに応じて調整します。 |
| `--preset` | `portrait` が既定。肌、字幕、白飛び部分の保護や処理解像度、ピーク、AI の強さをまとめて選びます。 |
| `--hdr-style` | `natural` が既定。`cinematic` はハイライトとディテールを強め、`night` は暗部の持ち上げを抑えます。 |
| `--ai-strength` | 0〜1。基礎マップに加えるモデルの残差の重みです。0 ではニューラル推論を省略します。 |
| `--peak-nits` | CLI でピークを変更します。上限 10,000 cd/m²、`reference` では 203 cd/m² 以上を指定します。 |

| Preset | ピーク cd/m² | AI Strength | 解析倍率 |
| --- | ---: | ---: | ---: |
| `poc` | 600 | 0.15 | 0.75 |
| `portrait` | 800 | 0.25 | 0.85 |
| `balanced` | 1,000 | 0.30 | 1.00 |
| `high` | 1,000 | 0.42 | 1.00 |

入力の色域、YCbCr 行列、レンジは動画タグに従います。未指定の一般的な YUV はリミテッドレンジ、行列は原色タグと解像度から推定します。タグが不正確な素材では元の設定を確認してください。PQ/HLG 入力の再変換は拒否します。解析を縮小するプリセットでも補正は元解像度の映像に適用します。

出力は BT.2020 原色、ST 2084 PQ、BT.2020 非定輝度行列、10 ビット 4:2:0、リミテッドレンジです。マスタリング表示情報は BT.2020/D65・最低 0.0001 cd/m²・選択ピークの仮想目標を表します。MaxCLL/MaxFALL は既定でディザ・符号化・FFmpeg の最終リサイズ前の線形 MaxRGB から集計します。`--measure-decoded` または GUI の `Measure MaxCLL and MaxFALL after encoding` を選ぶと、HEVC を全編再復号して集計します。色差の補間や圧縮で、復号ピークは指定値を超えることがあります。

VFR 入力は推定した平均レートに基づき CFR に正規化します。音声は可能な場合にコピーし、出力形式に応じて非対応のトラックを AAC に変換します。字幕ストリーム・添付ファイル・チャプターは引き継ぎません。字幕保護は映像に焼き込まれた文字を対象とします。

### 処理方法と速度

- `--backend auto` は GPU を優先します。`--device auto` と FP32 を併用し、RTX Video を選んでいない場合、GPU のメモリ不足や一部の初期化エラーでは先頭から CPU に切り替えて再試行します。`numpy` と `torch-cpu` は CPU 用です。Windows と Linux では `cuda`、`xpu`、macOS では `mps` が選べます。明示したバックエンドが使えないときはエラーになります。`--device` で推論先を別に設定できます。
- `--inference-precision fp32` が既定です。`fp16` は CUDA のモデル推論だけに適用します。同梱モデルを使う対象ジョブでは CUDA Graph を自動使用します。CLI の `--no-cuda-graphs` で無効化できます。Python API は他の CUDA 作業との競合を避けるため既定で無効です。
- CUDA 版 PyTorch 2.14 系で NVRTC が使える場合、長い変換では PQ 符号化と 10 ビット 4:2:0 化をまとめて処理します。コンパイルできない場合や起動時の照合で値が異なる場合は通常の PyTorch 演算を使います。CLI では `--no-cuda-fusion` で無効にできます。
- `--encoder` の CLI 既定は `libx265` です。`--x265-mode` は `preview`、`balanced`（既定）、`final`。GPU に応じて `hevc_nvenc`、`hevc_qsv`、`hevc_videotoolbox` も選べます。GUI の初期選択は Windows が NVENC、macOS が VideoToolbox、その他が libx265 です。認識できるハードウェアエンコーダー障害では libx265 で再試行します。CLI の `--no-fallback-to-x265-on-hardware-error` で抑止できます。
- `--encoder hevc_nvenc` では `--nvenc-mode balanced`（既定、CQ 18）または `--nvenc-mode final`（CQ 14、High tier、上限 90 Mbps）を使用できます。GUI の `Speed/Quality` でも選べます。細かい動きの多い場面で圧縮誤差を抑えたい場合は `final` を試してください。容量が増え、再生側に High tier 対応が必要です。
- 既定の出力は元サイズです。`--output-scale 2` または `--target-resolution 3840x2160` で変更します。倍率指定は最大 4 倍、明示サイズは縦横とも偶数です。4:2:0 用に奇数サイズの元映像は調整します。

```powershell
sdr2hdr input.mp4 output_4k.mp4 --model-path models/enhancement_model_reuse_v1.pt --backend cuda --encoder hevc_nvenc --input-eotf bt1886 --target-resolution 3840x2160
```

| `--upscale-engine` | 準備と処理順 |
| --- | --- |
| `ffmpeg` | 既定。HDR 変換後に `--scaler lanczos`、`bicubic`、`bilinear` で拡大・縮小します。縮小は zscale があれば線形光で処理します。zscale がない場合の縮小と、拡大のみの場合は PQ 上で処理します。 |
| `rtx-video` | 対応 RTX GPU と `python -m pip install -e ".[ai,rtx]"`。ジョブごとに NGX セッションを作り、HDR 変換前に拡大します。`--rtx-video-quality` は `low`、`medium`、`high`（既定）、`ultra`。 |
| `intel-vino` | `python -m pip install -e ".[ai,intel]"`。HDR 変換前に OpenVINO で拡大します。`--intel-sr-model` は `sr-1032`（4 倍、既定）と `sr-1033`（3 倍）、`--intel-sr-device` は `AUTO`、`CPU`、`GPU` です。指定サイズに合わせて再サンプリングします。 |

OpenVINO は初回に必要な [Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo) の FP16 モデルを取得し、サイズと SHA-384 を確認します。保存先は `~/.cache/sdr2hdr/intel_models/`、変更する場合は `SDR2HDR_INTEL_MODELS_DIR` を設定します。検証可能な既存の FP16/FP32 キャッシュも使えます。

### 出力の確認

```powershell
sdr2hdr-frames output_hdr.mp4 review --times 1,2 --hdr-preview
sdr2hdr-compare input.mp4 output_hdr.mp4 comparison --count 4 --metrics-json comparison/metrics.json
```

`--hdr-tiff` は PQ の 16 ビット RGB、`--hdr-exr` は線形 BT.2020 の OpenEXR（1.0 が 1,000 cd/m²）です。SDR プレビューには固定露出の色調変換を使います。実際の明るさやハイライトは HDR 対応環境で確認してください。

[既存の比較動画（YouTube）](https://youtu.be/2OFI6urxHxI) · [検証方法と制約](docs/AUDIT.md) · [学習と書き出し](TRAINING_PLAN.md)

## English

Convert SDR video to 10-bit HEVC Main 10 HDR10 with the desktop queue or the command line. The processor adjusts local brightness in linear light. Highlight expansion is an estimate. Detail lost to clipping in the SDR source cannot be recovered.

For a conservative starting point with TV footage, try `--tone reference --input-eotf bt1886` on a short preview. The default `vivid` treatment can raise the brightness of the entire image.

### Installation

Use Python 3.11 or newer and put `ffmpeg` and `ffprobe` from the same build on PATH. Different versions can disagree on the audio start time. Default AI inference requires PyTorch. The GUI uses Tkinter. Choose a build with `-fps_mode`, `hevc_metadata` and the HEVC Main 10 encoder you need. A build with `zscale` is recommended. The package installs PyAV 14.2 or newer for packet timestamps and HDR metadata.

Run these commands from the repository root in Windows PowerShell. Activate the environment with `source .venv/bin/activate` on Linux or macOS.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ai]"
ffmpeg -version
ffprobe -version
```

For GPU acceleration install the appropriate [PyTorch build](https://pytorch.org/get-started/locally/). Both interfaces require a trusted TorchScript `.pt` model, such as `models/enhancement_model_reuse_v1.pt` from this repository. With `--backend numpy --ai-strength 0` and the FFmpeg scaler, the converter checks the model path and skips inference, so PyTorch is optional. Models can execute code. Use only files from trusted sources. The converter cannot use training checkpoints or ONNX files directly.

The bundled model requires `torch.jit.load`. Use PyTorch 2.2 or newer for AI inference and 2.6 or newer for training and export, all below 2.16. The 2.16.0 CPU build could not load this model.

### Quick start

```powershell
python -m sdr2hdr.gui
```

Choose the input, destination, preset, tone, input EOTF and AI model. The GUI searches `models/` for `.pt` files. Set `SDR2HDR_MODELS_DIR` to change that directory and use **Refresh** to rescan. Selecting a preset resets the strength slider to its default.

Use **Add To Queue** for the current settings or **Add Files** for several clips. **Remove Selected** and **Clear Queue** let you edit the list. **Start Queue** runs jobs sequentially. A failed job is logged and the queue advances. **Stop Current** requests cancellation and pauses the remaining queue.

If the app detects a change to the input video, external audio, model or destination while a job is waiting, it skips that job and reports the error. Check the files and add the job again.

For a 120-frame preview or a full conversion with decoded light-level measurement, run the following commands. `python -m sdr2hdr.cli` also works.

```powershell
sdr2hdr input.mp4 preview.mp4 --model-path models/enhancement_model_reuse_v1.pt --tone reference --input-eotf bt1886 --max-frames 120
sdr2hdr input.mp4 output_hdr.mp4 --model-path models/enhancement_model_reuse_v1.pt --tone reference --input-eotf bt1886 --measure-decoded
sdr2hdr --help
```

Omit the output path to append `_hdr` to the source stem. MP4, M4V, MOV and MKV keep their extension. WebM becomes MKV. Other inputs default to MP4.

**File handling.** A completed conversion replaces an existing destination. Reserve space on the destination volume for the intermediate and final video. Errors leave the existing output in place. After cancellation, the app saves any frames already processed and uses a separate name such as `.partial.mp4` when the destination exists.

In the CLI, press Ctrl+C once and wait for the app to report the saved path. Cancellation returns exit code 130. A second interrupt can stop the save. Use `--discard-partial-output-on-cancel` to skip saving partial output.

### Picture settings

| Option | Meaning |
| --- | --- |
| `--input-eotf` | The GUI defaults to `bt1886` (gamma 2.4 with zero black) and the CLI to `srgb` (piecewise sRGB). Set both explicitly to compare images. `auto` selects sRGB for an sRGB tag or untagged RGB, BT.1886 for typical SDR video, and `linear`, `gamma22` or `gamma28` when tagged accordingly. It rejects unsupported tags such as log curves. |
| `--tone` | `reference` places flat diffuse white at 203 cd/m² with room above it for isolated highlights. The default `vivid` maps white to the preset peak and adapts midtones to the scene. |
| `--preset` | Selects peak, protection for skin, text and clipped whites, analysis scale and AI defaults. Corrections are applied at source resolution even when the analysis is smaller. |
| `--hdr-style` | `natural` is the default. `cinematic` emphasizes highlights and detail. `night` limits shadow lift. |
| `--ai-strength` | Weight of the learned residual added to the base maps, from 0 to 1. Zero skips model inference. |
| `--peak-nits` | CLI override, up to 10,000 cd/m². Use at least 203 cd/m² with `reference`. |

| Preset | Peak cd/m² | AI Strength | Analysis scale |
| --- | ---: | ---: | ---: |
| `poc` | 600 | 0.15 | 0.75 |
| `portrait` (default) | 800 | 0.25 | 0.85 |
| `balanced` | 1,000 | 0.30 | 1.00 |
| `high` | 1,000 | 0.42 | 1.00 |

The decoder uses source primaries, YCbCr matrix and range tags. Ordinary untagged YUV defaults to limited range with a matrix inferred from primaries or dimensions. Check incorrectly tagged sources before converting. PQ and HLG inputs are rejected.

Output uses BT.2020 primaries, ST 2084 PQ, BT.2020 non-constant luminance, 10-bit 4:2:0 and limited range. Mastering metadata describes a nominal BT.2020/D65 target from 0.0001 cd/m² to the selected peak. By default MaxCLL and MaxFALL come from linear MaxRGB before dithering, compression and any final FFmpeg resize. Use `--measure-decoded` or **Measure MaxCLL and MaxFALL after encoding** for an extra pass over the actual HEVC frames. Chroma reconstruction and compression can produce peaks above the target.

Variable-rate inputs are conformed to CFR using the estimated average rate. The muxer copies compatible audio tracks and uses AAC for certain incompatible tracks. It omits subtitle streams, attachments and chapters. The subtitle mask is for text already visible in the picture.

### Processing, encoding and scaling

- `--backend auto` prefers an available GPU. With `--device auto` and FP32, a GPU memory shortage or a recognized initialization failure restarts conversion on the CPU, except when using RTX Video. CPU options are `numpy` and `torch-cpu`. Windows and Linux support `cuda` and `xpu`, macOS supports `mps`. An unavailable explicitly requested backend produces an error. Use `--device` to override model placement.
- `--inference-precision fp32` is the default. `fp16` applies to CUDA inference only. Eligible jobs using the bundled model automatically use CUDA graphs. Disable them with `--no-cuda-graphs` in the CLI. Python API callers must opt in and keep unrelated CUDA work idle during capture.
- Longer jobs on CUDA builds of PyTorch 2.14 can use NVRTC to fuse PQ encoding and 10-bit 4:2:0 packing. If compilation fails or a startup comparison differs, the converter uses ordinary PyTorch operations. Pass `--no-cuda-fusion` to disable fusion.
- `--encoder libx265` is the CLI default. Choose `--x265-mode preview`, `balanced` (default) or `final`. Hardware choices include `hevc_nvenc`, `hevc_qsv` and `hevc_videotoolbox`. GUI defaults are NVENC on Windows, VideoToolbox on macOS and libx265 elsewhere. Recognized hardware encoder failures trigger a retry with libx265 unless `--no-fallback-to-x265-on-hardware-error` is set.
- With `--encoder hevc_nvenc`, choose `--nvenc-mode balanced` (default, CQ 18) or `--nvenc-mode final` (CQ 14, High tier, 90 Mbps ceiling). Both are available under `Speed/Quality` in the GUI. Final can reduce compression errors in complex scenes. It uses more storage and requires High tier playback support.
- The output defaults to source size. Use `--output-scale 2` (up to 4×) or `--target-resolution 3840x2160` (even dimensions). Odd source sizes are adjusted for 4:2:0.

```powershell
sdr2hdr input.mp4 output_4k.mp4 --model-path models/enhancement_model_reuse_v1.pt --backend cuda --encoder hevc_nvenc --input-eotf bt1886 --target-resolution 3840x2160
```

| `--upscale-engine` | Requirements and processing order |
| --- | --- |
| `ffmpeg` | Default. Resize after HDR processing with `--scaler lanczos`, `bicubic` or `bilinear`. Reductions use linear light when zscale is available. Enlargements and the fallback without zscale use PQ values. |
| `rtx-video` | Compatible RTX GPU and `python -m pip install -e ".[ai,rtx]"`. One NGX session per job, before HDR conversion. Choose `--rtx-video-quality low`, `medium`, `high` (default) or `ultra`. |
| `intel-vino` | `python -m pip install -e ".[ai,intel]"`. OpenVINO SR before HDR conversion with `--intel-sr-model sr-1032` (4×, default) or `sr-1033` (3×), then resampling to the target. Use `--intel-sr-device AUTO`, `CPU` or `GPU`. |

OpenVINO downloads missing FP16 files from [Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo) on first use. File lengths and SHA-384 values are checked, including existing FP16/FP32 caches. The default cache is `~/.cache/sdr2hdr/intel_models/`. Override it with `SDR2HDR_INTEL_MODELS_DIR`.

### Review

```powershell
sdr2hdr-frames output_hdr.mp4 review --times 1,2 --hdr-preview
sdr2hdr-compare input.mp4 output_hdr.mp4 comparison --count 4 --metrics-json comparison/metrics.json
```

`--hdr-tiff` writes 16-bit PQ RGB. `--hdr-exr` writes linear BT.2020 OpenEXR with 1.0 representing 1,000 cd/m². SDR previews use fixed exposure. Check brightness and highlights on an HDR display.

[Earlier comparison video on YouTube](https://youtu.be/2OFI6urxHxI) · [Audit, measurements and limitations (Japanese)](docs/AUDIT.md) · [Training and export](TRAINING_PLAN.md)

## License

This project is licensed under the MIT License.
