# sdr2hdr 開発者向け技術ガイド

[利用者向けREADME](../README.md) · [変更履歴](changelog/0.2.1.md) · [0.2.1 の測定記録](RECHECK.md) · [以前の監査](AUDIT.md) · [学習とエクスポート](../TRAINING_PLAN.md)

このガイドは、変換処理をアプリに組み込む人、画質の回帰や同期ずれを調べる人、バックエンドを変更する人向けです。処理の入口は [`app.run_conversion`](../src/sdr2hdr/app.py) です。色や明るさを変更する前に、変換対象の**色空間、単位、解像度、フレーム時刻**を確認してください。

| 調べたい現象 | 最初の確認箇所 |
| --- | --- |
| GUIとCLIで色が違う | [両者の既定値](#2-変換の入口と終了条件) と [入力の解釈](#入力の解釈) |
| 白が明るすぎる、暗部の揺れが残る | [トーンと解析解像度](#画質を決める設定) を固定して、[合成パターン](#sdrテストパターンから再現する) で再現 |
| HDRと認識されない、ピークが設定値を超える | [メタデータの測定点と格納先](#4-光量値とメタデータを追う) |
| 音がずれる、フレーム数が異なる | [フレームレートとタイムスタンプ](#5-時刻と音声) |
| GPU使用時に遅くなる、停止する | [処理ごとの無効化とフォールバック](#6-並列処理と再試行) |
| 出力が現れない、部分保存になる | [保存の判定とキャンセル](#7-保存の境界と中断) |

## 1. 環境をそろえる

Python 3.11以上、GUIとそのテスト用のTkinter、同じビルドの `ffmpeg` と `ffprobe` が必要です。テストには `libx264`、10ビット対応 `libx265` を含むビルドを使います。変換には `-fps_mode` と `hevc_metadata`、線形光での縮小には `zscale` を使います。FFmpegの外部コマンドと、PyAVが使うライブラリの版は個別に記録します。

Windows PowerShellで新しいCPU検証環境を作る場合は、リポジトリ直下で次の順に実行します。既存のGPU環境はそのまま残してください。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,ai,train,bench]" ruff build
python -c "import av, torch, sdr2hdr; print(sdr2hdr.__file__, av.__version__, torch.__version__)"
ffmpeg -version
ffprobe -version
```

- [`pyproject.toml`](../pyproject.toml) の基本依存はPyAV 14.2以上、NumPy 1.26以上、OpenCV 4.10以上です。AIはPyTorch 2.2以上、学習は2.6以上で、どちらも2.16未満です。検証した2.16.0 CPU版では同梱モデルの読込とTorchScript書き出しに必要なAPIが使えませんでした。
- GPU検証では、上のCPU版を入れる工程を環境に合う [PyTorchの導入](https://pytorch.org/get-started/locally/) に置き換えます。`torch.cuda.is_available()` とFFmpegの `hevc_nvenc` は別々に確認します。エンコーダー一覧への掲載だけではドライバーの初期化成功を判定できません。
- wheelに `_pack.cu` が含まれます。`models/` はリポジトリに含まれ、wheelからは除外されます。インストール先を変える場合もCLIには `--model-path`、GUIには `SDR2HDR_MODELS_DIR` で実体を渡します。

## 2. 変換の入口と終了条件

[CLI](../src/sdr2hdr/cli.py) と [GUI](../src/sdr2hdr/gui.py) は設定を `ConversionRequest` にまとめます。`run_conversion` はリクエストのコピーを検査し、相対パスを開始時の作業ディレクトリに固定します。GUIはキュー登録時の `ConversionFiles` も渡すため、登録後のファイル変更を検出できます。

次の例はリポジトリ直下にある `input.mp4` を120フレームまで変換します。外部サービスは不要です。出力には未使用のファイル名を選んでください。

```python
from pathlib import Path

from sdr2hdr.app import CancelToken, ConversionCallbacks, ConversionRequest, run_conversion

target = Path("api-preview.mp4")
if target.exists() or target.is_symlink():
    raise FileExistsError(target)

request = ConversionRequest(
    input_path="input.mp4",
    output_path=str(target),
    model_path="models/enhancement_model_reuse_v1.pt",
    input_eotf="auto",
    tone="reference",
    backend="numpy",
    encoder="libx265",
    max_frames=120,
    measure_decoded=True,
)
token = CancelToken()
events = ConversionCallbacks(on_status=print)
result = run_conversion(request, callbacks=events, cancel_token=token)
print(result.processed_frames, result.cancelled, result.partial_saved, result.max_cll)
if not result.cancelled or result.partial_saved:
    print(result.output_path)
```

`on_progress(processed, total, fps)` の `total` と `fps` は未確定なら `None` です。GUIではワーカーからメインスレッドへイベントを渡します。独自のUIでもコールバックで長い処理を行うとフレーム処理が止まります。中止は別スレッド等から `token.cancel()` を呼びます。`on_complete` は中止時にも呼ばれるため、`cancelled` と `partial_saved` を先に調べます。失敗は `on_error` 通知後に例外として呼び出し側へ伝わります。

| 設定 | CLI | GUI | Python APIの初期値 |
| --- | --- | --- | --- |
| 入力の伝達関数 | `auto` | `auto` | `auto` |
| 目標ピーク輝度 | `--peak-nits` 省略時はプリセット値 | `Peak Nits` が空欄ならプリセット値 | `peak_nits=None` でプリセット値 |
| プリセット、スタイル、トーン | `portrait / natural / vivid` | 同左 | 同左 |
| エンコーダー | `libx265` | WindowsはNVENC、macOSはVideoToolbox、ほかはx265 | `libx265` |
| ハードウェアエンコーダー失敗時のx265再試行 | 有効、オプションで無効化 | 有効 | `fallback_to_x265_on_hardware_error=False` |
| CUDA Graph | 対象時に有効 | 対象時に有効 | `cuda_graphs=False` |
| 復号後の光量測定 | `--measure-decoded` で有効 | チェックボックスで有効 | `measure_decoded=False` |

CLIの終了コードは成功が `0`、変換失敗が `1`、引数解析のエラーが `2`、中止が `130` です。オプションと既定値は [`build_parser`](../src/sdr2hdr/cli.py) と `sdr2hdr --help` を照合してください。`audio_source_path` などAPI専用の設定もあります。

## 3. 映像が通る経路

| 順序 | 入出力の契約 | 変更するときに読む箇所 |
| --- | --- | --- |
| 1. プローブ | コンテナとストリーム情報から `VideoInfo` を作成。時刻は有理数を優先 | [io.py](../src/sdr2hdr/io.py) の `ffprobe_video` |
| 2. 復号 | 対象のYUVはプレーナーのまま取り込み、ほかはBGR24またはBGR48へ | [io.py](../src/sdr2hdr/io.py) の `open_decoder` と [_planar.py](../src/sdr2hdr/_planar.py) |
| 3. 任意の超解像 | RTX VideoとOpenVINOはSDRのまま拡大してから次段へ | [rtx_video.py](../src/sdr2hdr/rtx_video.py) と [intel_video.py](../src/sdr2hdr/intel_video.py) |
| 4. 解析 | 線形BT.709の解析画像で輝度、シーン変化、保護マスクとAI残差を計算 | [core.py](../src/sdr2hdr/core.py)、[masks.py](../src/sdr2hdr/masks.py)、[ai.py](../src/sdr2hdr/ai.py) |
| 5. 描画 | 元の線形RGBからBT.2020に変換し、補正ゲインを適用。光量集計、PQ化、ディザ、量子化 | [color.py](../src/sdr2hdr/color.py)、`_finish_numpy` と `_finish_torch` |
| 6. 符号化 | 原寸または超解像済みなら10ビット4:2:0、FFmpegでサイズ変更するならRGB48を渡し、HEVC映像を一時MP4へ | [io.py](../src/sdr2hdr/io.py) の `open_encoder` |
| 7. 測定と多重化 | 任意で全編復号し、静的メタデータを挿入。映像をコピーし音声を追加 | [hdr10.py](../src/sdr2hdr/hdr10.py) の `measure_decoded_light_levels` と `mux_hdr10` |
| 8. 保存 | 先頭フレームの信号とファイルの状態を検査し、完成品を配置 | [app.py](../src/sdr2hdr/app.py) の `_publish` と [files.py](../src/sdr2hdr/files.py) |

### 入力の解釈

- 添付画像とサムネイルを除いて先頭の映像を選びます。90度単位の回転を扱い、縦横が入れ替わる場合はサンプルアスペクト比（SAR）も反転します。PQ・HLGのタグを持つ入力は変換前に拒否します。
- RGBに戻す処理と、線形光に戻す処理は分けます。Y′CbCr行列はタグを優先し、不明なら原色と寸法から推定します。通常の未指定YUVはリミテッドレンジ、JPEG系やフルレンジ指定はフルレンジとして扱います。リミテッドRGBは各成分を一度だけ展開します。
- 整数のグレースケール入力では元の深度で同じ平面をRGBに複製し、リミテッド指定がある場合だけレンジを展開します。例えば10ビットの映像用黒と白は64と940です。NumPy経路の16ビットBGRはOpenCVで65,536要素のLUTが使えるかを試し、非対応なら同じ表をNumPyで参照します。
- `supports_planar` は回転なし、プログレッシブ、偶数寸法、対応行列・色差位置の4:2:0を選びます。8ビットの `yuv420p` と `yuvj420p`、10・12・16ビットのリトルエンディアンを扱います。色差の位置に合わせて補間します。インターレース等はFFmpeg側に回し、必要なら `bwdif` を使います。
- `input_eotf` の既定値はすべての入口で `auto` です。キュー登録時は `auto` を保持し、各ファイルのプローブ後に [`infer_sdr_eotf`](../src/sdr2hdr/color.py) で伝達関数を決めます。タグのないRGBはsRGB、一般的なYUVやBT.709指定の映像は黒レベル0のBT.1886（指数2.4）になります。`SDRToHDRProcessor` にRGB/BGRフレームを直接渡す場合は、タグのないRGBと同じ扱いです。
- `srgb`、`bt1886`、`linear`、`gamma22`、`gamma28` の明示指定を優先します。未対応のLog信号などは自動判定に失敗します。0.2.0の既定の見え方を再現する場合はGUIでは `bt1886`、CLIと `ConversionRequest` では `srgb` を明示します。

### 画質を決める設定

[`build_request_config`](../src/sdr2hdr/app.py) はプリセットをコピーし、指定値を反映してからHDRスタイルの係数を掛けます。GUIの `Peak Nits` は空欄なら `None`、入力時は数値としてキューに保存します。プリセット変更時も手入力値を維持し、`validate_request` でCLIと同じ輝度範囲を検証します。次は有効なモデルを指定し、ピーク輝度と強さを上書きしない場合の値です。

| `--preset` | 目標ピーク cd/m² | AI Strength | 解析倍率 |
| --- | ---: | ---: | ---: |
| `poc` | 600 | 0.15 | 0.75 |
| `portrait` | 800 | 0.25 | 0.85 |
| `balanced` | 1,000 | 0.30 | 1.00 |
| `high` | 1,000 | 0.42 | 1.00 |

`portrait` はモデル指定時に強さを0.25に調整します。設定オブジェクトの初期値だけを読むと、画面上の値と一致しません。`--ai-strength` は0〜1です。0では推論を省略しますが、リクエストの検証には既存の `.pt` が必要です。PyTorchを使わない最小構成は基本依存だけを入れ、`--backend numpy --ai-strength 0` とFFmpegスケーラーを組み合わせます。

Python APIで `ConversionRequest.highlight_boost` に数値を指定すると、スタイル倍率を反映した固定値を使います。指定値0はシーン適応の下限0.55に引き上げません。マップに基づく補正や露出・ディテールの処理は引き続き有効です。省略時はシーンの最初のフレームでハイライト係数を決定し、次のカットまで保持します。

1. 解析用の線形BT.709 RGBから輝度と色の変化を計算します。暗部、肌、白飛び、高彩度、焼き込み文字のマスクで補正量を抑えます。32×32の各区画で前フレームとのRGB平均の差を求め、3成分の最大差と最小差の開きも動きの判定に使います。この開きを全区画で平均すると、等輝度の2色が入れ替わるカットでも逆方向の色変化が打ち消し合いません。
2. [TorchScriptモデル](../src/sdr2hdr/ai.py) は `[N, 3, H, W]`、0〜1の線形BT.709 RGBを受け、ハイライト拡張、局所コントラスト、保護の残差を返します。通常は解析画像の縦横を半分にし、各辺を最低64画素にして推論します。出力は浮動小数点の `[1, 3, H, W]` で検査し、各残差を解析解像度へ合わせてからAI Strengthを掛けて基礎マップへ加算します。同梱の3段モデルと学習用の4段モデルは同じ入出力契約を使います。学習の再開には学習用チェックポイントを用います。
3. `_gain` でRGB共通の補正量を求めます。必要なときはゲインマップだけを原寸へ補間します。出力色は解析用に狭めた色域を経由せず、入力原色から線形BT.2020に変換します。Display P3で範囲外に出る色は、輝度を保ちながら境界まで無彩色方向へ寄せます。
4. `reference` は平坦な拡散白を203 cd/m²に置き、周囲との差があるハイライトを伸ばします。`vivid` は指定ピークに白を置き、中間調へシーンの明るさを反映します。`--peak-nits` の範囲は `reference` で203〜10,000、`vivid` で1〜10,000です。PQ変換の分母はどちらも10,000 cd/m²です。

### 出力形式とサイズ変更

出力はHEVC Main 10、BT.2020原色、ST 2084 PQ、BT.2020非定輝度行列、左寄せ4:2:0、リミテッドレンジです。直接量子化する経路ではY′を64〜940、Cb/Crを64〜960、色差の中心を512とします。圧縮後には範囲外の値も生じます。

直接出力の色差補償は本実装の画作りです。色の境界で左寄せ双線形補間後のRGBを推定し、最大成分が設定ピークのPQ値を0.0275以上超える部分に応じて色差の長さを減らします。色差サンプル自体の `max(R′, G′, B′) − Y′` が0.18を超えたら補正を弱め、0.21125で打ち切ります。高彩度の細線を白い縁からの漏れと誤認して脱色するのを防ぐためです。CbとCrには同じ係数を掛け、丸めた10ビット色差からY′の補正量を求めます。実際の補間やHEVC圧縮で局所ピークは変わります。[再監査の結果](RECHECK.md)では色差と超過画素数を分けて比較しています。

- 原寸の奇数辺は1画素増やします。倍率指定は0より大きく4以下です。`--target-resolution 3840x2160` のような明示寸法は両辺とも偶数にし、1以外の倍率と併用しません。出力の最小寸法は16×16です。入出力とも一辺16,384、総画素数35,651,584を上限に検査します。エンコーダー固有の制約もあります。
- `ffmpeg` はHDR化した後に `lanczos`（既定）、`bicubic`、`bilinear` でリサイズします。縮小時に `zscale` が利用可能なら線形光でフィルターを掛けます。拡大のみの場合や `zscale` がない場合はPQ値で処理します。
- `rtx-video` は `python -m pip install -e ".[ai,rtx]"` と対応RTX環境が必要です。`--rtx-video-quality` は `low / medium / high / ultra`、既定は `high`。NGXセッションをジョブ単位で再利用し、SDKの出力バッファを次フレームが上書きする前にコピーします。
- `intel-vino` は `python -m pip install -e ".[ai,intel]"` で導入します。`--intel-sr-model` は `sr-1032`（4倍、既定）または `sr-1033`（3倍）、`--intel-sr-device` は `AUTO / CPU / GPU` です。初回に必要なモデルを取得し、[サイズとSHA-384を照合](../src/sdr2hdr/_omz.py)します。キャッシュは `~/.cache/sdr2hdr/intel_models/`、変更先は `SDR2HDR_INTEL_MODELS_DIR` です。
- ニューラル超解像はサイズ変更時に使います。片方の辺でも縮小する場合はFFmpegを選択します。超解像を使うとHDR処理対象の画素数も増えるため、拡大方法を比較するときは処理順も記録します。

## 4. 光量値とメタデータを追う

各画素の線形BT.2020 RGBの最大成分を `M(t,x,y)` とし、単位をcd/m²にそろえます。MaxCLLは全フレーム・全画素の `M` の最大値です。MaxFALLはフレームごとに `M` の画面内平均を求め、その最大値を取ります。飽和した単色では、これらの元になるMaxRGBと重み付き輝度Yが異なる点に注意してください。

| 測定方法 | 測定点と目的 |
| --- | --- |
| 既定 | 線形BT.2020にゲインを適用した後、ディザ・最終スケーリング・色差間引き・圧縮より前。GPUでは最大値と平均をデバイス上に保持し、終了時に取り出す |
| `--measure-decoded` | 一時HEVCを全編復号。16ビットRGBの最大成分を逆PQの表で光量に変換し、処理枚数とも照合。大きなフレームでは全65,536コードの度数を使って平均を計算する |

復号後のピークは圧縮や色差補間によって目標を超えます。マスタリング表示情報はBT.2020/D65、最低0.0001 cd/m²、最高は設定ピークの仮想ディスプレイを表します。MaxCLLがこの最高値を上回る場合でも、測定値と設定値を分けて記録します。

復号測定は2面のバッファを交互に使い、集計中に次の1枚だけを読み込みます。キャンセル時にはFFmpegを先に止めて読み込み待ちを解除します。1枚の受信が120秒間完了しない場合はエラーとし、途中までの光量値で多重化しません。

[`_copy_video`](../src/sdr2hdr/hdr10.py) は4バイト長のNALを前提に、一時MP4のキーフレームへマスタリング表示情報と光量情報のprefix SEIを挿入します。時刻と継続時間を保持したまま、断片化MP4をFFmpegに渡して映像をストリームコピーします。対応するFFmpegではコンテナにも表示情報を書き込みます。MP4・M4V・MOVでは `hvc1` を使用します。

出力検査の `has_expected_hdr_metadata` は先頭の信号とメタデータを調べます。後半の破損や時刻の問題を調べる場合は、下記の全編復号やパケット検査も行ってください。

## 5. 時刻と音声

- フレームレートは `Fraction` で保持します。たとえば `30000/1001` を小数へ丸めずFFmpegへ渡します。標準レートに近い不正確な推定値は、先頭のパケット時刻からドリフトを判定します。短い入力や不規則な映像で無条件に最寄りの値へ丸めません。
- コンテナのないH.264、HEVC、MPEG-1/2 Video、MPEG-4 Part 2では、平均値が25 fps、名目値がフィールド数になることがあります。先頭32パケットまでを読み、並べ替えを考慮して先頭16枚の表示間隔またはフレームの継続時間を調べます。一定間隔を確認できても継続時間が不正確な場合は入力に `-r` を指定します。時刻がある1枚だけで継続時間がなければ、入力の推定レートで1枚を保持します。判定はファイル名の拡張子ではなくデマルチプレクサー名を使います。MP4形式の `.m4v` は通常のコンテナとして扱います。
- VFRは推定平均レートのCFRにそろえます。映像の複製や間引きが起きるため、枚数の比較に加え、先頭・末尾のPTS、連続フレームの間隔、DTSの単調性、音声との相対時刻を調べます。Bフレームのあるパケットは表示順と復号順が異なります。
- 映像と音声の開始オフセットを個別に扱います。`--max-frames` や部分保存では実際に処理した枚数に合わせて音声を切ります。ストリームコピーの末尾には音声パケット単位のずれがあり得ます。字幕・添付ファイル・チャプターは出力へ移しません。
- 音声付きで映像の開始時刻が分からない場合や、短いMatroskaでコンテナの開始値が代用されている可能性がある場合は、先頭32パケットを上限に最初の表示フレームの時刻を確認します。時刻を取れなければストリームの推定値を維持します。
- 映像の途中で解像度や画素形式が変わると、FFmpegはフィルターを[再初期化して処理中のフレームと状態を失う](https://ffmpeg.org/ffmpeg.html#Advanced-Video-options)ことがあります。`metadata` フィルターが使える環境ではグラフの先頭に限って標準エラーへ識別行を出し、複数回の開始を検出します。DTSの逆行エラーも監視します。
- 伝達関数や原色だけの変更ではグラフの再初期化が起きないことがあります。入力フィルターの先頭で [`showinfo`](https://ffmpeg.org/ffmpeg-filters.html#showinfo) が出す画素形式、色差位置、画素比、寸法、レンジ、行列、原色、伝達関数を、最初に観測した値と比較します。画素のチェックサム計算は無効です。デコーダーのログは別スレッドで読み、フレーム情報をエラー履歴には残しません。形式の変化を検出したら変換と学習用サンプルの保存を止めます。
- `showinfo` 有効時のデコーダーでは子プロセスのログ着色を無効にし、行頭のフィルター名とエラーのレベルを読みます。グラフ開始は識別行の完全一致で数え、4,096バイトを超える行の続きやタイトル、入力パスに似た文字列があっても判定に使いません。
- 上記4形式のコンテナのない入力では、先頭32パケットの検査時に既知のSARが複数あれば停止します。一定のレートが判明した場合、復号時のストリーム情報の再取得を `-nofind_stream_info` で省きます。先頭のSARで各フレームの値が[上書きされる場合](https://ffmpeg.org/doxygen/trunk/ffmpeg__dec_8c_source.html)があるためです。
- この検出はFFmpegのビルドとフレーム情報の書式に依存します。`showinfo` がない場合や、デコーダーが固定値としてフィルターに渡す属性では途中変更を検出できないことがあります。途中で形式が変わることが分かっている映像は、変化点で分割してください。

| 保存先 | 音声をコピーする条件 |
| --- | --- |
| MP4、M4V、MOV | AAC、MP3、AC-3、E-AC-3、ALAC。MOVはPCMも対象 |
| TS、M2TS | AAC、MP2、MP3、AC-3、E-AC-3、DTS |
| MKV | 全音声をコピーする設定。コンテナが対応しない音声は多重化に失敗し得る |

[`build_audio_output_args`](../src/sdr2hdr/io.py) はMP4系とTS系で対象外のトラックだけをAAC 192 kbpsへ変換します。音声のハッシュを比較する試験ではコピー対象のトラックを選びます。

## 6. 並列処理と再試行

`_pump_frames` は読み込みと書き込みを別スレッドに分け、変換スレッドだけが時間方向の状態を更新します。入出力キューの各上限は入力が3840×2160画素以上なら1、それより小さければ3です。CPUで4:2:0の色差補間を行う場合は、読み込みスレッドでBGR16まで変換し、入力キューを1枚に制限します。終了を判定するときはワーカーの生存状態と残りのキューを両方確認します。CUDAからの非同期転送では `PendingFrame.wait()` の完了後に出力バッファを読みます。

NumPyとPyTorch CPUでは、色差補償の作業領域を減らすために画面を水平な帯に分けます。残差の補正、ピークの抑制、Y′補償の各段階で隣の色差行を参照するため、上下に3組ずつ、元画像で6行ずつを余分に読みます。ディザーの座標は全画面で固定し、帯ごとに中央の担当範囲だけを出力します。

| 切り分けたい処理 | 確認方法 |
| --- | --- |
| 色変換とAI | `--backend numpy`、`--backend torch-cpu`、`--backend cuda` を同じ入力で比較。`--device` はモデルの実行先。`--inference-precision fp16` はCUDA推論のみでHDR演算はFP32 |
| [CUDA Graph](../src/sdr2hdr/_cuda_graph.py) | `--no-cuda-graphs` で無効化。対象はCUDA、超解像なし、入力画素数が2560×1440以下、枚数不明または12枚以上、同梱モデルまたは推論なし等。3枚の予熱後に固定アドレスで再生し、状態もグラフ内で更新。APIから使うときはキャプチャ中に別のCUDA処理を走らせない |
| [CUDA演算の融合](../src/sdr2hdr/_cuda_pack.py) | `--no-cuda-fusion` で無効化。CUDA版PyTorch 2.14系とNVRTC、4:2:0直接出力が前提。推定枚数不明または総出力画素数2億以上で準備。PQ変換と10ビット化の照合後、7種のマスクと対応する平面入力の補間を個別に照合。不一致の処理は通常のPyTorch演算へ戻す |
| エンコーダー | x265の `preview / balanced / final` は順にveryfast CRF 20、medium CRF 16、slow CRF 14。NVENCは `balanced` がCQ 18、`final` がCQ 14・High tier・上限90 Mbps。再生機器の対応と出力サイズも確認 |

NVENCの `balanced` は出力の幅×高さが2,228,224画素を超えて8,912,896画素以下、かつ毎秒267,386,880画素以下なら `-maxrate 25M` を指定します。[HEVC Main tierのLevel 5の値](https://ffmpeg.org/doxygen/trunk/h265__profile__level_8c_source.html)を使い、レベル自体はエンコーダーが選びます。1080pや4K60では従来どおり上限を指定しません。[NVENCのVBRと目標品質](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvenc-video-encoder-api-prog-guide/index.html)では映像の複雑さに応じて実際のビットレートが変わります。

[平面入力のCUDA処理](../src/sdr2hdr/_unpack.cu)は色差座標を1/4画素単位の整数で表し、4通りの位相から3次補間の係数を選びます。係数のパラメーターはCPUと同じ `a = -0.75`、境界は端の複製です。これにより正規化座標の丸めと、画像全体の座標表の保持を避けます。マスクはRGBの連続配置とCHWの記憶域を持つHWCビューの両方に対応します。

`backend=auto`、`device=auto`、FP32、RTX Video以外の組み合わせで、認識できるGPUメモリ不足や初期化エラーが起きるとCPUで先頭から再試行します。ハードウェア符号化の障害は別経路で、再試行が有効ならx265へ切り替えます。性能計測では `--no-fallback-to-x265-on-hardware-error` を使うか、実際に使われたエンコーダーをログで確認します。容量不足や書き込み権限エラーは再符号化で解決しません。

## 7. 保存の境界と中断

`ConversionFiles.capture` は入力、モデル、外部音声と出力の状態を保存します。ファイルのデバイス、識別番号、サイズ、更新時刻などを使う検査です。全内容をハッシュで固定する仕組みや排他ロックはありません。変換中にほかのプロセスから同じパスを書き換えないでください。

- 出力と同じボリュームに中間映像と最終候補を作り、検査と入力の再確認を経て配置します。完了時、既存の出力が当初の状態を保っていれば置き換えます。新規ファイルは同名の別ファイルが現れた場合に上書きしません。
- 中止時、処理済みのフレームがあれば通常の出力名、続いて `.partial`、`.partial-2` などの空き名を探します。`--discard-partial-output-on-cancel` や処理枚数0では部分保存しません。復号測定の途中で中止すると、保存する映像の光量には符号化前の値を使います。
- WindowsではFFmpeg子プロセスを別グループに分離し、最初の `Ctrl+C` で部分保存を完了できるようにしています。保存中に再度割り込むと処理が打ち切られることがあります。

## 8. 変更の検証と再現手順

### テストとビルド

リポジトリ直下で有効化した環境から実行します。PowerShell 7.4以上の場合、[`verify.ps1`](../scripts/verify.ps1) が差分検査、Ruff、pytest、wheelの生成と内容検査をまとめて行います。

```powershell
pwsh -NoProfile -File scripts/verify.ps1 -Python (Get-Command python -CommandType Application | Select-Object -First 1).Source
```

個別のコマンドは `python -m ruff check --select E9,F src scripts tests`、`python -m pytest tests -q -rs`、`python -m build --wheel` です。画面のないLinuxではTkの試験に `xvfb-run -a` を使います。[CI](../.github/workflows/ci.yml) はUbuntuのPython 3.11と3.13、Windowsの3.13でCPU版を検査します。GPU固有の変更は該当デバイスでも確認します。

| 変更箇所 | 最初に確認する回帰テスト |
| --- | --- |
| 伝達関数・原色・色差位置 | [test_signal.py](../tests/test_signal.py)、[test_planar.py](../tests/test_planar.py) |
| 時刻・音声・保存・中止 | [test_io.py](../tests/test_io.py)、[test_pipeline.py](../tests/test_pipeline.py) |
| 画面・キュー・CLI | [test_frontends.py](../tests/test_frontends.py)、[test_gui_status.py](../tests/test_gui_status.py) |
| 超解像・学習・書き出し | [test_super_resolution.py](../tests/test_super_resolution.py)、[test_training_review.py](../tests/test_training_review.py)、[test_export_model.py](../tests/test_export_model.py) |

### SDRテストパターンから再現する

以下はリポジトリ直下から実行します。`build/signal-check` を作成済みなら、すべてのコマンドで未使用のディレクトリ名に変更してください。

```powershell
New-Item -ItemType Directory -Path build/signal-check
python scripts/check_signal.py --generate build/signal-check/input.mkv
sdr2hdr build/signal-check/input.mkv build/signal-check/output.mp4 --model-path models/enhancement_model_reuse_v1.pt --backend numpy --encoder libx265 --input-eotf bt1886 --tone reference --measure-decoded
python scripts/check_signal.py build/signal-check/output.mp4 --white 203
ffprobe -v error -select_streams V:0 -read_intervals "%+#1" -show_streams -show_frames -of json build/signal-check/output.mp4
ffmpeg -nostdin -v error -xerror -i build/signal-check/output.mp4 -map 0:v:0 -f null -
```

[`check_signal.py`](../scripts/check_signal.py) は専用の768×384、24 fps、40枚の配置を読みます。原寸・全編を保ちます。生成される `output.signals.json` で白、パッチ色差、ランプ誤差、シーン切替時の変動を確認します。`portrait / vivid` に切り替えたら別名で変換し、`--white 800` を使います。これらの色差は指定した表示変換からの偏差です。実写のHDR原版と一致するかは別の評価が必要です。

測定前にHEVC Main 10、PQ、BT.2020 NCL、10ビット4:2:0、limited、左寄せ、平均24 fpsを確認します。色票の中2行は有彩色16色です。`hue_mae_deg` はICtCpのCt–Cp平面上の色相角差の絶対値平均、`chroma_ratio` は同じ平面上の原点からの距離の出力対基準比の平均です。復元後に無彩色となったパッチは色相の集計から除きます。`luma_outside_nominal` は復号後のY′が64〜940の外にあるサンプル数です。圧縮で生じたわずかなオーバーシュートも数えます。

このスクリプトは変換器から独立した計算で色差を2×2に複製します。`peak_Y` は線形RGBから求めた測色上の輝度の最大値、`peak_maxRGB` は最大成分のピークです。いずれもこの補間条件での診断値です。`--measure-decoded` と照合するときは、FFmpegのビルド、補間方法、フィルタースレッド数までそろえて比較します。

### 実素材の確認と速度測定

`sdr2hdr-frames` と `sdr2hdr-compare` の `--times` は各映像の先頭フレームからの秒数です。指定時刻で画面に残る最後のフレームを抽出します。VFRで表示が続いている間に次のフレームを先取りしません。シーク先が遅すぎるときは12秒手前、必要なら先頭から再試行します。TSのようにキーフレームの間隔が長いファイルでは再試行に時間がかかります。

最低3秒の `input.mp4` と、それを全編変換した `output_hdr.mp4` を用意します。比較には同じ時刻を指定し、出力には新しい名前を使います。

```powershell
sdr2hdr-frames output_hdr.mp4 build/frames --times 1,2 --hdr-preview
sdr2hdr-compare input.mp4 output_hdr.mp4 build/compare --count 4 --metrics-json build/compare/metrics.json
python scripts/benchmark.py input.mp4 build/cpu.mp4 --backend numpy --encoder libx265 --frames 120 --warmup 1 --runs 5
```

`benchmark.py` の `--input-eotf` は読み込んだ `ConversionRequest` の既定値（現行版では `auto`）を使います。[監査時の測定](AUDIT.md) を再現する場合は、比較する両方の版で `--input-eotf bt1886` を明示します。

[`review.py`](../src/sdr2hdr/review.py) の `--hdr-preview` は固定露出のSDR確認用です。`--hdr-tiff` は16ビットPQ RGB、`--hdr-exr` は線形BT.2020（1.0が1,000 cd/m²）を書き出します。3種類の指定は排他的です。

[`benchmark.py`](../scripts/benchmark.py) は動画と同じベース名のJSONに環境、設定、各回の計測値、中央値を記録します。CUDAとNVENCを使う場合は出力名を変え、`--backend cuda --encoder hevc_nvenc` を指定します。`--profile` はCUDA Graphの再生を無効にするため、通常の速度測定とは分けます。入力、解像度、AI強度、精度、音声、品質設定、復号測定の有無をそろえ、fpsに加えて処理時間、出力容量、メモリ、画質も記録します。

実測例と再現条件は[監査記録](AUDIT.md)を参照してください。新しい学習用モデルの準備、データ分割、学習再開、TorchScriptとONNXへの書き出しは[学習ガイド](../TRAINING_PLAN.md)にまとめています。
