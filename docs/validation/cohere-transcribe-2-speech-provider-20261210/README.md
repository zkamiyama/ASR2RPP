# 修正付きspeech.cpp providerの検証

2026-12-10 JST。speech.cpp v0.15.0へASR2RPPのUTF-8前処理パッチを適用し、[初回比較](../../cohere-transcribe-2-comparison.md)と同じ日本語40音声を実アプリから処理した。RPP・OTIO・JSONを各40件書き出し、以前に欠けた8文字・11出現すべてに独立した1文字のnative区間が付いた。認識本文は未修正時と全件同じだった。[原因と修正内容](../../cohere-transcribe-2-timestamp-diagnosis.md#修正後のspeechcppでの実音声検証)

## 結果と評価範囲

| 指標 | 未修正speech.cpp | パッチ適用後 |
|---|---:|---:|
| 正規化ASR CER（全40件） | 26/331＝7.85% | 26/331＝7.85% |
| 以前に欠けた文字の独立した区間 | 0/11出現 | 11/11出現 |
| 対象語の両境界を取得 | 18/40 | 24/40 |
| 対象語の両端が100 ms以内 | 15/40 | 21/40 |
| 最初の出力開始MAE（同じ文頭20件） | 86.22 ms | 24.17 ms |

入力は10話者・40音声・65.11秒で、各音声のSHA-256と標本のメタデータは元の比較と一致する。Linux CPU・8スレッド・`ja`・`verbatim`・native時刻で実行し、正解本文と正解時刻は推論へ渡していない。CERはNFKC、casefold、Unicodeの空白と句読点を除いた全331文字で計算した。誤りや欠測を分母から外さない。[予測](patched40/predictions.json)、[採点](patched40/scores.json)、[実行条件](patched40/invocation.json)

対象語の両境界は、認識された対象語の両端が返されたtokenの境界と一致する場合だけ取得する。文字単位への分割や時刻補間は行わない。取得率としきい値以内の成功率は全40件、MAEは両境界を取得できた標本で集計する。修正後の開始MAEは31.62 ms、終了MAEは46.32 ms（24件）。未修正の34.41／49.47 ms（18件）とは母集団が違う。従来から取得できた同じ18件の個別時刻は変わっていない。

Anime Whisper＋Qwenとの共通16対象語では、開始MAEが41.50／27.69 ms、終了MAEが26.21／24.96 msだった。Animeの正規化ASR CERは6.95%のままである。各方式の取得件数と共通集合は`scores.json`の`systems`と`pairs`に保存している。

最初の出力開始は正規化後に文字が残る最初のtokenの開始時刻と、正解本文の最初の語の開始時刻（first reference word onset）との差である。認識が正しい例に限定せず、返された最初の境界を測る。発話終端は評価していない。11出現の独立区間には既に誤認識された文字も含み、11/11を認識正解率や人手時刻との一致率とは扱わない。短い自然読み上げの結果であり、アニメ演技・雑音・長尺音声の順位へ広げない。

## 検証を分けて読む

| 検証 | 確認したこと | 含まないもの |
|---|---|---|
| 公式PRの文字列処理 | 固定PR headの2メソッドと正規表現を実tokenizerで実行。保存40本文を保持し、欠落8文字をラベル化。追加5入力でも終了 | 通常のAutoProcessor、モデル重み、音声・時刻生成 |
| nativeの文字処理 | 実GGUFのtokenizer metadataと本物の`Words`を公式PR由来の期待値に照合。75本文・475要素の差0、未修正の対照は36本文で差。原文offsetは9入力・29箇所で一致 | 音声・tensor推論、人手時刻との比較 |
| 未修正providerの接続 | 同じ40音声を3形式へ書き出し、前回の未修正speech CLIと全文・全token値が一致 | パッチによる時刻の改善 |
| 修正後providerの実音声 | 40件の3形式出力、JSONの形式、native値の保持、OTIO読戻、RPPのヘッダーと音声参照、正解時刻との採点 | GPU推論、REAPER再生、処理速度の比較 |
| VAD・VAD後のQwen | 修正済み実行環境で各2音声、合計12出力の接続確認 | 全40件の精度評価 |

合成CTCの回帰チェックは[専用コード](../../../native/speech_alignment_check.cpp)で別に行い、文字処理20例とCTC 4例が通過した。自作metadata-only GGUFと合成logitsを使い、モデル重み・音声・ニューラル推論は使わない。反復ラベル、フレームの2倍化、フレーム不足、境界推定からCTCへのフォールバックを確認した。未修正の対照は「箸」の復元で想定どおり失敗した。[結果](native-text-check/synthetic-ctc-check.json)、[実行条件と対照](native-text-check/synthetic-ctc-provenance.json)

## 実行対象の固定

| 対象 | 固定値 |
|---|---|
| speech.cpp | v0.15.0、`13bb86b506776965308efc64808303d2fdc37cb7` |
| パッチ | `native/patches/speech-cpp-cohere-byte-fallback.patch` |
| パッチSHA-256 | `ffff11fdf244d57615a17f7ca5b0a8b24946f159c699b048073204979f49230a` |
| 検証したCPU実行ファイルSHA-256 | `42f6820d0a767da6414087700c1f6276a5711ff982f05cf9153fd8c6f24d1a05` |
| モデル | `sakasegawa/cohere-transcribe-2.0-GGUF`、`cohere-transcribe-2.1B-v2.0-Q8_0.gguf` |
| モデルrevision | `2216e3e003943341daeebb0bdcd82cf9f749c188` |
| モデルSHA-256 | `1c4cd29d85424305b0f9b0b16b730a153e36fd0dd80f1e66a0f2f120c31caf7a` |
| 公式修正PRのhead | #51946、`cd05285774cb7be5f6ae017b74d082d4d570f02a`。確認時点で未マージ |

ビルドの条件と適用後の差分ハッシュは[invocation.json](patched40/invocation.json)、実行時のコード・モデル定義・音声・各出力のハッシュは[verification.json](patched40/verification.json)にある。現在の固定設定は[versions.json](../../../native/versions.json)と[モデルTOML](../../../models/cohere-transcribe-2.toml)を参照する。環境が異なる再ビルドで同じバイナリハッシュになることは保証しない。

## 保存ファイル

| ファイル | 内容 |
|---|---|
| [patched40/predictions.json](patched40/predictions.json) | 修正後40件のraw ASR本文、最終本文、全token区間、状態、原本ハッシュ |
| [patched40/scores.json](patched40/scores.json) | 元の3構成、未修正speech、修正後speechの5構成を同じ定義で採点。話者単位1,000回・seed 20261210のbootstrapを含む |
| [patched40/verification.json](patched40/verification.json) | 40件の書き出し、native値、11出現の独立区間、入力・出力ハッシュの照合 |
| [patched40/invocation.json](patched40/invocation.json)、[native-app.log](patched40/native-app.log) | 実行引数、終了コード、実行環境とログ |
| [箸の全出力](patched40/JP_S006_08.export.json)、[飴の全出力](patched40/JP_S007_49.export.json) | 修正後のアプリJSON原本2例 |
| [native40-exports.json](native40-exports.json)、[箸の旧出力](JP_S006_08.export.json)、[飴の旧出力](JP_S007_49.export.json) | 未修正providerの接続確認と原本2例 |
| [optional-smoke.json](optional-smoke.json) | 修正後のVAD・VAD後のQwenの接続確認 |
| [probe_transformers_pr.py](probe_transformers_pr.py)、[結果](transformers-pr51946-text-probe.json) | 公式PRの文字列処理の局所検証 |
| [native-text-check/](native-text-check/) | 75本文の生成コード・期待値・照合結果、offsetチェック、入力と公開ファイルのハッシュ |
| [collect_provider_comparison.py](collect_provider_comparison.py) | 完了済みアプリ出力の照合・収集・採点。音声認識は実行しない |
| [environment.json](environment.json) | 精度測定時の環境と検証結果。後続の配布CIとは別の記録 |
| [ci.json](ci.json) | 配布CIのjob・artifact・配布物の監査結果と、精度測定時のコードとの対応 |
| [index.json](index.json) | このディレクトリの全ファイルのSHA-256とサイズ。索引自身は除く |

原本の絶対パスは測定時の実行ファイル・モデル・音声・出力場所を記録したもので、この公開ディレクトリ内のファイルを指すとは限らない。音声、モデル重み、外部ソース、大きなtokenizer JSONは同梱していない。データの作者とCC BY 4.0の帰属は[元の評価データの説明](../../cohere-transcribe-2-comparison.md#評価データ)に記載している。

## 保存予測を再採点する

リポジトリのルートで実行する。Python 3.11以降を使い、音声・重み・native実行ファイルは不要である。

```sh
python3 tools/score_asr_quality.py \
  docs/validation/cohere-transcribe-2-speech-cpp-20261210/manifest.json \
  docs/validation/cohere-transcribe-2-20261210/anime-vad.predictions.json \
  docs/validation/cohere-transcribe-2-20261210/anime-qwen.predictions.json \
  docs/validation/cohere-transcribe-2-20261210/cohere.predictions.json \
  docs/validation/cohere-transcribe-2-speech-cpp-20261210/predictions.json \
  docs/validation/cohere-transcribe-2-speech-provider-20261210/patched40/predictions.json \
  --output /tmp/cohere-patched-rescored.json --bootstrap-samples 1000 --seed 20261210
```

`cohere-speech-patched-app`が修正後の構成である。各構成の95%区間はばらつきの表示であり、方式間の差の有意差検定ではない。共通標本の比較には`pairs`のID集合と集計を読む。

## 同じ40音声で再推論する

Linux向けの例。まず[固定データの準備](../cohere-transcribe-2-speech-cpp-20261210/README.md#1-データを準備する)だけを実行し、`benchmark-data/speech-cpp/prepared/`へ同じ40音声を用意する。固定ParquetのSHA-256、seed 20261210、16 kHz mono PCM16への変換を用い、トリミングしない。未修正の公式ZIPは使わず、このリポジトリからパッチ付き実行環境をビルドする。

```sh
.venv/bin/python -m pip install -e '.[benchmark]'
.venv/bin/python tools/build_native.py speech_cpp:cpu
.venv/bin/python -m asr2rpp.cli models install cohere-transcribe-2
.venv/bin/python -m asr2rpp.cli run benchmark-data/speech-cpp/prepared/audio/*.wav \
  --asr cohere-transcribe-2 --asr-device cpu --asr-language ja --threads 8 \
  --timing native --format rpp,otio,json --output-dir benchmark-data/speech-patched/exports
.venv/bin/python docs/validation/cohere-transcribe-2-speech-provider-20261210/collect_provider_comparison.py \
  --manifest benchmark-data/speech-cpp/prepared/manifest.json \
  --exports benchmark-data/speech-patched/exports \
  --output benchmark-data/speech-patched/collected
```

出力先は新しい場所を選ぶ。推論CLIへ渡すのは40個の音声だけで、manifestは推論完了後に収集・採点用として渡す。収集スクリプトはmanifestが固定標本に一致すること、音声ハッシュ、3形式の出力、native値の保持を検査する。失敗や欠測も予測レコードと採点に残す。再実行した時点のsource hashとruntime hashは新しい結果に記録される。

文字処理だけを再検証する場合は[probe_transformers_pr.py](probe_transformers_pr.py)と[nativeの期待値生成コード](native-text-check/generate_text_oracle.py)の`--help`を参照し、保存された固定URL・SHA-256の素材を指定する。nativeチェックの実行・コンパイル引数は各結果JSONに記録している。元の絶対パスは手元で取得・ビルドした場所へ置き換える。

## 配布CIと実測コードの対応

[配布CI run 48461010051](https://github.com/zkamiyama/ASR2RPP/actions/runs/48461010051)は、commit `06d21045c14e987eda8054013c2fcba73406a5bc`に対する全4ジョブが成功した。ローカルのPythonテストは809件成功・スキップ0件である。CIの結果と検証範囲は次のとおり。

| ジョブ | 結果と確認した範囲 |
|---|---|
| test | Python 808件成功・1件スキップ、PCM CTest 1/1。FFmpeg未導入のため音声変換テスト1件をスキップ |
| Linux native | speech.cpp CPUビルド、runtime probe、合成CTCの文字処理20例・CTC 4例、Whisper実モデルの2入力確認 |
| macOS arm64 | Python 809件成功・スキップ0、PCM CTest 1/1。6実行環境の検証済みキャッシュ再利用、アプリのad-hoc署名、移動後の動作確認 |
| Windows | Python 808件成功・FFmpeg未導入による1件スキップ、PCM CTest 1/1。6個のCPU／Vulkan実行環境をビルドし、配布アプリのCLI／GUI・書き出し・speech CPU probeを確認 |

macOSの6実行環境は前runで構築されたもので、同じbuild recipeとmanifestのハッシュ検査を通して再利用した。完成ZIPではspeech.cpp CPU／Metalの2個のmanifestと、それぞれに列挙された計18ファイルのSHA-256を照合した。凍結アプリからのCPU probeと署名後のCPU実行ファイルのハッシュも一致した。署名はad-hocであり、公証は行っていない。

Windowsの完成ZIPでは6個の実行環境の計477ファイルをmanifestへ照合し、すべてのハッシュが一致した。speech.cpp CPU／Vulkanの2個に含まれる計18ファイルもこの検査に含む。Mac・Windowsとも、配布物のバージョン情報がspeechの2個だけをパッチ適用済みとして記録することを確認した。Windows版は未署名で、Macのような移動後の検証は行っていない。

macOSでMetalの実モデル推論を確認したのはWhisperである。QwenのMetal確認はrunnerにApple7のSIMD-group matrix機能がないためスキップした。WindowsのVulkan packのdevice probeはCPUだけを列挙した。Cohereの重みを使う推論はこの配布CIの対象に含めていない。CPU／Metal／Vulkan実行環境のビルド・同梱確認を、CohereのGPU精度検証へ読み替えない。

40音声を測定したコードはcommit `55c6a797cfa4b7aecdff96ed888bc071259ca631`の対象60ファイルとSHA-256がすべて一致する。その後のCI修正はWindowsのログ・テストfixtureの改行処理、同梱manifestに基づく配布物のバージョン情報、およびworkflowのステップ名に限られる。speech provider、採点コード、native builder、固定バージョン、C++パッチ、モデル定義は両commitで同一である。

`patched40`の本文・時刻・採点値・実行記録と原本ハッシュは変更していない。実測バイナリとCIでビルドしたバイナリは別々のハッシュで識別する。CIは40音声の追加精度測定ではない。また、ここに記したCIは上記commitの結果であり、後続の資料追記commitを直接検証した結果ではない。job、artifact、配布物、検証範囲の記録は[ci.json](ci.json)に保存した。
