# speech.cpp v0.15.0によるCohereの実音声検証

2026-12-10 JST。以前の[40音声の比較](../../cohere-transcribe-2-comparison.md)と同じ音声で、speech.cppのCohere Transcribe 2を実行した。全文ASRは以前のaudio.cpp出力と40件すべて一致した。native tokenの表示には全文が残ったが、対象語の両境界を取得できた18件と、その開始・終了時刻は以前と同じだった。[原因の説明と採用判断](../../cohere-transcribe-2-timestamp-diagnosis.md#実音声での再評価)を参照。

このディレクトリの結果は**speech.cppのnative CLI出力**を対象とする。ASR2RPPの時刻付き書き出しは実行していない。`predictions.json`の`status: "ok"`は測定用の変換処理がnative JSONを受理したことを表す。採点JSONの`delivered_cer`もこの構成では受理したnative本文のCERを意味し、ASR2RPPの書き出し成功率を意味しない。

## 結果と読み方

| 項目 | 結果 |
|---|---|
| 入力 | 10話者、40音声、合計65.11秒。各標本のメタデータ・音声SHA-256が元の比較と一致 |
| 全文ASR | 40/40件で元のaudio.cpp出力と一致。正規化CERは26/331＝7.85% |
| native tokenによる全文の文字保持 | 40/40件。ASR2RPPの書き出しは未評価 |
| 対象語の両境界 | 18/40件。元と同じ18件で個別の開始・終了時刻も一致 |
| 対象語の開始・終了MAE | 34.41 ms・49.47 ms（取得できた同じ18件） |
| 対象語の両端が100 ms以内 | 15/40件 |
| 最初の出力開始MAE | 元との共通16件では26.67 ms。今回の文頭全20件では86.22 ms |

正規化はNFKC、casefold、Unicodeの空白・句読点の除去を用いる。対象語の両境界は認識された対象語の開始と終了が返却tokenの境界と一致する場合にだけ取得する。tokenの途中を分割・補間して時刻を補わない。取得率としきい値以内の成功率は全40件、MAEは両境界を取得できた件を分母とする。[採点の定義](../../cohere-transcribe-2-comparison.md#タイムスタンプの評価)と[採点コード](../../../asr2rpp/quality.py)を参照。

最初の出力開始の誤差は正規化後に文字が残る最初のtokenの開始時刻から、正解本文の最初の語の開始時刻（first reference word onset）を引いて求める。発話全体の無音区間を独立に評価した指標ではない。共通16件と全20件のMAEを、そのまま改善・悪化の比較に使わない。[scores.json](scores.json)の`pairs`には同じIDに限定した集計を保存している。

以前に停止した8件では全tokenの開始・終了時刻の列が元のnative出力と一致し、欠落文字が隣のtokenへ追加されていた。「箸が」0.48–0.56秒は元の「が」の時刻で、正解の「箸」0.16–0.44秒を覆わない。全文が表示されることと、追加された文字に独立した時刻が付くことは別に確認する。元の成功32件のうち3件には一部tokenの時刻差があり、全40件の全token時刻が同一という結果ではない。[予測](predictions.json)、[正解](manifest.json)、[元のnative診断](../cohere-transcribe-2-20261210/native-alignment-failures.json)

## 保存ファイル

| ファイル | 内容 |
|---|---|
| [manifest.json](manifest.json) | 正解本文、対象語境界、音声情報、選定・変換の記録 |
| [native.stdout.jsonl](native.stdout.jsonl)、[native.stderr.log](native.stderr.log) | 40音声を1回のCLI実行へ渡したときの出力原本 |
| [native/](native/) | stdoutの各行を変更せず分けた40ファイル。対応は予測レコードの`artifact`にある |
| [predictions.json](predictions.json) | raw ASR本文、native tokenの全文と秒単位の区間、状態、原本ハッシュ |
| [scores.json](scores.json) | 元の3構成とspeech.cppの4構成を同じ採点方法で集計した結果 |
| [verify_saved_comparison.py](verify_saved_comparison.py) | Python標準ライブラリだけで保存JSON同士の一致を検証するスクリプト |
| [verification.json](verification.json) | 保存JSON間の本文・時刻・ハッシュの照合結果。音声の再実行や採点の再計算は含まない |
| [original-invocation.json](original-invocation.json) | 最初のnative CLI実行の引数・開始終了時刻・終了コード |
| [invocation.json](invocation.json)、[run.json](run.json) | 完了済みのnative実行を収集・採点した条件、ファイルSHA-256、入力音声の変化・プロトコル異常の検査 |
| [run_comparison.py](run_comparison.py) | 同じ40音声の再推論と採点、または完了済み実行の収集を行うスクリプト |
| [source-provenance.json](source-provenance.json) | 調べたspeech.cppのコミット、ソースファイルのハッシュ、catalogのモデル指定 |
| [runtime-provenance.json](runtime-provenance.json) | 配布ZIP・実行ファイル・共有ライブラリ・モデルの識別情報、CLI互換性の確認、採用判断 |
| [model-info.txt](model-info.txt) | 実行したモデルのメタデータと対応オプションをCLIで確認した出力 |
| [speech-tokenizer-probe.json](speech-tokenizer-probe.json) | 重みを使わない別の局所検証。表示tokenの区間は合成時刻であり、実音声の測定値ではない |

`run.json`やnative原本に含まれる絶対パスは、測定時の実行ファイル・モデル・音声・作業場所を記録したものである。この公開ディレクトリから参照できるファイルの場所を表すものではない。再実行では手元の場所を引数に指定する。`manifest.json`の`audio/...`はmanifestが置かれたディレクトリからの相対パスで、音声は同梱していない。保存予測を再採点するだけなら、これらの音声や元の絶対パスは不要である。

今回のmanifestは元の比較と`samples`全体が一致し、`provenance.created_utc`だけが異なる。このためmanifestファイル全体のSHA-256は元のファイルと異なる。元の記録・新しい記録を同一ハッシュに書き換えてはいない。

## 実行対象の固定

| 対象 | 今回使用したもの |
|---|---|
| 実行ファイル | [speech.cpp v0.15.0、Linux x64 CPU配布物](https://github.com/nyosegawa/speech.cpp/releases/download/v0.15.0/speech-0.15.0-linux-x64-cpu.zip)内の`speech` |
| 調べたソース | `13bb86b506776965308efc64808303d2fdc37cb7` |
| ZIPのSHA-256 | `00914e50b8e4656422e3618795ce694f7be4ce2940232ce02b4fc03d0d8ba7ce` |
| 実行した`speech`のSHA-256 | `9db23353dbf4b3481f7b1ed3936a6be2c7aa8200d0f9b03143c26fae554d7b0f` |
| モデル | `sakasegawa/cohere-transcribe-2.0-GGUF`の`cohere-transcribe-2.1B-v2.0-Q8_0.gguf` |
| モデルrevision | `2216e3e003943341daeebb0bdcd82cf9f749c188` |
| モデルSHA-256 | `1c4cd29d85424305b0f9b0b16b730a153e36fd0dd80f1e66a0f2f120c31caf7a` |
| CLI設定 | `cpu`、8スレッド、`ja`、`verbatim`、`--timestamps`、JSON |
| 採点 | seed `20261210`、話者単位のブートストラップ1,000回 |

モデルは[v0.15.0のcatalog](https://github.com/nyosegawa/speech.cpp/blob/13bb86b506776965308efc64808303d2fdc37cb7/tools/catalog/catalog.json)の指定を使った。以前のaudio.cpp用GGUFとはファイルが異なる。調べたソースのコミットは配布済みバイナリのビルド来歴を証明するものではないため、実際に実行したバイナリはSHA-256でも識別する。CPUで実行したが、この資料は処理速度の優劣を測る目的ではない。

## 保存JSON同士の一致を検証する

Python標準ライブラリだけで、全文ASR40件、共通の対象語18件・出力開始16件、以前に停止した8件の時刻列などを照合できる。リポジトリのルートから次を実行すると、このディレクトリの`verification.json`を再生成する。

```sh
python3 docs/validation/cohere-transcribe-2-speech-cpp-20261210/verify_saved_comparison.py
```

この検証は保存JSONを読む処理で、音声ファイルは開かず、記録された音声ハッシュを比較する。音声認識や採点値の再計算は行わない。採点を計算し直す場合は次の手順を使う。

## 保存予測を再採点する

リポジトリのルートで次を実行する。Python 3.11以降を使う。音声、モデル、speech.cppの実行ファイルは不要で、音声認識も再実行しない。

```sh
python3 tools/score_asr_quality.py \
  docs/validation/cohere-transcribe-2-speech-cpp-20261210/manifest.json \
  docs/validation/cohere-transcribe-2-20261210/anime-vad.predictions.json \
  docs/validation/cohere-transcribe-2-20261210/anime-qwen.predictions.json \
  docs/validation/cohere-transcribe-2-20261210/cohere.predictions.json \
  docs/validation/cohere-transcribe-2-speech-cpp-20261210/predictions.json \
  --output /tmp/speech-cpp-rescored.json \
  --bootstrap-samples 1000 \
  --seed 20261210
```

`systems`内の`speech-cpp-v0.15.0-cohere`が今回の構成、`cohere`が元のaudio.cpp経路である。`pairs`内のこの2構成の組を読むと、同じ18件の対象語境界と同じ16件の出力開始を比較できる。採点結果の分母、失敗・欠測ID、共通ID集合も合わせて確認する。

## 同じ40音声で再推論する

以下はLinux向けの例である。Python 3.11以降、FFmpeg、curl、unzipを用意し、リポジトリのルートから実行する。出力用の`prepared`と`run`には存在しないディレクトリを指定する。

### 1. データを準備する

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[benchmark]'
mkdir -p benchmark-data/speech-cpp
curl --fail --location --retry 3 \
  'https://huggingface.co/datasets/HaitongSUN/prosodic-abx/resolve/d607806619aba678030dac10ea086fb19347205a/japanese_pitch_accent/japanese_pitch_accent.parquet' \
  --output benchmark-data/speech-cpp/japanese_pitch_accent.parquet
.venv/bin/python tools/benchmark_quality.py prepare \
  --parquet benchmark-data/speech-cpp/japanese_pitch_accent.parquet \
  --output-dir benchmark-data/speech-cpp/prepared \
  --ffmpeg ffmpeg \
  --seed 20261210
```

準備スクリプトは固定ParquetのSHA-256を検証し、元の選定規則で40件を選ぶ。音声をトリミングせず16 kHz・モノラル・PCM16へ変換する。再推論スクリプトは推論前に各音声のハッシュを元の予測と照合するため、異なる入力を同じ40件として採点しない。今回の変換に使ったFFmpegは`7.1.6-0+deb13u1`である。[データの条件・作者への帰属・CC BY 4.0](../../cohere-transcribe-2-comparison.md#評価データ)も参照。

### 2. 固定した実行環境とモデルを取得する

```sh
curl --fail --location --retry 3 \
  'https://github.com/nyosegawa/speech.cpp/releases/download/v0.15.0/speech-0.15.0-linux-x64-cpu.zip' \
  --output benchmark-data/speech-cpp/speech-0.15.0-linux-x64-cpu.zip
unzip -q benchmark-data/speech-cpp/speech-0.15.0-linux-x64-cpu.zip \
  -d benchmark-data/speech-cpp/runtime
chmod +x benchmark-data/speech-cpp/runtime/speech
curl --fail --location --retry 3 \
  'https://huggingface.co/sakasegawa/cohere-transcribe-2.0-GGUF/resolve/2216e3e003943341daeebb0bdcd82cf9f749c188/cohere-transcribe-2.1B-v2.0-Q8_0.gguf' \
  --output benchmark-data/speech-cpp/cohere-transcribe-2.1B-v2.0-Q8_0.gguf
sha256sum benchmark-data/speech-cpp/speech-0.15.0-linux-x64-cpu.zip \
  benchmark-data/speech-cpp/runtime/speech \
  benchmark-data/speech-cpp/cohere-transcribe-2.1B-v2.0-Q8_0.gguf
```

実行前に3個のSHA-256が「実行対象の固定」の表と一致することを確認する。ZIP内の共有ライブラリも実行ファイルと同じディレクトリに保持する。スクリプトはモデルや実行環境を自動取得しない。

### 3. 1回のCLI実行で40件を処理する

```sh
.venv/bin/python docs/validation/cohere-transcribe-2-speech-cpp-20261210/run_comparison.py \
  --speech-exe benchmark-data/speech-cpp/runtime/speech \
  --model benchmark-data/speech-cpp/cohere-transcribe-2.1B-v2.0-Q8_0.gguf \
  --manifest benchmark-data/speech-cpp/prepared/manifest.json \
  --output-dir benchmark-data/speech-cpp/run
```

スクリプトは固定したCLI設定で40個のWAVをまとめて渡し、元の3構成の保存予測と合わせて採点する。正解本文と正解時刻を推論には渡さない。native tokenの時刻・本文は分割、補間、再整列せず保存する。失敗や欠測も全40件の採点に残す。取得後に元のデータや実行環境を同じハッシュへ書き換える処理はない。

`--existing-run-dir`は、既に完了した実行を同じ作業環境で収集するための任意指定である。元のコマンドと実行ファイル・モデル・manifestのハッシュが一致することを確認するため、公開原本に記録された絶対パスをそのまま別の環境で再利用する用途には使わない。保存済みの結果を見るだけなら前節の再採点コマンドを使う。

このディレクトリには上流ソース、モデル重み、音声を再配布していない。ソースの固定URLは[source-provenance.json](source-provenance.json)、実行時の各ハッシュと記録上のパスは[run.json](run.json)に残している。
