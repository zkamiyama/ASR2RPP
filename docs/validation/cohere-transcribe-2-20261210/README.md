# 日本語40音声の比較データ

2026年12月10日（JST）に実行した、Anime Whisper、Anime Whisper＋Qwen Forced Aligner、Cohere Transcribe 2の比較記録です。[比較レポート](../../cohere-transcribe-2-comparison.md)に結果と評価条件をまとめています。

## 保存したファイル

| ファイル | 内容 |
|---|---|
| [manifest.json](manifest.json) | 固定した40音声のID、正解本文、対象語境界、入力音声のハッシュ。推論時のmanifestと同一 |
| [anime-vad.predictions.json](anime-vad.predictions.json) | Anime Whisper＋標準VADの全40件 |
| [anime-qwen.predictions.json](anime-qwen.predictions.json) | Anime Whisper＋Qwenの全40件 |
| [cohere.predictions.json](cohere.predictions.json) | Cohereの全40件。書き出し失敗8件と、回収できたASR本文も保持 |
| [scores.json](scores.json) | 全レコードの採点、集計、共通集合、話者単位ブートストラップ区間 |
| [native-alignment-failures.json](native-alignment-failures.json) | Cohereの8失敗例の本文、native時刻、欠落文字、元ファイルのハッシュ |
| [environment.json](environment.json) | 実測したCPU・Python・依存版、ローカルテストの範囲 |
| [cohere-format-smoke.json](cohere-format-smoke.json) | 実モデルでのRPP・OTIO・JSON書き出し確認 |
| [ci.json](ci.json) | Windows・macOS・LinuxのCI結果、GPU確認範囲、配布用artifactのID |
| [verification.json](verification.json) | 公開用の予測と原本の採点同値性、ソースハッシュの照合 |
| [index.json](index.json) | 元ファイル・同梱ファイルのハッシュ、帰属、公開用の整理方法 |

音声、モデル重み、実行バイナリ、各クリップの元の書き出しファイルは同梱していません。音声の取得・変換・モデル推論をやり直す手順は[比較レポートの再現手順](../../cohere-transcribe-2-comparison.md#再現手順)を参照してください。

## 保存済みの予測を採点し直す

リポジトリのルートで実行します。Python 3.12での例です。この採点には音声やモデルの取得は不要です。

```sh
evidence_dir=docs/validation/cohere-transcribe-2-20261210
python tools/score_asr_quality.py \
  "$evidence_dir/manifest.json" \
  "$evidence_dir/anime-vad.predictions.json" \
  "$evidence_dir/anime-qwen.predictions.json" \
  "$evidence_dir/cohere.predictions.json" \
  --output /tmp/asr2rpp-rescored.json \
  --bootstrap-samples 1000 \
  --seed 20261210
```

比較するのは本文誤り数、時刻誤差、取得率、成功率、共通ID、ブートストラップ区間です。採点CLIが追加する入力ファイルの表示パスは、実行した場所に応じて変わります。採点実装のcommit、ファイルのハッシュ、Unicodeデータベースの版は`verification.json`に記録しています。

## 公開用の予測に加えた整理

原本の各レコードに繰り返し入っていた実効設定を、`metadata.pipeline_provenance`へまとめました。各レコードの`provenance_ref`で参照できます。VADの余白や閾値など、簡略な上位configだけでは表せない設定も保持しています。

本文、ASR本文、失敗状態、警告、全unitの本文・粒度・時刻は保持しています。時刻の丸め、補間、並べ替えは行っていません。`final_text`が`text`と全件で同じ場合だけ重複する別名を省略し、`metadata.publication`に記録しました。

作業環境の絶対パスは`${REPO}`、`${BENCHMARK_ROOT}`、`${WORKSPACE}`へ置き換えました。`original_artifact_relpath`は原本の所在を識別するための値で、同梱ファイルへのリンクではありません。元のartifactのSHAは残していますが、同梱していない原本のバイト列をこのフォルダだけから再検査することはできません。

推論開始時の`git_commit`は変更していません。3構成それぞれの記録済み55ソースファイルとモデル定義を照合し、一致する実装commitを`hash_verified_implementation_commit`に別途記録しました。

公開用JSONを読み直して採点し、原本の予測からの全数値・全レコード・共通集合・ブートストラップ区間と一致することを確認しています。照合では環境metadataとartifactの表示先を除外し、`asr_text_source`のパス表記だけを双方でそろえました。比較対象と除外項目は`verification.json`で確認できます。

## 確認した実行範囲

精度比較とCohereの3形式書き出しはLinux CPUで行いました。CIの4ジョブは成功し、WindowsのCPU/Vulkan、macOSのCPU/Metalをビルドして配布アプリを作成しています。

macOSのMetal実推論確認はWhisperを対象とし、QwenはrunnerのGPU機能不足で省略されました。Cohereの実モデルを使ったVulkan・Metal推論は今回の検証に含めていません。CI成功を全モデル・全GPUの推論確認とは扱わず、`ci.json`に具体的な範囲を残しています。

## データの帰属

選択した注釈は、Haitong Sun、Stephen McIntosh、Kwanghee Choi、Eunjung Yeo、Daisuke Saito、Nobuaki Minematsuによる[Prosodic ABX](https://huggingface.co/datasets/HaitongSUN/prosodic-abx)（2026、[論文](https://arxiv.org/abs/2604.02102)）に由来します。原データのライセンスは[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)です。

今回の変更は固定した40音声の選択と、推論用の16 kHz・モノラル・PCM16への変換です。変換では無音の切り詰めや時間伸縮を行っていません。正解本文・対象語時刻は原データの値を保持し、採点用の正規化文字列を別に保存しています。
