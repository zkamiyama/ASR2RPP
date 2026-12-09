# Cohere Transcribe 2

[モデル一覧](models.md) · [日本語ガイド](../README.ja.md) · [発話内容・時刻の精度比較](cohere-transcribe-2-comparison.md) · [開発手順](development.md)

`cohere-transcribe-2`はCohere Transcribe 2.0の2BモデルをQ8 GGUFで実行します。音声認識はローカルで行い、APIキーは不要です。GUIとCLIの既定モデルは引き続きAnime Whisperです。

## 使い方

ソースから実行する場合はPython依存を更新し、固定されたネイティブ実行環境をビルドしてください。モデルの重みは初回に約2.37 GBを取得します。この値は必要RAM・VRAMを表すものではありません。

```sh
python -m pip install -e '.[dev,workers]'
python tools/build_native.py whisper_cpp:cpu audio_cpp:cpu
python -m asr2rpp.cli models install cohere-transcribe-2
python -m asr2rpp.cli run recording.wav --asr cohere-transcribe-2 --asr-device cpu --asr-language ja --timing native --format rpp,otio,json --output-dir exports
```

GUIではASRの一覧から「Cohere Transcribe 2 · 2B Q8」を選び、言語を`ja`にします。「設定 → 時刻付与」の「自動」または「モデルの時刻」で、モデルが返した時刻を使います。古い配布物へTOMLだけを追加しても、Cohereを組み込んでいない実行環境では動きません。

WindowsのVulkan、macOSのMetal用ビルド手順は[開発ガイド](development.md#native-builds)を参照してください。実行環境をビルドできることと、そのGPUで認識結果・時刻を検証したことは別です。

## 発話内容と時刻

逐語の`verbatim`を既定にしています。フィラーや繰り返しを省きたい場合は、モデルパラメーターの`transcript_mode`を`clean`に変更できます。精度を比較する際は、この設定を記録してください。

```sh
python -m asr2rpp.cli run recording.wav --asr cohere-transcribe-2 --asr-device cpu --asr-language ja --asr-params '{"transcript_mode":"clean"}' --format json
```

日本語・中国語の時刻はトークン片に対応します。日本語の単語に必ず一致するとは限りません。JSONには`granularity: "token"`を記録し、RPP・OTIOでは既存の規則に従って編集用の区間にまとめます。細かい時刻を評価する際は、JSONの`transcript.units`を使ってください。

言語を`auto`にした場合も`token`として保存します。上流の出力に自動検出した言語が含まれないためです。英語など、対応言語を明示した場合は`word`を使います。

上流はCTCと境界推定を組み合わせて10 ms間隔の時刻を計算します。10 msは時刻の刻み幅であり、誤差が10 ms以内という意味ではありません。Cohere公式カードで時刻の評価対象とされている言語は英語・フランス語・オランダ語です。日本語の精度は別の音声と正解時刻で確認する必要があります。

ASR2RPPは本文、時刻、上流の整列診断を一緒に保存します。上流が整列失敗を報告した場合、整列できない語がある場合、本文の文字に対応する時刻が不足する場合、不正な区間や音声長を超える区間がある場合は、時刻付きの書き出しをエラーにします。保存した診断用の`raw.json`とネイティブ出力には全文と失敗理由が残ります。

## VAD・Qwenとの組み合わせ

モデルの時刻を使わず、VADの発話区間を使う場合は`--timing vad`を指定します。これは発話区間の時刻です。単語の境界を作る処理ではありません。

```sh
python -m asr2rpp.cli run recording.wav --asr cohere-transcribe-2 --asr-device cpu --asr-language ja --timing vad --format json
```

Cohereのネイティブ整列が失敗した音声でQwenの時刻を使う場合は、強制アライメントとVAD事前分割を明示します。この経路ではCohereから本文を取得し、Qwenでその本文を整列します。

```sh
python -m asr2rpp.cli run recording.wav --asr cohere-transcribe-2 --asr-device cpu --align qwen-forced-aligner --align-device cpu --asr-language ja --timing alignment --vad-before-alignment --format json
```

通常の`--timing auto --align qwen-forced-aligner`はまずCohereのネイティブ時刻を取得します。ネイティブ整列の失敗を避ける目的では、上記の明示設定を使ってください。Qwenは本文の誤認識を訂正しません。

## 依存とモデルの固定

| 対象 | 固定値 |
|---|---|
| audio.cpp | v0.9.8 / `423d43fc58b0ba993bbf23348b1bf2176c6f9c26` |
| whisper.cpp | v1.9.6 / `96ec4d9823e9d0211944172da35f9f29134af990` |
| モデル | `audio-cpp/audio.cpp-gguf` / `Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf` |
| モデルrevision | `445cb2157d72040b54cff1809424bd072fa9707b` |
| モデルSHA-256 | `a06f3d11426cc7bc380d056bb97f6e66dc6d34a0a0bbbca5b0426612ca5c03c4` |

Python依存はPySide6 6.11.3、sherpa-onnx 2.0.4、safetensors 0.8以降、NumPy 2.3以降へ更新しています。任意のfaster-whisper環境ではCTranslate2 4.9.2を使います。OpenTimelineIO 0.18.1、faster-whisper 1.2.1、PyInstaller 6.22.3は確認時点の最新バージョンを継続しています。

Qt 6.12の公式サポート対象はmacOS 14.4以降です。ASR2RPPのmacOS 14.0対応を保つため、Qt 6.11系の6.11.3を選んでいます。NumPyの条件は`>=2.3,<3`とし、Python 3.11でもPython要件を満たす版を選べる範囲を残しました。今回のPython 3.12環境ではNumPy 2.5.5で検証しています。

## 実行確認

Linux CPUでCohereの実モデルを動かし、日本語音声からRPP・OpenTimelineIO・JSONの3形式を書き出しました。JSONの時刻が音声の範囲内にあること、OpenTimelineIOを読み戻せること、RPPのヘッダーと参照音声のパスを確認しています。依存更新後のPythonテストは711件、ネイティブPCMテストは1件が通過しました。

同じ環境で、公開の日本語40音声をAnime Whisper、Anime Whisper＋Qwen Forced Aligner、Cohere Transcribe 2へ入力しています。本文の誤りと時刻の誤差、出力失敗の扱い、モデル・音声の識別情報は[比較レポート](cohere-transcribe-2-comparison.md)を参照してください。Cohere自身のGPU推論は今回の実音声検証に含みません。

## 出典

- [Cohere公式モデルカード](https://huggingface.co/CohereLabs/cohere-transcribe-2.0): 対応言語、逐語モード、時刻の分解能と評価の制限。
- [audio.cpp v0.9.8のモデル文書](https://github.com/0xShug0/audio.cpp/blob/v0.9.8/docs/models/cohere_asr2.md): GGUF、ローカル推論、トークン片の時刻と整列診断。
- [Qt 6.11の対応プラットフォーム](https://doc.qt.io/qt-6.11/supported-platforms.html)、[Qt 6.12の対応プラットフォーム](https://doc.qt.io/qt-6.12/supported-platforms.html)。
- [NumPyのPyPIメタデータ](https://pypi.org/pypi/numpy/json)、[sherpa-onnx v2.0.4](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4)。
- [NumPy 2.4.0の対応Python](https://numpy.org/doc/2.4/release/2.4.0-notes.html): Python 3.11対応を含む版の例。
