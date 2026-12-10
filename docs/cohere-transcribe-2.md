# Cohere Transcribe 2

[モデル一覧](models.md) · [日本語ガイド](../README.ja.md) · [発話内容・時刻の精度比較](cohere-transcribe-2-comparison.md) · [上流の修正状況](cohere-transcribe-2-upstream-fix.md) · [開発手順](development.md)

`cohere-transcribe-2`はspeech.cpp v0.15.0にUTF-8のbyte fallback前処理を修正するパッチを加え、Cohere Transcribe 2.0の2BモデルをQ8 GGUFで実行します。Cohereのモデル選択肢はこの1項目です。音声認識はローカルで行い、APIキーは不要です。GUIとCLIの初期モデルはCohere Transcribe 2です。保存済みのGUI設定は維持します。

上流の未修正v0.15.0は日本語の時刻付き本文に文字を残しますが、byte fallbackで分割された文字は隣のtokenの時刻を共有します。本リポジトリのパッチはバイト列を復号してからCTCラベル化へ渡す修正です。文字を時刻付けの対象に戻すことと、正確な開始・終了時刻を得ることは分けて評価します。[原因診断と同じ40音声での比較](cohere-transcribe-2-timestamp-diagnosis.md)

## 使い方

ソースから実行する場合はPython依存を更新し、固定されたネイティブ実行環境をビルドしてください。speech.cpp用のモデル重みは初回に約2.29 GBを取得します。この値は必要RAM・VRAMを表すものではありません。

```sh
python -m pip install -e '.[dev,workers]'
python tools/build_native.py whisper_cpp:cpu audio_cpp:cpu speech_cpp:cpu
python -m asr2rpp.cli models install cohere-transcribe-2
python -m asr2rpp.cli run recording.wav --asr cohere-transcribe-2 --asr-device cpu --asr-language ja --timing native --format rpp,otio,json --output-dir exports
```

GUIではASRの一覧から「Cohere Transcribe 2 · 2B Q8」を選び、言語を`ja`にします。「設定 → 時刻付与」の「自動」または「モデルの時刻」で、モデルが返した時刻を使います。古い配布物へTOMLだけを追加しても、speech.cppのproviderと実行環境を備えていないアプリでは動きません。

WindowsのVulkan、macOSのMetal用ビルド手順は[開発ガイド](development.md#native-builds)を参照してください。実行環境をビルドできることと、そのGPUで認識結果・時刻を検証したことは別です。

## 発話内容と時刻

逐語の`verbatim`を既定にしています。フィラーや繰り返しを省きたい場合は、モデルパラメーターの`transcript_mode`を`clean`に変更できます。speech.cpp経路では文字起こしモードに加えて異常ループからの自動復旧を設定できます。旧audio.cppの`num_beams`や`max_tokens`などは受け付けません。言語・時刻の付け方・スレッド数はアプリの設定で選びます。精度を比較する際は、これらの設定を記録してください。

```sh
python -m asr2rpp.cli run recording.wav --asr cohere-transcribe-2 --asr-device cpu --asr-language ja --asr-params '{"transcript_mode":"clean"}' --format json
```

日本語・中国語の時刻はトークン片に対応します。日本語の単語に必ず一致するとは限りません。未修正リリースの実測では「箸が」に「が」の時刻が使われ、「箸」の正解区間より後に始まりました。JSONには`granularity: "token"`を記録し、RPP・OTIOでは既存の規則に従って編集用の区間にまとめます。細かい時刻を評価する際は、JSONの`transcript.units`を使ってください。[未修正リリースの実測例](cohere-transcribe-2-timestamp-diagnosis.md#実音声での再評価)

speech.cpp経路では言語を明示した場合も`auto`の場合も`token`として保存します。返された表示tokenを保ち、その中の文字へ時刻を補間する処理は行いません。

上流はCTCと境界推定を組み合わせて10 ms間隔の時刻を計算します。10 msは時刻の刻み幅であり、誤差が10 ms以内という意味ではありません。Cohere公式カードで時刻の評価対象とされている言語は英語・フランス語・オランダ語です。日本語の精度は別の音声と正解時刻で確認する必要があります。

ASR2RPPは本文、時刻、上流の出力を一緒に保存します。認識が未完了の場合（警告付き反復縮約を除く）、要求した時刻を取得できない場合、tokenを連結した本文が全文を覆わない場合、不正な区間や音声長を超える区間がある場合は、時刻付きの書き出しをエラーにします。保存した診断用の`raw.json`とネイティブ出力には全文と失敗理由が残ります。全文を覆う検査に通ることは、各文字の時刻が正しいことの保証にはなりません。

## 異常ループからの復旧

モデルTOMLの temperature_fallback は既定でONです。各音声区間はgreedy decodingから始めます。同じtokenが16回連続するか、2〜8 tokenの列が8周期連続すると、その試行を打ち切ります。生成上限や要求した時刻付与に失敗した場合にも再試行します。正常な区間は再推論しません。

| Temperature | 試行回数 |
|---|---:|
| 0.0（greedy） | 1 |
| 0.2 | 1 |
| 0.4 | 2 |
| 0.6 | 3 |
| 0.8 | 2 |
| 1.0 | 1 |

再試行は最大9回です。固定の乱数系列を使い、元の音響エンコーダー出力を再利用します。異常反復がなく正常終了し、CTCで時刻付けできる最初の再試行結果を採用します。CTC整列の成立は認識精度の保証ではありません。

全試行に失敗した場合、最初のgreedy認識で検出した反復の末尾を1周期に縮約し、CTC整列を試みます。整列できた場合に限り、stop が "repetition_truncated" の結果と発話欠落の警告を出力します。反復が検出されなかった生成上限到達や、切り詰めても整列できない場合は失敗として扱います。時刻の補間は行いません。ログには該当区間と試行の結果を保存します。検出条件は経験則であり、本来の反復を誤検出する可能性もあります。

比較するときはGUIのモデルパラメーターで「異常ループからの自動復旧」をOFFにするか、CLIの --asr-params に '{"temperature_fallback":false}' を指定してください。OFFでは従来のgreedy認識を行い、生成上限で停止した結果を復旧扱いにしません。この設定は対応するspeech.cpp実行環境が必要です。他のモデルのデコード設定は変更しません。

## VAD・Qwenとの組み合わせ

モデルの時刻を使わず、VADの発話区間を使う場合は`--timing vad`を指定します。これは発話区間の時刻です。単語の境界を作る処理ではありません。

```sh
python -m asr2rpp.cli run recording.wav --asr cohere-transcribe-2 --asr-device cpu --asr-language ja --timing vad --format json
```

Cohereの時刻に依存せずQwenで整列する場合は、強制アライメントとVAD事前分割を明示します。この経路ではVADで分けた音声からCohereの本文を取得し、Qwenでその本文を整列します。GUIではQwen Forced Alignerを選び、「設定 → 時刻付与 → 強制アライメント」と「アライメント前にVAD分割する」を有効にしてください。

```sh
python -m asr2rpp.cli run recording.wav --asr cohere-transcribe-2 --asr-device cpu --align qwen-forced-aligner --align-device cpu --asr-language ja --timing alignment --vad-before-alignment --format json
```

通常の`--timing auto --align qwen-forced-aligner`はまずCohereのネイティブ時刻を取得します。未修正のv0.15.0では上の「箸」のように文頭の音声がその区間から外れる実例がありました。Cohereの区間に依存せずQwenへ音声を渡したい場合に、上記のVAD事前分割を使ってください。すべてのQwen実行で必須の設定ではありません。Qwenは本文の誤認識を訂正しません。

## 依存とモデルの固定

| 対象 | 固定値 |
|---|---|
| speech.cppの基点 | v0.15.0 / `13bb86b506776965308efc64808303d2fdc37cb7`。本リポジトリのUTF-8前処理・異常ループ復旧パッチを適用 |
| audio.cpp（Qwenなど） | v0.9.8 / `423d43fc58b0ba993bbf23348b1bf2176c6f9c26` |
| whisper.cpp | v1.9.6 / `96ec4d9823e9d0211944172da35f9f29134af990` |
| speech.cpp用モデル | `sakasegawa/cohere-transcribe-2.0-GGUF` / `cohere-transcribe-2.1B-v2.0-Q8_0.gguf` |
| モデルrevision | `2216e3e003943341daeebb0bdcd82cf9f749c188` |
| モデルSHA-256 | `1c4cd29d85424305b0f9b0b16b730a153e36fd0dd80f1e66a0f2f120c31caf7a` |

以前のaudio.cpp用重みとはGGUFの構造が異なります。旧モデルのファイルをそのままspeech.cppへ渡すことはできません。以前のrevision・SHA-256は[初回比較のモデル記録](validation/cohere-transcribe-2-20261210/cohere.predictions.json)に残しています。

Python依存はPySide6 6.11.3、sherpa-onnx 2.0.4、safetensors 0.8以降、NumPy 2.3以降へ更新しています。任意のfaster-whisper環境ではCTranslate2 4.9.2を使います。OpenTimelineIO 0.18.1、faster-whisper 1.2.1、PyInstaller 6.22.3は確認時点の最新バージョンを継続しています。

Qt 6.12の公式サポート対象はmacOS 14.4以降です。ASR2RPPのmacOS 14.0対応を保つため、Qt 6.11系の6.11.3を選んでいます。NumPyの条件は`>=2.3,<3`とし、Python 3.11でもPython要件を満たす版を選べる範囲を残しました。今回のPython 3.12環境ではNumPy 2.5.5で検証しています。

## 実行確認

v0.5.0のUTF-8前処理パッチを適用したspeech.cppで、同じ日本語40音声をASR2RPPから実行し、RPP・OTIO・JSONを各40件生成しました。以前に欠けた8文字・11出現はすべて独立した1文字のnative区間を得ています。対象語の両境界を取得できた件数は未修正時の18/40から24/40へ増え、両端の誤差が100 ms以内の件数は15/40から21/40になりました。ASR本文は全件同じで、正規化CERは7.85%です。[修正後の結果・制限・再現手順](validation/cohere-transcribe-2-speech-provider-20261210/README.md)

同じ修正済み実行環境で、VADとVAD後のQwenを各2音声で動かし、3形式すべての書き出しを確認しました。これは接続の確認であり、この2音声だけで精度の順位は決めません。Cohere自身のGPU推論とREAPERでの再生は今回の検証に含みません。[任意の時刻経路の記録](validation/cohere-transcribe-2-speech-provider-20261210/optional-smoke.json)

### 以前の構成の検証履歴

以前のaudio.cpp経路ではLinux CPUでCohereの実モデルを動かし、日本語音声からRPP・OpenTimelineIO・JSONの3形式を書き出しました。JSONの時刻が音声の範囲内にあること、OpenTimelineIOを読み戻せること、RPPのヘッダーと参照音声のパスを確認しています。当時の依存更新後のPythonテストは711件、ネイティブPCMテストは1件が通過しました。

同じ環境で、公開の日本語40音声をAnime Whisper、Anime Whisper＋Qwen Forced Aligner、audio.cppのCohere Transcribe 2へ入力しています。本文の誤りと時刻の誤差、出力失敗の扱い、モデル・音声の識別情報は[比較レポート](cohere-transcribe-2-comparison.md)を参照してください。その測定値は今回のprovider変更後の値へ置き換えていません。

speech.cppの公式Linux CPU CLIでも同じ40音声を測定し、ASR本文はaudio.cppと全件一致しました。時刻付きtokenの文字保持は40/40件でしたが、対象語の独立した境界を得た件数は18/40で変わりません。[追加比較と検証範囲](cohere-transcribe-2-timestamp-diagnosis.md#実音声での再評価)を参照してください。このCLI比較はASR2RPPの書き出しの検証とは別です。Cohere自身のGPU推論は今回の実音声検証に含みません。

未修正のspeech.cppを正式providerとして接続したASR2RPPでも、同じ40音声からRPP・OTIO・JSONを各40件書き出しました。OTIOの読み戻し、JSONの形式、native本文とtokenの値の保持を全件で確認しています。これは接続と書き出しの確認であり、UTF-8修正後の時刻精度の検証ではありません。[未修正providerの確認記録](validation/cohere-transcribe-2-speech-provider-20261210/native40-exports.json)

## 出典

- [Cohere公式モデルカード](https://huggingface.co/CohereLabs/cohere-transcribe-2.0): 対応言語、逐語モード、時刻の分解能と評価の制限。
- [speech.cpp v0.15.0のモデル文書](https://github.com/nyosegawa/speech.cpp/blob/13bb86b506776965308efc64808303d2fdc37cb7/docs/models/cohere-transcribe.md): 時刻付きtokenの表示とbyte fallback文字の制限。
- [audio.cpp v0.9.8のモデル文書](https://github.com/0xShug0/audio.cpp/blob/v0.9.8/docs/models/cohere_asr2.md): GGUF、ローカル推論、トークン片の時刻と整列診断。
- [Qt 6.11の対応プラットフォーム](https://doc.qt.io/qt-6.11/supported-platforms.html)、[Qt 6.12の対応プラットフォーム](https://doc.qt.io/qt-6.12/supported-platforms.html)。
- [NumPyのPyPIメタデータ](https://pypi.org/pypi/numpy/json)、[sherpa-onnx v2.0.4](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4)。
- [NumPy 2.4.0の対応Python](https://numpy.org/doc/2.4/release/2.4.0-notes.html): Python 3.11対応を含む版の例。
