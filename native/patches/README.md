# Cohere Transcribe 2のローカルパッチ

speech.cpp v0.15.0の`Words::split`は日本語・中国語のbyte tokenを1個ずつ復号するため、一部の漢字をCTCラベル化の前に失います。[speech-cpp-cohere-byte-fallback.patch](speech-cpp-cohere-byte-fallback.patch)は連続する`<0xHH>`をまとめて復号し、Unicodeの文字ごとに時刻付けの対象を作ります。バイト列を構成した元のtokenの位置から原文のoffsetを保持します。

変更対象は`src/families/cohere-transcribe/words.cpp`と`words.h`です。音響head、CTCのフレーム数の処理、境界推定、結果の表示を組み立てるrecognizerは変更しません。通常のtoken、空白で分割する言語、正規化の扱いを保つ範囲の修正です。

## 異常ループからの復旧

[speech-cpp-cohere-temperature-fallback.patch](speech-cpp-cohere-temperature-fallback.patch)は、Cohereのデコーダーに反復検出と温度・乱数シードによる上限付きの再試行を追加します。C APIのオプションに temperature_fallback を追加し、Cohereだけがこのオプションを受け付けます。ASR2RPPのモデルTOMLからON/OFFを指定します。ネイティブの既定値はOFFです。

温度0の通常認識に続けて、0.2を1回、0.4を2回、0.6を3回、0.8を2回、1.0を1回まで試します。全試行が失敗した場合に限り、greedy結果の反復末尾を1周期に縮約し、CTC整列が成立する候補を repetition_truncated として返します。発話が欠落している可能性を警告し、整列できない結果は失敗のまま返します。既存のAPI列挙値は変えず、新しい値を末尾に追加しています。

## 固定値と上流の状況

基点はspeech.cpp v0.15.0、commit `13bb86b506776965308efc64808303d2fdc37cb7`です。パッチのパスとSHA-256は[versions.json](../versions.json)で固定しています。本文には変わり得るパッチハッシュを重複して記載しません。

公式側の[Transformers PR #51946](https://github.com/huggingface/transformers/pull/51946)は同じ原因を修正するPRですが、2026-12-10 JSTの確認時点で未マージです。speech.cppには[issue #266](https://github.com/nyosegawa/speech.cpp/issues/266)があります。このパッチはASR2RPPで管理する変更であり、speech.cppの公式リリースに取り込まれた修正として扱いません。[原因・上流履歴・検証範囲](../../docs/cohere-transcribe-2-upstream-fix.md)

## ビルド時の扱い

[build_native.py](../../tools/build_native.py)はパッチのSHA-256を検証し、private Git indexで期待する差分を計算します。speech.cppのソースが未変更ならパッチを適用し、既に同じ差分だけがある場合は再適用しません。staged変更、宣言したパッチ以外のtracked変更、Gitが無視しないuntrackedファイルがある場合は停止します。

実行環境の配布物にはパッチ自体も`patches/`以下へコピーします。`build-manifest.json`は上流commit、パッチのパスとSHA-256、`upstream_modified`、`upstream_diff_sha256`、実行ファイルなどのハッシュを記録します。検証済みキャッシュの再利用にも同じパッチと各ファイルのハッシュが必要です。[ビルドとキャッシュの条件](../../docs/development.md#native-builds)

## 更新と除去

上流の修正を採用するときは、固定した75本文のnative text-checkと、同じ40音声の実行・採点で既存結果との差を確認します。文字が残ることと正解時刻との誤差を分け、原文offset、通常token、正規化、反復ラベル、失敗診断も確認してください。[検証用データと再現手順](../../docs/validation/cohere-transcribe-2-speech-provider-20261210/)

その結果に基づいて`versions.json`の上流commitとパッチSHA-256を更新するか、不要になったパッチを`patches`の宣言から外します。新しい作業ディレクトリでビルドし、関連テストと配布CIを確認します。Linux CPUでの例は次のとおりです。

```sh
ASR2RPP_NATIVE_WORK=/tmp/asr2rpp-native-clean python tools/build_native.py speech_cpp:cpu
```

この作業ディレクトリには既存の変更がない場所を選んでください。Windows・macOSのビルド対象と配布手順は[開発ガイド](../../docs/development.md#native-builds)を参照します。
