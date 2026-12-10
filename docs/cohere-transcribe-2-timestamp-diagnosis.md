# Cohere Transcribe 2の時刻付き本文から漢字が脱落する原因

2026-12-10 JST。[40件の比較](cohere-transcribe-2-comparison.md)でCohereの時刻付き書き出しが8件停止した原因を追加調査した。**audio.cpp v0.9.8の時刻付け前処理は、UTF-8のバイトトークンに分かれた漢字を1文字へ戻す前に個別に復号し、時刻の対象から落としていた。** 調べた公式Transformers v5.27.0と同日取得のmainにも同じ処理がある。

保存済みの40件のASR本文に公式の文字列前処理を適用すると、文字が欠ける8件のIDが元の書き出し失敗と完全に一致した。バイトを1文字が完成するまでまとめる診断処理では、40件すべての本文の文字が時刻付けの対象に残った。**これは文字列の保持を確かめた結果であり、実音声の時刻生成・書き出しの成功40/40や、時刻精度の改善を示すものではない。** [全40件の結果](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/all40-text-coverage.json)

元のASR精度、時刻精度、書き出し成功率の測定値は変更しない。8/40の停止は当時の実装で生じた結果として残す。今回特定した前処理の問題を含むため、この停止率だけでCohereモデル自体の時刻付け能力の限界を判断することはできない。

その後、ASR2RPPの`cohere-transcribe-2`をspeech.cpp経路へ切り替え、UTF-8のbyte fallback前処理を修正した。同じ40音声の実行ではRPP・OTIO・JSONを各40件書き出し、以前に欠けた8文字・11出現すべてに独立したnative区間が付いた。[修正後の実音声検証](#修正後のspeechcppでの実音声検証)を追加し、旧構成の測定値は履歴として残す。Cohereのモデル選択肢は1項目で、現在の使い方は[Cohereの設定](cohere-transcribe-2.md)、既存PRの状況は[上流の修正状況](cohere-transcribe-2-upstream-fix.md)で説明する。

## 調査対象と検証範囲

| 対象 | 固定したバージョン・コミット | 確認した範囲 |
|---|---|---|
| ASR2RPPの保存済み比較結果 | `d64ad31dd162938e3541f9a15ed785ea76db9fcd` | 40件のASR本文、32件の完了出力、8件のnative診断 |
| audio.cpp | v0.9.8、`423d43fc58b0ba993bbf23348b1bf2176c6f9c26` | 時刻付け前処理のコードと、未変更のnative tokenizerを使った局所実行 |
| Transformers | v5.27.0およびmain `c354f11433419623ffe961c10ff62c0293430883` | 両版のprocessorファイルがバイト単位で同一であること、公式の文字列処理2メソッド |
| CohereLabs/cohere-transcribe-2.0 | revision `48365bd792a8542f8a833ee468c261106a9dc80d` | 主tokenizerと時刻用tokenizerのJSON |
| Rust tokenizerのPythonライブラリ | `tokenizers==0.23.1` | 上記JSONによる文字列の分割・復号・CTCラベル化 |

取得URL、SHA-256、原本のハッシュは[provenance.json](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/provenance.json)に記録した。上流のソース本文、tokenizerの大きなJSON、モデル重み、音声はこの診断資料へ転載していない。

公式側の局所実行では固定したprocessorから`_split_words`と`_map_to_ctc_labels`をASTで変更せず取り出した。4個のadapterメソッドを通じて実際のRust tokenizerを呼ぶ。通常の`AutoProcessor`のロード、torch、音響モデル、音響logitsを使う処理は実行していない。native側の局所実行も未変更のtokenizerとラベル用の文字整形処理を確認した範囲であり、`AlignmentProcessor`全体の実行ではない。

## 文字が消える箇所

「箸」は主tokenizerで`<0xE7>`、`<0xAE>`、`<0xB8>`という3個のbyte tokenに分かれる。このバイト列をまとめて復号すると「箸」になるが、1個ずつ復号すると、それぞれ不完全なUTF-8として置換文字`�`（U+FFFD）になる。[文字ごとの実行結果](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/official-character-probe.json)

| 処理 | 今回確認した動作 |
|---|---|
| ASR本文の復号 | バイト列をまとめて復号できるため、「箸」が全文に残る |
| 時刻用の分割 | byte tokenを個別に復号し、「箸」が3個の置換文字になる |
| 時刻用の文字整形とラベル化 | 置換文字が除かれ、対応するCTCラベルが空になる |
| audio.cppの時刻結果の組立 | ラベルが空の要素を飛ばし、「箸」の時刻が結果に含まれなくなる |

audio.cppでは[alignment.cppの分割・ラベル生成](https://github.com/0xShug0/audio.cpp/blob/423d43fc58b0ba993bbf23348b1bf2176c6f9c26/src/models/cohere_asr2/alignment.cpp#L152-L200)と[空ラベルのスキップ](https://github.com/0xShug0/audio.cpp/blob/423d43fc58b0ba993bbf23348b1bf2176c6f9c26/src/models/cohere_asr2/alignment.cpp#L306-L321)が該当する。全文の復号と時刻付けは[session.cpp](https://github.com/0xShug0/audio.cpp/blob/423d43fc58b0ba993bbf23348b1bf2176c6f9c26/src/models/cohere_asr2/session.cpp#L134-L166)で別に行われるため、全文が残ることと時刻付き本文が欠けることが同時に起きる。[native tokenizerの局所実行結果](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/native-tokenizer-probe.json)でも同じ欠落を確認した。

公式Transformersの[processor](https://github.com/huggingface/transformers/blob/c354f11433419623ffe961c10ff62c0293430883/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L761-L785)は、空白で分割しない言語の分岐でtokenを1個ずつ文字列へ戻してからCTCラベルを作る。この手順で今回の8文字すべてのラベルが空になった。[v5.27.0の同じファイル](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py)のSHA-256も、確認したmainのファイルと一致した。

## 40件の保存結果との対応

欠落した漢字は8種類・11出現だった。この8文字は40件のASR本文に合計11回現れ、時刻付き本文には1回も残らなかった。今回の40件の範囲では、同じ漢字に時刻が付いた成功例はない。「箸」「慣」「飴」は各2回、残る5文字は各1回であり、これだけで別の文や音声でも常に同じ結果になると断定はしない。[文字の集計と全40件の本文](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/character-audit.json)

| ID | ASR本文から時刻付き本文へ移る際に欠けた文字 |
|---|---|
| `JP_S004_52` | 箸 |
| `JP_S006_08` | 箸 |
| `JP_S007_10` | 牡、蠣 |
| `JP_S007_49` | 飴 |
| `JP_S008_18` | 鮭 |
| `JP_S009_91` | 履、慣 |
| `JP_S009_92` | 吐、慣 |
| `JP_S010_49` | 飴 |

この8文字には両tokenizerの語彙に単独の文字キーがないが、byte fallbackで表せる。UTF-8の1文字を完成させてから時刻用tokenizerへ渡すと、8文字すべてに空でないCTCラベルができた。「漢字が難しいかどうか」は測定していない。今回コードと実行で確認した条件は、文字がbyte tokenに分かれ、そのバイトを個別に復号することだった。[8文字と対照の「橋」「酒」の結果](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/official-character-probe.json)

認識内容の正誤と、認識後に文字の時刻が失われる問題は分けて扱う。たとえば`JP_S007_10`は正解の「下記」をASRが「牡蠣」と認識したあと、「牡蠣」の時刻を失った。`JP_S009_92`の「吐」も正解の「掃」と既に異なる。`JP_S010_49`は文頭の「この」を「尾の」と認識しているが、時刻が欠けた「飴」自体は正解と一致する。文字を時刻付けの対象へ戻しても、これらのASR誤りは修正されない。

全文の文字保持はNFKC、casefold、Unicodeの空白と句読点（カテゴリP）の除去後に比較した。公式前処理で文字が残るのは32/40件で、残らない8件のIDは元の書き出し失敗と完全に一致した。UTF-8の文字を完成させる診断処理では40/40件の文字が残った。公式前処理が残した文字列も、32件の完了出力と8件の保存済みnative出力の文字列に全40件で一致した。[全40件の結果](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/all40-text-coverage.json)、[照合結果](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/verification.json)

## 初期診断での修正候補と検証範囲

修正候補は連続するbyte tokenをUTF-8の1文字が完成するまでまとめ、完成した文字をCTCラベル化へ渡す方法である。診断用スクリプトではbyte token以外の分割は保ち、不完全なバイト列を検出した場合は停止する。

この診断用スクリプトで確認したのはCTCへ渡す文字列とラベルの回復までであり、音声へのCTC割当や開始・終了時刻は評価していない。その後の製品用パッチと実音声の再評価は[後の節](#修正後のspeechcppでの実音声検証)に分けて記録する。文字が時刻付きtokenの表示に残るだけでは、その文字に適切な時刻が付いたとは判断しない。

## 後続の実装比較と採用判断

### speech.cppのソースで確認したこと

speech.cpp v0.15.0（`13bb86b506776965308efc64808303d2fdc37cb7`）にも、byte tokenの個別復号からラベルが空になる処理が残っている。[Wordsの分割](https://github.com/nyosegawa/speech.cpp/blob/13bb86b506776965308efc64808303d2fdc37cb7/src/families/cohere-transcribe/words.cpp#L84-L98)、[byte tokenの復号](https://github.com/nyosegawa/speech.cpp/blob/13bb86b506776965308efc64808303d2fdc37cb7/src/families/cohere-transcribe/tokenizer.cpp#L333-L346)、[空ラベルの扱い](https://github.com/nyosegawa/speech.cpp/blob/13bb86b506776965308efc64808303d2fdc37cb7/src/families/cohere-transcribe/alignment.cpp#L189-L224)を確認した。調査時のmain `2ed21e9e53bf9fe734aecc1266b137e68783e7e4`との差分はインストール・更新処理の2ファイルで、Cohereの処理は同一だった。

speech.cppは[表示tokenを組み立てる処理](https://github.com/nyosegawa/speech.cpp/blob/13bb86b506776965308efc64808303d2fdc37cb7/src/families/cohere-transcribe/recognizer.cpp#L131-L150)で、時刻を持たない文字を原文から隣の時刻付きtokenへ加える。全文の文字は表示に残るが、付け足した文字を含む開始・終了時刻を再推定する処理ではない。上流の[モデル説明](https://github.com/nyosegawa/speech.cpp/blob/13bb86b506776965308efc64808303d2fdc37cb7/docs/models/cohere-transcribe.md#L29-L32)にもbyteで表す文字に独自の時刻がないことが記載されている。

### 実音声での再評価

前節の文字列検証とは別に、speech.cpp v0.15.0の公式Linux CPU配布物と、同リリースのcatalogが指定するCohere 2B Q8モデルで同じ40音声を再推論した。入力の各標本のメタデータと音声SHA-256は元の比較とすべて一致する。CPU・8スレッド・`ja`・`verbatim`・時刻出力ありで、40個のWAVを1回のCLI実行に渡した。[実行記録](validation/cohere-transcribe-2-speech-cpp-20261210/run.json)、[モデルと配布物の識別情報](validation/cohere-transcribe-2-speech-cpp-20261210/README.md#実行対象の固定)

speech.cppの全文ASR文字列は以前のaudio.cppの出力と40件すべて完全に一致した。native tokenを連結した本文も全40件で全文を覆った。ただし、この実験で実行したのはspeech.cppのCLIと採点用の変換処理であり、ASR2RPPの時刻付き書き出しは実行していない。以下の「本文を覆う40/40」をアプリの書き出し成功率として扱わない。[予測本文と時刻](validation/cohere-transcribe-2-speech-cpp-20261210/predictions.json)

| 指標 | 以前のaudio.cpp経路 | speech.cppのnative出力 |
|---|---:|---:|
| 正規化ASR CER | 26/331＝7.85% | 26/331＝7.85% |
| 対象語の両境界を取得 | 18/40 | 18/40 |
| 対象語の開始MAE（同じ18件） | 34.41 ms | 34.41 ms |
| 対象語の終了MAE（同じ18件） | 49.47 ms | 49.47 ms |
| 対象語の両境界が100 ms以内 | 15/40 | 15/40 |
| 最初の出力開始MAE（共通16件） | 26.67 ms | 26.67 ms |

対象語の両境界を取得した18件はIDも個別の開始・終了時刻も一致した。共通16件の最初の出力開始時刻も一致した。最初の出力開始の誤差は正規化後に文字が残る最初のtokenの開始時刻から、正解本文の最初の語の開始時刻（first reference word onset）を引いて求める。speech.cppでは文頭20件すべてが採点対象となり、そのMAEは86.22 msだった。以前の26.67 msは16件の値なので、母集団が違うまま改善・悪化を判定しない。[全4構成の採点結果](validation/cohere-transcribe-2-speech-cpp-20261210/scores.json)

以前に書き出しが停止した8件では、speech.cppの全tokenの開始・終了時刻の列が、保存済みnative出力の時刻列と完全に一致した。欠けていた文字は隣のtokenへ付いたが、その文字自身の境界は増えていない。次の2例では追加された文字の正解区間と出力tokenの区間が重ならない。[元のnative診断](validation/cohere-transcribe-2-20261210/native-alignment-failures.json)、[今回の正解](validation/cohere-transcribe-2-speech-cpp-20261210/manifest.json)と[予測](validation/cohere-transcribe-2-speech-cpp-20261210/predictions.json)

| ID | 対象語と正解区間 | speech.cppのtokenと区間 | 時刻の由来 |
|---|---|---|---|
| `JP_S006_08` | 箸：0.16–0.44秒 | 箸が：0.48–0.56秒 | 以前の「が」と同じ時刻。箸の正解終了後に始まる |
| `JP_S007_49` | 飴：0.47–0.67秒 | この飴：0.16–0.40秒 | 以前の「この」と同じ時刻。飴の正解開始前に終わる |

時刻の一致範囲は区別する。元の成功32件のうち29件は全tokenの時刻列が一致したが、残る3件には一部の差があった。上の対象語18件と共通文頭16件の個別値が一致することから、全40件の全token時刻まで同一だとは広げない。

### 採用判断とTOMLで変更できる範囲

今回の40音声ではspeech.cppへ替えても欠落文字の独立した時刻は回復せず、対象語の境界取得率・誤差も改善しなかった。この結果を受けた最初の判断はCohere用providerを`audio_cpp`に維持することだった。その調査時点では本体コードとモデルTOMLを変更していない。

その後、speech.cppを使うというユーザーの指定に従い、`speech_cpp`を正式なproviderとして追加した。[cohere-transcribe-2.toml](../models/cohere-transcribe-2.toml)はspeech.cpp v0.15.0と対応するQ8 GGUFを使う。Cohereのモデル選択肢は1項目だけで、以前のaudio.cppの測定は履歴として残す。byte fallbackの文字をCTCラベル化の対象へ戻す修正も加え、修正後の音声時刻を次節で再評価した。

モデルTOMLでは登録済みprovider、対応するモデル重み、公開されたパラメータを選べる。当初のアプリには`speech_cpp`が未登録だったため、TOMLの名前だけを替えてもspeech.cppを実行できなかった。今回の対応では[provider定義](../asr2rpp/model_schema.py)と[実行・結果変換](../asr2rpp/speech_cpp.py)、実行環境の検査、[ビルド](../tools/build_native.py)、[配布パッケージ](../tools/portable_runtime.py)を変更している。現在の`speech_cpp`経路が扱うfamilyは`cohere-transcribe`であり、別のモデル構造をTOMLだけで追加できるようになったわけではない。

既存の`external_json` providerを使う場合も、[ASR2RPPのworker契約](../asr2rpp/worker_client.py)に合わせるwrapperが必要である。この契約は`--request`と`--output`でschema version 1の要求・結果を受け渡す。[今回の測定用スクリプト](validation/cohere-transcribe-2-speech-cpp-20261210/run_comparison.py)はnative出力を採点形式へ変換するためのもので、このworker wrapperは実装していない。

未修正のv0.15.0では文頭の「箸」を隣の「が」の区間へ付けた出力があり、native区間を音声の切り出しに使うと文頭が欠ける可能性があった。Cohereのnative区間に依存せずQwenで整列したい場合は、CLIの`--timing alignment --vad-before-alignment`、またはGUIの「強制アライメント」と「アライメント前にVAD分割する」を選べる。すべてのQwen実行に必要な設定ではない。[設定ガイド](cohere-transcribe-2.md#vadqwenとの組み合わせ)

## 修正後のspeech.cppでの実音声検証

speech.cpp v0.15.0へ[ASR2RPPのパッチ](../native/patches/README.md)を適用し、同じ40音声をLinux CPU・8スレッド・`ja`・`verbatim`・native時刻で再実行した。ASR2RPPからRPP・OTIO・JSONを各40件書き出し、OTIOの読み戻し、JSONの形式、RPPのヘッダー・音声参照、native tokenの本文と時刻の保持を確認した。正解本文と正解時刻は推論へ渡していない。[実行・照合記録](validation/cohere-transcribe-2-speech-provider-20261210/patched40/verification.json)

| 指標 | 未修正speech.cpp | パッチ適用後 |
|---|---:|---:|
| 正規化ASR CER（全40件） | 26/331＝7.85% | 26/331＝7.85% |
| 以前に欠けた文字の独立した1文字区間 | 0/11出現 | 11/11出現 |
| 対象語の両境界を取得 | 18/40 | 24/40 |
| 対象語の両境界が100 ms以内 | 15/40 | 21/40 |
| 最初の出力開始MAE（同じ文頭20件） | 86.22 ms | 24.17 ms |

全文ASRは40件すべて未修正時と同じだった。全tokenの値が変わった8件は、以前に文字が欠けた8件と一致する。従来から両境界を取得できた18件では、個別の開始・終了時刻も変わらなかった。パッチ後に両境界を得た24件の開始MAEは31.62 ms、終了MAEは46.32 msである。旧18件の34.41／49.47 msとは母集団が増えているため、この平均の差を同じ標本の精度改善とは扱わない。[全5構成の採点](validation/cohere-transcribe-2-speech-provider-20261210/patched40/scores.json)

| ID | 正解区間 | 未修正の表示token | 修正後の独立token |
|---|---|---|---|
| `JP_S006_08` | 箸：0.16–0.44秒 | 箸が：0.48–0.56秒 | 箸：0.16–0.48秒 |
| `JP_S007_49` | 飴：0.47–0.67秒 | この飴：0.16–0.40秒 | 飴：0.40–0.64秒 |

「箸」の後の「が」は0.48–0.56秒のままであり、返された区間を文字へ補間した値ではない。「飴」の開始には70 msの誤差が残る。独立した区間を得た11出現にはASRが誤認識した文字も含むため、11/11を認識正解率や人手境界との一致率へ読み替えない。[箸の全出力](validation/cohere-transcribe-2-speech-provider-20261210/patched40/JP_S006_08.export.json)、[飴の全出力](validation/cohere-transcribe-2-speech-provider-20261210/patched40/JP_S007_49.export.json)

Anime Whisper＋Qwenと修正後Cohereの両方で対象語の両境界を得た共通16件では、開始MAEは41.50／27.69 ms、終了MAEは26.21／24.96 msだった。本文の正規化CERはAnimeの6.95%に対してCohereは7.85%のままである。これは短い自然読み上げ40音声での条件付き比較で、アニメ演技、雑音、長尺音声の一般的な順位は示さない。最初の出力開始は引き続きfirst reference word onsetとの比較であり、発話終端は評価していない。

同じパッチ済み実行環境でVADとVAD後のQwenを各2音声で動かし、合計12個の出力を検証した。これは任意の経路の接続確認である。CohereのGPU推論とREAPERでの再生は未評価で、処理速度も比較していない。[保存資料と再現手順](validation/cohere-transcribe-2-speech-provider-20261210/README.md)

## 文字列検証の再現手順

リポジトリのルートから実行する。ダウンロード先はリポジトリ外に置き、出力先にはまだ存在しないディレクトリを指定する。Pythonライブラリと3個の固定ファイルが必要だが、モデル重みと音声は使わない。

```bash
python3 -m venv /tmp/asr2rpp-cohere-text-env
/tmp/asr2rpp-cohere-text-env/bin/python -m pip install tokenizers==0.23.1
mkdir -p /tmp/asr2rpp-cohere-text-assets
curl --fail --location https://huggingface.co/CohereLabs/cohere-transcribe-2.0/resolve/48365bd792a8542f8a833ee468c261106a9dc80d/tokenizer.json -o /tmp/asr2rpp-cohere-text-assets/tokenizer.json
curl --fail --location https://huggingface.co/CohereLabs/cohere-transcribe-2.0/resolve/48365bd792a8542f8a833ee468c261106a9dc80d/alignment_tokenizer/tokenizer.json -o /tmp/asr2rpp-cohere-text-assets/alignment_tokenizer.json
curl --fail --location https://raw.githubusercontent.com/huggingface/transformers/c354f11433419623ffe961c10ff62c0293430883/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py -o /tmp/asr2rpp-cohere-text-assets/processing_cohere_asr_v2.py
/tmp/asr2rpp-cohere-text-env/bin/python docs/validation/cohere-transcribe-2-timestamp-diagnosis-20261210/probe_text_preprocessing.py --assets-dir /tmp/asr2rpp-cohere-text-assets --output-dir /tmp/asr2rpp-cohere-text-result
```

[再現用スクリプト](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/probe_text_preprocessing.py)は取得ファイルと元の比較結果3ファイルのSHA-256を先に検証する。8文字・11出現の欠落、元の失敗8件とのID一致、公式32/40・診断処理40/40の文字保持、全40件の観測文字列との一致を照合してから結果を保存する。実行済みの[verification.json](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/verification.json)には音声推論も時刻生成も行っていないことを記録した。

| 保存ファイル | 内容 |
|---|---|
| [character-audit.json](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/character-audit.json) | 正解・ASR・時刻付き本文、欠落文字の出現数 |
| [official-character-probe.json](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/official-character-probe.json) | 8文字と対照2文字の分割、復号、CTCラベル |
| [native-tokenizer-probe.json](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/native-tokenizer-probe.json) | audio.cppのnative tokenizerと文字整形の局所実行。上のPythonコマンドの生成対象には含まれない |
| [all40-text-coverage.json](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/all40-text-coverage.json) | 全40件の公式前処理とUTF-8 groupingの文字保持 |
| [provenance.json](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/provenance.json) | バージョン、固定URL、SHA-256、期待する集計値 |
| [verification.json](validation/cohere-transcribe-2-timestamp-diagnosis-20261210/verification.json) | 再現スクリプトによる照合結果 |
