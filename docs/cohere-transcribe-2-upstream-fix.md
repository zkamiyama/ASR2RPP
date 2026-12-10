# Cohere Transcribe 2の上流修正と採用方針

2026-12-10 JST時点。byte fallbackで分割された漢字が時刻付けの対象から落ちる問題には、Transformersの[issue #51851](https://github.com/huggingface/transformers/issues/51851)と修正[PR #51946](https://github.com/huggingface/transformers/pull/51946)が既にある。確認時点のPRはopen・未マージだった。この調査から新しい上流PRやコメントは投稿していない。

ASR2RPPではユーザーの指定に従い、Cohereの選択肢を`cohere-transcribe-2`の1項目に保ち、speech.cpp v0.15.0へ切り替えた。上流の未修正リリースは文字を隣のtokenへ付けて表示を保つため、さらにbyte fallbackの文字をCTCラベル化へ戻すパッチを組み込んだ。同じ40音声の実行で、以前に欠けた8文字・11出現はすべて独立したnative区間を得た。文字の保持と人手の正解時刻との誤差は分けて報告する。[設定](cohere-transcribe-2.md)、[修正後の実測と再現手順](validation/cohere-transcribe-2-speech-provider-20261210/README.md)を参照。

## 実装の由来と修正先

| 実装 | 確認した一次資料 | 今回の対応方針 |
|---|---|---|
| Transformers | [導入PR #51833](https://github.com/huggingface/transformers/pull/51833)、[issue #51851](https://github.com/huggingface/transformers/issues/51851)、[修正PR #51946](https://github.com/huggingface/transformers/pull/51946) | 同じ修正のPRを重複して作らず、既存PRに対する追加検証を準備する |
| speech.cpp | [導入PR #264](https://github.com/nyosegawa/speech.cpp/pull/264)、[issue #266](https://github.com/nyosegawa/speech.cpp/issues/266)、[v0.15.0のモデル文書](https://github.com/nyosegawa/speech.cpp/blob/13bb86b506776965308efc64808303d2fdc37cb7/docs/models/cohere-transcribe.md) | 公式側で確認された修正をC++の分割・CTCラベル生成へ反映する必要がある。既存issueで追跡する |
| audio.cpp | [導入PR #1594](https://github.com/0xShug0/audio.cpp/pull/1594)、[v0.9.8の分割処理](https://github.com/0xShug0/audio.cpp/blob/423d43fc58b0ba993bbf23348b1bf2176c6f9c26/src/models/cohere_asr2/alignment.cpp#L152-L200) | 独立したC++実装への移植と検証が必要。Transformersの更新だけでは変わらない |

確認した公開履歴ではTransformersのCohere ASR v2用processorと時刻付け処理は[コミット `581cb5576f975c0d36a1d05a23ea41d0b5b7cc16`](https://github.com/huggingface/transformers/commit/581cb5576f975c0d36a1d05a23ea41d0b5b7cc16)で追加された。編集元は`modular_cohere_asr_v2.py`で、`processing_cohere_asr_v2.py`はその生成物である。既存PRも両ファイルとprocessorのテストを更新している。モデルの重みを変更する修正ではない。[PRの変更ファイル](https://github.com/huggingface/transformers/pull/51946/files)

speech.cppは公式の`align_word_timestamps()`と同じ計算を行う方針を導入PRに記載している。時刻を持たない文字を隣のtokenへ加えて全文の表示を保つことも明記している。これは表示の保持に関する設計であり、byte fallback文字に独立した時刻を付ける処理ではない。[speech.cpp #264](https://github.com/nyosegawa/speech.cpp/pull/264)

## 意図について確認できたこと

Transformersの導入PR作者は欠落の報告に対して「could you open a PR?」と修正を求めている。[導入作者のコメント](https://github.com/huggingface/transformers/issues/51851#issuecomment-7561968985)はこの挙動を修正対象として受け入れている根拠になる。

導入PR、issue、修正PRの確認範囲にはbyte fallback文字を意図的に除外する理由や、その方法を性能のために選んだという説明は見つからなかった。元の実装でなぜ対応されなかったかは明示されていないため、作者の考慮漏れだったとまでは断定しない。音声を速く話した場合のCTCの制約と、文字を復号する前に失う問題は区別する。

## 既存PRが変更する処理

調査時のPR headは`cd05285774cb7be5f6ae017b74d082d4d570f02a`。日本語・中国語などの空白で分けない分岐で連続する`<0xHH>`形式のbyte tokenをまとめて復号し、復号した文字ごとに時刻付けの対象を作る。byte token以外の分割は保つ。全文字列に置換文字`�`があるかどうかだけを条件にバイトを読み足す方法は使っていない。[修正の差分](https://github.com/huggingface/transformers/pull/51946/files)

PRの追加テストは日本語「野生児は捨てられた」の「捨」を含む分割からCTCラベル生成、合成logitsへの整列、出力本文と開始・終了時刻までを確認する。実音声からの推論結果ではない。作者はprocessorテストのローカル実行を34 passed・45 skippedと報告しているが、確認時点のPRには人によるレビューがなく、CIは承認待ちのbotコメントだった。[PR本文](https://github.com/huggingface/transformers/pull/51946)、[CI承認待ち](https://github.com/huggingface/transformers/pull/51946#issuecomment-7568981118)

issueには別の試験的な修正による日本語・中国語の文字保持率の測定もある。ただし、作者は手作業の正解時刻との比較を行っておらず、そのデータを今回のPRの実装で再測定したとも述べていない。文字保持率が改善したことを時刻精度の改善へ読み替えない。[issue本文](https://github.com/huggingface/transformers/issues/51851)、[PRの検証範囲](https://github.com/huggingface/transformers/pull/51946)

## 保存済み本文での追加検証

既存PRの固定headから公式の`_split_words`、`_map_to_ctc_labels`とbyte tokenの正規表現を変更せず取り出し、実際の2個のtokenizer JSONと`tokenizers==0.23.1`で確認した。保存済みの40件のASR本文は、正規化後の全文が時刻付けの対象文字列に残った。従来欠けた8文字もすべて空でないCTCラベルを得た。[検証スクリプト](validation/cohere-transcribe-2-speech-provider-20261210/probe_transformers_pr.py)、[結果JSON](validation/cohere-transcribe-2-speech-provider-20261210/transformers-pr51946-text-probe.json)

追加の5入力でも処理が完了した。日本語の「捨」、中国語の「顺」、8文字の連続、4バイト漢字「𠮷」、元からU+FFFDを含む文字列を調べている。最後の例ではU+FFFD自体はtokenizerの正規化で除かれ、「箸」のラベルが残った。通常の`AutoProcessor`、モデル重み、音声、音響logits、時刻生成は使っていない。40/40という結果は文字列前処理の結果であり、音声の時刻精度や修正後アプリの書き出し成功率を示す数ではない。

## 時刻と回帰テストの論点

完成した文字をCTCラベルへ戻すと、整列するラベル数や時刻を付ける要素数が増える。公式処理にはCTCの各ラベルと隣接する同一ラベルの反復に必要なフレーム数を数え、足りなければフレームを2倍へ分け、それでも足りなければ未整列として返す処理がある。境界推定が最小長・順序の条件を満たせない場合はCTCの時刻を残す。[固定processorのフレーム数の処理](https://github.com/huggingface/transformers/blob/c354f11433419623ffe961c10ff62c0293430883/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L547-L583)、[境界推定](https://github.com/huggingface/transformers/blob/c354f11433419623ffe961c10ff62c0293430883/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L706-L756)

`unaligned_words.index`は時刻付きの語と未整列の語を合わせた順番を示す。元本文の文字位置やUTF-8のbyte offsetではない。分割単位を変えた後も、その順番とchunkの時刻加算が結果に対応していることを確認する。[返り値の定義](https://github.com/huggingface/transformers/blob/c354f11433419623ffe961c10ff62c0293430883/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py#L447-L454)

これらは修正後にも確認する条件であり、文字の欠落を意図的に残す理由として説明されたものではない。追加検証では次を分けて確認する。

- 今回欠落した8文字、連続するbyte fallback文字、中国語で文字の順序を保ち、元からU+FFFDを含む入力でも処理が終了すること。
- 既存の通常token、空白、句読点、正規化、英語の分割を変えないこと。
- 隣接する同一CTCラベル、フレームの2倍化、フレーム不足時の診断を保つこと。
- word boundary headを使う場合の順序・最小長・CTCへのフォールバックを保つこと。
- 長い音声のchunk時刻の加算と、未整列語のindexの対応を保つこと。
- 同じ40音声の手作業の正解時刻で、対象語の両境界・誤差・書き出し失敗を再測定すること。

これは本調査から提案する確認項目であり、上流maintainerが要求したチェックリストではない。既存のテストは英語CTC、反復ラベル、境界の順序・最小長、word boundary head、日本語・中国語を含むchunkの本文連結を扱っている。PRに追加された日本語の回帰テストだけで、上の条件をすべて確認したとは扱わない。[既存processorテスト](https://github.com/huggingface/transformers/blob/c354f11433419623ffe961c10ff62c0293430883/tests/models/cohere_asr_v2/test_processing_cohere_asr_v2.py#L181-L287)

## ASR2RPPでの扱い

ローカルパッチは`words.cpp`と`words.h`を変更し、通常tokenと原文offsetを保つ。音響head、CTCのフレーム数の処理、境界推定、表示を組み立てるrecognizerは変更しない。上流commit、宣言したパッチのSHA-256、適用後のsource diff、ビルドした実行ファイルを記録する。[パッチの管理・更新手順](../native/patches/README.md)

公式PRから作った期待値と、実GGUFのtokenizer metadataを読むnative `Words`を75本文・475要素で照合した。修正後の差は0、未修正の対照は36本文で差があった。別に9入力・29箇所の原文byte offsetを確認した。これらは音声・tensor推論を使わない文字処理の検証である。[native照合結果](validation/cohere-transcribe-2-speech-provider-20261210/native-text-check/patched-text-check.json)、[offset結果](validation/cohere-transcribe-2-speech-provider-20261210/native-text-check/source-offset-check.json)

実音声は別に同じ40件をASR2RPPで再実行し、3形式の書き出しが全件完了した。対象語の両境界取得は18/40から24/40、両端が100 ms以内の件数は15/40から21/40へ増えた。ASR本文は全件同一で、認識誤りはこの前処理の修正では変わらない。[実音声の結果と制限](cohere-transcribe-2-timestamp-diagnosis.md#修正後のspeechcppでの実音声検証)

現在の`speech_cpp`経路は`cohere-transcribe` familyに対応し、speech.cpp v0.15.0と対応するQ8 GGUFを固定している。GUI、CLI、実行環境の検査、ビルド・配布に組み込む変更を行い、モデル固有パラメーターは`transcript_mode`を公開する。以前のTOMLだけでは切り替えられなかったという判断と、今回providerを実装した後の状態を混同しない。[設定](cohere-transcribe-2.md)、[TOMLで変更できる範囲](provider-models.md#speechcpp-cohere-example)

speech.cppは確認時点の[リポジトリ設定](https://api.github.com/repos/nyosegawa/speech.cpp)でPR作成をcollaboratorに限定していた。既存の[issue #266](https://github.com/nyosegawa/speech.cpp/issues/266)と上流側の受け付け方を確認する必要がある。Transformersでの修正がマージされても、ASR2RPPが固定するspeech.cpp・audio.cppへ自動で反映されることはない。各C++実装への移植、対応リリースの固定、同じ評価条件での再測定が必要になる。

未修正リリースでは本文が表示に残っていても、文頭の音声が出力区間に含まれない例があった。Cohereのnative区間に依存せずQwenへ音声を渡したい場合は`--timing alignment --vad-before-alignment`、GUIでは「強制アライメント」と「アライメント前にVAD分割する」を選べる。これは任意の経路で、すべてのQwen実行で必須ではない。[未修正リリースで文頭が区間から外れた例](cohere-transcribe-2-timestamp-diagnosis.md#実音声での再評価)
