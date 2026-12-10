# Cohere Transcribe 2・Anime Whisperの発話内容と時刻の比較

この文書は初回のaudio.cpp構成による比較と、その時点の運用判断を残した履歴です。現行のCohereはUTF-8前処理を修正したspeech.cpp経路を使います。[修正後の40音声の結果と再現手順](validation/cohere-transcribe-2-speech-provider-20261210/README.md)、[原因診断と採用判断](cohere-transcribe-2-timestamp-diagnosis.md#修正後のspeechcppでの実音声検証)を参照してください。以下の旧測定値は変更していません。

## 比較結果

2026年12月10日（JST）に、公開の日本語40音声を3構成で実行した。**今回の本文CERはAnime Whisperの2構成が6.95%、Cohere Transcribe 2が7.85%だった。** Cohereは共通標本での開始時刻の平均誤差が小さかった一方、8音声で本文の一部に時刻が付かず、時刻付き書き出しが停止した。語に近い区間で編集する用途には今回40件すべてを書き出せたAnime Whisper＋Qwenを運用上の候補とする。アプリの既定ASRはAnime Whisperを維持している。

以下はこの短い読み上げ音声、固定したGGML/GGUF重み、Linux CPU実装に対する結果である。アニメ音声全般や公式モデルの別実装の順位を表すものではない。[保存した予測と採点結果](validation/cohere-transcribe-2-20261210/README.md)から、音声認識を再実行せずに数値を確認できる。

### 本文の精度と書き出しの完了

CERは小さいほど良い。全40件・正規化後331文字を分母にし、句読点・空白を除いて比較した。

| 構成 | ASR本文のCER | ASR本文の全文一致 | 時刻付き書き出し | 最終出力本文のCER |
|---|---:|---:|---:|---:|
| Anime Whisper（VAD） | 6.95%（23/331） | 24/40（60.0%） | 40/40（100%） | 6.95% |
| Anime Whisper＋Qwen | 6.95%（23/331） | 24/40（60.0%） | 40/40（100%） | 6.95% |
| Cohere Transcribe 2 | 7.85%（26/331） | 21/40（52.5%） | 32/40（80.0%） | 24.77% |

Animeの2構成は全40件の正規化済みASR本文が一致した。誤りの内訳は22置換・0削除・1挿入。Cohereは24置換・0削除・2挿入で、ASR本文は失敗例を含む40件すべてから取得できた。今回のASR CERの差は3文字分、約0.91ポイントである。

Cohereの最終出力CERは書き出しに失敗した8件を空の出力として数えるため大きくなる。その8件の正解本文は合計62文字で、最終出力の内訳は19置換・62削除・1挿入となった。24.77%は編集用出力まで含む指標であり、ASR本文だけの7.85%と区別する。

話者単位の1,000回ブートストラップによるASR CERの95%区間は、Animeの両構成が3.93～10.15%、Cohereが4.76～11.84%だった。これは各構成のばらつきの表示であり、方式間の差の有意差検定ではない。

### 最初の出力区間の開始

文頭に正解時刻がある20音声で、最初に返された区間の開始を評価した。開始時刻を取得できた音声だけでMAE（絶対誤差の平均）を計算し、100 ms以内の成功率は失敗を含む20件を分母にした。

| 構成 | 開始時刻の取得 | 取得分のMAE | 取得分のP95 | 100 ms以内／全20件 |
|---|---:|---:|---:|---:|
| Anime Whisper（VAD） | 20/20 | 124.4 ms | 180.5 ms | 6/20（30.0%） |
| Anime Whisper＋Qwen | 20/20 | 40.9 ms | 143.1 ms | 17/20（85.0%） |
| Cohere Transcribe 2 | 16/20 | 26.7 ms | 75.0 ms | 16/20（80.0%） |

**3構成で同じ16音声にそろえると、MAEはVAD 120.4 ms、Qwen併用35.9 ms、Cohere 26.7 msだった。** 同じ16件の中央値は順に145.0、10.9、20.0 ms。Qwen併用には本文を「アキを見ました」と認識した `JP_S007_09` で339.0 msの開始誤差がある。誤認識を含む最初の出力境界を測る指標なので、正しく認識した語だけの整列精度とは区別する。

標準VADには200 msの余白設定がある。区間の開始が語の開始より早いことには、この編集用の余白も影響する。今回の比較に発話全体の終了境界の評価は含めていない。

### 対象語の開始・終了

対象語を正しく認識し、その両端が返却されたword/token区間の端に一致した場合を評価した。対象語内の時刻を文字数で補間していない。

| 構成 | 両境界を取得／全40件 | 取得分の開始MAE | 取得分の終了MAE | 両端とも100 ms以内／全40件 |
|---|---:|---:|---:|---:|
| Anime Whisper（VAD） | 対象外：segment区間 | — | — | — |
| Anime Whisper＋Qwen | 18/40（45.0%） | 41.3 ms | 23.8 ms | 15/40（37.5%） |
| Cohere Transcribe 2 | 18/40（45.0%） | 34.4 ms | 49.5 ms | 15/40（37.5%） |

上表の18件ずつは同じ音声の集合ではない。Anime＋Qwen構成では対象語が参照に一致しなかった例が14件、対象語の端が出力unitの内側に入る例が8件あった。Cohereは書き出し失敗が8件、書き出せた本文中の対象語の誤認識が14件あった。両端とも50・100・200 ms以内に入った件数は、両方式とも順に11・15・18件だった。

**両方式で両境界を取得できた共通10件**にそろえると、次の結果になる。

| 構成 | 開始MAE | 開始中央値 | 開始P95 | 終了MAE | 終了中央値 | 終了P95 |
|---|---:|---:|---:|---:|---:|---:|
| Anime Whisper＋Qwen | 48.4 ms | 20.0 ms | 163.0 ms | 17.8 ms | 15.0 ms | 35.5 ms |
| Cohere Transcribe 2 | 30.4 ms | 30.0 ms | 65.5 ms | 17.8 ms | 10.0 ms | 40.0 ms |

共通10件の開始誤差を個別に比べると、Cohereが小さいもの3件、同じもの4件、大きいもの3件だった。Qwen側の大きな開始誤差が平均差に影響している。終了MAEが同じ17.8 msでも、各音声の予測終了時刻がすべて同一という意味ではない。少数の取得可能例に限った比較なので、全40件に対する取得率・成功率も合わせて読む。

共通10件のIDは `JP_S001_82`、`JP_S002_26`、`JP_S002_79`、`JP_S003_57`、`JP_S003_58`、`JP_S005_63`、`JP_S007_50`、`JP_S008_17`、`JP_S008_53`、`JP_S010_50`。その他の共通集合と標本ごとの符号付き誤差は[scores.json](validation/cohere-transcribe-2-20261210/scores.json)に保存した。

### 認識文の具体例

表は採点用に句読点・空白を除いた本文である。Animeの2構成は同じ本文なので1列にまとめた。例は誤りの種類を説明するために選んでおり、集計には選定済みの全40件を使った。

| ID | 正解 | Animeの両構成 | Cohere |
|---|---|---|---|
| `JP_S002_79` | そこで買ってほしいです | そこで買って欲しいです | そこで買ってほしいです |
| `JP_S002_80` | そこで勝ってほしいです | そこで飼って欲しいです | そこで勝ってほしいです |
| `JP_S005_35` | 着てください | 着てください | 来てください |
| `JP_S008_54` | 古い箸が壊れました | 古い箸が壊れました | 古い橋が壊れました |
| `JP_S006_07` | 橋が長いです | 足が長いです | 足が長いです |

「ほしい／欲しい」の表記差も今回のCERでは誤りに数える。一方、「着て／来て」「箸／橋」は同じ仮名読みでも語や意味が異なる。このデータはアクセント対立を含むため、すべてを読み仮名へ変換して差を消す採点にはしていない。CERは意味の誤り率や音素誤り率と同じものではない。

### Cohereで時刻付き書き出しが停止した8件

8件すべてでnativeの全文ASRは残っているが、nativeの時刻付きトークンを結合しても本文の文字を覆えなかった。以下は「ASR本文にあるのに時刻付きトークンから欠けた文字」であり、正解本文の語とは限らない。Pythonで秒へ変換する前のnative出力にも同じ欠落があることを確認した。

| ID | 時刻が欠けた本文中の文字 |
|---|---|
| `JP_S004_52` | 箸 |
| `JP_S006_08` | 箸 |
| `JP_S007_10` | 牡蠣 |
| `JP_S007_49` | 飴 |
| `JP_S008_18` | 鮭 |
| `JP_S009_91` | 履、慣 |
| `JP_S009_92` | 吐、慣 |
| `JP_S010_49` | 飴 |

ASR2RPPは欠けた時刻を補わず、診断と全文を保存してエラーにした。[保存したnative診断](validation/cohere-transcribe-2-20261210/native-alignment-failures.json)で本文とサンプル単位の時刻を確認できる。

その後の[原因調査](cohere-transcribe-2-timestamp-diagnosis.md)で、audio.cpp v0.9.8の時刻付け前処理がUTF-8のbyte tokenを個別に復号し、漢字を時刻の対象から落とすことを確認した。調べた公式Transformers v5.27.0と固定したmainにも同じ処理がある。保存済みの全40件のASR本文に公式前処理を適用すると、欠落する8件のIDがこの表と完全に一致した。バイトを1文字が完成するまでまとめる診断処理では40/40件の文字が残ったが、実音声の時刻生成や書き出しの回復は未確認である。ここに掲載した測定値は当時の実装の結果として保つ。8/40の停止率だけでCohereモデル自体の時刻付け能力の限界は判断できない。

Cohereの本文をVAD区間またはQwenの時刻と組み合わせる設定は[利用ガイド](cohere-transcribe-2.md#vadqwenとの組み合わせ)に記載した。この2構成の精度は今回の3方式比較には含めていない。

Qwenの完了出力では`JP_S002_79` と `JP_S002_80` の最後の区間が元音声を10 ms超え、既存の処理で音声末尾へ制限された。元の値と警告は保持されている。上記の対象語終了の評価は発話全体の末尾とは別の境界である。

### 結果ファイルと実行環境

全120レコードの本文、時刻、失敗、警告、モデル・音声・ソースのハッシュを[検証用ファイル](validation/cohere-transcribe-2-20261210/README.md)へ保存した。公開用の予測では重複する設定と作業環境のパスを整理したが、再採点の全数値、ブートストラップ区間、共通集合が原本と一致することを[確認した](validation/cohere-transcribe-2-20261210/verification.json)。

実測はLinux x86-64、Intel Xeon Platinum 8573C、Python 3.12.16、各推論段階8スレッド、CPUで行った。Pythonパッケージの実際の版は[environment.json](validation/cohere-transcribe-2-20261210/environment.json)に記録した。3構成の実行時間には並行実行によるCPU競合が含まれるため、処理速度の比較には使わない。

3構成とも記録された55ソースファイルとモデル定義が実装commit `4c9a5159ae20d1a95d0466db7623533c1b6f4f73` に一致した。Anime単独の実行開始時に記録されたGit HEADは変更前のcommitだが、実行した作業ファイルは上記の実装と一致する。元のHEAD記録は保持し、ハッシュ照合済みcommitを別項目として記録した。

依存更新後のローカルPythonテストは711件、ネイティブPCMテストは1件が通過した。[CI run 48341739028](https://github.com/zkamiyama/ASR2RPP/actions/runs/48341739028)のtest、linux-native、Windows、macOSの4ジョブも成功した。WindowsはCPU/Vulkan、macOSはCPU/Metalのビルドとアプリ梱包を確認している。macOS runnerではQwenのMetal推論がGPU機能不足で省略されており、Cohere実モデルのGPU推論も今回の確認範囲に含まれない。件数・省略理由・成果物は[CI記録](validation/cohere-transcribe-2-20261210/ci.json)を参照。

## 評価する構成

同じ日本語音声をASR2RPPの3構成に入力し、認識した本文と、アプリが出力できた本文・時刻を評価する。対象はLinux上のローカルCPU実行で、各段階のスレッド数を8にそろえる。CPUの速度や消費メモリの順位は今回の評価対象に含めない。

| 識別子 | ASR | 時刻の取得方法 | 評価に使う出力の粒度 |
|---|---|---|---|
| `anime-vad` | 既定のAnime Whisper | `--timing auto`でVAD区間を使用 | `segment` |
| `anime-qwen` | Anime Whisper | `--align qwen-forced-aligner --timing auto`で認識済み本文を整列 | Qwenが返す`word`等の区間 |
| `cohere` | Cohere Transcribe 2.0・2B Q8 | `--timing auto`でCohere自身の時刻を使用 | 日本語は`token` |

入力は全構成で同じ16 kHz・モノラル・PCM16のWAVとする。ASR言語は`ja`、Qwenの整列言語は`Japanese`、出力形式はJSON。音源分離は使わない。Cohereはモデル定義の既定値である`transcript_mode=verbatim`、`num_beams=1`、`max_tokens=512`を使用する。各構成の全40音声を既存CLIの1回のキュー実行へ渡し、モデルごとの段階処理とバッチ分割はアプリに任せる。[当時の実行スクリプト][baseline-benchmark]と[モデル定義][baseline-cohere]を参照。

QwenにはAnime Whisperが認識した本文を渡す。データセットの正解本文、対象語、正解時刻は推論引数に渡さず、準備と採点だけに使う。この比較はアプリの構成全体を対象にする。Anime Whisperの処理は整列の有無によってASRに渡す文脈窓が変わる場合があるため、2つのAnime構成の本文に差が出ても、aligner単体の認識改善とは解釈しない。[VADからASRへの処理](../asr2rpp/vad_asr.py)に条件を記録している。

### モデルと実行環境の固定

| 対象 | 使用する資産 | 固定したrevisionまたはcommit |
|---|---|---|
| Anime Whisper | `Aratako/anime-whisper-ggml`の`ggml-anime-whisper.bin` | `35b467f144c62a3ab2d84bfbb517d6af5135444a` |
| Qwen3 Forced Aligner | `audio-cpp/audio.cpp-gguf`の`qwen3-forced-aligner-0.6b-q8_0.gguf` | `83c5d96c03023ff5a7712570d057ce26c8769f98` |
| Cohere Transcribe 2 | `audio-cpp/audio.cpp-gguf`の`cohere-transcribe-2.0-q8_0.gguf` | `445cb2157d72040b54cff1809424bd072fa9707b` |
| whisper.cpp | CPU用ネイティブ実行環境 | `96ec4d9823e9d0211944172da35f9f29134af990` |
| audio.cpp | CPU用ネイティブ実行環境 | `423d43fc58b0ba993bbf23348b1bf2176c6f9c26` |

重みのSHA-256は当時の[Anime Whisper][baseline-anime]、[Qwen Forced Aligner][baseline-qwen]、[Cohere Transcribe 2][baseline-cohere]の各TOMLに固定している。VADは[実装で固定したSilero v5.1.2][baseline-vad]を使う。ネイティブ実行環境の固定値は当時の[native/versions.json][baseline-versions]、Python依存の条件は[pyproject.toml][baseline-pyproject]を参照。データ準備用の`benchmark` extraにはPyArrow 26.0.1を指定している。

実行ごとの`predictions.json`にはモデル定義、実際のモデル資産、ネイティブ実行環境、アプリのPythonソース、入力音声、manifestのハッシュを保存する。Python本体のバージョン、OS、CPUアーキテクチャ、実行引数も残す。作業中の変更はGitのcommit番号だけでは表せないため、ソースファイルのハッシュも合わせて確認する。

## 評価データ

[Prosodic ABX][prosodic-data]の自然音声設定`japanese_pitch_accent`から、全文の音声と本文、対象語の開始・終了時刻を使用する。原著では日本語の母語話者10名がスタジオで文を読み上げ、MFAで得た対象語境界を音韻に詳しい母語話者が確認・調整したと報告している。合成音声の設定`japanese_pitch_accent_syn`は使用しない。[原著3.2節][prosodic-paper]と[データカード][prosodic-data]を参照。

| 項目 | 今回の固定値 |
|---|---|
| データセット | `HaitongSUN/prosodic-abx` |
| 設定・split | `japanese_pitch_accent`・`train` |
| 元データの件数 | 909件 |
| 選択した標本 | 10話者×4音声＝40音声、20組の最小対 |
| 対象語の位置 | 文頭20音声、文中20音声 |
| 音声の合計時間 | 65.11秒、16 kHz換算で1,041,760サンプル |
| 1音声の長さ | 0.99～2.31秒 |
| 選定seed | `20261210` |
| 原音声 | 全文の48 kHz音声 |
| 推論への入力 | 全文の16 kHz・モノラル・PCM16 WAV |
| 今回の変換環境 | FFmpeg `7.1.6-0+deb13u1` |

件数・時間・選択IDは今回の`prepared/manifest.json`の`samples`と`provenance`を集計した値である。原データの`text`を全文の正解、`target`を境界評価の対象として保持する。`target_onset`と`target_offset`は全文音声の先頭を原点とする秒であり、`context_id`は最小対の文脈を共有する整数IDである。[データカードの列定義][prosodic-data]に対応する。

### データ資産の識別

| 対象 | 固定値 |
|---|---|
| データセットrevision | `d607806619aba678030dac10ea086fb19347205a` |
| Parquet内のパス | `japanese_pitch_accent/japanese_pitch_accent.parquet` |
| Parquetのサイズ | 213,257,838 bytes |
| ParquetのSHA-256 | `38f50187296269d92e374c2d624e4473678a4ea95591a71b78e84e2e03bd2490` |
| 今回使用したmanifestのSHA-256 | `161bab3accbdfa4c170f7a34f4277ee23082408812e8f88388264657f7275927` |

Parquetは[revisionを指定したURL][prosodic-parquet]から取得する。準備コマンドはSHA-256を照合してから読み込む。manifestは作成時刻やFFmpegのバージョンも含むため、再生成したファイル全体のSHAが今回の値と一致するとは限らない。再現時はデータのSHA、選定seed、選択ID、音声の形式と長さ、各音声のハッシュを確認する。

### 選び方と音声の時間軸

選定条件は認識結果を見る前に固定した。まず話者と`context_id`で音声をまとめ、異なる本文を持つ2音声がそろった組を候補にする。NFKCと空白除去を行った本文が対象語から始まる組を文頭、それ以外を文中に分ける。

各話者の文頭・文中ごとに、`seed NUL speaker NUL position NUL context_id`のUTF-8文字列をSHA-256で順位付けし、最小の組を1組ずつ選ぶ。`NUL`は区切りのゼロバイト、`position`は`initial`または`medial`である。組の2音声を一緒に残すため、各話者4音声となる。Parquetの行順や認識結果で選択を変えない。[選定実装](../tools/benchmark_quality.py)を参照。

| 話者 | 文頭の組 | 文中の組 |
|---|---|---|
| `JP_S001` | `JP_S001_29`、`JP_S001_30` | `JP_S001_81`、`JP_S001_82` |
| `JP_S002` | `JP_S002_25`、`JP_S002_26` | `JP_S002_79`、`JP_S002_80` |
| `JP_S003` | `JP_S003_43`、`JP_S003_44` | `JP_S003_57`、`JP_S003_58` |
| `JP_S004` | `JP_S004_51`、`JP_S004_52` | `JP_S004_65`、`JP_S004_66` |
| `JP_S005` | `JP_S005_35`、`JP_S005_36` | `JP_S005_63`、`JP_S005_64` |
| `JP_S006` | `JP_S006_07`、`JP_S006_08` | `JP_S006_89`、`JP_S006_90` |
| `JP_S007` | `JP_S007_09`、`JP_S007_10` | `JP_S007_49`、`JP_S007_50` |
| `JP_S008` | `JP_S008_17`、`JP_S008_18` | `JP_S008_53`、`JP_S008_54` |
| `JP_S009` | `JP_S009_43`、`JP_S009_44` | `JP_S009_91`、`JP_S009_92` |
| `JP_S010` | `JP_S010_31`、`JP_S010_32` | `JP_S010_49`、`JP_S010_50` |

FFmpegで全文を変換し、先頭・末尾の無音、文中の間、時間原点を保持する。対象語の前後だけを切り出す処理、無音除去、音声の時間伸縮は行わない。各音声について、元のバイト列のSHA-256と変換後WAVのSHA-256、サンプル数、長さをmanifestに保存する。推論前後にも準備済み音声のハッシュを確認する。

### データの帰属とライセンス

データはHaitong Sun、Stephen McIntosh、Kwanghee Choi、Eunjung Yeo、Daisuke Saito、Nobuaki Minematsuによる *Prosodic ABX: A Language-Agnostic Method for Measuring Prosodic Contrast in Speech Representations*（2026、arXiv:2604.02102）に基づく。公開元は[HaitongSUN/prosodic-abx][prosodic-data]、原データのライセンスは[Creative Commons Attribution 4.0 International（CC BY 4.0）][cc-by]である。

今回加えた変更は上記40音声の選択と、全文音声の16 kHz・モノラル・PCM16への変換である。本文と対象語境界はデータセットの値を保持する。正規化した文字列は採点時に別途作り、元の正解本文も残す。

## 発話内容の評価

文字誤り率は`CER = (S + D + I) / N`とする。`S`は置換、`D`は削除、`I`は挿入、`N`は参照文字数。各音声の誤り数と参照文字数を全40件で合計してから割る。音声ごとのCERの単純平均は使わない。全文完全一致率は40音声を分母として別に集計する。定義は[採点実装](../asr2rpp/quality.py)に固定している。

### 正規化

参照本文と予測本文の両方に、順にNFKC、Unicodeの`casefold`、空白の除去、Unicode一般カテゴリ`P*`の句読点除去を適用する。文字の単位はUnicodeコードポイントである。記号、かな、漢字、表記の違いは残し、読みへの変換、同音語の統合、数字の読み替えはしない。例えば「着る」と「切る」の違いは文字誤りに含む。

採点時の正規化を適用しないraw CERも保存する。参照本文には語の区切りの空白が含まれるため、発話内容の比較では正規化CERと誤り内訳を確認し、raw CERは表記を含む補助指標として読む。使用したUnicodeデータベースのバージョンは採点JSONに記録する。[`normalize_text`と`align_characters`](../asr2rpp/quality.py)を参照。

### ASR本文と最終出力本文

| 指標 | 比較する予測本文 | 失敗時の扱い |
|---|---|---|
| `asr_cer` | nativeの全文ASR出力を優先し、取得できなければ整列前の正規化snapshotを使う | ASR本文を取得できない標本を空の予測とし、参照全文を削除として数える |
| `delivered_cer` | 最終JSONの細かな区間をアプリの規則で結合した本文 | 時刻付きエクスポートが失敗した標本を空の予測とし、参照全文を削除として数える |

`asr_status`と最終出力の`status`を別に保存する。例えば時刻の整列が拒否されても、同じ入力音声のSHAを持つ診断ファイルから有効なASR本文を取得できれば、`asr_cer`にはその本文を使う。一方、失敗した最終出力の`text`と`units`は空のままにする。これは本文が取得できた場合と、編集用の出力まで完成した場合を区別するためである。[本文の取得処理](../tools/benchmark_quality.py)を参照。

各レコードに`asr_text_source`、`native_asr_text`、`normalized_asr_text`、`final_text`と参照した出力ファイルを残す。失敗・欠測の標本を比較対象から消さない。両方のCERの分母には全40件の参照文字数が含まれる。

## タイムスタンプの評価

原データの対象語または短い表現の開始・終了時刻を正解とする。日本語のCohere出力はトークン片の境界なので、対象語が複数区間にまたがる場合も含めて、返却された境界をそのまま評価する。[audio.cppの仕様][audio-cohere]と[採点実装](../asr2rpp/quality.py)を参照。

### 対象語の両境界を取得できる条件

次のすべてを満たす標本で、対象語の開始・終了誤差を計算する。

1. 最終出力の`status`が`ok`である。
2. 正規化した参照全文と最終出力本文を文字単位で整列すると、対象語の全文字が予測中の連続した同一文字列に対応する。対象語内の置換・削除・挿入がある場合は、この条件を満たさない。
3. 正規化した最終出力本文と、各unitの本文を正規化して順に結合した文字列が一致する。
4. 対象語を覆うunitがすべて`word`または`token`であり、対象語の先頭と末尾がそれぞれunitの境界に一致する。
5. 得られた開始・終了時刻が逆転していない。

文字の対応は単位コストのLevenshtein整列で決める。同点の場合は対角、削除、挿入の順を優先し、文字列の末尾から復元する。時刻が近い出現を選ぶ処理は含めない。対象語の端がunitの内側に入る場合、文字数や区間長から時刻を補間しない。開始側だけ、または終了側だけを取得できた標本も、両境界の誤差集計には加えない。

Anime Whisperの標準VAD区間は`segment`なので、対象語の細かな境界をこの方法では評価できない。これは時刻が正しいことも、誤差が大きいことも示さない。評価可能な粒度が異なるため、以下の最初の出力区間の開始を別に比較する。

### 誤差・取得率・成功率

両境界を取得できた標本について、`予測時刻 − 正解時刻`をミリ秒で計算する。開始・終了ごとに絶対誤差の平均（MAE）、中央値（P50）、P95を出し、対象数を併記する。P50とP95は、昇順に並べた値の位置`(n − 1) × p`で線形補間する。標本別JSONには符号付き誤差も残す。

対象語の認識率、両境界の取得率、50・100・200 ms以内の成功率はいずれも全40標本を分母にする。「両境界の成功」は開始と終了の絶対誤差がともにしきい値以内であることとする。失敗、対象語の誤認識、境界を取得できない標本は成功件数に加えない。時刻が0件の場合のMAEやパーセンタイルは`null`とし、0 msとして表示しない。

取得できた標本だけのMAEが小さくても、取得できた割合が小さい場合がある。結果は対象数、取得率、全40件に対する成功率と合わせて読む。

### 共通する標本での比較

採点JSONは3構成すべての共通集合`common_eligible`と、各2構成の共通集合`pairs`を保存する。対象語の認識、両境界の取得、最初の出力区間の開始について、それぞれ同じIDの集合を作る。共通の両境界標本では開始・終了のMAE・P50・P95を、共通の開始時刻標本ではその開始誤差を再集計する。

構成ごとに取得できた標本が異なる場合、各構成のMAEだけを直接比較しない。両境界を返さない構成を含むと、3構成の共通集合が空になる場合がある。その場合は該当する2構成の共通集合を確認する。共通集合には成功した標本を選ぶ偏りが残るため、全40件に対する取得率・成功率も併記する。[`compare_quality`](../asr2rpp/quality.py)を参照。

### 最初の出力区間の開始

対象語が文頭にある20標本では、対象語の正解開始時刻を **first reference word onset（正解本文の最初の語の開始時刻）** として使う。これと、返却順で最初の、正規化後に文字が残るunitの`start`との差を測る。`segment`やVAD区間も対象にする。JSONの項目名は`utterance_onset`だが、発話全体の無音・息・非言語音を独立にアノテーションした正解ではない。

この指標は最初の出力境界の評価であり、語を正しく認識したことや、本文とunitの文字列が一致することを取得条件にしていない。誤った本文が返っていても開始時刻を比較できる場合があるため、「正しく認識した語の整列精度」とは呼ばない。

開始時刻の取得率と50・100・200 ms以内の成功率は20標本を分母にし、MAE・P50・P95は時刻を取得できた標本だけで計算する。最終出力の失敗は成功件数に含めない。文中の対象語を発話開始の正解に使わず、発話全体の終了精度も評価しない。`target_offset`は対象語の終了時刻であり、全文の終了境界を表していない。

### ばらつきの表示

採点スクリプトはseed `20261210`で話者単位のブートストラップを1,000回行い、2.5・97.5パーセンタイルによる95%区間を保存する。10話者を復元抽出し、選ばれた話者の4標本を一緒に再集計する。これにより同じ話者・最小対の音声を個別の独立標本として扱うことを避ける。

時刻が1件もない再標本では、そのMAEを区間計算から除き、有効な再標本数を`valid_resamples`に記録する。この区間は各構成の指標についての区間であり、方式間の差のpaired信頼区間や有意差検定ではない。小規模な話者・文の選定に条件付けたばらつきとして扱う。[ブートストラップ実装](../asr2rpp/quality.py)を参照。

## 解釈の制限

今回の40音声は、ピッチアクセントで意味が変わる最小対を含む短い読み上げ文である。漢字の同音語などの表記の正誤を評価に含むが、音韻の正しさや意味の同等性を別に採点していない。通常の会話を無作為に集めた大規模な日本語ASR評価とは分布が異なる。各モデルの学習データとの重複は確認できていない。

アニメ演技、叫び声、息や笑い声、雑音、音楽、複数話者、長尺録音の性能は今回の比較から判断できない。Anime Whisperはアニメ演技を主な対象とするが、今回は短い読み上げ文を採用した。元データの境界はMFAを人手で確認したもので、独立した複数人の境界一致度や注釈誤差の分布までは今回検証していない。[Anime Whisperのモデルカード][anime-card]と[Prosodic ABXの原著][prosodic-paper]を参照。

本結果は上記の変換済み重み、量子化、ネイティブ実行環境、デコード設定に対する結果となる。Pythonの公式モデルや別の量子化・GPUバックエンドで同じ精度になるとは限らない。Cohereの10 msという時刻分解能を実際の誤差の上限とみなさない。また、作者が別の音声・正規化・正解本文で公表したCERやalignerの評価値を、今回の値と同じ表の順位付けに使わない。[Anime Whisperの作者評価][anime-evaluation]、[Qwen3-ASR Technical Report][qwen-paper]、[Cohereモデルカード][cohere-card]を参照。

## 再現手順

以下は初回のaudio.cpp構成を再現するLinux向けの例である。Python 3.11以降、FFmpeg、Git、CMakeとC++ビルド環境を用意する。モデルの取得は明示的に行う。ネイティブ実行環境の前提は[当時の開発ガイド][baseline-development]も参照。

現在の`cohere-transcribe-2`はspeech.cppを使うため、記録された55ソースファイルと一致するcommit `4c9a5159ae20d1a95d0466db7623533c1b6f4f73`を別worktreeへ展開する。リポジトリのルートから次を実行し、以降の手順は同じ端末の新しいworktreeで続ける。`ASR2RPP_HOME`も専用の保存先へ向け、通常の保存先にある現行モデル定義と分ける。

```sh
git worktree add --detach ../ASR2RPP-audio-baseline 4c9a5159ae20d1a95d0466db7623533c1b6f4f73
cd ../ASR2RPP-audio-baseline
export ASR2RPP_HOME="$PWD/benchmark-data/runtime-home"
```

このworktreeの`cohere-transcribe-2`は`audio_cpp`のモデル定義である。現行のパッチ付きspeech.cppを再現する場合は[新しい検証資料の手順](validation/cohere-transcribe-2-speech-provider-20261210/README.md#同じ40音声で再推論する)を使う。

### 1. 依存とモデルを準備する

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[benchmark]'
.venv/bin/python tools/build_native.py whisper_cpp:cpu audio_cpp:cpu
.venv/bin/python -m asr2rpp.cli models install anime-whisper qwen-forced-aligner cohere-transcribe-2
```

### 2. 固定したParquetから40音声を準備する

```sh
mkdir -p benchmark-data
curl --fail --location --retry 3 \
  --output benchmark-data/japanese_pitch_accent.parquet \
  'https://huggingface.co/datasets/HaitongSUN/prosodic-abx/resolve/d607806619aba678030dac10ea086fb19347205a/japanese_pitch_accent/japanese_pitch_accent.parquet'
.venv/bin/python tools/benchmark_quality.py prepare \
  --parquet benchmark-data/japanese_pitch_accent.parquet \
  --output-dir benchmark-data/prepared \
  --ffmpeg ffmpeg \
  --seed 20261210
```

`prepared`は存在しないディレクトリを指定する。準備後の`manifest.json`には正解と選定・変換の記録が入る。音声、重み、実行結果をGit管理の対象に追加する必要はない。

### 3. 同じmanifestで3構成を実行する

```sh
.venv/bin/python tools/benchmark_quality.py run \
  --manifest benchmark-data/prepared/manifest.json \
  --output-dir benchmark-data/runs \
  --ffmpeg ffmpeg \
  --timeout-seconds 3600
```

構成ごとに`anime-vad/predictions.json`、`anime-qwen/predictions.json`、`cohere/predictions.json`と元の出力・診断ファイルを保存する。既存の実行ディレクトリには上書きしない。1構成ずつ実行する場合は`--system anime-vad`等を指定し、構成ごとに異なる出力ディレクトリを使う。既存の実行ファイルを指定する場合は`--whisper-exe`と`--audio-exe`を使用する。

`run`は失敗を含む場合に終了コード1を返すが、取得できた結果と各失敗行を`predictions.json`に保持する。タイムアウト時も各標本の完了・失敗を記録する。失敗した音声だけを評価から除かず、全構成の予測ファイルを次の採点に渡す。

### 4. 保存した結果を採点する

```sh
.venv/bin/python tools/score_asr_quality.py \
  benchmark-data/prepared/manifest.json \
  benchmark-data/runs/anime-vad/predictions.json \
  benchmark-data/runs/anime-qwen/predictions.json \
  benchmark-data/runs/cohere/predictions.json \
  --output benchmark-data/scores.json \
  --bootstrap-samples 1000 \
  --seed 20261210
```

採点は保存した本文と時刻だけを読み、音声認識を再実行しない。`scores.json`の本文誤り数、失敗・欠測ID、境界の取得条件、共通集合、有効な再標本数を確認して結果表を作る。[採点CLI](../tools/score_asr_quality.py)と[指標のテスト](../tests/test_quality.py)を参照。

## 出典

- [Prosodic ABXデータカード][prosodic-data]: 自然音声・合成音声の区別、列の定義、帰属、CC BY 4.0。
- [Prosodic ABX原著][prosodic-paper]: Sunほか（2026）、日本語収録と対象語境界の確認方法。
- [固定したParquet][prosodic-parquet]: 今回の音声・参照本文・参照境界の取得元。
- [Anime Whisperモデルカード][anime-card]、[作者評価][anime-evaluation]: 対象ドメインと公開評価の条件。
- [Qwen3-ASR公式実装][qwen-repo]、[Qwen3-ASR Technical Report][qwen-paper]: Forced Alignerと公表時刻評価の条件。
- [Cohere Transcribe 2公式モデルカード][cohere-card]、[audio.cpp v0.9.8のCohere実装資料][audio-cohere]: 本文モード、日本語のトークン片時刻、整列診断、時刻分解能。
- [実験準備・実行](../tools/benchmark_quality.py)、[採点](../asr2rpp/quality.py)、[実験ツールのテスト](../tests/test_benchmark_tools.py): 今回の再現可能な選定条件、記録形式、指標の定義。

[prosodic-data]: https://huggingface.co/datasets/HaitongSUN/prosodic-abx/blob/d607806619aba678030dac10ea086fb19347205a/README.md
[prosodic-paper]: https://arxiv.org/html/2604.02102v1
[prosodic-parquet]: https://huggingface.co/datasets/HaitongSUN/prosodic-abx/resolve/d607806619aba678030dac10ea086fb19347205a/japanese_pitch_accent/japanese_pitch_accent.parquet
[cc-by]: https://creativecommons.org/licenses/by/4.0/
[anime-card]: https://huggingface.co/litagin/anime-whisper
[anime-evaluation]: https://github.com/litagin02/anime-whisper/blob/main/evaluation.md
[qwen-repo]: https://github.com/QwenLM/Qwen3-ASR
[qwen-paper]: https://arxiv.org/html/2601.21337v1
[cohere-card]: https://huggingface.co/CohereLabs/cohere-transcribe-2.0
[audio-cohere]: https://github.com/0xShug0/audio.cpp/blob/v0.9.8/docs/models/cohere_asr2.md
[baseline-benchmark]: https://github.com/zkamiyama/ASR2RPP/blob/4c9a5159ae20d1a95d0466db7623533c1b6f4f73/tools/benchmark_quality.py
[baseline-anime]: https://github.com/zkamiyama/ASR2RPP/blob/4c9a5159ae20d1a95d0466db7623533c1b6f4f73/models/anime-whisper.toml
[baseline-qwen]: https://github.com/zkamiyama/ASR2RPP/blob/4c9a5159ae20d1a95d0466db7623533c1b6f4f73/models/qwen-forced-aligner.toml
[baseline-cohere]: https://github.com/zkamiyama/ASR2RPP/blob/4c9a5159ae20d1a95d0466db7623533c1b6f4f73/models/cohere-transcribe-2.toml
[baseline-vad]: https://github.com/zkamiyama/ASR2RPP/blob/4c9a5159ae20d1a95d0466db7623533c1b6f4f73/asr2rpp/vad.py
[baseline-versions]: https://github.com/zkamiyama/ASR2RPP/blob/4c9a5159ae20d1a95d0466db7623533c1b6f4f73/native/versions.json
[baseline-pyproject]: https://github.com/zkamiyama/ASR2RPP/blob/4c9a5159ae20d1a95d0466db7623533c1b6f4f73/pyproject.toml
[baseline-development]: https://github.com/zkamiyama/ASR2RPP/blob/4c9a5159ae20d1a95d0466db7623533c1b6f4f73/docs/development.md#native-builds
