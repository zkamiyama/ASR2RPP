## ASR2RPP 0.5.0

### 新機能・修正

- 音声認識モデルに **Cohere Transcribe 2.0（2B、Q8 GGUF）** を追加しました。モデル一覧では1項目だけ表示し、実行には `speech_cpp` providerを使います。初回のモデル取得は約2.29 GBです。
- 日本語・中国語の文字がUTF-8のバイトトークンに分割されたとき、タイムスタンプ付与の対象から抜ける不具合に対応しました。speech.cpp v0.15.0の前処理にパッチを適用し、文字を復元してからCTCで時刻を推定します。隣接するトークンの時刻を補間する修正ではありません。
- Cohereのnativeタイムスタンプ、VADによる発話区間、Qwen Forced Alignerによる整列を選べます。既定のASRは従来どおりAnime Whisper／jaです。
- audio.cpp v0.9.8、whisper.cpp v1.9.6、PySide6 6.11.3、sherpa-onnx 2.0.4、オプションのCTranslate2 4.9.2などへ依存を更新しました。

### 精度と検証範囲

公開データの日本語読み上げ40音声で、修正前に時刻が欠けていた8種類の漢字（11出現）すべてに独立した区間が付きました。パッチ適用後のCohereはRPP・OTIO・JSONの全40件を書き出せました。文字誤り率はAnime Whisperが6.95%、Cohereが7.85%です。正解の対象語の両端が100 ms以内だった音声は、Anime Whisper＋Qwenが15/40件、修正後Cohereが21/40件でした。これは短い自然読み上げ音声のLinux CPUでの結果であり、長尺音声、アニメ演技、雑音下の性能やGPU上の精度を保証しません。

[実測結果と再現手順](https://github.com/zkamiyama/ASR2RPP/tree/main/docs/validation/cohere-transcribe-2-speech-provider-20261210) · [原因と修正内容](https://github.com/zkamiyama/ASR2RPP/blob/main/docs/cohere-transcribe-2-timestamp-diagnosis.md) · [使い方](https://github.com/zkamiyama/ASR2RPP/blob/main/docs/cohere-transcribe-2.md)

配布版はWindowsのCIテストとWindows・macOSの配布ジョブの成功を条件に、ZIPのcommit・バージョン・SHA-256を照合して公開します。Windows実機での全22モデル推論は必須にせず、CohereのGPU推論は未評価です。

### インストール

OSに合うZIPを新しいフォルダーに全展開し、ASR2RPP.exe / ASR2RPP.appを起動します。Windows x64（AVX2、CPU/Vulkan）とApple Silicon（macOS 14以降、CPU/Metal）向けです。Windows版は未署名、macOS版はad-hoc署名・未公証です。モデルの重みと未導入のFFmpegは別途取得します。音声は書き出しに埋め込まず参照するため、素材ファイルは同じ場所に置いてください。

English: Adds Cohere Transcribe 2.0 via a patched speech.cpp provider, fixes missing timestamps for UTF-8 byte-fallback characters, and updates native and Python dependencies. Anime Whisper remains the default ASR. Extract the complete ZIP before launching; model weights are downloaded separately.
