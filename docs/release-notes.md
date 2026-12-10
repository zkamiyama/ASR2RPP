## ASR2RPP 0.6.0

### 新機能・修正

- Cohere Transcribe 2（2B Q8）をGUI・CLIの初期ASRに変更しました。初期言語は日本語です。保存済みのモデル・言語設定は維持し、Anime Whisperも引き続き選べます。
- Cohereで異常な反復を検出した場合、該当する音声区間のデコードを打ち切り、温度と乱数シードを変えて最大9回再試行します。通常の区間はgreedy decodingのまま処理します。
- 全試行に失敗したときは、最初のgreedy結果の反復末尾を1周期に縮約してCTC整列を試みます。整列できた場合は `repetition_truncated` として出力し、発話が欠落している可能性を警告します。整列できない結果に時刻を補うことはありません。
- モデルパラメーターの「異常ループからの自動復旧」（`temperature_fallback`）でON/OFFを切り替えられます。Cohereの同梱TOMLでは既定でONです。v0.5.0のUTF-8 byte fallback修正も維持しています。

### 検証範囲

通常音声でON/OFFの本文と時刻が一致すること、異常反復からの復旧、全試行失敗時の警告付き出力、既存の設定の保持を確認しました。反復検出やCTC整列の成立は、認識内容と時刻の正しさを保証するものではありません。音声条件によっては別のモデルや強制アライメントが適しています。

Windows・macOSの配布CIと、公開するZIPのバージョン・commit・SHA-256の照合を公開条件とします。全モデルの実機推論やCohereのGPU上の精度は検証範囲に含みません。配布物の検証記録は `VALIDATION-CI.json` を参照してください。

### インストール

OSに合うZIPを新しいフォルダーに全展開して起動してください。Windows x64（AVX2、CPU/Vulkan）およびApple Silicon（macOS 14以降、CPU/Metal）向けです。Windows版は未署名、macOS版はad-hoc署名・未公証です。モデルの重みと未導入のFFmpegは別途取得します。Cohereの初回モデル取得は約2.29 GBです。

English: Makes Cohere Transcribe 2 the first-run ASR and adds optional, bounded temperature/seed fallback for repetitive decoding, with explicitly warned partial recovery when all retries fail. Saved settings and other models are preserved. Extract the complete ZIP; model weights are downloaded separately.
