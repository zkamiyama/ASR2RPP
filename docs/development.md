# Development and upstream maintenance

[User guide](../README.md) · [日本語](../README.ja.md) · [Customization](provider-models.md)

## Source setup

Use Python 3.11+ (CI uses 3.12):

```sh
python -m pip install -e '.[dev,workers]'
python -m pytest tests
python launcher.py
```

Source execution needs FFmpeg and built native runtimes. `workers` installs CPU sherpa-onnx. `faster` is an optional developer extra, excluded from standard packages. Python, Qt, NumPy, safetensors and OTIO are included in portable packages; build toolchains are not end-user requirements.

## Native builds

[native/versions.json](../native/versions.json) pins whisper.cpp, speech.cpp and audio.cpp revisions, the compiled audio.cpp families, and any declared local patches. speech.cpp is based on v0.15.0 at `13bb86b506776965308efc64808303d2fdc37cb7`, with its pinned ggml submodule and [the Cohere UTF-8 preprocessing patch](../native/patches/speech-cpp-cohere-byte-fallback.patch). Ordinary Whisper uses stock `whisper-cli`; bounded regions use our public `whisper.h` API helper. The old CLI text-patching script is removed.

Before compiling, the builder checks each declared patch's SHA-256. It accepts a clean upstream checkout or a working tree containing exactly the declared patch set, so a second CPU/GPU build does not apply the same patch twice. For the patched speech.cpp source, it rejects staged changes, other tracked-source changes, and untracked files that Git does not ignore. A patch hash mismatch or an unexpected source diff stops the build. Whisper and audio.cpp retain the existing checks for staged and tracked-source changes; Whisper's sample-fixture handling remains in place.

Windows: use an x64 MSVC Developer Command Prompt with CMake and Vulkan SDK:

```text
python tools/build_native.py whisper_cpp:cpu whisper_cpp:vulkan audio_cpp:cpu audio_cpp:vulkan speech_cpp:cpu speech_cpp:vulkan
python tools/package_windows.py
```

The native Windows build requires `/utf-8` for upstream CJK prompt literals and `/EHsc` for C++ exception unwinding. Apple Silicon requires Xcode/Metal, CMake and Ninja:

```sh
python tools/build_native.py whisper_cpp:cpu whisper_cpp:metal audio_cpp:cpu audio_cpp:metal speech_cpp:cpu speech_cpp:metal
python tools/package_macos.py
```

Mac targets arm64/macOS 14+, embeds Metal resources, audits library dependencies and ad-hoc signs the complete app. It is not notarized. Do not change resources after signing.

For a Linux CPU development build, run `python tools/build_native.py whisper_cpp:cpu audio_cpp:cpu speech_cpp:cpu`. Building a backend is separate from validating recognition and timing on that backend.

Build manifests record the upstream commit, submodule commits, build-recipe hash, flags and every packaged file hash. A patched build also records `patches` with paths and SHA-256 values, `upstream_modified: true` and `upstream_diff_sha256`. The runtime pack contains the actual patch files under `patches/`, plus the licenses and notices. These fields distinguish the ASR2RPP build from an unmodified upstream release.

Verified-cache reuse is opt-in with `ASR2RPP_REUSE_VERIFIED_NATIVE=1`. Reuse requires the same repository, commit, backend, build-recipe hash and declared patch list; patch files and all manifest-tracked runtime files must match their hashes. A patched cache must also retain its modified-source marker and source-diff hash. Otherwise the builder follows the normal build path. Changing a declared patch changes the recipe and prevents reuse of a runtime built with different patch bytes.

Packaging explicitly selects whisper.cpp, speech.cpp and audio.cpp CPU/Vulkan or CPU/Metal packs plus the CPU worker. It rejects CUDA/CT2 dependencies and excludes fonts, model weights and FFmpeg. Licenses are retained. The `speech_cpp` provider currently exposes only the `cohere-transcribe` family even though the upstream CLI includes other families; a custom TOML does not extend the application's provider implementation.

## Code boundaries

`providers.py` and worker contracts isolate native inference. Model TOML describes assets, capabilities and defaults; it cannot execute arbitrary code or implement an unknown architecture. User timing policy is independent of model definitions.

`export_timeline.py` owns positions, reference origins, speaker lanes and the muted ORIGINAL track. `rpp_export.py` and `otio_export.py` serialize the same timeline. `outputs.py` owns versioned JSON, stage history and exclusive multi-format writes. `gui_formats.py` owns chip interaction; `gui_theme.py` contains style/localization separate from behavior. CLI `convert` reuses exporters without model loading.

Keep fine timestamps through speaker assignment; group editable clips last. Preserve native result data and distinguish timing methods. Separate individual result failures from process failures. The obsolete queue parameter/chunk helpers and one-off CUDA delivery workflow are removed; batching tests target the actual implementation.

## Tests

```sh
python -m pytest tests
cmake -S native -B build/pcm-tests -DCMAKE_BUILD_TYPE=Release
cmake --build build/pcm-tests --config Release
ctest --test-dir build/pcm-tests -C Release --output-on-failure
```

Assertions stay enabled in native Release tests. The application CI builds both OS packages, runs frozen GUI cancellation/restart tests and reads OTIO outputs through the official core. `tools/smoke_outputs.py` checks three-format agreement, mute, gaps, overlaps, offsets, JSON replay, individual format selection and empty-selection rejection. Mac additionally verifies a relocated copy of the exact signed ZIP.

Metal availability is measured. Missing GPU features are explicit skipped cases, not successes; `ASR2RPP_REQUIRE_METAL_GPU=1` makes skips fail on hardware runners. A virtual Metal result does not certify every model on a physical Mac.

## Real-model validation

Use public or synthetic fixtures on an authorized computer:

```text
python tools/validate_catalog.py --package PATH_TO_APP --fixture-ja JA.wav --fixture-en EN.wav --report NEW_REPORT_DIRECTORY --weights-dir WEIGHTS_DIRECTORY --ffmpeg PATH_TO_FFMPEG --device vulkan --install
```

For optional physical Windows validation, also pass `--archive EXACT_PACKAGE.zip --physical-hardware --hardware "observed computer and GPU"`. The validator compares the extracted package version with the exact ZIP and records the actual platform; source runs and CI cannot assert physical frozen-package acceptance. Keep the original ZIP unchanged. This hardware validation is separate from the CI-based publication requirements below.

Use `--source-root REPO` instead of `--package` for developer validation. `--models ID ID` limits selection; otherwise all bundled definitions run. `--install` can download many gigabytes. Reports must distinguish source/frozen execution, CPU/physical GPU and model-quality evaluation. Nonempty results and valid output structure are functional evidence, not WER/CER or long-recording certification.

## Updates and releases

Change the appropriate source revision/family list or TOML, rebuild, inspect capabilities, run unit/PCM checks and relevant real-model cases. The public API eliminates CLI text-patching, not all compatibility work.

Build and release are separate decisions. Before publishing, verify Windows CI tests and both Windows/macOS package jobs, then inspect exact ZIP contents, embedded commit/version and SHA-256. The publisher requires a completed, successful `app.yml` run on `main` (`push` or `workflow_dispatch`), with all four jobs (`test`, `windows`, `macos-arm64` and `linux-native`) successful. Physical Windows testing and inference with every catalog model are optional. Do not substitute older model or runtime results. Never overwrite a released asset with different bytes under the same version.

Release approval schema v3 binds the tag to `docs/validation/ci-X.Y.Z.json`, all expected bundled model IDs and definition hashes, exact source/package hashes, and successful Windows/macOS jobs. The evidence records `validation_mode: "ci-package"`, `physical_hardware: false` and `full_catalog_inference: false`. Model definition hashes identify what the package contains; they do not claim that every model ran inference. Publish this evidence as `VALIDATION-CI.json`, including skipped tests and GPU limitations. Update `release-ready.json` only after the candidate artifacts and their CI results are verified.

Historical schema-v2 evidence retains physical Windows acceptance and requires every catalog case to pass without skips. The 30B default-off case uses independent VAD windows and Qwen alignment, not the known-failing experimental native timing path. Historical v0.3.0 schema-v1 evidence remains available only for that release. These historical records are not evidence for a new CI-verified package.

[Model catalog](models.md) · [Output specification](outputs.md) · [Historical performance](performance.md) · [Implementation records](implementation-stages.md)
