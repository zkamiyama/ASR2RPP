import os
from pathlib import Path

import pytest

from asr2rpp.adapters import whisper_parameter_args, audio_session_args
from asr2rpp.catalog import Model
from asr2rpp.parameter_specs import specs_for


def test_native_parameter_mapping():
    args = whisper_parameter_args({
        "processors": 2,
        "gpu_device": 1,
        "beam_size": 7,
        "temperature": 0.2,
        "split_on_word": True,
        "flash_attn": False,
        "suppress_regex": r"\[.*?\]",
        "initial_prompt": "REAPER",
        "vad": True,
        "vad_threshold": 0.55,
    })
    assert args == [
        "-p", "2", "-dev", "1", "-bs", "7", "-tp", "0.2", "-sow",
        "-nfa", "--suppress-regex", r"\[.*?\]", "--prompt", "REAPER",
        "--vad", "-vt", "0.55",
    ]
    model = Model("d", "audio_cpp", "diar", {"path": "x"},
                  family="nemotron_3_diar")
    session = audio_session_args(model, {"graph_arena_mb": 512, "weight_type": "native"})
    assert session == [
        "--session-option", "nemotron_3_diar.graph_arena_mb=512",
        "--session-option", "nemotron_3_diar.weight_type=native",
    ]


def test_model_constraints_are_data_driven(tmp_path):
    definition = tmp_path / "derived.toml"
    definition.write_text(
        'runtime="whisper_cpp"\ntask="asr"\n'
        '[source]\npath="model.bin"\n'
        '[constraints]\ndisabled_parameters=["initial_prompt"]\n',
        encoding="utf-8",
    )
    from asr2rpp.catalog import load_catalog
    models, errors = load_catalog(tmp_path)
    assert not errors
    assert models["derived"].disabled_parameters == frozenset({"initial_prompt"})


def test_restored_cohere_settings_drop_obsolete_audio_parameters(tmp_path, monkeypatch):
    import json
    if not os.environ.get('QT_QPA_PLATFORM'):
        monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    pytest.importorskip('PySide6')
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from asr2rpp.gui_dcc import MainWindow
    monkeypatch.setenv('ASR2RPP_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('ASR2RPP_DISABLE_RUNTIME_BOOTSTRAP', '1')
    app = QApplication.instance() or QApplication([])
    prefs = QSettings(str(tmp_path / 'prefs.ini'), QSettings.Format.IniFormat)
    prefs.setValue('asr/model', 'cohere-transcribe-2')
    prefs.setValue('asr/parameters', json.dumps({'transcript_mode':'clean', 'max_tokens':512,
                                               'num_beams':2, 'audio_chunk_mode':'auto'}))
    prefs.setValue('runtime_default/audio_cpp', 'cpu')
    window = MainWindow(preferences=prefs)
    try:
        assert window.asr.model.currentData() == 'cohere-transcribe-2'
        assert window.asr.parameters == {'transcript_mode':'clean'}
        assert window.runtime_defaults['speech_cpp'] == 'cpu'
        window.asr.parameters['max_tokens'] = 1024
        window.reload_catalog()
        assert window.asr.parameters == {'transcript_mode':'clean'}
    finally:
        window.close()
        app.processEvents()


def test_anime_whisper_prompt_constraint_is_declared_in_toml():
    from pathlib import Path
    from asr2rpp.catalog import load_catalog
    models, errors = load_catalog(Path("models"))
    assert not errors
    anime = models["anime-whisper"]
    assert anime.disabled_parameters == frozenset({"initial_prompt", "carry_initial_prompt"})
    keys = {spec["key"] for spec in specs_for(anime)}
    assert "initial_prompt" not in keys
    assert "carry_initial_prompt" not in keys


def test_parameter_specs_surface_cpp_controls():
    whisper = Model("w", "whisper_cpp", "asr", {"path": "x"})
    keys = {x["key"] for x in specs_for(whisper)}
    assert {"beam_size", "best_of", "temperature", "temperature_inc",
            "no_speech_thold", "entropy_thold", "logprob_thold", "word_thold",
            "audio_ctx", "max_context", "max_len", "split_on_word",
            "no_fallback", "suppress_nst", "suppress_regex", "processors",
            "gpu_device", "flash_attn", "grammar", "grammar_rule",
            "grammar_penalty", "vad", "vad_model", "vad_threshold",
            "initial_prompt"} <= keys
    constrained = Model(
        "arbitrary-whisper-derivative", "whisper_cpp", "asr", {"path": "x"},
        constraints={"disabled_parameters": ["initial_prompt", "carry_initial_prompt"]},
    )
    constrained_keys = {x["key"] for x in specs_for(constrained)}
    assert "initial_prompt" not in constrained_keys
    assert "carry_initial_prompt" not in constrained_keys
    assert "initial_prompt" in keys
    prompt = next(spec for spec in specs_for(whisper) if spec["key"] == "initial_prompt")
    assert prompt["default"] == ""
    diar = Model("d", "audio_cpp", "diar", {"path": "x"}, family="nemotron_3_diar")
    qwen = Model("q", "audio_cpp", "align", {"path": "x"}, family="qwen3_forced_aligner")
    qwen_keys = {x["key"] for x in specs_for(qwen)}
    assert "clamp_timestamps_to_audio" in qwen_keys
    assert "session.weight_type" not in qwen_keys
    diar_keys = {x["key"] for x in specs_for(diar)}
    assert {"speaker_threshold", "speaker_min_frames", "speaker_pad_frames",
            "session.latency_profile", "session.graph_arena_mb",
            "session.weight_context_mb", "session.weight_type"} <= diar_keys


def test_ui_language_follows_host_locale_by_default():
    pytest.importorskip("PySide6")
    from asr2rpp.gui_dcc import detect_ui_language
    assert detect_ui_language("ja_JP") == "ja"
    assert detect_ui_language("ja-JP") == "ja"
    assert detect_ui_language("en_US") == "en"
    assert detect_ui_language("de_DE") == "en"


def test_builtin_display_name_ignores_stale_editable_toml_name():
    pytest.importorskip("PySide6")
    from asr2rpp.gui_dcc import model_text
    stale = Model(
        "anime-whisper", "whisper_cpp", "asr", {"path": "model.bin"},
        name="Anime Whisper · 実験的変換版",
        description="old user copy",
    )
    ja, _ = model_text(stale, "ja")
    en, _ = model_text(stale, "en")
    assert ja == "Anime Whisper"
    assert en == "Anime Whisper"


def test_dcc_gui_structure_and_screens(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    if "QT_QPA_PLATFORM" not in os.environ:
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("ASR2RPP_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ASR2RPP_DISABLE_RUNTIME_BOOTSTRAP", "1")
    monkeypatch.delenv("ASR2RPP_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("ASR2RPP_CACHE_DIR", raising=False)

    from PySide6.QtCore import Qt, QSettings
    from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea
    from asr2rpp.gui_dcc import MainWindow, ParameterDialog, PreferencesDialog, STYLE

    QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope,
                      str(tmp_path / "settings"))
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    saved = QSettings("ASR2RPP", "ASR2RPP")
    saved.setValue("ui/language", "ja")
    saved.sync()

    window = MainWindow()
    window.show()
    app.processEvents()

    assert window.windowTitle() == "ASR2RPP"
    from asr2rpp.platforms import preferred_gpu, backends
    assert window.runtime_defaults == {"whisper_cpp": preferred_gpu(), "audio_cpp": preferred_gpu(),
                                       "speech_cpp": preferred_gpu()}
    assert window.run_button.text() == "GO"
    assert isinstance(window.run_button, QPushButton)
    assert window.run_button.icon().isNull()
    assert window.run_button.height() == window.settings_button.height() == window.language_button.height()
    assert window.language_button.text() == ""
    assert window.run_button.height() <= 28
    assert window.asr.params.height() == window.asr.model.height()
    assert window.asr.language.edit.isReadOnly() is False
    assert window.asr.language.menu_button.icon().isNull() is False
    assert window.asr.model.isEditable() is False
    assert window.asr.device.isEditable() is False
    assert window.output_mode.currentData() == "same"
    assert window.output_path_row.isVisible() is False
    window.output_mode.setCurrentIndex(window.output_mode.findData("custom"))
    app.processEvents()
    assert window.output_path_row.isVisible() is True
    window.output_mode.setCurrentIndex(window.output_mode.findData("same"))
    assert window.asr.model.height() == window.asr.device.height() == window.asr.language.height()
    assert window.asr.model.height() <= 24
    assert not hasattr(window, "clip_start")
    assert "#1b1f24" in STYLE
    assert "font-family" not in STYLE
    assert "QComboBox::drop-down" in STYLE and "background: #15191e" in STYLE
    assert "QFrame#editablePreset" in STYLE
    assert window.preprocess.title.text() == "背景音除去"
    assert window.asr.title.text() == "音声認識"
    assert window.asr.model_label.text() == "モデル"
    assert window.asr.backend_label.text() == "実行環境"
    assert window.asr.language_label.text() == "言語"
    assert window.preprocess.reference_label.text() == "参照音声"
    labels = [
        window.preprocess.model_label, window.preprocess.backend_label,
        window.preprocess.language_label, window.preprocess.reference_label,
        window.asr.model_label, window.asr.backend_label, window.asr.language_label,
        window.align.model_label, window.align.backend_label, window.align.language_label,
        window.diar.model_label, window.diar.backend_label, window.output_location_label,
    ]
    for label in labels:
        assert label.width() >= label.fontMetrics().horizontalAdvance(label.text()) + 8
    assert window.run_log.isReadOnly()
    window.show_progress("copyable runtime line")
    assert "copyable runtime line" in window.run_log.toPlainText()
    inspector_scroll = window.findChild(QScrollArea, "inspectorScroll")
    assert inspector_scroll is not None
    assert inspector_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    window.asr.model.setCurrentIndex(window.asr.model.findData("whisper-base"))
    window.preprocess.toggle.setChecked(False)
    window.align.toggle.setChecked(False)
    window.diar.toggle.setChecked(False)
    app.processEvents()
    assert not window.preprocess.body.isVisible()
    assert not window.align.body.isVisible()
    assert not window.diar.body.isVisible()
    window.align.toggle.setChecked(True)
    app.processEvents()
    assert window.align.body.isVisible()
    window.align.toggle.setChecked(False)
    app.processEvents()
    visible_buttons = [button.text() for button in window.findChildren(QPushButton)]
    assert "キューを実行" not in visible_buttons
    assert "選択モデルを準備" not in visible_buttons

    sample = tmp_path / "meeting.wav"
    sample.write_bytes(b"x")
    window.add_paths([str(sample)])
    assert len(window.entries) == 1
    assert window.run_button.isEnabled()

    anime_index = window.asr.model.findData("anime-whisper")
    whisper_index = window.asr.model.findData("whisper-base")
    if anime_index >= 0 and whisper_index >= 0:
        window.asr.model.setCurrentIndex(whisper_index)
        window.asr.parameters = {"initial_prompt": "stale", "beam_size": 7}
        window.asr.model.setCurrentIndex(anime_index)
        assert "initial_prompt" not in window.asr.parameters
        assert window.asr.parameters.get("beam_size") == 7

    anime_model = window.catalog.get("anime-whisper")
    whisper_model = window.catalog.get("whisper-base")
    if anime_model and whisper_model:
        anime_params = ParameterDialog(anime_model, {}, "ja", window)
        assert "initial_prompt" not in anime_params.controls
        assert "carry_initial_prompt" not in anime_params.controls
        anime_params.close()
        whisper_params = ParameterDialog(whisper_model, {}, "ja", window)
        assert "initial_prompt" in whisper_params.controls
        assert whisper_params.controls["initial_prompt"][0].text() == ""
        whisper_params.close()

    for panel in (window.preprocess, window.asr, window.align, window.diar):
        devices = [panel.device.itemData(i) for i in range(panel.device.count())]
        assert devices == ["default", *backends()]

    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    window.grab().save(str(reports / "gui-dcc-ja.png"))

    window.toggle_language()
    app.processEvents()
    assert window.ui_lang == "en"
    assert window.table.horizontalHeaderItem(0).text() == "Input"
    assert window.table.item(0, 1).text() == "Queued"
    model_labels = [window.asr.model.itemText(i) for i in range(window.asr.model.count())]
    assert all("実験的" not in x and "Experimental" not in x and "軽量" not in x and "Lightweight" not in x for x in model_labels)
    assert window.asr.model_label.text() == "MODEL"
    assert window.asr.backend_label.text() == "BACKEND"
    assert window.asr.language_label.text() == "LANG"
    assert window.preprocess.reference_label.text() == "REFERENCE"
    assert window.preprocess.reference.itemText(0) == "Original"
    window.grab().save(str(reports / "gui-dcc-en.png"))

    dialog = PreferencesDialog(window)
    dialog.show()
    app.processEvents()
    assert dialog.nav.count() == 5
    assert dialog.model_dir.placeholderText()
    assert dialog.temp_dir.placeholderText()
    assert [dialog.whisper_backend.itemData(i) for i in range(dialog.whisper_backend.count())] == list(backends())
    assert [dialog.audio_backend.itemData(i) for i in range(dialog.audio_backend.count())] == list(backends())
    assert [dialog.speech_backend.itemData(i) for i in range(dialog.speech_backend.count())] == list(backends())
    dialog.grab().save(str(reports / "settings-dcc.png"))
    dialog.close()
    window.close()
    app.processEvents()
