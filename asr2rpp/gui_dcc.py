"""Compact DCC-style desktop UI for ASR2RPP.

The shell is intentionally workflow-first: queue on the left, processing inspector on
the right, one status/action bar at the bottom. Explanatory prose lives in tooltips.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import threading
import tomllib

from PySide6.QtCore import Qt, QThread, Signal, QSettings, QUrl, QSize, QLocale, QTimer
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QPainter, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QCheckBox, QComboBox, QDialog,
    QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMainWindow,
    QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
    QSizePolicy, QSpinBox, QDoubleSpinBox, QSplitter, QStackedWidget, QTableWidget,
    QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from .catalog import (
    Cancelled, assets_root, cache_root, data_root, load_catalog, model_directory,
    resolve_model, weights_root, custom_model_directory, checkpoint, DEFAULT_ASR_MODEL,
)
from .run_state import RETRYABLE, TERMINAL, RunLedger
from .pipeline import MEDIA_EXTENSIONS, Stage
from .preprocessing import Settings, run_job
from .queue_runner import run_queue
from .gui_formats import FormatSelector
from .outputs import validate_formats
from .parameter_specs import specs_for
from .platforms import backends, preferred_gpu, validate_backend
from .timing import TimingSettings, plan_for as timing_plan_for
from .adapters import executable as runtime_executable, ffmpeg_path


from .gui_theme import STYLE, TEXT, MODEL_TEXT

def model_text(model, lang: str) -> tuple[str, str]:
    localized = MODEL_TEXT.get(model.id, {}).get(lang)
    if localized:
        return localized
    return model.label, model.description or model.id


def icon(name: str) -> QIcon:
    return QIcon(str(assets_root() / "assets" / "icons" / f"{name}.svg"))


def detect_ui_language(system_name: str | None = None) -> str:
    """Use Japanese only for a Japanese host locale; otherwise default to English."""
    name = system_name if system_name is not None else QLocale.system().name()
    return "ja" if str(name).lower().replace("-", "_").startswith("ja") else "en"


def default_storage_hint(kind: str) -> str:
    if sys.platform == "win32":
        return rf"%LOCALAPPDATA%\ASR2RPP\{kind}"
    return str(data_root() / kind)


class QueueTable(QTableWidget):
    filesDropped = Signal(list)

    def __init__(self):
        super().__init__(0, 4)
        self.placeholder = ""
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.verticalHeader().hide()
        self.setShowGrid(False)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.filesDropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.rowCount() == 0 and self.placeholder:
            painter = QPainter(self.viewport())
            painter.setPen(QColor("#707b88"))
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)



class EditablePresetField(QFrame):
    """Free text plus an explicit preset menu, avoiding ambiguous editable combos."""
    currentTextChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("editablePreset")
        self._presets = []
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.edit = QLineEdit()
        self.edit.textChanged.connect(self.currentTextChanged)
        row.addWidget(self.edit, 1)
        self.menu_button = QToolButton()
        self.menu_button.setIcon(icon("arrow_drop_down"))
        self.menu_button.setIconSize(QSize(14, 14))
        self.menu_button.clicked.connect(self._show_menu)
        row.addWidget(self.menu_button)
        self.setFixedHeight(20)

    def setPresets(self, values):
        seen = set()
        self._presets = []
        for value in values:
            value = str(value)
            if value and value not in seen:
                seen.add(value)
                self._presets.append(value)

    def _show_menu(self):
        menu = QMenu(self)
        for value in self._presets:
            action = menu.addAction(value)
            action.triggered.connect(lambda checked=False, v=value: self.setCurrentText(v))
        if menu.actions():
            menu.exec(self.menu_button.mapToGlobal(self.menu_button.rect().bottomLeft()))

    def currentText(self):
        return self.edit.text()

    def setCurrentText(self, value):
        self.edit.setText(str(value or ""))

    def setToolTip(self, text):
        super().setToolTip(text)
        self.edit.setToolTip(text)
        self.menu_button.setToolTip(text)

def _param_value(widget, spec):
    kind = spec["type"]
    if kind == "bool":
        return widget.isChecked()
    if kind == "int":
        return widget.value()
    if kind == "float":
        return widget.value()
    if kind == "enum":
        return widget.currentData()
    return widget.text()


def _set_param_value(widget, spec, value):
    kind = spec["type"]
    if kind == "bool":
        widget.setChecked(bool(value))
    elif kind in {"int", "float"}:
        widget.setValue(value)
    elif kind == "enum":
        index = widget.findData(value)
        widget.setCurrentIndex(max(0, index))
    else:
        widget.setText(str(value or ""))


from .inference_policy import policy_for, policy_notice, ui_parameters


class ParameterDialog(QDialog):
    def __init__(self, model, parameters: dict, ui_lang: str, parent=None):
        super().__init__(parent)
        self.model = model
        self.parameters = ui_parameters(model, parameters)
        self.ui_lang = ui_lang
        self.specs = specs_for(model)
        self.controls = {}
        self.setWindowTitle(f"{model_text(model, ui_lang)[0]} — {TEXT[ui_lang]['parameters']}")
        self.resize(520, 480)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        form = QFormLayout(body)
        form.setContentsMargins(6, 6, 6, 6)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(4)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        for spec in self.specs:
            current = self.parameters.get(spec["key"], spec.get("default"))
            kind = spec["type"]
            if kind == "bool":
                control = QCheckBox()
            elif kind == "int":
                control = QSpinBox()
                control.setRange(int(spec.get("min", -2147483647)), int(spec.get("max", 2147483647)))
                if spec.get("suffix"):
                    control.setSuffix(spec["suffix"])
            elif kind == "float":
                control = QDoubleSpinBox()
                control.setDecimals(4)
                control.setRange(float(spec.get("min", -1e9)), float(spec.get("max", 1e9)))
                control.setSingleStep(float(spec.get("step", 0.1)))
                if spec.get("suffix"):
                    control.setSuffix(spec["suffix"])
            elif kind == "enum":
                control = QComboBox()
                for value in spec["values"]:
                    control.addItem(str(value), value)
            else:
                control = QLineEdit()
            _set_param_value(control, spec, current)
            control.setEnabled(not spec.get("locked", False))
            control.setToolTip(spec.get("tip_" + ui_lang, spec.get("tip_en", "")))
            label = QLabel(spec.get(ui_lang, spec.get("en", spec["key"])))
            label.setToolTip(control.toolTip())
            form.addRow(label, control)
            self.controls[spec["key"]] = (control, spec)

        notice = policy_notice(model, ui_lang)
        if notice:
            text = QLabel(notice)
            text.setWordWrap(True)
            form.insertRow(0, text)
        if not self.specs:
            empty = QLabel(TEXT[ui_lang]["no_params"])
            empty.setObjectName("muted")
            empty.setWordWrap(True)
            form.addRow(empty)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        buttons = QHBoxLayout()
        reset = QPushButton(TEXT[ui_lang]["reset"])
        reset.clicked.connect(self.reset_defaults)
        buttons.addWidget(reset)
        buttons.addStretch()
        cancel = QPushButton(TEXT[ui_lang]["cancel"])
        apply = QPushButton(TEXT[ui_lang]["apply"])
        cancel.clicked.connect(self.reject)
        apply.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(apply)
        outer.addLayout(buttons)

    def reset_defaults(self):
        for _key, (widget, spec) in self.controls.items():
            _set_param_value(widget, spec, spec.get("default"))

    def result_parameters(self) -> dict:
        result = {}
        known = {spec["key"] for spec in self.specs}
        # Preserve unknown options from hand-edited preferences/custom model definitions.
        disabled = self.model.disabled_parameters
        for key, value in self.parameters.items():
            if key not in known and key not in disabled:
                result[key] = value
        for key, (widget, spec) in self.controls.items():
            value = _param_value(widget, spec)
            if value != spec.get("default"):
                result[key] = value
        return result


class StagePanel(QFrame):
    changed = Signal()

    def __init__(self, task: str, optional: bool, ui_lang: str):
        super().__init__()
        self.task = task
        self.optional = optional
        self.ui_lang = ui_lang
        self.catalog = {}
        self.parameters = {}
        self.setObjectName("stage")

        root = QVBoxLayout(self)
        root.setContentsMargins(5, 3, 5, 4)
        root.setSpacing(2)

        head = QHBoxLayout()
        self.title = QLabel()
        self.title.setObjectName("section")
        head.addWidget(self.title)
        head.addStretch()
        if optional:
            self.toggle = QToolButton()
            self.toggle.setObjectName("stageToggle")
            self.toggle.setCheckable(True)
            self.toggle.setChecked(False)
            self.toggle.toggled.connect(self._sync_enabled)
            head.addWidget(self.toggle)
        else:
            self.toggle = None
        root.addLayout(head)

        self.body = QWidget()
        self.body.setObjectName("stageBody")
        grid = QGridLayout(self.body)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(2)
        grid.setColumnStretch(1, 1)
        grid.setColumnMinimumWidth(2, 20)

        self.model_label = QLabel()
        self.model_label.setObjectName("muted")
        self.model = QComboBox()
        self.model.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.model.setFixedHeight(20)
        self.model.currentIndexChanged.connect(self._model_changed)
        self.params = QToolButton()
        self.params.setObjectName("iconButton")
        self.params.setIcon(icon("tune"))
        self.params.setIconSize(QSize(13, 13))
        self.params.setFixedSize(20, 20)
        self.params.clicked.connect(self.edit_parameters)
        grid.addWidget(self.model_label, 0, 0)
        grid.addWidget(self.model, 0, 1)
        grid.addWidget(self.params, 0, 2)

        self.backend_label = QLabel()
        self.backend_label.setObjectName("muted")
        self.device = QComboBox()
        self.device.setFixedHeight(20)
        grid.addWidget(self.backend_label, 1, 0)
        grid.addWidget(self.device, 1, 1, 1, 2)

        self.language_label = QLabel()
        self.language_label.setObjectName("muted")
        self.language = EditablePresetField()
        self.language.setToolTip("Free input. Use the arrow for common runtime language values.")
        self.language.setPresets(("auto", "ja", "ja-JP", "en", "en-US", "Japanese", "English"))
        grid.addWidget(self.language_label, 2, 0)
        grid.addWidget(self.language, 2, 1, 1, 2)

        self.reference_label = QLabel()
        self.reference_label.setObjectName("muted")
        self.reference = QComboBox()
        self.reference.setFixedHeight(20)
        self.reference.addItem("Original", "original")
        self.reference.addItem("Processed", "processed")
        self.reference.currentIndexChanged.connect(self.changed)
        grid.addWidget(self.reference_label, 3, 0)
        grid.addWidget(self.reference, 3, 1, 1, 2)

        if task == "diar":
            self.language_label.hide()
            self.language.hide()
        if task != "sep":
            self.reference_label.hide()
            self.reference.hide()

        root.addWidget(self.body)
        self.policy_label = QLabel()
        self.policy_label.setWordWrap(True)
        self.policy_label.setObjectName("muted")
        self.policy_label.hide()
        root.addWidget(self.policy_label)
        self.device.currentIndexChanged.connect(self.changed)
        self.language.currentTextChanged.connect(self.changed)
        self.apply_language(ui_lang)
        self._sync_enabled()

    def enabled_stage(self):
        return True if not self.optional else self.toggle.isChecked()

    def _sync_enabled(self):
        enabled = self.enabled_stage()
        self.body.setEnabled(enabled)
        # Optional stages collapse to a single header row while disabled.
        # This keeps the inspector dense like a DCC properties panel instead
        # of reserving disabled-form space.
        if self.optional:
            self.body.setVisible(enabled)
        self.setProperty("disabledStage", not enabled)
        self.style().unpolish(self)
        self.style().polish(self)
        if self.toggle:
            self.toggle.setText("ON" if enabled else "OFF")
        self.changed.emit()

    def set_catalog(self, catalog):
        selected = self.model.currentData()
        self.catalog = catalog
        self.model.blockSignals(True)
        self.model.clear()
        for model in catalog.values():
            if model.task == self.task:
                label, description = model_text(model, self.ui_lang)
                self.model.addItem(label, model.id)
                index = self.model.count() - 1
                source = str(model.definition) if model.definition else ""
                self.model.setItemData(index, description + ("\nTOML: " + source if source else ""), Qt.ItemDataRole.ToolTipRole)
        if selected:
            # A removed/broken selected model must not become a different model.
            self.model.setCurrentIndex(self.model.findData(selected))
        elif self.model.count():
            preferred = self.model.findData(DEFAULT_ASR_MODEL) if self.task == 'asr' else -1
            self.model.setCurrentIndex(preferred if preferred >= 0 else 0)
        self.model.blockSignals(False)
        self._model_changed()

    def _model_changed(self):
        self.policy_label.clear()
        self.policy_label.hide()
        model = self.catalog.get(self.model.currentData())
        if model:
            self.restore_parameters(self.parameters)
            self.model.setToolTip("TOML: " + str(model.definition or ""))
            self.policy_label.setText(policy_notice(model, self.ui_lang))
            self.policy_label.setVisible(bool(self.policy_label.text()))
            default_language = str(model.defaults.get("language", "ja"))
            presets = [default_language, "auto", "ja", "ja-JP", "en", "en-US"]
            if model.family == "qwen3_forced_aligner":
                presets += ["Japanese", "English"]
            self.language.setPresets(presets)
            self.language.setCurrentText(default_language)
        self.changed.emit()

    def restore_parameters(self, parameters):
        """Restore only controls declared by the currently selected model."""
        model = self.catalog.get(self.model.currentData())
        if model is None:
            self.parameters = {}
            return
        allowed = {spec['key'] for spec in specs_for(model)}
        self.parameters = ui_parameters(model, {key:value for key,value in parameters.items() if key in allowed})

    def apply_language(self, lang):
        self.ui_lang = lang
        tr = TEXT[lang]
        self.title.setText(tr[self.task])
        self.model_label.setText(tr["model"])
        self.backend_label.setText(tr["backend"])
        self.language_label.setText(tr["language"])
        self.reference_label.setText(tr["rpp_audio"])
        selected_ref = self.reference.currentData()
        self.reference.blockSignals(True)
        self.reference.clear()
        self.reference.addItem(tr["original"], "original")
        self.reference.addItem(tr["processed"], "processed")
        idx = self.reference.findData(selected_ref)
        self.reference.setCurrentIndex(max(0, idx))
        self.reference.blockSignals(False)
        for i in range(self.model.count()):
            model = self.catalog.get(self.model.itemData(i))
            if model:
                label, description = model_text(model, lang)
                self.model.setItemText(i, label)
                self.model.setItemData(i, description, Qt.ItemDataRole.ToolTipRole)
        self.params.setToolTip(tr["parameters"])
        model = self.catalog.get(self.model.currentData())
        if model:
            self.policy_label.setText(policy_notice(model, lang))
            self.policy_label.setVisible(bool(self.policy_label.text()))
        selected = self.device.currentData()
        self.device.blockSignals(True)
        self.device.clear()
        self.device.addItem(tr["default"], "default")
        for device in backends():
            self.device.addItem({'auto':'Auto', 'cpu':'CPU', 'vulkan':'Vulkan', 'metal':'Metal', 'cuda':'CUDA'}[device], device)
        if selected:
            idx = self.device.findData(selected)
            if idx >= 0:
                self.device.setCurrentIndex(idx)
        self.device.blockSignals(False)
        if self.toggle:
            self.toggle.setToolTip(self.title.text())
        self.changed.emit()

    def edit_parameters(self):
        model = self.catalog.get(self.model.currentData())
        if not model:
            return
        dialog = ParameterDialog(model, self.parameters, self.ui_lang, self)
        if dialog.exec():
            self.parameters = dialog.result_parameters()
            self.changed.emit()

    def stage(self, runtime_paths, threads, runtime_defaults):
        if not self.enabled_stage():
            return None
        model_id = self.model.currentData() or ""
        model = self.catalog.get(model_id)
        if not model:
            raise ValueError(f"No model selected for {self.task}")
        requested = self.device.currentData() or "default"
        device = runtime_defaults.get(model.runtime, model.defaults.get("device", "auto")) if requested == "default" else requested
        validate_backend(device)
        executable = runtime_paths.get(f"{model.runtime}:{device}", "")
        return Stage(model_id, device, executable, self.language.currentText().strip(),
                     threads, ui_parameters(model, copy.deepcopy(self.parameters)))


class Worker(QThread):
    progress = Signal(str)
    item = Signal(int, str, str)
    error = Signal(str)

    def __init__(self, jobs, settings, catalog, prepare_only=False,
                 keep_sources=False, queue_strategy="stage", batch_audio_ram_mb=512):
        super().__init__()
        self.jobs = tuple(jobs)
        self.ledger = RunLedger(tuple(i for i, _ in self.jobs))
        self.settings = copy.deepcopy(settings)
        self.catalog = copy.deepcopy(catalog)
        self.prepare_only = prepare_only
        self.keep_sources = keep_sources
        self.queue_strategy = queue_strategy
        self.batch_audio_ram_mb = batch_audio_ram_mb
        self.cancel = threading.Event()

    def _stages(self):
        return [self.settings.preprocess, self.settings.asr, self.settings.align, self.settings.diar]

    def _prepare_models(self):
        # Workers can also be invoked without MainWindow.start_work. Reject
        # invalid invocation data before probing runtimes or acquiring weights.
        validation = copy.deepcopy(self.settings)
        if self.prepare_only:
            validation.same_directory = True
            validation.output_formats = ('rpp',)
        validation.validate(self.catalog)
        seen = set()
        for stage in self._stages():
            checkpoint(self.cancel)
            if not stage or stage.model_id in seen:
                continue
            seen.add(stage.model_id)
            model = self.catalog[stage.model_id]
            from .providers import preflight
            plan = timing_plan_for(self.catalog[self.settings.asr.model_id], self.settings.timing, self.settings.align is not None)
            info = preflight(model, stage, self.cancel, segmented=stage is self.settings.asr and plan.segmented)
            self.settings.runtime_provenance[model.task] = {k:v for k,v in info.items() if k != 'capabilities'}
            if 'path' in model.source and not self.prepare_only:
                from .catalog import local_model_path
                local_model_path(model)
                # The pipeline verifies the full SHA-256 before loading. Avoid
                # hashing a local multi-GB file twice just to prepare a download.
            else:
                resolve_model(model, self.cancel, self.progress.emit,
                              download=True, keep_source=self.keep_sources)
            if (stage is self.settings.asr and
                    timing_plan_for(model, self.settings.timing, self.settings.align is not None).segmented):
                from .vad import vad_model
                from .adapters import split_engine_parameters
                request, _ = split_engine_parameters(model, stage.parameters or {})
                request.update(self.settings.timing.parameters())
                vad_model(model, request, self.cancel, self.progress.emit)

    def emit_item(self, index, status, detail=''):
        event = self.ledger.accept(index, status, detail)
        if event is not None:
            self.item.emit(index, *event)

    def run(self):
        failure = 'Processing ended without a result'
        try:
            checkpoint(self.cancel)
            self._prepare_models()
            checkpoint(self.cancel)
            if self.prepare_only:
                self.progress.emit("Models ready")
                return
            if self.queue_strategy == "stage" and len(self.jobs) > 1:
                run_queue(self.jobs, self.settings, self.catalog, self.cancel,
                          self.progress.emit, self.emit_item, self.batch_audio_ram_mb)
                return
            for index, path in self.jobs:
                checkpoint(self.cancel)
                self.emit_item(index, "running")
                try:
                    output = run_job(Path(path), self.settings, self.catalog,
                                     self.cancel, self.progress.emit)
                    self.emit_item(index, "done", str(output))
                except Cancelled:
                    raise
                except Exception as exc:
                    checkpoint(self.cancel)
                    self.emit_item(index, "failed", str(exc))
        except Cancelled:
            self.cancel.set()
        except Exception as exc:
            failure = str(exc)
            self.error.emit(failure)
        finally:
            if not self.prepare_only:
                for index in self.ledger.pending:
                    self.emit_item(index, "stopped" if self.cancel.is_set() else "failed",
                                   "" if self.cancel.is_set() else failure)


class FFmpegBootstrap(QThread):
    progress = Signal(str)
    ready = Signal(str)
    error = Signal(str)

    def __init__(self, custom_path: str = ""):
        super().__init__()
        self.custom_path = custom_path
        self.cancel = threading.Event()

    def run(self):
        try:
            self.ready.emit(ffmpeg_path(self.custom_path, self.progress.emit, self.cancel))
        except Cancelled:
            pass
        except Exception as exc:
            self.error.emit(str(exc))


class PreferencesDialog(QDialog):
    prepareRequested = Signal()

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.lang = owner.ui_lang
        tr = TEXT[self.lang]
        self.setWindowTitle(tr["settings"])
        self.resize(660, 440)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        content = QHBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        self.nav = QListWidget()
        self.nav.setFixedWidth(112)
        for key in ("general", "timing", "runtime", "advanced"):
            self.nav.addItem(tr[key])
        self.nav.addItem("用語ヒント" if self.lang == "ja" else "Glossary")
        content.addWidget(self.nav)

        self.pages = QStackedWidget()
        content.addWidget(self.pages, 1)
        root.addLayout(content, 1)

        self.model_dir = QLineEdit(owner.model_storage_dir)
        self.model_dir.setPlaceholderText(default_storage_hint("weights"))
        self.temp_dir = QLineEdit(owner.temp_storage_dir)
        self.temp_dir.setPlaceholderText(default_storage_hint("cache"))
        self.queue_strategy = QComboBox()
        self.queue_strategy.addItem(tr["stage_major"], "stage")
        self.queue_strategy.addItem(tr["file_major"], "file")
        self.queue_strategy.setCurrentIndex(max(0, self.queue_strategy.findData(owner.queue_strategy)))
        self.batch_ram = QSpinBox()
        self.batch_ram.setRange(128, 8192)
        self.batch_ram.setSingleStep(128)
        self.batch_ram.setSuffix(" MB")
        self.batch_ram.setValue(owner.batch_audio_ram_mb)
        self.threads = QSpinBox()
        self.threads.setRange(1, 128)
        self.threads.setValue(owner.threads)

        general = QWidget()
        form = QFormLayout(general)
        form.setContentsMargins(10, 10, 10, 10)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.addRow(tr["model_dir"], self._path_row(self.model_dir))
        form.addRow(tr["temp_dir"], self._path_row(self.temp_dir))
        form.addRow(tr["queue_order"], self.queue_strategy)
        form.addRow(tr["batch_limit"], self.batch_ram)
        form.addRow(tr["threads"], self.threads)
        self.pages.addWidget(general)

        timing_page = QWidget()
        timing_form = QFormLayout(timing_page)
        timing_form.setContentsMargins(10, 10, 10, 10)
        ja = self.lang == 'ja'
        self.timing_mode = QComboBox()
        self.timing_mode.setObjectName('timingMode')
        for key, en, jp in [('auto', 'Automatic', '自動'),
                            ('native', 'Native model timestamps', 'モデルの時刻'),
                            ('vad', 'VAD speech regions', 'VADの発話区間'),
                            ('alignment', 'Forced alignment', '強制アライメント')]:
            self.timing_mode.addItem(jp if ja else en, key)
        self.timing_mode.setCurrentIndex(self.timing_mode.findData(owner.timing_settings.mode))
        timing_form.addRow('時刻の取得方法' if ja else 'Timestamp source', self.timing_mode)
        self.speaker_source = QComboBox()
        self.speaker_source.setObjectName('speakerSource')
        for key, en, jp in [('auto', 'Automatic', '自動'),
                            ('native', 'Native ASR speakers (experimental for 30B)', 'ASR内蔵話者（30Bは実験的）'),
                            ('diarizer', 'Separate diarizer', '専用の話者推定'),
                            ('none', 'No speaker labels', '話者ラベルなし')]:
            self.speaker_source.addItem(jp if ja else en, key)
        self.speaker_source.setCurrentIndex(self.speaker_source.findData(owner.timing_settings.speaker_source))
        timing_form.addRow('話者ラベルの取得元' if ja else 'Speaker source', self.speaker_source)
        speaker_note = QLabel(('30Bの内蔵話者推定は既定OFFです。明示的にASR内蔵話者を選んだ場合のみON。'
                               '自動では有効な専用話者推定を使用します。') if ja else
                              ('30B native speaker inference is OFF by default and requires explicit Native ASR speakers. '
                               'Automatic uses an enabled separate diarizer.'))
        speaker_note.setWordWrap(True)
        timing_form.addRow(speaker_note)
        self.vad_maximum = QDoubleSpinBox()
        self.vad_maximum.setRange(2, 28)
        self.vad_maximum.setSuffix(' s')
        self.vad_maximum.setValue(owner.timing_settings.max_seconds)
        timing_form.addRow('VAD区間の最大長' if ja else 'Maximum VAD window', self.vad_maximum)
        self.vad_threshold = QDoubleSpinBox()
        self.vad_threshold.setRange(.01, 1)
        self.vad_threshold.setSingleStep(.05)
        self.vad_threshold.setValue(owner.timing_settings.threshold)
        timing_form.addRow('VADしきい値' if ja else 'VAD threshold', self.vad_threshold)
        self.vad_silence = QSpinBox()
        self.vad_silence.setRange(50, 2000)
        self.vad_silence.setSuffix(' ms')
        self.vad_silence.setValue(owner.timing_settings.min_silence_ms)
        timing_form.addRow('最小無音長' if ja else 'Minimum silence', self.vad_silence)
        self.vad_presegment = QCheckBox('アライメント前にVAD分割する' if ja else 'VAD segmentation before alignment')
        self.vad_presegment.setChecked(owner.timing_settings.segment_before_alignment)
        timing_form.addRow('', self.vad_presegment)
        note = QLabel(('VADは発話区間の概略時刻です。単語の境界ではありません。'
                       '強制アライメントを選ぶと、メイン画面のアライメント工程が有効になります。'
                       '時刻を返せないモデルでは、モデルの時刻は選べません。') if ja else
                      ('VAD gives coarse speech-region times, not word boundaries. '
                       'Forced alignment enables the alignment stage in the main window. '
                       'Native timing is unavailable for models that do not return timestamps.'))
        note.setWordWrap(True)
        timing_form.addRow(note)
        self.pages.addWidget(timing_page)

        self.whisper_backend = QComboBox()
        self.audio_backend = QComboBox()
        self.speech_backend = QComboBox()
        for combo, value in ((self.whisper_backend, owner.runtime_defaults["whisper_cpp"]),
                             (self.audio_backend, owner.runtime_defaults["audio_cpp"]),
                             (self.speech_backend, owner.runtime_defaults["speech_cpp"])):
            for device in backends():
                combo.addItem({'auto':'Automatic', 'cpu':'CPU', 'vulkan':'Vulkan', 'metal':'Metal', 'cuda':'CUDA'}[device], device)
            combo.setCurrentIndex(max(0, combo.findData(value)))
        runtime = QWidget()
        runtime_form = QFormLayout(runtime)
        runtime_form.setContentsMargins(10, 10, 10, 10)
        runtime_form.setHorizontalSpacing(8)
        runtime_form.setVerticalSpacing(5)
        runtime_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        runtime_form.addRow(tr["whisper_backend"], self.whisper_backend)
        runtime_form.addRow(tr["audio_backend"], self.audio_backend)
        runtime_form.addRow(tr["speech_backend"], self.speech_backend)
        self.whisper_status = QLabel(self._runtime_status("whisper_cpp"))
        self.audio_status = QLabel(self._runtime_status("audio_cpp"))
        self.speech_status = QLabel(self._runtime_status("speech_cpp"))
        self.whisper_status.setObjectName("muted")
        self.audio_status.setObjectName("muted")
        self.speech_status.setObjectName("muted")
        runtime_form.addRow("", self.whisper_status)
        runtime_form.addRow("", self.audio_status)
        runtime_form.addRow("", self.speech_status)
        self.pages.addWidget(runtime)

        advanced = QWidget()
        advanced_layout = QVBoxLayout(advanced)
        advanced_layout.setContentsMargins(10, 10, 10, 10)
        advanced_layout.setSpacing(5)
        prepare = QPushButton(icon("download"), tr["prepare_models"])
        prepare.clicked.connect(self._prepare)
        advanced_layout.addWidget(prepare)
        row = QHBoxLayout()
        open_models = QPushButton(icon("folder_open"), tr["open_models"])
        open_models.clicked.connect(lambda: owner.open_path(owner.storage_path("weights")))
        open_toml = QPushButton(icon("folder_open"), tr["open_toml"])
        open_toml.clicked.connect(lambda: owner.open_path(model_directory()))
        reload_toml = QPushButton(icon("refresh"), tr["reload_toml"])
        reload_toml.clicked.connect(owner.reload_catalog)
        row.addWidget(open_models)
        row.addWidget(open_toml)
        row.addWidget(reload_toml)
        advanced_layout.addLayout(row)
        custom_toml = QPushButton(icon("folder_open"), tr["open_custom_toml"])
        custom_toml.clicked.connect(lambda: owner.open_path(custom_model_directory()))
        advanced_layout.addWidget(custom_toml)

        self.keep_source = QCheckBox(tr["keep_source"])
        self.keep_source.setChecked(owner.keep_model_sources)
        advanced_layout.addWidget(self.keep_source)

        title = QLabel(tr["exe_override"])
        title.setObjectName("section")
        advanced_layout.addWidget(title)
        self.runtime_fields = {}
        keys = ['ffmpeg'] + [f'{runtime}:{device}' for runtime in ('whisper_cpp', 'audio_cpp', 'speech_cpp')
                             for device in backends() if device != 'auto']
        for key in keys:
            line = QLineEdit(owner.runtime_paths.get(key, ""))
            line.setPlaceholderText(tr["ffmpeg_auto"] if key == "ffmpeg" else tr["bundled_path"])
            advanced_layout.addLayout(self._file_row(key, line))
            self.runtime_fields[key] = line
        advanced_layout.addStretch()
        self.pages.addWidget(advanced)

        glossary_page = QWidget()
        glossary_layout = QVBoxLayout(glossary_page)
        glossary_layout.setContentsMargins(10, 10, 10, 10)
        description = QLabel(('UTF-8 TXT: 1行に1用語。任意でタブの後によみがな。'
                              'ここに貼り付けるかTXTを読み込んでください。'
                              '現在の実行に使用し、モデル定義や共通設定には保存しません。') if ja else
                             ('UTF-8 TXT: one term per line, optionally followed by TAB and a kana reading. '
                              'Paste here or import TXT. Used for this run, not saved in model definitions or global preferences.'))
        description.setWordWrap(True)
        glossary_layout.addWidget(description)
        self.terms_edit = QPlainTextEdit(owner.terms_text)
        self.terms_edit.setObjectName('termsText')
        self.terms_edit.setTabChangesFocus(False)
        self.terms_edit.setPlaceholderText('ASR2RPP\tえーえすあーるつーあーるぴーぴー\nNemotron')
        glossary_layout.addWidget(self.terms_edit, 1)
        self.terms_import = QPushButton('TXTを読み込む（置換）' if ja else 'Import TXT (replace)')
        self.terms_import.setObjectName('importTerms')
        self.terms_import.clicked.connect(self._import_terms)
        glossary_layout.addWidget(self.terms_import)
        model = owner.catalog.get(owner.asr.model.currentData())
        from .glossary import capability_notice
        message = capability_notice(model, self.lang) if model else ('モデルを選択してください。' if ja else 'Select a model.')
        self.terms_notice = QLabel(message)
        self.terms_notice.setObjectName('termsNotice')
        self.terms_notice.setWordWrap(True)
        glossary_layout.addWidget(self.terms_notice)
        self.pages.addWidget(glossary_page)

        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.nav.setCurrentRow(0)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText(tr["save"])
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr["cancel"])
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _import_terms(self):
        value, _ = QFileDialog.getOpenFileName(self,
            '用語TXTを読み込む' if self.lang == 'ja' else 'Import glossary TXT', '',
            'UTF-8 text (*.txt);;All files (*)')
        if not value:
            return
        try:
            from .glossary import read_terms_file
            text = read_terms_file(Path(value))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, '用語ヒント' if self.lang == 'ja' else 'Glossary', str(exc))
            return
        self.terms_edit.setPlainText(text)

    def _path_row(self, edit):
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        button = QToolButton()
        button.setObjectName("iconButton")
        button.setIcon(icon("folder_open"))
        button.clicked.connect(lambda: self._choose_dir(edit))
        row.addWidget(edit, 1)
        row.addWidget(button)
        return box

    def _file_row(self, key, edit):
        row = QHBoxLayout()
        label = QLabel(key)
        label.setMinimumWidth(150)
        button = QToolButton()
        button.setObjectName("iconButton")
        button.setIcon(icon("folder_open"))
        button.clicked.connect(lambda: self._choose_file(edit))
        row.addWidget(label)
        row.addWidget(edit, 1)
        row.addWidget(button)
        return row

    def _choose_dir(self, edit):
        value = QFileDialog.getExistingDirectory(self, "", edit.text().strip())
        if value:
            edit.setText(value)

    def _choose_file(self, edit):
        value, _ = QFileDialog.getOpenFileName(self, "")
        if value:
            edit.setText(value)

    def _runtime_status(self, runtime):
        values = []
        for device in (d for d in backends() if d != 'auto'):
            try:
                path = runtime_executable(runtime, device,
                    self.owner.runtime_paths.get(f"{runtime}:{device}", ""))
                values.append(f"{device.upper()}: {path.name}")
            except Exception:
                values.append(f"{device.upper()}: --")
        return "   ".join(values)

    def _prepare(self):
        self.accept()
        self.prepareRequested.emit()


class MainWindow(QMainWindow):
    def __init__(self, preferences=None):
        super().__init__()
        self.setWindowTitle("ASR2RPP")
        from .branding import configure_window
        configure_window(self)
        self.resize(1180, 760)
        self.setMinimumSize(920, 600)

        self.terms_text = ''  # Invocation data, deliberately not a global preference.
        self.preferences = preferences if preferences is not None else QSettings("ASR2RPP", "ASR2RPP")
        # Migrate unavailable backend selections once; preserve explicit CPU/auto choices.
        if not self.preferences.value("runtime_defaults_v3", False, type=bool):
            for runtime in ('whisper_cpp', 'audio_cpp'):
                key = 'runtime_default/' + runtime
                old = self.preferences.value(key, None)
                if old not in backends():
                    self.preferences.setValue(key, preferred_gpu())
            self.preferences.setValue('runtime_defaults_v2', True)
            self.preferences.setValue('runtime_defaults_v3', True)
            self.preferences.sync()
        saved_language = self.preferences.value("ui/language", None)
        self.ui_lang = str(saved_language) if saved_language else detect_ui_language()
        if self.ui_lang not in TEXT:
            self.ui_lang = detect_ui_language()
        self.runtime_defaults = {
            "whisper_cpp": str(self.preferences.value("runtime_default/whisper_cpp", preferred_gpu())),
            "audio_cpp": str(self.preferences.value("runtime_default/audio_cpp", preferred_gpu())),
            "speech_cpp": str(self.preferences.value("runtime_default/speech_cpp",
                self.preferences.value("runtime_default/audio_cpp", preferred_gpu()))),
        }
        for key in self.runtime_defaults:
            if self.runtime_defaults[key] not in backends():
                self.runtime_defaults[key] = preferred_gpu()
        try:
            self.runtime_paths = json.loads(self.preferences.value("runtime_paths", "{}"))
            if not isinstance(self.runtime_paths, dict) or any(not isinstance(v, str) for v in self.runtime_paths.values()):
                raise ValueError('Invalid runtime path preferences')
        except (ValueError, TypeError):
            self.runtime_paths = {}
        try:
            self.timing_settings = TimingSettings(**json.loads(self.preferences.value('timing/settings', '{}')))
            self.timing_settings.validate()
        except (ValueError, TypeError):
            self.timing_settings = TimingSettings()
        self.model_storage_dir = str(self.preferences.value("storage/model_dir", "")).strip()
        self.temp_storage_dir = str(self.preferences.value("storage/temp_dir", "")).strip()
        self.keep_model_sources = self.preferences.value(
            "models/keep_source_checkpoints", False, type=bool)
        self.queue_strategy = str(self.preferences.value("queue/strategy", "stage"))
        if self.queue_strategy not in {"stage", "file"}:
            self.queue_strategy = "stage"
        try:
            self.batch_audio_ram_mb = max(128, min(8192, int(self.preferences.value("queue/batch_audio_ram_mb", 512))))
        except (ValueError, TypeError):
            self.batch_audio_ram_mb = 512
        try:
            self.threads = max(1, min(128, int(self.preferences.value("threads", 4))))
        except (ValueError, TypeError):
            self.threads = 4
        self.entries = []
        self.worker = None
        self._stopping = False
        self._close_requested = False
        self._run_ledger = None
        self.catalog_errors = []
        self.ffmpeg_worker = None
        self.completed = 0
        self.catalog = {}
        self.apply_storage_roots()

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.table = QueueTable()
        self.table.filesDropped.connect(self.add_paths)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.queue_menu)
        self.table.cellDoubleClicked.connect(self.open_output)
        splitter.addWidget(self.table)

        inspector = QFrame()
        self.inspector = inspector
        inspector.setObjectName("inspector")
        inspector.setMinimumWidth(300)
        inspector.setMaximumWidth(360)
        inspector_layout = QVBoxLayout(inspector)
        inspector_layout.setContentsMargins(8, 8, 8, 8)
        inspector_layout.setSpacing(7)

        self.preprocess = StagePanel("sep", True, self.ui_lang)
        self.asr = StagePanel("asr", False, self.ui_lang)
        self.align = StagePanel("align", True, self.ui_lang)
        self.diar = StagePanel("diar", True, self.ui_lang)
        for panel in (self.preprocess, self.asr, self.align, self.diar):
            inspector_layout.addWidget(panel)
            panel.changed.connect(self.update_state)

        output = QFrame()
        output.setObjectName("stage")
        out_layout = QVBoxLayout(output)
        out_layout.setContentsMargins(9, 8, 9, 8)
        out_layout.setSpacing(6)
        self.output_title = QLabel()
        self.output_title.setObjectName("section")
        out_layout.addWidget(self.output_title)

        output_grid = QGridLayout()
        output_grid.setContentsMargins(0, 0, 0, 0)
        output_grid.setHorizontalSpacing(4)
        output_grid.setVerticalSpacing(2)
        output_grid.setColumnStretch(1, 1)

        self.output_location_label = QLabel()
        self.output_location_label.setObjectName("muted")
        self.output_mode = QComboBox()
        self.output_mode.setFixedHeight(20)
        self.output_mode.addItem("Same as input", "same")
        self.output_mode.addItem("Custom directory", "custom")
        self.output_mode.setCurrentIndex(
            0 if self.preferences.value("output/same", True, type=bool) else 1)
        self.output_mode.currentIndexChanged.connect(self.output_changed)
        output_grid.addWidget(self.output_location_label, 0, 0)
        output_grid.addWidget(self.output_mode, 0, 1)

        self.output_path_row = QWidget()
        path_row = QHBoxLayout(self.output_path_row)
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(4)
        self.output_dir = QLineEdit(str(self.preferences.value("output/directory", "")))
        self.output_dir.setFixedHeight(20)
        self.output_dir.textChanged.connect(self.update_state)
        self.output_browse = QToolButton()
        self.output_browse.setObjectName("iconButton")
        self.output_browse.setIcon(icon("folder_open"))
        self.output_browse.setIconSize(QSize(13, 13))
        self.output_browse.setFixedSize(20, 20)
        self.output_browse.clicked.connect(self.choose_output)
        path_row.addWidget(self.output_dir, 1)
        path_row.addWidget(self.output_browse)
        output_grid.addWidget(self.output_path_row, 1, 1)
        out_layout.addLayout(output_grid)
        formats_row = QHBoxLayout()
        formats_row.setSpacing(4)
        self.output_format_label = QLabel()
        self.output_format_label.setObjectName('muted')
        try:
            formats = json.loads(self.preferences.value('output/formats', '["rpp"]'))
            if formats:
                validate_formats(formats)
            elif not isinstance(formats, list):
                raise ValueError('Invalid output format preferences')
        except (ValueError, TypeError):
            formats = ['rpp']
        self.output_formats = FormatSelector(formats, self.ui_lang)
        self.output_formats.changed.connect(self.output_formats_changed)
        formats_row.addWidget(self.output_format_label)
        formats_row.addWidget(self.output_formats, 1)
        out_layout.addLayout(formats_row)
        inspector_layout.addWidget(output)
        inspector_layout.addStretch()

        scroll = QScrollArea()
        scroll.setObjectName("inspectorScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inspector)
        splitter.addWidget(scroll)
        splitter.setSizes([800, 380])
        root.addWidget(splitter, 1)

        self.log_panel = QFrame()
        self.log_panel.setObjectName("logPanel")
        log_layout = QVBoxLayout(self.log_panel)
        log_layout.setContentsMargins(8, 4, 8, 5)
        log_layout.setSpacing(3)
        self.log_title = QLabel()
        self.log_title.setObjectName("section")
        log_layout.addWidget(self.log_title)
        self.run_log = QPlainTextEdit()
        self.run_log.setReadOnly(True)
        self.run_log.setMaximumBlockCount(2000)
        self.run_log.setMinimumHeight(72)
        self.run_log.setMaximumHeight(112)
        log_layout.addWidget(self.run_log)
        root.addWidget(self.log_panel)

        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        root.addWidget(self.progress)

        status = QFrame()
        status.setObjectName("statusBar")
        status_layout = QHBoxLayout(status)
        status_layout.setContentsMargins(6, 3, 6, 3)
        status_layout.setSpacing(4)
        self.status_label = QLabel()
        self.status_label.setObjectName("status")
        status_layout.addWidget(self.status_label, 1)

        self.language_button = QToolButton()
        self.language_button.setObjectName("languageButton")
        self.language_button.setIcon(icon("language"))
        self.language_button.setIconSize(QSize(15, 15))
        self.language_button.setFixedSize(24, 24)
        self.language_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.language_button.clicked.connect(self.toggle_language)
        status_layout.addWidget(self.language_button)

        self.settings_button = QToolButton()
        self.settings_button.setObjectName("footerIcon")
        self.settings_button.setIcon(icon("settings"))
        self.settings_button.setIconSize(QSize(15, 15))
        self.settings_button.setFixedSize(24, 24)
        self.settings_button.clicked.connect(self.open_settings)
        status_layout.addWidget(self.settings_button)

        self.run_button = QPushButton()
        self.run_button.setObjectName("runButton")
        self.run_button.setFixedSize(78, 24)
        self.run_button.clicked.connect(self.toggle_run)
        status_layout.addWidget(self.run_button)
        root.addWidget(status)

        self.language_shortcut = QShortcut(QKeySequence("Ctrl+Shift+L"), self)
        self.language_shortcut.activated.connect(self.toggle_language)

        self.reload_catalog()
        self.restore_stage_preferences()
        self.apply_language()
        self.output_changed()
        if sys.platform in {"win32", "darwin"} and not os.getenv("ASR2RPP_DISABLE_RUNTIME_BOOTSTRAP"):
            self.start_ffmpeg_bootstrap()

    def start_ffmpeg_bootstrap(self):
        if self.ffmpeg_worker is not None:
            return  # Keep ownership until its queued finished signal is handled.
        worker = FFmpegBootstrap(self.runtime_paths.get("ffmpeg", ""))
        self.ffmpeg_worker = worker
        worker.progress.connect(self.show_progress)
        worker.ready.connect(lambda path: self.append_log("FFmpeg: " + path))
        worker.error.connect(self.show_error)
        worker.finished.connect(self.ffmpeg_bootstrap_finished)
        worker.start()

    def ffmpeg_bootstrap_finished(self):
        worker = self.ffmpeg_worker
        if worker is None or (self.sender() is not None and self.sender() is not worker):
            return
        self.ffmpeg_worker = None
        if worker:
            worker.deleteLater()
        if self._close_requested:
            QTimer.singleShot(0, self.close)

    def tr(self, key):
        return TEXT[self.ui_lang][key]

    def apply_storage_roots(self):
        if self.model_storage_dir:
            os.environ["ASR2RPP_WEIGHTS_DIR"] = self.model_storage_dir
        else:
            os.environ.pop("ASR2RPP_WEIGHTS_DIR", None)
        if self.temp_storage_dir:
            os.environ["ASR2RPP_CACHE_DIR"] = self.temp_storage_dir
        else:
            os.environ.pop("ASR2RPP_CACHE_DIR", None)

    def storage_path(self, kind):
        if kind == "weights":
            return Path(self.model_storage_dir).expanduser() if self.model_storage_dir else weights_root()
        return Path(self.temp_storage_dir).expanduser() if self.temp_storage_dir else cache_root()

    def open_path(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def reload_catalog(self):
        if self.worker:
            return
        panels = (self.preprocess, self.asr, self.align, self.diar)
        saved = [(p.model.currentData(), p.language.currentText(), copy.deepcopy(p.parameters)) for p in panels]
        self.catalog, self.catalog_errors = load_catalog()
        for panel, (selected, language, parameters) in zip(panels, saved):
            panel.set_catalog(self.catalog)
            if selected and selected == panel.model.currentData():
                panel.language.setCurrentText(language)
                panel.restore_parameters(parameters)
        for error in self.catalog_errors:
            self.append_log('[MODEL] ' + error)
        if self.catalog_errors:
            self.status_label.setText(self.catalog_errors[0])

    def restore_stage_preferences(self):
        for key, panel in (("preprocess", self.preprocess), ("asr", self.asr),
                           ("align", self.align), ("diar", self.diar)):
            model_id = str(self.preferences.value(f"{key}/model", ""))
            index = panel.model.findData(model_id)
            if model_id:
                panel.model.setCurrentIndex(index)
            device = str(self.preferences.value(f"{key}/device", "default"))
            index = panel.device.findData(device)
            if index >= 0:
                panel.device.setCurrentIndex(index)
            if panel.optional:
                panel.toggle.setChecked(self.preferences.value(f"{key}/enabled", False, type=bool))
            language = str(self.preferences.value(f"{key}/language", panel.language.currentText()))
            panel.language.setCurrentText(language)
            try:
                panel.parameters = json.loads(self.preferences.value(f"{key}/parameters", "{}"))
                if not isinstance(panel.parameters, dict):
                    raise ValueError('Invalid parameter preferences')
            except (ValueError, TypeError):
                panel.parameters = {}
            model = self.catalog.get(panel.model.currentData())
            if model:
                panel.restore_parameters(panel.parameters)
        ref = str(self.preferences.value("preprocess/reference", "original"))
        idx = self.preprocess.reference.findData(ref)
        if idx >= 0:
            self.preprocess.reference.setCurrentIndex(idx)

    def save_preferences(self):
        from dataclasses import asdict
        self.preferences.setValue("timing/settings", json.dumps(asdict(self.timing_settings)))
        self.preferences.setValue("ui/language", self.ui_lang)
        self.preferences.setValue("runtime_paths", json.dumps(self.runtime_paths))
        self.preferences.setValue("storage/model_dir", self.model_storage_dir)
        self.preferences.setValue("storage/temp_dir", self.temp_storage_dir)
        self.preferences.setValue("models/keep_source_checkpoints", self.keep_model_sources)
        self.preferences.setValue("queue/strategy", self.queue_strategy)
        self.preferences.setValue("queue/batch_audio_ram_mb", self.batch_audio_ram_mb)
        self.preferences.setValue("threads", self.threads)
        for runtime, value in self.runtime_defaults.items():
            self.preferences.setValue(f"runtime_default/{runtime}", value)
        self.preferences.setValue("output/formats", json.dumps(self.output_formats.formats()))
        self.preferences.setValue("output/same", self.output_mode.currentData() == "same")
        self.preferences.setValue("output/directory", self.output_dir.text().strip())
        for key, panel in (("preprocess", self.preprocess), ("asr", self.asr),
                           ("align", self.align), ("diar", self.diar)):
            self.preferences.setValue(f"{key}/model", panel.model.currentData() or "")
            self.preferences.setValue(f"{key}/device", panel.device.currentData() or "default")
            self.preferences.setValue(f"{key}/enabled", panel.enabled_stage())
            self.preferences.setValue(f"{key}/language", panel.language.currentText())
            self.preferences.setValue(f"{key}/parameters", json.dumps(panel.parameters))
        self.preferences.setValue("preprocess/reference",
                                  self.preprocess.reference.currentData() or "original")
        self.preferences.sync()

    def apply_language(self):
        tr = TEXT[self.ui_lang]
        self.table.setHorizontalHeaderLabels([
            tr["queue_name"], tr["queue_status"], tr["queue_size"], tr["queue_output"]])
        self.table.placeholder = tr["drop"]
        self.table.viewport().update()
        for panel in (self.preprocess, self.asr, self.align, self.diar):
            panel.apply_language(self.ui_lang)
        self.output_title.setText(tr["output"])
        self.output_format_label.setText('形式' if self.ui_lang == 'ja' else 'Format')
        self.output_formats.set_language(self.ui_lang)
        self.output_location_label.setText(tr["location"])
        selected_output_mode = self.output_mode.currentData()
        self.output_mode.blockSignals(True)
        self.output_mode.clear()
        self.output_mode.addItem(tr["same_dir"], "same")
        self.output_mode.addItem(tr["custom_dir"], "custom")
        idx = self.output_mode.findData(selected_output_mode)
        self.output_mode.setCurrentIndex(max(0, idx))
        self.output_mode.blockSignals(False)
        self.output_dir.setPlaceholderText(tr["select_output"])
        self.log_title.setText(tr["run_log"])
        self._sync_inspector_label_widths()
        self.settings_button.setToolTip(tr["settings"])
        target = "English" if self.ui_lang == "ja" else "日本語"
        self.language_button.setToolTip(tr["ui_language"] + f" → {target} (Ctrl+Shift+L)")
        self.language_button.setText("")
        self.render_queue()

    def _sync_inspector_label_widths(self):
        labels = [
            self.preprocess.model_label, self.preprocess.backend_label,
            self.preprocess.language_label, self.preprocess.reference_label,
            self.asr.model_label, self.asr.backend_label, self.asr.language_label,
            self.align.model_label, self.align.backend_label, self.align.language_label,
            self.diar.model_label, self.diar.backend_label,
            self.output_location_label, self.output_format_label,
        ]
        width = max(label.fontMetrics().horizontalAdvance(label.text()) for label in labels) + 8
        for label in labels:
            label.setFixedWidth(width)

    def append_log(self, value):
        text = str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            return
        self.run_log.appendPlainText(text)

    def toggle_language(self):
        self.ui_lang = "en" if self.ui_lang == "ja" else "ja"
        self.apply_language()
        self.save_preferences()

    def queue_menu(self, position):
        menu = QMenu(self)
        add_files = QAction(icon("add"), self.tr("add_files"), self)
        add_files.triggered.connect(self.choose_files)
        add_folder = QAction(icon("new_folder"), self.tr("add_folder"), self)
        add_folder.triggered.connect(self.choose_folder)
        menu.addAction(add_files)
        menu.addAction(add_folder)
        menu.addSeparator()
        remove = QAction(icon("delete"), self.tr("remove"), self)
        remove.setEnabled(bool(self.table.selectionModel().selectedRows()) and self.worker is None)
        remove.triggered.connect(self.remove_selected)
        menu.addAction(remove)
        retry = QAction(icon("refresh"), self.tr("retry"), self)
        retry.setEnabled(any(e["status"] in {"failed", "stopped"} for e in self.entries)
                         and self.worker is None)
        retry.triggered.connect(self.retry_failed)
        menu.addAction(retry)
        open_action = QAction(icon("open"), self.tr("open_output"), self)
        row = self.table.rowAt(position.y())
        open_action.setEnabled(row >= 0 and self.entries[row]["status"] == "done")
        open_action.triggered.connect(lambda: self.open_output(row, 0))
        menu.addAction(open_action)
        menu.addSeparator()
        clear = QAction(self.tr("clear"), self)
        clear.setEnabled(bool(self.entries) and self.worker is None)
        clear.triggered.connect(self.clear_queue)
        menu.addAction(clear)
        menu.exec(self.table.viewport().mapToGlobal(position))

    def choose_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "", "",
            "Audio / Video (" + " ".join("*" + x for x in sorted(MEDIA_EXTENSIONS)) + ")")
        self.add_paths(files)

    def choose_folder(self):
        directory = QFileDialog.getExistingDirectory(self, "")
        if directory:
            self.add_paths([str(x) for x in sorted(Path(directory).iterdir()) if x.is_file()])

    def add_paths(self, values):
        if self.worker:
            return
        known = {e["path"] for e in self.entries}
        expanded = []
        for value in values:
            path = Path(value).expanduser()
            if path.is_dir():
                expanded.extend(x for x in sorted(path.iterdir()) if x.is_file())
            else:
                expanded.append(path)
        for path in expanded:
            path = path.resolve()
            if path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS and str(path) not in known:
                self.entries.append({"path": str(path), "status": "waiting", "output": ""})
                known.add(str(path))
        self.render_queue()

    def render_queue(self):
        self.table.setRowCount(len(self.entries))
        for row, entry in enumerate(self.entries):
            path = Path(entry["path"])
            size = f"{path.stat().st_size / 1024**2:.1f} MB" if path.exists() else "--"
            status = self.tr(entry["status"]) if entry["status"] in TEXT[self.ui_lang] else entry["status"]
            values = [path.name, status, size, entry["output"]]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(entry["path"] if col == 0 else str(value))
                self.table.setItem(row, col, item)
            self.table.setRowHeight(row, 32)
        self.table.viewport().update()
        self.update_state()

    def remove_selected(self):
        if self.worker:
            return
        rows = {index.row() for index in self.table.selectionModel().selectedRows()}
        self.entries = [entry for i, entry in enumerate(self.entries) if i not in rows]
        self.render_queue()

    def retry_failed(self):
        if self.worker:
            return
        for entry in self.entries:
            if entry["status"] in {"failed", "stopped"}:
                entry.update(status="waiting", output="")
        self.render_queue()

    def clear_queue(self):
        if self.worker:
            return
        self.entries.clear()
        self.render_queue()

    def open_output(self, row, _column):
        if 0 <= row < len(self.entries):
            entry = self.entries[row]
            if entry["status"] == "done" and entry["output"]:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(entry["output"]).parent)))

    def choose_output(self):
        directory = QFileDialog.getExistingDirectory(self, "", self.output_dir.text())
        if directory:
            self.output_dir.setText(directory)

    def output_changed(self):
        custom = self.output_mode.currentData() == "custom"
        self.output_path_row.setVisible(custom)
        self.output_dir.setEnabled(custom)
        self.output_browse.setEnabled(custom)
        self.update_state()

    def output_formats_changed(self):
        self.preferences.setValue('output/formats', json.dumps(self.output_formats.formats()))
        self.update_state()

    def current_settings(self):
        preprocess = self.preprocess.stage(self.runtime_paths, self.threads, self.runtime_defaults)
        return Settings(
            asr=self.asr.stage(self.runtime_paths, self.threads, self.runtime_defaults),
            diar=self.diar.stage(self.runtime_paths, self.threads, self.runtime_defaults),
            align=self.align.stage(self.runtime_paths, self.threads, self.runtime_defaults),
            same_directory=self.output_mode.currentData() == "same",
            output_directory=self.output_dir.text().strip(),
            ffmpeg=self.runtime_paths.get("ffmpeg", ""),
            clip_start=0.0,
            clip_duration=0.0,
            preprocess=preprocess,
            timing=self.timing_settings,
            terms_text=self.terms_text,
            output_formats=self.output_formats.formats(),
            reference_audio=(self.preprocess.reference.currentData() or "original")
                if preprocess else "original",
        )

    def pipeline_text(self):
        stages = []
        if self.preprocess.enabled_stage():
            stages.append(self.tr("sep"))
        stages.append(self.tr("asr") + " [" + self.timing_settings.mode + "]")
        if self.align.enabled_stage():
            stages.append(self.tr("align"))
        if self.diar.enabled_stage():
            stages.append(self.tr("diar"))
        return " > ".join(stages)

    def update_state(self):
        model = self.catalog.get(self.asr.model.currentData()) if hasattr(self, 'catalog') else None
        required = (self.timing_settings.mode == 'alignment' or
                    (self.timing_settings.mode == 'auto' and bool(model and policy_for(model).requires_alignment)))
        was_forced = getattr(self, '_alignment_forced', False)
        if required and not was_forced:
            self._alignment_previous = self.align.toggle.isChecked()
        self._alignment_forced = required
        if required and not self.align.toggle.isChecked():
            self.align.toggle.setChecked(True)
        elif was_forced and not required:
            self.align.toggle.setChecked(getattr(self, '_alignment_previous', False))
        self.align.toggle.setEnabled(not required)
        if required:
            self.align.toggle.setToolTip("設定 → 時刻付与で変更 / Change in Settings → Timing")
        if self.worker is None:
            self.status_label.setText(
                f"{self.tr('ready')}   {self.pipeline_text()}   "
                f"W:{self.runtime_defaults['whisper_cpp'].upper()}  "
                f"A:{self.runtime_defaults['audio_cpp'].upper()}  "
                f"S:{self.runtime_defaults['speech_cpp'].upper()}")
        valid_output = self.output_mode.currentData() == "same" or bool(self.output_dir.text().strip())
        can_go = valid_output and any(e["status"] in RETRYABLE for e in self.entries)
        self.run_button.setEnabled(not self._stopping if self.worker else can_go)
        self.run_button.setProperty("running", bool(self.worker))
        self.run_button.setText("STOP" if self.worker else "GO")
        self.run_button.style().unpolish(self.run_button)
        self.run_button.style().polish(self.run_button)

    def set_busy(self, busy):
        self.table.setEnabled(not busy)
        for panel in (self.preprocess, self.asr, self.align, self.diar):
            panel.setEnabled(not busy)
        self.output_formats.setEnabled(not busy)
        self.output_mode.setEnabled(not busy)
        custom = self.output_mode.currentData() == "custom"
        self.output_dir.setEnabled(not busy and custom)
        self.output_browse.setEnabled(not busy and custom)
        self.settings_button.setEnabled(not busy)
        self.update_state()

    def toggle_run(self):
        if self.worker:
            self._stopping = True
            self.worker.cancel.set()
            self.update_state()
            self.status_label.setText("Stopping..." if self.ui_lang == "en" else "停止処理中...")
            return
        self.start_work(False)

    def start_work(self, prepare_only=False):
        if self.worker:
            return
        try:
            self.reload_catalog()
            settings = self.current_settings()
            validation = copy.deepcopy(settings)
            if prepare_only:
                validation.same_directory = True
                validation.output_formats = ('rpp',)
            validation.validate(self.catalog)
            jobs = [] if prepare_only else [(i, e["path"]) for i, e in enumerate(self.entries)
                    if e["status"] in RETRYABLE]
            if not prepare_only and not jobs:
                return
            self.save_preferences()
            self.completed = 0
            self._stopping = False
            self._run_ledger = RunLedger(tuple(i for i, _ in jobs))
            for i, _ in jobs:
                self.entries[i].update(status="waiting", output="")
            self.render_queue()
            self.progress.setRange(0, 0 if prepare_only else max(1, len(jobs)))
            self.progress.setValue(0)
            self.append_log("— " + (self.tr("preparing") if prepare_only else self.pipeline_text()) + " —")
            self.worker = Worker(
                jobs, settings, self.catalog, prepare_only, self.keep_model_sources,
                self.queue_strategy, self.batch_audio_ram_mb)
            self.worker.progress.connect(self.show_progress)
            self.worker.item.connect(self.item_changed)
            self.worker.error.connect(self.show_error)
            self.worker.finished.connect(self.work_finished)
            self.set_busy(True)
            if prepare_only:
                self.status_label.setText(self.tr("preparing"))
            self.worker.start()
        except Exception as exc:
            # A failed QThread.start must not leave the GUI permanently busy.
            # A thread that did start keeps ownership until its finished signal.
            worker = self.worker
            if worker is not None:
                if worker.isRunning():
                    self._stopping = True
                    worker.cancel.set()
                    self.update_state()
                else:
                    if self._run_ledger is not None:
                        for index in self._run_ledger.pending:
                            self._apply_item_event(index, 'failed', str(exc))
                    self.worker = None
                    self._stopping = False
                    self.set_busy(False)
                    worker.deleteLater()
            QMessageBox.warning(self, "ASR2RPP", str(exc))

    def show_progress(self, value):
        sender = self.sender()
        if (isinstance(sender, Worker) and sender is not self.worker) or (isinstance(sender, FFmpegBootstrap) and sender is not self.ffmpeg_worker):
            return
        self.append_log(value)
        self.status_label.setText(str(value)[:180])

    def show_error(self, value):
        sender = self.sender()
        if (isinstance(sender, Worker) and sender is not self.worker) or (isinstance(sender, FFmpegBootstrap) and sender is not self.ffmpeg_worker):
            return
        self.append_log("[ERROR] " + str(value))
        self.status_label.setText(str(value)[:180])

    def item_changed(self, index, status, detail):
        sender = self.sender()
        if sender is not None and sender is not self.worker:
            return  # A queued signal from a finished attempt must not touch a new one.
        self._apply_item_event(index, status, detail)

    def _apply_item_event(self, index, status, detail):
        # Internal reconciliation may run inside a button slot: it is not a worker signal.
        if self._run_ledger is None or not 0 <= index < len(self.entries):
            return
        event = self._run_ledger.accept(index, status, detail)
        if event is None:
            return
        canonical, detail = event
        self.entries[index].update(status=canonical, output=detail if canonical in {"done", "failed"} else "")
        if detail and canonical in {"failed", "stopped"}:
            self.append_log(detail)
        self.completed = self._run_ledger.completed
        self.progress.setValue(self.completed)
        self.render_queue()

    def work_finished(self):
        worker = self.worker
        if worker is None or (self.sender() is not None and self.sender() is not worker):
            return
        if self._run_ledger:
            for index in self._run_ledger.pending:
                # Reconcile even an unexpected worker exit. Completed items are immutable.
                status, detail = worker.ledger.records.get(index, ('waiting', ''))
                if status not in TERMINAL:
                    status, detail = ('stopped', '') if worker.cancel.is_set() else ('failed', 'Worker ended without a result')
                self._apply_item_event(index, status, detail)
        self.worker = None
        self._stopping = False
        self.set_busy(False)
        if self.progress.maximum() == 0:
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
        self.update_state()
        worker.deleteLater()
        if self._close_requested:
            QTimer.singleShot(0, self.close)

    def open_settings(self):
        if self.worker:
            return
        dialog = PreferencesDialog(self)
        prepare = {"value": False}
        dialog.prepareRequested.connect(lambda: prepare.__setitem__("value", True))
        if dialog.exec():
            self.model_storage_dir = dialog.model_dir.text().strip()
            self.temp_storage_dir = dialog.temp_dir.text().strip()
            for value in (self.model_storage_dir, self.temp_storage_dir):
                if value:
                    Path(value).expanduser().mkdir(parents=True, exist_ok=True)
            self.apply_storage_roots()
            self.queue_strategy = dialog.queue_strategy.currentData() or "stage"
            self.batch_audio_ram_mb = dialog.batch_ram.value()
            self.threads = dialog.threads.value()
            self.runtime_defaults = {
                "whisper_cpp": dialog.whisper_backend.currentData(),
                "audio_cpp": dialog.audio_backend.currentData(),
                "speech_cpp": dialog.speech_backend.currentData(),
            }
            from dataclasses import replace
            self.timing_settings = replace(self.timing_settings,
                mode=dialog.timing_mode.currentData(), max_seconds=dialog.vad_maximum.value(),
                threshold=dialog.vad_threshold.value(), min_silence_ms=dialog.vad_silence.value(),
                segment_before_alignment=dialog.vad_presegment.isChecked(),
                speaker_source=dialog.speaker_source.currentData())
            self.terms_text = dialog.terms_edit.toPlainText()
            if self.timing_settings.mode in ('native', 'vad'):
                self._alignment_previous = False
                self.align.toggle.setChecked(False)
            self.keep_model_sources = dialog.keep_source.isChecked()
            self.runtime_paths = {
                key: edit.text().strip() for key, edit in dialog.runtime_fields.items()
                if edit.text().strip()
            }
            self.save_preferences()
            self.update_state()
            if sys.platform in {"win32", "darwin"} and not os.getenv("ASR2RPP_DISABLE_RUNTIME_BOOTSTRAP"):
                self.start_ffmpeg_bootstrap()
            if prepare["value"]:
                self.start_work(True)

    def closeEvent(self, event):
        self._close_requested = True
        if self.worker:
            self.toggle_run()
            event.ignore()
            return
        if self.ffmpeg_worker and self.ffmpeg_worker.isRunning():
            self.ffmpeg_worker.cancel.set()
            event.ignore()
            return
        self.save_preferences()
        event.accept()


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    return app.exec()
