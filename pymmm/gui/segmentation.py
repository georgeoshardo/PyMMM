"""The segmentation dock: segment an experiment group's trenches with Omnipose in napari.

It reads only the experiment group (the trenches as extraction wrote them), never the
ND2. Open the group, or an experiment file (TOML) that names it, and work down the tabs:

- Store: the experiment group, the channel to segment, and the segmentations already in
  it. The trenches open in the viewer, every trench on one slider (:mod:`pymmm.view`).
- Models: the segmentation's name and its hypotheses, one per fine-tuned Omnipose
  checkpoint. Tick checkpoints in a folder; the first ticked is the base, and Up and
  Down reorder them. Name each one. Choosing the name of a saved segmentation fills in
  its checkpoints and settings.
- Tune: the settings every hypothesis uses to build its masks by affinity, tried on the
  trench under the slider. Each hypothesis's labels come back as a layer, and the plot
  shows each one's cells per frame, so trenches where the hypotheses disagree stand out.
- Segment: the first few trenches, to check the settings, then the rest, in a
  background process pool with progress and Cancel. A trench is written once all its
  hypotheses are done, so a stopped run resumes from there. The dock never clears
  labels, so checkpoints or settings that differ from a saved segmentation's need a new
  name.

Run it with ``python -m pymmm.gui.segment <experiment.toml or experiment group>`` (the
segment and view extras), or open it from napari's Plugins menu.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pymmm.store import experiment_group as eg

TAB_NAMES = ("Store", "Models", "Tune", "Segment")

CHECKPOINT_PARAMS: dict[str, Any] = {
    "masks": "affinity",
    "floor": 0.0,
    "min_contrast": None,
}
"""A new segmentation's base settings: fine-tuned phase-contrast checkpoints, masks
built by affinity, no intensity floor and no faint-mask filter (cells are darker than
the background)."""

TUNED = ("min_area", "mask_threshold", "flow_threshold", "affinity_angle")
"""The settings the Tune tab shows: the ones affinity masks are built with."""

PREVIEW = "preview"
"""Prefix of the Tune tab's labels layers (``preview.<hypothesis>``)."""


def hypothesis_name(file_name: str) -> str:
    """A checkpoint's default hypothesis name: ``e250`` for ``omni_epoch_250``, else
    the file name.
    """
    match = re.search(r"epoch_?(\d+)$", file_name)
    return f"e{int(match.group(1)):03d}" if match else file_name


def _count(n: int, noun: str) -> str:
    """``1 trench``, ``3 trenches``; ``1 hypothesis``, ``2 hypotheses``."""
    if n == 1:
        return f"1 {noun}"
    plural = (
        noun[:-2] + "es"
        if noun.endswith("is")
        else noun + "es"
        if noun.endswith("ch")
        else noun + "s"
    )
    return f"{n} {plural}"


def _natural(name: str) -> list:
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


def checkpoint_files(folder: Path) -> list[str]:
    """The files in a checkpoints folder, in natural order (``omni_epoch_50`` before
    ``omni_epoch_250``).
    """
    if not folder.is_dir():
        return []
    return sorted(
        (
            p.name
            for p in folder.iterdir()
            if p.is_file() and not p.name.startswith(".")
        ),
        key=_natural,
    )


def _dspin(value: float, low: float, high: float, step: float, decimals: int = 2):
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setDecimals(decimals)
    box.setValue(value)
    return box


def _spin(value: int, low: int, high: int):
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    return box


def _canvas(height: float = 2.4):
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(4, height), layout="constrained")
    canvas = FigureCanvasQTAgg(figure)
    canvas.setMinimumHeight(int(height * 70))
    return canvas


class _Progress(QObject):
    """Carries a background run's progress to the Qt thread (a queued signal)."""

    changed = Signal(int, int)


class _Previewed(QObject):
    """Carries each hypothesis's labels of the previewed trench to the Qt thread."""

    hypothesis = Signal(str, object, object)  # name, (t, y, x) labels, failed frames


class SegmentationDock(QWidget):
    """Omnipose segmentation of an experiment group as a napari dock widget.

    Parameters
    ----------
    napari_viewer : napari.Viewer
        The viewer the trenches and their labels go into.
    path : str | Path | None
        Experiment group, or an experiment file (TOML) naming one, to open at once.
    """

    def __init__(self, napari_viewer, path: str | Path | None = None):
        super().__init__()
        self.viewer = napari_viewer
        self.store_path: Path | None = None
        self.root = None
        self.channels: list[str] = []
        self.trench_ids: list[int] = []
        self.segmenter = None  # the last one built from the dock's settings
        self._file: dict[str, Any] = {}  # an experiment file's [segmentation]
        self._params: dict[str, Any] = {}  # the base settings the Tune tab doesn't show
        self._worker = None
        self._cancel: threading.Event | None = None
        self._preview: dict[str, np.ndarray] = {}  # hypothesis: labels of the trench
        self._preview_trench: int | None = None  # its index on the trench slider
        self._build()
        if path is not None:
            self.path_edit.setText(str(path))
            self.open_store()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.addTab(self._store_tab(), "Store")
        self.tabs.addTab(self._models_tab(), "Models")
        self.tabs.addTab(self._tune_tab(), "Tune")
        self.tabs.addTab(self._segment_tab(), "Segment")
        self.status = QLabel("Open an experiment group or an experiment file.")
        self.status.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)
        layout.addWidget(self.status)
        self._enable()

    def _store_tab(self) -> QWidget:
        tab = QWidget()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("experiment group (.zarr) or experiment file")
        self.path_edit.returnPressed.connect(self.open_store)
        group_button = QPushButton("Group…")
        group_button.clicked.connect(self._browse_group)
        file_button = QPushButton("File…")
        file_button.clicked.connect(self._browse_file)
        self.open_button = QPushButton("Open")
        self.open_button.clicked.connect(self.open_store)
        row = QHBoxLayout()
        row.addWidget(self.path_edit, 1)
        row.addWidget(group_button)
        row.addWidget(file_button)
        self.channel_box = QComboBox()
        self.store_info = QLabel("")
        self.store_info.setWordWrap(True)
        self.store_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form = QFormLayout()
        form.addRow("channel", self.channel_box)
        layout = QVBoxLayout(tab)
        layout.addLayout(row)
        layout.addWidget(self.open_button)
        layout.addLayout(form)
        layout.addWidget(self.store_info)
        layout.addStretch(1)
        return tab

    def _models_tab(self) -> QWidget:
        tab = QWidget()
        self.name_box = QComboBox()
        self.name_box.setEditable(True)
        self.name_box.setToolTip(
            "The segmentation's name: its labels are labels/<name>.<hypothesis>. "
            "A saved one fills in its checkpoints and settings."
        )
        self.name_box.currentTextChanged.connect(self._on_name)
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("folder of the fine-tuned checkpoints")
        self.folder_edit.editingFinished.connect(self._on_folder)
        folder_button = QPushButton("Folder…")
        folder_button.clicked.connect(self._browse_folder)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(folder_button)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["checkpoint", "hypothesis"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemChanged.connect(self._on_table)
        up = QPushButton("Up")
        up.clicked.connect(lambda: self._move(-1))
        down = QPushButton("Down")
        down.clicked.connect(lambda: self._move(1))
        moves = QHBoxLayout()
        moves.addWidget(up)
        moves.addWidget(down)
        moves.addStretch(1)
        self.models_note = QLabel("")
        self.models_note.setWordWrap(True)
        self.pixel_size_box = _dspin(0.0, 0.0, 10.0, 0.001, decimals=4)
        self.pixel_size_box.setSpecialValueText("the images'")
        self.pixel_size_box.setToolTip(
            "µm per pixel of the images the checkpoints learned from, when the "
            "experiment's differ"
        )
        self.gpu_box = QCheckBox("on the GPU")
        self.gpu_box.setChecked(True)
        form = QFormLayout()
        form.addRow("name", self.name_box)
        form.addRow("checkpoints", folder_row)
        layout = QVBoxLayout(tab)
        layout.addLayout(form)
        layout.addWidget(self.table, 1)
        layout.addLayout(moves)
        layout.addWidget(self.models_note)
        extra = QFormLayout()
        extra.addRow("learned at (µm/px)", self.pixel_size_box)
        extra.addRow("", self.gpu_box)
        layout.addLayout(extra)
        return tab

    def _tune_tab(self) -> QWidget:
        from pymmm.steps.segmentation import DEFAULT_PARAMS

        tab = QWidget()
        self.tuned = {
            "min_area": _dspin(DEFAULT_PARAMS["min_area"], 0.0, 20.0, 0.05),
            "mask_threshold": _dspin(DEFAULT_PARAMS["mask_threshold"], -5.0, 5.0, 0.1),
            "flow_threshold": _dspin(DEFAULT_PARAMS["flow_threshold"], 0.0, 5.0, 0.05),
            "affinity_angle": _dspin(
                DEFAULT_PARAMS["affinity_angle"], 0.0, 180.0, 5.0, decimals=0
            ),
        }
        labels = {
            "min_area": "min area (µm²)",
            "mask_threshold": "mask threshold",
            "flow_threshold": "flow threshold",
            "affinity_angle": "affinity angle (°)",
        }
        form = QFormLayout()
        for key in TUNED:
            form.addRow(labels[key], self.tuned[key])
        self.preview_button = QPushButton("Preview the trench on the slider")
        self.preview_button.clicked.connect(self.preview)
        self.preview_note = QLabel("")
        self.preview_note.setWordWrap(True)
        self.count_plot = _canvas()
        layout = QVBoxLayout(tab)
        layout.addLayout(form)
        layout.addWidget(self.preview_button)
        layout.addWidget(self.preview_note)
        layout.addWidget(self.count_plot, 1)
        return tab

    def _segment_tab(self) -> QWidget:
        tab = QWidget()
        self.check_box = _spin(16, 1, 100000)
        self.check_box.setToolTip("how many trenches to segment first, to check")
        self.batch_box = _spin(32, 1, 4096)
        self.batch_box.setToolTip("frames per Omnipose GPU batch")
        self.workers_box = _spin(min(8, os.cpu_count() or 1), 1, 256)
        self.workers_box.setToolTip("worker processes (1: in this process)")
        self.threads_box = _spin(2, 1, 64)
        self.threads_box.setToolTip("CPU threads of each worker")
        form = QFormLayout()
        form.addRow("first trenches", self.check_box)
        form.addRow("frames per batch", self.batch_box)
        form.addRow("workers", self.workers_box)
        form.addRow("threads per worker", self.threads_box)
        self.first_button = QPushButton("Segment the first trenches")
        self.first_button.clicked.connect(lambda: self.segment(first=True))
        self.all_button = QPushButton("Segment every trench")
        self.all_button.clicked.connect(lambda: self.segment(first=False))
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel_run)
        buttons = QHBoxLayout()
        buttons.addWidget(self.first_button)
        buttons.addWidget(self.all_button)
        buttons.addWidget(self.cancel_button)
        self.segment_progress = QProgressBar()
        self.segment_progress.setFormat("%v / %m trenches")
        self.segment_info = QLabel("")
        self.segment_info.setWordWrap(True)
        layout = QVBoxLayout(tab)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self.segment_progress)
        layout.addWidget(self.segment_info)
        layout.addStretch(1)
        return tab

    def _enable(self) -> None:
        running = self._worker is not None
        opened = self.root is not None
        chosen = opened and bool(self._chosen())
        self.open_button.setEnabled(not running)
        for tab in (1, 2, 3):
            self.tabs.setTabEnabled(tab, opened)
        self.preview_button.setEnabled(chosen and not running)
        self.first_button.setEnabled(chosen and not running)
        self.all_button.setEnabled(chosen and not running)
        self.cancel_button.setEnabled(running and self._cancel is not None)

    def _say(self, text: str) -> None:
        self.status.setText(text)

    # ------------------------------------------------------------------
    # Store
    # ------------------------------------------------------------------

    def _browse_group(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Experiment group")
        if path:
            self.path_edit.setText(path)
            self.open_store()

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Experiment file", filter="Experiment files (*.toml)"
        )
        if path:
            self.path_edit.setText(path)
            self.open_store()

    def open_store(self) -> None:
        """Open the experiment group the path names (or the experiment file's group),
        show its trenches and fill in the segmentation's settings.
        """
        from pymmm.config import Experiment

        text = self.path_edit.text().strip()
        if not text:
            self._say("Give an experiment group or an experiment file.")
            return
        path = Path(text).expanduser()
        self._file = {}
        if path.suffix == ".toml" and path.is_file():
            experiment = Experiment.load(path)
            self._file = dict(experiment.segmentation)
            self._file["name"] = experiment.segmentation_name
            if "models" in self._file:
                models = Path(self._file["models"]).expanduser()
                if not models.is_absolute():
                    models = experiment.source.parent / models
                self._file["models"] = str(models.resolve())
            path = experiment.store
        if not eg.is_experiment(path):
            self._say(f"{path} is not an experiment group.")
            return
        self.store_path = path
        self.root = eg.open_experiment(path)
        self.channels = [str(c) for c in self.root["C"][:]]
        self.trench_ids = eg.trench_ids(self.root)
        self.segmenter = None
        self.channel_box.blockSignals(True)
        self.channel_box.clear()
        self.channel_box.addItems(self.channels)
        self.channel_box.setCurrentText(self._file.get("channel", self.channels[0]))
        self.channel_box.blockSignals(False)
        self._show_layers()
        self._fill_names()
        self._show_store()
        if "batch_size" in self._file:
            self.batch_box.setValue(int(self._file["batch_size"]))
        if "workers" in self._file:
            self.workers_box.setValue(int(self._file["workers"]))
        if "threads" in self._file:
            self.threads_box.setValue(int(self._file["threads"]))
        self._say(f"Opened {path.name}: {len(self.trench_ids)} trenches.")
        self._enable()

    def _records(self) -> dict[str, dict]:
        return eg.records(eg.open_experiment(self.store_path), "segmentations")

    def _show_store(self) -> None:
        root = eg.open_experiment(self.store_path)  # fresh: sees labels written since
        n_t, _, n_y, n_x = eg.image(root, self.trench_ids[0]).shape
        lines = [
            f"{len(self.trench_ids)} trenches of {n_t} frames, {n_y} × {n_x} px; "
            f"channels {', '.join(self.channels)}."
        ]
        records = eg.records(root, "segmentations")
        if not records:
            lines.append("No segmentations yet.")
        for name, record in records.items():
            done = sum(eg.has_segmentation(root, t, name) for t in self.trench_ids)
            lines.append(
                f"Segmentation {name} ({record.get('channel')}): "
                f"{len(record.get('hypotheses', []))} hypotheses, "
                f"{done}/{len(self.trench_ids)} trenches finished."
            )
        self.store_info.setText("\n".join(lines))

    def _experiment_layers(self) -> list:
        return [
            layer
            for layer in self.viewer.layers
            if layer.metadata.get("pymmm", {}).get("experiment") == str(self.store_path)
        ]

    def _show_layers(self, labels_only: bool = False) -> None:
        """The experiment's channels and label images in the viewer (lazy, every trench
        on one slider); ``labels_only`` replaces the label images, kept where the
        sliders are.
        """
        from pymmm.view import experiment_layers, show_position

        step = self.viewer.dims.current_step
        for layer in self._experiment_layers():
            if not labels_only or layer._type_string == "labels":
                self.viewer.layers.remove(layer)
        for data, kwargs, kind in experiment_layers(self.store_path):
            if labels_only and kind != "labels":
                continue
            getattr(self.viewer, f"add_{kind}")(data, **kwargs)
        if labels_only:
            self.viewer.dims.current_step = step
        else:
            show_position(self.viewer)

    def current_trench(self) -> int:
        """The index of the trench on the viewer's trench slider."""
        layers = self._experiment_layers()
        if not layers:
            return 0
        axis = self.viewer.dims.ndim - layers[0].ndim
        return int(self.viewer.dims.current_step[axis])

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    def _fill_names(self) -> None:
        names = list(self._records())
        wanted = self._file.get("name") or (names[0] if names else self._default_name())
        self.name_box.blockSignals(True)
        self.name_box.clear()
        self.name_box.addItems(names)
        self.name_box.setCurrentText(wanted)
        self.name_box.blockSignals(False)
        self._on_name(wanted)

    def _default_name(self) -> str:
        return self.channel_box.currentText().lower()

    def _on_name(self, name: str) -> None:
        """Fill the checkpoints and settings from the saved segmentation of this name,
        else from the experiment file, else leave them for a new one.
        """
        if self.root is None:
            return
        record = self._records().get(name)
        source = self._file if self._file.get("name") == name else {}
        if record is not None:
            specs = record.get("specs", {})
            chosen = {h: s["checkpoint"] for h, s in specs.items() if "checkpoint" in s}
            params = record.get("params", {})
            pixel_size = record.get("model_pixel_size")
            self.channel_box.setCurrentText(record.get("channel", ""))
        else:
            chosen = dict(source.get("checkpoints", {}))
            params = {**CHECKPOINT_PARAMS, **source.get("params", {})}
            pixel_size = source.get("model_pixel_size")
        self._params = {k: v for k, v in params.items() if k not in TUNED}
        from pymmm.steps.segmentation import DEFAULT_PARAMS

        for key, box in self.tuned.items():
            box.setValue(float(params.get(key, DEFAULT_PARAMS[key])))
        self.pixel_size_box.setValue(float(pixel_size or 0.0))
        if "models" in source and not self.folder_edit.text().strip():
            self.folder_edit.setText(source["models"])
        self._fill_table(chosen)
        self._note_models(record)

    def _browse_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Checkpoints folder")
        if path:
            self.folder_edit.setText(path)
            self._on_folder()

    def _on_folder(self) -> None:
        self._fill_table(self.chosen() if self.table.rowCount() else {})
        self._note_models(self._records().get(self.name_box.currentText()))

    def _folder(self) -> Path | None:
        text = self.folder_edit.text().strip()
        return Path(text).expanduser() if text else None

    def _fill_table(self, chosen: dict[str, str]) -> None:
        """One row per checkpoint file: the chosen ones first, ticked, in their order
        (the base first), then the folder's others.
        """
        folder = self._folder()
        files = checkpoint_files(folder) if folder is not None else []
        by_file = {file: h for h, file in chosen.items()}
        self._set_rows(
            [(file, h, True) for h, file in chosen.items()]
            + [(f, hypothesis_name(f), False) for f in files if f not in by_file]
        )

    def _rows(self) -> list[tuple[str, str, bool]]:
        """The table's rows: (checkpoint file, hypothesis name, ticked)."""
        return [
            (
                self.table.item(r, 0).text(),
                self.table.item(r, 1).text(),
                self.table.item(r, 0).checkState() == Qt.Checked,
            )
            for r in range(self.table.rowCount())
        ]

    def _regroup(self) -> None:
        """The ticked rows on top in their order, the others below in file order;
        every row keeps its name.
        """
        rows = self._rows()
        self._set_rows(
            [row for row in rows if row[2]]
            + sorted((row for row in rows if not row[2]), key=lambda r: _natural(r[0]))
        )

    def _set_rows(self, rows: list[tuple[str, str, bool]]) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for file, name, ticked in rows:
            r = self.table.rowCount()
            self.table.insertRow(r)
            item = QTableWidgetItem(file)
            item.setFlags(
                Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable
            )
            item.setCheckState(Qt.Checked if ticked else Qt.Unchecked)
            self.table.setItem(r, 0, item)
            self.table.setItem(r, 1, QTableWidgetItem(name))
        self.table.blockSignals(False)
        self._enable()

    def _move(self, by: int) -> None:
        r = self.table.currentRow()
        to = r + by
        if r < 0 or not 0 <= to < self.table.rowCount():
            return
        self.table.blockSignals(True)
        for c in range(2):
            a, b = self.table.takeItem(r, c), self.table.takeItem(to, c)
            self.table.setItem(r, c, b)
            self.table.setItem(to, c, a)
        self.table.blockSignals(False)
        self.table.selectRow(to)
        self._on_table()

    def _on_table(self, item=None) -> None:
        if item is not None and item.column() == 0:
            # ticked rows stay on top, in the order ticked: the first is the base
            # (rebuilt after this signal, which the item being replaced sent)
            QTimer.singleShot(0, self._regroup)
        self._note_models(self._records().get(self.name_box.currentText()))
        self._enable()

    def chosen(self) -> dict[str, str]:
        """The ticked checkpoints in the table's order, ``{hypothesis: file name}``
        (the base first).
        """
        out = {}
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 0)
            if item.checkState() == Qt.Checked:
                out[self.table.item(r, 1).text().strip()] = item.text()
        return out

    def _chosen(self) -> dict[str, str]:
        """:meth:`chosen` if the dock can segment with it, else empty."""
        return self.chosen() if not self._models_problem() else {}

    def _models_problem(self) -> str | None:
        chosen = self.chosen()
        names = [
            self.table.item(r, 1).text().strip()
            for r in range(self.table.rowCount())
            if self.table.item(r, 0).checkState() == Qt.Checked
        ]
        folder = self._folder()
        if not names:
            return "Tick at least one checkpoint."
        if len(set(names)) < len(names):
            return "Each hypothesis needs its own name."
        if any(not n or "." in n or "/" in n for n in names):
            return "Hypothesis names can't be empty or hold '.' or '/'."
        if folder is None:
            return "Choose the checkpoints' folder."
        missing = [f for f in chosen.values() if not (folder / f).is_file()]
        if missing:
            return f"Not in {folder}: {', '.join(missing)}."
        name = self.name_box.currentText().strip()
        if not name or "." in name or "/" in name:
            return "The segmentation needs a name without '.' or '/'."
        return None

    def _note_models(self, record: dict | None) -> None:
        problem = self._models_problem()
        if problem:
            self.models_note.setText(problem)
            return
        chosen = self.chosen()
        base = next(iter(chosen))
        text = f"{len(chosen)} hypotheses, base {base}."
        if record is not None:
            saved = {h: s.get("checkpoint") for h, s in record.get("specs", {}).items()}
            if saved != chosen:
                text += (
                    f" These differ from the saved {self.name_box.currentText()}: give "
                    "a new name to segment with them."
                )
        self.models_note.setText(text)

    def settings(self) -> dict[str, Any]:
        """The base settings the dock shows."""
        from pymmm.steps.segmentation import clean_params

        return clean_params(
            {
                **CHECKPOINT_PARAMS,
                **self._params,
                **{k: float(box.value()) for k, box in self.tuned.items()},
            }
        )

    def build_segmenter(self):
        """A :class:`~pymmm.steps.segmentation.Segmenter` with the dock's name,
        channel, checkpoints and settings.
        """
        from pymmm.steps.segmentation import Segmenter, checkpoint_hypotheses

        problem = self._models_problem()
        if problem:
            raise ValueError(problem)
        pixel_size = self.pixel_size_box.value()
        seg = Segmenter(
            self.store_path,
            channel=self.channel_box.currentText(),
            name=self.name_box.currentText().strip(),
            hypotheses=checkpoint_hypotheses(self.chosen()),
            models=self._folder(),
            params=self.settings(),
            model_pixel_size=pixel_size or None,
            gpu=self.gpu_box.isChecked(),
        )
        seg.set_params(self.settings())  # a saved segmentation would keep its own
        self.segmenter = seg
        return seg

    # ------------------------------------------------------------------
    # Background runs
    # ------------------------------------------------------------------

    def _run(self, job, done, what: str, cancel: threading.Event | None = None):
        """Run ``job()`` off the Qt thread, then ``done(result)`` on it; the worker."""
        from napari.qt.threading import create_worker

        worker = create_worker(job, _start_thread=False)
        self._worker, self._cancel = worker, cancel

        def finished() -> None:
            self._worker = self._cancel = None
            self._enable()

        def failed(error: Exception) -> None:
            self._say(f"{what} stopped: {error}")

        worker.returned.connect(done)
        worker.errored.connect(failed)
        worker.finished.connect(finished)
        self._enable()
        worker.start()
        return worker

    def _cancel_run(self) -> None:
        if self._cancel is not None:
            self._cancel.set()
            self._say("Cancelling: the trenches already running finish first…")

    # ------------------------------------------------------------------
    # Tune
    # ------------------------------------------------------------------

    def preview(self) -> None:
        """Segment the trench on the slider under every hypothesis, in this process
        (each hypothesis's labels shown as it comes back).
        """
        try:
            seg = self.build_segmenter()
        except (ValueError, FileNotFoundError) as error:
            self._say(str(error))
            return
        index = self.current_trench()
        trench = self.trench_ids[index]
        batch_size = self.batch_box.value()
        cancel = threading.Event()
        previewed = _Previewed(self)
        previewed.hypothesis.connect(self._on_previewed)
        self._clear_preview()
        self._preview_trench = index

        def job() -> str:
            stack = seg.read(trench)
            bounds = seg.bounds(trench, stack)
            for h in seg.hypotheses:
                if cancel.is_set():
                    return f"Preview of trench {trench} stopped."
                masks, failed = seg.segment_stack(
                    stack, bounds, h, batch_size=batch_size
                )
                previewed.hypothesis.emit(h, masks, failed)
            return f"Previewed trench {trench} under {_count(len(seg.hypotheses), 'hypothesis')}."

        self._say(
            f"Segmenting trench {trench} under {_count(len(seg.hypotheses), 'hypothesis')}…"
        )
        self._run(job, self._say, "Preview", cancel=cancel)

    def _clear_preview(self) -> None:
        for layer in [
            layer
            for layer in self.viewer.layers
            if layer.name.startswith(f"{PREVIEW}.")
        ]:
            self.viewer.layers.remove(layer)
        self._preview = {}
        self._draw_counts()

    def _on_previewed(self, hypothesis: str, masks: np.ndarray, failed: list) -> None:
        """One hypothesis's labels of the previewed trench: a labels layer on that
        trench's slider step only (the base shown, the others hidden), and its trace.
        """
        self._preview[hypothesis] = masks
        self.viewer.add_labels(
            masks[None],  # (trench, t, y, x), placed at the previewed trench
            name=f"{PREVIEW}.{hypothesis}",
            translate=(float(self._preview_trench), 0.0, 0.0, 0.0),
            opacity=0.5,
            visible=len(self._preview) == 1,
        )
        note = f"{hypothesis}: up to {int(masks.reshape(len(masks), -1).max(1).max())} cells"
        if failed:
            note += f", Omnipose failed on frames {failed}"
        self.preview_note.setText(note)
        self._draw_counts()

    def _draw_counts(self) -> None:
        figure = self.count_plot.figure
        figure.clear()
        ax = figure.add_subplot(111)
        for k, (h, masks) in enumerate(self._preview.items()):
            counts = masks.reshape(len(masks), -1).max(axis=1)
            ax.plot(
                counts, lw=2 if k == 0 else 0.8, label=h, alpha=1 if k == 0 else 0.6
            )
        ax.set_xlabel("frame")
        ax.set_ylabel("cells")
        if self._preview:
            trench = self.trench_ids[self._preview_trench]
            ax.set_title(f"trench {trench}: cells per frame", fontsize=9)
            if len(self._preview) <= 8:
                ax.legend(fontsize=7, loc="best")
        self.count_plot.draw_idle()

    # ------------------------------------------------------------------
    # Segment
    # ------------------------------------------------------------------

    def _on_progress(self, done: int, total: int) -> None:
        self.segment_progress.setRange(0, total)
        self.segment_progress.setValue(done)

    def segment(self, first: bool = False) -> None:
        """Segment the first trenches (to check) or every trench under every
        hypothesis, in a background process pool, going on from the trenches already
        finished. Labels are never cleared: a segmentation saved with other checkpoints
        or settings is left as it is.
        """
        try:
            seg = self.build_segmenter()
        except (ValueError, FileNotFoundError) as error:
            self._say(str(error))
            return
        trenches = seg.trench_ids[: self.check_box.value()] if first else None
        n = len(trenches) if trenches is not None else len(seg.trench_ids)
        cancel = threading.Event()
        progress = _Progress(self)
        progress.changed.connect(self._on_progress)
        self.segment_progress.setRange(0, n)
        self.segment_progress.setValue(0)
        options = {
            "batch_size": self.batch_box.value(),
            "workers": self.workers_box.value(),
            "threads": self.threads_box.value(),
        }

        def job() -> str:
            """What happened, for the status line: cancelled and refused runs are
            outcomes, not errors.
            """
            from pymmm.parallel import Cancelled

            try:
                failed = seg.segment(
                    trenches,
                    resume=True,
                    show_progress=False,
                    progress=progress.changed.emit,
                    cancel=cancel,
                    **options,
                )
            except Cancelled as stop:
                return f"Segmentation stopped: {stop}."
            except RuntimeError as error:
                if "segmented with different settings" not in str(error):
                    raise
                differ = str(error).split("(")[1].split(")")[0]
                return (
                    f"{seg.name} was segmented with other settings or checkpoints "
                    f"({differ}), so it is left as it is: give this segmentation a new "
                    "name."
                )
            message = f"Segmented {_count(n, 'trench')} under {_count(len(seg.hypotheses), 'hypothesis')}."
            n_failed = sum(len(v) for f in failed.values() for v in f.values())
            if n_failed:
                message += (
                    f" Omnipose failed on {n_failed} frames (left empty) in trenches "
                    f"{sorted(failed)}."
                )
            return message

        def done(message: str) -> None:
            self._say(message)

        def finished() -> None:
            self._show_layers(labels_only=True)
            self._show_store()
            self._fill_names_keep()
            self.segment_info.setText(
                f"{len(seg.finished())}/{len(seg.trench_ids)} trenches of {seg.name} "
                "finished."
            )

        self._say(
            f"Segmenting {_count(n, 'trench')} under "
            f"{_count(len(seg.hypotheses), 'hypothesis')}…"
        )
        worker = self._run(job, done, "Segmentation", cancel=cancel)
        worker.finished.connect(finished)  # cancelled or failed too

    def _fill_names_keep(self) -> None:
        """The saved names in the name box, the current name kept."""
        name = self.name_box.currentText()
        self.name_box.blockSignals(True)
        self.name_box.clear()
        self.name_box.addItems(list(self._records()))
        self.name_box.setCurrentText(name)
        self.name_box.blockSignals(False)
