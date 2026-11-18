"""``pymmm.gui.segmentation``: the segmentation dock on a fake experiment group, fake
checkpoint files and the fake Omnipose model, driven as a person would.

The dock is a real Qt widget on a napari ViewerModel (the viewer without its canvas);
Qt draws offscreen. It segments in this process (one worker), where the fake model is.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pytest
from pymmm.store import experiment_group as eg

from fake_experiment import TRENCHES, make_experiment

pytestmark = [
    pytest.mark.view,
    pytest.mark.filterwarnings("ignore::DeprecationWarning"),
]

FILES = ["omni_epoch_50", "omni_epoch_250", "omni_epoch_992"]
SLOT_ERRORS: list[BaseException] = []


@pytest.fixture(scope="module")
def qapp():
    """Qt, offscreen; an exception in a Qt slot is kept and raised by :func:`_wait`."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication

    previous = sys.excepthook
    sys.excepthook = lambda kind, error, trace: SLOT_ERRORS.append(error)
    yield QApplication.instance() or QApplication([])
    sys.excepthook = previous


def _wait(qapp, dock, timeout: float = 60) -> None:
    start = time.time()
    qapp.processEvents()
    while dock._worker is not None:
        qapp.processEvents()
        time.sleep(0.01)
        if SLOT_ERRORS:
            raise SLOT_ERRORS.pop()
        assert time.time() - start < timeout, "timed out"
    qapp.processEvents()
    if SLOT_ERRORS:
        raise SLOT_ERRORS.pop()


@pytest.fixture
def models(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    for k, name in enumerate(FILES):
        (folder / name).write_bytes(bytes([k]) * 1000)
    return folder


@pytest.fixture
def dock(qapp, tmp_path, fake_model):
    from napari.components import ViewerModel
    from pymmm.gui.segmentation import SegmentationDock

    viewer = ViewerModel()
    widget = SegmentationDock(viewer, path=make_experiment(tmp_path))
    yield widget
    widget.close()


def _tick(dock, file, on=True):
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    rows = {dock.table.item(r, 0).text(): r for r in range(dock.table.rowCount())}
    dock.table.item(rows[file], 0).setCheckState(Qt.Checked if on else Qt.Unchecked)
    QApplication.processEvents()  # the table regroups after the tick


def _files(dock):
    return [dock.table.item(r, 0).text() for r in range(dock.table.rowCount())]


def _choose(dock, models, channel="mCherry", name="ens"):
    """Name the segmentation, pick the folder and tick e250 (the base), then e050."""
    dock.channel_box.setCurrentText(channel)
    dock.name_box.setCurrentText(name)
    dock.folder_edit.setText(str(models))
    dock._on_folder()
    _tick(dock, "omni_epoch_250")
    _tick(dock, "omni_epoch_50")


def test_checkpoint_names_and_order(tmp_path, models):
    from pymmm.gui.segmentation import checkpoint_files, hypothesis_name

    assert checkpoint_files(models) == FILES
    assert checkpoint_files(tmp_path / "nowhere") == []
    assert [hypothesis_name(f) for f in FILES] == ["e050", "e250", "e992"]
    assert hypothesis_name("cp_final") == "cp_final"


def test_opening_a_group_shows_its_trenches(dock):
    names = [layer.name for layer in dock.viewer.layers]
    assert names == ["PC", "mCherry"]
    assert dock.viewer.layers["PC"].data.shape[0] == len(TRENCHES)
    assert "3 trenches" in dock.store_info.text()
    assert "No segmentations yet" in dock.store_info.text()
    assert dock.name_box.currentText() == "pc"  # the first channel's name
    assert not dock.all_button.isEnabled()  # no checkpoints yet
    assert dock.models_note.text() == "Tick at least one checkpoint."


def test_checkpoints_are_ticked_ordered_and_named(dock, models):
    _choose(dock, models)
    # the ticked ones on top in the order ticked, the base first
    assert _files(dock) == ["omni_epoch_250", "omni_epoch_50", "omni_epoch_992"]
    assert dock.chosen() == {"e250": "omni_epoch_250", "e050": "omni_epoch_50"}
    assert dock.models_note.text() == "2 hypotheses, base e250."
    dock.table.selectRow(1)
    dock._move(-1)
    assert list(dock.chosen()) == ["e050", "e250"]
    _tick(dock, "omni_epoch_50", on=False)
    assert _files(dock) == ["omni_epoch_250", "omni_epoch_50", "omni_epoch_992"]
    assert dock.chosen() == {"e250": "omni_epoch_250"}
    _tick(dock, "omni_epoch_50")
    assert dock.all_button.isEnabled()
    dock.table.item(1, 1).setText("e250")  # two of one name
    assert dock.models_note.text() == "Each hypothesis needs its own name."
    assert not dock.all_button.isEnabled()
    _tick(dock, "omni_epoch_992")  # the rows regroup, and keep their names
    assert [dock.table.item(r, 1).text() for r in range(3)] == ["e250", "e250", "e992"]
    assert dock.models_note.text() == "Each hypothesis needs its own name."
    dock.table.item(1, 1).setText("early.one")
    assert "'.'" in dock.models_note.text()


def test_preview_shows_each_hypothesis_on_its_trench(qapp, dock, models):
    _choose(dock, models)
    dock.viewer.dims.set_current_step(0, 1)  # the second trench
    dock.preview()
    _wait(qapp, dock)
    previews = [
        layer for layer in dock.viewer.layers if layer.name.startswith("preview.")
    ]
    assert [layer.name for layer in previews] == ["preview.e250", "preview.e050"]
    assert [layer.visible for layer in previews] == [True, False]
    assert all(
        layer.translate[0] == 1 and layer.data.shape[0] == 1 for layer in previews
    )
    stack = dock.segmenter.read(TRENCHES[1])
    expected, _ = dock.segmenter.segment_stack(
        stack, dock.segmenter.bounds(TRENCHES[1])
    )
    np.testing.assert_array_equal(previews[0].data[0], expected)
    assert len(dock.count_plot.figure.axes[0].lines) == 2
    assert "Previewed trench 11 under 2 hypotheses" in dock.status.text()


def test_segment_first_then_every_trench(qapp, dock, models):
    _choose(dock, models)
    dock.tuned["min_area"].setValue(0.5)
    dock.check_box.setValue(1)
    dock.workers_box.setValue(1)
    dock.segment(first=True)
    _wait(qapp, dock)
    assert dock.segmenter.finished() == [10]
    assert "Segmented 1 trench under 2 hypotheses." in dock.status.text()
    assert (dock.segment_progress.value(), dock.segment_progress.maximum()) == (1, 1)
    dock.segment(first=False)
    _wait(qapp, dock)
    assert dock.segmenter.is_complete()
    assert "Segmented 3 trenches under 2 hypotheses." in dock.status.text()
    labels = [
        layer.name for layer in dock.viewer.layers if layer.name.startswith("ens.")
    ]
    assert labels == ["ens.e250", "ens.e050"]
    root = eg.open_experiment(dock.store_path)
    record = eg.records(root, "segmentations")["ens"]
    assert record["params"]["min_area"] == 0.5
    assert record["params"]["masks"] == "affinity"
    assert "3/3 trenches finished" in dock.store_info.text()


def test_other_settings_leave_a_saved_segmentation_as_it_is(qapp, dock, models):
    _choose(dock, models)
    dock.workers_box.setValue(1)
    dock.segment()
    _wait(qapp, dock)
    root = eg.open_experiment(dock.store_path)
    before = [np.asarray(a) for a in eg.segmentation(root, 10, "ens")[1]]
    dock.tuned["min_area"].setValue(3.0)
    dock.segment()
    _wait(qapp, dock)
    assert "left as it is: give this segmentation a new name" in dock.status.text()
    after = [np.asarray(a) for a in eg.segmentation(root, 10, "ens")[1]]
    assert all((a == b).all() for a, b in zip(before, after))


def test_a_saved_segmentation_fills_in_its_checkpoints_and_settings(qapp, dock, models):
    _choose(dock, models)
    dock.tuned["mask_threshold"].setValue(-1.0)
    dock.workers_box.setValue(1)
    dock.segment(first=True)
    _wait(qapp, dock)
    dock.name_box.setCurrentText("other")
    dock.tuned["mask_threshold"].setValue(0.0)
    dock.name_box.setCurrentText("ens")
    assert dock.chosen() == {"e250": "omni_epoch_250", "e050": "omni_epoch_50"}
    assert dock.tuned["mask_threshold"].value() == -1.0
    assert dock.channel_box.currentText() == "mCherry"
    _tick(dock, "omni_epoch_992")
    assert "differ from the saved ens: give a new name" in dock.models_note.text()


def test_an_experiment_file_names_the_group_and_its_checkpoints(
    qapp, tmp_path, models, fake_model
):
    from napari.components import ViewerModel
    from pymmm.gui.segmentation import SegmentationDock

    store = make_experiment(tmp_path)
    toml = tmp_path / "exp.toml"
    toml.write_text(
        f'name = "exp"\nstore = "{store.name}"\n\n[segmentation]\n'
        'channel = "mCherry"\nname = "pc_ens"\nmodels = "models"\n'
        'checkpoints = { e992 = "omni_epoch_992", e250 = "omni_epoch_250" }\n'
        'params = { masks = "affinity", floor = 0.0, min_contrast = "off", min_area = 2.5 }\n'
        "batch_size = 8\nworkers = 3\n"
    )
    dock = SegmentationDock(ViewerModel(), path=toml)
    assert dock.store_path == store
    assert dock.name_box.currentText() == "pc_ens"
    assert dock.channel_box.currentText() == "mCherry"
    assert dock.folder_edit.text() == str(models.resolve())
    assert dock.chosen() == {"e992": "omni_epoch_992", "e250": "omni_epoch_250"}
    assert dock.tuned["min_area"].value() == 2.5
    assert (dock.batch_box.value(), dock.workers_box.value()) == (8, 3)
    assert dock.settings()["min_contrast"] is None
    dock.close()
