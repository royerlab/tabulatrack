"""The napari widget, headless: an offscreen viewer, no window.

Needs the ``test-napari`` extra; skipped without it.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
import tracksdata as td

pytest.importorskip("napari_track_edit")
pytest.importorskip("pytestqt")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import hoct
from napari.layers._source import Source
from napari.utils.key_bindings import coerce_keybinding
from napari_track_edit._nte_app import NTEApp
from napari_track_edit.data_views.views_coordinator.tracks_viewer import (
    TracksViewer,
)
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtWidgets import QApplication, QFileDialog, QMessageBox
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import tabulatrack.bank
from tabulatrack import TrackerConfig, tracker
from tabulatrack.napari import widget as W
from tabulatrack.napari.session import Session, display_graph, tracker_graph

WAIT = 120_000  # ms


def _logreg(cfg: TrackerConfig) -> Any:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


@pytest.fixture(autouse=True)
def cpu_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace TabPFN by a logistic regression: no GPU, no weights."""
    monkeypatch.setattr(tracker, "_classifier", _logreg)


@pytest.fixture(autouse=True)
def reset_tracks_viewer() -> Any:
    """napari-track-edit keeps one app and TracksViewer per process: start clean."""
    for cls in (NTEApp, TracksViewer):
        if hasattr(cls, "_instance"):
            del cls._instance
    yield
    if hasattr(TracksViewer, "_instance"):
        inst = TracksViewer._instance
        if getattr(inst, "viewer", None) is not None:
            inst.viewer.keymap.clear()
    for cls in (NTEApp, TracksViewer):
        if hasattr(cls, "_instance"):
            del cls._instance


@pytest.fixture
def widget(make_napari_viewer: Any) -> W.TabulaTrackWidget:
    """The TabulaTrack tab docked in an offscreen viewer, in Setup."""
    return W.open_widget(make_napari_viewer())


@pytest.fixture
def annotating(
    widget: W.TabulaTrackWidget, ctx_geff: Path, tmp_path: Path, qtbot: Any
) -> W.TabulaTrackWidget:
    """Tracked from movie A's GEFF without context: first batch of questions up."""
    w = widget
    w.from_geff.setChecked(True)
    w.cand_edit.setText(str(ctx_geff))
    w.work_edit.setText(str(tmp_path / "work"))
    w.batch.setValue(4)
    w.start()
    qtbot.waitUntil(lambda: w.phase == 1, timeout=WAIT)
    return w


def _tabs(w: W.TabulaTrackWidget) -> set[str]:
    return set(w.app.menu_manager.menu_widgets)


def _truth(w: W.TabulaTrackWidget) -> bool:
    assert w.session is not None
    return bool(w.session.d.y[w.queries[w.i].row] == 1)


def _run_setup(w: W.TabulaTrackWidget, job: dict[str, Any]) -> tuple[list[str], Any]:
    gen, steps = w._setup(job), []
    try:
        while True:
            steps.append(next(gen))
    except StopIteration as stop:
        return steps, stop.value


# Setup
def test_open_widget_docks_only_the_tabulatrack_tab(
    widget: W.TabulaTrackWidget,
) -> None:
    w = widget
    assert _tabs(w) == {W.NAME}
    assert w.app is NTEApp.get_instance(w.viewer)
    assert w.tracks_viewer is TracksViewer.get_instance(w.viewer)
    assert w.phase == 0
    assert w.data_box.isVisibleTo(w) and not w.annotate_box.isVisibleTo(w)
    assert w.phase_bar.labels[0].text().startswith("●")
    assert w.from_layers.isChecked() and w.ctx_answers.isChecked()


def _flush() -> None:
    for _ in range(3):
        QApplication.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_plugin_menu_opens_closes_and_reopens(make_napari_viewer: Any) -> None:
    viewer = make_napari_viewer()
    apps = []
    for _ in range(2):  # napari wraps the viewer in a new proxy each time
        viewer.window.add_plugin_dock_widget("tabulatrack", W.NAME)
        _flush()
        assert TracksViewer.get_instance(viewer).viewer is viewer
        apps.append(NTEApp.get_instance())
        assert list(viewer.window.dock_widgets) == [W.NAME]  # the launcher is gone
        viewer.window.remove_dock_widget(viewer.window.dock_widgets[W.NAME])
        _flush()
    assert apps[0] is apps[1] and apps[0].viewer is viewer  # not one app per proxy


def test_row_labels_share_the_field_tooltip(widget: W.TabulaTrackWidget) -> None:
    form = widget.layers_rows.layout()
    for r in range(form.rowCount()):
        label = form.itemAt(r, W.QFormLayout.LabelRole).widget()
        assert label.toolTip()


def test_data_mode_enables_one_option(widget: W.TabulaTrackWidget) -> None:
    w = widget
    assert w.layers_rows.isEnabled() and not w.geff_row.isEnabled()
    w.from_geff.setChecked(True)
    assert not w.layers_rows.isEnabled() and w.geff_row.isEnabled()


def test_layer_combos_follow_the_viewer(widget: W.TabulaTrackWidget) -> None:
    w, v = widget, widget.viewer
    v.add_image(np.zeros((2, 8, 8)), name="img")
    v.add_labels(np.zeros((2, 8, 8), int), name="lab")
    v.add_labels(np.zeros((2, 8, 8), int), name="lab2")
    w.labels_combo.setCurrentText("lab2")
    v.add_points(name="pts")
    assert w.image_combo.currentText() == "img"
    assert w.labels_combo.currentText() == "lab2"
    v.layers.remove("lab2")
    assert w.labels_combo.currentText() == "lab"


def test_image_path_from_the_layer_source(
    widget: W.TabulaTrackWidget, tmp_path: Path
) -> None:
    w = widget
    layer = w.viewer.add_image(np.zeros((2, 8, 8)), name="other")
    layer._source = Source(path=str(tmp_path))
    w._on_image_layer("other")
    assert w.images_edit.text() == str(tmp_path)
    w._on_image_layer("missing")  # no file: the layer is saved on Track
    assert w.images_edit.text() == ""


def test_pickers(widget: W.TabulaTrackWidget, monkeypatch: pytest.MonkeyPatch) -> None:
    w = widget
    pick = {"path": "/some/dir"}
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *a, **k: pick["path"]
    )
    for fn, edit in (
        (w._pick_images, w.images_edit),
        (w._pick_geff, w.cand_edit),
        (w._pick_dir, w.work_edit),
        (w._pick_context, w.movie_edit),
    ):
        fn(edit)
        assert edit.text() == "/some/dir"
    assert w.ctx_movie.isChecked()
    pick["path"] = ""
    w.work_edit.setText("kept")
    w._pick_dir(w.work_edit)
    assert w.work_edit.text() == "kept"


def test_inputs_need_every_choice(widget: W.TabulaTrackWidget, movie_b: Path) -> None:
    w = widget
    assert w._inputs() is None  # no output folder
    w.work_edit.setText("out")
    assert w._inputs() is None  # no labels layer
    w.viewer.add_labels(np.zeros((2, 8, 8), int), name="seg")
    w.images_edit.setText(str(movie_b / "01"))
    job = w._inputs()
    assert job is not None and job["candidate"] is None
    assert job["labels"].shape == (2, 8, 8) and job["mode"] == 2
    assert not job["bank"]
    w.from_bank.setChecked(True)
    assert w._inputs()["bank"]
    w.from_geff.setChecked(True)
    assert w._inputs() is None  # no candidate GEFF
    w.cand_edit.setText("cand.geff")
    w.ctx_movie.setChecked(True)
    assert w._inputs() is None  # no context movie
    w.movie_edit.setText("ctx.geff")
    job = w._inputs()
    assert job["candidate"] == "cand.geff" and job["mode"] == 0
    assert not job["bank"]
    w.ctx_bank.setChecked(True)
    assert w._inputs()["bank"]


def test_inputs_take_an_image_layer_without_a_file(
    widget: W.TabulaTrackWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = widget
    msgs: list[str] = []
    monkeypatch.setattr(W, "show_warning", msgs.append)
    w.work_edit.setText("out")
    w.viewer.add_labels(np.zeros((2, 8, 8), int), name="seg")
    w.viewer.add_image(np.ones((2, 8, 8)), name="img")
    w.image_combo.setCurrentText("img")
    job = w._inputs()
    assert job is not None and job["images"] is None
    assert job["image_data"].shape == (2, 8, 8)
    w.viewer.add_image(np.ones((2, 3, 8, 8)), name="channels")
    w.image_combo.setCurrentText("channels")
    assert w._inputs() is None and "several channels" in msgs[-1]


def test_setup_saves_the_image_layer(
    widget: W.TabulaTrackWidget, movie_b: Path, tmp_path: Path
) -> None:
    labels = np.stack(
        [tifffile.imread(p) for p in sorted((movie_b / "01_ERR_SEG").glob("*.tif"))]
    )
    images = np.stack(
        [tifffile.imread(p) for p in sorted((movie_b / "01").glob("*.tif"))]
    )
    job = {
        "work": tmp_path,
        "candidate": None,
        "labels": labels,
        "images": None,
        "image_data": images,
        "mode": 2,
        "movie": "",
        "bank": False,
        "preset": "CTC",
        "device": "cpu",
        "batch": 3,
    }
    steps, session = _run_setup(widget, job)
    assert steps[0] == "Saving the image layer…"
    assert np.array_equal(hoct.load_array(tmp_path / "images.zarr"), images)
    assert session.inputs.graph_full.metadata["path"] == str(tmp_path / "images.zarr")


def test_setup_builds_candidate_and_ctc_context(
    widget: W.TabulaTrackWidget, movie_a: Path, movie_b: Path, tmp_path: Path
) -> None:
    labels = np.stack(
        [tifffile.imread(p) for p in sorted((movie_b / "01_ERR_SEG").glob("*.tif"))]
    )
    job = {
        "work": tmp_path,
        "candidate": None,
        "labels": labels,
        "images": movie_b / "01",
        "mode": 0,
        "movie": str(movie_a / "01"),
        "bank": False,
        "preset": "CTC",
        "device": "cpu",
        "batch": 3,
    }
    steps, session = _run_setup(widget, job)
    assert steps[0].startswith("Building the candidate")
    assert "Building the context…" in steps
    assert (tmp_path / "candidate.geff").exists()
    assert (tmp_path / "context.geff").exists()
    assert isinstance(session, Session) and session.pred is not None
    assert session.batch == 3 and session.base is not None


def test_setup_with_bank_and_presets(
    widget: W.TabulaTrackWidget,
    ctx_geff: Path,
    cand_geff: Path,
    bank_npz: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = tabulatrack.bank.load_bank
    monkeypatch.setattr(tabulatrack.bank, "load_bank", lambda name: real(path=bank_npz))
    job = {
        "work": tmp_path,
        "candidate": str(cand_geff),
        "mode": 1,
        "movie": "",
        "bank": True,
        "preset": "CTC",
        "device": "cpu",
        "batch": 5,
    }
    steps, session = _run_setup(widget, job)
    assert any("bank" in s for s in steps)
    assert not session.cfg.context_sampling  # the bank preset
    job.update(mode=0, movie=str(ctx_geff), bank=False, preset="bacteria")
    _, session = _run_setup(widget, job)
    assert session.cfg.model == TrackerConfig.bacteria().model
    tracks = tracker_graph(display_graph(session.retrack()), two_d=True)
    tracks.metadata["path"] = session.inputs.graph_full.metadata["path"]
    tracks.to_geff(tmp_path / "tracks.geff")
    job.update(movie=str(tmp_path / "tracks.geff"))  # rebuilt as context
    _run_setup(widget, job)
    assert (tmp_path / "context.geff").exists()


def test_setup_error_restores_the_track_button(
    widget: W.TabulaTrackWidget, tmp_path: Path, qtbot: Any
) -> None:
    w = widget
    w.from_geff.setChecked(True)
    w.cand_edit.setText(str(tmp_path / "missing.geff"))
    w.work_edit.setText(str(tmp_path))
    w.start()
    assert w.track_btn.text() == "Tracking…" and not w.track_btn.isEnabled()
    qtbot.waitUntil(lambda: w.status.text().startswith("Error"), timeout=WAIT)
    assert w.track_btn.isEnabled() and w.track_btn.text() == "Track"
    assert w.phase == 0


def test_start_without_inputs_does_nothing(widget: W.TabulaTrackWidget) -> None:
    widget.start()
    assert widget.track_btn.isEnabled() and widget.phase == 0


# Annotate
def test_annotate_shows_tracks_and_blocks_edits(
    annotating: W.TabulaTrackWidget,
) -> None:
    w = annotating
    assert _tabs(w) == {W.NAME, *W.VIEW_TABS}
    assert w.annotate_box.isVisibleTo(w) and not w.data_box.isVisibleTo(w)
    assert w.tracks_viewer.tracks is not None
    assert "area" in w.tracks_viewer.tracks.features  # lineage view can plot it
    assert w.ask_layer is not None and w.ask_layer.data.any()
    for name in W.EDIT_ACTIONS:
        assert getattr(w.tracks_viewer, name) == w._edit_blocked
    w.tracks_viewer.delete_node()  # blocked: only a message
    assert not w.tracks_viewer.tracking_layers.seg_layer.editable
    assert len(w.queries) == 4 and w.i == 0
    assert "Question 1/4" in w.question.text()
    assert w.viewer.dims.current_step[0] == w.queries[0].t
    assert w.viewer.scene.camera.zoom <= W.ZOOM


def test_flip_and_flip_box(annotating: W.TabulaTrackWidget) -> None:
    w = annotating
    t = w.queries[0].t
    w.flip()
    assert w.viewer.dims.current_step[0] == t + 1
    w.flip()
    assert w.viewer.dims.current_step[0] == t
    w.flip_box.setChecked(False)
    assert not w.flip_timer.isActive()
    w.flip_box.setChecked(True)
    assert w.flip_timer.isActive()


def test_answers_advance_and_batch_retracks(
    annotating: W.TabulaTrackWidget, qtbot: Any
) -> None:
    w = annotating
    s = w.session
    assert s is not None
    w.decide(_truth(w))
    assert w.i == 1 and "Question 2" in w.question.text()
    w.skip()
    w.decide(not _truth(w) if s.n_yes else _truth(w))
    assert "Answers:" in w.counts.text()
    w.decide(_truth(w))  # the batch is done: retrack
    if w.busy:
        assert w.retrack_btn.text() == "Retracking…"
        w.decide(True)  # ignored while busy
        w.skip()
        w.flip()
        w.retrack()
        qtbot.waitUntil(lambda: not w.busy, timeout=WAIT)
    assert w.retrack_btn.text() == "Retrack now"
    assert "Last retrack" in w.counts.text()
    assert w.i == 0 and w.queries


def test_back_goes_to_the_previous_question(annotating: W.TabulaTrackWidget) -> None:
    w = annotating
    s = w.session
    assert s is not None
    w.undo()  # nothing to go back to
    first = w.queries[0]
    w.decide(True)
    w.skip()
    w.back_btn.click()  # back over the skip: no answer to take back
    assert w.i == 1 and s.n_yes == 1
    w.undo()
    assert w.i == 0 and w.queries[0] is first
    assert s.n_yes == 0 and (s.known == -1).all()
    assert "Question 1" in w.question.text()


def test_back_reaches_before_the_last_retrack(
    annotating: W.TabulaTrackWidget, qtbot: Any
) -> None:
    w = annotating
    s = w.session
    assert s is not None
    while not s.can_score():
        w.decide(_truth(w))
    last = w.steps[-1][0]
    w.retrack()
    qtbot.waitUntil(lambda: not w.busy, timeout=WAIT)
    n = len(s.history)
    w.undo()
    assert len(s.history) == n - 1 and s.known[last.row] == -1
    assert w.i == 0 and w.queries[0] is last
    assert [q.row for q in w.queries].count(last.row) == 1


def test_retrack_needs_both_answers(
    annotating: W.TabulaTrackWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = annotating
    msgs: list[str] = []
    monkeypatch.setattr(W, "show_info", msgs.append)
    w.decide(False)
    w.retrack()
    assert not w.busy and msgs and "a 'yes' and a 'no'" in msgs[-1]
    assert w.i == 0


def test_retrack_now_mid_batch(annotating: W.TabulaTrackWidget, qtbot: Any) -> None:
    w = annotating
    while w.session is not None and not w.session.can_score():
        w.decide(_truth(w))
    w.retrack()
    qtbot.waitUntil(lambda: not w.busy, timeout=WAIT)
    assert w.session.n_changed is not None


def test_retrack_error_restores_the_buttons(
    annotating: W.TabulaTrackWidget, monkeypatch: pytest.MonkeyPatch, qtbot: Any
) -> None:
    w = annotating
    assert w.session is not None
    while not w.session.can_score():
        w.decide(_truth(w))
    qtbot.waitUntil(lambda: not w.busy, timeout=WAIT)

    def fail() -> None:
        raise RuntimeError("no solution")

    monkeypatch.setattr(w.session, "retrack", fail)
    w.retrack()
    assert w.busy and not w.retrack_btn.isEnabled()
    qtbot.waitUntil(lambda: w.status.text().startswith("Error"), timeout=WAIT)
    assert "no solution" in w.status.text()
    assert not w.busy and w.retrack_btn.isEnabled()
    assert w.retrack_btn.text() == "Retrack now"


def test_sweep_stops_and_ignores_stale_steps(
    widget: W.TabulaTrackWidget, qtbot: Any
) -> None:
    w = widget
    w._start_sweep(w.track_btn, "Tracking…")
    qtbot.wait(100)
    assert "#2563eb" in w.track_btn.styleSheet()
    w._start_sweep(w.retrack_btn, "Retracking…")  # replaces the first
    assert w.track_btn.text() == "Track" and w.track_btn.styleSheet() == ""
    w._stop_sweep()
    w._sweep_step(w._sweep_id, 0.5)  # after stop: no-op
    assert w.retrack_btn.styleSheet() == "" and w.retrack_btn.text() == "Retrack now"
    w._stop_sweep()


def test_no_more_questions(annotating: W.TabulaTrackWidget) -> None:
    w = annotating
    assert w.session is not None
    w.session.known[:] = 0
    w._next_batch()
    assert w.queries == [] and "No more questions" in w.question.text()
    assert not w.ask_layer.data.any()
    w.decide(True)  # nothing to answer
    w.skip()


def test_mask_region_3d(annotating: W.TabulaTrackWidget) -> None:
    w = annotating
    node = next(iter(w._masks))
    sl2, m2 = w._mask_region(node)
    w._two_d = False
    sl3, m3 = w._mask_region(node)
    assert len(sl2) == 2 and len(sl3) == 3 and m3.shape[1:] == m2.shape


# Finish and Edit
def test_answer_keys_beat_layer_keys(
    annotating: W.TabulaTrackWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = annotating
    calls: list[Any] = []
    monkeypatch.setattr(w, "decide", calls.append)
    monkeypatch.setattr(w, "skip", lambda: calls.append("u"))
    monkeypatch.setattr(w, "undo", lambda: calls.append("z"))
    w.viewer.add_image(np.zeros((2, 8, 8)), name="late")  # added during Annotate
    keys = w.viewer.window._qt_viewer._key_map_handler
    for layer in w.viewer.layers:  # Labels and Image both bind x themselves
        w.viewer.layers.selection.active = layer
        calls.clear()
        for k in "axuz":
            keys.press_key(k)
            keys.release_key(k)
        assert calls == [True, False, "u", "z"], layer.name
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    w.finish()
    x = coerce_keybinding("x")
    assert all(x not in ly.keymap for ly in w.viewer.layers)  # napari's x is back
    seg = w.tracks_viewer.tracking_layers.seg_layer
    assert seg.keymap[coerce_keybinding("z")] == w.tracks_viewer.undo  # nTE's undo


def test_finish_can_be_cancelled(
    annotating: W.TabulaTrackWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = annotating
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    w.finish()
    assert w.phase == 1 and w.queries


def test_finish_hands_over_to_editing(
    annotating: W.TabulaTrackWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = annotating
    w.decide(_truth(w))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    w.finish()
    assert w.phase == 2
    assert _tabs(w) == {W.NAME, *W.VIEW_TABS, *W.EDIT_TABS}
    assert w.ask_layer is None and "question" not in w.viewer.layers
    assert w.edit_banner.isVisibleTo(w) and not w.annotate_box.isVisibleTo(w)
    for name in W.EDIT_ACTIONS:
        assert name not in w.tracks_viewer.__dict__
    assert w.tracks_viewer.tracking_layers.seg_layer.editable
    assert len(w.tracks_viewer.tracks_list.tracks_list) == 1  # to save from there
    assert w.status.text().startswith("Answered 1 yes")
    n = w._solution().num_nodes()
    node = w.tracks_viewer.tracks.graph.node_ids()[0]
    w.tracks_viewer.selected_nodes.add_list([node])
    w.tracks_viewer.delete_node()  # an edit by napari-track-edit
    assert w._solution().num_nodes() == n - 1
    w.tracks_viewer.undo()
    assert w._solution().num_nodes() == n
    w.decide(True)  # no questions in Edit
    w.flip()
    assert w.phase == 2


def test_exports(
    annotating: W.TabulaTrackWidget,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = annotating
    msgs: list[str] = []
    monkeypatch.setattr(W, "show_info", msgs.append)
    save = {"path": str(tmp_path / "tracks.geff")}
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: (save["path"], "")
    )
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path / "RES")
    )
    w.export_geff()
    assert (tmp_path / "tracks.geff").exists()
    w.export_ctc()
    assert (tmp_path / "RES" / "res_track.txt").exists()
    assert len(msgs) == 2 and all(m.startswith("Saved") for m in msgs)
    saved, _ = td.graph.IndexedRXGraph.from_geff(save["path"])
    assert saved.metadata["path"] == w.session.inputs.graph_full.metadata["path"]
    save["path"] = ""
    w.export_geff()
    assert len(msgs) == 2  # a cancelled dialog writes nothing


def test_exports_before_tracking_warn(
    widget: W.TabulaTrackWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = widget
    msgs: list[str] = []
    monkeypatch.setattr(W, "show_warning", msgs.append)
    w.export_geff()
    w.export_ctc()
    assert msgs == ["No tracks yet."] * 2
    assert w._summary() == ""
    w.clear_query()  # nothing outlined yet
