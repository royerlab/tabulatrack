"""The TabulaTrack dock widget: Setup, Annotate, Edit.

Setup builds the candidate graph and picks the context; Annotate asks about uncertain
links and retracks after each batch; Edit hands the tracks to napari-track-edit for
manual corrections, after which TabulaTrack no longer retracks.
"""

from __future__ import annotations

import contextlib
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import napari
import numpy as np
from funtracks.data_model import Tracks
from napari.qt.threading import thread_worker
from napari.utils.colormaps import DirectLabelColormap
from napari.utils.key_bindings import coerce_keybinding
from napari.utils.notifications import show_info, show_warning
from napari_track_edit.application_menus.editing_selection_menu import (
    EditingSelectionWidget,
)
from napari_track_edit.application_menus.menu_manager import MenuManager
from napari_track_edit.application_menus.track_list_widget import TrackListWidget
from napari_track_edit.application_menus.visualization_widget import (
    VisualizationWidget,
)
from napari_track_edit.data_views.keybindings_config import KEYMAP
from napari_track_edit.data_views.views.tree_view.tree_widget import TreeWidget
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from tabulatrack.napari.session import (
    DISPLAY_OFFSET,
    Query,
    Session,
    context_from_geff,
    display_graph,
    is_2d,
    tracker_graph,
)

NAME = "TabulaTrack"
PHASES = ("Setup", "Annotate", "Edit")
ASK_COLOR = "#ffd400"  # outline of the two cells of a question
FADE = 0.25  # opacity of the other cells during a question
FLIP_MS = 500
ZOOM = 4.0
# napari-track-edit actions that change the tracks: blocked until Finish
EDIT_ACTIONS = (
    "delete_node",
    "connect_nodes_with_divisions",
    "connect_nodes_linearly",
    "disconnect_nodes",
    "set_division",
    "swap_nodes",
    "merge_horizontally",
    "undo",
    "redo",
)
VIEW_TABS = {
    "Visualization": {"widget": VisualizationWidget, "location": "right"},
    "Lineage View": {"widget": TreeWidget, "location": "bottom"},
}
EDIT_TABS = {
    "Tracks List": {"widget": TrackListWidget, "location": "right"},
    "Editing && Selection": {"widget": EditingSelectionWidget, "location": "right"},
}


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _save_zarr(data: Any, path: Path) -> Path:
    """Write an image layer's data to a Zarr array, one frame at a time."""
    import zarr

    shape = tuple(np.shape(data))
    arr = zarr.create_array(
        store=str(path),
        shape=shape,
        dtype=data.dtype,
        chunks=(1, *shape[1:]),
        overwrite=True,
    )
    for t in range(shape[0]):
        arr[t] = np.asarray(data[t])
    return path


def _path_row(placeholder: str, pick: Any) -> tuple[QWidget, QLineEdit]:
    row, edit, btn = QWidget(), QLineEdit(), QPushButton("…")
    edit.setPlaceholderText(placeholder)
    btn.setFixedWidth(30)
    btn.clicked.connect(lambda: pick(edit))
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(edit)
    lay.addWidget(btn)
    return row, edit


class PhaseBar(QWidget):
    """Setup -- Annotate -- Edit, with the current phase highlighted."""

    def __init__(self) -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        self.labels = []
        for i, name in enumerate(PHASES):
            if i:
                lay.addWidget(QLabel("──"))
            lab = QLabel(name)
            lab.setAlignment(Qt.AlignCenter)
            self.labels.append(lab)
            lay.addWidget(lab)
        self.set(0)

    def set(self, phase: int) -> None:
        """Mark phases before ``phase`` as done and ``phase`` as current."""
        for i, (lab, name) in enumerate(zip(self.labels, PHASES, strict=True)):
            if i < phase:
                lab.setText(f"✓ {name}")
                style = "color: #4ade80;"
            elif i == phase:
                lab.setText(f"● {name}")
                style = (
                    "font-weight: 600; color: white; background: #2563eb;"
                    " border-radius: 4px; padding: 2px 6px;"
                )
            else:
                lab.setText(f"○ {name}")
                style = "color: #777;"
            lab.setStyleSheet(style)


class TabulaTrackWidget(QWidget):
    """Track a movie with TabulaTrack, correct it by answering questions, then edit."""

    def __init__(self, viewer: napari.Viewer) -> None:
        super().__init__()
        self.viewer = viewer
        self.tracks_viewer = TracksViewer.get_instance(viewer)
        self.session: Session | None = None
        self.queries: list[Query] = []
        self.steps: list[tuple[Query, bool]] = []  # questions passed, and if answered
        self.i = 0
        self.busy = False
        self._swept: tuple[QPushButton, str] | None = None
        self._sweep_id = 0
        self.flip_side = 0
        self.flip_timer = QTimer(self)
        self.flip_timer.timeout.connect(self.flip)
        self.ask_layer: napari.layers.Labels | None = None
        self._painted: list[tuple[int, tuple[slice, ...]]] = []
        self._masks: dict[int, Any] = {}
        self.paths: dict[str, Path | None] = {"labels": None, "images": None}

        lay = QVBoxLayout(self)
        self.phase_bar = PhaseBar()
        lay.addWidget(self.phase_bar)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: #c0c0c0;")
        lay.addWidget(self.hint)
        lay.addWidget(self._data_box())
        lay.addWidget(self._context_box())
        self.track_btn = QPushButton("Track")
        self.track_btn.setMinimumHeight(36)
        self.track_btn.clicked.connect(self.start)
        lay.addWidget(self.track_btn)
        self.status = QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        lay.addWidget(self._annotate_box())
        self.edit_banner = QLabel(
            "TabulaTrack is finished. Edit the tracks by hand in the Editing tab; "
            "TabulaTrack no longer changes them."
        )
        self.edit_banner.setWordWrap(True)
        self.edit_banner.setStyleSheet(
            "background: #1e3a8a; color: white; padding: 8px; border-radius: 4px;"
        )
        lay.addWidget(self.edit_banner)
        lay.addWidget(self._export_box())
        lay.addStretch()
        self.set_phase(0)
        for form in self.findChildren(QFormLayout):
            for r in range(form.rowCount()):
                label = form.itemAt(r, QFormLayout.LabelRole)
                field = form.itemAt(r, QFormLayout.FieldRole)
                if label is None or field is None:
                    continue
                w = field.widget()
                edit = w.findChild(QLineEdit) if w is not None else None
                tip = (edit or w).toolTip() if w is not None else ""
                if label.widget() is not None:
                    label.widget().setToolTip(tip)

        self._keys = {
            "a": lambda _v: self.decide(True),
            "x": lambda _v: self.decide(False),
            "u": lambda _v: self.skip(),
            "z": lambda _v: self.undo(),
            "t": lambda _v: self.flip(),
        }

    # layout
    def _data_box(self) -> QGroupBox:
        box = QGroupBox("1  Data")
        lay = QVBoxLayout(box)
        self.data_group = QButtonGroup(self)
        self.from_layers = QRadioButton("From an image and a labels layer")
        self.from_geff = QRadioButton("From a candidate GEFF (built before)")
        self.data_group.addButton(self.from_layers, 0)
        self.data_group.addButton(self.from_geff, 1)
        self.layers_rows = QWidget()
        form = QFormLayout(self.layers_rows)
        form.setContentsMargins(20, 0, 0, 0)
        self.image_combo, self.labels_combo = QComboBox(), QComboBox()
        form.addRow("Images", self.image_combo)
        form.addRow("Labels", self.labels_combo)
        row, self.images_edit = _path_row(
            "empty: the image layer is saved to the output folder", self._pick_images
        )
        form.addRow("Image files", row)
        self.geff_row, self.cand_edit = _path_row("candidate GEFF", self._pick_geff)
        self.geff_row.layout().setContentsMargins(20, 0, 0, 0)
        for w in (self.from_layers, self.layers_rows, self.from_geff, self.geff_row):
            lay.addWidget(w)
        out = QFormLayout()
        row, self.work_edit = _path_row(
            "folder for TabulaTrack's files", self._pick_dir
        )
        out.addRow("Output", row)
        lay.addLayout(out)
        self.data_group.idToggled.connect(self._on_data_mode)
        self.image_combo.currentTextChanged.connect(self._on_image_layer)
        self.from_layers.setChecked(True)
        self._on_data_mode()
        self.from_layers.setToolTip(
            "Track the movie open in napari: its image and its segmentation."
        )
        self.from_geff.setToolTip("Track a candidate graph built before.")
        self.image_combo.setToolTip("Image layer of the movie to track.")
        self.labels_combo.setToolTip(
            "Labels layer with the segmentation: one label per cell per frame."
        )
        self.images_edit.setToolTip(
            "Where the images are on disk. The candidate graph stores this path\n"
            "and gap filling reads the images back from it. Filled in from the\n"
            "image layer when napari knows its file; left empty, Track saves the\n"
            "image layer to the output folder (images.zarr)."
        )
        self.cand_edit.setToolTip("A candidate GEFF written by candidate_graph.")
        self.work_edit.setToolTip(
            "TabulaTrack writes its files here (candidate graph, context, and\n"
            "the images when they have no file)."
        )
        self.viewer.layers.events.inserted.connect(self._refresh_layers)
        self.viewer.layers.events.inserted.connect(self._bind_layer_keys)
        self.viewer.layers.events.removed.connect(self._refresh_layers)
        self._refresh_layers()
        self.data_box = box
        return box

    def _on_data_mode(self, *_: Any) -> None:
        layers = self.from_layers.isChecked()
        self.layers_rows.setEnabled(layers)
        self.geff_row.setEnabled(not layers)

    def _on_image_layer(self, name: str) -> None:
        layer = self.viewer.layers[name] if name in self.viewer.layers else None
        path = getattr(getattr(layer, "source", None), "path", None)
        self.images_edit.setText(str(path) if path else "")

    def _pick_images(self, edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "Folder of the images")
        if path:
            edit.setText(path)

    def _context_box(self) -> QGroupBox:
        box = QGroupBox("2  Context")
        lay = QVBoxLayout(box)
        self.ctx_group = QButtonGroup(self)
        self.ctx_movie = QRadioButton("Another annotated movie")
        self.ctx_bank = QRadioButton("CTC context bank (no labels needed)")
        self.ctx_answers = QRadioButton("Annotate this movie")
        row, self.movie_edit = _path_row(
            "context GEFF or CTC sequence folder", self._pick_context
        )
        self.from_bank = QCheckBox("start from the CTC bank")
        for w in (self.ctx_movie, row, self.ctx_bank, self.ctx_answers):
            lay.addWidget(w)
        indent = QWidget()
        il = QHBoxLayout(indent)
        il.setContentsMargins(20, 0, 0, 0)
        il.addWidget(self.from_bank)
        lay.addWidget(indent)
        for i, b in enumerate((self.ctx_movie, self.ctx_bank, self.ctx_answers)):
            self.ctx_group.addButton(b, i)
        self.ctx_answers.setChecked(True)
        form = QFormLayout()
        self.preset = QComboBox()
        self.preset.addItems(["CTC", "bacteria"])
        self.device = QComboBox()
        self.device.addItems(["cuda", "cpu"])
        self.device.setCurrentText(_device())
        box.setToolTip(
            "Context: links whose answer is known (true or false). TabulaTrack\n"
            "learns from them, without training, to score the links of this movie."
        )
        self.ctx_movie.setToolTip(
            "Learn from the ground-truth links of another movie of the same\n"
            "kind (same microscope and cells). No questions needed."
        )
        self.movie_edit.setToolTip(
            "A tracks or context GEFF (e.g. exported from this widget), or a CTC\n"
            "sequence folder."
        )
        self.ctx_bank.setToolTip(
            "Learn from a fixed sample of links from the CTC training movies."
        )
        self.ctx_answers.setToolTip(
            "Learn from your own answers: TabulaTrack asks about the links it\n"
            "is least sure of and retracks after each batch."
        )
        self.from_bank.setToolTip(
            "Use the CTC bank as context next to your answers. Unticked, the\n"
            "tracker starts from zero and learns from your answers only."
        )
        self.preset.setToolTip(
            "Tracker settings. CTC: TabPFN-3.5 scorer and the ILP costs tuned on\n"
            "the Cell Tracking Challenge. bacteria: Causilo scorer, higher\n"
            "appearance cost, no gap bridging (tuned on bacteria colonies)."
        )
        self.device.setToolTip("Where the scorer runs; cuda needs a GPU.")
        form.addRow("Preset", self.preset)
        form.addRow("Device", self.device)
        lay.addLayout(form)
        self.context_box = box
        return box

    def _annotate_box(self) -> QGroupBox:
        box = QGroupBox("3  Annotate")
        lay = QVBoxLayout(box)
        self.question = QLabel()
        self.question.setWordWrap(True)
        self.question.setTextFormat(Qt.RichText)
        # room for two lines, so the buttons below do not jump between questions
        self.question.setMinimumHeight(2 * self.question.fontMetrics().lineSpacing())
        self.question.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.detail = QLabel()
        self.detail.setStyleSheet("color: #c0c0c0;")
        lay.addWidget(self.question)
        lay.addWidget(self.detail)
        row = QHBoxLayout()
        self.yes_btn = QPushButton("Yes (A)")
        self.no_btn = QPushButton("No (X)")
        self.skip_btn = QPushButton("Unsure (U)")
        self.back_btn = QPushButton("Back (Z)")
        for b, color in (
            (self.yes_btn, "#166534"),
            (self.no_btn, "#991b1b"),
            (self.skip_btn, None),
            (self.back_btn, None),
        ):
            if color:
                b.setStyleSheet(
                    f"QPushButton {{background: {color}; color: white;}}"
                    " QPushButton:disabled {background: #3a3f47; color: #777;}"
                )
            row.addWidget(b)
        self.yes_btn.clicked.connect(lambda: self.decide(True))
        self.no_btn.clicked.connect(lambda: self.decide(False))
        self.skip_btn.clicked.connect(self.skip)
        self.back_btn.clicked.connect(self.undo)
        self.yes_btn.setToolTip("Yes, the first cell is the parent of the second (A).")
        self.no_btn.setToolTip("No, they are not parent and child (X).")
        self.skip_btn.setToolTip("Not sure: skip this question (U).")
        self.back_btn.setToolTip(
            "Back to the previous question and take its answer back (Z), also\n"
            "across retracks. The tracks change at the next retrack."
        )
        lay.addLayout(row)
        self.flip_box = QCheckBox("Flip between the two frames (T)")
        self.flip_box.setChecked(True)
        self.flip_box.toggled.connect(self._on_flip_toggled)
        lay.addWidget(self.flip_box)
        row = QHBoxLayout()
        row.addWidget(QLabel("Batch"))
        self.batch = QSpinBox()
        self.batch.setRange(1, 100)
        self.batch.setValue(10)
        self.batch.setToolTip("Questions per batch; TabulaTrack retracks after each.")
        row.addWidget(self.batch)
        self.retrack_btn = QPushButton("Retrack now")
        self.retrack_btn.clicked.connect(self.retrack)
        self.retrack_btn.setToolTip(
            "Retrack now with the answers so far, without finishing the batch."
        )
        row.addWidget(self.retrack_btn)
        lay.addLayout(row)
        self.counts = QLabel()
        self.counts.setWordWrap(True)
        lay.addWidget(self.counts)
        self.finish_btn = QPushButton("Finish → manual editing")
        self.finish_btn.setMinimumHeight(32)
        self.finish_btn.clicked.connect(self.finish)
        self.finish_btn.setToolTip(
            "Stop asking and edit the tracks by hand. No more retracks after this."
        )
        lay.addWidget(self.finish_btn)
        self.annotate_box = box
        return box

    def _export_box(self) -> QGroupBox:
        box = QGroupBox("Export")
        lay = QHBoxLayout(box)
        for text, fn, tip in (
            (
                "GEFF…",
                self.export_geff,
                "The tracks as a GEFF graph; load it as context for another movie.",
            ),
            ("CTC folder…", self.export_ctc, "The tracks in CTC format (RES)."),
        ):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            lay.addWidget(b)
        self.export_box = box
        return box

    def set_phase(self, phase: int) -> None:
        """Show what belongs to ``phase`` (0 Setup, 1 Annotate, 2 Edit)."""
        self.phase = phase
        self.phase_bar.set(phase)
        for w in (self.data_box, self.context_box, self.track_btn):
            w.setVisible(phase == 0)
        self.annotate_box.setVisible(phase == 1)
        self.edit_banner.setVisible(phase == 2)
        self.export_box.setVisible(phase > 0)
        self.hint.setText(
            (
                "Pick the movie and where its context comes from, then Track.",
                "Answer the questions; TabulaTrack retracks after each batch. "
                "Manual editing comes after Finish.",
                "",
            )[phase]
        )
        self.hint.setVisible(phase < 2)

    # pickers
    def _refresh_layers(self, *_: Any) -> None:
        for combo, kind in (
            (self.image_combo, napari.layers.Image),
            (self.labels_combo, napari.layers.Labels),
        ):
            current = combo.currentText()
            combo.clear()
            names = [ly.name for ly in self.viewer.layers if type(ly) is kind]
            combo.addItems(names)
            if current in names:
                combo.setCurrentText(current)

    def _pick_geff(self, edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "Candidate GEFF")
        if path:
            edit.setText(path)

    def _pick_dir(self, edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "Output folder")
        if path:
            edit.setText(path)

    def _pick_context(self, edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Context GEFF or CTC sequence folder (e.g. Fluo-N2DL-HeLa/01)"
        )
        if path:
            edit.setText(path)
            self.ctx_movie.setChecked(True)

    # setup
    def _inputs(self) -> dict[str, Any] | None:
        """Check the Setup choices; returns them, or None after a message."""
        work = self.work_edit.text().strip()
        if not work:
            show_warning("Pick an output folder first.")
            return None
        job: dict[str, Any] = {"work": Path(work), "candidate": None}
        if self.from_geff.isChecked():
            cand = self.cand_edit.text().strip()
            if not cand:
                show_warning("Pick the candidate GEFF.")
                return None
            job["candidate"] = cand
        else:
            name = self.labels_combo.currentText()
            images = self.images_edit.text().strip()
            image = self.image_combo.currentText()
            if not name or not (images or image):
                show_warning("Pick an image layer and a labels layer.")
                return None
            job["labels"] = np.asarray(self.viewer.layers[name].data)
            job["images"] = Path(images) if images else None
            if not images:
                layer = self.viewer.layers[image]
                data = layer.data[0] if layer.multiscale else layer.data
                if layer.rgb or np.ndim(data) != job["labels"].ndim:
                    show_warning(
                        "The image layer has several channels: open the channel to "
                        "track as its own layer first."
                    )
                    return None
                job["image_data"] = data
        mode = self.ctx_group.checkedId()
        if mode == 0 and not self.movie_edit.text().strip():
            show_warning("Pick the context movie (GEFF or CTC sequence folder).")
            return None
        job["mode"] = mode
        job["movie"] = self.movie_edit.text().strip()
        job["bank"] = mode == 1 or (mode == 2 and self.from_bank.isChecked())
        job["preset"] = self.preset.currentText()
        job["device"] = self.device.currentText()
        job["batch"] = self.batch.value()
        return job

    def start(self) -> None:
        """Build the inputs and track once, in the background."""
        job = self._inputs()
        if job is None:
            return
        self.track_btn.setEnabled(False)
        self._start_sweep(self.track_btn, "Tracking…")
        worker = thread_worker(self._setup, progress={"desc": "TabulaTrack"})(job)
        worker.yielded.connect(self.status.setText)
        worker.returned.connect(self._on_setup_done)
        worker.errored.connect(self._on_error)
        worker.start()

    def _setup(self, job: dict[str, Any]) -> Any:
        from tabulatrack.bank import load_bank
        from tabulatrack.io import candidate_graph, from_ctc
        from tabulatrack.tracker import TrackerConfig

        work: Path = job["work"]
        if job["candidate"] is None and job["images"] is None:
            yield "Saving the image layer…"
            job["images"] = _save_zarr(job["image_data"], work / "images.zarr")
        if job["candidate"] is None:
            yield "Building the candidate graph…"
            cand = candidate_graph(
                job["labels"], job["images"], work / "candidate.geff", overwrite=True
            )
        else:
            cand = Path(job["candidate"])
        contexts: list[Any] = []
        if job["mode"] == 0:
            movie = Path(job["movie"])
            yield "Building the context…"
            if movie.suffix != ".geff":  # a CTC sequence folder
                movie = from_ctc(movie, work / "context.geff", overwrite=True)
            else:
                movie = context_from_geff(movie, work / "context.geff")
            contexts.append(movie)
        if job["bank"]:
            yield "Loading the CTC context bank…"
            contexts.append(load_bank("ctc"))
        cfg = (
            TrackerConfig.bacteria()
            if job["preset"] == "bacteria"
            else (TrackerConfig.bank() if job["mode"] == 1 else TrackerConfig.ctc())
        )
        cfg = replace(cfg, device=job["device"])
        yield "Loading the candidate graph…"
        session = Session(cand, contexts or None, cfg, batch=job["batch"])
        yield "Scoring and solving…"
        self._quiet(session.retrack)
        return session

    @staticmethod
    def _quiet(fn: Any) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn()

    def _on_error(self, err: Exception) -> None:
        self.busy = False
        self._stop_sweep()
        self.track_btn.setEnabled(True)
        self._set_buttons(True)
        self.status.setText(f"Error: {err}")
        show_warning(f"TabulaTrack: {err}")

    def _on_setup_done(self, session: Session) -> None:
        self._stop_sweep()
        self.session = session
        self._load_masks()
        self.set_phase(1)
        self.status.setText("")
        self._show_tracks()
        MenuManager(self.viewer) if self.tracks_viewer.menu_manager is None else None
        self.tracks_viewer.menu_manager.initialize_menu(VIEW_TABS)
        self.tracks_viewer.menu_manager.set_foreground_tabs([NAME])
        self._block_edits(True)
        self._next_batch()

    def _load_masks(self) -> None:
        assert self.session is not None
        g = self.session.inputs.graph_full
        na = g.node_attrs(attr_keys=["node_id", "mask"])
        self._two_d = is_2d(g)
        shape = list(g.metadata["shape"])
        self._shape = [shape[0], *shape[2:]] if self._two_d else shape
        self._masks = dict(
            zip(na["node_id"].to_list(), na["mask"].to_list(), strict=True)
        )

    # tracks in napari-track-edit
    def _show_tracks(self) -> None:
        assert self.session is not None and self.session.pred is not None
        graph = display_graph(self.session.pred)
        tracks = Tracks(graph, time_attr="t", ndim=len(self._shape))
        if tracks.segmentation is not None:
            tracks.enable_features(["area"])  # as napari-track-edit's import does
        self.tracks_viewer.update_tracks(tracks, NAME)
        self.viewer.canvas.overlays.text.visible = False
        if self.ask_layer is None or self.ask_layer not in self.viewer.layers:
            self.ask_layer = self.viewer.add_labels(
                np.zeros(self._shape, dtype=np.uint8), name="question", opacity=1.0
            )
            self.ask_layer.contour = 2
            self.ask_layer.colormap = DirectLabelColormap(
                color_dict={0: "transparent", 1: ASK_COLOR, None: "transparent"}
            )
        self.ask_layer.visible = True  # update_tracks hides other label layers
        self.viewer.layers.move(
            self.viewer.layers.index(self.ask_layer), len(self.viewer.layers)
        )
        self._block_edits(self.phase == 1)

    def _block_edits(self, on: bool) -> None:
        """Turn napari-track-edit's edit actions off (Annotate) or back on (Edit)."""
        tv = self.tracks_viewer
        for name in EDIT_ACTIONS:
            if on:
                setattr(tv, name, self._edit_blocked)
            else:
                tv.__dict__.pop(name, None)
        targets = [self.viewer]
        layers = getattr(tv, "tracking_layers", None)
        for attr in ("seg_layer", "points_layer"):
            layer = getattr(layers, attr, None)
            if layer is not None:
                targets.append(layer)
        for target in targets:
            for name, keys in KEYMAP.items():
                handler = getattr(tv, name, None)
                for key in keys if handler is not None else ():
                    target.bind_key(key, handler, overwrite=True)
        seg = getattr(layers, "seg_layer", None)
        if seg is not None:
            seg.editable = not on
        self._bind_layer_keys()

    def _bind_layer_keys(self, *_: Any) -> None:
        """Answer keys during Annotate, also on every layer (layer keys win, e.g. x)."""
        for target in (self.viewer, *self.viewer.layers):
            for key, fn in self._keys.items():
                if self.phase == 1:
                    target.bind_key(key, fn, overwrite=True)
                elif target.keymap.get(coerce_keybinding(key)) is fn:
                    target.bind_key(key, None, overwrite=True)  # keep nTE's own z

    @staticmethod
    def _edit_blocked(*_: Any, **__: Any) -> None:
        show_info("Manual editing comes after Finish (TabulaTrack would undo it).")

    # questions
    def _next_batch(self) -> None:
        assert self.session is not None
        self.session.batch = self.batch.value()
        self.queries = self.session.propose()
        self.i = 0
        self._update_counts()
        if self.queries:
            self.show_query()
        else:
            self.clear_query()
            self.question.setText("No more questions: every link is answered.")

    def _update_counts(self) -> None:
        s = self.session
        assert s is not None
        lines = [f"Answers: {s.n_yes} yes, {s.n_no} no (+{s.n_implied} implied no)"]
        if s.n_changed is not None:
            lines.append(f"Last retrack: {s.n_changed} links changed")
        self.counts.setText("\n".join(lines))

    def _mask_region(self, node: int) -> tuple[tuple[slice, ...], np.ndarray]:
        m = self._masks[node]
        b = np.asarray(m.bbox)
        if self._two_d:
            return (slice(b[1], b[4]), slice(b[2], b[5])), m.mask[0]
        n = b.size // 2
        return tuple(slice(b[i], b[i + n]) for i in range(n)), m.mask

    def clear_query(self) -> None:
        """Remove the outlines of the current question."""
        self.flip_timer.stop()
        if self.ask_layer is None:
            return
        for t, sl in self._painted:
            self.ask_layer.data[(t, *sl)] = 0
        self._painted = []
        self.ask_layer.refresh()
        if self.tracks_viewer.tracks is not None:
            self.tracks_viewer.selected_nodes.clear()
        seg = getattr(self.tracks_viewer.tracking_layers, "seg_layer", None)
        if seg is not None:
            seg.opacity = 1.0

    def show_query(self) -> None:
        """Outline the two cells of the current question and zoom in."""
        q = self.queries[self.i]
        self.clear_query()
        assert self.ask_layer is not None
        lo, hi = [], []
        for node, t in ((q.src, q.t), (q.tgt, q.t + 1)):
            sl, mask = self._mask_region(node)
            view = self.ask_layer.data[(t, *sl)]
            view[mask] = 1
            self._painted.append((t, sl))
            lo.append([s.start for s in sl[-2:]])
            hi.append([s.stop for s in sl[-2:]])
        self.ask_layer.refresh()
        self.tracks_viewer.selected_nodes.add_list(
            [q.src + DISPLAY_OFFSET, q.tgt + DISPLAY_OFFSET]
        )
        seg = getattr(self.tracks_viewer.tracking_layers, "seg_layer", None)
        if seg is not None:
            seg.opacity = FADE
        self.question.setText(
            f"Question {self.i + 1}/{len(self.queries)}: is the earlier "
            f"<span style='color:{ASK_COLOR}'>outlined cell</span> the parent of "
            "the later one?"
        )
        self.detail.setText(f"link probability {q.p:.2f}")
        self._box = (np.min(lo, axis=0), np.max(hi, axis=0))
        self._look()
        QTimer.singleShot(0, self._look)  # after napari-track-edit's own centering
        self.flip_side = 0
        self.viewer.dims.set_point(0, q.t)
        if self.flip_box.isChecked():
            self.flip_timer.start(FLIP_MS)

    def _look(self) -> None:
        """Centre on both cells of the question, zoomed so that both fit."""
        lo, hi = self._box
        self.viewer.scene.camera.center = tuple((lo + hi) / 2)
        size = (hi - lo) * 1.5 + 40
        fit = 0.9 * np.min(np.asarray(self.viewer.canvas.size) / size)
        self.viewer.scene.camera.zoom = float(min(ZOOM, fit))

    def flip(self) -> None:
        """Show the other frame of the current question."""
        if self.busy or not self.queries or self.phase != 1:
            return
        self.flip_side = 1 - self.flip_side
        self.viewer.dims.set_point(0, self.queries[self.i].t + self.flip_side)

    def _on_flip_toggled(self, on: bool) -> None:
        if on and self.queries and not self.busy:
            self.flip_timer.start(FLIP_MS)
        else:
            self.flip_timer.stop()

    def decide(self, value: bool) -> None:
        """Answer the current question and move on."""
        if self.busy or not self.queries or self.phase != 1:
            return
        assert self.session is not None
        self.session.answer(self.queries[self.i].row, value)
        self._advance(True)

    def skip(self) -> None:
        """Leave the current question unanswered."""
        if self.busy or not self.queries or self.phase != 1:
            return
        self._advance(False)

    def undo(self) -> None:
        """Go back one question and take its answer back, if it had one."""
        if self.busy or self.phase != 1 or not self.steps:
            return
        assert self.session is not None
        q, answered = self.steps.pop()
        if answered:
            self.session.undo()
        if self.i > 0 and self.queries[self.i - 1] is q:
            self.i -= 1
        else:  # asked before the last retrack: ask it again first
            rest = [x for x in self.queries[self.i :] if x.row != q.row]
            self.queries = [*self.queries[: self.i], q, *rest]
        self._update_counts()
        self.show_query()

    def _advance(self, answered: bool) -> None:
        self.steps.append((self.queries[self.i], answered))
        self.i += 1
        self._update_counts()
        if self.i < len(self.queries):
            self.show_query()
        else:
            self.retrack()

    def _set_buttons(self, on: bool) -> None:
        for b in (
            self.yes_btn,
            self.no_btn,
            self.skip_btn,
            self.back_btn,
            self.retrack_btn,
            self.finish_btn,
        ):
            b.setEnabled(on)

    def retrack(self) -> None:
        """Retrack with the answers so far, in the background."""
        if self.busy or self.session is None:
            return
        if not self.session.can_score():
            show_info(
                "Retracking needs a 'yes' and a 'no'; the next question is a clear one."
            )
            self._next_batch()
            return
        self.busy = True
        self.clear_query()
        self._set_buttons(False)
        self._start_sweep(self.retrack_btn, "Retracking…")
        self.question.setText("Retracking: scoring every link and solving…")
        self.detail.setText("")
        worker = thread_worker(lambda: self._quiet(self.session.retrack))()
        worker.returned.connect(self._on_retracked)
        worker.errored.connect(self._on_error)
        worker.start()

    def _start_sweep(self, b: QPushButton, text: str) -> None:
        """Run a blue band across ``b`` (disabled) until ``_stop_sweep``."""
        self._stop_sweep()
        self._swept = (b, b.text())
        self._sweep_id += 1
        b.setText(text)
        self._sweep_step(self._sweep_id, 0.0)

    def _stop_sweep(self) -> None:
        if self._swept is not None:
            b, text = self._swept
            b.setText(text)
            b.setStyleSheet("")
            self._swept = None

    def _sweep_step(self, sweep_id: int, pos: float) -> None:
        if self._swept is None or sweep_id != self._sweep_id:
            return
        a, c = max(pos - 0.15, 0.0), min(pos + 0.15, 1.0)
        self._swept[0].setStyleSheet(
            "QPushButton:disabled {color: white; background: qlineargradient("
            "x1:0, y1:0, x2:1, y2:0, stop:0 #3a3f47, "
            f"stop:{a:.3f} #3a3f47, stop:{pos:.3f} #2563eb, "
            f"stop:{c:.3f} #3a3f47, stop:1 #3a3f47);}}"
        )
        QTimer.singleShot(40, lambda: self._sweep_step(sweep_id, (pos + 0.04) % 1.0))

    def _on_retracked(self, _pred: Any) -> None:
        self.busy = False
        self._stop_sweep()
        self._set_buttons(True)
        self._show_tracks()
        self._next_batch()

    # finish
    def finish(self) -> None:
        """Hand the tracks over to manual editing; TabulaTrack stops retracking."""
        answer = QMessageBox.question(
            self,
            "Finish",
            "After Finish, TabulaTrack no longer retracks and you edit the tracks "
            "by hand. This cannot be undone. Continue?",
        )
        if answer != QMessageBox.Yes:
            return
        self.clear_query()
        self.queries = []
        if self.ask_layer is not None and self.ask_layer in self.viewer.layers:
            self.viewer.layers.remove(self.ask_layer)
        self.ask_layer = None
        self.set_phase(2)
        self._block_edits(False)
        manager = self.tracks_viewer.menu_manager
        manager.initialize_menu(EDIT_TABS)
        tracks = self.tracks_viewer.tracks
        if tracks is not None:
            self.tracks_viewer.tracks_list.add_tracks(tracks, NAME)
        manager.set_foreground_tabs(["Editing && Selection"])
        self.status.setText(self._summary())

    def _summary(self) -> str:
        s = self.session
        if s is None:
            return ""
        return f"Answered {s.n_yes} yes and {s.n_no} no."

    # export
    def _solution(self) -> Any:
        tracks = self.tracks_viewer.tracks
        if tracks is None:
            show_warning("No tracks yet.")
            return None
        return tracker_graph(tracks.graph_solution, self._two_d)

    def export_geff(self) -> None:
        """Write the current tracks (with manual edits) as GEFF."""
        sol = self._solution()
        if sol is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save tracks as GEFF", "tracks.geff"
        )
        if path:
            if self.session is not None:  # so the GEFF can be used as context
                sol.metadata["path"] = self.session.inputs.graph_full.metadata["path"]
            sol.to_geff(path, overwrite=True)
            show_info(f"Saved {path}")

    def export_ctc(self) -> None:
        """Write the current tracks as a CTC result folder."""
        from tabulatrack.io import save_tracks

        sol = self._solution()
        if sol is None:
            return
        path = QFileDialog.getExistingDirectory(self, "CTC result folder (e.g. 01_RES)")
        if path:
            save_tracks(sol, path, ctc=True, overwrite=True)
            show_info(f"Saved {path}")


class TabulaTrackLauncher(QWidget):
    """npe2 entry: dock the TabulaTrack tab (via napari-track-edit), then go away."""

    # napari passes the viewer by this name (string annotations are not matched),
    # wrapped in a new proxy each time: unwrap it, or nTE's TracksViewer singleton
    # sees a new viewer on reopen and fails to rebind its keys
    def __init__(self, napari_viewer: napari.Viewer) -> None:
        super().__init__()
        viewer = getattr(napari_viewer, "__wrapped__", napari_viewer)
        open_widget(viewer)
        QTimer.singleShot(0, lambda: self._remove(viewer))

    def _remove(self, viewer: napari.Viewer) -> None:
        with contextlib.suppress(LookupError):
            viewer.window.remove_dock_widget(self)


def open_widget(viewer: napari.Viewer) -> TabulaTrackWidget:
    """Dock the TabulaTrack tab in ``viewer`` and return it."""
    tv = TracksViewer.get_instance(viewer)
    manager = tv.menu_manager or MenuManager(viewer)
    manager.initialize_menu({NAME: {"widget": TabulaTrackWidget, "location": "right"}})
    manager.set_tabbar_location("North")
    QTimer.singleShot(0, viewer.reset_view)
    widget: TabulaTrackWidget = manager.menu_widgets[NAME].widget()
    return widget
