"""Build candidate and context graphs (GEFF) from images and segmentations.

Images and segmentations are read with ``hoct.load_array``: a TIFF stack, a folder with
one image per frame, a Zarr/OME-Zarr store, or (with ``hoct[bioio]``) other formats.
"""

import logging
import shutil
from pathlib import Path

import hoct
import numpy as np
import numpy.typing
import tracksdata as td
from hoct.features import create_graph
from hoct.features.graph import convert_to_3d

# candidate-graph parameters of the paper (geffneration scripts/ctc/ctc_to_geff.sh)
DISTANCE_THRESHOLD = 300.0
N_NEIGHBORS = 5
DELTA_T = 5

Labels = np.typing.ArrayLike | str | Path


def _not_empty_frame(record: logging.LogRecord) -> bool:
    # tracksdata warns for every frame offset without nodes (delta_t > 1 at the ends)
    return not record.getMessage().startswith("No nodes found for time point")


def _array(x: Labels) -> np.typing.ArrayLike:
    return hoct.load_array(x) if isinstance(x, str | Path) else x


def candidate_graph(
    labels: Labels,
    images: str | Path,
    out: str | Path,
    gt_graph: td.graph.BaseGraph | None = None,
    overwrite: bool = False,
) -> Path:
    """Build a candidate graph from a segmentation and write it as GEFF.

    ``labels`` is a (T, [Z,] Y, X) label array or a path. ``images`` is the path of the
    raw images; it is stored in the GEFF, where gap filling reads it back (do not move
    the images afterwards). With ``gt_graph`` (tracks with masks), links get
    ``edge_is_gt`` and ``is_div`` and the graph can be used as context.
    """
    out, images = Path(out), Path(images).absolute()
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} exists; pass overwrite=True")
        shutil.rmtree(out)
    image_array = hoct.load_array(images)
    # 2D movie: tracks to 3D, unless already (e.g. the output of ``track``)
    if (
        gt_graph is not None
        and np.ndim(image_array) == 3
        and "z" not in gt_graph.node_attr_keys()
    ):
        convert_to_3d(gt_graph)
    td_log = logging.getLogger("tracksdata.utils._logging")
    td_log.addFilter(_not_empty_frame)
    try:
        graph = create_graph(
            _array(labels),
            images=image_array,
            gt_graph=gt_graph,
            distance_threshold=DISTANCE_THRESHOLD,
            n_neighbors=N_NEIGHBORS,
            delta_t=DELTA_T,
            scale=None,
        )
    finally:
        td_log.removeFilter(_not_empty_frame)
    graph.metadata["path"] = str(images)
    out.parent.mkdir(parents=True, exist_ok=True)
    graph.to_geff(out)
    return out


def from_ctc(
    seq_dir: str | Path,
    out: str | Path,
    labels: Labels | None = None,
    overwrite: bool = False,
) -> Path:
    """Build a context graph from a Cell Tracking Challenge training sequence.

    ``seq_dir`` is the image folder of the sequence (e.g. ``Fluo-N2DL-HeLa/01``); the
    tracks are read from ``01_GT/TRA`` next to it. Candidates come from ``labels``,
    by default the CTC segmentation ``01_ERR_SEG``, as in the paper.
    """
    seq_dir = Path(seq_dir)
    if labels is None:
        labels = seq_dir.with_name(f"{seq_dir.name}_ERR_SEG")
    gt = ctc_tracks(seq_dir)
    return candidate_graph(labels, seq_dir, out, gt_graph=gt, overwrite=overwrite)


def ctc_tracks(seq_dir: str | Path) -> td.graph.BaseGraph:
    """Ground-truth tracks of a CTC sequence, as a graph (for evaluation)."""
    seq_dir = Path(seq_dir)
    gt = td.graph.IndexedRXGraph.from_ctc(
        seq_dir.with_name(f"{seq_dir.name}_GT") / "TRA"
    )
    if "z" not in gt.node_attr_keys():
        convert_to_3d(gt)
    return gt


def from_tracks(
    labels: Labels,
    images: str | Path,
    tracks: str | Path | td.graph.BaseGraph,
    out: str | Path,
    overwrite: bool = False,
) -> Path:
    """Build a context graph from your own tracks.

    ``tracks`` is a tracking solution with a ``mask`` per node (a GEFF path or a
    tracksdata graph), e.g. corrected tracks from napari-track-edit or the output of
    ``track``. Its cells are matched to the segmented cells by mask overlap.
    """
    if isinstance(tracks, str | Path):
        tracks = td.graph.IndexedRXGraph.from_geff(str(tracks))[0]
    if "mask" not in tracks.node_attr_keys():
        raise ValueError("tracks need a 'mask' per node")
    return candidate_graph(labels, images, out, gt_graph=tracks, overwrite=overwrite)


def save_tracks(
    graph: td.graph.BaseGraph,
    out: str | Path,
    ctc: bool = False,
    overwrite: bool = False,
) -> Path:
    """Write a tracking solution (the output of ``track``).

    As GEFF, or with ``ctc=True`` as a Cell Tracking Challenge result folder
    (``maskNNN.tif`` + ``res_track.txt``).
    """
    out = Path(out)
    if ctc:
        hoct.save_ctc(graph, out, overwrite=overwrite)
        return out
    graph.to_geff(out, overwrite=overwrite)
    return out
