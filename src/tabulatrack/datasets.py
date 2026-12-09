"""Download Cell Tracking Challenge training datasets (used by the examples)."""

from pathlib import Path

import pooch
import tracksdata as td
from hoct.features.graph import convert_to_3d

URL = "https://data.celltrackingchallenge.net/training-datasets/{}.zip"


def fetch_ctc(dataset: str, root: str | Path = "data") -> Path:
    """Download and unpack ``dataset`` (e.g. ``"PhC-C2DH-U373"``) into ``root``.

    Returns the dataset folder, with one subfolder per sequence (``01``, ``02``, ...).
    The CTC data has its own conditions of use
    (https://celltrackingchallenge.net/datasets/): cite the CTC when you publish
    results obtained with it.
    """
    root = Path(root)
    if not (root / dataset).exists():
        pooch.retrieve(
            URL.format(dataset),
            known_hash=None,
            path=root,
            processor=pooch.Unzip(extract_dir="."),
        )
    return root / dataset


def ctc_tracks(seq_dir: str | Path) -> td.graph.BaseGraph:
    """Ground-truth tracks of a CTC sequence, as a graph (for evaluation)."""
    seq_dir = Path(seq_dir)
    gt = td.graph.IndexedRXGraph.from_ctc(
        seq_dir.with_name(f"{seq_dir.name}_GT") / "TRA"
    )
    if "z" not in gt.node_attr_keys():
        convert_to_3d(gt)
    return gt
