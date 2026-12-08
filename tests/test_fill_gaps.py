import numpy as np
import polars as pl
import tracksdata as td
from tracksdata.nodes._mask import Mask

from tabulatrack.fill_gaps import InverseGradient, fill_gaps

SOL = td.DEFAULT_ATTR_KEYS.SOLUTION
SIZE, R = 48, 5


def _disc(cy: int, cx: int) -> Mask:
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
    return Mask(
        yy**2 + xx**2 <= R**2, np.array([cy - R, cx - R, cy + R + 1, cx + R + 1])
    )


def _graph(blocker: bool) -> tuple[td.graph.IndexedRXGraph, dict[str, int]]:
    """A cell at frames 0 and 2 linked over the missing frame 1.

    With ``blocker``, a large cell already covers the gap position in frame 1.
    """
    g = td.graph.IndexedRXGraph()
    for key, dtype, default in [
        ("y", pl.Float64, 0.0),
        ("x", pl.Float64, 0.0),
        ("label", pl.Int64, 0),
        ("orphan_prob", pl.Float64, 0.0),
    ]:
        g.add_node_attr_key(key, dtype, default)
    g.add_node_attr_key(td.DEFAULT_ATTR_KEYS.MASK, pl.Object, None)
    g.add_node_attr_key("bbox", pl.Array(pl.Int64, 4), np.zeros(4, int))
    for key, dtype, default in [
        ("delta_t", pl.Int64, 1),
        ("edge_is_gt", pl.Boolean, False),
        ("similarity", pl.Float64, -1.0),
        (td.DEFAULT_ATTR_KEYS.MATCHED_EDGE_MASK, pl.Boolean, False),
    ]:
        g.add_edge_attr_key(key, dtype, default)

    def node(t: int, mask: Mask) -> int:
        cy, cx = (mask.bbox[:2] + mask.bbox[2:]) / 2
        attrs = {"t": t, "y": cy, "x": cx, "label": 1, "orphan_prob": 0.0}
        return g.add_node({**attrs, "mask": mask, "bbox": mask.bbox})

    ids = {"a": node(0, _disc(24, 20)), "b": node(2, _disc(24, 28))}
    if blocker:
        big = np.ones((SIZE, SIZE), bool)
        ids["blocker"] = node(1, Mask(big, np.array([0, 0, SIZE, SIZE])))
    edge = {"delta_t": 2, "edge_is_gt": False, "similarity": -1.0}
    g.add_edge(
        ids["a"], ids["b"], {**edge, td.DEFAULT_ATTR_KEYS.MATCHED_EDGE_MASK: False}
    )
    return g, ids


def _images() -> np.ndarray:
    images = np.zeros((3, SIZE, SIZE), np.float32)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    for t, cx in enumerate((20, 24, 28)):
        images[t][(yy - 24) ** 2 + (xx - cx) ** 2 <= R**2] = 1.0
    return images


KW = {"num_iter": 5, "smoothing": 0}


def test_fill_gap_adds_a_cell() -> None:
    g, ids = _graph(blocker=False)
    grad = InverseGradient(None, g, sigma=1.0, images=_images())
    fill_gaps(grad, g, max_gap=2, dilation_radius=4, morph_snake_kwargs=KW)
    assert g.num_nodes() == 3
    new = (set(g.node_ids()) - set(ids.values())).pop()
    sol = g.edge_attrs(attr_keys=["source_id", "target_id", SOL]).filter(pl.col(SOL))
    links = set(zip(sol["source_id"], sol["target_id"], strict=True))
    assert links == {(ids["a"], new), (new, ids["b"])}


def test_filled_cell_inside_another_is_removed() -> None:
    g, ids = _graph(blocker=True)
    grad = InverseGradient(None, g, sigma=1.0, images=_images())
    fill_gaps(grad, g, max_gap=2, dilation_radius=4, morph_snake_kwargs=KW)
    na = g.node_attrs(attr_keys=["node_id", SOL])
    kept = set(na.filter(pl.col(SOL))["node_id"])
    assert kept == set(ids.values()), "the filled cell overlaps the blocker"
    sol = g.edge_attrs(attr_keys=["source_id", "target_id", SOL]).filter(pl.col(SOL))
    links = set(zip(sol["source_id"], sol["target_id"], strict=True))
    assert links == {(ids["a"], ids["b"])}, "the skip link is restored"


def test_no_skip_links_is_a_no_op() -> None:
    g, _ = _graph(blocker=False)
    g.update_edge_attrs(attrs={"delta_t": 1}, edge_ids=list(g.edge_ids()))
    n = g.num_nodes()
    grad = InverseGradient(None, g, sigma=1.0, images=_images())
    fill_gaps(grad, g, max_gap=2, dilation_radius=4, morph_snake_kwargs=KW)
    assert g.num_nodes() == n
