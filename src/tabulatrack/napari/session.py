"""Tracking session behind the napari widget: track, ask, answer, retrack.

No Qt here, so the loop can be tested without a viewer.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
import tracksdata as td
from tracksdata.nodes import Mask

from tabulatrack.features import EID, ES, ET, GEOM, EdgeData
from tabulatrack.solver import parental_softmax
from tabulatrack.tracker import (
    Context,
    TrackerConfig,
    TrackerInputs,
    _pool_contexts,
    load_inputs,
    score_edges,
    solve_from_proba,
)

NID = td.DEFAULT_ATTR_KEYS.NODE_ID
SOL = td.DEFAULT_ATTR_KEYS.SOLUTION
# napari-track-edit uses node ids as label values, and 0 is background
DISPLAY_OFFSET = 1


@dataclass
class Query:
    """One suggested link: whether ``src`` (frame ``t``) is the parent of ``tgt``.

    Asked as a yes/no question in the widget.
    """

    row: int
    src: int
    tgt: int
    t: int
    p: float
    margin: float


def _subset(d: EdgeData, idx: np.ndarray, y: np.ndarray) -> EdgeData:
    """The answered rows of ``d`` with the answers as labels."""
    src = d.src[idx]
    parents, n_children = np.unique(src[y == 1], return_counts=True)
    is_div = (y == 1) & np.isin(src, parents[n_children >= 2])
    info = d.info[idx].with_columns(
        pl.Series("edge_is_gt", y.astype(bool)), pl.Series("is_div", is_div)
    )
    return EdgeData(
        X=d.X[idx],
        info=info,
        y=y,
        src=src,
        tgt=d.tgt[idx],
        eid=d.eid[idx],
        is_div=is_div,
    )


def _distance_prior(d: EdgeData) -> np.ndarray:
    """Link scores before any answer: shorter links score higher."""
    dist = d.X[:, GEOM]
    scale = float(np.median(dist)) or 1.0
    p: np.ndarray = np.exp(-dist / scale)
    return p


class Session:
    """One movie: its candidate graph, the context and the answers so far.

    ``context`` is a context GEFF, a bank, several of them, or ``None`` (only the
    answers given in this session).
    """

    def __init__(
        self,
        candidate: str | Path,
        context: Context | Sequence[Context] | None,
        config: TrackerConfig,
        batch: int = 10,
    ) -> None:
        self.cfg, self.batch = config, batch
        self.inputs: TrackerInputs = load_inputs(
            candidate, [] if context is None else context
        )
        self.base = None if context is None else self.inputs.d_ctx
        d = self.d = self.inputs.d_infer
        self.known = np.full(d.y.size, -1)
        self.n_yes = self.n_no = 0
        self.rows_by_tgt: dict[int, np.ndarray] = {}
        order = np.argsort(d.tgt, kind="stable")
        bounds = np.flatnonzero(np.r_[True, np.diff(d.tgt[order]) != 0, True])
        for lo, hi in pairwise(bounds):
            self.rows_by_tgt[int(d.tgt[order[lo]])] = order[lo:hi]
        self.row_of_link = {
            (int(s), int(t)): i
            for i, (s, t) in enumerate(zip(d.src, d.tgt, strict=True))
        }
        self.p: np.ndarray = _distance_prior(d)
        self.sol = np.zeros(d.y.size, dtype=bool)
        self.pred: td.graph.BaseGraph | None = None
        self.n_changed: int | None = None

    # answers
    @property
    def n_implied(self) -> int:
        """False links implied by the answers (other parents of an answered cell)."""
        return int((self.known == 0).sum()) - self.n_no

    def answer(self, row: int, value: bool) -> None:
        """Record one answer; a true parent also rules out the other candidates."""
        if value:
            self.n_yes += 1
        else:
            self.n_no += 1
        self.known[row] = int(value)
        if value:
            for r in self.rows_by_tgt[int(self.d.tgt[row])]:
                if r != row:
                    self.known[r] = 0

    def can_score(self) -> bool:
        """Whether the context holds both true and false links."""
        y = self.context().y
        return bool((y == 1).any() and (y == 0).any())

    def context(self) -> EdgeData:
        """The context rows: the given context plus the answers."""
        idx = np.flatnonzero(self.known >= 0)
        parts = [] if self.base is None else [self.base]
        if idx.size or not parts:
            parts.append(_subset(self.d, idx, self.known[idx]))
        return _pool_contexts(parts)

    # score + solve
    def retrack(self) -> td.graph.BaseGraph:
        """Score every candidate link (if the context allows) and solve."""
        cfg = self.cfg
        if self.base is None:  # only answers: fit once on all of them
            cfg = replace(cfg, context_sampling=False)
        self.inputs.d_ctx = self.context()
        if self.can_score():
            self.p = score_edges(self.inputs, cfg)
        else:
            cfg = replace(cfg, div_head=False)
        pred = solve_from_proba(self.inputs, cfg, self.p)
        sol = np.zeros(self.d.y.size, dtype=bool)
        ea = pred.edge_attrs(attr_keys=[ES, ET])
        for s, t in ea.select([ES, ET]).iter_rows():
            r = self.row_of_link.get((int(s), int(t)))
            if r is not None:
                sol[r] = True
        if self.pred is not None:
            self.n_changed = int((sol != self.sol).sum())
        self.sol, self.pred = sol, pred
        return pred

    def expected_errors(self) -> float:
        """Sum of 1 - p over the chosen links."""
        return float((1.0 - self.p[self.sol]).sum())

    # suggestions
    def propose(self, k: int | None = None) -> list[Query]:
        """The unanswered cells whose parent is least clear, each with its best link."""
        d, p = self.d, self.p
        sim, tids, orphan = parental_softmax(p, d.tgt, self.cfg.temperature)
        orph = dict(zip(tids.tolist(), orphan.tolist(), strict=True))
        margin = np.full(p.size, np.nan)
        order = np.lexsort((-sim, d.tgt))
        ts = d.tgt[order]
        first = np.flatnonzero(np.r_[True, ts[1:] != ts[:-1]])
        for lo, hi in zip(first, np.r_[first[1:], order.size], strict=True):
            rows = order[lo:hi]
            runner = sim[rows[1]] if rows.size > 1 else 0.0
            margin[rows[0]] = sim[rows[0]] - max(runner, orph[int(d.tgt[rows[0]])])
        pool = np.flatnonzero(self.known < 0)
        m = margin[pool]
        has = ~np.isnan(m)
        unc = np.abs(p[pool] - 0.5)
        picks = pool[np.lexsort((unc, np.where(has, m, 0.0), ~has))][: k or self.batch]
        y = self.context().y
        if picks.size and not (y == 1).any():  # lead with the clearest link: a yes
            first = pool[np.argmax(np.where(has, m, -np.inf))]
            picks = np.r_[first, picks[picks != first]][: picks.size]
        elif picks.size and not (y == 0).any():  # lead with the least likely: a no
            first = pool[np.argmin(p[pool])]
            picks = np.r_[first, picks[picks != first]][: picks.size]
        t_of = self._node_t()
        return [
            Query(
                int(r),
                int(d.src[r]),
                int(d.tgt[r]),
                t_of[int(d.src[r])],
                float(sim[r]),
                float(margin[r]),
            )
            for r in picks
        ]

    def _node_t(self) -> dict[int, int]:
        if not hasattr(self, "_t_of"):
            na = self.inputs.graph_full.node_attrs(attr_keys=[NID, "t"])
            self._t_of = dict(zip(na[NID].to_list(), na["t"].to_list(), strict=True))
        return self._t_of


def is_2d(graph: td.graph.BaseGraph) -> bool:
    """Whether a candidate graph was built from a 2D movie."""
    return bool(graph.metadata.get("was_2d", False))


def display_graph(pred: td.graph.BaseGraph) -> td.graph.IndexedRXGraph:
    """A solution as napari-track-edit wants it: ids from 1, 2D masks for 2D movies."""
    two_d = is_2d(pred)
    axes = ["y", "x"] if two_d else ["z", "y", "x"]
    na = pred.node_attrs(attr_keys=[NID, "t", *axes, "mask"])
    g = td.graph.IndexedRXGraph()
    for key in axes:
        g.add_node_attr_key(key, pl.Float64, 0.0)
    g.add_node_attr_key(SOL, pl.Boolean, False)
    g.add_node_attr_key(td.DEFAULT_ATTR_KEYS.MASK, pl.Object, None)
    nb = 4 if two_d else 6
    g.add_node_attr_key(
        td.DEFAULT_ATTR_KEYS.BBOX, pl.Array(pl.Int64, nb), np.zeros(nb, dtype=np.int64)
    )
    g.add_edge_attr_key(SOL, pl.Boolean, False)
    nodes, ids = [], []
    for row in na.iter_rows(named=True):
        m: Mask = row["mask"]
        if two_d:
            b = m.bbox
            m = Mask(m.mask[0], bbox=np.array([b[1], b[2], b[4], b[5]]))
        nodes.append(
            {
                "t": int(row["t"]),
                **{a: float(row[a]) for a in axes},
                SOL: True,
                "mask": m,
                "bbox": np.asarray(m.bbox, dtype=np.int64),
            }
        )
        ids.append(int(row[NID]) + DISPLAY_OFFSET)
    g.bulk_add_nodes(nodes, indices=ids)
    ea = pred.edge_attrs(attr_keys=[ES, ET])
    g.bulk_add_edges(
        [
            {ES: int(s) + DISPLAY_OFFSET, ET: int(t) + DISPLAY_OFFSET, SOL: True}
            for s, t in ea.select([ES, ET]).iter_rows()
        ]
    )
    shape = list(pred.metadata["shape"])
    g.metadata.update(shape=[shape[0], *shape[2:]] if two_d else shape)
    return g


def solution_of(graph: td.graph.BaseGraph) -> td.graph.BaseGraph:
    """The solution (``solution == True``) of a napari-track-edit graph."""
    filters = []
    if SOL in graph.node_attr_keys():
        filters.append(td.NodeAttr(SOL) == True)  # noqa: E712
    if SOL in graph.edge_attr_keys():
        filters.append(td.EdgeAttr(SOL) == True)  # noqa: E712
    if not filters:
        return graph
    return graph.filter(*filters).subgraph().detach()


def save_as_context(
    candidate: str | Path, tracks: td.graph.BaseGraph, out: str | Path
) -> tuple[Path, int]:
    """Write the candidate graph with the links of ``tracks`` labelled as true.

    ``tracks`` is a napari-track-edit graph (ids shifted by ``DISPLAY_OFFSET``). Returns
    the path and the number of track links that are not candidate links (skipped).
    """
    graph, _ = td.graph.IndexedRXGraph.from_geff(str(candidate))
    ea = graph.edge_attrs(attr_keys=[EID, ES, ET])
    eid_of = {
        (int(s), int(t)): int(e) for e, s, t in ea.select([EID, ES, ET]).iter_rows()
    }
    sol = solution_of(tracks).edge_attrs(attr_keys=[ES, ET])
    links = [
        (int(s) - DISPLAY_OFFSET, int(t) - DISPLAY_OFFSET)
        for s, t in sol.select([ES, ET]).iter_rows()
    ]
    true = [eid_of[k] for k in links if k in eid_of]
    n_children: dict[int, int] = {}
    for s, _t in links:
        n_children[s] = n_children.get(s, 0) + 1
    div = [eid_of[(s, t)] for s, t in links if (s, t) in eid_of and n_children[s] >= 2]
    for key, ids in (("edge_is_gt", true), ("is_div", div)):
        if key in graph.edge_attr_keys():
            graph.remove_edge_attr_key(key)
        graph.add_edge_attr_key(key, pl.Boolean, False)
        graph.update_edge_attrs(attrs={key: True}, edge_ids=ids)
    out = Path(out)
    from tabulatrack.io import save_tracks

    save_tracks(graph, out, overwrite=True)
    return out, len(links) - len(true)


def tracker_graph(graph: td.graph.BaseGraph, two_d: bool) -> td.graph.IndexedRXGraph:
    """The solution of a napari-track-edit graph in the tracker's format.

    The inverse of ``display_graph``: original node ids, and for 2D movies a
    singleton z axis, as ``track`` returns it (for export).
    """
    sol = solution_of(graph)
    axes = ["y", "x"] if two_d else ["z", "y", "x"]
    na = sol.node_attrs(attr_keys=[NID, "t", *axes, "mask"])
    g = td.graph.IndexedRXGraph()
    for key in ("z", "y", "x"):
        g.add_node_attr_key(key, pl.Float64, 0.0)
    g.add_node_attr_key(td.DEFAULT_ATTR_KEYS.MASK, pl.Object, None)
    g.add_node_attr_key(
        td.DEFAULT_ATTR_KEYS.BBOX, pl.Array(pl.Int64, 6), np.zeros(6, dtype=np.int64)
    )
    nodes, ids = [], []
    for row in na.iter_rows(named=True):
        m: Mask = row["mask"]
        if two_d:
            b = m.bbox
            m = Mask(m.mask[None], bbox=np.array([0, b[0], b[1], 1, b[2], b[3]]))
        nodes.append(
            {
                "t": int(row["t"]),
                **{a: float(row.get(a) or 0.0) for a in "zyx"},
                "mask": m,
                "bbox": np.asarray(m.bbox, dtype=np.int64),
            }
        )
        ids.append(int(row[NID]) - DISPLAY_OFFSET)
    g.bulk_add_nodes(nodes, indices=ids)
    ea = sol.edge_attrs(attr_keys=[ES, ET])
    g.bulk_add_edges(
        [
            {ES: int(s) - DISPLAY_OFFSET, ET: int(t) - DISPLAY_OFFSET}
            for s, t in ea.select([ES, ET]).iter_rows()
        ]
    )
    shape = list(graph.metadata["shape"])
    g.metadata.update(shape=[shape[0], 1, *shape[1:]] if two_d else shape)
    if two_d:
        g.metadata["was_2d"] = True
    return g
