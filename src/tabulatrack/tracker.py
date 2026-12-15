import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import tracksdata as td

from tabulatrack import div_head, postprocess
from tabulatrack.features import (
    EID,
    ES,
    ET,
    NID,
    EdgeData,
    F,
    X,
    Y,
    Z,
    hard_rank_pool,
    load_edge_data,
    sample_context,
)
from tabulatrack.fill_gaps import InverseGradient, fill_gaps
from tabulatrack.scorers import make_classifier
from tabulatrack.solver import parental_softmax, solve

# the stages of ``track``, printed when it is verbose
log = logging.getLogger("tabulatrack")
_out = logging.StreamHandler(sys.stdout)
_out.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s", "%H:%M:%S"))
log.addHandler(_out)


def _default_device() -> str:
    # as TabPFN picks it: cuda, else mps (Apple silicon), else cpu
    from tabpfn.utils import infer_devices

    return str(infer_devices("auto")[0].type)


@dataclass(frozen=True)
class TrackerConfig:
    """Every setting of the tracker.

    ``TrackerConfig.ctc()`` (the default) is the configuration of the paper for the
    CTC datasets, ``TrackerConfig.bacteria()`` the one for the bacteria benchmark
    and ``TrackerConfig.bank()`` the one for the CTC context bank.
    """

    context_sampling: bool = True
    n_regular: int = 500
    hard_rank_frac: float = 0.3
    ctx_neg_per_pos: int = 4

    model: str = "tabpfn-v3.5"
    n_draws: int = 3
    n_estimators: int = 8
    seed: int = 0

    temperature: float = 4.0

    div_head: bool = True
    div_head_neg: int = 4
    div_head_thresh: float = 0.9
    div_head_boost: float = 0.4

    ilp_appearance_weight: float = 0.5
    ilp_disappearance_weight: float = 0.25
    ilp_division_weight: float = 0.25
    ilp_node_weight: float = -10.0
    ilp_delta_t_weight: float = 0.5
    ilp_edge_bias: float = 0.5
    solver_preference: str | list[str] | None = None

    swap_fix_min_p: float = 0.7
    swap_fix_max_p: float = 0.999
    drop_forced: float = 0.01
    gap_bridge: float = 4.0
    gap_bridge_min_orphan: float = 3.0

    fill_gaps_sigma: float = 3.0
    fill_gaps_max_gap: int = 2
    fill_gaps_dilation_radius: int = 25
    fill_gaps_morph_snake: dict[str, int] = field(
        default_factory=lambda: {"num_iter": 5, "smoothing": 0}
    )

    device: str = field(default_factory=_default_device)

    @classmethod
    def ctc(cls) -> "TrackerConfig":
        """Configuration for the CTC datasets (the default)."""
        return cls()

    @classmethod
    def bacteria(cls) -> "TrackerConfig":
        """Configuration for the bacteria benchmark (Causilo scorer)."""
        return replace(
            cls(),
            model="causilo",
            ilp_appearance_weight=2.0,
            ilp_division_weight=1.0,
            gap_bridge=0.0,
        )

    @classmethod
    def bank(cls) -> "TrackerConfig":
        """Configuration for the CTC context bank: fit once on all bank rows."""
        # a bank is small: fit once on all its rows
        return replace(cls(), context_sampling=False)


@dataclass
class TrackerInputs:
    """Query rows, context rows and the candidate graph of one movie."""

    d_infer: EdgeData
    d_ctx: EdgeData
    graph_dt1: td.graph.BaseGraph
    graph_full: td.graph.BaseGraph
    candidate_path: Path
    images: Any = None


def _pool_contexts(parts: list[EdgeData]) -> EdgeData:
    if len(parts) == 1:
        return parts[0]
    tops = [int(max(d.src.max(), d.tgt.max())) + 1 if d.y.size else 0 for d in parts]
    offsets = np.cumsum([0, *tops[:-1]]).tolist()
    info = pl.concat(
        [
            d.info.with_columns(
                [(pl.col(ES) + o).alias(ES), (pl.col(ET) + o).alias(ET)]
            )
            for d, o in zip(parts, offsets, strict=True)
        ],
        how="diagonal_relaxed",
    )
    y = np.concatenate([d.y for d in parts])
    return EdgeData(
        X=np.vstack([d.X for d in parts]),
        info=info,
        y=y,
        src=np.concatenate([d.src + o for d, o in zip(parts, offsets, strict=True)]),
        tgt=np.concatenate([d.tgt + o for d, o in zip(parts, offsets, strict=True)]),
        eid=np.arange(y.size),
        is_div=np.concatenate([d.is_div for d in parts]),
    )


def _rows(d: EdgeData, idx: np.ndarray) -> EdgeData:
    return EdgeData(
        X=d.X[idx],
        info=d.info[idx],
        y=d.y[idx],
        src=d.src[idx],
        tgt=d.tgt[idx],
        eid=d.eid[idx],
        is_div=d.is_div[idx],
    )


def _load_graph(path: Path) -> td.graph.BaseGraph:
    return td.graph.IndexedRXGraph.from_geff(str(path))[0]


Context = str | Path | EdgeData


def _context_data(c: Context) -> EdgeData:
    return c if isinstance(c, EdgeData) else load_edge_data(c, max_delta_t=1)


def load_inputs(
    candidate: str | Path,
    context: Context | Sequence[Context],
    images: Any = None,
) -> TrackerInputs:
    """Load the movie to track and its context.

    ``images`` (a path or an array) replaces the raw-image path stored in the candidate
    GEFF, e.g. when the images have moved.
    """
    candidate = Path(candidate)
    contexts: list[Context] = (
        [context] if isinstance(context, str | Path | EdgeData) else list(context)
    )
    graph_dt1 = _load_graph(candidate)
    ea = graph_dt1.edge_attrs(attr_keys=[EID, "delta_t"])
    graph_dt1.bulk_remove_edges(ea.filter(pl.col("delta_t") > 1)[EID].to_list())
    d_infer = load_edge_data(candidate, max_delta_t=1)
    parts = [_context_data(c) for c in contexts]
    return TrackerInputs(
        d_infer=d_infer,
        # no context: an empty one, to be filled later (e.g. by the napari widget)
        d_ctx=_pool_contexts(parts) if parts else _rows(d_infer, np.zeros(0, int)),
        graph_dt1=graph_dt1,
        graph_full=_load_graph(candidate),
        candidate_path=candidate,
        images=images,
    )


def _classifier(cfg: TrackerConfig) -> Any:
    return make_classifier(cfg.model, cfg.n_estimators, cfg.device)


def score_edges(inputs: TrackerInputs, cfg: TrackerConfig) -> np.ndarray:
    """Probability of each candidate link of the movie being a true link.

    The scorer is fitted on ``n_draws`` context samples and the predictions are
    averaged.
    """
    log.info("scoring the links with %s on %s", cfg.model, cfg.device)
    clf = _classifier(cfg)
    d_ctx, X_infer = inputs.d_ctx, inputs.d_infer.X
    if not cfg.context_sampling:
        clf.fit(d_ctx.X, d_ctx.y)
        p = clf.predict_proba(X_infer)
        return np.asarray(p[:, list(clf.classes_).index(1)], dtype=float)
    hard_pool, hard_rivals = hard_rank_pool(d_ctx)
    hard_take = min(round(cfg.hard_rank_frac * hard_pool.size), cfg.n_regular)
    draws = []
    for k in range(cfg.n_draws):
        log.info("fit %d of %d", k + 1, cfg.n_draws)
        seed_k = cfg.seed + k
        ctx_idx = sample_context(d_ctx.info, cfg.n_regular, cfg.ctx_neg_per_pos, seed_k)
        if hard_pool.size and hard_take:
            take = np.random.default_rng(seed_k).choice(
                hard_pool, size=min(hard_take, hard_pool.size), replace=False
            )
            riv = [hard_rivals[int(i)] for i in take if hard_rivals[int(i)].size]
            add = np.concatenate([take, *riv]).astype(int)
            ctx_idx = np.concatenate([ctx_idx, add])
        clf.fit(d_ctx.X[ctx_idx], d_ctx.y[ctx_idx])
        p = clf.predict_proba(X_infer)
        classes = list(clf.classes_)
        draws.append(
            p[:, classes.index(1)] if 1 in classes else np.zeros(X_infer.shape[0])
        )
    return np.vstack(draws).mean(axis=0)


def _solver_config(inputs: TrackerInputs, cfg: TrackerConfig, sim: np.ndarray) -> Any:
    import hoct.tracking as ht

    config = ht.ILPSolverConfig.default().model_copy(
        update={
            "tracklet_solver": False,
            "appearance_weight": cfg.ilp_appearance_weight,
            "disappearance_weight": cfg.ilp_disappearance_weight,
            "division_weight": cfg.ilp_division_weight,
            "node_weight": cfg.ilp_node_weight,
            "delta_t_weight": cfg.ilp_delta_t_weight,
            "edge_bias": cfg.ilp_edge_bias,
            "solver_preference": cfg.solver_preference,
        }
    )
    if not cfg.div_head:
        return config
    log.info("scoring the divisions")
    head = div_head.fit_head(inputs.d_ctx, _classifier(cfg), cfg.div_head_neg, cfg.seed)
    if head is None:
        return config
    nodes, p_div = div_head.parent_div_proba(head, inputs.d_infer, sim)
    base = cfg.ilp_division_weight
    if "div_cost" not in inputs.graph_dt1.node_attr_keys():
        inputs.graph_dt1.add_node_attr_key("div_cost", pl.Float32, base)
    gate = np.clip((p_div - cfg.div_head_thresh) / (1.0 - cfg.div_head_thresh), 0, 1)
    inputs.graph_dt1.update_node_attrs(
        attrs={
            "div_cost": [float(base * (1.0 - cfg.div_head_boost * v)) for v in gate]
        },
        node_ids=[int(n) for n in nodes],
    )
    return config.model_copy(update={"division_weight": td.NodeAttr("div_cost")})


def _repair(
    inputs: TrackerInputs, cfg: TrackerConfig, proba: np.ndarray, ids: np.ndarray
) -> np.ndarray:
    d = inputs.d_infer
    disp = d.X[:, [F + Z, F + Y, F + X]] - d.X[:, [Z, Y, X]]
    acc = np.isin(d.eid, ids)
    swaps = postprocess.find_swaps(
        d.src, d.tgt, acc, proba, disp, cfg.swap_fix_min_p, cfg.swap_fix_max_p
    )
    for i1, i2, j1, j2 in swaps:
        acc[[i1, i2]] = False
        acc[[j1, j2]] = True
    if swaps:
        ids = d.eid[acc]
    keep = np.isin(d.eid, ids)
    return d.eid[keep & ~(proba < cfg.drop_forced)]


def _solution_graph(graph: td.graph.BaseGraph, ids: np.ndarray) -> td.graph.BaseGraph:
    key = td.DEFAULT_ATTR_KEYS.SOLUTION
    if key not in graph.edge_attr_keys():
        graph.add_edge_attr_key(key, pl.Boolean, False)
    else:
        graph.update_edge_attrs(attrs={key: False}, edge_ids=graph.edge_ids())
    graph.update_edge_attrs(attrs={key: True}, edge_ids=list(ids))
    pred = graph.filter(node_ids=graph.node_ids()).subgraph().detach()
    _drop_unflagged(pred)
    return pred


def _drop_unflagged(pred: td.graph.BaseGraph) -> None:
    """Remove the links and cells that are not flagged as solution, in place."""
    key = td.DEFAULT_ATTR_KEYS.SOLUTION
    ea = pred.edge_attrs(attr_keys=[EID, key])
    pred.bulk_remove_edges(ea.filter(~pl.col(key))[EID].to_list())
    if key in pred.node_attr_keys():  # cells are only flagged by gap filling
        na = pred.node_attrs(attr_keys=[NID, key])
        pred.bulk_remove_nodes(na.filter(~pl.col(key))[NID].to_list())


def _bridge_and_fill(
    inputs: TrackerInputs, cfg: TrackerConfig, ids: np.ndarray
) -> td.graph.BaseGraph:
    if cfg.gap_bridge <= 0.0:
        return _solution_graph(inputs.graph_dt1, ids)
    log.info("bridging and filling gaps")
    d2 = load_edge_data(inputs.candidate_path, max_delta_t=2, raw=True)
    bridges = postprocess.find_bridges(
        inputs.d_infer,
        np.isin(inputs.d_infer.eid, ids),
        d2,
        cfg.gap_bridge,
        cfg.gap_bridge_min_orphan,
    )
    graph = inputs.graph_full if bridges.size else inputs.graph_dt1
    pred = _solution_graph(graph, np.concatenate([ids, bridges]))
    grad = InverseGradient(
        inputs.candidate_path, pred, cfg.fill_gaps_sigma, inputs.images
    )
    fill_gaps(
        grad,
        pred,
        cfg.fill_gaps_max_gap,
        cfg.fill_gaps_dilation_radius,
        cfg.fill_gaps_morph_snake,
    )
    _drop_unflagged(pred)  # the bridged link of each filled gap, and empty fills
    return pred


def solve_from_proba(
    inputs: TrackerInputs, cfg: TrackerConfig, proba: np.ndarray
) -> td.graph.BaseGraph:
    """Tracks from link probabilities (deterministic).

    Normalization per target, division head, ILP, swap repair, gap bridging and
    gap filling.
    """
    sim, tgt_ids, orphan = parental_softmax(proba, inputs.d_infer.tgt, cfg.temperature)
    config = _solver_config(inputs, cfg, sim)
    log.info("solving the ILP")
    ids = solve(inputs.graph_dt1, inputs.d_infer.eid, sim, tgt_ids, orphan, config)
    kept = _repair(inputs, cfg, proba, np.asarray(ids))
    return _bridge_and_fill(inputs, cfg, kept)


def track(
    candidate: str | Path,
    context: Context | Sequence[Context],
    config: TrackerConfig | None = None,
    images: Any = None,
    verbose: bool = True,
) -> td.graph.BaseGraph:
    """Track a movie.

    Parameters
    ----------
    candidate : str or Path
        Candidate graph (GEFF) of the movie to track, e.g. from
        ``tabulatrack.io.candidate_graph``.
    context : str, Path, EdgeData or a sequence of them
        Labelled links: a context GEFF (``tabulatrack.io.from_ctc`` or
        ``from_tracks``), a bank (``tabulatrack.bank.load_bank``), or several,
        pooled.
    config : TrackerConfig, optional
        Settings; ``TrackerConfig.ctc()`` by default.
    images : str, Path or array, optional
        Raw images of the movie, for gap filling. By default they are read from the
        path stored in the candidate GEFF; pass them when the images have moved.
    verbose : bool, optional
        Print each stage as it starts (the default).

    Returns
    -------
    tracksdata graph
        The tracks: the cells and the selected links.
    """
    cfg = config or TrackerConfig.ctc()
    log.setLevel(logging.INFO if verbose else logging.WARNING)
    log.info("loading the candidate graph and the context")
    inputs = load_inputs(candidate, context, images)
    n_links, n_ctx = inputs.d_infer.y.size, inputs.d_ctx.y.size
    log.info("%d candidate links, %d context links", n_links, n_ctx)
    pred = solve_from_proba(inputs, cfg, score_edges(inputs, cfg))
    log.info("done: %d cells, %d links", pred.num_nodes(), pred.num_edges())
    return pred
