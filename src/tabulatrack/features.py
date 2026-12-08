from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import tracksdata as td
from scipy.spatial import cKDTree
from tracksdata.utils._dataframe import unpack_array_attrs

NID = td.DEFAULT_ATTR_KEYS.NODE_ID
ES = td.DEFAULT_ATTR_KEYS.EDGE_SOURCE
ET = td.DEFAULT_ATTR_KEYS.EDGE_TARGET
EID = td.DEFAULT_ATTR_KEYS.EDGE_ID

NODE_FEATURES = [
    "t",
    "z",
    "y",
    "x",
    "equivalent_diameter_area",
    "intensity_min",
    "intensity_max",
    "intensity_mean",
    "intensity_std",
    "inertia_tensor",
    "border_dist",
]
F = 19
Z, Y, X = 1, 2, 3
DIAM, INT_MEAN = 4, 7
GEOM = 3 * F


@dataclass
class EdgeData:
    """Candidate links as table rows.

    ``X`` holds the features, ``info`` the link table, ``y`` the labels (1 for a true
    link), ``src``/``tgt`` the node ids, ``eid`` the edge ids and ``is_div`` the
    division flags.
    """

    X: np.ndarray
    info: pl.DataFrame
    y: np.ndarray
    src: np.ndarray
    tgt: np.ndarray
    eid: np.ndarray
    is_div: np.ndarray


def frame_shift(
    pos: np.ndarray, t_node: np.ndarray, span: float = 3.0, coarse: float = 4.0
) -> dict[float, np.ndarray]:
    """Global (y, x) shift between consecutive frames, per frame.

    Found by a grid search that minimizes the mean nearest-neighbour distance.
    """
    frames = {float(tt): pos[t_node == tt] for tt in np.unique(t_node)}
    nn = [cKDTree(p).query(p, k=2)[0][:, 1] for p in frames.values() if len(p) >= 2]
    spacing = float(np.median(np.concatenate(nn))) if nn else 0.0
    half = coarse * np.ceil(span * spacing / coarse)
    grid = np.arange(-half, half + coarse, coarse)
    fine = np.arange(-coarse, coarse + coarse / 4, coarse / 4)
    out: dict[float, np.ndarray] = {}
    for tt in sorted(frames):
        nxt = frames.get(tt + 1)
        if nxt is None:
            out[tt] = np.zeros(2)
            continue
        tree = cKDTree(frames[tt])
        sub = nxt if len(nxt) <= 200 else nxt[:: max(len(nxt) // 200, 1)]
        # coarse grid, all shifts at once; argmin keeps the first minimum (dy-major)
        shifts = np.stack(np.meshgrid(grid, grid, indexing="ij"), -1).reshape(-1, 2)
        vals = np.empty(len(shifts))
        step = max(1, 2_000_000 // max(len(sub), 1))
        for lo in range(0, len(shifts), step):
            pts = sub[None] - shifts[lo : lo + step, None]
            dist = tree.query(pts.reshape(-1, 2))[0].reshape(len(pts), len(sub))
            vals[lo : lo + step] = dist.mean(axis=1)
        k = int(np.argmin(vals))
        best, best_v = shifts[k].copy(), float(vals[k])
        for dy in fine:
            for dx in fine:
                c = best + np.array([dy, dx])
                v = float(tree.query(sub - c)[0].mean())
                if v < best_v:
                    best_v, best = v, c
        out[tt] = best
    return out


def geometry(X_src: np.ndarray, X_tgt: np.ndarray) -> np.ndarray:
    """Geometry features of each link.

    Distance, distance per mean cell diameter, log ratio of diameters, log ratio of
    mean intensities and the axial fraction of the displacement.
    """
    eps = 1e-8
    d = X_src[:, [Z, Y, X]] - X_tgt[:, [Z, Y, X]]
    dist = np.sqrt((d**2).sum(axis=1))
    mean_diam = 0.5 * (X_src[:, DIAM] + X_tgt[:, DIAM])
    log_diam = np.log((X_tgt[:, DIAM] + eps) / (X_src[:, DIAM] + eps))
    log_int = np.log((X_tgt[:, INT_MEAN] + eps) / (X_src[:, INT_MEAN] + eps))
    return np.column_stack(
        [
            dist,
            dist / (mean_diam + eps),
            log_diam,
            log_int,
            np.abs(d[:, 0]) / (dist + eps),
        ]
    )


def load_edge_data(path: str | Path, max_delta_t: int, raw: bool = False) -> EdgeData:
    """Load the links of a candidate GEFF as table rows.

    Links span at most ``max_delta_t`` frames. With ``raw``, rows hold the source
    and target node features only, without registration, centring and geometry.
    """
    graph, _ = td.graph.IndexedRXGraph.from_geff(
        str(path), geff_read_kwargs={"node_props": NODE_FEATURES}
    )
    na = graph.node_attrs(attr_keys=[NID, *NODE_FEATURES])
    na = na.with_columns(pl.col("inertia_tensor").cast(pl.Array(pl.Float32, (3, 3))))
    X_nodes = unpack_array_attrs(na.select(NODE_FEATURES)).to_numpy()
    rows = na.select(NID).with_row_index("row")
    labels = [k for k in ("edge_is_gt", "is_div") if k in graph.edge_attr_keys()]
    edges = graph.edge_attrs(attr_keys=[EID, ES, ET, "delta_t", *labels])
    # a query graph without ground truth has no labels
    edges = edges.with_columns(
        [pl.lit(False).alias(k) for k in ("edge_is_gt", "is_div") if k not in labels]
    )
    info = (
        edges.select([EID, ES, ET, "edge_is_gt", "delta_t", "is_div"])
        .join(rows.rename({"row": "src_row", NID: ES}), on=ES)
        .join(rows.rename({"row": "tgt_row", NID: ET}), on=ET)
        .sort(EID)
    )
    X_src = X_nodes[info["src_row"].to_numpy()]
    X_tgt = X_nodes[info["tgt_row"].to_numpy()]

    if not raw:
        p = np.vstack([X_src[:, [Y, X]], X_tgt[:, [Y, X]]]).astype(float)
        t_all = np.concatenate([X_src[:, 0], X_tgt[:, 0]]).astype(float)
        ids = np.concatenate([info[ES].to_numpy(), info[ET].to_numpy()])
        _, first = np.unique(ids, return_index=True)
        shifts = frame_shift(p[first], t_all[first])
        off = np.stack([shifts.get(float(t), np.zeros(2)) for t in X_src[:, 0]])
        X_tgt = X_tgt.copy()
        X_tgt[:, Y] -= off[:, 0]
        X_tgt[:, X] -= off[:, 1]
        centre = np.median(X_nodes[:, [Y, X]], axis=0)
        A_src, A_tgt = X_src.copy(), X_tgt.copy()
        for a in (A_src, A_tgt):
            a[:, [Y, X]] -= centre
        X_edges = np.concatenate(
            [A_src, A_tgt, X_src - X_tgt, geometry(X_src, X_tgt)], axis=1
        )
    else:
        X_edges = np.concatenate([X_src, X_tgt], axis=1)

    keep = info["delta_t"].to_numpy() <= max_delta_t
    X_edges, info = X_edges[keep], info.filter(keep)
    return EdgeData(
        X=X_edges,
        info=info,
        y=info["edge_is_gt"].to_numpy().astype(int),
        src=info[ES].to_numpy(),
        tgt=info[ET].to_numpy(),
        eid=info[EID].to_numpy(),
        is_div=info["is_div"].to_numpy().astype(bool),
    )


def sample_context(
    info: pl.DataFrame, n_regular: int, neg_per_pos: int, seed: int
) -> np.ndarray:
    """Indices of the context rows for one fit.

    Up to ``n_regular`` true links plus every division link, and up to
    ``neg_per_pos`` false links into the target of each sampled true link.
    """
    rng = np.random.default_rng(seed)
    y = info["edge_is_gt"].to_numpy().astype(int)
    is_div = info["is_div"].to_numpy().astype(bool)
    tgt = info[ET].to_numpy()
    regular = np.flatnonzero((y == 1) & ~is_div)
    div = np.flatnonzero((y == 1) & is_div)
    seed_pos = np.unique(
        np.concatenate(
            [rng.choice(regular, size=min(n_regular, regular.size), replace=False), div]
        )
    )
    neg = np.flatnonzero(y == 0)
    seed_neg = neg[np.isin(tgt[neg], list(set(tgt[seed_pos].tolist())))]
    if seed_neg.size:
        seed_neg = seed_neg[np.argsort(tgt[seed_neg], kind="stable")]
        keys = tgt[seed_neg]
        starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        kept = []
        for s0, e0 in zip(starts, np.r_[starts[1:], keys.size], strict=True):
            grp = seed_neg[s0:e0]
            if grp.size > neg_per_pos:
                grp = rng.choice(grp, size=neg_per_pos, replace=False)
            kept.append(grp)
        seed_neg = np.concatenate(kept)
    return np.concatenate([seed_pos, seed_neg])


def hard_rank_pool(d: EdgeData) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """True links that are not the shortest link into their target.

    Returns these links and, for each, its false rivals.
    """
    dist = d.X[:, GEOM]
    order = np.lexsort((dist, d.tgt))
    t_sorted = d.tgt[order]
    starts = np.flatnonzero(np.r_[True, t_sorted[1:] != t_sorted[:-1]])
    rank_sorted = np.arange(order.size) - np.repeat(
        starts, np.diff(np.r_[starts, order.size])
    )
    rank = np.empty(order.size, dtype=int)
    rank[order] = rank_sorted
    y = d.y.astype(bool)
    hard = np.flatnonzero(y & (rank >= 1))
    by_target: dict[int, list[int]] = {}
    for i, t in enumerate(d.tgt):
        by_target.setdefault(int(t), []).append(i)
    rivals = {
        int(i): np.array(
            [j for j in by_target[int(d.tgt[i])] if j != i and not y[j]], dtype=int
        )
        for i in hard
    }
    return hard, rivals
