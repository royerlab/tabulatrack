from itertools import pairwise
from typing import Any

import numpy as np

from tabulatrack.features import GEOM, EdgeData


def pair_rows(x_a: np.ndarray, x_b: np.ndarray) -> np.ndarray:
    """Rows of the division head for link pairs: sum and absolute difference."""
    return np.concatenate([x_a + x_b, np.abs(x_a - x_b)], axis=1)


def fit_head(d: EdgeData, clf: Any, neg_per_pos: int, seed: int) -> Any | None:
    """Fit the division head on the context rows.

    Positives are the two true links of a dividing cell; negatives pair a cell's one
    true link with its closest rival. Returns ``None`` with fewer than 5 of either.
    """
    dist = d.X[:, GEOM]
    rng = np.random.default_rng(seed)
    order = np.argsort(d.src, kind="stable")
    s = d.src[order]
    bounds = np.r_[np.flatnonzero(np.r_[True, s[1:] != s[:-1]]), order.size]
    pos_a, pos_b, neg_a, neg_b = [], [], [], []
    for lo, hi in pairwise(bounds):
        rows = order[lo:hi]
        gt = rows[d.y[rows] == 1]
        if gt.size == 2:
            pos_a.append(int(gt[0]))
            pos_b.append(int(gt[1]))
        elif gt.size == 1 and rows.size >= 2:
            others = rows[rows != gt[0]]
            neg_a.append(int(gt[0]))
            neg_b.append(int(others[np.argmin(dist[others])]))
    keep = min(len(neg_a), neg_per_pos * len(pos_a))
    if len(pos_a) < 5 or keep < 5:
        return None
    sel = rng.choice(len(neg_a), size=keep, replace=False)
    a = np.array(pos_a + [neg_a[i] for i in sel], dtype=int)
    b = np.array(pos_b + [neg_b[i] for i in sel], dtype=int)
    y = np.r_[np.ones(len(pos_a), dtype=int), np.zeros(keep, dtype=int)]
    return clf.fit(pair_rows(d.X[a], d.X[b]), y)


def parent_div_proba(
    head: Any, d: EdgeData, sim: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Division probability of each cell with at least two candidate children.

    Each cell is scored on its two highest-scored links. Returns the cell ids and
    their probabilities.
    """
    order = np.lexsort((-sim, d.src))
    s = d.src[order]
    first = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    two = np.diff(np.r_[first, s.size]) >= 2
    if not two.any():
        return np.empty(0, dtype=int), np.empty(0)
    a, b = order[first[two]], order[first[two] + 1]
    proba = head.predict_proba(pair_rows(d.X[a], d.X[b]))[:, 1]
    return s[first[two]], np.asarray(proba, dtype=float)
