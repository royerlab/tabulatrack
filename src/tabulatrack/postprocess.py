import numpy as np

from tabulatrack.features import EdgeData, F, X, Y, Z


def find_swaps(
    src: np.ndarray,
    tgt: np.ndarray,
    accepted: np.ndarray,
    proba: np.ndarray,
    disp: np.ndarray,
    min_p: float,
    max_p: float,
) -> list[tuple[int, int, int, int]]:
    """Pairs of accepted links whose targets are better swapped.

    A swap must shorten the total displacement and is only allowed while both links
    score below ``min_p`` (and neither above ``max_p``). Returns row indices
    ``(i1, i2, j1, j2)``: accept ``j1``, ``j2`` instead of ``i1``, ``i2``.
    """
    edge = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(src, tgt, strict=True))}
    by_src: dict[int, int] = {}
    for i in np.flatnonzero(accepted):
        s, t = int(src[i]), int(tgt[i])
        by_src[s] = -1 if s in by_src else t
    length = np.sqrt((disp**2).sum(axis=1))
    rivals: dict[int, list[int]] = {}
    for k, t in enumerate(tgt):
        rivals.setdefault(int(t), []).append(k)
    cand: list[tuple[float, int, int, int, int]] = []
    for a, ta in by_src.items():
        if ta < 0:
            continue
        i1 = edge.get((a, ta))
        if i1 is None:
            continue
        for j2 in rivals.get(ta, ()):
            b = int(src[j2])
            if b <= a:
                continue
            tb = by_src.get(b, -1)
            if tb < 0:
                continue
            i2, j1 = edge.get((b, tb)), edge.get((a, tb))
            if i2 is None or j1 is None:
                continue
            p_taken = (float(proba[i1]), float(proba[i2]))
            if min(p_taken) >= min_p or max(p_taken) >= max_p:
                continue
            gain = float(length[i1] + length[i2] - length[j1] - length[j2])
            balanced = min(float(proba[j1]), float(proba[j2])) > min(p_taken)
            if gain > 0.0 and balanced:
                cand.append((gain, i1, i2, j1, j2))
    cand.sort(reverse=True)
    used: set[int] = set()
    out: list[tuple[int, int, int, int]] = []
    for _, i1, i2, j1, j2 in cand:
        nodes = {int(src[i1]), int(src[i2]), int(tgt[i1]), int(tgt[i2])}
        if nodes & used:
            continue
        used |= nodes
        out.append((i1, i2, j1, j2))
    return out


def find_bridges(
    d1: EdgeData, accepted: np.ndarray, d2: EdgeData, mult: float, min_orphan: float
) -> np.ndarray:
    """Links over one missing frame that join a dead end to an orphan cell.

    Only short links (at most ``mult`` times the median step per frame) into cells
    whose nearest candidate parent is far away. Returns their edge ids.
    """
    step = np.sqrt(
        ((d1.X[:, [F + Z, F + Y, F + X]] - d1.X[:, [Z, Y, X]]) ** 2).sum(axis=1)
    )
    unit = float(np.median(step[accepted])) if accepted.any() else 0.0
    if unit <= 0.0:
        return np.empty(0, dtype=int)

    orphans = set(d1.tgt.tolist()) - set(d1.tgt[accepted].tolist())
    best: dict[int, float] = {}
    for i in range(d1.eid.size):
        t = int(d1.tgt[i])
        best[t] = min(best.get(t, np.inf), float(step[i]))
    orphans = {t for t in orphans if best.get(t, np.inf) >= min_orphan * unit}
    dead_ends = set(d1.src.tolist()) - set(d1.src[accepted].tolist())
    if not orphans or not dead_ends:
        return np.empty(0, dtype=int)

    dt = d2.info["delta_t"].to_numpy()
    length = np.sqrt(
        ((d2.X[:, [F + Z, F + Y, F + X]] - d2.X[:, [Z, Y, X]]) ** 2).sum(axis=1)
    )
    cand = np.flatnonzero(
        (dt == 2)
        & (length <= mult * 2.0 * unit)
        & np.isin(d2.src, np.fromiter(dead_ends, dtype=d2.src.dtype))
        & np.isin(d2.tgt, np.fromiter(orphans, dtype=d2.tgt.dtype))
    )
    used_src: set[int] = set()
    used_tgt: set[int] = set()
    take: list[int] = []
    for i in cand[np.argsort(length[cand])]:
        s, t = int(d2.src[i]), int(d2.tgt[i])
        if s in used_src or t in used_tgt:
            continue
        used_src.add(s)
        used_tgt.add(t)
        take.append(int(d2.eid[i]))
    return np.asarray(take, dtype=int)
