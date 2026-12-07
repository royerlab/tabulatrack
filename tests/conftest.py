import os
from pathlib import Path

import numpy as np
import pytest
import tifffile
import tracksdata as td

from tabulatrack.features import load_edge_data
from tabulatrack.io import candidate_graph, from_ctc

# hide any local Gurobi licence so tests use SCIP, as in CI
os.environ["GRB_LICENSE_FILE"] = str(Path(__file__).parent / "no_gurobi.lic")

T, SIZE, N_CELLS, RADIUS, DIV_T = 8, 96, 6, 6, 4


def make_movie(root: Path, seed: int) -> np.ndarray:
    """Write a synthetic 2D+t movie in the CTC layout; return its labels.

    Six discs move smoothly; cell 1 divides into cells 7 and 8 at frame ``DIV_T``.
    Writes ``01/`` (raw frames), ``01_ERR_SEG/`` (segmentation) and ``01_GT/TRA``.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    grid = np.array([[y, x] for x in (22, 74) for y in (20, 48, 76)], dtype=float)
    pos = grid + rng.uniform(-3, 3, grid.shape)
    vel = rng.uniform(-1, 1, grid.shape)
    cells = {i + 1: (pos[i], vel[i]) for i in range(N_CELLS)}
    tracks = {i + 1: [0, T - 1, 0] for i in range(N_CELLS)}
    labels = np.zeros((T, SIZE, SIZE), np.uint16)
    for t in range(T):
        if t == DIV_T:
            p, v = cells.pop(1)
            tracks[1][1] = t - 1
            for k, s in ((N_CELLS + 1, 1), (N_CELLS + 2, -1)):
                cells[k] = (p + s * np.array([0.0, RADIUS + 1.0]), v)
                tracks[k] = [t, T - 1, 1]
        for lab, (p, _) in cells.items():
            labels[t][(yy - p[0]) ** 2 + (xx - p[1]) ** 2 <= RADIUS**2] = lab
        cells = {k: (p + v, v) for k, (p, v) in cells.items()}
    noise = rng.normal(20, 5, labels.shape)
    images = ((labels > 0) * 200.0 + noise).clip(0).astype(np.uint16)

    dirs = {k: root / k for k in ("01", "01_ERR_SEG", "01_GT/TRA")}
    for d in dirs.values():
        d.mkdir(parents=True)
    for t in range(T):
        tifffile.imwrite(dirs["01"] / f"t{t:03d}.tif", images[t])
        tifffile.imwrite(dirs["01_ERR_SEG"] / f"mask{t:03d}.tif", labels[t])
        tifffile.imwrite(dirs["01_GT/TRA"] / f"man_track{t:03d}.tif", labels[t])
    lines = [f"{k} {a} {b} {p}\n" for k, (a, b, p) in tracks.items()]
    (dirs["01_GT/TRA"] / "man_track.txt").write_text("".join(lines))
    return labels


def gt_tracks(root: Path) -> td.graph.BaseGraph:
    """Ground-truth tracks of a synthetic movie, with a mask per node."""
    return td.graph.IndexedRXGraph.from_ctc(root / "01_GT" / "TRA")


@pytest.fixture(scope="session")
def movie_a(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Context movie."""
    root = tmp_path_factory.mktemp("movie_a")
    make_movie(root, seed=0)
    return root


@pytest.fixture(scope="session")
def movie_b(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Movie to track."""
    root = tmp_path_factory.mktemp("movie_b")
    make_movie(root, seed=1)
    return root


@pytest.fixture(scope="session")
def ctx_geff(movie_a: Path) -> Path:
    """Context GEFF of movie A, labelled from its tracks."""
    return from_ctc(movie_a / "01", out=movie_a / "ctx.geff")


@pytest.fixture(scope="session")
def cand_geff(movie_b: Path) -> Path:
    """Candidate GEFF of movie B, without labels."""
    return candidate_graph(
        movie_b / "01_ERR_SEG", movie_b / "01", out=movie_b / "cand.geff"
    )


@pytest.fixture(scope="session")
def bank_npz(ctx_geff: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Tiny bank with the keys of the real one: movie A as 5 sequences x 2 seeds.

    Every sequence reuses the same node ids, so only the bank offsets keep them apart.
    Seed 1 holds the first half of the rows only.
    """
    d = load_edge_data(ctx_geff, max_delta_t=1)
    n, half = d.y.size, d.y.size // 2
    parts: dict[str, list[np.ndarray]] = {}
    for seq in range(5):
        for seed, rows in ((0, np.arange(n)), (1, np.arange(half))):
            cols = {
                "X": d.X[rows],
                "y": d.y[rows].astype(np.int8),
                "is_div": d.is_div[rows],
                "edge_id": d.eid[rows].astype(np.int64),
                "source_id": d.src[rows].astype(np.int64),
                "target_id": d.tgt[rows].astype(np.int64),
                "delta_t": d.info["delta_t"].to_numpy()[rows].astype(np.int64),
                "sequence": np.full(rows.size, seq, np.int16),
                "seed": np.full(rows.size, seed, np.int16),
            }
            for k, v in cols.items():
                parts.setdefault(k, []).append(v)
    path = tmp_path_factory.mktemp("bank") / "tiny_bank.npz"
    np.savez(
        path,
        sequences=np.array([f"synthetic/{i:02d}" for i in range(5)]),
        **{k: np.concatenate(v) for k, v in parts.items()},
    )
    return path
