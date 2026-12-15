from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import tracksdata as td
from conftest import gt_tracks
from hoct.features.graph import convert_to_3d
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tabulatrack import TrackerConfig, track, tracker
from tabulatrack.bank import load_bank
from tabulatrack.evaluate import evaluate
from tabulatrack.features import ES, ET, NID
from tabulatrack.io import save_tracks

CFG = TrackerConfig(device="cpu", n_draws=1)


def _logreg(cfg: TrackerConfig) -> Any:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


@pytest.fixture(autouse=True)
def cpu_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace TabPFN by a logistic regression: no GPU, no weights."""
    monkeypatch.setattr(tracker, "_classifier", _logreg)


def _check_solution(sol: td.graph.BaseGraph, cand_geff: Path) -> None:
    cand = td.graph.IndexedRXGraph.from_geff(str(cand_geff))[0]
    assert sol.num_nodes() == cand.num_nodes()
    assert sol.num_edges() > 0
    edges = sol.edge_attrs(attr_keys=[ES, ET])
    assert edges[ET].is_unique().all(), "a cell with two parents"
    assert edges.group_by(ES).len()["len"].max() <= 2
    na = sol.node_attrs(attr_keys=[NID, "t"])
    t = dict(zip(na[NID], na["t"], strict=True))
    dt = np.array([t[b] - t[a] for a, b in zip(edges[ES], edges[ET], strict=True)])
    assert (dt >= 1).all()


def test_evaluate_counts_cells_without_links(movie_b: Path) -> None:
    gt, pred = gt_tracks(movie_b), gt_tracks(movie_b)
    convert_to_3d(gt)
    convert_to_3d(pred)
    # links flagged as ``track`` flags them, then every cell left without a link
    pred.add_edge_attr_key(td.DEFAULT_ATTR_KEYS.SOLUTION, pl.Boolean, True)
    pred.bulk_remove_edges(pred.edge_ids())
    assert evaluate(pred, gt)["DET"] == 1.0


def test_track_and_save(movie_b: Path, cand_geff: Path, ctx_geff: Path, tmp_path):
    sol = track(candidate=cand_geff, context=ctx_geff, config=CFG)
    _check_solution(sol, cand_geff)

    gt = gt_tracks(movie_b)
    convert_to_3d(gt)
    assert evaluate(sol, gt)["LNK"] > 0.9

    out = save_tracks(sol, tmp_path / "tracks.geff")
    back = td.graph.IndexedRXGraph.from_geff(str(out))[0]
    assert back.num_edges() == sol.num_edges()
    res = save_tracks(sol, tmp_path / "01_RES", ctc=True)
    assert (res / "res_track.txt").exists()
    assert len(list(res.glob("mask*.tif"))) == 8


def test_track_reports_its_stages(
    cand_geff: Path, ctx_geff: Path, caplog: pytest.LogCaptureFixture
) -> None:
    track(cand_geff, ctx_geff, config=CFG)
    assert "scoring the links with tabpfn-v3.5 on cpu" in caplog.text
    assert "solving the ILP" in caplog.text and "done:" in caplog.text
    caplog.clear()
    track(cand_geff, ctx_geff, config=CFG, verbose=False)
    assert not [r for r in caplog.records if r.name == "tabulatrack"]


def test_default_device_is_the_one_tabpfn_picks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert TrackerConfig().device in ("cuda", "mps", "cpu")
    monkeypatch.setenv("TABPFN_EXCLUDE_DEVICES", "cuda,mps")  # no GPU
    assert TrackerConfig().device == "cpu"


def test_track_pooled_with_bank(cand_geff: Path, ctx_geff: Path, bank_npz: Path):
    # with the bank, the context has 6 divisions: enough to fit the division head
    cfg = replace(TrackerConfig.bank(), device="cpu")
    inputs = tracker.load_inputs(cand_geff, [ctx_geff, load_bank(path=bank_npz)])
    assert tracker.div_head.fit_head(inputs.d_ctx, _logreg(cfg), 4, 0) is not None
    sol = track(cand_geff, [ctx_geff, load_bank(path=bank_npz)], config=cfg)
    _check_solution(sol, cand_geff)


def test_pooled_contexts_stay_apart(cand_geff: Path, ctx_geff: Path) -> None:
    inputs = tracker.load_inputs(cand_geff, [ctx_geff, ctx_geff])
    d = inputs.d_ctx
    n = d.y.size // 2
    assert not set(d.src[:n]) & set(d.src[n:])
    np.testing.assert_array_equal(d.X[:n], d.X[n:])
    assert d.info.filter(pl.col("edge_is_gt")).height == d.y.sum()


def test_solve_from_proba_is_deterministic(cand_geff: Path, ctx_geff: Path):
    proba = None
    edges = []
    for _ in range(2):
        inputs = tracker.load_inputs(cand_geff, ctx_geff)
        if proba is None:
            proba = tracker.score_edges(inputs, CFG)
        sol = tracker.solve_from_proba(inputs, CFG, proba)
        edges.append(sorted(sol.edge_attrs(attr_keys=[ES, ET]).rows()))
    assert edges[0] == edges[1]


def test_solver_preference_scip(cand_geff: Path, ctx_geff: Path) -> None:
    cfg = replace(CFG, solver_preference="scip")
    track(cand_geff, ctx_geff, config=cfg)


def test_images_override(movie_b: Path, cand_geff: Path, ctx_geff: Path, tmp_path):
    import shutil

    import tifffile

    edges = lambda g: set(g.edge_attrs(attr_keys=[ES, ET]).iter_rows())  # noqa: E731
    ref = edges(track(cand_geff, ctx_geff, CFG))
    moved = shutil.copytree(movie_b / "01", tmp_path / "moved")
    assert edges(track(cand_geff, ctx_geff, CFG, images=moved)) == ref
    frames = np.stack([tifffile.imread(f) for f in sorted(moved.glob("*.tif"))])
    assert edges(track(cand_geff, ctx_geff, CFG, images=frames)) == ref
    with pytest.raises(Exception):  # noqa: B017
        track(cand_geff, ctx_geff, CFG, images=tmp_path / "missing")
