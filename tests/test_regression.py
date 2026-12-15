"""Fixed link probabilities -> identical tracks.

Pins the deterministic path (``solve_from_proba``) on the synthetic movie with one
cell missing in one frame, so that gap bridging and filling run too. After an
intentional change, regenerate the fixture with
``TABULATRACK_REGEN_FIXTURES=1 pytest tests/test_regression.py``.
"""

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import tracksdata as td
from hoct import load_array

from tabulatrack import TrackerConfig, tracker
from tabulatrack.bank import load_bank
from tabulatrack.features import ES, ET, NID, F, X, Y
from tabulatrack.io import candidate_graph

FIXTURE = Path(__file__).parent / "data" / "solve_from_proba.json"
CFG = replace(TrackerConfig.ctc(), device="cpu", solver_preference=["scip"])
GAP_T, GAP_LABEL = 3, 4
SOL = td.DEFAULT_ATTR_KEYS.SOLUTION


class CentroidHead:
    """Deterministic stand-in for the division head: distance to class means."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CentroidHead":
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.c = np.stack([Z[y == 0].mean(0), Z[y == 1].mean(0)])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        d = np.linalg.norm(Z[:, None] - self.c[None], axis=2)
        p1 = 1.0 / (1.0 + np.exp(d[:, 1] - d[:, 0]))
        return np.stack([1 - p1, p1], axis=1)


def _proba(d: Any) -> np.ndarray:
    """Probabilities to store at regeneration: short links likely, plus noise."""
    step = np.hypot(*(d.X[:, [F + Y, F + X]] - d.X[:, [Y, X]]).T)
    noise = np.random.default_rng(0).uniform(-0.05, 0.05, step.size)
    return np.clip(1.0 / (1.0 + (step / 8.0) ** 4) + noise, 0.0, 1.0)


@pytest.fixture
def gap_geff(movie_b: Path, tmp_path: Path) -> Path:
    labels = np.array(load_array(movie_b / "01_ERR_SEG"))
    labels[GAP_T][labels[GAP_T] == GAP_LABEL] = 0
    return candidate_graph(labels, movie_b / "01", out=tmp_path / "gap.geff")


def test_fixed_proba_gives_stored_tracks(
    gap_geff: Path, bank_npz: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracker, "_classifier", lambda cfg: CentroidHead())
    inputs = tracker.load_inputs(gap_geff, load_bank(path=bank_npz))
    d = inputs.d_infer
    links = [[int(s), int(t)] for s, t in zip(d.src, d.tgt, strict=True)]

    regen = os.environ.get("TABULATRACK_REGEN_FIXTURES") == "1"
    if regen:
        proba = _proba(d)
    else:
        stored = json.loads(FIXTURE.read_text())
        assert links == stored["links"], "candidate links changed"
        proba = np.array(stored["proba"])

    sol = tracker.solve_from_proba(inputs, CFG, proba)
    assert sol.edge_attrs(attr_keys=[SOL])[SOL].all(), "a bridged link is left over"
    div = inputs.graph_dt1.node_attrs(attr_keys=[NID, "div_cost"])
    na = sol.node_attrs(attr_keys=[NID, "t", "mask", SOL]).filter(pl.col(SOL))
    ea = sol.edge_attrs(attr_keys=[ES, ET, SOL]).filter(pl.col(SOL))
    got = {
        "boosted": sorted(
            int(n)
            for n, c in zip(div[NID], div["div_cost"], strict=True)
            if c < CFG.ilp_division_weight
        ),
        "nodes": sorted(
            [int(n), int(t), int(m.mask.sum())]
            for n, t, m in zip(na[NID], na["t"], na["mask"], strict=True)
        ),
        "edges": sorted([int(s), int(t)] for s, t in ea[[ES, ET]].rows()),
    }
    if regen:
        FIXTURE.parent.mkdir(exist_ok=True)
        stored = {"links": links, "proba": proba.tolist(), **got}
        FIXTURE.write_text(json.dumps(stored) + "\n")
    for k, v in got.items():
        assert v == stored[k], f"{k} changed"
