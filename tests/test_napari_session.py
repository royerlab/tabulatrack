"""The session behind the napari widget: answers, context, retrack, conversions.

No Qt: these run without napari installed.
"""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import tracksdata as td
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tabulatrack import TrackerConfig, tracker
from tabulatrack.features import ES, ET
from tabulatrack.napari.session import (
    DISPLAY_OFFSET,
    SOL,
    Session,
    _distance_prior,
    context_from_geff,
    display_graph,
    is_2d,
    solution_of,
    tracker_graph,
)

CFG = TrackerConfig(device="cpu", n_draws=1)


def _logreg(cfg: TrackerConfig) -> Any:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


@pytest.fixture(autouse=True)
def cpu_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace TabPFN by a logistic regression: no GPU, no weights."""
    monkeypatch.setattr(tracker, "_classifier", _logreg)


@pytest.fixture
def session(ctx_geff: Path) -> Session:
    """A session without context on movie A, whose labels serve as an oracle."""
    return Session(ctx_geff, None, CFG, batch=5)


def _answer_truthfully(s: Session, n: int | None = None) -> None:
    for q in s.propose(n):
        s.answer(q.row, bool(s.d.y[q.row] == 1))


def _target_with_parents(s: Session, n: int) -> int:
    return next(t for t, rows in s.rows_by_tgt.items() if rows.size >= n)


def test_starts_from_the_distance_prior(session: Session) -> None:
    s = session
    assert (s.known == -1).all()
    assert s.base is None
    np.testing.assert_allclose(s.p, _distance_prior(s.d))
    assert s.context().y.size == 0
    assert not s.can_score()
    assert s.pred is None and s.n_changed is None


def test_distance_prior_without_spread(session: Session) -> None:
    d = session.d
    zero = type(d)(**{**d.__dict__, "X": np.zeros_like(d.X)})
    np.testing.assert_allclose(_distance_prior(zero), 1.0)


def test_yes_rules_out_the_other_parents(session: Session) -> None:
    s = session
    tgt = _target_with_parents(s, 2)
    rows = s.rows_by_tgt[tgt]
    s.answer(int(rows[0]), True)
    assert s.known[rows[0]] == 1
    assert (s.known[rows[1:]] == 0).all()
    assert (s.n_yes, s.n_no, s.n_implied) == (1, 0, rows.size - 1)
    assert s.can_score()
    ctx = s.context()
    assert ctx.y.sum() == 1 and ctx.y.size == rows.size


def test_no_counts_once(session: Session) -> None:
    s = session
    s.answer(0, False)
    assert (s.n_yes, s.n_no, s.n_implied) == (0, 1, 0)
    assert not s.can_score()


def test_undo_takes_back_the_answer_and_its_implied_nos(session: Session) -> None:
    s = session
    tgt = _target_with_parents(s, 2)
    rows = s.rows_by_tgt[tgt]
    s.answer(int(rows[1]), False)
    s.answer(int(rows[0]), True)  # implies no for rows[1:], rows[1] already no
    assert s.undo() == rows[0]
    assert s.known[rows[0]] == -1 and s.known[rows[1]] == 0
    assert (s.known[rows[2:]] == -1).all()
    assert (s.n_yes, s.n_no, s.n_implied) == (0, 1, 0)
    assert s.undo() == rows[1]
    assert (s.known == -1).all() and s.n_no == 0
    assert s.undo() is None


def test_answers_mark_divisions(session: Session) -> None:
    s = session
    src = int(np.bincount(s.d.src[s.d.y == 1]).argmax())  # the dividing cell
    rows = np.flatnonzero((s.d.src == src) & (s.d.y == 1))
    assert rows.size == 2
    for r in rows:
        s.answer(int(r), True)
    assert s.context().is_div.sum() == 2


def test_retrack_with_prior_then_scored(session: Session) -> None:
    s = session
    pred = s.retrack()  # nothing answered: the prior, no division head
    assert pred.num_edges() > 0 and s.sol.any()
    assert s.n_changed is None
    _answer_truthfully(s)
    assert s.can_score()
    s.retrack()
    assert isinstance(s.n_changed, int)
    assert not np.allclose(s.p, _distance_prior(s.d))


def test_propose_skips_answered_and_respects_k(session: Session) -> None:
    s = session
    qs = s.propose()
    assert len(qs) == s.batch
    assert len({q.row for q in qs}) == len(qs)
    for q in qs:
        assert (q.src, q.tgt) == (s.d.src[q.row], s.d.tgt[q.row])
        assert s._node_t()[q.tgt] == q.t + 1
    s.answer(qs[0].row, False)
    assert qs[0].row not in {q.row for q in s.propose(50)}
    assert len(s.propose(2)) == 2


def test_propose_leads_with_a_likely_yes(session: Session) -> None:
    s = session
    first = s.propose()[0]
    assert first.margin == np.nanmax([q.margin for q in s.propose(s.d.y.size)]), (
        "without a yes, the clearest link comes first"
    )


def test_propose_leads_with_a_likely_no(session: Session) -> None:
    s = session
    s.known[0] = 1  # a yes without its implied no's
    assert not (s.context().y == 0).any()
    pool = np.flatnonzero(s.known < 0)
    assert s.propose()[0].row == pool[np.argmin(s.p[pool])]


def test_propose_when_everything_is_answered(session: Session) -> None:
    s = session
    s.known[:] = 0
    assert s.propose() == []


def test_with_a_given_context(ctx_geff: Path, cand_geff: Path) -> None:
    s = Session(cand_geff, ctx_geff, CFG)
    assert s.base is not None
    assert s.can_score()
    n_base = s.context().y.size
    s.answer(0, False)
    assert s.context().y.size == n_base + 1
    s.retrack()
    assert s.sol.any()


def test_display_graph_2d(session: Session) -> None:
    pred = session.retrack()
    assert is_2d(pred)
    g = display_graph(pred)
    assert sorted(g.node_ids()) == sorted(n + DISPLAY_OFFSET for n in pred.node_ids())
    assert g.num_edges() == pred.num_edges()
    assert g.metadata["shape"] == [8, 96, 96]
    na = g.node_attrs(attr_keys=["mask", "bbox", SOL])
    assert na[SOL].all()
    m = na["mask"][0]
    assert m.mask.ndim == 2 and len(na["bbox"][0]) == 4


def test_tracker_graph_inverts_display_graph(session: Session) -> None:
    pred = session.retrack()
    back = tracker_graph(display_graph(pred), two_d=True)
    assert sorted(back.node_ids()) == sorted(pred.node_ids())
    e1 = pred.edge_attrs(attr_keys=[ES, ET]).select([ES, ET]).sort([ES, ET])
    e2 = back.edge_attrs(attr_keys=[ES, ET]).select([ES, ET]).sort([ES, ET])
    assert e1.equals(e2)
    assert back.metadata["shape"] == list(pred.metadata["shape"])
    assert back.metadata["was_2d"] is True
    assert back.node_attrs(attr_keys=["mask"])["mask"][0].mask.ndim == 3


def test_display_and_tracker_graph_3d(session: Session) -> None:
    pred = session.retrack()
    pred.metadata["was_2d"] = False  # z=1 masks: valid as a 3D movie
    g = display_graph(pred)
    assert g.metadata["shape"] == [8, 1, 96, 96]
    assert len(g.node_attrs(attr_keys=["bbox"])["bbox"][0]) == 6
    back = tracker_graph(g, two_d=False)
    assert back.metadata["shape"] == [8, 1, 96, 96]
    assert "was_2d" not in back.metadata
    assert back.num_edges() == pred.num_edges()


def test_solution_of(session: Session) -> None:
    g = display_graph(session.retrack())
    node = g.node_ids()[0]
    g.update_node_attrs(attrs={SOL: [False]}, node_ids=[node])
    sol = solution_of(g)
    assert node not in sol.node_ids()
    assert sol.num_nodes() == g.num_nodes() - 1
    bare = td.graph.IndexedRXGraph()
    assert solution_of(bare) is bare


def test_context_from_geff(session: Session, ctx_geff: Path, tmp_path: Path) -> None:
    assert context_from_geff(ctx_geff, tmp_path / "unused.geff") == ctx_geff
    s = session
    _answer_truthfully(s, 20)
    pred = s.retrack()
    tracks = tracker_graph(display_graph(pred), two_d=True)
    tracks.metadata["path"] = s.inputs.graph_full.metadata["path"]
    tracks.to_geff(tmp_path / "tracks.geff")
    out = context_from_geff(tmp_path / "tracks.geff", tmp_path / "ctx.geff")
    saved, _ = td.graph.IndexedRXGraph.from_geff(str(out))
    assert saved.num_nodes() == pred.num_nodes()
    ea = saved.edge_attrs(attr_keys=["edge_is_gt", "delta_t"])
    assert ea.filter(pl.col("delta_t") == 1)["edge_is_gt"].sum() == pred.num_edges()
    assert (~ea["edge_is_gt"]).any()  # the false candidate links: the negatives


def test_context_from_geff_needs_the_image_path(
    session: Session, tmp_path: Path
) -> None:
    tracks = tracker_graph(display_graph(session.retrack()), two_d=True)
    tracks.to_geff(tmp_path / "tracks.geff")
    with pytest.raises(ValueError, match="no image path"):
        context_from_geff(tmp_path / "tracks.geff", tmp_path / "ctx.geff")
