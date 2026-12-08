from pathlib import Path
from typing import Any

import pytest
import tracksdata as td
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tabulatrack import tracker
from tabulatrack.cli import main


def _logreg(cfg: Any) -> Any:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


@pytest.fixture(autouse=True)
def cpu_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracker, "_classifier", _logreg)


def test_graph_and_track(movie_a: Path, movie_b: Path, tmp_path: Path) -> None:
    cand, ctx = tmp_path / "movie.geff", tmp_path / "ctx.geff"
    main(["graph", str(movie_b / "01_ERR_SEG"), str(movie_b / "01"), "-o", str(cand)])
    main(["graph", "--ctc", str(movie_a / "01"), "-o", str(ctx)])
    own = tmp_path / "own.geff"
    main(["track", str(ctx), "--context", str(ctx), "--device", "cpu", "-o", str(own)])
    main(
        [
            "graph",
            str(movie_a / "01_ERR_SEG"),
            str(movie_a / "01"),
            "--tracks",
            str(own),
            "-o",
            str(tmp_path / "ctx_own.geff"),
        ]
    )
    out = tmp_path / "tracks.geff"
    main(["track", str(cand), "--context", str(ctx), "--device", "cpu", "-o", str(out)])
    assert td.graph.IndexedRXGraph.from_geff(str(out))[0].num_edges() > 0
    res = tmp_path / "01_RES"
    main(
        [
            "track",
            str(cand),
            "--context",
            str(ctx),
            str(tmp_path / "ctx_own.geff"),
            "--device",
            "cpu",
            "--ctc-out",
            "-o",
            str(res),
        ]
    )
    assert (res / "res_track.txt").exists()


def test_errors(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["graph", "-o", str(tmp_path / "x.geff")])
    with pytest.raises(SystemExit):
        main(["track", "movie.geff", "-o", str(tmp_path / "x.geff")])
