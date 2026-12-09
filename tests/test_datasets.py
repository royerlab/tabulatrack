from pathlib import Path

import pytest

from tabulatrack import datasets


def test_ctc_tracks(movie_a: Path) -> None:
    gt = datasets.ctc_tracks(movie_a / "01")
    assert "z" in gt.node_attr_keys()
    assert gt.num_edges() > 0 and gt.num_nodes() > 6


def test_fetch_ctc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def retrieve(url: str, known_hash: None, path: Path, processor: object) -> None:
        calls.append(url)
        (Path(path) / "DS" / "01").mkdir(parents=True)

    monkeypatch.setattr(datasets.pooch, "retrieve", retrieve)
    assert datasets.fetch_ctc("DS", root=tmp_path) == tmp_path / "DS"
    assert datasets.fetch_ctc("DS", root=tmp_path) == tmp_path / "DS"  # cached
    assert calls == [datasets.URL.format("DS")]
