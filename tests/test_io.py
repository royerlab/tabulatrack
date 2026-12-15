from pathlib import Path

import numpy as np
import pytest
import tifffile
import tracksdata as td
import zarr
from conftest import DIV_T, N_CELLS, T, gt_tracks
from hoct import load_array

from tabulatrack.features import ES, load_edge_data
from tabulatrack.io import candidate_graph, ctc_tracks, from_tracks


def test_formats_give_identical_rows(movie_b: Path, tmp_path: Path) -> None:
    labels = np.asarray(load_array(movie_b / "01_ERR_SEG"))
    images = np.asarray(load_array(movie_b / "01"))
    assert labels.shape == images.shape == (T, 96, 96)
    tifffile.imwrite(tmp_path / "labels.tif", labels)
    tifffile.imwrite(tmp_path / "images.tif", images)
    zarr.save_array(str(tmp_path / "labels.zarr"), labels)
    zarr.save_array(str(tmp_path / "images.zarr"), images)
    inputs = {
        "folder": (movie_b / "01_ERR_SEG", movie_b / "01"),
        "tiff": (tmp_path / "labels.tif", tmp_path / "images.tif"),
        "zarr": (tmp_path / "labels.zarr", tmp_path / "images.zarr"),
        "array": (labels, movie_b / "01"),
    }
    X = {}
    for name, (lab, img) in inputs.items():
        out = candidate_graph(lab, img, out=tmp_path / f"{name}.geff")
        X[name] = load_edge_data(out, max_delta_t=1).X
    assert X["folder"].shape[0] > 0
    for name in ("tiff", "zarr", "array"):
        np.testing.assert_array_equal(X[name], X["folder"])


def test_existing_output_needs_overwrite(movie_b: Path, cand_geff: Path) -> None:
    with pytest.raises(FileExistsError):
        candidate_graph(movie_b / "01_ERR_SEG", movie_b / "01", out=cand_geff)


def test_context_labels_true_links_and_division(ctx_geff: Path) -> None:
    d = load_edge_data(ctx_geff, max_delta_t=1)
    # 5 cells x 7 links, the parent's 3 links before dividing, 2 x 3 daughter links
    # and the 2 division links
    n_true = (N_CELLS - 1) * (T - 1) + (DIV_T - 1) + 2 * (T - 1 - DIV_T) + 2
    assert d.y.sum() == n_true
    assert (d.y == 0).sum() > 0
    # every target has exactly one true parent link
    assert np.unique(d.tgt[d.y == 1]).size == n_true
    div = (d.y == 1) & d.is_div
    assert div.sum() == 2
    assert np.unique(d.src[div]).size == 1
    # is_div marks the links out of the dividing cell
    assert set(d.src[d.is_div].tolist()) == set(d.src[div].tolist())


def test_ctc_tracks(movie_a: Path) -> None:
    gt = ctc_tracks(movie_a / "01")
    assert "z" in gt.node_attr_keys()
    # 5 cells x 8 frames, the parent's 4 frames and 2 x 4 daughter frames
    n_nodes = (N_CELLS - 1) * T + DIV_T + 2 * (T - DIV_T)
    assert gt.num_nodes() == n_nodes
    # every cell has one parent link, except the 6 cells of the first frame
    assert gt.num_edges() == n_nodes - N_CELLS


def test_from_tracks_matches_from_ctc(
    movie_a: Path, ctx_geff: Path, tmp_path: Path
) -> None:
    tracks = gt_tracks(movie_a)
    tracks.to_geff(tmp_path / "tracks.geff")
    out = from_tracks(
        movie_a / "01_ERR_SEG",
        movie_a / "01",
        tracks=tmp_path / "tracks.geff",
        out=tmp_path / "ctx.geff",
    )
    d, ref = load_edge_data(out, max_delta_t=1), load_edge_data(ctx_geff, max_delta_t=1)
    np.testing.assert_array_equal(d.X, ref.X)
    np.testing.assert_array_equal(d.y, ref.y)
    np.testing.assert_array_equal(d.is_div, ref.is_div)


def test_from_tracks_needs_masks(movie_a: Path, tmp_path: Path) -> None:
    tracks = gt_tracks(movie_a)
    tracks.remove_node_attr_key("mask")
    with pytest.raises(ValueError, match="mask"):
        from_tracks(movie_a / "01_ERR_SEG", movie_a / "01", tracks, tmp_path / "x")


def test_query_graph_without_labels(movie_a: Path, ctx_geff: Path, tmp_path: Path):
    out = candidate_graph(movie_a / "01_ERR_SEG", movie_a / "01", tmp_path / "q.geff")
    graph = td.graph.IndexedRXGraph.from_geff(str(out))[0]
    assert "edge_is_gt" not in graph.edge_attr_keys()
    assert "is_div" not in graph.edge_attr_keys()
    d, ref = load_edge_data(out, max_delta_t=1), load_edge_data(ctx_geff, max_delta_t=1)
    assert not d.y.any() and not d.is_div.any()
    # the features do not depend on the labels
    np.testing.assert_array_equal(d.X, ref.X)
    np.testing.assert_array_equal(d.info[ES].to_numpy(), ref.info[ES].to_numpy())


def test_max_delta_t(cand_geff: Path) -> None:
    d1 = load_edge_data(cand_geff, max_delta_t=1)
    d2 = load_edge_data(cand_geff, max_delta_t=2, raw=True)
    assert d1.info["delta_t"].max() == 1
    assert d2.y.size > d1.y.size
    # raw rows hold the source and target node features only
    assert d2.X.shape[1] == 2 * 19 and d1.X.shape[1] == 3 * 19 + 5
