from pathlib import Path

import numpy as np
import pytest

from tabulatrack.bank import _OFFSET, load_bank
from tabulatrack.features import load_edge_data


def test_load_bank_shapes(bank_npz: Path, ctx_geff: Path) -> None:
    ref = load_edge_data(ctx_geff, max_delta_t=1)
    d = load_bank(path=bank_npz)
    n = 5 * ref.y.size
    assert d.X.shape == (n, ref.X.shape[1])
    for a in (d.y, d.src, d.tgt, d.eid, d.is_div):
        assert a.shape == (n,)
    assert d.info.height == n
    assert d.y.sum() == 5 * ref.y.sum()
    np.testing.assert_array_equal(d.eid, np.arange(n))
    np.testing.assert_array_equal(d.info["edge_is_gt"].to_numpy(), d.y.astype(bool))


def test_load_bank_offsets_keep_sequences_apart(bank_npz: Path) -> None:
    b = np.load(bank_npz)
    seq = b["sequence"][b["seed"] == 0]
    d = load_bank(path=bank_npz)
    np.testing.assert_array_equal(d.src // _OFFSET, seq)
    np.testing.assert_array_equal(d.tgt // _OFFSET, seq)
    nodes = [set(np.r_[d.src[seq == s], d.tgt[seq == s]].tolist()) for s in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert not nodes[i] & nodes[j]


def test_load_bank_seed(bank_npz: Path) -> None:
    d0, d1 = load_bank(path=bank_npz, seed=0), load_bank(path=bank_npz, seed=1)
    assert d1.y.size == 5 * (d0.y.size // 5 // 2)
    with pytest.raises(ValueError, match="no seed 7"):
        load_bank(path=bank_npz, seed=7)
