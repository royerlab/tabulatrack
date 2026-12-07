"""Context banks: labelled link rows shipped as release assets."""

from pathlib import Path

import numpy as np
import polars as pl
import pooch

from tabulatrack.features import EID, ES, ET, EdgeData

# release assets of royerlab/tabulatrack (downloaded once, then cached)
BANKS = {
    "ctc": {
        "url": "https://github.com/royerlab/tabulatrack/releases/download/bank-v1/ctc_bank.npz",
        "sha256": "01b96ffe501c2c631bc56466a5753b10395bb3ee5a8b8748e7340b443dd12977",
    },
}
_OFFSET = 10_000_000


def load_bank(
    name: str = "ctc", seed: int = 0, path: str | Path | None = None
) -> EdgeData:
    """Load a context bank as edge data.

    ``ctc``: from each of the 32 CTC training sequences of the paper, 7 annotated true
    links with their implied false links and 1 division (paper Sec. 4). Three draws
    exist (``seed`` 0, 1, 2). ``path`` loads a local copy instead of downloading.
    """
    if path is None:
        entry = BANKS[name]
        sha = entry["sha256"]
        path = pooch.retrieve(
            entry["url"],
            known_hash=f"sha256:{sha}" if sha else None,
            fname=f"{name}_bank.npz",
            path=pooch.os_cache("tabulatrack"),
        )
    b = np.load(path)
    keep = b["seed"] == seed
    if not keep.any():
        raise ValueError(f"bank {name!r} has no seed {seed}")
    off = b["sequence"][keep].astype(np.int64) * _OFFSET
    src, tgt = b["source_id"][keep] + off, b["target_id"][keep] + off
    y = b["y"][keep].astype(int)
    is_div = b["is_div"][keep]
    eid = np.arange(y.size)
    info = pl.DataFrame(
        {
            EID: eid,
            ES: src,
            ET: tgt,
            "edge_is_gt": y.astype(bool),
            "delta_t": b["delta_t"][keep],
            "is_div": is_div,
        }
    )
    return EdgeData(
        X=b["X"][keep], info=info, y=y, src=src, tgt=tgt, eid=eid, is_div=is_div
    )
