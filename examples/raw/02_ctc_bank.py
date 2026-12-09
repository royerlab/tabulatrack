# %% [markdown]
# # Example 2: the CTC context bank (no labels at all)
#
# Without an annotated movie, start from the context bank: labelled links drawn from the
# 32 CTC training sequences of the paper (7 true links and 1 division per sequence, with
# the false links they imply). It is downloaded once (645 KB).
#
# The movie here (PhC-C2DH-U373/02) is one of those 32 sequences, so this only shows the
# API; use it on your own movie. The bank ignores pixel size and anisotropy: it is a
# starting point, and your own annotations (example 3) take over.

# %%
from tabulatrack import TrackerConfig, track
from tabulatrack.bank import load_bank
from tabulatrack.datasets import ctc_tracks, fetch_ctc
from tabulatrack.evaluate import evaluate
from tabulatrack.io import candidate_graph, save_tracks

ds = fetch_ctc("PhC-C2DH-U373")
candidate_graph(
    labels=ds / "02_ERR_SEG", images=ds / "02", out="out/u373_02.geff", overwrite=True
)

# %% [markdown]
# ## Track from the bank
#
# `TrackerConfig.bank()` fits TabPFN once on all bank rows, as in the paper. Three bank
# draws exist (`load_bank("ctc", seed=0/1/2)`).

# %%
bank = load_bank(name="ctc", seed=0)
solution = track(
    candidate="out/u373_02.geff", context=bank, config=TrackerConfig.bank()
)
save_tracks(solution, out="out/u373_02_bank_tracks.geff", overwrite=True)

metrics = evaluate(solution, ctc_tracks(ds / "02"))
print({k: round(float(metrics[k]), 4) for k in ("OP_CLB(0)", "LNK", "BIO(0)", "AOGM")})

# %% [markdown]
# ## Bank plus your own context
#
# Contexts can be pooled: the bank together with an annotated movie (or your own
# annotations), here sequence 01.

# %%
from tabulatrack.io import from_ctc

from_ctc(seq_dir=ds / "01", out="out/u373_01.geff", overwrite=True)
solution = track(candidate="out/u373_02.geff", context=[bank, "out/u373_01.geff"])
metrics = evaluate(solution, ctc_tracks(ds / "02"))
print({k: round(float(metrics[k]), 4) for k in ("OP_CLB(0)", "LNK", "BIO(0)", "AOGM")})
