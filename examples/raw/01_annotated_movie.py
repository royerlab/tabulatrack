# %% [markdown]
# # Example 1: another annotated movie as context
#
# TabulaTrack scores the candidate links of your movie from a few hundred labelled links
# of another movie of the same kind (the *context*). Here: two sequences of the Cell
# Tracking Challenge (CTC) dataset PhC-C2DH-U373. Sequence 01, with its ground-truth
# tracks, is the context; sequence 02 is tracked from its segmentation only.
#
# Run as a script (`python examples/raw/01_annotated_movie.py`), cell by cell (`# %%`),
# or as the notebook in `examples/notebooks/`.
# Other input formats (TIFF stacks, Zarr, your own tracks as context): see
# `00_data_formats.py`.

# %%
from tabulatrack import TrackerConfig, track
from tabulatrack.datasets import fetch_ctc
from tabulatrack.evaluate import evaluate
from tabulatrack.io import candidate_graph, ctc_tracks, from_ctc, save_tracks

ds = fetch_ctc("PhC-C2DH-U373")  # downloads ~43 MB into data/ once

# %% [markdown]
# ## Context: candidate links of 01, labelled from its ground truth
#
# `from_ctc` segments nothing: it builds candidate links between the cells of the CTC
# segmentation `01_ERR_SEG` and labels each link true or false from `01_GT/TRA`.

# %%
from_ctc(seq_dir=ds / "01", out="out/u373_01.geff", overwrite=True)

# %% [markdown]
# ## Movie to track: candidate links of 02, from a segmentation and the raw images

# %%
candidate_graph(
    labels=ds / "02_ERR_SEG", images=ds / "02", out="out/u373_02.geff", overwrite=True
)

# %% [markdown]
# ## Track
#
# `TrackerConfig.ctc()` is the default, the configuration of the paper. TabPFN runs on
# the GPU when there is one (CUDA, or MPS on Apple silicon), and on the CPU otherwise,
# which is slow.

# %%
solution = track(
    candidate="out/u373_02.geff",
    context="out/u373_01.geff",
    config=TrackerConfig.ctc(),
)
save_tracks(solution, out="out/u373_02_tracks.geff", overwrite=True)
save_tracks(solution, out="out/u373_02_RES", ctc=True, overwrite=True)  # CTC folder

# %% [markdown]
# ## Score against the ground truth of 02

# %%
metrics = evaluate(solution, ctc_tracks(ds / "02"))
print({k: round(float(metrics[k]), 4) for k in ("OP_CLB(0)", "LNK", "BIO(0)", "AOGM")})
