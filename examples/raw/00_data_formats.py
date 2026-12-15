# %% [markdown]
# # Data formats: from your data to candidate and context graphs
#
# TabulaTrack tracks *candidate graphs* (GEFF): one node per segmented cell, with its
# features, and candidate links between cells in nearby frames. This notebook shows how
# to build them from each supported format. Every graph built here plugs into examples
# 1-3.
#
# ![From your data to tracks](../../docs/figures/data_formats.png)
#
# - **Movie to track, 5 options**: a segmentation + the raw images as (A) folders of
#   frames, (B) TIFF stacks, (C) Zarr stores or (D) an array in memory; or (E) a
#   candidate GEFF built before.
# - **Context, 3 options**: (A) a CTC sequence, (B) your own tracks (GEFF with masks),
#   or (C) a context GEFF built before.
# - **Output**: GEFF or a CTC result folder.
#
# You need one option for the movie and one for the context; this notebook runs them
# all.
#
# Images and segmentations are read with `hoct.load_array`; other microscopy formats
# need `pip install "hoct[bioio]"`. Positions and sizes are in pixels: context and movie
# must share the pixel size.
#
# The demo data is CTC PhC-C2DH-U373, converted below into each format.

# %%
import numpy as np
import tifffile
import zarr
from hoct import load_array

from tabulatrack import track
from tabulatrack.datasets import fetch_ctc
from tabulatrack.io import candidate_graph, from_ctc, from_tracks, save_tracks

ds = fetch_ctc("PhC-C2DH-U373")
labels_dir, images_dir = ds / "02_ERR_SEG", ds / "02"

# %% [markdown]
# ## Movie to track: 5 options (A-E)
#
# Five ways to get the candidate graph of the movie; pick one. A-D build it with
# `candidate_graph` from a segmentation and the raw images, in four formats. E reuses
# a graph built before.
#
# ### A. Folders with one TIFF per frame (the CTC layout)

# %%
candidate_graph(
    labels=labels_dir, images=images_dir, out="out/formats_folder.geff", overwrite=True
)

# %% [markdown]
# ### B. TIFF stacks, shape (T, [Z,] Y, X)

# %%
tifffile.imwrite("out/labels.tif", np.asarray(load_array(labels_dir)))
tifffile.imwrite("out/images.tif", np.asarray(load_array(images_dir)))
candidate_graph(
    labels="out/labels.tif",
    images="out/images.tif",
    out="out/formats_tiff.geff",
    overwrite=True,
)

# %% [markdown]
# ### C. Zarr stores (OME-Zarr works too)

# %%
zarr.save_array("out/labels.zarr", np.asarray(load_array(labels_dir)))
zarr.save_array("out/images.zarr", np.asarray(load_array(images_dir)))
candidate_graph(
    labels="out/labels.zarr",
    images="out/images.zarr",
    out="out/formats_zarr.geff",
    overwrite=True,
)

# %% [markdown]
# ### D. Segmentation in memory (an array)
#
# The labels can be an array (e.g. straight from your segmentation model). The raw
# images must be on disk: their path is stored in the GEFF and read again while tracking
# (to fill short gaps), so do not move them afterwards.

# %%
labels = np.asarray(load_array(labels_dir))
candidate_graph(
    labels=labels, images=images_dir, out="out/formats_array.geff", overwrite=True
)

# %% [markdown]
# ### E. Candidate GEFF built before
#
# Any GEFF written by `candidate_graph` is ready: pass its path to `track`.

# %% [markdown]
# ## Context: 3 options (A-C)
#
# Three ways to get the context graph (labelled links); pick one.
#
# ### A. CTC training sequence
#
# Download a dataset from https://celltrackingchallenge.net/2d-datasets/ (or 3D).
# Candidates come from the CTC segmentation `01_ERR_SEG`, labels from `01_GT/TRA`.

# %%
from_ctc(seq_dir=ds / "01", out="out/ctx_ctc.geff", overwrite=True)

# %% [markdown]
# ### B. Your own tracks
#
# Tracks with a mask per cell, as GEFF: corrected tracks from napari-track-edit, the
# output of `track` (`save_tracks`), or a tracksdata graph. The tracked cells are
# matched to your segmentation by mask overlap; every candidate link between two matched
# cells is labelled true if it is in your tracks, false otherwise.
#
# Demo: the CTC ground truth of 01 written as a tracks GEFF.

# %%
import tracksdata as td

gt = td.graph.IndexedRXGraph.from_ctc(ds / "01_GT" / "TRA")
gt.to_geff("out/my_tracks_01.geff", overwrite=True)
from_tracks(
    labels=ds / "01_ERR_SEG",
    images=ds / "01",
    tracks="out/my_tracks_01.geff",
    out="out/ctx_tracks.geff",
    overwrite=True,
)

# %% [markdown]
# ### C. Context GEFF built before
#
# Any GEFF written by `from_ctc` or `from_tracks` (it has the link labels `edge_is_gt`
# and `is_div`). Several contexts can be pooled:
# `track(candidate=movie, context=[ctx_1, ctx_2])`.

# %% [markdown]
# ## Track and save
#
# Any movie option goes with any context option; here movie A with context B.

# %%
solution = track(candidate="out/formats_folder.geff", context="out/ctx_tracks.geff")
save_tracks(solution, out="out/formats_tracks.geff", overwrite=True)  # GEFF
save_tracks(solution, out="out/formats_RES", ctc=True, overwrite=True)  # CTC folder
