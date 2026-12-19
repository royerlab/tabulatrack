<p align="center">
  <img src="docs/figures/logo.png" alt="TabulaTrack logo" width="480">
</p>

# TabulaTrack

[![tests](https://github.com/royerlab/tabulatrack/actions/workflows/ci.yml/badge.svg)](https://github.com/royerlab/tabulatrack/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/royerlab/tabulatrack/branch/main/graph/badge.svg)](https://codecov.io/gh/royerlab/tabulatrack)
[![PyPI](https://img.shields.io/pypi/v/tabulatrack.svg)](https://pypi.org/project/tabulatrack)
[![Python](https://img.shields.io/pypi/pyversions/tabulatrack.svg)](https://pypi.org/project/tabulatrack)
[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.12.16.774681-b31b1b.svg)](https://doi.org/10.64898/2026.12.16.774681)

Few-shot cell tracking with a tabular foundation model. Every candidate link between two
detections becomes a table row; TabPFN-3.5 scores the links of a new movie from a few
hundred labelled links (the *context*), with no training; an integer linear program then
picks a valid lineage.

> Paper: *TabulaTrack: Putting Few-Shot Cell Tracking on the Table*,
> T. A. P. M. Huijben, J. Bragantini, L. A. Royer. bioRxiv (2026).
> [doi:10.64898/2026.12.16.774681](https://doi.org/10.64898/2026.12.16.774681)

![TabulaTrack overview](docs/figures/overview.png)

**a**, From microscopy images and their segmentation, TabulaTrack builds a graph of
candidate links, predicts a probability per link and solves for the tracks. **b**, Each
link is a table row; a tabular foundation model predicts the rows of the movie (query)
from labelled rows (context), the probabilities are normalized per target cell, a second
classifier flags divisions, and an integer linear program (ILP) picks the tracks.

## Install

Python 3.11 or 3.12, in a fresh environment (TabulaTrack pins its main dependencies).

**conda**

```bash
conda create -n tabulatrack python=3.12
conda activate tabulatrack
pip install tabulatrack
```

**uv**

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install tabulatrack
```

In an existing uv project: `uv add tabulatrack`.

The napari widget needs the `napari` extra: `pip install "tabulatrack[napari]"`.

**Development**

```bash
git clone https://github.com/royerlab/tabulatrack
cd tabulatrack
uv sync --extra test-napari --extra dev
uv run pre-commit install
uv run pytest
```

The latest development version without cloning:
`pip install git+https://github.com/royerlab/tabulatrack`.

### TabPFN weights

TabPFN-3.5 weights are distributed by Prior Labs under their own licence, which you accept
once. Your data stays on your machine: only the API key is sent.

1. Register or log in at <https://ux.priorlabs.ai>.
2. Accept the TabPFN-3.5 licence on the Licenses tab.
3. Copy your API key from <https://ux.priorlabs.ai/account>.
4. Save the key in the file tabpfn reads. This works everywhere: scripts, notebooks, napari.

   ```bash
   mkdir -p ~/.cache/tabpfn
   echo "<your-api-key>" > ~/.cache/tabpfn/auth_token
   ```

The first `track` then downloads the weights (about 0.9 GB), once: this can take a few
minutes. The key is personal: keep it out of notebooks and scripts you share.

From a terminal on a computer with a browser, steps 3 and 4 are optional: tabpfn opens the
browser on first use and saves the key itself (not from a notebook, on a cluster or over
SSH).

### ILP solver

The lineage is solved with [hoct](https://github.com/royerlab/hoct). Gurobi is used when
available and licensed; otherwise hoct falls back to SCIP (installed with it) and warns.
The paper's results use Gurobi. Academics get a free named-user licence:

1. Register at <https://www.gurobi.com/academia/academic-program-and-licenses/>.
2. Request a "Named-User Academic" licence and run the `grbgetkey <key>` command it shows.
   `gurobipy` (installed with TabulaTrack) does not ship `grbgetkey`; get it from the
   Gurobi download centre.
3. The licence file goes to `~/gurobi.lic` by default.

To pick the solver explicitly: `TrackerConfig(solver_preference="scip")`. On the 16 CTC
datasets SCIP gives the same tracks as Gurobi, with an ILP about 17x slower.

## Examples

In [`examples/`](examples), as notebooks ([`examples/notebooks/`](examples/notebooks)) and
as scripts with `# %%` cells ([`examples/raw/`](examples/raw)):

| Example | Context |
|---|---|
| `01_annotated_movie` | another annotated movie (a CTC sequence) |
| `02_ctc_bank` | the CTC context bank: no labels needed |
| `03_denovo_widget` | your own annotations, in napari (`[napari]` extra) |
| `00_data_formats` | how to build the inputs from each format |

They download a small CTC dataset on first run (PhC-C2DH-U373; the widget example
Fluo-N2DH-SIM+, which has divisions).

## Inputs

TabulaTrack tracks candidate graphs in [GEFF](https://github.com/live-image-tracking-tools/geff)
format: one node per segmented cell, with its features, and candidate links between cells in
nearby frames. You need one for the movie to track and one with labelled links (the
context). The context can come from a CTC training sequence, from your own tracks, or
from the CTC context bank:

![From your data to tracks](docs/figures/data_formats.png)

In code:

```python
from tabulatrack.io import candidate_graph, from_ctc, from_tracks

# Movie to track: build the candidate graph from its segmentation and raw images,
# and save it as GEFF.
candidate_graph(labels="labels.tif", images="images.tif", out="movie.geff")

# Context, option 1: convert a CTC training sequence (images, ERR_SEG segmentation
# and GT tracks) to a GEFF with labelled links.
from_ctc(seq_dir="Fluo-N2DL-HeLa/01", out="ctx.geff")

# Context, option 2: your own tracks (a GEFF with a mask per cell, e.g. corrected in
# napari-track-edit), matched to the segmented cells by mask overlap.
from_tracks(labels="ctx_labels.tif", images="ctx_images.tif",
            tracks="my_tracks.geff", out="ctx.geff")
```

Images and segmentations can be TIFF stacks, folders with one image per frame, or Zarr
stores (read with `hoct.load_array`; other formats with `pip install "hoct[bioio]"`). The
path of the raw images is stored in the GEFF and read again while tracking, so do not move
them afterwards. Own tracks need a mask per cell (e.g. napari-track-edit output).

**Units.** Positions, distances and sizes are in pixels. Context and movie must therefore
share the pixel size (and, in 3D, the voxel anisotropy).

## Tracking

```python
from tabulatrack import TrackerConfig, track
from tabulatrack.bank import load_bank
from tabulatrack.io import save_tracks

solution = track(candidate="movie.geff", context="ctx.geff")  # another annotated movie
solution = track(candidate="movie.geff", context=["ctx_1.geff", "ctx_2.geff"])  # pooled
solution = track(
    candidate="movie.geff", context=load_bank("ctc"), config=TrackerConfig.bank()
)  # no labels

save_tracks(solution, out="tracks.geff")  # GEFF
save_tracks(solution, out="01_RES", ctc=True)  # CTC result folder
```

**The CTC context bank** holds labelled links from the 32 CTC training sequences of the
paper (7 true links and 1 division per sequence, with the false links they imply). It
ignores pixel size and anisotropy across datasets: a starting point, which your own
annotations then take over (pool them: `track(candidate=movie, context=[load_bank("ctc"), my_ctx])`).

## Command line

The same steps from the shell:

```bash
tabulatrack graph labels.tif images.tif -o movie.geff             # movie to track
tabulatrack graph --ctc Fluo-N2DL-HeLa/01 -o ctx.geff             # context: a CTC sequence
tabulatrack graph ctx_labels.tif ctx_images.tif --tracks my_tracks.geff -o ctx.geff
tabulatrack track movie.geff --context ctx.geff -o tracks.geff    # or --ctc-out -o 01_RES
tabulatrack track movie.geff --bank -o tracks.geff                # no labels
```

`tabulatrack track --help` lists the options (`--config`, `--device`, `--images`).

## Configurations

`TrackerConfig.ctc()` (default) is the configuration used on all 16 CTC datasets,
`TrackerConfig.bacteria()` the one used on the bacteria benchmark (scorer: Causilo,
`pip install "tabulatrack[tabfm]"`).
TabPFN runs on the GPU when there is one (CUDA, or MPS on Apple silicon) and on the
CPU otherwise, which is slow; set it yourself with `TrackerConfig(device="cpu")`.
If the raw images have moved since the graph was built, pass them to
`track(..., images=path_or_array)`.
The paper's results were made with tabpfn 9.2; tabpfn 10.3 (installed) gives the same
tracks on 31 of the 32 CTC pairs and the same mean scores.

## Citation

```bibtex
@article{huijben2026tabulatrack,
  title   = {TabulaTrack: Putting Few-Shot Cell Tracking on the Table},
  author  = {Huijben, Teun A. P. M. and Bragantini, Jord{\~a}o and Royer, Lo{\"i}c A.},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.16.774681},
  url     = {https://www.biorxiv.org/content/10.64898/2026.12.16.774681v1}
}
```

The CTC context bank is derived from the Cell Tracking Challenge training data. If you use
it, please also cite the CTC and acknowledge it:

> M. Maška et al., "The Cell Tracking Challenge: 10 years of objective benchmarking",
> *Nature Methods* 20, 1010–1020 (2023).

## Licence

BSD 3-Clause, see `LICENSE`. TabPFN weights: Prior Labs licence.
