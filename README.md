# TabulaTrack

Few-shot cell tracking with a tabular foundation model. Every candidate link between two
detections becomes a table row; TabPFN-3.5 scores the links of a new movie from a few
hundred labelled links (the *context*), with no training; an integer linear program then
picks a valid lineage.

> Paper: *TabulaTrack: Putting Few-Shot Cell Tracking on the Table*,
> T. A. P. M. Huijben, J. Bragantini, L. A. Royer. arXiv: `TODO (link after arXiv)`.

![TabulaTrack overview](docs/overview.png)

**a**, From microscopy images and their segmentation, TabulaTrack builds a graph of
candidate links, predicts a probability per link and solves for the tracks. **b**, Each
link is a table row; a tabular foundation model predicts the rows of the movie (query)
from labelled rows (context), the probabilities are normalized per target cell, a second
classifier flags divisions, and an integer linear program (ILP) picks the tracks.

## Install

Python 3.11 or 3.12.

```bash
pip install git+https://github.com/royerlab/tabulatrack
# or, in a uv project
uv add git+https://github.com/royerlab/tabulatrack
```

### TabPFN weights

TabPFN-3.5 weights are distributed by Prior Labs under their own licence. Accept the
licence for TabPFN-3.5 at <https://ux.priorlabs.ai>, then either log in when tabpfn asks
on first use, or put your token in `~/.cache/tabpfn/auth_token` (or the `TABPFN_TOKEN`
environment variable). The weights are downloaded once and cached.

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

Notebook-style scripts (`# %%` cells) in [`examples/`](examples):

| Example | Context |
|---|---|
| `01_annotated_movie.py` | another annotated movie (a CTC sequence) |
| `02_ctc_bank.py` | the CTC context bank: no labels needed |
| `03_denovo_widget.py` | your own annotations, in napari (`[napari]` extra) |
| `00_data_formats.py` | how to build the inputs from each format |

They download a small CTC dataset (PhC-C2DH-U373) on first run.

## Inputs

TabulaTrack tracks candidate graphs in [GEFF](https://github.com/live-image-tracking-tools/geff)
format: one node per segmented cell, with its features, and candidate links between cells in
nearby frames. Build them from a segmentation and the raw images:

```python
from tabulatrack.io import candidate_graph, from_ctc, from_tracks

candidate_graph(labels="labels.tif", images="images.tif", out="movie.geff")  # movie to track
from_ctc(seq_dir="Fluo-N2DL-HeLa/01", out="ctx.geff")  # context: a CTC sequence
from_tracks(labels="labels.tif", images="images.tif", tracks="my_tracks.geff",
            out="ctx.geff")  # context: your own tracks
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

## Configurations

`TrackerConfig.ctc()` (default) is the configuration used on all 16 CTC datasets,
`TrackerConfig.bacteria()` the one used on the bacteria benchmark (scorer: Causilo,
`pip install "tabulatrack[tabfm] @ git+https://github.com/royerlab/tabulatrack"`).
TabPFN runs on the GPU by default; use `TrackerConfig(device="cpu")` without one.
The paper's results were made with tabpfn 9.2; tabpfn 10.3 (installed) gives the same
tracks on 31 of the 32 CTC pairs and the same mean scores.

## Paper and code

| Paper | Code |
|---|---|
| 3.2 Links as table rows, Eq. 1; S1.1, Eq. S1 | `features.py`: `load_edge_data`, `geometry`, `frame_shift` |
| 3.3 In-context link scoring, Eq. 2; S1.2 | `tracker.py`: `score_edges`; `features.py`: `sample_context`, `hard_rank_pool` |
| S1.3 Scoring; S2.3 | `scorers.py` |
| 3.4 Score normalization, Eqs. 3-4 | `solver.py`: `parental_softmax` |
| 3.5 Division head, Eqs. 5-6; S1.4 | `div_head.py`; `tracker.py`: `_solver_config` |
| 3.6 Solving; S1.5 | `solver.py`: `solve`; `tracker.py`: `_solver_config` |
| 3.6 Post-processing; S1.6 | `postprocess.py`: `find_swaps`, `find_bridges`; `fill_gaps.py`; `tracker.py`: `_repair`, `_bridge_and_fill` |
| S1.7 Bacteria | `TrackerConfig.bacteria()` |
| S1.8 Evaluation | `evaluate.py` |

## Citation

```bibtex
TODO (BibTeX after arXiv)
```

The CTC context bank is derived from the Cell Tracking Challenge training data. If you use
it, please also cite the CTC and acknowledge it:

> M. Maška et al., "The Cell Tracking Challenge: 10 years of objective benchmarking",
> *Nature Methods* 20, 1010–1020 (2023).

## Licence

BSD 3-Clause, see `LICENSE`. TabPFN weights: Prior Labs licence.
