# Examples

Each example comes in two forms with the same content:

- [`raw/`](raw): Python scripts split into notebook cells (`# %%`). Run as a script from
  the repository root (`python examples/raw/01_annotated_movie.py`), or cell by cell in
  VS Code or Jupyter.
- [`notebooks/`](notebooks): the same examples as Jupyter notebooks, easier to read.
  They are generated from `raw/` (by the jupytext pre-commit hook) and stored without
  outputs: edit the scripts in `raw/`, not the notebooks.

The numbers in the figure mark which example uses each input and output:

![Which example covers what](../docs/figures/data_formats_examples.png)

| Example | What it shows |
|---|---|
| `01_annotated_movie` ([py](raw/01_annotated_movie.py), [notebook](notebooks/01_annotated_movie.ipynb)) | Track a movie with another annotated movie as context. |
| `02_ctc_bank` ([py](raw/02_ctc_bank.py), [notebook](notebooks/02_ctc_bank.ipynb)) | Track without any labels, from the CTC context bank. |
| `03_denovo_widget` ([py](raw/03_denovo_widget.py), [notebook](notebooks/03_denovo_widget.ipynb)) | Annotate your own movie in napari, then edit by hand. |
| `00_data_formats` ([py](raw/00_data_formats.py), [notebook](notebooks/00_data_formats.ipynb)) | Build the inputs from your data: TIFF, Zarr, arrays, your own tracks. |

The examples download a small Cell Tracking Challenge dataset (PhC-C2DH-U373, 43 MB;
example 03 Fluo-N2DH-SIM+, 99 MB, which has divisions)
into `data/` on first run (`tabulatrack.datasets.fetch_ctc`) and write their outputs to
`out/`, both relative to where you run them. TabPFN runs on the GPU (about 2 minutes per
example on one RTX 3090). The very first run also downloads the TabPFN weights (about
0.9 GB).
