# Examples

Each example is a Python script split into notebook cells (`# %%`): run it as a script,
or cell by cell in VS Code or Jupyter. Run from the repository root:

```bash
python examples/01_annotated_movie.py
```

| Example | What it shows |
|---|---|
| [`01_annotated_movie.py`](01_annotated_movie.py) | Track a movie with another annotated movie as context. |
| [`02_ctc_bank.py`](02_ctc_bank.py) | Track without any labels, from the CTC context bank. |
| [`03_denovo_widget.py`](03_denovo_widget.py) | Annotate your own movie in napari, then track (coming soon). |
| [`00_data_formats.py`](00_data_formats.py) | Build the inputs from your data: TIFF, Zarr, arrays, your own tracks. |

The examples download a small Cell Tracking Challenge dataset (PhC-C2DH-U373, 43 MB)
into `data/` on first run and write their outputs to `out/`. TabPFN runs on the GPU
(about 2 minutes per example on one RTX 3090).
