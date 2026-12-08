# %% [markdown]
# # Example 3: annotate your own movie (de novo), with the napari widget
#
# TabulaTrack asks you about the links it is least sure of, and retracks after each
# batch of answers. The widget has three phases:
#
# 1. **Setup**: the movie (image + labels layers, or a candidate GEFF) and the context:
#    another annotated movie, the CTC bank, or only your answers (optionally starting
#    from the bank).
# 2. **Annotate**: is the outlined cell the parent of the other one? Keys: `a` yes,
#    `x` no, `u` unsure, `t` flip between the two frames. Each "yes" also rules out
#    the other candidate parents of that cell.
# 3. **Edit**: after Finish, correct the rest by hand with napari-track-edit.
#    TabulaTrack no longer retracks, so hand edits are never overwritten.
#
# Export (GEFF, CTC folder, or as context for the next movie) is at the bottom of the
# TabulaTrack tab. Needs the napari extra:
# `pip install "tabulatrack[napari] @ git+https://github.com/royerlab/tabulatrack"`.
# The widget is also in napari's Plugins menu (TabulaTrack).

# %%
import napari
from ctc_data import fetch_ctc
from dask.array.image import imread

from tabulatrack.napari.widget import open_widget

ds = fetch_ctc("PhC-C2DH-U373")  # downloads ~43 MB into data/ once

# %% [markdown]
# ## Open napari with the TabulaTrack tab
#
# Labels and images are set; pick a context and press Track.

# %%
viewer = napari.Viewer()
viewer.add_image(imread(str(ds / "02" / "t*.tif")), name="U373 02")
viewer.add_labels(imread(str(ds / "02_ERR_SEG" / "*.tif")), name="U373 02 labels")
widget = open_widget(viewer)
widget.images_edit.setText(str(ds / "02"))  # read again for gap filling
widget.work_edit.setText("out/u373_02_widget")
napari.run()
