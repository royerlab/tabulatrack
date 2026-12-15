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
#    `x` no, `u` unsure, `z` back, `t` flip between the two frames. Each "yes" also
#    rules out the other candidate parents of that cell.
# 3. **Edit**: after Finish, correct the rest by hand with napari-track-edit.
#    TabulaTrack no longer retracks, so hand edits are never overwritten.
#
# Export (GEFF or CTC folder) is at the bottom of the TabulaTrack tab. An exported GEFF
# can be loaded as context for the next movie. Needs the napari extra:
# `pip install "tabulatrack[napari]"`.
# The widget is also in napari's Plugins menu (TabulaTrack).
#
# The movie is CTC Fluo-N2DH-SIM+/01 (simulated nuclei): 65 frames, about 40 cells per
# frame and 28 divisions.

# %%
import napari
from dask.array.image import imread

from tabulatrack.datasets import fetch_ctc
from tabulatrack.napari.widget import open_widget

ds = fetch_ctc("Fluo-N2DH-SIM+")  # downloads ~99 MB into data/ once

# %% [markdown]
# ## Open napari with the TabulaTrack tab
#
# Labels and images are set; pick a context and press Track.

# %%
viewer = napari.Viewer()
viewer.add_image(imread(str(ds / "01" / "t*.tif")), name="SIM+ 01")
viewer.add_labels(imread(str(ds / "01_ERR_SEG" / "*.tif")), name="SIM+ 01 labels")
widget = open_widget(viewer)
widget.images_edit.setText(str(ds / "01"))  # read again for gap filling
widget.work_edit.setText("out/sim_01_widget")
napari.run()
