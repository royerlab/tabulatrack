# %% [markdown]
# # Example 3: annotate your own movie (de novo), with the napari widget
#
# TODO: the napari widget (built on napari-track-edit) is not released yet.
# Planned flow:
#
# 1. Build the candidate graph of your movie (`candidate_graph`, see
#    `00_data_formats.py`).
# 2. Open it in napari with the TabulaTrack widget; optionally start from the CTC bank
#    (example 2).
# 3. Accept or reject a few suggested links; each answer also labels the links it rules
#    out (a cell has one parent).
# 4. Track; correct; repeat until the tracks are good.
# 5. Save the tracks (`save_tracks`), or use them as context for the next movie
#    (`from_tracks`, see `00_data_formats.py`).
