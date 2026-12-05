# TabulaTrack: code

The tracker behind every result in the paper. `TrackerConfig.ctc()` is the configuration
used on all 16 CTC datasets, `TrackerConfig.bacteria()` the one used on the bacteria
benchmark.

The input is a candidate graph in GEFF format: one node per detection, carrying the 19
detection features (S1.1), and the candidate links. The context graphs also carry the
ground-truth label of each link (`edge_is_gt`, `is_div`). Graphs, TabPFN-3.5 weights
(distributed by their provider) and a Gurobi licence (for the ILP) are not included.

```bash
pip install .
pip install ".[tabfm]"  # Causilo (bacteria) and the other scorers
```

```python
from tabulatrack import TrackerConfig, track

solution = track("HeLa/01/graph.geff", "HeLa/02/graph.geff")  # CTC
solution = track(movie, train_movies, TrackerConfig.bacteria())  # bacteria
```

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
