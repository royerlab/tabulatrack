from functools import cache
from typing import Any

import numpy as np
import polars as pl
import tracksdata as td

from tabulatrack.features import EID, ES, ET


@cache
def _quiet_gurobi() -> None:
    # tracksdata leaves Gurobi's log on; silence it at the first solve, not on import
    # (starting Gurobi's default environment prints the licence banner)
    try:
        import gurobipy

        gurobipy.setParam("OutputFlag", 0)
    except Exception:  # no gurobipy or no licence: hoct falls back to SCIP
        pass


def parental_softmax(
    proba: np.ndarray, target: np.ndarray, temperature: float, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize link scores per target cell.

    Returns the normalized score of each link, the target node ids and the
    probability of each target having no parent.
    """
    p = np.clip(np.asarray(proba, dtype=float), eps, 1.0 - eps)
    s = (p / (1.0 - p)) ** (1.0 / temperature)
    uniq, inv = np.unique(np.asarray(target), return_inverse=True)
    group_sum = np.zeros(uniq.size, dtype=float)
    np.add.at(group_sum, inv, s)
    return s / (group_sum[inv] + 1.0), uniq, 1.0 / (group_sum + 1.0)


def solve(
    graph: td.graph.BaseGraph,
    edge_ids: np.ndarray,
    similarity: np.ndarray,
    node_ids: np.ndarray,
    orphan_prob: np.ndarray,
    config: Any,
) -> list[int]:
    """Solve the tracking ILP; returns the ids of the selected edges."""
    import hoct.tracking as ht

    _quiet_gurobi()
    if "similarity" not in graph.edge_attr_keys():
        graph.add_edge_attr_key("similarity", pl.Float32, -1.0)
    graph.update_edge_attrs(
        attrs={"similarity": [float(v) for v in similarity]},
        edge_ids=[int(e) for e in edge_ids],
    )
    if "orphan_prob" not in graph.node_attr_keys():
        graph.add_node_attr_key("orphan_prob", pl.Float32, 1.0)
    graph.update_node_attrs(
        attrs={"orphan_prob": [float(v) for v in orphan_prob]},
        node_ids=[int(n) for n in node_ids],
    )
    solution = ht.solve_tracking(graph, config)

    key = td.DEFAULT_ATTR_KEYS.SOLUTION
    acc = solution.edge_attrs(attr_keys=[ES, ET, key]).filter(pl.col(key))
    accepted = set(zip(acc[ES].to_list(), acc[ET].to_list(), strict=True))
    te = graph.edge_attrs(attr_keys=[EID, ES, ET])
    return [
        e
        for e, s, t in zip(
            te[EID].to_list(), te[ES].to_list(), te[ET].to_list(), strict=True
        )
        if (s, t) in accepted
    ]
