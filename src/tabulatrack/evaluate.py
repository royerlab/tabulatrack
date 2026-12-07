import tracksdata as td

SOL = td.DEFAULT_ATTR_KEYS.SOLUTION


def evaluate(pred: td.graph.BaseGraph, gt: td.graph.BaseGraph) -> dict[str, float]:
    """CTC metrics of a tracking solution against ground-truth tracks."""
    filters = []
    if SOL in pred.node_attr_keys():
        filters.append(td.NodeAttr(SOL) == True)  # noqa: E712
    if SOL in pred.edge_attr_keys():
        filters.append(td.EdgeAttr(SOL) == True)  # noqa: E712
    if filters:
        pred = pred.filter(*filters).subgraph().detach()
    metrics: dict[str, float] = td.metrics.evaluate_ctc_metrics(pred, gt)
    return metrics
