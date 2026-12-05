import tracksdata as td

SOL = td.DEFAULT_ATTR_KEYS.SOLUTION


def evaluate(pred: td.graph.BaseGraph, gt: td.graph.BaseGraph) -> dict[str, float]:
    filters = []
    if SOL in pred.node_attr_keys():
        filters.append(td.NodeAttr(SOL) == True)
    if SOL in pred.edge_attr_keys():
        filters.append(td.EdgeAttr(SOL) == True)
    if filters:
        pred = pred.filter(*filters).subgraph().detach()
    return td.metrics.evaluate_ctc_metrics(pred, gt)
