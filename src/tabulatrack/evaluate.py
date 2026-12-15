import tracksdata as td


def evaluate(pred: td.graph.BaseGraph, gt: td.graph.BaseGraph) -> dict[str, float]:
    """CTC metrics of a tracking solution against ground-truth tracks."""
    metrics: dict[str, float] = td.metrics.evaluate_ctc_metrics(pred, gt)
    return metrics
