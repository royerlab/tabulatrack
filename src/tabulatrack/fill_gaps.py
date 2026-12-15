from copy import deepcopy
from pathlib import Path
from typing import Any

import geff
import numpy as np
import polars as pl
import rustworkx as rx
import scipy.ndimage as ndi
import skimage as ski
import tracksdata as td
from hoct import load_array
from tracksdata.nodes._mask import Mask

SOL = td.DEFAULT_ATTR_KEYS.SOLUTION
EID = td.DEFAULT_ATTR_KEYS.EDGE_ID
ES = td.DEFAULT_ATTR_KEYS.EDGE_SOURCE
ET = td.DEFAULT_ATTR_KEYS.EDGE_TARGET


class InverseGradient:
    """Per-frame edge map 1 / (1 + gradient) of the smoothed raw images."""

    def __init__(
        self,
        geff_path: str | Path,
        graph: td.graph.BaseGraph,
        sigma: float,
        images: Any = None,
    ):
        if images is None:  # the path stored in the candidate GEFF
            images = geff.GeffMetadata.read(Path(geff_path)).extra["tracksdata"]["path"]
        if isinstance(images, str | Path):
            images = load_array(images)
        if "z" in graph.node_attr_keys() and images.ndim == 3:
            images = images[:, None]
        self._array, self._sigma = images, sigma
        self._cache: dict[int, np.ndarray] = {}
        self.shape = images.shape

    def __getitem__(self, t: int) -> np.ndarray:
        if t not in self._cache:
            img = ndi.gaussian_filter(
                np.asarray(self._array[t], dtype=np.float32), sigma=self._sigma
            )
            grad_y, grad_x = ndi.sobel(img, axis=-2), ndi.sobel(img, axis=-1)
            self._cache[t] = 1 / (1 + np.sqrt(np.square(grad_y) + np.square(grad_x)))
        return self._cache[t]


def _remove_empty_node(graph: td.graph.BaseGraph, node_id: int) -> None:
    graph.update_node_attrs(attrs={SOL: False}, node_ids=[node_id])
    edges = graph.filter(
        node_ids=[node_id], include_sources=True, include_targets=True
    ).edge_attrs()
    edges = edges.filter(pl.col(SOL))
    parent_edge = edges.filter(pl.col(ET) == node_id)
    parent_id = None
    if len(parent_edge) > 0:
        graph.update_edge_attrs(attrs={SOL: False}, edge_ids=parent_edge[EID].to_list())
        parent_id = parent_edge[ES].item()
    children = edges.filter(pl.col(ES) == node_id)
    if len(children) > 0:
        graph.update_edge_attrs(attrs={SOL: False}, edge_ids=children[EID].to_list())
        if parent_id is not None:
            for child_id in children[ET].to_list():
                try:
                    edge_id = graph.edge_id(parent_id, child_id)
                    graph.update_edge_attrs(attrs={SOL: True}, edge_ids=[edge_id])
                except (rx.NoEdgeBetweenNodes, ValueError):
                    pass


def fill_gaps(
    grad: InverseGradient,
    graph: td.graph.IndexedRXGraph,
    max_gap: int,
    dilation_radius: int,
    morph_snake_kwargs: dict[str, Any],
) -> None:
    """Fill gaps of up to ``max_gap`` frames in a solution, in place.

    Along each selected link that skips frames, a cell is segmented in every missing
    frame with a morphological snake and linked in, replacing that link.
    """
    graph.assign_tracklet_ids(reset=True)
    edge_attrs = graph.edge_attrs().filter(
        pl.col("delta_t") > 1, pl.col("delta_t") <= max_gap
    )
    if edge_attrs.is_empty():
        return
    edge_attrs = td.functional.join_node_attrs_to_edges(graph.node_attrs(), edge_attrs)
    tmp_frame = np.zeros(grad.shape[1:], dtype=np.uint8)
    if SOL not in graph.node_attr_keys():
        graph.add_node_attr_key(SOL, pl.Boolean, default_value=True)
    if SOL not in graph.edge_attr_keys():
        graph.add_edge_attr_key(SOL, pl.Boolean, default_value=True)
    spatial_cols = ["z", "y", "x"] if "z" in graph.node_attr_keys() else ["y", "x"]

    new_nodes = []
    for row in list(edge_attrs.iter_rows(named=True)):
        edge_id = row["edge_id"]
        tgt_mask: Mask = row["target_mask"]
        tgt_pos = np.asarray([row[f"target_{c}"] for c in spatial_cols])
        tgt_t = row["target_t"]
        tgt_id = row["target_id"]
        src_pos = np.asarray([row[f"source_{c}"] for c in spatial_cols])
        src_id = row["source_id"]

        while row["delta_t"] > 1:
            tgt_mask_copy = deepcopy(tgt_mask)
            offset = np.round((src_pos - tgt_pos) * 0.5).astype(int)
            tgt_mask_copy.move(offset, image_shape=grad.shape[1:])
            tgt_mask_copy.paint_buffer(tmp_frame, 1)

            grad_frame = grad[tgt_t - 1]
            is_z_1 = grad_frame.shape[0] == 1
            if is_z_1:
                grad_frame = grad_frame[0]
                tmp_frame = tmp_frame[0]
            tmp_frame = ski.segmentation.morphological_geodesic_active_contour(
                grad_frame, init_level_set=tmp_frame, **morph_snake_kwargs
            )
            if is_z_1:
                tmp_frame = tmp_frame[None, ...]
            if tmp_frame.sum() == 0:
                break

            props = ski.measure.regionprops(tmp_frame)[0]
            attrs = {
                "t": tgt_t - 1,
                "mask": Mask(props.image, props.bbox),
                "bbox": np.asarray(props.bbox, dtype=int),
                td.DEFAULT_ATTR_KEYS.TRACKLET_ID: -1,
                SOL: True,
                "orphan_prob": 0.0,
            }
            if "label" in graph.node_attr_keys():
                attrs["label"] = -1
            for k, v in zip(spatial_cols, props.centroid, strict=False):
                attrs[k] = v.item()
            tgt_pos = props.centroid
            new_id = graph.add_node(attrs, validate_keys=False)
            new_nodes.append({**attrs, "node_id": new_id})

            graph.update_edge_attrs(attrs={SOL: False}, edge_ids=[edge_id])
            new_edge_attrs = {
                SOL: True,
                "delta_t": row["delta_t"] - 1,
                td.DEFAULT_ATTR_KEYS.MATCHED_EDGE_MASK: False,
                "edge_is_gt": False,
                "similarity": -1.0,
            }
            graph.add_edge(
                new_id, tgt_id, {**new_edge_attrs, "delta_t": 1}, validate_keys=False
            )
            edge_id = graph.add_edge(
                src_id, new_id, new_edge_attrs, validate_keys=False
            )
            tgt_mask = attrs["mask"]
            tgt_mask.paint_buffer(tmp_frame, 0)
            tgt_id = new_id
            tgt_t = tgt_t - 1
            row["delta_t"] = row["delta_t"] - 1

    steps = dilation_radius // 2 + 1
    nodes_by_time = {
        t: list(group.iter_rows(named=True))
        for (t,), group in graph.node_attrs(
            attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, "t", td.DEFAULT_ATTR_KEYS.MASK]
        ).group_by("t")
    }
    for _ in range(steps):
        for node in new_nodes:
            current_mask: Mask = node[td.DEFAULT_ATTR_KEYS.MASK]
            if current_mask.mask.sum() == 0:
                continue
            current_mask.dilate(2, image_shape=grad.shape[1:])
            for other in nodes_by_time.get(node["t"], []):
                if other["node_id"] == node["node_id"]:
                    continue
                current_mask -= other[td.DEFAULT_ATTR_KEYS.MASK]
                if current_mask.mask.sum() == 0:
                    _remove_empty_node(graph, node["node_id"])
                    break

    # what is flagged off by now: the links that got filled, and the empty fills
    ea = graph.edge_attrs(attr_keys=[EID, SOL])
    graph.bulk_remove_edges(ea.filter(~pl.col(SOL))[EID].to_list())
    na = graph.node_attrs(attr_keys=["node_id", SOL])
    graph.bulk_remove_nodes(na.filter(~pl.col(SOL))["node_id"].to_list())
