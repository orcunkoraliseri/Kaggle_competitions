"""Pure-NumPy interior wall adjacency graph extraction for Graph-2R2C planning.

CRITICAL ISOLATION INVARIANT: This module must NEVER import from `smart_buildings`
or use any network/subprocess modules.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from sb_ctrl.topology import (
    _label_4conn_numpy,
    _pad_floor_plan_like_simulator,
)

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

try:
    from scipy import ndimage  # type: ignore
except ImportError:  # pragma: no cover
    ndimage = None  # type: ignore


def _match_room_labels(
    room_names: list[str], counts: np.ndarray
) -> dict[str, int] | None:
    """Resolve room IDs to 4-connected interior component labels."""
    max_lbl = len(counts) - 1
    parsed: dict[str, int] = {}
    used: set[int] = set()
    for rname in room_names:
        m = re.fullmatch(r"room_(\d+)", rname)
        if not m:
            parsed.clear()
            break
        rid = int(m.group(1))
        if rid <= 0 or rid > max_lbl or counts[rid] <= 0 or rid in used:
            return None
        parsed[rname] = rid
        used.add(rid)
    if parsed:
        return parsed

    used.clear()
    for rname in room_names:
        m = re.search(r"(\d+)$", rname)
        if not m:
            return None
        rid = int(m.group(1))
        if rid <= 0 or rid > max_lbl or counts[rid] <= 0 or rid in used:
            return None
        parsed[rname] = rid
        used.add(rid)
    return parsed


def extract_wall_adjacency_and_priors(
    floor_plan: Any,
    zone_map: Any,
    room_names: list[str],
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Extract row-normalized `(V, V)` shared interior-wall adjacency matrix.

    Args:
        floor_plan: Raw 2D floor plan array (`0` air, `1` wall, `2` exterior), or None.
        zone_map: Raw 2D zone map array matching `floor_plan` shape, or None.
        room_names: Ordered policy room names corresponding to indices `0..V-1`.

    Returns:
        Tuple `(w_wall_norm, has_nbr, graph_matched)` where `w_wall_norm` is
        `(V, V)` float64 row-normalized shared-wall weights, `has_nbr` is `(V,)`
        bool mask, and `graph_matched` is True if floor-plan geometry matched.
    """
    n_v = len(room_names)
    zero_mat = np.zeros((n_v, n_v), dtype=np.float64)
    zero_nbr = np.zeros(n_v, dtype=bool)
    if n_v == 0 or floor_plan is None or zone_map is None:
        return zero_mat, zero_nbr, False

    fp = np.asarray(floor_plan)
    zm = np.asarray(zone_map)
    if (
        fp.ndim != 2
        or zm.ndim != 2
        or fp.shape != zm.shape
        or 0 in fp.shape
        or 1 in fp.shape
    ):
        return zero_mat, zero_nbr, False

    padded_zm = _pad_floor_plan_like_simulator(zm)
    interior_mask = (padded_zm == 0).astype(np.uint8)
    if cv2 is not None:
        _, labels = cv2.connectedComponents(interior_mask, connectivity=4)
    elif ndimage is not None:
        struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
        labels, _ = ndimage.label(interior_mask, structure=struct)
    else:
        labels = _label_4conn_numpy(interior_mask != 0)

    labels = labels.astype(np.int32, copy=False)
    labels[padded_zm == 2] = 0
    max_lbl = int(labels.max())
    counts = np.bincount(labels.ravel(), minlength=max_lbl + 1)

    parsed_ids = _match_room_labels(room_names, counts)
    if parsed_ids is None:
        return zero_mat, zero_nbr, False

    remap = np.full(max_lbl + 1, -1, dtype=np.int32)
    for z_idx, rname in enumerate(room_names):
        remap[parsed_ids[rname]] = z_idx

    mapped = remap[labels]
    wall_mask = padded_zm == 1
    w_raw = np.zeros((n_v, n_v), dtype=np.float64)

    for axis in (0, 1):
        if axis == 0:
            a1, b1 = mapped[:-1, :], mapped[1:, :]
            a2, mid2, b2 = mapped[:-2, :], wall_mask[1:-1, :], mapped[2:, :]
        else:
            a1, b1 = mapped[:, :-1], mapped[:, 1:]
            a2, mid2, b2 = mapped[:, :-2], wall_mask[:, 1:-1], mapped[:, 2:]

        m1 = (a1 >= 0) & (b1 >= 0) & (a1 != b1)
        if np.any(m1):
            np.add.at(w_raw, (a1[m1], b1[m1]), 1.0)
            np.add.at(w_raw, (b1[m1], a1[m1]), 1.0)

        m2 = (a2 >= 0) & (b2 >= 0) & (a2 != b2) & mid2
        if np.any(m2):
            np.add.at(w_raw, (a2[m2], b2[m2]), 1.0)
            np.add.at(w_raw, (b2[m2], a2[m2]), 1.0)

    row_sum = np.sum(w_raw, axis=1)
    has_nbr = row_sum > 0.0
    if not np.any(has_nbr):
        return zero_mat, zero_nbr, False

    w_norm = np.where(
        has_nbr[:, None],
        w_raw / np.maximum(row_sum[:, None], 1.0),
        0.0,
    )
    return w_norm, has_nbr, True
