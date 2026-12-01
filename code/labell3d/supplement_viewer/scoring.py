"""Numerical helpers shared by the local reviewer and the benchmark."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def metrics(tp, pa, ga):
    return {
        "tp_area_m2": float(tp),
        "fp_area_m2": float(max(0, pa - tp)),
        "fn_area_m2": float(max(0, ga - tp)),
        "prediction_area_m2": float(pa),
        "gt_area_m2": float(ga),
        "precision": float(tp / pa) if pa else 0.0,
        "recall": float(tp / ga) if ga else 0.0,
        "iou": float(tp / (ga + pa - tp)) if ga + pa > tp else 0.0,
        "dice": float(2 * tp / (ga + pa)) if ga + pa else 0.0,
    }


def instance_matches(iou, threshold):
    """Maximize match count, then summed IoU. Require positive overlap."""
    iou = np.asarray(iou, dtype=float)
    reference_count = len(iou)
    eligible = (iou > 0) & (iou >= threshold)
    active = np.flatnonzero(eligible.any(axis=0))
    result = np.full(reference_count, -1, dtype=int)
    if not len(active):
        return result
    eligible = eligible[:, active]
    weights = np.zeros((reference_count, len(active) + reference_count))
    weights[:, :len(active)] = np.where(eligible, reference_count + 1 + iou[:, active], 0)
    rows, columns = linear_sum_assignment(weights, maximize=True)
    for row, column in zip(rows, columns):
        if column < len(active) and eligible[row, column]:
            result[row] = active[column]
    return result


def packed(cells):
    if len(cells) and (cells["face_id"].max() >= 2**23 or cells["u"].max() >= 2**20
                       or cells["v"].max() >= 2**20):
        raise ValueError("Surface cell exceeds the supported lossless key layout")
    return (
        (cells["face_id"].astype(np.uint64) << np.uint64(41))
        | (cells["u"].astype(np.uint64) << np.uint64(21))
        | (cells["v"].astype(np.uint64) << np.uint64(1))
        | cells["orientation"].astype(np.uint64)
    )
