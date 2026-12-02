"""Observation masks and exact polygon conversion for dataset export."""
from dataclasses import dataclass

import numpy as np
from annotation_reprojection import dataset_constructor as dc
from .edge_support import positive_polygon
from .rejected_labels import rows_for_rejected


@dataclass
class Observation:
    identity: str
    group: str
    source_kind: str
    x: int
    y: int
    values: np.ndarray
    passed: bool = True
    reasons: tuple = ()
    vertices: tuple | None = None
    sensor_shape: tuple | None = None
    geometry_passed: bool = True
    geometry_evidence: tuple = ()


def union(parts):
    """Union ROI masks without filling holes or changing their captured support."""
    parts = [p for p in parts if p[2].any()]
    if not parts:
        return 0, 0, np.zeros((0, 0), bool)
    x = min(p[0] for p in parts); y = min(p[1] for p in parts)
    right = max(px + a.shape[1] for px, py, a in parts)
    bottom = max(py + a.shape[0] for px, py, a in parts)
    result = np.zeros((bottom-y, right-x), bool)
    for px, py, values in parts:
        result[py-y:py-y+values.shape[0], px-x:px-x+values.shape[1]] |= values
    return x, y, result


def fragment(item, x, y, shape):
    height, width = shape
    left = max(x, item.x); top = max(y, item.y)
    right = min(x+width, item.x+item.values.shape[1])
    bottom = min(y+height, item.y+item.values.shape[0])
    if right <= left or bottom <= top:
        return None
    values = item.values[top-item.y:bottom-item.y, left-item.x:right-item.x]
    if not values.any():
        return None
    result = np.zeros(shape, bool)
    result[top-y:bottom-y, left-x:right-x] = values
    return result


def exact_rows(mask, class_id=0, direct=None):
    """Keep authored vertices when possible; otherwise represent every pixel exactly.

    Thin/cut/complex components are retained, using exact contour splits or pixel
    rectangles when YOLO's single-ring polygon format cannot represent a shape.
    """
    if not mask.any():
        return []
    if direct is not None:
        coordinates = np.asarray(direct)
        if np.all((coordinates >= 0) & (coordinates <= 1)):
            row = str(class_id)+' '+' '.join(f'{v:.10f}' for v in coordinates.ravel())
            if positive_polygon(row, mask.shape) and np.array_equal(dc._rasterize_rows([row], mask.shape), mask):
                return [row]
    rows = [str(class_id)+line[2:] for line in rows_for_rejected(mask)]
    if not all(positive_polygon(row, mask.shape) for row in rows):
        raise RuntimeError('Annotation polygon has zero area or coordinates outside the crop')
    if not np.array_equal(dc._rasterize_rows(rows, mask.shape), mask):
        raise RuntimeError('Exact polygon export lost annotation pixels')
    return rows
