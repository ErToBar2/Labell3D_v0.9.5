"""Exclude zero-area raster fragments produced at a fixed crop boundary."""
import cv2
import numpy as np

# Module parameters. Explicit configuration overrides take precedence.
EDGE_SUPPORT_REMOVE_DEGENERATE_EDGE_COMPONENTS_COUNT_LABELS_STATS_SETTING = 8
EDGE_SUPPORT_POSITIVE_POLYGON_LEN_FIELDS_THRESHOLD = 7
EDGE_SUPPORT_POSITIVE_POLYGON_ABS_NP_DOT_POINTS_0_NP_ROLL_POINTS_1_1_NP_DOT_POINTS_1_NP_ROLL_POINTS_0_1 = 1e-10



def remove_degenerate_edge_components(mask):
    """Remove edge-touching points/straight lines; preserve other captured support.

    Test the connected annotation component, not rectangle pieces used to encode
    a valid polygon. No area threshold is applied to a genuine 2D component.
    """
    mask = np.asarray(mask, dtype=bool)
    if not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()):
        return mask, 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), EDGE_SUPPORT_REMOVE_DEGENERATE_EDGE_COMPONENTS_COUNT_LABELS_STATS_SETTING)
    boundary = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    remove = []
    for component in boundary:
        if component == 0:
            continue
        x, y, width, height, area = stats[component]
        flat = width == 1 or height == 1
        if not flat:
            points = cv2.findNonZero((labels[y:y+height, x:x+width] == component).astype(np.uint8))
            flat = cv2.contourArea(cv2.convexHull(points)) <= 0
        if flat:
            remove.append(int(component))
    if not remove:
        return mask, 0
    output = mask.copy()
    dropped = 0
    for component in remove:
        x, y, width, height, area = stats[component]
        local = output[y:y+height, x:x+width]
        local[labels[y:y+height, x:x+width] == component] = False
        dropped += int(area)
    return output, dropped


def positive_polygon(row, shape):
    """Require a finite, in-image polygon with positive continuous area."""
    fields = row.split()
    if len(fields) < EDGE_SUPPORT_POSITIVE_POLYGON_LEN_FIELDS_THRESHOLD or (len(fields)-1) % 2:
        return False
    coordinates = np.asarray(list(map(float, fields[1:])), dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(coordinates).all() or np.any(coordinates < 0) or np.any(coordinates > 1):
        return False
    points = coordinates * [shape[1], shape[0]]
    return bool(np.all(np.ptp(points, axis=0) > 0) and
                abs(np.dot(points[:, 0], np.roll(points[:, 1], 1)) -
                    np.dot(points[:, 1], np.roll(points[:, 0], 1))) > EDGE_SUPPORT_POSITIVE_POLYGON_ABS_NP_DOT_POINTS_0_NP_ROLL_POINTS_1_1_NP_DOT_POINTS_1_NP_ROLL_POINTS_0_1)
