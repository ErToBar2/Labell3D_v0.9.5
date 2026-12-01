"""Compare compact rejected-instance contours with a corrected exact baseline."""
import cv2
import numpy as np

# Module parameters. Explicit configuration overrides take precedence.
CONTOUR_GUARD_ROW_METRICS_NP_MINIMUM_DIFFERENCES_0_DIFFERENCES_1_THRESHOLD = 0.02
CONTOUR_GUARD_ROW_METRICS_NP_MAX_DIFFERENCES_AXIS_1_THRESHOLD = 1.5
CONTOUR_GUARD_ROW_METRICS_LEN_NP_UNIQUE_NP_ROUND_POINTS_0_4_THRESHOLD = 2
CONTOUR_GUARD_ROW_METRICS_LEN_NP_UNIQUE_NP_ROUND_POINTS_1_4_THRESHOLD = 2
CONTOUR_GUARD_ROW_METRICS_HEIGHT_THRESHOLD = 2
CONTOUR_GUARD_ROW_METRICS_WIDTH_THRESHOLD = 4
CONTOUR_GUARD_ROW_METRICS_WIDTH_HEIGHT_THRESHOLD = 4



def row_metrics(rows, shape):
    result = dict(polygons=0, vertices=0, thin_horizontal_rectangles=0,
                  pixel_sized_rectangles=0, short_axis_edges=0)
    for row in rows:
        points = np.asarray(list(map(float, row.split()[1:]))).reshape(-1, 2) * [shape[1], shape[0]]
        _, _, width, height = cv2.boundingRect(np.rint(points).astype(np.int32))
        rectangle = (len(points) == 4 and len(np.unique(np.round(points[:, 0], 4))) == CONTOUR_GUARD_ROW_METRICS_LEN_NP_UNIQUE_NP_ROUND_POINTS_0_4_THRESHOLD
                     and len(np.unique(np.round(points[:, 1], 4))) == CONTOUR_GUARD_ROW_METRICS_LEN_NP_UNIQUE_NP_ROUND_POINTS_1_4_THRESHOLD)
        differences = np.abs(points - np.roll(points, 1, axis=0))
        axis = np.minimum(differences[:, 0], differences[:, 1]) < CONTOUR_GUARD_ROW_METRICS_NP_MINIMUM_DIFFERENCES_0_DIFFERENCES_1_THRESHOLD
        short = np.max(differences, axis=1) <= CONTOUR_GUARD_ROW_METRICS_NP_MAX_DIFFERENCES_AXIS_1_THRESHOLD
        result['polygons'] += 1
        result['vertices'] += len(points)
        result['thin_horizontal_rectangles'] += int(rectangle and height <= CONTOUR_GUARD_ROW_METRICS_HEIGHT_THRESHOLD and width >= CONTOUR_GUARD_ROW_METRICS_WIDTH_THRESHOLD)
        result['pixel_sized_rectangles'] += int(rectangle and width * height <= CONTOUR_GUARD_ROW_METRICS_WIDTH_HEIGHT_THRESHOLD)
        result['short_axis_edges'] += int((axis & short).sum())
    return result


def guard_candidate(original_rows, original_mask, proposed_rows, proposed_mask, evidence):
    """Fallback is permitted only to the instance-corrected exact baseline."""
    before = row_metrics([row for row in original_rows if row.startswith('255 ')], original_mask.shape)
    after = row_metrics([row for row in proposed_rows if row.startswith('255 ')], original_mask.shape)
    regressions = [key for key in before if after[key] > before[key]]
    evidence = dict(evidence, baseline_metrics=before, proposed_metrics=after)
    if regressions:
        evidence.update(refinement_applied=False, retained_baseline=True,
                        retained_reason='Complexity regression: ' + ', '.join(regressions),
                        proposed_ignored_pixels_added=evidence['ignored_pixels_added'],
                        ignored_pixels_added=0, maximum_added_distance_px=0)
        return list(original_rows), original_mask.copy(), evidence
    evidence.update(refinement_applied=proposed_rows != original_rows or not np.array_equal(proposed_mask, original_mask),
                    retained_baseline=False)
    return proposed_rows, proposed_mask, evidence
