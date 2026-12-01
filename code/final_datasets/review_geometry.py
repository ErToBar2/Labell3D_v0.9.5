"""Lossless, crop-local edits using the release's polygon rasterization rules."""
from uuid import uuid4

import cv2
import numpy as np
from shapely.geometry import Polygon

from .instance_semantics import remove_contained, validate
from .rejected_labels import rows_for_rejected

# Module parameters. Explicit configuration overrides take precedence.
REVIEW_GEOMETRY_ANNOTATION_LEN_FIELDS_THRESHOLD = 7
REVIEW_GEOMETRY_APPLY_LEN_VERTICES_THRESHOLD = 20000
REVIEW_GEOMETRY_DEFAULT_RADIUS = 0
REVIEW_GEOMETRY_APPLY_1_THRESHOLD = 20000
REVIEW_GEOMETRY_APPLY_0_5_THRESHOLD = 0.5
REVIEW_GEOMETRY_APPLY_0_5_THRESHOLD_2 = 200



def annotation(row, identity=None):
    fields = row.split()
    if len(fields) < REVIEW_GEOMETRY_ANNOTATION_LEN_FIELDS_THRESHOLD or len(fields) % 2 != 1 or fields[0] not in ('0', '255'):
        raise ValueError('Expected a class 0 or 255 YOLO polygon with at least three vertices.')
    points = np.asarray(fields[1:], dtype=float).reshape(-1, 2)
    if not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1):
        raise ValueError('Keep polygon vertices inside the crop.')
    if Polygon(points).area <= 0:
        raise ValueError('A polygon needs a nonzero area.')
    return dict(id=identity or 'manual:' + uuid4().hex, row=row.strip())


def class_id(item):
    return int(item['row'].split()[0])


def points(item, shape):
    return np.asarray(item['row'].split()[1:], dtype=float).reshape(-1, 2) * [shape[1], shape[0]]


def raster(item, shape):
    result = np.zeros(shape, np.uint8)
    vertices = np.rint(points(item, shape)).astype(np.int32)
    cv2.fillPoly(result, [vertices], 1)
    return result.astype(bool)


def semantic(items, shape):
    """No precedence rule can conceal overlapping damage and ignore labels."""
    result = np.zeros(shape, np.uint8)
    layers = {0: np.zeros(shape, bool), 255: np.zeros(shape, bool)}
    for item in items:
        layers[class_id(item)] |= raster(item, shape)
    if (layers[0] & layers[255]).any():
        raise ValueError('Damage and ignore annotations overlap.')
    result[layers[0]] = 1
    result[layers[255]] = 255
    return result


def trace(mask, label, identity=None):
    """Reuse the project's exact exporter, including hole and thin-pixel handling."""
    rows = rows_for_rejected(mask)
    result = []
    for index, row in enumerate(rows):
        result.append(annotation(str(label) + row[2:], identity if index == 0 else None))
    return result


def clean(items, shape):
    rows, _ = remove_contained([item['row'] for item in items], shape)
    remaining = list(items)
    result = []
    for row in rows:
        index = next(i for i, item in enumerate(remaining) if item['row'] == row)
        result.append(remaining.pop(index))
    return result


def finish(items, shape, expected, protected):
    """Validate saved vectors and masks against the actual requested pixels."""
    if protected.any() and np.any(semantic(items, shape)[protected] != 255):
        # Black pixels already ignored in C include the frozen split blackouts.
        restored = protected & (semantic(items, shape) != 255)
        items.extend(trace(restored, 255))
    items = clean(items, shape)
    try:
        validate([item['row'] for item in items], shape)
    except RuntimeError:
        # Subpixel authored edges can intersect even when the rounded masks do
        # not. Trace each instance separately; never merge adjacent instances.
        items = clean([part for item in items
                       for part in trace(raster(item, shape), class_id(item), item['id'])], shape)
        validate([item['row'] for item in items], shape)
    actual = semantic(items, shape)
    expected = expected.copy()
    expected[protected] = 255
    if not np.array_equal(actual, expected):
        raise ValueError('Polygon conversion changed mask pixels; this edit was not saved.')
    return items, actual


def apply(items, shape, operation, protected=None):
    """Return a new annotation list. Painting replaces other classes locally."""
    protected = np.zeros(shape, bool) if protected is None else protected
    items = [dict(item) for item in items]
    expected = semantic(items, shape)
    kind = operation.get('kind')
    identity = operation.get('id')
    target = next((item for item in items if item['id'] == identity), None)
    if kind in ('replace', 'delete', 'class') and target is None:
        raise ValueError('Select an annotation first.')

    if kind == 'delete':
        items.remove(target)
        expected = semantic(items, shape)
        return finish(items, shape, expected, protected)

    if kind == 'class':
        operation = dict(operation, kind='replace',
                         points=(points(target, shape) / [shape[1], shape[0]]).tolist())
        kind = 'replace'

    if kind in ('add', 'replace'):
        label = operation.get('classId')
        if label not in (0, 255):
            raise ValueError('Choose damage (0) or ignore (255).')
        vertices = np.asarray(operation.get('points', []), dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) > REVIEW_GEOMETRY_APPLY_LEN_VERTICES_THRESHOLD:
            raise ValueError('Invalid polygon vertices.')
        polygon = Polygon(vertices) if len(vertices) >= 3 else None
        if polygon is None or not polygon.is_valid or polygon.area <= 0:
            raise ValueError('Use at least three non-crossing vertices.')
        row = str(label) + ' ' + ' '.join(f'{v:.8f}' for v in vertices.ravel())
        new = annotation(row, identity if kind == 'replace' else None)
        if kind == 'replace':
            items.remove(target)
        footprint = raster(new, shape) & ~protected
        if not footprint.any():
            raise ValueError('The polygon has no editable pixels. Blacked-out ignore is locked.')
        if (raster(new, shape) & protected).any():
            additions = trace(footprint, label, new['id'])
        else:
            additions = [new]
        expected = semantic(items, shape)
        expected[footprint] = 1 if label == 0 else 255
        clipped = []
        for item in items:
            values = raster(item, shape)
            if class_id(item) != label and (values & footprint).any():
                clipped.extend(trace(values & ~footprint, class_id(item), item['id']))
            else:
                clipped.append(item)
        return finish(clipped + additions, shape, expected, protected)

    if kind == 'brush':
        label = operation.get('classId')
        if label not in (0, 255, -1):
            raise ValueError('Choose damage, ignore or erase.')
        vertices = np.asarray(operation.get('points', []), dtype=float)
        radius = float(operation.get('radius', REVIEW_GEOMETRY_DEFAULT_RADIUS))
        if (vertices.ndim != 2 or vertices.shape[1] != 2 or not 1 <= len(vertices) <= REVIEW_GEOMETRY_APPLY_1_THRESHOLD
                or not np.isfinite(vertices).all() or not REVIEW_GEOMETRY_APPLY_0_5_THRESHOLD <= radius <= REVIEW_GEOMETRY_APPLY_0_5_THRESHOLD_2):
            raise ValueError('Invalid brush stroke.')
        if (np.any(vertices < 0) or np.any(vertices > [shape[1], shape[0]])):
            raise ValueError('Keep the brush inside the image.')
        footprint = np.zeros(shape, np.uint8)
        vertices = np.rint(vertices).astype(np.int32)
        # Disks joined by round-ended segments make fast pointer motion continuous.
        r = max(1, round(radius))
        for point in vertices:
            cv2.circle(footprint, tuple(point), r, 1, -1)
        if len(vertices) > 1:
            cv2.polylines(footprint, [vertices], False, 1, r * 2 + 1)
        footprint = footprint.astype(bool) & ~protected
        value = 0 if label == -1 else 1 if label == 0 else 255
        expected[footprint] = value
        if not footprint.any():
            return items, expected
        additions = []
        if label != -1:
            if target is not None and class_id(target) == label:
                footprint = footprint | raster(target, shape)
                items.remove(target)
                additions = trace(footprint, label, target['id'])
            else:
                additions = trace(footprint, label)
        clipped = []
        for item in items:
            values = raster(item, shape)
            if (label == -1 or class_id(item) != label) and (values & footprint).any():
                clipped.extend(trace(values & ~footprint, class_id(item), item['id']))
            else:
                clipped.append(item)
        return finish(clipped + additions, shape, expected, protected)

    raise ValueError('Unknown annotation operation.')
