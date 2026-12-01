"""Compact rejected-instance contours shared by production exports and hotfixes.

Keep class-0 text and pixels. The caller must supply only rejected-instance
support, never raw-minus-vector residuals of an accepted instance. Compact valid
contours replace scanline rectangles. Accepted instances never acquire a halo.
"""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
from shapely.geometry import Polygon, LineString, box
from shapely.ops import unary_union, split
from shapely import make_valid, set_precision
from shapely.affinity import translate
from shapely.errors import ShapelyError
from .hole_cleanup import fill_small_holes, POLICY as HOLE_POLICY

# Sampling and execution defaults.
REFINED_IGNORE_PARAM_REPAIRED_ROWS_ITERATIONS = 10


# Sampling and execution defaults.
REFINED_IGNORE_PARAM_REFINE_SAMPLING_SCHEDULE = (1.0, 0.75, 0.5, 0.25, 0.0)
REFINED_IGNORE_PARAM_SERIALIZE_SNAPPED = 1e-08
REFINED_IGNORE_PARAM_REPAIRED_ROWS_GEOMETRY = 0.75
REFINED_IGNORE_PARAM_REFINE_NATIVE_ROI = 0.49
REFINED_IGNORE_PARAM_REFINE_NATIVE_ROI_2 = 0.51
REFINED_IGNORE_PARAM_REPAIRED_ROWS_GEOMETRY_2 = 0.49


# Module parameters. Explicit configuration overrides take precedence.
REFINED_IGNORE_REFINE_NATIVE_SETTING = 0.75
REFINED_IGNORE_PIXEL_OUTLINE_BUFFER_SETTING = 0.01
REFINED_IGNORE_DEFAULT_JOIN_STYLE = 2
REFINED_IGNORE_REFINE_OLD_DISTANCE_THRESHOLD = 1.5
REFINED_IGNORE_DEFAULT_CONNECTIVITY = 8
REFINED_IGNORE_CENTRE_OUTLINE_LEN_CONTOUR_THRESHOLD = 3
REFINED_IGNORE_REFINE_OLD_DISTANCE_THRESHOLD_2 = 2.5


POLICY = {
    'revision': 'instance-owned-contours.v7',
    'foreground': 'preserve class-0 pixels; remove only redundant contained rows',
    'legitimate_rejected_instance_recall': 1.0,
    'maximum_added_ignore_distance_px': 2.5,
    'affected_foreground_boundary_band_px': 0.0,
    'seed_expansion_px': 1.5,
    'maximum_simplification_px': 1.0,
    'coordinate_decimals': 8,
    'protected_voids': 'larger background holes, edge-connected gaps and other classes',
    'tiny_hole_cleanup': HOLE_POLICY,
    'rectangular_strip_fallback': False,
    'acceptance_gate': 'retain baseline if polygon/vertex/rectangle/short-axis-edge complexity increases',
    'release_status': 'production; bounded same-class hole cleanup before contour selection',
}


class CompactContourUnavailable(RuntimeError):
    """No compact representation passed the pixel-preservation gates."""


def rasterize(rows, shape):
    result = np.zeros(shape, np.uint8)
    for row in rows:
        fields = row.split()
        coordinates = np.asarray(list(map(float, fields[1:]))).reshape(-1, 2)
        if not np.isfinite(coordinates).all() or np.any(coordinates < 0) or np.any(coordinates > 1):
            raise ValueError('Coordinates outside the crop')
        polygon = Polygon(coordinates)
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError('Invalid serialized polygon')
        points = np.rint(coordinates * [shape[1], shape[0]]).astype(np.int32)
        cv2.fillPoly(result, [points], 1)
    return result.astype(bool)


def polygon_parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry]
    return [part for child in getattr(geometry, 'geoms', []) for part in polygon_parts(child)]


def pixel_outline(mask):
    """Dissolve runs internally, exporting the resulting boundary, never runs."""
    runs = []
    for y, line in enumerate(mask):
        ends = np.flatnonzero(np.diff(np.pad(line.astype(np.int8), (1, 1))))
        runs.extend(box(a - .5, y - .5, b - .5, y + .5) for a, b in ends.reshape(-1, 2))
    return unary_union(runs).buffer(-REFINED_IGNORE_PIXEL_OUTLINE_BUFFER_SETTING, join_style=REFINED_IGNORE_DEFAULT_JOIN_STYLE)


def centre_outline(mask):
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    parts = []
    for index, contour in enumerate(contours):
        if hierarchy[0, index, 3] >= 0 or len(contour) < REFINED_IGNORE_CENTRE_OUTLINE_LEN_CONTOUR_THRESHOLD:
            continue
        holes = [ring.reshape(-1, 2) for j, ring in enumerate(contours)
                 if hierarchy[0, j, 3] == index and len(ring) >= 3]
        parts.append(make_valid(Polygon(contour.reshape(-1, 2), holes)))
    return unary_union(parts)


def simple_parts(polygon):
    """Split only to expose an actual hole; never decompose a region by rows."""
    if not polygon.interiors:
        return [polygon]
    hole = Polygon(polygon.interiors[0])
    point = hole.representative_point()
    x0, y0, x1, y1 = polygon.bounds
    options = []
    for line in (LineString([(x0 - 1, point.y), (x1 + 1, point.y)]),
                 LineString([(point.x, y0 - 1), (point.x, y1 + 1)])):
        pieces = polygon_parts(split(polygon, line))
        if len(pieces) > 1 and sum(len(p.interiors) for p in pieces) < len(polygon.interiors):
            options.append(pieces)
    if not options:
        raise ValueError('Cannot expose polygon hole without filling it')
    pieces = min(options, key=lambda ps: (len(ps), sum(len(p.exterior.coords) for p in ps)))
    return [part for piece in pieces for part in simple_parts(piece)]


def serialize(polygons, offset, shape):
    rows = []
    for polygon in polygons:
        clipped = translate(polygon, xoff=offset[0], yoff=offset[1]).intersection(box(0, 0, shape[1]-1, shape[0]-1))
        for part in polygon_parts(make_valid(clipped)):
            for simple in simple_parts(part):
                normalized = Polygon(np.asarray(simple.exterior.coords[:-1]) / [shape[1], shape[0]])
                snapped = set_precision(normalized, REFINED_IGNORE_PARAM_SERIALIZE_SNAPPED, mode='valid_output')
                for written in polygon_parts(snapped):
                    if written.interiors:
                        return None
                    row = '255 ' + ' '.join(f'{value:.8f}' for value in np.asarray(written.exterior.coords[:-1]).ravel())
                    parsed = Polygon(np.array(list(map(float, row.split()[1:]))).reshape(-1, 2))
                    if not parsed.is_valid or parsed.area <= 0:
                        return None
                    rows.append(row)
    return rows


def distance_to(mask):
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def row_geometry(rows, shape):
    return unary_union([make_valid(Polygon(np.rint(np.array(list(map(float, row.split()[1:]))).reshape(-1, 2)
                                                  * [shape[1], shape[0]]))) for row in rows])


def correction_cells(mask, padding):
    runs = []
    for y, line in enumerate(mask):
        ends = np.flatnonzero(np.diff(np.pad(line.astype(np.int8), (1, 1))))
        runs.extend(box(a - padding, y - padding, b - 1 + padding, y + padding)
                    for a, b in ends.reshape(-1, 2))
    return unary_union(runs)


def repaired_rows(geometry, required, allowed, offset, shape):
    """Repair only rasterization errors of a compact vector candidate."""
    for _ in range(REFINED_IGNORE_PARAM_REPAIRED_ROWS_ITERATIONS):
        parts = [part for polygon in polygon_parts(geometry) for part in simple_parts(polygon)]
        rows = serialize(parts, offset, shape)
        if not rows:
            return None
        represented = rasterize(rows, shape)[offset[1]:offset[1]+required.shape[0],
                                            offset[0]:offset[0]+required.shape[1]]
        missing = required & ~represented
        forbidden = represented & ~allowed
        if not missing.any() and not forbidden.any():
            return rows
        if forbidden.any():
            geometry = geometry.difference(correction_cells(forbidden, REFINED_IGNORE_PARAM_REPAIRED_ROWS_GEOMETRY))
        if missing.any():
            geometry = unary_union([geometry, correction_cells(missing, REFINED_IGNORE_PARAM_REPAIRED_ROWS_GEOMETRY_2)])
    return None


def refine(positive_rows, semantic, outline_hints=(), *, protected_background=None):
    """Return candidate labels/mask plus explicit geometry-change measurements."""
    foreground = semantic == 1
    manual = np.zeros(semantic.shape, bool) if protected_background is None else np.asarray(protected_background, bool)
    if manual.shape != semantic.shape:
        raise ValueError('Protected background shape differs from semantic mask')
    original_ignored = semantic == 255
    ignored, hole_evidence = fill_small_holes(original_ignored, foreground | manual)
    filled_holes = ignored & ~original_ignored
    if not np.array_equal(rasterize(positive_rows, semantic.shape), foreground):
        raise ValueError('Baseline foreground differs from labels')
    if not ignored.any():
        return list(positive_rows), semantic.copy(), {'ignored_pixels_added': 0, 'components': [],
                                                     'tiny_hole_cleanup': hole_evidence}

    # Use the same background connectivity as hole cleanup. Four-connected
    # filling would classify a diagonal opening as a protected void; contour
    # seeding could then seal its outlet and leave a new tiny hole behind.
    protected = binary_fill_holes(foreground | ignored, structure=np.ones((3, 3))) & ~(foreground | ignored)
    protected |= manual & ~(foreground | ignored)
    old_distance = distance_to(original_ignored)
    # Foreground proximity is never evidence of a rejected object. In particular,
    # do not turn accepted-object approximation pixels into a class-255 rim.
    allowed = ((old_distance <= REFINED_IGNORE_REFINE_OLD_DISTANCE_THRESHOLD_2) | filled_holes) & ~foreground & ~protected
    seed = (old_distance <= REFINED_IGNORE_REFINE_OLD_DISTANCE_THRESHOLD) & allowed
    seed |= ignored
    fg_geometry = row_geometry(positive_rows, semantic.shape)
    native = row_geometry(outline_hints, semantic.shape) if outline_hints else Polygon()
    native = native.buffer(REFINED_IGNORE_REFINE_NATIVE_SETTING, join_style=REFINED_IGNORE_DEFAULT_JOIN_STYLE)
    native = native.difference(fg_geometry.buffer(REFINED_IGNORE_REFINE_NATIVE_SETTING, join_style=REFINED_IGNORE_DEFAULT_JOIN_STYLE))

    count, components, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), connectivity=REFINED_IGNORE_DEFAULT_CONNECTIVITY)
    ignored_rows = []
    decisions = []
    for component in range(1, count):
        x, y, width, height, _ = map(int, stats[component])
        local = components[y:y+height, x:x+width] == component
        required = ignored[y:y+height, x:x+width] & local
        if not required.any():
            continue
        allowed_roi = allowed[y:y+height, x:x+width]
        native_roi = translate(native, xoff=-x, yoff=-y).intersection(box(-REFINED_IGNORE_PARAM_REFINE_NATIVE_ROI, -REFINED_IGNORE_PARAM_REFINE_NATIVE_ROI, width-REFINED_IGNORE_PARAM_REFINE_NATIVE_ROI_2, height-REFINED_IGNORE_PARAM_REFINE_NATIVE_ROI_2))
        geometries = [('native_vector_repaired', native_roi), ('pixel_centres_repaired', centre_outline(local)),
                      ('pixel_cells', pixel_outline(local))]
        chosen = None
        for (method, geometry), tolerance in ((g, t) for g in geometries for t in REFINED_IGNORE_PARAM_REFINE_SAMPLING_SCHEDULE):
            try:
                simple = []
                for polygon in polygon_parts(geometry):
                    simple.extend(simple_parts(polygon.simplify(tolerance, preserve_topology=True)))
                if method.endswith('_repaired'):
                    rows = repaired_rows(unary_union(simple), required, allowed_roi,
                                         np.array([x, y]), semantic.shape)
                else:
                    rows = serialize(simple, np.array([x, y]), semantic.shape)
            except (ValueError, RuntimeError, ShapelyError):
                # A failed alternative cannot invalidate a previously valid
                # candidate. Coverage and overlap gates still decide acceptance.
                continue
            if not rows:
                continue
            # Evaluate serialization at the actual native image scale, including
            # clipping and raster rounding. Never infer coverage from vector area.
            try:
                represented = rasterize(rows, semantic.shape)[y:y+height, x:x+width]
            except ValueError:
                continue
            if (required & ~represented).any() or (represented & ~allowed_roi).any():
                continue
            if fill_small_holes(represented, (foreground | manual)[y:y+height, x:x+width])[1]['pixels_filled']:
                continue
            complexity = sum((len(row.split()) - 1) // 2 for row in rows)
            candidate = (complexity + 16 * len(rows), len(rows), rows, tolerance, method)
            if chosen is None or candidate[:2] < chosen[:2]:
                chosen = candidate
        if chosen is None:
            raise CompactContourUnavailable(f'No valid compact ignore contour at {(x,y,width,height)}')
        _, number, rows, tolerance, method = chosen
        complexity = sum((len(row.split()) - 1) // 2 for row in rows)
        ignored_rows.extend(rows)
        decisions.append(dict(box=[x, y, width, height], required_pixels=int(required.sum()),
                              polygons=number, vertices=complexity, tolerance_px=tolerance, method=method))

    represented = rasterize(ignored_rows, semantic.shape)
    if (ignored & ~represented).any():
        raise RuntimeError('Known ignored pixels were lost')
    if (represented & ~allowed).any() or (represented & foreground).any():
        raise RuntimeError('Ignore contour exceeds its uncertainty envelope')
    candidate = foreground.astype(np.uint8)
    candidate[represented] = 255
    added = represented & ~original_ignored
    contour_added = added & ~filled_holes
    if fill_small_holes(represented, foreground | manual)[1]['pixels_filled']:
        raise RuntimeError('Ignore vectorization introduced an unfilled tiny hole')
    return list(positive_rows) + ignored_rows, candidate, dict(
        ignored_pixels_added=int(added.sum()),
        maximum_added_distance_px=float(old_distance[added].max(initial=0)),
        maximum_contour_added_distance_px=float(old_distance[contour_added].max(initial=0)),
        tiny_hole_cleanup=hole_evidence,
        protected_void_pixels=int(protected.sum()),
        affected_boundary_band_pixels=0,
        components=decisions,
    )
