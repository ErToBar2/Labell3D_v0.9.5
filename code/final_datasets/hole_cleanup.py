"""Fill only tiny enclosed voids with their surrounding annotation class."""
import cv2
import numpy as np


MAXIMUM_HOLE_PIXELS = 256
POLICY = dict(revision='same-class-tiny-holes.v1', maximum_hole_pixels=MAXIMUM_HOLE_PIXELS,
    units='native sensor pixels', background_connectivity=8, surrounding_class_required=True,
    other_class_pixels='protected', forbidden_pixels='protected', open_gaps='preserved',
    larger_holes='preserved', raw_projection_capture='unchanged')


def fill_small_holes(mask, forbidden=None, *, maximum_pixels=MAXIMUM_HOLE_PIXELS):
    """Return a copy plus evidence; never close an edge-connected background gap.

    A component of the class complement is eligible only if it is enclosed,
    contains at most the configured pixel count and contains no forbidden pixel.
    Other semantic classes must be passed as forbidden, so an island of another
    class cannot be swallowed along with its surrounding background.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('Expected a two-dimensional class mask.')
    if not isinstance(maximum_pixels, (int, np.integer)) or maximum_pixels < 0:
        raise ValueError('Hole size must be a nonnegative number of pixels.')
    blocked = np.zeros_like(mask) if forbidden is None else np.asarray(forbidden, dtype=bool)
    if blocked.shape != mask.shape:
        raise ValueError('Forbidden mask shape differs from the class mask.')
    evidence = dict(policy=POLICY['revision'], maximum_hole_pixels=int(maximum_pixels),
                    holes_filled=0, pixels_filled=0, filled_hole_areas=[])
    if not mask.size or not mask.any() or not maximum_pixels:
        return mask.copy(), evidence
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=POLICY['background_connectivity'])
    eligible = stats[:, cv2.CC_STAT_AREA] <= maximum_pixels
    eligible[0] = False
    boundary = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    eligible[boundary] = False
    eligible[np.unique(labels[blocked])] = False
    identities = np.flatnonzero(eligible)
    if len(identities):
        areas = stats[identities, cv2.CC_STAT_AREA]
        evidence.update(holes_filled=len(identities), pixels_filled=int(areas.sum()),
                        filled_hole_areas=sorted(map(int, areas)))
    return mask | eligible[labels], evidence
