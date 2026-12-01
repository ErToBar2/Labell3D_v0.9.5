"""Instance-owned labels: accepted instances never become class-255 rims.

Quality decisions apply to objects, not to the difference between a raw bitmap
and an approximate vector boundary. Unresolved cross-source identity conflicts
are blocked unless a current-view authored original resolves the projection.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

# Module parameters. Explicit configuration overrides take precedence.
INSTANCE_SEMANTICS_DEFAULT_CORE_OVERLAP_AREA_M2 = 0
INSTANCE_SEMANTICS_DEFAULT_OVERLAP_AREA_M2 = 0
INSTANCE_SEMANTICS_DEFAULT_CONTACT_LENGTH_M = 0
INSTANCE_SEMANTICS_VALIDATE_POLYGON_INTERSECTION_POSITIVES_INT_I_AREA_THRESHOLD = 1e-07



class SemanticConflict(RuntimeError):
    pass


@dataclass
class Instance:
    group: str
    known: np.ndarray
    baseline: np.ndarray
    retained: np.ndarray
    authored: bool = False


def resolve(instances, relations, blackout):
    """Return true rejected-instance support and the owning class decisions."""
    owners = {item.group: item for item in instances}
    accepted = {item.group for item in instances if item.retained.any()}
    for gid in sorted(accepted):
        item = owners[gid]
        if (item.baseline & ~item.retained).any():
            raise SemanticConflict('Partial class decision within physical instance: ' + gid)
    suppressed = {}
    conflicts = []
    for edge in relations:
        a, b = edge['first'], edge['second']
        core=edge.get('core_overlap_area_m2',INSTANCE_SEMANTICS_DEFAULT_CORE_OVERLAP_AREA_M2)
        physical_evidence=core>0 or edge.get('overlap_area_m2',INSTANCE_SEMANTICS_DEFAULT_OVERLAP_AREA_M2)>0 or edge.get('contact_length_m',INSTANCE_SEMANTICS_DEFAULT_CONTACT_LENGTH_M)>0
        if a not in owners or b not in owners or a == b or not physical_evidence:
            continue
        if (a in accepted) == (b in accepted):
            continue
        positive, negative = (a, b) if a in accepted else (b, a)
        if core>0 and owners[positive].authored and not owners[negative].authored:
            suppressed[negative] = positive
        else:
            conflicts.append(dict(accepted=positive, rejected=negative, evidence=edge))
    conflicts = [edge for edge in conflicts if edge['rejected'] not in suppressed]
    if conflicts:
        raise SemanticConflict('Unresolved physical instance has both class 0 and 255: ' + repr(conflicts))
    foreground = np.zeros(blackout.shape, bool)
    ignored = np.asarray(blackout, bool).copy()
    rejected = []
    for item in instances:
        if item.group in accepted:
            foreground |= item.retained
        elif item.group not in suppressed:
            ignored |= item.known | item.baseline
            rejected.append(item.group)
    ignored &= ~foreground
    return foreground, ignored, dict(
        accepted_groups=sorted(accepted), rejected_groups=sorted(rejected),
        authored_projection_overrides=suppressed,
        instance_class_ids={gid:0 if gid in accepted else 255 for gid in owners if gid not in suppressed},
        mixed_instance_classes=0,
    )


def shapes(rows, shape):
    return [Polygon(np.asarray(list(map(float, row.split()[1:]))).reshape(-1, 2)
                    * [shape[1], shape[0]]) for row in rows]


def raster(rows, shape):
    mask = np.zeros(shape, np.uint8)
    for row in rows:
        points = np.rint(np.asarray(list(map(float, row.split()[1:]))).reshape(-1, 2)
                         * [shape[1], shape[0]]).astype(np.int32)
        cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def remove_contained(rows, shape):
    """Remove same-class filled containment, preserving the exact class raster.

    Bounding boxes and outlines enclosing a hole are insufficient evidence.
    If coordinate rounding makes a nominally contained child add pixels, block
    that output instead of silently deleting coverage or keeping a duplicate.
    """
    result = []
    removed = []
    if any(not row.split() or row.split()[0] not in ('0','255') for row in rows):
        raise SemanticConflict('Unsupported annotation class')
    for class_id in ('0','255'):
        members = [(index,row) for index,row in enumerate(rows) if row.split()[0] == class_id]
        if not members:
            continue
        polygons = shapes([row for _,row in members], shape)
        tree = STRtree(polygons)
        keep = []
        for j,polygon in enumerate(polygons):
            parent = next((int(i) for i in tree.query(polygon)
                           if i != j and (polygons[i].area > polygon.area or int(i) < j)
                           and polygons[i].covers(polygon)), None)
            if parent is None:
                keep.append(members[j])
            else:
                removed.append(dict(class_id=int(class_id), child=members[j][0], parent=members[parent][0]))
        before = raster([row for _,row in members], shape)
        after = raster([row for _,row in keep], shape)
        if not np.array_equal(before, after):
            raise SemanticConflict('Contained polygon has inconsistent raster rounding; boundary repair required')
        result.extend(keep)
    result.sort(key=lambda item:item[0])
    return [row for _,row in result], removed


def validate(rows, shape):
    """Check semantic overlap and actual same-class containment after writing."""
    clean, redundant = remove_contained(rows, shape)
    if redundant:
        raise SemanticConflict('Redundant contained same-class polygons remain')
    positive = [row for row in clean if row.startswith('0 ')]
    ignored = [row for row in clean if row.startswith('255 ')]
    if (raster(positive,shape) & raster(ignored,shape)).any():
        raise SemanticConflict('Class-0 and class-255 rasters overlap')
    positives = shapes(positive,shape)
    if positives and ignored:
        tree = STRtree(positives)
        for polygon in shapes(ignored,shape):
            if any(polygon.intersection(positives[int(i)]).area > INSTANCE_SEMANTICS_VALIDATE_POLYGON_INTERSECTION_POSITIVES_INT_I_AREA_THRESHOLD for i in tree.query(polygon)):
                raise SemanticConflict('Filled class-0 and class-255 vectors overlap')
    return dict(redundant_same_class_polygons=0, raster_class_overlap_pixels=0, geometric_class_overlap=False)
