"""Export v1.1: common crop validity, unscreened B, quality-screened C."""
from dataclasses import dataclass
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from annotation_reprojection import dataset_constructor as dc
from annotation_reprojection.rle import decode_binary_mask_roi
from .rejected_labels import rows_for_rejected
from .edge_support import positive_polygon
from .crop_support import usable_support, POLICY, BC_POLICY
from .projection_geometry import evaluate
from .c_quality_support import support as c_quality_support, POLICY as C_CROP_POLICY

# Module parameters. Explicit configuration overrides take precedence.
CONTRACT_DEFAULT_VECTORIZE = True
CONTRACT_DEFAULT_MAX_WORKERS = 4


CONTRACT = 'export-v1.1'
EXPORT_NAME = 'Export v1.1'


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


def manual_observations(humans, regions, aliases, shape):
    height, width = shape
    result = []
    for polygon in humans:
        points = np.rint(np.asarray(polygon.normalized_vertices) * [width, height]).astype(np.int32)
        lo = np.maximum(0, points.min(axis=0)); hi = np.minimum([width, height], points.max(axis=0)+1)
        if np.any(hi <= lo):
            raise ValueError('Original annotation is outside the photograph: '+polygon.observation_id)
        values = np.zeros((hi[1]-lo[1], hi[0]-lo[0]), np.uint8)
        cv2.fillPoly(values, [points-lo], 1)
        region = regions[polygon.observation_id]
        result.append(Observation(polygon.observation_id, aliases.get(region, region), 'human',
            int(lo[0]), int(lo[1]), values.astype(bool), vertices=polygon.normalized_vertices))
    return result


def projected_observations(manual, payload, shape, aliases=None):
    """Depth-visible support only, grouped after component geometry checks.

    Bad members cannot borrow another member's visibility/angle evidence.
    Good members and authored originals take precedence over overlapping ignore.
    Raw holes stay holes; quality status changes labels only in C.
    """
    parts = {}; decisions = {}; kinds = {}; evidence = {}; owners=dict(aliases or {})
    for row in payload.get('group_quality', []):
        gid = row['id']
        decisions[gid] = (row['status'] == 'accepted', tuple(row.get('reasons', [])))
        owners.update({rid:gid for rid in row.get('members',[])})
    if payload.get('candidates') and not payload.get('group_quality'):
        raise ValueError('Expected exhaustive saved group-quality masks; refusing a lossy fallback')
    raw=payload.get('_export_raw_capture')
    if raw is None and payload.get('group_quality'):
        raise ValueError('Original depth-tested capture required; normalized masks are unsafe')
    for candidate in (raw or {}).get('candidates',[]):
        rid=candidate['region_id']
        for component in candidate.get('components',[]):
            if rid not in owners:raise ValueError('Unmapped captured region: '+rid)
            gid=owners[rid]
            values,image_shape,(x,y)=decode_binary_mask_roi(component['mask_rle'])
            if (tuple(image_shape)!=tuple(shape) or x<0 or y<0 or
                    x+values.shape[1]>shape[1] or y+values.shape[0]>shape[0]):
                raise ValueError('Raw captured support exceeds original photograph')
            verdict=evaluate(component);key=(gid,verdict['passed'])
            parts.setdefault(key,[]).append((x,y,values))
            evidence.setdefault(key,[]).append(dict(region_id=rid,
                component_id=component['component_id'],pixels=int(values.sum()),**verdict))
            kinds[key]='projected'
            decisions.setdefault(gid,(False,('no_saved_group_quality_decision',)))
    for item in manual:
        key=(item.group,True)
        parts.setdefault(key, []).append((item.x, item.y, item.values))
        decisions.setdefault(item.group, (True, ()))
        kinds[key] = 'human_and_projected' if kinds.get(key) else 'human'
    result = []
    for key in sorted(parts):
        gid,geometric=key
        x, y, values = union(parts[key])
        if values.any():
            passed, reasons = decisions[gid]
            result.append(Observation(gid+('::geometry_ignore' if not geometric else ''),
                gid,kinds[key],x,y,values,passed,reasons,
                geometry_passed=geometric,geometry_evidence=tuple(evidence.get(key,[]))))
    return result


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


def tile(observations, variant, x, y, shape, border=None, vectorize=CONTRACT_DEFAULT_VECTORIZE):
    if border is None:
        border = np.zeros(shape, bool)
    foreground = np.zeros(shape, bool); rejected = np.zeros(shape, bool)
    unusable = np.zeros(shape, bool)
    rows = []; decisions = []; groups = []; ignored_groups = []
    for item in observations:
        local = fragment(item, x, y, shape)
        if local is None:
            continue
        local &= ~border
        if not local.any():
            continue
        usable, components = usable_support(local, variant=variant, origin=(x,y),
            sensor_shape=item.sensor_shape, reference=(item.x,item.y,item.values))
        if not item.geometry_passed:usable[:]=False
        unusable |= local & ~usable
        accepted = variant != 'C' or item.passed
        retained=usable if accepted else np.zeros_like(usable)
        crop_quality=[]
        if variant=='C' and accepted:
            retained,crop_quality=c_quality_support(usable)
        rejected |= usable & ~retained
        decisions.append(dict(instance_id=item.identity, group=item.group,
            source_kind=item.source_kind, quality_passed=item.passed,
            geometry_passed=item.geometry_passed,
            geometry_reasons=sorted({r for e in item.geometry_evidence for r in e['reasons']}),
            reasons=list(item.reasons), pixels=int(local.sum()), usable_pixels=int(usable.sum()),
            retained_pixels=int(retained.sum()),crop_quality_components=crop_quality,components=components,
            tile_verdict='foreground' if retained.any() else 'ignore_255'))
        if retained.any():
            foreground |= retained; groups.append(item.group)
            direct = None
            if item.vertices is not None:
                height, width = shape
                # The caller attaches the original sensor dimensions below.
                sensor = item.sensor_shape
                direct = (np.asarray(item.vertices)*[sensor[1], sensor[0]]-[x,y])/[width,height]
            if vectorize:
                rows.extend(exact_rows(retained, direct=direct))
        if np.any(local & ~retained):
            ignored_groups.append(item.group)
    # A surviving positive label takes priority where two physical groups overlap.
    unusable &= ~foreground
    rejected &= ~foreground & ~unusable
    ignored = unusable | rejected
    mask = np.zeros(shape, np.uint8); mask[border | ignored] = 255; mask[foreground] = 1
    rejected_rows = exact_rows(ignored, 99) if vectorize else []
    return dict(mask=mask, rows=rows+rejected_rows, groups=sorted(set(groups)),
        ignored_groups=sorted(set(ignored_groups)), decisions=decisions, failures=[],
        foreground_pixels=int(foreground.sum()), ignore_pixels=int((border | ignored).sum()),
        border_ignore_pixels=int(border.sum()), quality_ignore_pixels=int(rejected.sum()),
        fragment_ignore_pixels=int(unusable.sum()),
        rejected_label_pixels=int(ignored.sum()), rejected_polygons=len(rejected_rows),
        crop_support_policy=POLICY if variant=='A' else BC_POLICY,
        c_crop_quality_policy=C_CROP_POLICY if variant=='C' else None,
        label_mask_iou=1.0)


def attach_sensor(observations, shape):
    for item in observations:
        item.sensor_shape = tuple(shape)
    return observations


def assert_bc(b_mask, c_mask):
    if not np.array_equal(b_mask == 0, c_mask == 0):
        raise RuntimeError('C changed B label support instead of only relabeling failed pixels')
    if np.any((b_mask == 255) & (c_mask != 255)):
        raise RuntimeError('C changed the common split-border ignore mask')
    if not set(np.unique(c_mask)) <= {0, 1, 255}:
        raise RuntimeError('Unexpected C semantic value')


def exhaustive_frame_roles(job, plan, context, human, regions, excluded=()):
    """Freeze every captured group/camera before quality and nomination selection."""
    with (job/'metrics/complete/cameras.csv').open(encoding='utf-8-sig',newline='') as stream:
        frames=list(csv.DictReader(stream))
    hashes={}
    for row in frames:
        if row['image_sha256'] in hashes:
            raise RuntimeError('Duplicate photograph registrations require explicit source-annotation reconciliation')
        hashes[row['image_sha256']]=row['camera_id']
    aliases=context['aliases']; excluded=set(excluded)
    def one(row):
        cid=row['camera_id']; groups=set()
        raw_path=job/'processing/runs/surface/checkpoints/candidate_store'/(cid+'.json')
        raw_fingerprint=hashlib.sha256(raw_path.read_bytes()).hexdigest() if raw_path.exists() else None
        path=context['candidate_paths'].get(cid); fingerprint=None
        if path:
            data=path.read_bytes();fingerprint=hashlib.sha256(data).hexdigest()
            payload=json.loads(data)['payload']
            if payload.get('candidates') and not payload.get('group_quality'):
                raise RuntimeError('Missing exhaustive group masks: '+cid)
            groups.update(r['id'] for r in payload.get('group_quality',[]))
        groups.update(aliases.get(regions[h.observation_id],regions[h.observation_id]) for h in human.get(cid,[]))
        roles={plan['groups'][g]['role'] if g in plan['groups'] else 'valid' for g in groups}
        if plan.get('whole_bridge_role') and groups:roles={plan['whole_bridge_role']}
        if cid in excluded:roles=set()
        return [dict(row,role=role,unit_id=cid+'__'+role,projection_payload_sha256=fingerprint,
                     raw_projection_sha256=raw_fingerprint)
                for role in sorted(roles or {'unused'})]
    with ThreadPoolExecutor(max_workers=CONTRACT_DEFAULT_MAX_WORKERS) as pool:
        return [row for values in pool.map(one,frames) for row in values]


def include_uncalibrated_originals(job, human, regions):
    """Restore measured original labels omitted from the calibrated job snapshot."""
    from annotation_reprojection.semantic_experiment import HumanPolygon
    from project import read_json
    from pathlib import Path
    human={cid:list(rows) for cid,rows in human.items()};regions=dict(regions)
    for source in read_json(job/'metrics/complete/unregistered_2d_labels.json'):
        cid=source['camera_id'];number=int(source['line']);path=Path(source['file'])
        line=path.read_text(encoding='utf-8-sig').splitlines()[number-1].strip()
        if hashlib.sha256(line.encode()).hexdigest()!=source['label_sha256']:
            raise RuntimeError('Uncalibrated original annotation changed: '+str(path))
        fields=line.split();points=tuple(map(tuple,np.array(list(map(float,fields[1:]))).reshape(-1,2)))
        if int(fields[0])!=0 or len(points)<3 or not np.isfinite(points).all():
            raise RuntimeError('Invalid uncalibrated original annotation')
        if any(h.source_line_sha256==source['label_sha256'] for h in human.get(cid,[])):
            continue
        identity=cid+'::original-line-'+str(number)
        width,height=source['image_width'],source['image_height']
        polygon=HumanPolygon(identity,'original',cid,0,path,number,source['label_sha256'],points,
            tuple((x*width,y*height) for x,y in points),width,height,'no_registered_camera')
        human.setdefault(cid,[]).append(polygon);regions[identity]=source['source_id']
    return human,regions
