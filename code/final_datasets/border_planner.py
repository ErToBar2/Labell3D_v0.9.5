"""Choose one physical border per bridge from a desired validation crop share.

Native source-face/context implications are compiled into activation thresholds.
All members of a leakage family move together. Exported C crop occupancy is the
default reference; a new projection job can supply its own crop/group inventory.
"""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import math
import numpy as np
import yaml

from .spatial import geometry_assignment, identity_edges
from .projection_inputs import inputs_signature
from project import read_json, sha
from annotation_reprojection.mesh_cache import MeshCache

# Sampling and execution defaults.
BORDER_PLANNER_PARAM_PRIOR_CROP_GROUPS_VARIANT = 'C'


# Module parameters. Explicit configuration overrides take precedence.
BORDER_PLANNER_DEFAULT_REVERSE = False
BORDER_PLANNER_DEFAULT_FRACTION = 0.2
BORDER_PLANNER_CHOOSE_BORDER_ABS_TARGET_T_THRESHOLD = 1e-10


POLICY = dict(revision='per-bridge-crop-balanced-border.v1', default_train_fraction=.8,
              reference_dataset='C', context_m=2., preserve_leakage_families=True)


def mesh_for(job):
    paths = yaml.safe_load((Path(job)/'config/paths.yaml').read_text(encoding='utf-8'))
    roots = list(Path(paths['cache_root']).glob('mesh_*'))
    if len(roots) != 1:
        raise ValueError('Expected exactly one completed projection mesh cache')
    return MeshCache.open(roots[0])


def seed_plan(bridge, job, source_state=None, context_m=POLICY['context_m'], reverse=BORDER_PLANNER_DEFAULT_REVERSE):
    """Reuse spatial evidence only when the projection inputs still match."""
    if source_state and (Path(source_state)/'inputs.json').exists():
        frozen = read_json(Path(source_state)/'inputs.json')
        if frozen['inputs'] == inputs_signature(Path(job)):
            plan = read_json(Path(source_state)/'plan.json')
            is_reverse=plan.get('axis_orientation','').startswith('reversed')
            if not plan.get('whole_bridge_role') and plan.get('context_m', context_m)==context_m and is_reverse==reverse:
                return plan, 'verified prior projection/split evidence'
    groups = read_json(Path(job)/'metrics/complete/groups.json')
    native = read_json(Path(job)/'metrics/complete/native-original-support/inventory.json')
    mesh = mesh_for(job)
    edges = identity_edges(Path(job), groups, native)
    plan = geometry_assignment(groups, edges, np.asarray(mesh.positions, np.float64)+mesh.origin_world,
                               fraction=BORDER_PLANNER_DEFAULT_FRACTION, context_m=context_m, reverse=reverse)
    plan.update(bridge=bridge, job_folder=str(Path(job).resolve()))
    return plan, 'latest projection geometry and native source support'


def activation_thresholds(plan, job):
    """Equivalent to the original monotone native-face ownership protection.

Only source-support faces can promote a group, so the rest of the mesh need
not be materialized. A directed context dependency propagates validation from
one family into another; minimum activation fractions solve all cutoffs at once.
"""
    mesh = mesh_for(job)
    native = read_json(Path(job)/'metrics/complete/native-original-support/inventory.json')
    groups = plan['groups']
    aliases = {rid: gid for gid,g in groups.items() for rid in g['members']}
    support = defaultdict(set)
    for rid,row in native.items():
        support[aliases[rid]].update(row['native_mesh_face_ids'])
    ids = np.array(sorted(set().union(*support.values())), np.int64)
    if not len(ids):
        raise ValueError('No native source support available for a safe border')
    faces = mesh.faces[ids]
    world32 = np.asarray(mesh.positions[faces], np.float32)+np.asarray(mesh.origin_world, np.float32)
    low, high = world32.min(1), world32.max(1)
    axial = (np.asarray(mesh.positions[faces], np.float64)+mesh.origin_world-plan['origin_world'])@np.asarray(plan['axis'])
    minimum = axial.min(1)
    family_of = {gid:g['split_family'] for gid,g in groups.items()}
    families,owners = defaultdict(list),defaultdict(set)
    for gid,g in groups.items():
        families[g['split_family']].append(gid)
        for face_id in support[gid]:
            owners[face_id].add(g['split_family'])
    thresholds = {}
    for family,members in families.items():
        cutoff = math.inf
        for gid in members:
            if groups[gid]['location_bounds_world'] is None or not support[gid]:
                cutoff = -math.inf
                break
            cutoff = min(cutoff,groups[gid]['axis_min_m'],
                         float(minimum[np.searchsorted(ids,sorted(support[gid]))].min()))
        thresholds[family] = (-1. if not math.isfinite(cutoff) else
            (cutoff-plan['context_m']-plan['axis_min_m'])/plan['reconstructed_length_m'])
    edges = defaultdict(set)
    for gid,g in groups.items():
        if g['location_bounds_world'] is None:
            continue
        a,b = np.asarray(g['location_bounds_world'])
        near = ((high >= a-plan['context_m']) & (low <= b+plan['context_m'])).all(1)
        for face_id in ids[near]:
            edges[family_of[gid]].update(owners[int(face_id)])
    changed = True
    while changed:
        changed = False
        for a,targets in edges.items():
            for b in targets:
                if thresholds[b] > thresholds[a]:
                    thresholds[b] = thresholds[a]
                    changed = True
    result = {gid:thresholds[family_of[gid]] for gid in groups}
    if plan.get('native_face_policy'):
        f = plan['target_fraction']
        if any(('valid' if f>=t else 'train') != groups[gid]['role'] for gid,t in result.items()):
            raise RuntimeError('Native-source border compiler differs from saved ownership')
    return result


def forecast(crop_groups, thresholds, fraction):
    train = valid = 0
    for groups in crop_groups:
        if not groups:
            continue
        train += any(fraction < thresholds[gid] for gid in groups)
        valid += any(fraction >= thresholds[gid] for gid in groups)
    return dict(train=train,valid=valid,validation_fraction=valid/max(1,train+valid))


def choose_border(plan, thresholds, crop_groups, train_fraction=POLICY['default_train_fraction']):
    if not 0 < train_fraction < 1:
        raise ValueError('Train fraction must be between zero and one')
    if not crop_groups:
        raise ValueError('Border calibration requires crop/group observations')
    events = sorted({0.,1.,*(max(0.,min(1.,t)) for t in thresholds.values())})
    target = 1-train_fraction
    # Place the physical cut inside a stable ownership interval, rather than
    # exactly on a native-face activation threshold where rounding is ambiguous.
    candidates = sorted({*((a+b)/2 for a,b in zip(events,events[1:])),
                         *([target] if all(abs(target-t)>BORDER_PLANNER_CHOOSE_BORDER_ABS_TARGET_T_THRESHOLD for t in events) else [])})
    scored = [(abs((s:=forecast(crop_groups,thresholds,f))['validation_fraction']-target),
               abs(f-target),f,s) for f in candidates]
    usable = [r for r in scored if r[3]['train'] and r[3]['valid']]
    if not usable:
        raise ValueError('Spatial/source protections cannot provide both train and validation')
    _,_,fraction,counts = min(usable)
    result = deepcopy(plan)
    for gid,g in result['groups'].items():
        g.update(role='valid' if fraction>=thresholds[gid] else 'train',
                 assignment_reason='per-bridge crop target with native support/context and leakage-family protection')
    for obsolete in ('face_roles_path','face_roles_sha256','native_face_policy'):
        result.pop(obsolete,None)
    result.update(target_fraction=fraction,cutoff_m=plan['axis_min_m']+fraction*plan['reconstructed_length_m'],
        border_selection=dict(policy=POLICY,target_train_fraction=train_fraction,forecast=counts,
                              forecast_absolute_error=abs(counts['validation_fraction']-target),
                              crop_eligibility='estimated before final blackout/vector/quality gates'))
    return result


def prior_crop_groups(source_output, bridge, variant=BORDER_PLANNER_PARAM_PRIOR_CROP_GROUPS_VARIANT):
    from . import VARIANTS
    manifest = Path(source_output)/'Meta'/VARIANTS[variant]/'manifest.json'
    if not manifest.exists():
        return []
    crops = defaultdict(set)
    for row in read_json(manifest)['tiles']:
        if row['bridge'] == bridge:
            parts = row['tile_id'].split('__')
            crops[parts[1],parts[-1]].update(row['groups'])
    return list(crops.values())
