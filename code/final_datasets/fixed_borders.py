"""Apply an explicitly frozen physical plane to new projection identities."""
from copy import deepcopy
from pathlib import Path
import math
import numpy as np
import yaml
from project import read_json, sha
from .spatial import coordinate_bounds

FIELDS = ('origin_world', 'axis', 'axis_min_m', 'axis_max_m',
          'reconstructed_length_m', 'cutoff_m', 'context_m', 'target_fraction', 'axis_orientation')

def normalize_reference(value):
    if value is None: return None
    if not isinstance(value, dict) or set(value) != {'path', 'sha256'}:
        raise ValueError('fixed_borders requires path and sha256')
    path = Path(value['path']).resolve()
    if sha(path) != value['sha256']: raise ValueError('Fixed border manifest changed')
    data = read_json(path)
    if data.get('schema') != 'labell3d.fixed-borders.v1' or not isinstance(data.get('bridges'), dict):
        raise ValueError('Unsupported fixed border manifest')
    return dict(path=str(path), sha256=value['sha256'])

def apply_plane(plan, record):
    result = deepcopy(plan)
    origin = np.asarray(record['origin_world'], dtype=float)
    axis = np.asarray(record['axis'], dtype=float)
    if origin.shape != (3,) or axis.shape != (3,) or not np.isfinite(origin).all() or not np.isfinite(axis).all():
        raise ValueError('Invalid frozen border coordinates')
    if not math.isclose(float(np.linalg.norm(axis)), 1., abs_tol=1e-10):
        raise ValueError('Frozen border axis must be a unit vector')
    values = {k: float(record[k]) for k in ('axis_min_m','axis_max_m','reconstructed_length_m','cutoff_m','context_m','target_fraction')}
    if not all(math.isfinite(v) for v in values.values()) or values['context_m'] < 0 or values['reconstructed_length_m'] <= 0:
        raise ValueError('Invalid frozen border extent or context')
    if not math.isclose(values['axis_max_m']-values['axis_min_m'], values['reconstructed_length_m'], abs_tol=1e-9):
        raise ValueError('Inconsistent frozen border length')
    expected = values['axis_min_m'] + values['target_fraction'] * values['reconstructed_length_m']
    if not math.isclose(expected, values['cutoff_m'], abs_tol=1e-9):
        raise ValueError('Frozen cutoff and fraction disagree')
    result.update({k: deepcopy(record[k]) for k in FIELDS})
    for group in result['groups'].values():
        if group.get('location_bounds_world') is not None:
            group['axis_min_m'], group['axis_max_m'] = coordinate_bounds(group['location_bounds_world'], axis, origin)
    for key in ('native_face_policy','face_roles_path','face_roles_sha256','border_selection'):
        result.pop(key, None)
    return result

def build_plan(bridge, job, reference):
    from .border_planner import seed_plan, activation_thresholds
    reference = normalize_reference(reference)
    document = read_json(reference['path'])
    if bridge not in document['bridges']: raise ValueError('No frozen border for '+bridge)
    record = document['bridges'][bridge]
    paths = yaml.safe_load((Path(job)/'config/paths.yaml').read_text(encoding='utf-8'))
    mesh = Path(paths['mesh_obj'])
    if sha(mesh) != record['mesh_sha256']:
        raise ValueError('Fixed border requires the same mesh and coordinate system: '+bridge)
    base, _ = seed_plan(bridge, job, None, record['context_m'])
    plan = apply_plane(base, record)
    thresholds = activation_thresholds(plan, job)
    for gid, group in plan['groups'].items():
        group.update(role='valid' if plan['target_fraction'] >= thresholds[gid] else 'train',
                     assignment_reason='frozen physical border with fresh native-support/context and leakage-family protection')
    plan['border_selection'] = dict(policy='fixed-physical-border.v1', fixed_borders=reference,
        source_plan_sha256=record['source_plan_sha256'], mesh_sha256=record['mesh_sha256'],
        reoptimized=False, fresh_group_assignments=True)
    return plan, thresholds

def verify_plan(plan, reference):
    reference = normalize_reference(reference)
    record = read_json(reference['path'])['bridges'][plan['bridge']]
    if any(plan.get(key) != record[key] for key in FIELDS):
        raise RuntimeError('The frozen physical border moved')
    if plan.get('border_selection', {}).get('source_plan_sha256') != record['source_plan_sha256']:
        raise RuntimeError('Fixed border provenance differs')
