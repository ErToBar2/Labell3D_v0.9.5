"""One planned spatial assignment shared by the viewer and a new export."""
from copy import deepcopy
from pathlib import Path
import math
from project import read_json, sha

DEFAULT_TRAIN_PERCENT = 80
DEFAULT_CONTEXT_M = 2
DEFAULT_BORDER_PERCENT = -1
DEFAULT_BRIDGE_ROLE = 'auto'
TRAIN_PERCENT_LIMITS = (1, 99)
CONTEXT_M_LIMITS = (0, 100)
BORDER_PERCENT_LIMITS = (-1, 100)
UNCHANGED_FRACTION_TOLERANCE = 1e-9


def options(settings=None):
    settings = settings or {}
    result = dict(train_percent=float(settings.get('exportTrainPercent', DEFAULT_TRAIN_PERCENT)),
                  context_m=float(settings.get('exportContext', DEFAULT_CONTEXT_M)),
                  border_percent=float(settings.get('exportBorderPercent', DEFAULT_BORDER_PERCENT)),
                  role=settings.get('exportBridgeRole', DEFAULT_BRIDGE_ROLE))
    if not all(math.isfinite(result[k]) for k in ('train_percent', 'context_m', 'border_percent')):
        raise ValueError('Export split settings must be finite')
    if not TRAIN_PERCENT_LIMITS[0] <= result['train_percent'] <= TRAIN_PERCENT_LIMITS[1] or not CONTEXT_M_LIMITS[0] <= result['context_m'] <= CONTEXT_M_LIMITS[1]:
        raise ValueError('Choose 1–99% train and a 0–100 m context margin')
    if not BORDER_PERCENT_LIMITS[0] <= result['border_percent'] <= BORDER_PERCENT_LIMITS[1] or result['role'] not in ('auto', 'mixed', 'train', 'valid', 'test'):
        raise ValueError('Invalid border position or bridge role')
    return result


def release_for(project, job):
    paths = [project.data.get('reviewRelease')]
    # Also discover a release beside the selected project; this works from a
    # relocated clean runtime and does not contain a workstation-specific path.
    for root in (project.root.parent.parent / 'datasets', Path(__file__).resolve().parents[3] / 'datasets'):
        if root.is_dir():
            paths.extend(sorted(root.glob('*'), key=lambda p: p.stat().st_mtime, reverse=True))
    for value in paths:
        if not value:
            continue
        root = Path(value)
        if root.name == 'C_QualityFilter':
            root = root.parent.parent
        config = root / 'release.json'
        if not config.exists():
            continue
        for bridge, spec in read_json(config).get('jobs', {}).items():
            source = Path(spec['job'] if isinstance(spec, dict) else spec).resolve()
            if source == job.resolve() and (root / '_audit' / bridge / 'plan.json').exists():
                return root, bridge
    result=job/'result.json'
    bridge=(read_json(result).get('options',{}).get('bridgeId') if result.exists() else None)
    bridge=bridge or (project.workspace() or {}).get('settings',{}).get('structureId') or project.data['name']
    from identifiers import bridge_identifier
    return None, bridge_identifier(bridge,project.data['id'])


def planned(project, job, settings=None, tiling=None):
    from final_datasets.border_planner import seed_plan, activation_thresholds, choose_border, prior_crop_groups
    from final_datasets.abc_prepare import raw_crop_groups
    from final_datasets.projection_inputs import inputs_signature
    requested = options(settings)
    root, bridge = release_for(project, job)
    state = root / '_audit' / bridge if root else None
    old = read_json(state / 'plan.json') if state else None
    if state and read_json(state / 'inputs.json')['inputs'] != inputs_signature(job):
        old = state = root = None
    role = requested['role']
    if role == 'auto':
        role = old.get('whole_bridge_role') if old else None
    if role in ('train', 'valid', 'test'):
        groups = deepcopy(old['groups']) if old else {g['group_id']: g for g in read_json(job / 'metrics/complete/groups.json')}
        for gid, g in groups.items():
            g.update(role=role, split_family=g.get('split_family', gid))
        plan = dict(bridge=bridge, whole_bridge_role=role, groups=groups, job_folder=str(job))
        thresholds = {}
    else:
        if old and not old.get('whole_bridge_role') and old.get('context_m') == requested['context_m']:
            base = deepcopy(old)
            thresholds = read_json(state / 'border-activation.json')['thresholds']
        else:
            base, _ = seed_plan(bridge, job, None, requested['context_m'])
            thresholds = activation_thresholds(base, job)
        unchanged = (old and not old.get('whole_bridge_role')
                     and requested['border_percent'] == -1
                     and abs(requested['train_percent'] / 100 - old.get('border_selection', {}).get('target_train_fraction', DEFAULT_TRAIN_PERCENT / 100)) < UNCHANGED_FRACTION_TOLERANCE
                     and requested['context_m'] == old.get('context_m'))
        if unchanged:
            plan = deepcopy(old)
        elif requested['border_percent'] >= 0:
            fraction = requested['border_percent'] / 100
            plan = deepcopy(base)
            for gid, g in plan['groups'].items():
                g.update(role='valid' if fraction >= thresholds[gid] else 'train',
                         assignment_reason='explicit border with native support/context and leakage-family protection')
            plan.update(target_fraction=fraction,
                        cutoff_m=base['axis_min_m'] + fraction * base['reconstructed_length_m'])
            plan['border_selection'] = dict(target_train_fraction=requested['train_percent'] / 100,
                                             explicit_border_percent=requested['border_percent'])
        else:
            crops = prior_crop_groups(root, bridge) if root and not tiling else []
            if not crops:
                crops = raw_crop_groups(job, base, 'C', tiling=tiling)
            plan = choose_border(base, thresholds, crops, requested['train_percent'] / 100)
    plan['group_counts'] = {r: sum(g['role'] == r for g in plan['groups'].values()) for r in ('train', 'valid', 'test')}
    return dict(plan=plan, thresholds=thresholds, inputs=inputs_signature(job), source_release=str(root) if root else None,
                settings=requested)


def preview(project, job, settings=None):
    value = planned(project, job, settings)
    plan = value['plan']
    return dict(bridge=plan['bridge'], job=job.name, wholeBridgeRole=plan.get('whole_bridge_role'),
                origin=plan.get('origin_world'), axis=plan.get('axis'), cutoff=plan.get('cutoff_m'),
                groups={gid: g['role'] for gid, g in plan['groups'].items()}, counts=plan['group_counts'],
                targetTrainPercent=value['settings']['train_percent'], planned=True,
                planFingerprint=sha(job / 'metrics/complete/groups.json'))
