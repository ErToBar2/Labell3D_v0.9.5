"""Bind finalized projection jobs, calibrate bridge borders and freeze inputs."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,hashlib,json,shutil,re
import numpy as np
from . import ROOT
from .border_planner import seed_plan,activation_thresholds,choose_border,prior_crop_groups
from .exporter import digest
from .projection_inputs import inputs_signature
from .local_photos import prepare as bind_photos
from .projection_geometry import evaluate
from project import read_json,atomic_json,sha
from annotation_reprojection.dataset_constructor import fixed_grid_origins

# Sampling and execution defaults.
ABC_PREPARE_PARAM_INCLUDE_INTEGER_LIMIT = 1216
ABC_PREPARE_PARAM_INCLUDE_INTEGER_LIMIT_2 = 1120


# Sampling and execution defaults.
ABC_PREPARE_PARAM_RAW_CROP_GROUPS_VARIANT = 'C'


# Module parameters. Explicit configuration overrides take precedence.
ABC_PREPARE_DEFAULT_MAX_WORKERS = 4
ABC_PREPARE_ONE_INT_ROW_WIDTH_THRESHOLD = 1216
ABC_PREPARE_ONE_INT_ROW_HEIGHT_THRESHOLD = 1120
ABC_PREPARE_DEFAULT_CONTEXT_M = 2.0
ABC_PREPARE_DEFAULT_TRAIN_FRACTION = 0.8
ABC_PREPARE_DEFAULT_WIDTH = 1216
ABC_PREPARE_DEFAULT_ROI = 0



def resolve_jobs(config):
    """A connected projection stage can pass finalized job folders directly."""
    manifest_path=Path(config['projection_manifest']).resolve() if config.get('projection_manifest') else None
    manifest=read_json(manifest_path) if manifest_path else {}
    registry_file=ROOT/'manifests/bridges.json'
    registry=read_json(registry_file) if not manifest and registry_file.is_file() else {}
    result={}
    for bridge,value in manifest.get('jobs',config.get('jobs',{})).items():
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',bridge):raise ValueError('Unsafe bridge identifier')
        spec=dict(value) if isinstance(value,dict) else dict(job=value)
        path=Path(spec['job'])
        if not path.is_absolute() and manifest_path:
            path=manifest_path.parent/path
        elif not path.is_absolute():
            if (ROOT/path).exists():path=ROOT/path
            elif path.exists():path=path.resolve()
            elif bridge in registry:path=ROOT/registry[bridge]['project']/'jobs'/spec['job']
            else:raise ValueError('Provide a finalized projection job folder for '+bridge)
        path=path.resolve()
        required=['metrics/complete/groups.json','metrics/complete/cameras.csv',
                  'metrics/complete/native-original-support/inventory.json',
                  'processing/runs/surface/input_manifest.json','group-quality.json']
        for name in required:
            if not (path/name).is_file():raise RuntimeError('Projection job is not finalized: '+str(path/name))
        image_root=spec.get('image_root',config.get('local_image_roots',{}).get(bridge))
        if image_root and manifest_path and not Path(image_root).is_absolute():image_root=str((manifest_path.parent/image_root).resolve())
        spec.update(job=str(path),image_root=str(image_root) if image_root else None)
        result[bridge]=spec
    if not result:raise ValueError('At least one finalized projection job is required')
    return result


def frame_inventory(job,plan,tiling=None,full_test_grid=False):
    """Every captured/authored physical group participates before quality gates."""
    from .tiling import normalize
    tile=normalize(tiling);tw,th=tile['width'],tile['height']
    if full_test_grid and plan.get('whole_bridge_role')!='test':
        raise ValueError('Full grid camera inventory requires a whole-bridge test split')
    job=Path(job);aliases={rid:gid for gid,g in plan['groups'].items() for rid in g['members']}
    authored=defaultdict(set)
    for row in read_json(job/'processing/runs/surface/input_manifest.json')['labels']:
        authored[row['source_camera_id']].add(aliases[row['region_id']])
    folder=job/read_json(job/'group-quality.json')['folder']/'candidates'
    with (job/'metrics/complete/cameras.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    hashes=[row['image_sha256'] for row in rows]
    if len(hashes)!=len(set(hashes)):raise RuntimeError('Duplicate photograph registrations require source reconciliation')
    def one(row):
        cid=row['camera_id'];raw=job/'processing/runs/surface/checkpoints/candidate_store'/(cid+'.json')
        quality=folder/(cid+'.json');groups=set(authored[cid])
        if raw.exists():
            data=raw.read_bytes();raw_sha=hashlib.sha256(data).hexdigest()
            payload=json.loads(data)['payload']
            if payload.get('camera_id')!=cid:raise RuntimeError('Raw capture belongs to another camera')
            if row.get('captured_candidates') and int(row['captured_candidates'])!=len(payload.get('candidates',[])):
                raise RuntimeError('Raw candidate inventory differs from finalized metrics: '+cid)
            groups.update(aliases[c['region_id']] for c in payload.get('candidates',[]) if c.get('components'))
            if row.get('capture_checkpoint_sha256') and raw_sha!=row['capture_checkpoint_sha256']:
                raise RuntimeError('Captured projection differs from completed metrics: '+cid)
        else:raw_sha=None
        if quality.exists():
            data=quality.read_bytes();quality_sha=hashlib.sha256(data).hexdigest()
            groups.update(g['id'] for g in json.loads(data)['payload'].get('group_quality',[]))
        else:quality_sha=None
        roles={plan['groups'][gid]['role'] for gid in groups}
        if plan.get('whole_bridge_role') and (groups or full_test_grid):roles={plan['whole_bridge_role']}
        if roles and raw_sha is None:raise RuntimeError('Missing exhaustive raw capture: '+cid)
        if roles and (int(row['width'])<tw or int(row['height'])<th):
            raise RuntimeError(f'Native photograph is smaller than the {tw} x {th} export tile')
        return [dict(row,role=role,unit_id=cid+'__'+role,raw_projection_sha256=raw_sha,
                     projection_payload_sha256=quality_sha) for role in sorted(roles or {'unused'})]
    with ThreadPoolExecutor(max_workers=ABC_PREPARE_DEFAULT_MAX_WORKERS) as pool:return [frame for batch in pool.map(one,rows) for frame in batch]


def raw_crop_groups(job,plan,variant=ABC_PREPARE_PARAM_RAW_CROP_GROUPS_VARIANT,tiling=None,ignore_manual_review_status=False):
    """Fallback calibration from quality-screened raw ROI occupancy, without RGB.

The final export still applies exact geometry, crop width and ownership gates.
This fallback is used when no source-matched exported reference is supplied.
"""
    from .tiling import normalize,origins
    tiles=normalize(tiling);tw,th=tiles['width'],tiles['height']
    job=Path(job);aliases={rid:gid for gid,g in plan['groups'].items() for rid in g['members']}
    folder=job/read_json(job/'group-quality.json')['folder']/'candidates'
    from group_quality import apply_source_reviews
    reviews=read_json(job/'source-quality.json').get('sources',{}) if not ignore_manual_review_status and (job/'source-quality.json').exists() else {}
    crops=defaultdict(set)
    with (job/'metrics/complete/cameras.csv').open(encoding='utf-8-sig',newline='') as stream:
        shapes={r['camera_id']:(int(r['height']),int(r['width'])) for r in csv.DictReader(stream)}
    sources={(r['source_camera_id'],r['source_line_sha256']):aliases[r['region_id']]
             for r in read_json(job/'processing/runs/surface/input_manifest.json')['labels'] if r['region_id'] in aliases}
    for path in sorted((job/'processing/runs/surface/checkpoints/candidate_store').glob('*.json')):
        if path.stem not in shapes:continue
        h,w=shapes[path.stem];raw=read_json(path)['payload'];qp=folder/path.name
        if variant=='C':
            if not qp.exists():continue
            payload=apply_source_reviews(read_json(qp)['payload'],reviews)
            accepted={r['id'] for r in payload.get('group_quality',[]) if r['status']=='accepted'}
        else:accepted=set(plan['groups'])
        minimum=50 if variant=='B' else 500;axis_minimum=16 if variant=='C' else 2 if variant=='A' else 3
        def include(gid,roi):
            rx,ry,rw,rh=roi
            if gid not in accepted or rw<axis_minimum or rh<axis_minimum:return
            for x,y in origins((h,w),tiles):
                if max(0,min(x+tw,rx+rw)-max(x,rx))*max(0,min(y+th,ry+rh)-max(y,ry))>=minimum:
                    crops[path.stem,x,y].add(gid)
        source=job/'inputs/labels'/(path.stem+'.txt')
        if source.exists():
            for line in source.read_bytes().splitlines(keepends=True):
                fields=line.decode('utf-8-sig').strip().split()
                if not fields or fields[0]!='0':continue
                gid=sources[path.stem,hashlib.sha256(line).hexdigest()]
                points=np.asarray(list(map(float,fields[1:]))).reshape(-1,2)*[w,h]
                lo=points.min(0);hi=points.max(0);include(gid,[lo[0],lo[1],hi[0]-lo[0]+1,hi[1]-lo[1]+1])
        for candidate in raw.get('candidates',[]) if variant!='A' else []:
            gid=aliases[candidate['region_id']]
            if gid not in accepted:continue
            for component in candidate.get('components',[]):
                if not evaluate(component)['passed']:continue
                rle=component['mask_rle'];include(gid,rle.get('roi',[ABC_PREPARE_DEFAULT_ROI,ABC_PREPARE_DEFAULT_ROI,w,h]))
    return list(crops.values())


def prepare(config,progress,jobs=None):
    output=Path(config['output']);jobs=jobs or resolve_jobs(config)
    source=Path(config['reuse_from']) if config.get('reuse_from') else None
    reference=read_json(Path(config['border_reference_manifest'])) if config.get('border_reference_manifest') else None
    if reference and config.get('border_reference_sha256') and sha(Path(config['border_reference_manifest']))!=config['border_reference_sha256']:
        raise RuntimeError('Border reference inventory changed')
    for bridge,spec in jobs.items():
        state=output/'_audit'/bridge;state.mkdir(parents=True,exist_ok=True);job=Path(spec['job'])
        current=inputs_signature(job);signature=digest(dict(inputs=current,release=config,job=str(job)))
        frozen=state/'inputs.json'
        if frozen.exists():
            previous=read_json(frozen)
            if previous['signature']!=signature:
                if (previous['inputs']!=current or list((state/'phases/ABC/cameras').glob('*.json'))):
                    raise RuntimeError('Projection/configuration changed; use a new output directory')
                # Before the first camera commit, rebuild all derived split state
                # under revised settings/code. Original photo bindings remain valid.
            else:
                if read_json(state/'split-integrity.json')!={name:sha(state/name) for name in ('plan.json','frames.json')}:
                    raise RuntimeError('Frozen split inventory changed')
                continue
        progress('Plan bridge border',bridge=bridge)
        override=config.get('bridge_roles',{}).get(bridge)
        supplied=config.get('planned_splits',{}).get(bridge)
        if config.get('fixed_borders') and not override:
            if supplied: raise ValueError('Do not combine fixed_borders with planned_splits')
            from .fixed_borders import build_plan as build_fixed_plan
            plan, thresholds = build_fixed_plan(bridge, job, config['fixed_borders'])
            atomic_json(state/'border-activation.json',dict(thresholds=thresholds,inputs=current))
        elif supplied:
            if supplied['inputs']!=current:raise ValueError('Planned split no longer matches the saved projections')
            from copy import deepcopy
            plan=deepcopy(supplied['plan'])
            if not plan.get('whole_bridge_role'):
                atomic_json(state/'border-activation.json',dict(thresholds=supplied['thresholds'],inputs=current))
        elif override:
            if override not in ('train','valid','test'):raise ValueError('Unknown bridge role override')
            groups=read_json(job/'metrics/complete/groups.json')
            plan=dict(
                whole_bridge_role=override,bridge=bridge,job_folder=str(job),
                groups={g['group_id']:dict(g,role=override,split_family=g['group_id']) for g in groups})
        else:
            source_state=source/'_audit'/bridge if source and (source/'_audit'/bridge).exists() else None
            base,method=seed_plan(bridge,job,source_state,config.get('context_m',ABC_PREPARE_DEFAULT_CONTEXT_M),bridge in config.get('reverse_bridges',[]))
            thresholds=activation_thresholds(base,job)
            crop_groups=[];reference_method=None
            variant=config.get('border_reference_dataset','C')
            if reference and reference.get('dataset','C')==variant and reference.get('inputs',{}).get(bridge)==current:
                merged=defaultdict(set)
                for row in reference['tiles']:
                    if row['bridge']==bridge:
                        parts=row['tile_id'].split('__');merged[parts[1],parts[-1]].update(row['groups'])
                crop_groups=list(merged.values())
                reference_method='source-matched exported reference inventory'
            if not crop_groups and source_state:
                crop_groups=prior_crop_groups(source,bridge,config.get('border_reference_dataset','C'))
                reference_method='source-matched previous export'
            if not crop_groups:
                crop_groups=raw_crop_groups(job,base,variant,tiling=config.get('tiling'),ignore_manual_review_status=config.get('ignore_manual_review_status',False));reference_method=variant+' input crop occupancy estimate'
            target=config.get('bridge_train_fractions',{}).get(bridge,config.get('train_fraction',ABC_PREPARE_DEFAULT_TRAIN_FRACTION))
            plan=choose_border(base,thresholds,crop_groups,target)
            plan['border_selection'].update(reference_dataset=config.get('border_reference_dataset','C'),
                reference_method=reference_method,spatial_evidence=method,reference_crops=len(crop_groups))
            atomic_json(state/'border-activation.json',dict(thresholds=thresholds,inputs=current))
        plan['group_counts']={role:sum(g['role']==role for g in plan['groups'].values()) for role in ('train','valid','test')}
        atomic_json(state/'plan.json',plan)
        progress('Freeze camera roles and raw capture fingerprints',bridge=bridge)
        frames=frame_inventory(job,plan,config.get('tiling'),full_test_grid=config.get('full_test_grid',False))
        if config.get('split_filter','all')!='all':frames=[r for r in frames if r['role']==config['split_filter']]
        atomic_json(state/'frames.json',frames)
        local=state/'local-photos';local.mkdir(exist_ok=True)
        old_inventory=source/'_audit'/bridge/'local-photos/inventory.json' if source else None
        if (old_inventory and old_inventory.exists() and
                read_json(source/'_audit'/bridge/'inputs.json')['inputs']==current):
            shutil.copy2(old_inventory,local/'inventory.json')
        else:
            if not spec.get('image_root'):raise ValueError('Provide a local image_root for '+bridge)
            bind_photos(job,state,spec['image_root'],
                dict(cameras=sha(job/'inputs/cameras.csv'),frames=sha(job/'metrics/complete/cameras.csv')),
                lambda stage,**kw:progress(stage,bridge=bridge,**kw))
        atomic_json(state/'split-integrity.json',{name:sha(state/name) for name in ('plan.json','frames.json')})
        atomic_json(frozen,dict(signature=signature,inputs=current,job=str(job),release=config))
        progress('Bridge inputs prepared',bridge=bridge,frames=sum(r['role']!='unused' for r in frames),
                 border=plan.get('border_selection'),whole_bridge_role=override)
    return jobs
