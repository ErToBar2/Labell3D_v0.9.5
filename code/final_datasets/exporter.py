"""Camera-major A/B/C export with a shared grid and an auditable spatial split.

The existing maintained constructor owns quality, grouping, crop eligibility and
vectorization. This module adds spatial isolation and release packaging only.
"""
import collections
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import yaml

from . import ROOT, VARIANTS, ROLES
from .spatial import build_plan, frame_roles, native_guard, original_tile_forbidden, exported_faces
from .local_photos import IMAGE_POLICY, SPLIT_POLICY, original_rgb,write_crop
from .rejected_labels import rows_for_rejected,classes
from project import read_json, atomic_json, sha
from .artifact_integrity import sha as artifact_sha, statistics as integrity_statistics
from stages.s07_export import dataset_constructor
from stages.metrics_impl.native_surface_guard import FaceRenderer, load_bridge
from export_vectors import export_vector_hooks
from annotation_reprojection import dataset_constructor as dc

# Sampling and execution defaults.
EXPORTER_PARAM_EXPORT_CAMERA_VARIANT = 'A'
EXPORTER_PARAM_EXPORT_BRIDGE_VARIANT = 'A'


# Module parameters. Explicit configuration overrides take precedence.
EXPORTER_DEFAULT_READ_PIXELS = True
EXPORTER_DEFAULT_VALIDATION_LENGTH_FRACTION = 0.25
EXPORTER_DEFAULT_CONTEXT_M = 2.0
EXPORTER_DEFAULT_WORKERS = 2
EXPORTER_COMBINE_TIME_MONOTONIC_CHECKPOINT_THRESHOLD = 5
EXPORTER_CONSOLIDATE_TIME_MONOTONIC_CHECKPOINT_THRESHOLD = 5
EXPORTER_DEFAULT_BORDER_IGNORE_PIXELS = 0
EXPORTER_DEFAULT_QUALITY_IGNORE_PIXELS = 0
EXPORTER_DEFAULT_FRAGMENT_IGNORE_PIXELS = 0
EXPORTER_VALIDATE_UNIT_MIN_FIDELITY_THRESHOLD = 0.95



def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def link(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if artifact_sha(source)!=artifact_sha(target):
            raise RuntimeError('Existing artifact differs: '+str(target))
        return
    try:
        os.link(source,target)
    except OSError:
        shutil.copy2(source,target)


def inputs_signature(job):
    files=['config/quality.yaml','metrics/complete/complete.json','metrics/complete/groups.json',
           'metrics/complete/unregistered_2d_labels.json',
           'metrics/complete/native-original-support/inventory.json','group-quality.json','review-quality.json',
           'review-identities.json','regrouped-identities.json','source-quality.json',
           'processing/runs/surface/labell3d_clean_surface_overlap_groups.json']
    return {name:sha(job/name) for name in files if (job/name).exists()}


def saved_project(job):
    """Use the frozen job's bound camera inputs, without rescanning live images.

    Project() resolves thousands of legacy source paths across network drives.
    The constructor only needs the project ID; actual images are read from the
    saved job bindings and verified against the frozen frame hashes on export.
    """
    root=Path(job).resolve().parent.parent
    data=read_json(root/'project.labell3d.json')
    if data.get('schema')!='labell3d.local-project.v1':
        raise ValueError('Unsupported saved project schema')
    if (root/'COPY-INCOMPLETE.json').exists():
        raise ValueError('Project copy is incomplete')
    relocations=root/'asset-relocations.json'
    if relocations.is_file():
        os.environ['LABELL3D_RELOCATIONS']=str(relocations)
    else:
        os.environ.pop('LABELL3D_RELOCATIONS',None)
    return SimpleNamespace(root=root,data=data)


def isolate(composition, keep, plan, role):
    """Foreign/partially occluded instances become ignore; never fill across a guard."""
    foreground=np.zeros_like(keep); ignore=composition.ignore.copy()|~keep
    instances=[]; removed=[]
    for item in composition.instances:
        roi=dc._as_roi(item.mask)
        allowed=keep[roi.y:roi.y+roi.height,roi.x:roi.x+roi.width]
        owner=plan['groups'].get(item.region_id)
        good=owner is not None and owner['role']==role and not np.any(roi.values&~allowed)
        if good:
            foreground[roi.y:roi.y+roi.height,roi.x:roi.x+roi.width]|=roi.values
            instances.append(item)
        else:
            ignore[roi.y:roi.y+roi.height,roi.x:roi.x+roi.width]|=roi.values
            removed.append(item.region_id)
    ignore&=~foreground
    return replace(composition,foreground=foreground,ignore=ignore,instances=instances,
                   foreground_components=None),sorted(set(removed))


def tile(constructor, composition, policy, x, y, keep, cache):
    settings=constructor.configuration.settings
    mask,instances,decisions,invalid=constructor._tile_instances(composition,policy=policy,x=x,y=y,learnability_cache=cache)
    if invalid:
        raise RuntimeError('Release requires ignore_255 fragment policy')
    shape=mask.shape; allowed=keep[y:y+shape[0],x:x+shape[1]]
    rows,valid,failed,vectors,failures=dc._rows_for_instances(instances,image_shape=shape,
        stride=int(settings['tiling']['stride_px']),preserve_human_polygon=True)
    # Polygon simplification must also respect the spatial guard. Reject a whole
    # instance if its vector reaches another split; do not crop a polygon sliver.
    unsafe={v.region_id for line,v in zip(rows,valid) if np.any(dc._rasterize_rows([line],shape)&~allowed)}
    chosen=[(line,v,vector) for line,v,vector in zip(rows,valid,vectors) if v.region_id not in unsafe]
    mask[failed]=255
    original=mask==1
    mask[original]=255
    rows=[r[0] for r in chosen]; valid=[r[1] for r in chosen]
    foreground=dc._union_masks((v.mask for v in valid),shape)
    mask[foreground]=1; mask[~allowed]=255
    if np.any(foreground&~allowed):
        raise RuntimeError('Vector normalization crossed spatial guard')
    fidelity=dc._mask_fidelity(mask==1,dc._rasterize_rows(rows,shape))
    if rows and min(fidelity)<float(settings['vectorization']['minimum_union_fidelity']):
        mask[mask==1]=255; rows=[]; valid=[]
        failures.append({'reason':'tile_label_mask_fidelity_failed','fidelity':list(fidelity)})
    if not composition.training_eligible:
        mask[mask==1]=255; rows=[]; valid=[]
    return dict(mask=mask,rows=rows,groups=sorted({v.region_id for v in valid}),
                rejected_mask=(mask==255)&composition.physical[y:y+shape[0],x:x+shape[1]]&~dc._rasterize_rows(rows,shape),
                decisions=decisions,failures=failures,spatial_vector_exclusions=sorted(unsafe),
                foreground_pixels=int((mask==1).sum()),ignore_pixels=int((mask==255).sum()),
                label_mask_iou=float(fidelity[0]))


def paired_tiles(b_tiles,c_tiles,empty_policy):
    """C cannot add/move a crop. Optional empty tiles retain ignore masks."""
    baseline={xy:t for xy,t in b_tiles.items() if t['foreground_pixels']>0}
    candidates={xy:c_tiles[xy] for xy in baseline}
    if not any(t['foreground_pixels']>0 for t in candidates.values()):
        return baseline,{}
    if empty_policy=='tile':
        candidates={xy:t for xy,t in candidates.items() if t['foreground_pixels']>0}
    elif empty_policy!='photograph':
        raise ValueError('Unknown empty-tile policy')
    return baseline,candidates


def write_dataset_yaml(folder, class_name):
    folder.mkdir(parents=True,exist_ok=True)
    for role in ROLES:
        for kind in ('images','labels','masks'):
            (folder/role/kind).mkdir(parents=True,exist_ok=True)
    (folder/'dataset.yaml').write_text(yaml.safe_dump(dict(path=str(folder.resolve()),
        train='train/images',val='valid/images',test='test/images',
        names={0:class_name,**{i:f'Unused_{i:02d}' for i in range(1,99)},99:'Rejected'},
        ignore_class_ids=[99]),sort_keys=False),encoding='utf-8')


def validate_unit(root,record,read_pixels=EXPORTER_DEFAULT_READ_PIXELS,baseline=None):
    counts=collections.Counter()
    for variant,tiles in record['tiles'].items():
        for row in tiles:
            files={k:root/v for k,v in row['files'].items()}
            for kind,path in files.items():
                if not path.is_file() or artifact_sha(path)!=row['sha256'][kind]:
                    raise RuntimeError('Missing or changed release artifact: '+str(path))
            if read_pixels:
                with Image.open(files['masks']) as image:
                    mask=np.asarray(image)
                if not set(np.unique(mask)).issubset({0,1,255}):
                    raise RuntimeError('Invalid semantic values')
                if record.get('export_contract'):
                    border=row.get('border_ignore_pixels',EXPORTER_DEFAULT_BORDER_IGNORE_PIXELS);quality=row.get('quality_ignore_pixels',EXPORTER_DEFAULT_QUALITY_IGNORE_PIXELS)
                    fragments=row.get('fragment_ignore_pixels',EXPORTER_DEFAULT_FRAGMENT_IGNORE_PIXELS)
                    if int((mask==255).sum())!=border+quality+fragments:
                        raise RuntimeError('Ignore pixels have no border/fragment/quality provenance')
                    if variant in ('A','B') and quality:
                        raise RuntimeError('A/B cannot contain quality-filtered pixels')
                by_class=classes(files['labels'].read_text().splitlines());lines=by_class[0]
                if record.get('export_contract') in ('border-only-shared-grid-abc.v3','export-v1.1'):
                    from .edge_support import positive_polygon
                    if mask.shape != (row['height'],row['width']):
                        raise RuntimeError('Annotation mask dimensions differ from crop')
                    native_h,native_w=record['native_shape']
                    if not (0<=row['x']<=native_w-row['width'] and 0<=row['y']<=native_h-row['height']):
                        raise RuntimeError('Crop coordinates extend outside the original photograph')
                    with Image.open(files['images']) as image:
                        if image.size != (row['width'],row['height']):
                            raise RuntimeError('RGB image and annotation dimensions differ')
                    if not all(positive_polygon(line, mask.shape) for rows in by_class.values() for line in rows):
                        raise RuntimeError('Zero-area or out-of-image annotation polygon')
                    if (variant in ('A','B') or record.get('export_contract')=='export-v1.1') and not np.any(mask==1):
                        raise RuntimeError('Exported crop has no usable annotation pixels')
                    if not np.array_equal(mask==1,dc._rasterize_rows(lines,mask.shape)):
                        raise RuntimeError('Annotation polygons do not exactly match foreground pixels')
                    if record.get('export_contract')=='export-v1.1':
                        from .crop_support import usable_support
                        if not np.array_equal(usable_support(mask==1,variant='A' if variant=='A' or not record.get('bc_geometry_policy') else 'B',validation_only=True)[0],mask==1):
                            raise RuntimeError('Foreground contains a tiny or one-dimensional component')
                if bool(lines)!=bool(np.any(mask==1)):
                    raise RuntimeError('Labels and foreground disagree')
                if lines:
                    fidelity=dc._mask_fidelity(mask==1,dc._rasterize_rows(lines,mask.shape))
                    if min(fidelity)<EXPORTER_VALIDATE_UNIT_MIN_FIDELITY_THRESHOLD:
                        raise RuntimeError('Label/mask fidelity below standard')
                rejected=dc._rasterize_rows(by_class[99],mask.shape)
                if np.any(rejected&(mask!=255)):
                    raise RuntimeError('Rejected YOLO label covers non-ignore pixels')
                if np.any(rejected&dc._rasterize_rows(lines,mask.shape)):
                    raise RuntimeError('Rejected and accepted YOLO polygons overlap')
                if 'rejected_label_pixels' in row and int(rejected.sum())!=row['rejected_label_pixels']:
                    raise RuntimeError('Rejected label pixels changed')
            counts[variant]+=1
    if baseline is None:
        baseline=record['tiles']['B']
        if record.get('variant')=='C':
            baseline=read_json(root/'_audit/phases/B/cameras'/(record['unit_id']+'.json'))['tiles']['B']
    b={r['tile_id']:r for r in baseline}; c={r['tile_id']:r for r in record['tiles']['C']}
    if not c.keys()<=b.keys():
        raise RuntimeError('C introduced a crop absent from B')
    if record['empty_policy']=='photograph' and c and c.keys()!=b.keys():
        raise RuntimeError('B/C photograph crop inventories differ')
    if record.get('export_contract') and record.get('export_contract')!='export-v1.1' and record.get('variant') in ('C','combined') and c.keys()!=b.keys():
        raise RuntimeError('C must retain every B tile, including fully ignored tiles')
    for key,row in c.items():
        if row['sha256']['images']!=b[key]['sha256']['images']:
            raise RuntimeError('B/C RGB crops differ')
    return counts


def export_camera(constructor,bridge,policies,human,regions,frame,plan,keep,root,metadata,
                  signature,empty_policy,payload,forbidden=None,variant=EXPORTER_PARAM_EXPORT_CAMERA_VARIANT,baseline=None,rgb_sources=None,
                  export_contract=None,release_root=None):
    if export_contract:
        from .contract_export import export_camera as current_export
        return current_export(constructor,bridge,human,regions,frame,plan,root,metadata,signature,
            payload,forbidden,variant,baseline or [],rgb_sources or {},release_root)
    cid=frame['camera_id']; role=frame['role']; settings=constructor.configuration.settings['tiling']
    width,height=int(settings['width']),int(settings['height'])
    if forbidden is None:forbidden=np.zeros_like(keep)
    if forbidden.shape!=keep.shape:raise ValueError('RGB split guard shape differs')
    origins=dc.fixed_grid_origins(keep.shape,settings)
    eligible=origins if variant!='C' else [(r['x'],r['y']) for r in (baseline or [])]
    record=dict(camera_id=cid,role=role,image_sha256=frame['image_sha256'],input_signature=signature,
                empty_policy=empty_policy,tiles={k:[] for k in VARIANTS},omissions={},spatial_exclusions={},
                image_policy=IMAGE_POLICY,split_rgb_policy=SPLIT_POLICY,
                native_shape=list(keep.shape),unit_id=frame['unit_id'],variant=variant,
                blacked_out_pixels=int(forbidden.sum()))
    if not eligible:
        record['omissions']={k:{'omitted_grid_tiles':len(origins),'reason':'no positive baseline crops'} for k in VARIANTS}
        atomic_json(metadata,record)
        return record
    compositions={}
    with export_vector_hooks():
        for current,policy in policies.items():
            if current!=variant:continue
            if variant=='A' and not human.get(cid):
                continue
            comp=constructor._compose_camera(bridge=bridge,policy=policy,camera_id=cid,
                human=human.get(cid,[]),region_by_observation=regions,camera_record=payload)
            comp,removed=isolate(comp,keep,plan,role)
            record['spatial_exclusions'][variant]=removed
            record['omissions'][variant]={'frame_eligibility':comp.eligibility_reasons}
            compositions[variant]=comp
        tiles={k:{} for k in VARIANTS}
        for variant,comp in compositions.items():
            cache={}
            for x,y in eligible:
                if variant=='A' and not comp.foreground[y:y+int(settings['height']),x:x+int(settings['width'])].any():
                    continue
                tiles[variant][(x,y)]=tile(constructor,comp,policies[variant],x,y,keep,cache)
        for key in VARIANTS:tiles[key]={xy:t for xy,t in tiles[key].items() if t['foreground_pixels']}
    for variant in VARIANTS:
        record['omissions'].setdefault(variant,{})['omitted_grid_tiles']=len(origins)-len(tiles[variant])
    if any(tiles.values()):
        imagepath=compositions[record['variant']].image_path
        rgb=original_rgb(imagepath,frame['image_sha256'],keep.shape)
        rgb[forbidden]=0
        record['original_image_path']=str(imagepath)
        record['rgb_transform']='native crop with opposite-split blackout only; no undistortion, resizing, EXIF rotation or rendering'
        cache={}
        for variant,values in tiles.items():
            for (x,y),value in values.items():
                tile_id=plan['bridge']+'__'+frame['unit_id']+f'__x{x:04d}_y{y:04d}'
                paths={kind:root/VARIANTS[variant]/role/kind/(tile_id+('.txt' if kind=='labels' else '.png')) for kind in ('images','labels','masks')}
                if (x,y) not in cache:
                    crop=rgb[y:y+int(settings['height']),x:x+int(settings['width'])]
                    assert crop.shape[:2]==value['mask'].shape
                    assert not np.any(crop[forbidden[y:y+crop.shape[0],x:x+crop.shape[1]]])
                    write_crop(paths['images'],crop,(rgb_sources or {}).get(tile_id))
                    cache[(x,y)]=paths['images']
                else:
                    link(cache[(x,y)],paths['images'])
                dc._atomic_png(paths['masks'],value['mask'])
                rejected_rows=rows_for_rejected(value['rejected_mask'])
                dc._atomic_text(paths['labels'],''.join(line+'\n' for line in [*value['rows'],*rejected_rows]))
                row={k:v for k,v in value.items() if k not in ('mask','rows','rejected_mask')}
                row.update(rejected_label_pixels=int(value['rejected_mask'].sum()),rejected_polygons=len(rejected_rows))
                row.update(tile_id=tile_id,x=x,y=y,width=width,height=height,role=role,camera_id=cid,
                    files={k:p.relative_to(root).as_posix() for k,p in paths.items()},sha256={k:sha(p) for k,p in paths.items()})
                record['tiles'][variant].append(row)
                # Unknown/ignored label pixels remain 255, without altering RGB.
                assert np.all(value['mask'][~keep[y:y+value['mask'].shape[0],x:x+value['mask'].shape[1]]]==255)
    validate_unit(root,record,baseline=baseline)
    atomic_json(metadata,record)
    return record


def export_bridge(bridge_id,job,output,config,progress,camera_limit=None,camera_ids=None,execution=None,variant=EXPORTER_PARAM_EXPORT_BRIDGE_VARIANT):
    from .local_photos import prepare,reuse_geometry
    from .execution import run,Options
    from .parallel import initialize,process
    if variant not in VARIANTS:raise ValueError('Unknown export phase')
    if config.get('export_contract'):
        from .contract import CONTRACT
        if config['export_contract']!=CONTRACT or config['empty_c_policy']!='tile':
            raise ValueError('Incompatible A/B/C export contract')
    root=output/bridge_id;state=root/'_audit';phase=state/'phases'/variant
    state.mkdir(parents=True,exist_ok=True);phase.mkdir(parents=True,exist_ok=True)
    signature=digest(dict(inputs=inputs_signature(job),release=config,job=str(job.resolve())))
    frozen=state/'inputs.json'
    if frozen.exists():
        if read_json(frozen)['signature']!=signature:raise RuntimeError('Release inputs changed; use a new output directory')
    else:atomic_json(frozen,dict(signature=signature,inputs=inputs_signature(job),job=str(job.resolve()),release=config))
    if config.get('export_contract')=='export-v1.1':
        from .frozen_quality import activate as freeze_quality
        freeze_quality(job,read_json(frozen)['inputs'])
    project=saved_project(job)
    if config.get('image_policy')!=IMAGE_POLICY or config.get('split_rgb_policy')!=SPLIT_POLICY:
        raise RuntimeError('Use the current original-photo release configuration')
    prepare(job,state,config['local_image_roots'][bridge_id],config['calibrated_inputs'][bridge_id],
        lambda stage,**kw:progress(stage,bridge=bridge_id,variant=variant,**kw))
    workspace=read_json(job/'workspace.json')
    constructor=dataset_constructor(project,state,job,{'datasetVariant':'B','targets':'all','spatial':'audit'},workspace)
    previous=(ROOT/config['reuse_geometry_from']/bridge_id/'_audit') if config.get('reuse_geometry_from') else None
    reuse_geometry(job,state,previous,constructor.configuration.settings_sha256)
    bridge=constructor.configuration.bridges[0];base=constructor.configuration.variants['dataset']
    assert base.target_nominations=='all' and base.tile_fragment_policy=='ignore_255'
    selections_path=state/'selections.json';selection_seal=state/'selection-integrity.json'
    if config.get('export_contract'):
        # Read every saved physical group directly. Rankings and nominations may
        # omit tiny/poor projections and cannot define the unfiltered B baseline.
        selection=dict(schema_version='annotation_reprojection_dataset_selections_v1',
            settings_sha256=constructor.configuration.settings_sha256,
            bridges={bridge.bridge_id:{'selection_groups':{base.selection_group:{}}}})
        constructor._selections=selection;atomic_json(phase/'selections.json',selection)
    elif selection_seal.exists():
        seal=read_json(selection_seal)
        if seal!={'sha256':sha(selections_path),'inputs':inputs_signature(job)}:raise RuntimeError('Frozen target selection cache changed')
        selection=read_json(selections_path)
        if selection['settings_sha256']!=constructor.configuration.settings_sha256:raise RuntimeError('Target selection settings changed')
        constructor._selections=selection
    elif variant=='A':
        # Original-only export never needs target rankings. Do not delay Meta A
        # with the all-projection selection scan required for phase B.
        selection=dict(schema_version='annotation_reprojection_dataset_selections_v1',
            settings_sha256=constructor.configuration.settings_sha256,
            bridges={bridge.bridge_id:{'selection_groups':{base.selection_group:{}}}})
        constructor._selections=selection;atomic_json(phase/'selections.json',selection)
    else:
        selection=constructor._selection_document();atomic_json(selections_path,selection)
        atomic_json(selection_seal,{'sha256':sha(selections_path),'inputs':inputs_signature(job)})
    human,region_by_observation=constructor._human_by_camera(bridge)
    if config.get('export_contract') and config.get('export_contract')!='export-v1.1':
        from .contract import include_uncalibrated_originals
        human,region_by_observation=include_uncalibrated_originals(job,human,region_by_observation)
    context=constructor._context(bridge)
    selected=list(human) if variant=='A' else sorted(set(context['candidate_paths'])|set(human)) if config.get('export_contract') else constructor._selected_cameras(bridge,base)[0]
    if (state/'plan.json').exists():plan=read_json(state/'plan.json')
    else:
        progress('Freeze spatial ownership',bridge=bridge_id,variant=variant)
        plan,mesh,cameras,sources,roles=build_plan(bridge_id,job,state,bridge_id in config.get('reverse_bridges',[]),
            fraction=config.get('validation_length_fraction',EXPORTER_DEFAULT_VALIDATION_LENGTH_FRACTION),context_m=config.get('context_m',EXPORTER_DEFAULT_CONTEXT_M))
        del mesh,cameras,sources
    roles=np.load(plan['face_roles_path']) if plan.get('face_roles_path') else None
    if roles is not None and sha(plan['face_roles_path'])!=plan['face_roles_sha256']:raise RuntimeError('Frozen mesh-face ownership changed')
    framespath=state/'frames.json'
    if framespath.exists():frames=read_json(framespath)
    elif config.get('export_contract'):
        from .contract import exhaustive_frame_roles
        progress('Inventory every captured group before quality filtering',bridge=bridge_id,variant=variant)
        frames=exhaustive_frame_roles(job,plan,context,human,region_by_observation,
            constructor.configuration.settings.get('excluded_camera_ids',[]))
    else:frames=frame_roles(job,plan)
    if config.get('export_contract') and config.get('export_contract')!='export-v1.1':
        # Original labels do not require camera calibration. Retain these saved
        # originals in validation, without inventing a projection or mesh mask.
        existing={r['camera_id'] for r in frames}
        unregistered={r['camera_id']:r for r in plan['unregistered_annotations']}
        for cid in sorted(set(human)-existing):
            source=unregistered[cid]
            role=plan.get('whole_bridge_role','valid')
            frames.append(dict(camera_id=cid,role=role,unit_id=cid+'__'+role,
                image_sha256=source['image_sha256'],original_image_path=source['image_path'],
                image_width=source['image_width'],image_height=source['image_height'],uncalibrated=True))
    if config.get('export_contract')=='export-v1.1':
        frames=[r for r in frames if not r.get('uncalibrated')]
    atomic_json(framespath,frames)
    split_fingerprint={name:sha(state/name) for name in ('plan.json','frames.json')}
    split_file=state/'split-integrity.json'
    if split_file.exists() and read_json(split_file)!=split_fingerprint:raise RuntimeError('Frozen spatial assignment changed')
    atomic_json(split_file,split_fingerprint)
    selected_set=set(selected)
    rows=[r for r in frames if r['role']!='unused' and r['camera_id'] in selected_set]
    if camera_ids:rows=[r for r in rows if r['camera_id'] in camera_ids]
    if variant=='A':rows=[r for r in rows if human.get(r['camera_id'])]
    if variant=='C':
        if not (state/'phases/B/complete.json').exists() and not (camera_ids and (state/'phases/B/partial.json').exists()):
            raise RuntimeError('B must complete before C')
        rows=[r for r in rows if read_json(state/'phases/B/cameras'/(r['unit_id']+'.json'))['tiles']['B']]
    rows.sort(key=lambda r:(r['camera_id'] not in human,r['camera_id'],r['role']))
    all_camera_count=len(rows)
    if camera_ids:
        rows=[r for r in rows if r['camera_id'] in camera_ids]
        if {r['camera_id'] for r in rows}!=set(camera_ids):raise ValueError('Smoke camera is not selected for this phase')
    if selected_set-set(r['camera_id'] for r in frames):raise RuntimeError('Selected cameras absent from exhaustive inventory')
    atomic_json(state/'unregistered-originals.json',{'status':'excluded from spatial release',
        'reason':'No calibrated camera: spatial ownership cannot be established. Originals remain inventoried.','annotations':plan['unregistered_annotations']})
    write_dataset_yaml(root/VARIANTS[variant],constructor.configuration.settings['class_name'])
    seen={'train':np.zeros(len(roles),bool),'valid':np.zeros(len(roles),bool)} if roles is not None else {}
    counts=collections.Counter();records=[]
    def accepted(uid,result):
        record=read_json(phase/'cameras'/(uid+'.json'))
        if record['input_signature']!=signature or record['variant']!=variant:raise RuntimeError('Worker committed different inputs')
        if roles is not None:
            faces=np.load(phase/'guards'/(uid+'.faces.npz'))['faces']
            seen[record['role']][faces]=True
            if np.any(seen['train']&seen['valid']):raise RuntimeError('A visible mesh face survived in both splits')
        for key,values in record['tiles'].items():counts[key]+=len(values)
        records.append(record)
    def event(info):
        with (phase/'execution-events.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(info,updatedAt=time.time()))+'\n')
        progress('Export '+variant+' original-photo tiles',bridge=bridge_id,variant=variant,tiles=dict(counts),**info)
    selected_rows=rows[:camera_limit] if camera_limit is not None else rows
    run([(r['unit_id'],r) for r in selected_rows],initialize,process,
        (str(job),str(root),signature,config['empty_c_policy'],variant),execution or Options(workers=EXPORTER_DEFAULT_WORKERS),accepted,event)
    complete=not camera_ids and camera_limit is None
    summary=dict(status='complete' if complete else 'partial',bridge=bridge_id,variant=variant,processing_job=str(job.resolve()),
        input_signature=signature,cameras_completed=len(records),cameras_total=all_camera_count,tiles=dict(counts),
        split_tiles={key:dict(collections.Counter(rec['role'] for rec in records for _ in rec['tiles'][key])) for key in VARIANTS},
        group_counts=plan['group_counts'],projection_limit=None,shared_B_C_grid=True,empty_c_policy=config['empty_c_policy'],
        export_contract=config.get('export_contract'),
        shared_mesh_faces_across_splits=0,image_policy=IMAGE_POLICY,split_rgb_policy=SPLIT_POLICY,
        local_image_root=config['local_image_roots'][bridge_id],rejected_yolo_class=99,
        unregistered_original_annotations_excluded=len(plan['unregistered_annotations']),
        masks={'background':0,'foreground':1,'ignore':255},completedAt=time.time())
    if inputs_signature(job)!=read_json(frozen)['inputs']:raise RuntimeError('Source data changed during export')
    atomic_json(phase/('complete.json' if complete else 'partial.json'),summary)
    return summary


def _check_ownership(records):
    image_bridges=collections.defaultdict(set);group_roles=collections.defaultdict(set)
    for bridge,record in records:
        if any(record['tiles'].values()):image_bridges[record['image_sha256']].add(bridge)
        if bridge=='BR-04' and record['role']!='valid' or bridge=='BR-05' and record['role']!='test':
            raise RuntimeError('Whole-bridge split violated')
        for rows in record['tiles'].values():
            for row in rows:
                for group in row['groups']:group_roles[(bridge,group)].add(row['role'])
    if any(len(values)>1 for values in image_bridges.values()):raise RuntimeError('Same original photograph belongs to multiple bridges')
    if any(len(values)>1 for values in group_roles.values()):raise RuntimeError('Same physical damage group crosses splits')


def combine(output,progress,variant=None):
    """Publish Meta A before any B export, then Meta B, then Meta C."""
    if variant is None:
        # Historical test/helper entry: combine existing consolidated records.
        variants=list(VARIANTS);phase_path=Path('')
    else:
        variants=[variant];phase_path=Path('phases')/variant
    summaries={};records=[];index=[];counts=collections.Counter()
    for bridge in ('BR-01','BR-02','BR-03','BR-04','BR-05'):
        state=output/bridge/'_audit'/phase_path
        summary=read_json(state/'complete.json');summaries[bridge]=summary
        if summary['status']!='complete':raise RuntimeError('Bridge phase incomplete: '+bridge)
        paths=sorted((state/'cameras').glob('*.json'))
        progress('Validate Meta '+(variant or 'A/B/C')+' artifacts',bridge=bridge,variant=variant,completed=0,total=len(paths),integrity=integrity_statistics())
        checkpoint=time.monotonic()
        for j,path in enumerate(paths,1):
            record=read_json(path);validate_unit(output/bridge,record,read_pixels=False);records.append((bridge,record))
            if time.monotonic()-checkpoint>=EXPORTER_COMBINE_TIME_MONOTONIC_CHECKPOINT_THRESHOLD or j==len(paths):
                progress('Validate Meta '+(variant or 'A/B/C')+' artifacts',bridge=bridge,variant=variant,completed=j,total=len(paths),integrity=integrity_statistics())
                checkpoint=time.monotonic()
            for current in variants:
                for row in record['tiles'][current]:index.append(dict(bridge=bridge,variant=current,**row))
    _check_ownership(records)
    for current in variants:
        name=VARIANTS[current];source=yaml.safe_load((output/'BR-01'/name/'dataset.yaml').read_text())
        write_dataset_yaml(output/'Meta'/name,source['names'][0])
    for i,row in enumerate(index):
        name=VARIANTS[row['variant']]
        for kind,rel in row['files'].items():link(output/row['bridge']/rel,output/'Meta'/name/row['role']/kind/Path(rel).name)
        counts[row['variant']+'/'+row['role']]+=1
        if i%100==0:progress('Combine Meta '+(variant or 'A/B/C'),variant=variant,completed=i,total=len(index))
    manifest=dict(status='complete',bridges=summaries,counts=dict(counts),tiles=index,createdAt=time.time(),
        split_policy=SPLIT_POLICY,shared_photos='permitted within a bridge with complementary blackouts',physical_group_split_conflicts=0)
    target=output/'Meta'/VARIANTS[variant]/'manifest.json' if variant else output/'Meta/manifest.json'
    atomic_json(target,manifest)
    if variant=='C' and any(s.get('export_contract')=='export-v1.1' for s in summaries.values()):
        b_rows=read_json(output/'Meta'/VARIANTS['B']/'manifest.json')['tiles']
        b_index={r['tile_id']:r for r in b_rows}
        pairs=[]
        for c in index:
            b=b_index[c['tile_id']]
            if b['sha256']['images']!=c['sha256']['images']:
                raise RuntimeError('Paired experiment RGB mismatch')
            pairs.append(dict(tile_id=c['tile_id'],bridge=c['bridge'],role=c['role'],
                image_sha256=c['sha256']['images'],B_files=b['files'],C_files=c['files']))
        atomic_json(output/'Meta/paired-B-C.json',dict(export_name='Export v1.1',
            cohort='C-positive crop intersection',pairs=pairs,B_tiles=len(b_rows),C_tiles=len(index),
            B_only_tiles=len(b_rows)-len(index),
            usage='Resolve files relative to Meta. Use identical sample order and optimizer-update budget.',
            interpretation='Paired screening comparison on C-positive crops. Full B versus full C also changes image exposure.'))
    return dict(counts)


def consolidate(output,progress):
    """Join already verified phase records for the independent full-release audit."""
    for bridge in ('BR-01','BR-02','BR-03','BR-04','BR-05'):
        root=output/bridge;state=root/'_audit';combined={};summaries={}
        for variant in VARIANTS:
            phase=state/'phases'/variant;summaries[variant]=read_json(phase/'complete.json')
            for path in sorted((phase/'cameras').glob('*.json')):
                record=read_json(path);uid=record['unit_id']
                if uid not in combined:
                    combined[uid]={**record,'variant':'combined','tiles':{key:[] for key in VARIANTS}}
                combined[uid]['tiles'][variant]=record['tiles'][variant]
                if variant=='C' and record.get('c_crop_quality_policy'):
                    combined[uid]['c_crop_quality_policy']=record['c_crop_quality_policy']
                if variant=='B' and record.get('projection_geometry_policy'):
                    for key in ('projection_geometry_policy','projection_geometry_decisions','raw_capture_sha256','bc_geometry_policy'):
                        combined[uid][key]=record[key]
                if record.get('original_image_path'):combined[uid]['original_image_path']=record['original_image_path']
        checkpoint=time.monotonic()
        progress('Consolidate verified camera records',bridge=bridge,completed=0,total=len(combined))
        for j,(uid,record) in enumerate(combined.items(),1):
            validate_unit(root,record,read_pixels=False);atomic_json(state/'cameras'/(uid+'.json'),record)
            if time.monotonic()-checkpoint>=EXPORTER_CONSOLIDATE_TIME_MONOTONIC_CHECKPOINT_THRESHOLD or j==len(combined):
                progress('Consolidate verified camera records',bridge=bridge,completed=j,total=len(combined),integrity=integrity_statistics())
                checkpoint=time.monotonic()
        summary=dict(summaries['B'],variant='combined',cameras_completed=len(combined),cameras_total=len(combined),
            tiles={v:sum(len(r['tiles'][v]) for r in combined.values()) for v in VARIANTS},
            split_tiles={v:dict(collections.Counter(r['role'] for r in combined.values() for _ in r['tiles'][v])) for v in VARIANTS})
        atomic_json(state/'complete.json',summary)
    result=combine(output,progress)
    return result
