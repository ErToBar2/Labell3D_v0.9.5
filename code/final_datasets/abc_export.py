"""Connected or standalone clean A/B/C exporter with calibrated physical borders."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import csv,json,os,time
import psutil,yaml
from . import ROOT,APP,VARIANTS,ROLES,pipeline_implementation
from .abc_prepare import prepare,resolve_jobs
from .abc_worker import initialize,process,CONTRACT,enabled_variants
from .abc_validation import validate_camera
from .clean_export import CSV_FIELDS,csv_rows
from .c_ignore import POLICY as IGNORE_POLICY
from .clean_labels import POLICY as VECTOR_POLICY
from .damage_split import POLICY as SPLIT_POLICY
from .projection_inputs import inputs_signature
from .execution import Options,run as execute,ExportStopped
from .numeric_names import rename_release,workbook,camera_paths
from project import read_json,atomic_json,sha

# Sampling and execution defaults.
ABC_EXPORT_PARAM_EXPORT_FROM_PROJECTION_JOBS_DEFAULTS = 7200.0


# Module parameters. Explicit configuration overrides take precedence.
ABC_EXPORT_DEFAULT_WORKERS = 8
ABC_EXPORT_DEFAULT_HTML_VIEWER = False
ABC_EXPORT_DEFAULT_TRAIN_FRACTION = 0.8
ABC_EXPORT_DEFAULT_MAX_WORKERS = 12
ABC_EXPORT_RUN_ABS_PSUTIL_PROCESS_PREVIOUS_PID_CREATE_TIME_PREVIOUS_CREATEDAT_THRESHOLD = 2
ABC_EXPORT_DEFAULT_NAME_SEED = 20261024


_PLANS={}


def _verify(task):
    output,path=map(Path,task);record=read_json(path)
    bridge=path.parents[3].name
    if bridge not in _PLANS:_PLANS[bridge]=read_json(output/'_audit'/bridge/'plan.json')
    validate_camera(output,record,plan=_PLANS[bridge])
    return record


def dataset_yaml(output,variant,config):
    root=Path(output)/'Meta'/VARIANTS[variant];root.mkdir(parents=True,exist_ok=True)
    owner=config.get('shared_validation_dataset','C') if variant in config.get('suppress_validation',[]) else variant
    shared=owner!=variant
    prefix='../'+VARIANTS[owner]+'/' if shared else ''
    value=dict(path=str(root.resolve()),train='train/images',val=prefix+'valid/images',test='test/images',
               names={0:config.get('class_name','Delamination'),255:'ignored'},trainable_class_ids=[0],ignore_index=255,ignored_label_id=255,
               val_masks=prefix+'valid/masks',validation_dataset=owner)
    splits=config.get('published_splits',['train','valid','test'])
    if 'train' not in splits:value.pop('train')
    if 'valid' not in splits:
        for key in ('val','val_masks','validation_dataset'):value.pop(key)
    if 'test' not in splits:value.pop('test')
    (root/'dataset.yaml').write_text(yaml.safe_dump(value,sort_keys=False),encoding='utf-8')


def verify_release(output,config,progress,workers=ABC_EXPORT_DEFAULT_WORKERS):
    output=Path(output);variants=config['enabled_variants'];index={v:[] for v in variants};counts={v:Counter() for v in variants}
    bridge_counts={b:{v:Counter() for v in variants} for b in config['jobs']}
    paths=camera_paths(output,config['jobs']);expected=set();signatures={}
    for bridge in config['jobs']:
        state=output/'_audit'/bridge;frozen=read_json(state/'inputs.json')
        if frozen['release']!=config:raise RuntimeError('Release configuration differs from frozen camera inputs')
        if frozen['inputs']!=inputs_signature(Path(frozen['job'])):raise RuntimeError('Projection source changed during export')
        if read_json(state/'split-integrity.json')!={name:sha(state/name) for name in ('plan.json','frames.json')}:
            raise RuntimeError('Frozen border/frame inventory changed')
        wanted={r['unit_id'] for r in read_json(state/'frames.json') if r['role']!='unused' and not r.get('uncalibrated')}
        actual={p.stem for p in (state/'phases/ABC/cameras').glob('*.json')}
        if actual!=wanted:raise RuntimeError('Missing/extra camera commit for '+bridge)
        signatures[bridge]=frozen['signature']
        plan=read_json(state/'plan.json');families={}
        if not plan.get('whole_bridge_role'):
            if config.get('fixed_borders'):
                from .fixed_borders import verify_plan
                verify_plan(plan,config['fixed_borders'])
            thresholds=read_json(state/'border-activation.json')['thresholds']
            if any(g['role']!=('valid' if plan['target_fraction']>=thresholds[gid] else 'train') for gid,g in plan['groups'].items()):
                raise RuntimeError('Group ownership differs from native-source border protection')
        for g in plan['groups'].values():families.setdefault(g['split_family'],set()).add(g['role'])
        if any(len(roles)>1 for roles in families.values()):raise RuntimeError('Physical leakage family crosses splits')
    tasks=[(str(output),str(path)) for path in paths]
    csv_buffers={v:[] for v in variants};excluded_background_count=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(path,rec) in enumerate(zip(paths,pool.map(_verify,tasks,chunksize=1))):
            bridge=path.parents[3].name
            if rec['input_signature']!=signatures[bridge]:raise RuntimeError('Camera split signature mismatch')
            if rec.get('include_ignore_only_test',False)!=config.get('include_ignore_only_test',False):
                raise RuntimeError('Ignore-only policy differs from the frozen release')
            for policy in ('full_test_grid','ignore_manual_review_status'):
                if rec.get(policy,False)!=config.get(policy,False):raise RuntimeError('Camera export policy differs: '+policy)
            if rec.get('test_tile_content','all')!=config.get('test_tile_content','all'):
                raise RuntimeError('Camera test tile content policy differs from the frozen release')
            excluded_background_count+=len(rec.get('excluded_background_tiles',[]))
            allowed=enabled_variants(config,rec['role'])
            for variant,rows in rec['tiles'].items():
                if rows and variant not in allowed:raise RuntimeError('Suppressed validation was physically exported')
                for row in rows:
                    if not row.get('numeric_id') or any(Path(rel).stem!=row['numeric_id'] for rel in row['files'].values()):
                        raise RuntimeError('Inconsistent numerical tile names')
                    for relative in row['files'].values():
                        if relative in expected:raise RuntimeError('Duplicate artifact path')
                        expected.add(relative)
                    index[variant].append(dict(bridge=bridge,variant=variant,**{k:row[k] for k in
                        ('tile_id','numeric_id','role','files','sha256','groups','foreground_pixels','polygons','vertices')},
                        **{k:row[k] for k in ('camera_id','x','y','width','height') if k in row},
                        ignored_pixels=row.get('ignored_pixels',0),ignored_polygons=row.get('ignored_polygons',0),
                        ignore_only=row.get('ignore_only',False),background_only=row.get('background_only',False)))
                    counts[variant][rec['role']]+=1
                    bridge_counts[bridge][variant][rec['role']]+=1
                csv_buffers[variant].extend(dict(item,numeric_id=row['numeric_id']) for item,row in zip(csv_rows(rec,bridge,variant),rows))
            if i%200==0:progress('Verify ABC artifacts, ownership, names and inventory',completed=i,total=len(paths))
    actual={p.relative_to(output).as_posix() for variant in variants for role in ROLES for kind in ('images','labels','masks')
            for p in (output/'Meta'/VARIANTS[variant]/role/kind).glob('*') if p.is_file()}
    if actual!=expected:raise RuntimeError('Missing or orphan ABC artifacts')
    for variant in variants:
        root=output/'Meta'/VARIANTS[variant];dataset_yaml(output,variant,config)
        with (root/'image_index.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=CSV_FIELDS+['numeric_id']);writer.writeheader()
            writer.writerows(sorted(csv_buffers[variant],key=lambda r:int(r['numeric_id'])))
    order=sorted(variants,key=lambda v:v!=config.get('shared_validation_dataset','C'))
    for variant in order:
        root=output/'Meta'/VARIANTS[variant];shared=None;effective=dict(counts[variant])
        if variant in config.get('suppress_validation',[]):
            owner=config['shared_validation_dataset'];source=output/'Meta'/VARIANTS[owner]
            effective['valid']=counts[owner]['valid']
            shared=dict(dataset=owner,images='../'+VARIANTS[owner]+'/valid/images',
                        manifest='../'+VARIANTS[owner]+'/manifest.json',manifest_sha256=sha(source/'manifest.json'))
        atomic_json(root/'manifest.json',dict(status='complete',export_contract=CONTRACT,tiles=index[variant],
            counts=dict(counts[variant]),effective_counts=effective,shared_validation=shared,
            class_ids=[0,255],trainable_class_ids=[0],mask_values=[0,1,255] if variant=='C' else [0,1],
            validation_mask_values=[0,1,255],ignore_annotation_policy=IGNORE_POLICY,vector_policy=VECTOR_POLICY,
            split_rgb_policy=SPLIT_POLICY,image_index='image_index.csv',image_index_sha256=sha(root/'image_index.csv')))
    rgb_by_tile={}
    for rows in index.values():
        for row in rows:
            previous=rgb_by_tile.setdefault(row['tile_id'],row['sha256']['images'])
            if previous!=row['sha256']['images']:raise RuntimeError('RGB differs across datasets for the same tile')
    mapping=read_json(output/'tile_name_mapping.json')['rows'];ids={r['original_tile_name']:r['numeric_id'] for r in mapping}
    if len(ids)!=len(mapping) or len(set(ids.values()))!=len(mapping):raise RuntimeError('Non-unique global tile mapping')
    if set(ids)!={r['tile_id'] for values in index.values() for r in values}:raise RuntimeError('Mapping inventory differs from release')
    for rows in index.values():
        if any(ids[r['tile_id']]!=r['numeric_id'] for r in rows):raise RuntimeError('Cross-dataset numeric mapping mismatch')
    workbook_path=output/'tile_name_mapping.xlsx'
    if not workbook_path.exists():raise RuntimeError('Missing XLSX mapping')
    ignore_only_count=sum(row.get('ignore_only',False) for rows in index.values() for row in rows)
    background_count=sum(row.get('background_only',False) for rows in index.values() for row in rows)
    summary=dict(status='verified',counts={v:dict(c) for v,c in counts.items()},
        tiles={v:sum(c.values()) for v,c in counts.items()},shared_validation=config.get('suppress_validation',[]),
        mapping_unique_tiles=len(mapping),mapping_sha256=sha(output/'tile_name_mapping.json'),xlsx_sha256=sha(workbook_path),
        no_empty_or_ignore_only_crops=ignore_only_count==0 and background_count==0,no_empty_crops=background_count==0,
        ignore_only_test_tiles=ignore_only_count,include_ignore_only_test=config.get('include_ignore_only_test',False),
        background_only_test_tiles=background_count,full_test_grid=config.get('full_test_grid',False),
        test_tile_content=config.get('test_tile_content','all'),excluded_background_test_tiles=excluded_background_count,
        evaluated_test_tiles=sum(c.get('test',0) for c in counts.values())+excluded_background_count,
        camera_commits=len(paths),counts_by_bridge={b:{v:dict(c) for v,c in counts.items()} for b,counts in bridge_counts.items()},
        ignore_manual_review_status=config.get('ignore_manual_review_status',False),
        no_cross_class_overlap=True,no_redundant_contained_polygons=True,
        physical_family_split_integrity=True,all_masks_match_labels=True,completedAt=time.time())
    atomic_json(output/'_audit/complete.json',summary)
    return summary


def run(config,args):
    config=dict(config)
    for policy in ('include_ignore_only_test','full_test_grid','ignore_manual_review_status'):
        if not isinstance(config.get(policy,False),bool):raise ValueError(policy+' must be true or false')
    if config.get('test_tile_content','all') not in ('all','annotated'):
        raise ValueError('test_tile_content must be all or annotated')
    if config.get('test_tile_content')=='annotated' and not config.get('full_test_grid'):
        raise ValueError('Annotated-only exhaustive test filtering requires full_test_grid')
    if config.get('fixed_borders'):
        from .fixed_borders import normalize_reference
        config['fixed_borders']=normalize_reference(config['fixed_borders'])
    for arg,key in [('output','output'),('projection_manifest','projection_manifest'),('train_fraction','train_fraction'),('html_viewer','html_viewer')]:
        value=getattr(args,arg,None)
        if value is not None:config[key]=str(Path(value).resolve()) if arg in ('output','projection_manifest') else value
    config['jobs']=resolve_jobs(config)
    if config.get('full_test_grid'):
        if (config['enabled_variants']!=['C'] or any(config.get('bridge_roles',{}).get(b)!='test' for b in config['jobs'])
                or config.get('reuse_from') or config.get('split_filter','all') not in ('all','test')
                or config.get('review_status','all')!='all'):
            raise ValueError('full_test_grid requires C only, all cameras/tiles and whole-bridge test roles')
        config['include_ignore_only_test']=True
        config['published_splits']=['test']
    output=Path(config['output']).resolve();output.mkdir(parents=True,exist_ok=True);config['output']=str(output)
    variants=config['enabled_variants'];suppressed=set(config.get('suppress_validation',[]));owner=config.get('shared_validation_dataset','C')
    if not set(variants)<=set(VARIANTS) or not variants:raise ValueError('Invalid export variants')
    if not suppressed<=set(variants) or owner in suppressed or (suppressed and owner not in variants):raise ValueError('Invalid shared validation configuration')
    if config.get('pipeline_implementation') and pipeline_implementation()!=config['pipeline_implementation']:raise RuntimeError('Projection runtime changed')
    for relative,expected in config.get('export_implementation',{}).items():
        file=Path(__file__).parent/relative if Path(relative).name==relative else ROOT/relative
        if sha(file)!=expected:raise RuntimeError('Exporter code changed: '+relative)
    lock=output/'controller.lock'
    if lock.exists():
        previous=read_json(lock)
        if psutil.pid_exists(previous['pid']) and abs(psutil.Process(previous['pid']).create_time()-previous['createdAt'])<ABC_EXPORT_RUN_ABS_PSUTIL_PROCESS_PREVIOUS_PID_CREATE_TIME_PREVIOUS_CREATEDAT_THRESHOLD:
            raise RuntimeError('An ABC export controller is already running')
        lock.unlink()
    with os.fdopen(os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL),'w',encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(),createdAt=psutil.Process().create_time()),stream)
    def progress(stage,status='running',**details):
        atomic_json(output/'progress.json',dict(stage=stage,status=status,pid=os.getpid(),updatedAt=time.time(),**details))
        print(stage,details,flush=True)
    try:
        prepare(config,progress,config['jobs'])
        atomic_json(output/'release.json',config)
        if getattr(args,'prepare_only',False):progress('ABC export inputs prepared','prepared');return
        for bridge in config['jobs']:
            if getattr(args,'bridge',None) and args.bridge!=bridge:continue
            state=output/'_audit'/bridge;phase=state/'phases/ABC'
            if (phase/'complete.json').exists():continue
            frozen=read_json(state/'inputs.json')
            frames=[r for r in read_json(state/'frames.json') if r['role']!='unused' and not r.get('uncalibrated')]
            cameras=getattr(args,'camera',None);limit=getattr(args,'camera_limit',None)
            if cameras:frames=[r for r in frames if r['camera_id'] in cameras]
            if limit:frames=frames[:limit]
            counts={v:Counter() for v in variants}
            def accepted(uid,result):
                rec=read_json(phase/'cameras'/(uid+'.json'))
                for v,rows in rec['tiles'].items():counts[v][rec['role']]+=len(rows)
            options=Options(workers=args.workers,maximum=args.max_workers,adaptive=args.adaptive,
                timeout=args.camera_timeout_seconds,stop_file=str(output/'STOP_REQUEST'))
            execute([(r['unit_id'],r) for r in frames],initialize,process,(frozen['job'],str(state),frozen['signature']),options,
                accepted,lambda info:progress('Export clean ABC from native photographs',bridge=bridge,**info))
            summary=dict(status='partial' if cameras or limit else 'complete',bridge=bridge,cameras=len(frames),
                         tiles={v:sum(c.values()) for v,c in counts.items()},counts={v:dict(c) for v,c in counts.items()})
            atomic_json(phase/('partial.json' if summary['status']=='partial' else 'complete.json'),summary)
            if summary['status']=='partial':progress('Limited camera export complete','partial',bridge=bridge);return
        if getattr(args,'bridge',None):progress('Requested bridge export complete','partial');return
        progress('Assign and apply shared randomized numeric tile names')
        mapping=rename_release(output,config['jobs'],config.get('name_seed',ABC_EXPORT_DEFAULT_NAME_SEED))
        progress('Write XLSX tile name mapping',unique_tiles=len(mapping));workbook(output)
        result=verify_release(output,config,progress,workers=args.workers)
        if config.get('html_viewer',ABC_EXPORT_DEFAULT_HTML_VIEWER):
            from .viewer import create_viewer
            create_viewer(output)
        progress('Clean ABC export, mapping and full release verification complete','complete',**{k:v for k,v in result.items() if k!='status'})
        return result
    except ExportStopped:progress('ABC export stopped after active camera commits','stopped')
    except Exception as error:progress(str(error),'failed');raise
    finally:lock.unlink(missing_ok=True)


def default_config(jobs,output,**overrides):
    """Public settings for a new release; inputs are finalized projection jobs."""
    config=dict(schema='labell3d.clean-abc.v1',export_mode='clean-abc',export_contract=CONTRACT,
        output=str(Path(output).resolve()),jobs=jobs,enabled_variants=['A','B','C'],train_fraction=ABC_EXPORT_DEFAULT_TRAIN_FRACTION,
        context_m=2.,bridge_roles={},border_reference_dataset='C',
        suppress_validation=['A','B'],shared_validation_dataset='C',name_seed=20261024,html_viewer=True,
        pipeline_runtime=str(APP),pipeline_implementation=pipeline_implementation(),
        include_ignore_only_test=False,full_test_grid=False,ignore_manual_review_status=False,fixed_borders=None)
    config.update(overrides)
    config['export_implementation']={p.name:sha(p)
        for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.mjs')}
    return config


def export_from_projection_jobs(jobs,output,config=None,**options):
    """Connected-pipeline API: call after metrics, masks and quality are finalized."""
    settings=default_config(jobs,output,**(config or {}))
    settings.update(jobs=jobs,output=str(output))
    defaults=dict(workers=ABC_EXPORT_DEFAULT_WORKERS,max_workers=ABC_EXPORT_DEFAULT_MAX_WORKERS,adaptive=True,camera_timeout_seconds=ABC_EXPORT_PARAM_EXPORT_FROM_PROJECTION_JOBS_DEFAULTS,
                  bridge=None,camera=None,camera_limit=None,prepare_only=False)
    return run(settings,SimpleNamespace(**dict(defaults,**options)))
