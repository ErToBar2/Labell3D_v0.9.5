"""Complete, file-backed per-group metric distributions and export accounting.

Statistics describe source observations / captured projected components, not
independent samples or a union of physical surface areas. No image subsampling.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv,json,math
import numpy as np
from project import read_json,atomic_json,camera_rows,sha

# Module parameters. Explicit configuration overrides take precedence.
RUN_METRICS_DEFAULT_P25 = 0.25
RUN_METRICS_DEFAULT_P75 = 0.75



def numeric(document,prefix=''):
    result={}
    for key,value in document.items():
        name=prefix+key
        if isinstance(value,dict):result.update(numeric(value,name+'.'))
        elif value is None or isinstance(value,(int,float)) and not isinstance(value,bool):
            result[name]=float(value) if value is not None and math.isfinite(value) else None
    return result


def distribution(values,total):
    a=np.asarray(values,float)
    return {'n_valid':len(a),'n_missing':total-len(a),'mean':float(a.mean()) if len(a) else None,
            'std_population':float(a.std()) if len(a) else None,'min':float(a.min()) if len(a) else None,
            'p25':float(np.quantile(a,RUN_METRICS_DEFAULT_P25)) if len(a) else None,'median':float(np.median(a)) if len(a) else None,
            'p75':float(np.quantile(a,RUN_METRICS_DEFAULT_P75)) if len(a) else None,'max':float(a.max()) if len(a) else None}


def write_run_metrics(project,job,dataset,output_job=None):
    job=Path(job);dataset=Path(dataset) if dataset is not None else None;out=Path(output_job or job)/'metrics';out.mkdir(exist_ok=True)
    (out/'implementation.py').write_bytes(Path(__file__).read_bytes())
    surface=job/'processing/runs/surface';spatial=job/'processing/runs/spatial'
    grouping=read_json(surface/'labell3d_clean_surface_overlap_groups.json')
    aliases=grouping['aliases'];groups={k:{'group_id':k,'source_members':v,'source_cameras':set(),
        'projection_cameras':set(),'foreground_full_frames':set(),'foreground_tiles':set(),
        'located_sources':0,'accepted_surface_sources':0,'projection_components':0,
        'accepted_projection_components':0,'reasons':Counter()} for k,v in grouping['groups'].items()}
    bindings={Path(r['#name']).stem:r.get('labell3d_image_binding') for r in camera_rows(job/'inputs/cameras.csv')}
    samples=defaultdict(list);totals=Counter();stage_keys=defaultdict(set)
    def emit(stream,gid,stage,camera,metrics,status,checkpoint,**extra):
        values=numeric(metrics)
        # GSD zero is the engine's unavailable sentinel, not perfect resolution.
        for key,value in values.items():
            if key.endswith('gsd_m_per_px') and value is not None and value<=0:values[key]=None
        totals[(gid,stage)]+=1;stage_keys[stage].update(values)
        for key,value in values.items():
            if value is not None:samples[(gid,stage,key)].append(value)
        stream.write(json.dumps({'group_id':gid,'stage':stage,'camera_id':camera,
            'image_path':bindings.get(camera),'status':status,'checkpoint':str(checkpoint.relative_to(job)),
            'metrics':values,**extra},allow_nan=False)+'\n')
    with (out/'observations.jsonl').open('w',encoding='utf-8') as stream:
        for path in sorted((surface/'checkpoints/implicit_surface_evidence').glob('*.json')):
            data=read_json(path)['payload']
            for record in data['labels']:
                rid=record['label']['region_id'];gid=aliases.get(rid,rid);group=groups[gid]
                camera=record['source_camera_id'];group['source_cameras'].add(camera)
                group['located_sources']+=int(record.get('geometry_association',{}).get('status')=='located')
                clean=surface/'checkpoints/labell3d_clean_surface'/(rid+'.json')
                cleaned=read_json(clean)['payload'];group['accepted_surface_sources']+=int(bool(cleaned.get('accepted_face_ids')))
                group['reasons'].update(cleaned.get('filtered_reason_codes',[]))
                emit(stream,gid,'source_geometry',camera,record.get('source_metrics',{}),record['status'],path,source_id=rid)
        for path in sorted((spatial/'checkpoints/source_learnability').glob('*.json')):
            record=read_json(path)['payload'];rid=record['region_id'];gid=aliases.get(rid,rid)
            if gid in groups:emit(stream,gid,'source_quality',record['source_camera_id'],record.get('metrics',{}),record['source_status'],path,source_id=rid)
        for path in sorted((spatial/'checkpoints/candidate_learnability').glob('*.json')):
            record=read_json(path)['payload'];camera=record['camera_id']
            for candidate in record.get('candidates',[]):
                owners=candidate.get('semantic_owner_region_ids') or [candidate['region_id']]
                gids={aliases.get(r,r) for r in owners}&groups.keys()
                for component in candidate.get('components',[]):
                    decision=component.get('decision',{});status=decision.get('status','unmeasured')
                    metrics={k:decision.get(k,{}) for k in ['geometry_metrics','appearance_metrics']}
                    for gid in gids:
                        group=groups[gid];group['projection_cameras'].add(camera);group['projection_components']+=1
                        group['accepted_projection_components']+=int(status=='accepted');group['reasons'].update(decision.get('reason_codes',[]))
                        emit(stream,gid,'projection_all',camera,metrics,status,path,component_id=component.get('component_id'))
                        if status=='accepted':emit(stream,gid,'projection_accepted',camera,metrics,status,path,component_id=component.get('component_id'))
    for path in sorted((dataset/'FullFrame').glob('*/metadata/*.json')) if dataset is not None else []:
        data=read_json(path);camera=data['camera_id']
        # Only successfully vectorized, actually written labels establish
        # representation. Pre-vectorization decisions can still be rejected.
        for observation in data.get('vectorization',[]):
            rid=observation['instance_id'].split('::')[0];gid=aliases.get(rid,rid)
            if gid in groups:groups[gid]['foreground_full_frames'].add(camera)
        for tile in data.get('tile_rows',[]):
            for component in tile.get('vectorization',[]):
                gid=component['instance_id'].split('::')[0];gid=aliases.get(gid,gid)
                if gid in groups:groups[gid]['foreground_tiles'].add(tile['tile_id'])
    with (out/'group_metrics.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['group_id','stage','metric','n_valid','n_missing','mean','std_population','min','p25','median','p75','max']);writer.writeheader()
        for (gid,stage),total in sorted(totals.items()):
            for metric in sorted(stage_keys[stage]):writer.writerow({'group_id':gid,'stage':stage,'metric':metric,**distribution(samples[(gid,stage,metric)],total)})
    for group in groups.values():
        for key,value in list(group.items()):
            if isinstance(value,set):group[key]=sorted(value)
            elif isinstance(value,Counter):group[key]=dict(value)
        group['export_status']=('foreground_crops' if group['foreground_tiles'] else 'no_foreground_crops') if dataset is not None else 'not_exported'
    summary={'schema':'labell3d.group-metrics.v1','implementation_sha256':sha(Path(__file__)),'scope':'Every registered source and every retained projected component; no image sample',
        'grouping_rule':grouping['rule'],'groups':len(groups),
        'groups_with_foreground_crops':sum(bool(g['foreground_tiles']) for g in groups.values()),
        'groups_without_foreground_crops':sum(not g['foreground_tiles'] for g in groups.values()),
        'groups_without_geometric_source_location':sum(g['located_sources']==0 for g in groups.values()),
        'observations':dict(Counter({stage:sum(n for (g,s),n in totals.items() if s==stage) for stage in stage_keys})),
        'interpretation':'Unweighted component/source observation distributions. Repeated images are linked, not independent replicates. Source and projection stages are separated. Surface areas are view estimates, never summed as physical group union area. Unavailable measurements remain missing.',
        'export_performed':dataset is not None,
        'dataset_manifest':str((dataset/'manifests/dataset_manifest.json').relative_to(project.root)) if dataset is not None else None}
    atomic_json(out/'groups.json',list(groups.values()));atomic_json(out/'summary.json',summary)
    return summary
