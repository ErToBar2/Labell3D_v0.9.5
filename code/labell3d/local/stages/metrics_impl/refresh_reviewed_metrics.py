"""Reaggregate reviewed identities from saved measurements; never rerender photographs."""
from pathlib import Path
import sys,collections,json,csv,time,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'local'))
from project import read_json,atomic_json,sha
from review_groups import identity_groups
from enrich_bridge_metrics import face_geometry,physical_stats,_valid_polygonal_coverage,load_configuration,_mesh_cache,load_cameras,load_polygon_labels,writecsv,numeric,distribution

def refresh(job):
 job=Path(job);identity=job/'review-identities.json'
 if not identity.exists() and not (job/'regrouped-identities.json').exists():return job/'metrics/complete/groups.json'
 overlay=read_json(identity) if identity.exists() else {'revision':0};base=read_json(job/'metrics/complete/groups.json');membership=identity_groups(job);old={g['group_id']:g for g in base};owner={rid:g['group_id'] for g in base for rid in g['members']};changed={gid:ids for gid,ids in membership.items() if set(ids)!=set(old.get(gid,{}).get('members',[]))};old_changed={owner[rid] for ids in changed.values() for rid in ids};dest=job/'metrics/reviewed';dest.mkdir(parents=True,exist_ok=True)
 signature={'identity_sha256':sha(identity) if identity.exists() else None,'regrouped_sha256':sha(job/'regrouped-identities.json') if (job/'regrouped-identities.json').exists() else None,'base_metrics_sha256':sha(job/'metrics/complete/complete.json'),'implementation_sha256':sha(__file__)}
 if (dest/'complete.json').exists() and read_json(dest/'complete.json').get('signature')==signature:return dest/'groups.json'
 configuration=load_configuration(job/'config/paths.yaml',job/'config/pipeline.yaml');mesh=_mesh_cache(configuration);cameras={c.camera_id:c for c in load_cameras(configuration.paths.camera_csv,configuration.paths.image_root)};labels={l.region_id:l for l in load_polygon_labels(configuration.paths.mapping_gt_root,{k.casefold():(c.width,c.height) for k,c in cameras.items()})};settings=configuration.pipeline['source_surface'];surface=job/'processing/runs/surface';raw={}
 for file in (surface/'checkpoints/implicit_surface_evidence').glob('*.json'):
  for row in read_json(file)['payload']['labels']:raw[row['label']['region_id']]=row
 native=read_json(job/'metrics/complete/native-original-support/inventory.json');groups=[]
 for gid,ids in membership.items():
  if gid not in changed:groups.append(old[gid]);continue
  fields={k:collections.defaultdict(list) for k in ['physical_surface','geometric_surface','native_original_surface']};source_cameras=set()
  for rid in ids:
   record=read_json(surface/'checkpoints/labell3d_clean_surface'/(rid+'.json'))['payload'];camera=cameras[record['source_camera_id']];source_cameras.add(camera.camera_id)
   for name,faces in [('physical_surface',record.get('accepted_face_ids',[])),('geometric_surface',raw[rid].get('geometry_association',{}).get('geometric_face_ids',[])),('native_original_surface',native[rid]['native_mesh_face_ids'])]:
    cover,_=face_geometry(record,labels[rid],camera,mesh,settings,faces)
    for face,poly in cover.items():fields[name][face].append(poly)
  stats={name:physical_stats({face:_valid_polygonal_coverage(polys) for face,polys in cover.items()},mesh) for name,cover in fields.items()};bounds=[r['bounds_world'] for r in stats.values() if r['bounds_world'] is not None];location=[np.min([b[0] for b in bounds],axis=0).tolist(),np.max([b[1] for b in bounds],axis=0).tolist()] if bounds else None
  groups.append({**old[owner[ids[0]]],'group_id':gid,**stats,'members':ids,'source_count':len(ids),'source_cameras':sorted(source_cameras),'location_bounds_world':location,'location_status':'located' if location else 'unlocated','identity_status':'surface_continuity_with_manual_overrides','grouping_rule':'Versioned surface-continuity identities and explicit manual overrides; source geometry unchanged'})
 print('Reviewed surface unions recomputed',flush=True)
 samples=collections.defaultdict(list);totals=collections.Counter();stage_keys=read_json(job/'metrics/complete/metric-catalog.json')['stage_metrics'];aliases={rid:gid for gid,ids in membership.items() for rid in ids};group_aliases={owner[rid]:gid for rid,gid in aliases.items()};observations=0
 if changed:
  with (job/'metrics/complete/observations.jsonl').open(encoding='utf-8') as f:
   for line in f:
    row=json.loads(line);targets={group_aliases[g] for g in row['group_ids'] if group_aliases[g] in changed}
    if not targets:continue
    observations+=1;stage=row['stage'];values=numeric(row['metrics'])
    for gid in targets:
     totals[(gid,stage)]+=1
     for key,value in values.items():
      if key.endswith('gsd_m_per_px') and value is not None and value<=0:value=None
      if value is not None:samples[(gid,stage,key)].append(value)
 with (job/'metrics/complete/group_distributions.csv').open(encoding='utf-8',newline='') as f:rows=[r for r in csv.DictReader(f) if r['group_id'] not in old_changed]
 for (gid,stage),total in totals.items():
  for metric in stage_keys[stage]:rows.append({'group_id':gid,'stage':stage,'metric':metric,**distribution(samples[(gid,stage,metric)],total)})
 atomic_json(dest/'groups.json',groups);writecsv(dest/'group_distributions.csv',rows);atomic_json(dest/'source-group-map.json',aliases)
 result={'schema':'labell3d.reviewed-group-metrics.v1','signature':signature,'identity_revision':overlay['revision'],'groups':len(groups),'changed_groups':list(changed),'observations_reaggregated':observations,'source_measurements':'../complete/observations.jsonl and sources/ remain authoritative; no resampling','source_group_map':'source-group-map.json','grouping_policy':'Human-confirmed merges overlay versioned surface-continuity groups. Each stored observation contributes once per reviewed group. Measurements from different photographs remain descriptive, not independent trials.','files_sha256':{f:sha(dest/f) for f in ['groups.json','group_distributions.csv','source-group-map.json']},'completedAt':time.time()};atomic_json(dest/'complete.json',result);print(json.dumps(result,indent=2),flush=True);return dest/'groups.json'
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bridge',required=True);args=p.parse_args();refresh(read_json(OUT/'jobs.json')[args.bridge]['job_folder'])
