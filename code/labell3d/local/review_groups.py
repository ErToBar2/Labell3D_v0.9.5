"""Read-only group display and camera index; separate, reversible review decisions."""
from pathlib import Path
import math, threading
from project import read_json, atomic_json, sha
from surfaces import surface_geometry, combined_geometry
from geometry_policy import require_capture_grouping
from archive_store import exists,open_file

# Sampling and execution defaults.
REVIEW_GROUPS_PARAM_MERGE_SAMPLING_SCHEDULE = (0, 1)


# Module parameters. Explicit configuration overrides take precedence.
REVIEW_GROUPS_DEFAULT_REVIEWED = True
REVIEW_GROUPS_MERGE_GROUPS_LEN_IDS_THRESHOLD = 2
REVIEW_GROUPS_DEFAULT_SMALLER = 0.95
REVIEW_GROUPS_DEFAULT_LARGER = 0.7
REVIEW_GROUPS_DEFAULT_SOURCECLASS = 1

_LOCK=threading.RLock()
_CACHE={}

def _finite_box(points):
 if not points:return None
 values=[[float(p[k]) for p in points] for k in range(len(points[0]))]
 if not all(math.isfinite(v) for axis in values for v in axis):return None
 return [[min(axis) for axis in values],[max(axis) for axis in values]]

def groups(job,reviewed=REVIEW_GROUPS_DEFAULT_REVIEWED):
 result=_groups(job,reviewed)
 if not reviewed:return result
 import copy
 from review_revision import snapshot,document
 index=snapshot(job)
 if not index['groups']:return result
 result=copy.deepcopy(result)
 for group in result['groups']:
  revision=document(job,group['id'],index)
  if not revision:continue
  group.update(vertices=revision['vertices'],surfaceAreaM2=revision['surfaceAreaM2'],geometryRevision=revision['id'])
  group['bounds']=_finite_box([revision['vertices'][i:i+3] for i in range(0,len(revision['vertices']),3)])
  group['individualMappings']=[{'id':group['id'],'vertices':revision['vertices'],'classId':group['classId']}]
  for source in group['sources']:
   if source['id'] in revision['sources']:source.update(points=revision['sources'][source['id']]['points'],cameraId=revision['sources'][source['id']]['camera'])
 return result

def _groups(job,reviewed=REVIEW_GROUPS_DEFAULT_REVIEWED):
 job=Path(job);root=job/'processing/runs/surface';path=root/'labell3d_clean_surface_overlap_groups.json'
 grouping=read_json(path) if path.exists() else {'groups':{}}
 import hashlib,json
 identity=job/'review-identities.json'
 fingerprint={'base':sha(path),'sources':sha(root/'checkpoints/labell3d_clean_surface.manifest.json'),
  'identities':sha(identity) if reviewed and identity.exists() else None,
  'regrouped':sha(job/'regrouped-identities.json') if reviewed and (job/'regrouped-identities.json').exists() else None,
  'result':sha(job/'result.json') if (job/'result.json').exists() else None,
  'modules':{name:sha(Path(__file__).with_name(name)) for name in ('review_groups.py','surfaces.py','surface_association.py')}}
 key=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
 cached=job/'review-display/groups'/(key+'.json')
 if cached.exists():return read_json(cached)
 manifest=read_json(root/'checkpoints/labell3d_clean_surface.manifest.json')
 records={Path(u['name']).stem:read_json(root/'checkpoints/labell3d_clean_surface'/u['name'])['payload'] for u in manifest['units']}
 members=grouping.get('groups') or {key:[key] for key in records}
 if reviewed:members=identity_groups(job,members)
 result=[]
 result_file=job/'result.json';metadata=read_json(result_file) if result_file.exists() else {}
 class_map=metadata.get('classMapping',{'0':metadata.get('sourceClass',REVIEW_GROUPS_DEFAULT_SOURCECLASS)})
 for gid,ids in members.items():
  vertices=[];sources=[];mappings=[]
  for rid in ids:
   record=records[rid];geometry=surface_geometry(job,rid)
   class_id=class_map.get(str(record['label'].get('class_id',0)),record['label'].get('class_id',0))
   sources.append({'id':rid,'cameraId':record['source_camera_id'],'points':record['label']['pixel_vertices'],'classId':class_id})
   mappings.append({'id':rid,'vertices':geometry['vertices'],'classId':class_id,'guard':record.get('source_guard')})
  combined=geometry if len(ids)==1 else combined_geometry(job,ids);vertices=combined['vertices']
  points=[vertices[i:i+3] for i in range(0,len(vertices),3)]
  result.append({'id':gid,'members':ids,'sources':sources,'vertices':vertices,'bounds':_finite_box(points),'located':bool(vertices),'classId':sources[0]['classId'] if sources else 1,'individualMappings':mappings,'surfaceAreaM2':combined.get('surfaceAreaM2')})
 out={'groups':result,'identity':grouping.get('rule','Saved identities')+'; human decisions are separate','geometry':'Exact clipped accepted source surfaces; groups without accepted mesh support remain navigable in images.'}
 atomic_json(cached,out);return out

def _merge(target,gid,camera,box,kind,region=None):
 if not box or box[1][0]<box[0][0] or box[1][1]<box[0][1]:return
 row=target.setdefault(gid,{}).setdefault(camera,{'cameraId':camera,'box':box,'original':False,'regionIds':[]})
 row['box']=[[min(row['box'][0][k],box[0][k]) for k in REVIEW_GROUPS_PARAM_MERGE_SAMPLING_SCHEDULE],[max(row['box'][1][k],box[1][k]) for k in REVIEW_GROUPS_PARAM_MERGE_SAMPLING_SCHEDULE]]
 row['original']|=kind=='original'
 if region and region not in row['regionIds']:row['regionIds'].append(region)

def view_index(job):
 job=Path(job);complete=job/'metrics/complete/complete.json';raw=job/'processing/runs/surface/checkpoints/candidate_store'
 signature={'result':sha(job/'result.json'),'metrics':sha(complete) if complete.exists() else None,'version':1}
 key=str(job.resolve())
 with _LOCK:
  if key in _CACHE and _CACHE[key][0]==signature:return _CACHE[key][1]
  file=job/'review-display/group-view-index.json'
  cached=read_json(file) if file.exists() else None
  if cached and cached.get('signature')==signature:index=cached['views']
  else:
   index={};display=groups(job,reviewed=False)['groups'];aliases={rid:g['id'] for g in display for rid in g['members']}
   for g in display:
    for s in g['sources']:_merge(index,g['id'],s['cameraId'],_finite_box(s['points']),'original')
   observations=job/'metrics/complete/observations.jsonl'
   if exists(complete) and exists(observations):
    with open_file(observations,encoding='utf-8') as handle:
     for line in handle:
      row=__import__('json').loads(line)
      if row.get('stage')!='all_captured_projections':continue
      geometry=row.get('metrics',{}).get('geometry',{})
      try:box=[[geometry['bbox_min_x'],geometry['bbox_min_y']],[geometry['bbox_max_x']+1,geometry['bbox_max_y']+1]]
      except KeyError:continue
      for gid in row.get('group_ids',[]):_merge(index,gid,row['camera_id'],box,'projected',row['region_id'])
   else:
    # Completed ordinary UI runs need not have the batch metrics extension.
    for f in sorted(raw.glob('*.json')):
     row=read_json(f)['payload']
     for candidate in row.get('candidates',[]):
      gid=aliases.get(candidate['region_id'])
      if not gid:continue
      for c in candidate.get('components',[]):
       mask=c.get('physical_mask_rle') or c.get('mask_rle');roi=(mask or {}).get('roi')
       if roi:_merge(index,gid,f.stem,[[roi[0],roi[1]],[roi[0]+roi[2],roi[1]+roi[3]]],'projected',candidate['region_id'])
   index={gid:sorted(rows.values(),key=lambda r:(not r['original'],-((r['box'][1][0]-r['box'][0][0])*(r['box'][1][1]-r['box'][0][1])),r['cameraId'])) for gid,rows in index.items()}
   atomic_json(file,{'signature':signature,'views':index})
  _CACHE.clear();_CACHE[key]=(signature,index);return index

def identity_groups(job,base=None):
 job=Path(job)
 if base is None:base=read_json(job/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json')['groups']
 result={gid:list(ids) for gid,ids in base.items()}
 regrouped=job/'regrouped-identities.json'
 if regrouped.exists():
  saved=read_json(regrouped)
  if saved['baseSHA256']!=sha(job/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json'):raise ValueError('Regrouped identities belong to different source geometry.')
  if {r for ids in result.values() for r in ids}!={r for ids in saved['groups'].values() for r in ids}:raise ValueError('Regrouping must preserve all source annotations.')
  result={gid:list(ids) for gid,ids in saved['groups'].items()}
 path=job/'review-identities.json'
 if not path.exists():
  require_capture_grouping(job,result)
  return result
 overlay=read_json(path)
 if overlay['baseSHA256']!=sha(job/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json'):raise ValueError('Reviewed identities belong to different source geometry.')
 for merge in overlay.get('merges',[]):
  members=set(merge['members']);affected=[g for g,ids in result.items() if members.intersection(ids)]
  if not affected:continue
  union=[rid for g in affected for rid in result[g]]
  gid=affected[0];result={g:(union if g==gid else ids) for g,ids in result.items() if g==gid or g not in affected}
 require_capture_grouping(job,result)
 return result

def group_views(job,gid):
 from review_revision import document
 from view_review import adjust_views
 revision=document(job,gid)
 if revision:return {'id':gid,'views':adjust_views(job,gid,revision['views']),'revision':revision['id']}
 index=view_index(job);membership=identity_groups(job)
 if gid not in membership:raise ValueError('Unknown damage group.')
 members=set(membership[gid]);base=read_json(Path(job)/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json')['groups'];merged={}
 for baseid,ids in base.items():
  if not members.intersection(ids):continue
  for view in index.get(baseid,[]):
   _merge(merged,gid,view['cameraId'],view['box'],'original' if view['original'] else 'projected')
   row=merged[gid][view['cameraId']]
   for rid in view['regionIds']:
    if rid not in row['regionIds']:row['regionIds'].append(rid)
 views=sorted(merged.get(gid,{}).values(),key=lambda r:(not r['original'],-((r['box'][1][0]-r['box'][0][0])*(r['box'][1][1]-r['box'][0][1])),r['cameraId']))
 return {'id':gid,'views':adjust_views(job,gid,views),'order':'Original views first, then decreasing visible bounding-box area; no model predictions used.'}

def merge_groups(state,job_id,ids,reviewer=''):
 import time
 job=state.processing_job(job_id);membership=identity_groups(job);ids=list(dict.fromkeys(ids))
 from review_revision import snapshot
 if set(ids).intersection(snapshot(job)['groups']):raise ValueError('Undo the selected groups\' geometry corrections before merging identities.')
 from view_review import snapshot as view_snapshot
 if set(ids).intersection(k.split('/',1)[1] for k in view_snapshot(job)['views']):raise ValueError('Undo camera-local 2D corrections for these groups before merging identities.')
 if len(ids)<REVIEW_GROUPS_MERGE_GROUPS_LEN_IDS_THRESHOLD or any(g not in membership for g in ids):raise ValueError('Select at least two existing damage groups.')
 basefile=job/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json';file=job/'review-identities.json'
 overlay=read_json(file) if file.exists() else {'schema':'labell3d.reviewed-identities.v1','baseSHA256':sha(basefile),'revision':0,'merges':[]}
 members=[rid for gid in membership if gid in ids for rid in membership[gid]]
 proposed={gid:values for gid,values in membership.items() if gid not in ids}
 proposed[ids[0]]=members
 require_capture_grouping(job,proposed)
 overlay['merges'].append({'groups':ids,'members':members,'reviewer':str(reviewer),'at':time.time(),'method':'human-confirmed-identity'})
 overlay['revision']+=1;overlay['requiresRegeneration']=['group metric aggregates','spatial split plan and leakage audit','dataset exports']
 atomic_json(file,overlay)
 reviews=state.project.data.setdefault('reviews',{});prefix=job.name+'/groups/'
 for gid in ids:reviews[prefix+gid]='unreviewed'
 state.project.save()
 atomic_json(job/'review-display/derived-products-stale.json',{'identityRevision':overlay['revision'],'reason':'Human identity merge; source projections and per-observation metrics remain valid.','requiresRegeneration':overlay['requiresRegeneration']})
 return {'groups':groups(job)['groups'],'revision':overlay['revision'],'active':next(g for g,v in identity_groups(job).items() if members[0] in v),'requiresRegeneration':overlay['requiresRegeneration']}

def undo_merge(state,job_id):
 job=state.processing_job(job_id);file=job/'review-identities.json'
 from review_revision import snapshot
 if snapshot(job)['groups']:raise ValueError('Undo geometry corrections before changing saved group membership.')
 if not file.exists():raise ValueError('No manual merge to undo.')
 overlay=read_json(file)
 if not overlay['merges']:raise ValueError('No manual merge to undo.')
 overlay['merges'].pop();overlay['revision']+=1;atomic_json(file,overlay)
 atomic_json(job/'review-display/derived-products-stale.json',{'identityRevision':overlay['revision'],'reason':'Manual group merge undone; regenerate derived identities.'})
 return {'groups':groups(job)['groups'],'revision':overlay['revision']}

def association_document(job,policy):
 import hashlib,json
 from surfaces import footprint_context
 from surface_association import associate,policy_config
 job=Path(job);rules=policy_config(policy.get('associationPolicy'))
 base=job/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json'
 overlay=read_json(job/'review-identities.json') if (job/'review-identities.json').exists() else {}
 constraints=overlay.get('cannotLink',[])
 signature=hashlib.sha256(json.dumps({'base':sha(base),'policy':rules,'constraints':constraints,'module':sha(Path(__file__).with_name('surface_association.py'))},sort_keys=True).encode()).hexdigest()
 file=job/'review-display/association-proposals'/(signature+'.json')
 if file.exists():data=read_json(file)
 else:
  fp=footprint_context(job,rules)
  data=associate(list(fp.records.values()),fp.labels,fp.cameras,fp.mesh,rules,cannot_link=constraints,footprints=fp)
  data['inputGeometry']='Saved accepted surfaces; this does not apply the new source guard to historical evidence.'
  atomic_json(file,data)
 return data

def continuity_suggestions(job,policy):
 data=association_document(job,policy);rules=data.get('policy',policy)
 membership=identity_groups(job);owner={rid:g for g,ids in membership.items() for rid in ids}
 sets=[]
 for members in data['groups'].values():
  ids=sorted({owner[r] for r in members})
  if len(ids)>1 and ids not in sets:sets.append(ids)
 weak=[]
 for row in data['relations']:
  a,b=owner[row['first_region_id']],owner[row['second_region_id']]
  if a!=b and row['status']=='review':weak.append({'groups':[a,b],'reasons':row['reason_codes']})
 return {'groups':sets,'reviewLinks':weak,'policy':rules,'basis':data['rule']+'; proposals on saved geometry only','relations':data['relations']}

def suggestions(job,policy):
 if policy.get('rule','continuity')=='continuity':return continuity_suggestions(job,policy)
 smaller=float(policy.get('smaller',REVIEW_GROUPS_DEFAULT_SMALLER));larger=float(policy.get('larger',REVIEW_GROUPS_DEFAULT_LARGER));rule=policy.get('rule','both')
 if not 0<=smaller<=1 or not 0<=larger<=1 or rule not in ('both','either'):raise ValueError('Invalid grouping thresholds.')
 data=read_json(Path(job)/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json');membership=identity_groups(job);owner={rid:g for g,ids in membership.items() for rid in ids};pairs={};details=[]
 for row in data.get('relations',[]):
  a=row['first_region_id'];b=row['second_region_id'];passed=(row['smaller_coverage']>=smaller,row['larger_coverage']>=larger)
  if (all(passed) if rule=='both' else any(passed)) and row['overlap_area_m2']>0:pairs[frozenset((a,b))]=True
  if owner[a]!=owner[b]:details.append({'first':owner[a],'second':owner[b],**row})
 clusters=[[g] for g in membership]
 changed=True
 while changed:
  changed=False
  for i in range(len(clusters)):
   for j in range(i+1,len(clusters)):
    if all(pairs.get(frozenset((a,b)),False) for g in clusters[i] for h in clusters[j] for a in membership[g] for b in membership[h]):
     clusters[i]+=clusters.pop(j);changed=True;break
   if changed:break
 return {'groups':[c for c in clusters if len(c)>1],'policy':{'smaller':smaller,'larger':larger,'rule':rule},'basis':'Saved exact surface overlap; complete-link; proposals only','relations':details}

def review_group(state,job_id,gid,decision):
 if decision not in ('unreviewed','accepted','rejected'):raise ValueError('Choose unreviewed, accepted or rejected.')
 job=state.processing_job(job_id);views=group_views(job,gid)['views'];prefix=job.name+'/'
 reviews=state.project.data.setdefault('reviews',{});key=prefix+'groups/'+gid
 decision='unreviewed' if reviews.get(key)==decision and decision!='unreviewed' else decision
 reviews[key]=decision
 for view in views:
  key=prefix+view['cameraId']+'/group/'+gid
  reviews.pop(key,None)
 atomic_json(job/'review-decisions.json',{'reviews':reviews})
 state.project.save();return {'reviews':reviews,'decision':decision,'group':gid}

def valid_review(key,value):
 return value in ('unreviewed','accepted','needs-correction','rejected')


def recompute_groups(job,policy=None):
 """Publish a reversible physical-identity revision without changing source geometry."""
 import time
 job=Path(job);before=identity_groups(job);data=association_document(job,policy or {})
 require_capture_grouping(job,data['groups'])
 file=job/'regrouped-identities.json'
 if file.exists():atomic_json(job/'identity-history'/('regrouped-'+str(time.time_ns())+'.json'),read_json(file))
 revision={'schema':'labell3d.regrouped-identities.v1','baseSHA256':sha(job/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json'),
  'createdAt':time.time(),'groups':data['groups'],'aliases':data['aliases'],'rule':data['rule'],
  'policy':data.get('policy'), 'relations':data['relations'],'leakageFamilies':data.get('leakage_families',data.get('leakageFamilies')),
  'geometryScope':'Saved accepted source surfaces. Historical source guard is not re-rendered.',
  'manualMerges':'Applied afterwards from review-identities.json; retained separately.'}
 atomic_json(file,revision);after=identity_groups(job);owner={r:g for g,ids in after.items() for r in ids}
 crosswalk=[{'previousOrdinal':i,'previousId':g,'currentIds':sorted({owner[r] for r in ids})} for i,(g,ids) in enumerate(before.items(),1)]
 atomic_json(job/'review-display/group-crosswalk.json',{'before':len(before),'after':len(after),'rows':crosswalk})
 stale={'reason':'Physical identities recomputed; source projection evidence remains immutable.','identitySHA256':sha(file),
  'requiresRegeneration':['group metric aggregates','spatial split plan and leakage audit','dataset exports']}
 atomic_json(job/'review-display/derived-products-stale.json',stale);atomic_json(job/'split/STALE.json',stale)
 return {'before':len(before),'after':len(after),'crosswalk':crosswalk}
