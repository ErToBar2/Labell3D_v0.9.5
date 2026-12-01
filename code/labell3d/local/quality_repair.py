"""Reversible quality-only revisions. Never edit scientific checkpoints or masks.

A well resolved, verified observation may survive ONE weak appearance channel.
Missing evidence, geometric failures, exposure and correspondence stay excluded.
The revision is consumed by both the reviewer and the real dataset constructor.
"""
from pathlib import Path
from collections import Counter
import copy,hashlib,json,math,threading,time
import yaml
from project import read_json,atomic_json,sha,within

# Module parameters. Explicit configuration overrides take precedence.
QUALITY_REPAIR_DEFAULT_REQUIRE_COMPLETED = True


ISOLATED_APPEARANCE_FAILURE_COUNT = 1

POLICY='foreground-evidence-v1'
SOFT={'damage_detail_not_retained','damage_specific_contrast_not_retained','damage_chromatic_evidence_not_retained'}
_LOCK=threading.RLock()

def repair_payload(payload,settings):
 result=copy.deepcopy(payload);promoted=0
 target=settings['target'];appearance=settings['appearance']
 for candidate in result.get('candidates',[]):
  if candidate.get('surface_ownership')=='unresolved':continue
  for component in candidate.get('components',[]):
   prior=component.get('decision',{});reasons=set(prior.get('reason_codes',[]))
   if prior.get('status')!='reject_p3_learnability' or len(reasons)!=ISOLATED_APPEARANCE_FAILURE_COUNT or not reasons<=SOFT:continue
   geometry=prior.get('geometry_metrics',{});measured=prior.get('appearance_metrics',{});corr=component.get('spatial_correspondence',{})
   if corr.get('status')!='verified':continue
   # Main-band resolution relative to this same damage's reference avoids
   # confusing a naturally small defect with a distant background projection.
   limits={'logical_visible_pixels':target['minimum_logical_pixels'],
           'transverse_width_p20_px':target['main_minimum_transverse_width_px'],
           'source_relative_transverse_width':target['main_minimum_source_relative_width'],
           'occupied_feature_cells':target['minimum_occupied_feature_cells'],
           'salient_feature_cells':target['minimum_salient_feature_cells'],
           'usable_salient_feature_cells':target['minimum_salient_feature_cells'],
           'damage_specific_contrast':settings['source']['absolute_salient_contrast'],
           'luminance_range':appearance['minimum_absolute_luminance_range'],
           'sharpness':appearance['minimum_absolute_sharpness']}
   def at_least(values,key,bound):
    value=values.get(key)
    return isinstance(value,(int,float)) and math.isfinite(value) and value>=bound
   if not all(at_least(geometry,k,v) for k,v in limits.items()):continue
   if not at_least(corr.get('metrics',{}),'sample_count',appearance['minimum_correspondence_samples']):continue
   upper={'salient_highlight_fraction':appearance['maximum_salient_highlight_fraction'],
          'salient_dark_fraction':appearance['maximum_salient_dark_fraction'],
          'clipped_fraction':target['maximum_automatic_clipped_fraction']}
   if not all(at_least(geometry,k,0) and geometry[k]<=v for k,v in upper.items()):continue
   # Do not trust a reason list alone: require the other detail channel to
   # pass from its actual retained measurement, and never bypass a mismatch.
   gates={'damage_detail_not_retained':('damage_specific_gradient_retention',target['minimum_damage_gradient_retention']),
          'damage_specific_contrast_not_retained':('damage_specific_contrast_retention',target['minimum_damage_contrast_retention'])}
   if any(reason not in reasons and not at_least(measured,key,bound) for reason,(key,bound) in gates.items()):continue
   metrics=corr.get('metrics',{})
   if not (at_least(metrics,'gradient_orientation_agreement',appearance['minimum_gradient_orientation_agreement']) or at_least(metrics,'affine_luminance_correlation',appearance['minimum_correlation_for_orientation_bypass'])):continue
   component['decision']={**prior,'status':'accepted','quality_tier':'main',
     'reason_codes':['verified_foreground_with_isolated_appearance_change'],
     'advisory_reason_codes':sorted(set(prior.get('advisory_reason_codes',[]))|reasons),
     'quality_revision':{'policy':POLICY,'previous_status':prior['status'],'previous_reason_codes':prior['reason_codes']}}
   promoted+=1
 return result,promoted

def evidence(job):
 names=['config/quality.yaml','processing/runs/spatial/checkpoints/candidate_learnability.manifest.json','processing/runs/spatial/checkpoints/source_learnability.manifest.json']
 return {name:sha(job/name) for name in names}

def active_revision(job):
 job=Path(job);file=job/'review-quality.json'
 if not file.exists():return None
 value=read_json(file)
 if value.get('policy')=='saved':return None
 if value.get('policy')!=POLICY or value.get('evidence')!=evidence(job):raise ValueError('Quality revision does not match the saved evidence. Restore saved quality or repair again.')
 return value

def revised_paths(job,paths):
 revision=active_revision(job)
 if not revision:return paths
 result=dict(paths)
 for camera,row in revision['cameras'].items():
  path=Path(job)/row['path']
  if not within(path,Path(job)/'review-quality/revisions') or sha(path)!=row['sha256']:raise ValueError('Quality revision integrity check failed.')
  result[camera]=path
 return result

def revised_payload(job,camera,payload):
 revision=active_revision(job)
 if not revision:return payload
 row=revision['cameras'].get(camera)
 if row:
  path=Path(job)/row['path']
  if not within(path,Path(job)/'review-quality/revisions') or sha(path)!=row['sha256']:raise ValueError('Quality revision integrity check failed.')
  payload=read_json(path)['payload']
 return {**payload,'qualityPolicy':POLICY,'qualityRevision':revision['revision']}

def repair(job,mode=POLICY,*,require_completed=QUALITY_REPAIR_DEFAULT_REQUIRE_COMPLETED):
 job=Path(job)
 if mode not in (POLICY,'saved'):raise ValueError('Unknown quality policy.')
 if not (job/'result.json').exists():
  if require_completed:raise ValueError('Choose a completed processing run.')
  state=read_json(job/'processing/runs/spatial/pipeline_state.json')
  if state.get('status')!='complete' or state.get('stage')!='spatial_quality_complete':raise ValueError('Finish spatial quality first.')
 with _LOCK:
  if mode=='saved':
   atomic_json(job/'review-quality.json',{'policy':'saved','updatedAt':time.time()})
   atomic_json(job/'split/STALE.json',{'reason':'quality_revision_restored'})
   return {'policy':'saved','message':'Saved quality restored; projections unchanged.'}
  parents=evidence(job)
  revision=hashlib.sha256(json.dumps({'evidence':parents,'code':sha(Path(__file__)),'policy':POLICY},sort_keys=True).encode()).hexdigest()
  folder=job/'review-quality/revisions'/revision;manifest=folder/'revision.json'
  if manifest.exists():
   value=read_json(manifest)
   # Validate an existing revision before making it active again.
   for row in value['cameras'].values():
    if sha(job/row['path'])!=row['sha256']:raise ValueError('Quality revision integrity check failed.')
  else:
   settings=yaml.safe_load((job/'config/quality.yaml').read_text(encoding='utf-8'));counts=Counter();cameras={}
   checkpoint=job/'processing/runs/spatial/checkpoints'
   for unit in read_json(checkpoint/'candidate_learnability.manifest.json')['units']:
    path=checkpoint/'candidate_learnability'/unit['name']
    if not within(path,checkpoint/'candidate_learnability') or sha(path)!=unit['sha256']:raise ValueError('Projection checkpoint integrity failed.')
    document=read_json(path);payload=document['payload']
    for candidate in payload.get('candidates',[]):
     for component in candidate.get('components',[]):counts[component.get('decision',{}).get('status','unknown')]+=1
    updated,promoted=repair_payload(payload,settings)
    if not promoted:continue
    target=folder/'candidates'/path.name
    atomic_json(target,{'payload':updated,'qualityRevision':revision,'parentSHA256':unit['sha256']})
    cameras[path.stem]={'path':str(target.relative_to(job)),'sha256':sha(target),'promoted':promoted}
    counts['promoted']+=promoted
   counts.setdefault('promoted',0)
   counts['accepted_after']=counts['accepted']+counts['promoted'];counts['rejected_after']=counts['reject_p3_learnability']-counts['promoted']
   value={'schema':'labell3d.quality-revision.v1','policy':POLICY,'revision':revision,'createdAt':time.time(),'evidence':parents,'cameras':cameras,'summary':dict(counts),
          'scope':'Saved decisions only. Original polygons, masks, surfaces and calibration unchanged. Original human labels remain foreground.'}
   atomic_json(manifest,value)
  atomic_json(job/'review-quality.json',value)
  # The new selection may require a new leakage/split audit for a future export.
  atomic_json(job/'split/STALE.json',{'reason':'quality_revision_changed','revision':revision})
  return {'policy':mode,'revision':revision,'summary':value['summary'],'changedCameras':len(value['cameras'])}

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('job',type=Path);parser.add_argument('--restore',action='store_true');args=parser.parse_args()
 print(json.dumps(repair(args.job,'saved' if args.restore else POLICY),indent=2))
