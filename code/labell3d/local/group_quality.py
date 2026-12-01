"""Quality belongs to a visible physical group, not a winning source fragment.

Derived records reuse frozen masks. Image features are measured only for mixed
groups with a verified foreground anchor. All originals and old decisions remain
available as individual evidence. Revisions are activated atomically.
"""
from pathlib import Path
from collections import defaultdict,Counter
import copy,json,hashlib,math,time,sys,threading
import numpy as np
import cv2,yaml
from PIL import Image
from project import read_json,atomic_json,sha,camera_rows
from surfaces import ENGINE
from annotation_reprojection.rle import decode_binary_mask_roi,encode_binary_mask_roi
from annotation_reprojection.learnability import _target_feature_metrics
from label_masks import fill_holes,normalize_rle,normalize_payload,normalize_candidates,POLICY as LABEL_POLICY

# Module parameters. Explicit configuration overrides take precedence.
GROUP_QUALITY_DEFAULT_LEGACY = False
GROUP_QUALITY_DEFAULT_WORKERS = 2
GROUP_QUALITY_STABLE_WIDTH_DISTANCE_SETTING = 5
GROUP_QUALITY_STABLE_WIDTH_DISTANCE_THRESHOLD = 1e-06
GROUP_QUALITY_DEFAULT_FILLEDPIXELS = 0
GROUP_QUALITY_STABLE_WIDTH_DISTANCE_THRESHOLD_2 = 3
GROUP_QUALITY_DEFAULT_HIGHLIGHT_FRACTION = 0
GROUP_QUALITY_DEFAULT_SCORE = 0
GROUP_QUALITY_REVISE_CAMERA_LUMINANCE_MASK_THRESHOLD = 0.97
GROUP_QUALITY_REVISE_CAMERA_LUMINANCE_MASK_THRESHOLD_2 = 0.03


POLICY='physical-group-quality-v2'
_LOCK=threading.RLock()

def union_masks(documents):
 values=[decode_binary_mask_roi(d) for d in documents if d]
 if not values:return None
 x=min(v[2][0] for v in values);y=min(v[2][1] for v in values)
 right=max(v[2][0]+v[0].shape[1] for v in values);bottom=max(v[2][1]+v[0].shape[0] for v in values)
 mask=np.zeros((bottom-y,right-x),bool)
 for part,shape,(px,py) in values:mask[py-y:py-y+part.shape[0],px-x:px-x+part.shape[1]]|=part
 mask,_=fill_holes(mask)
 return encode_binary_mask_roi(mask,image_shape=values[0][1],offset_xy=(x,y))

def stable_width(mask):
 """Area-weighted medial width: one-pixel spurs cannot dominate a broad region."""
 distance=cv2.distanceTransform(np.pad(mask.astype(np.uint8),1),cv2.DIST_L2,GROUP_QUALITY_STABLE_WIDTH_DISTANCE_SETTING)[1:-1,1:-1]
 ridge=(distance>=cv2.dilate(distance,np.ones((GROUP_QUALITY_STABLE_WIDTH_DISTANCE_THRESHOLD_2,GROUP_QUALITY_STABLE_WIDTH_DISTANCE_THRESHOLD_2),np.uint8))-GROUP_QUALITY_STABLE_WIDTH_DISTANCE_THRESHOLD)&(distance>0)
 widths=np.sort(2*distance[ridge]);weights=widths.astype(float)**2
 return float(widths[min(len(widths)-1,np.searchsorted(np.cumsum(weights),.2*weights.sum()))]) if len(widths) else 0.

def polygon_mask(label):
 points=np.asarray(label['pixel_vertices']);width=label['image_width'];height=label['image_height']
 lo=np.maximum(0,np.floor(points.min(axis=0)).astype(int));hi=np.minimum([width,height],np.ceil(points.max(axis=0)).astype(int)+1)
 mask=np.zeros((hi[1]-lo[1],hi[0]-lo[0]),np.uint8);cv2.fillPoly(mask,[np.rint(points-lo).astype(np.int32)],1)
 return encode_binary_mask_roi(mask.astype(bool),image_shape=(height,width),offset_xy=tuple(lo))

def source_exclusions(job):
 path=Path(job)/'source-quality.json';return read_json(path).get('sources',{}) if path.exists() else {}

def revise_camera(payload,membership,sources,settings,image_path=None,exclusions=None):
 owners={r:g for g,ids in membership.items() for r in ids};by_group=defaultdict(list);originals=defaultdict(list);unresolved=set()
 camera=payload['camera_id'];exclusions=exclusions or {}
 for candidate in payload.get('candidates',[]):
  gid=owners.get(candidate['region_id'])
  if gid:
   by_group[gid].extend(candidate.get('components',[]))
   if candidate.get('surface_ownership')=='unresolved':unresolved.add(gid)
 for rid,source in sources.items():
  if source['source_camera_id'].casefold()==camera.casefold():originals[owners[rid]].append(source)
 individuals,_=normalize_candidates(payload.get('candidates',[]))
 result={**payload,'individual_candidates':individuals,'candidates':[],'group_quality':[],'groupQualityPolicy':POLICY,'labelMaskPolicy':LABEL_POLICY}
 opened=None
 try:
  for gid in sorted(set(by_group)|set(originals)):
   components=by_group[gid];human=originals[gid]
   docs=[c.get('physical_mask_rle') or c.get('mask_rle') for c in components]
   docs += [polygon_mask(s['label']) for s in human]
   document=union_masks(docs)
   if not document:continue
   mask,shape,offset=decode_binary_mask_roi(document);pixels=int(mask.sum());width=stable_width(mask)
   accepted=[c for c in components if c.get('decision',{}).get('status')=='accepted']
   good_human=[s for s in human if exclusions.get(s['label']['region_id'],{}).get('status')!='ignored']
   reasons=[];features={};status='accepted' if accepted or good_human else 'ignored'
   decisions=[c.get('decision',{}) for c in components]
   original_ids=[s['label']['region_id'] for s in human]
   mixed=bool(accepted and any(c.get('decision',{}).get('status') not in ('accepted','source_observation_not_duplicate_target') for c in components))
   if human and not good_human:status='ignored';reasons=['original_excluded_by_review']
   elif not human and status=='accepted':
    if gid in unresolved:reasons.append('group_surface_ownership_unresolved')
    if pixels<settings['target']['minimum_logical_pixels']:reasons.append('group_below_minimum_pixels')
    if width<settings['target']['main_minimum_transverse_width_px']:reasons.append('group_below_main_width')
    # Use the whole damage footprint, not only surviving salient cells.
    highlights=[d.get('appearance_metrics',{}).get('highlight_fraction',GROUP_QUALITY_DEFAULT_HIGHLIGHT_FRACTION) for d in decisions]
    if not mixed and highlights and max(highlights)>settings['appearance']['maximum_salient_highlight_fraction']:reasons.append('group_overexposed')
    if mixed and not reasons:
     blocked={'source_target_appearance_mismatch','verified_spatial_correspondence_required','excessive_projection_clipping'}
     if any(blocked.intersection(d.get('reason_codes',[])) for d in decisions):reasons.append('group_member_evidence_unresolved')
     elif image_path is None:reasons.append('group_features_unavailable')
     else:
      if opened is None:opened=Image.open(image_path)
      features=_target_feature_metrics(document,opened,settings)
      x,y=offset;rgb=np.asarray(opened.crop((x,y,x+mask.shape[1],y+mask.shape[0])).convert('RGB'),float)/255
      luminance=rgb@np.array([.2126,.7152,.0722]);features['whole_highlight_fraction']=float((luminance[mask]>=GROUP_QUALITY_REVISE_CAMERA_LUMINANCE_MASK_THRESHOLD).mean());features['whole_dark_fraction']=float((luminance[mask]<=GROUP_QUALITY_REVISE_CAMERA_LUMINANCE_MASK_THRESHOLD_2).mean())
      if max(features['whole_highlight_fraction'],features['salient_highlight_fraction'])>settings['appearance']['maximum_salient_highlight_fraction']:reasons.append('group_overexposed')
      if max(features['whole_dark_fraction'],features['salient_dark_fraction'])>settings['appearance']['maximum_salient_dark_fraction']:reasons.append('group_underexposed')
      if features['usable_salient_feature_cells']<settings['target']['minimum_salient_feature_cells']:reasons.append('group_insufficient_visible_detail')
      if features['damage_specific_contrast']<settings['source']['absolute_salient_contrast']:reasons.append('group_low_absolute_contrast')
      if features['sharpness']<settings['appearance']['minimum_absolute_sharpness']:reasons.append('group_blurred')
    if reasons:status='ignored'
   if status=='ignored' and not reasons:reasons=sorted({r for d in decisions for r in d.get('reason_codes',[])}) or ['no_verified_foreground_observation']
   from quality_extensions import evaluate as evaluate_extension
   metrics={'logical_visible_pixels':pixels,'transverse_width_p20_px':width,**features}
   custom,reasons=evaluate_extension(settings,metrics,{'camera_id':camera,'group_id':gid,'has_original':bool(human),'image_path':str(image_path) if image_path else None},status=='accepted',reasons)
   if settings.get('quality_extension') and gid in unresolved:custom=False;reasons=list(dict.fromkeys([*reasons,'group_surface_ownership_unresolved']))
   if human and not good_human:custom=False;reasons=list(dict.fromkeys([*reasons,'original_excluded_by_review']))
   status='accepted' if custom else 'ignored'
   decision={'status':'accepted' if status=='accepted' else 'reject_group_quality','quality_tier':'main' if status=='accepted' else 'rejected',
       'reason_codes':reasons or ['physical_group_evidence_passed'],'score':max([d.get('score',GROUP_QUALITY_DEFAULT_SCORE) for d in decisions]+[1. if good_human else 0.]),
       'geometry_metrics':{'logical_visible_pixels':pixels,'transverse_width_p20_px':width,**features}}
   result['candidates'].append({'region_id':gid,'member_region_ids':membership[gid],'components':[{'component_id':0,'mask_rle':document,'physical_mask_rle':document,'decision':decision}]})
   result['group_quality'].append({'id':gid,'members':membership[gid],'status':status,'reasons':reasons,'mask_rle':document,'originalIds':original_ids,'hasOriginal':bool(human),'metrics':decision['geometry_metrics']})
  return result
 finally:
  if opened:opened.close()

def signature(job,legacy=GROUP_QUALITY_DEFAULT_LEGACY):
 job=Path(job).resolve();names=['review-quality.json','review-identities.json','regrouped-identities.json','config/quality.yaml','processing/runs/surface/labell3d_clean_surface_overlap_groups.json','processing/runs/spatial/checkpoints/candidate_learnability.manifest.json']
 files=[*(job/n for n in names),Path(__file__)]
 quality=job/'config/quality.yaml'
 if quality.exists():
  extension=(yaml.safe_load(quality.read_text(encoding='utf-8')) or {}).get('quality_extension')
  if extension:files.append(job/extension['file'])
 if not legacy:files.append(Path(__file__).with_name('label_masks.py'))
 hashes={str(p):sha(p) for p in files if p.exists()}
 if legacy:hashes[str(Path(__file__))]='d29573a9a728aa8f25f7c9f00211f2281c658e54497ccf22dfa17570cc7c2ee4'
 return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()

def active(job):
 path=Path(job)/'group-quality.json'
 if not path.exists():return None
 data=read_json(path)
 if data.get('policy')!=POLICY:return None
 if data['signature']!=signature(job) and not (not data.get('labelMaskPolicy') and data['signature']==signature(job,legacy=True)):raise ValueError('Group quality needs refresh after a quality or identity change.')
 return data

def paths(job,base):
 value=active(job)
 if not value:return base
 return {camera:Path(job)/value['folder']/'candidates'/p.name for camera,p in base.items()}

def camera_payload(job,camera,payload):
 value=active(job)
 if not value:return payload
 path=Path(job)/value['folder']/'candidates'/(camera+'.json')
 return normalize_payload(apply_source_reviews(read_json(path)['payload'],source_exclusions(job)))

def apply_source_reviews(payload,exclusions):
 if not exclusions or not any(row['originalIds'] and all(exclusions.get(rid,{}).get('status')=='ignored' for rid in row['originalIds']) for row in payload.get('group_quality',[])):return payload
 result=copy.deepcopy(payload);ignored=set()
 for row in result.get('group_quality',[]):
  if row['originalIds'] and all(exclusions.get(rid,{}).get('status')=='ignored' for rid in row['originalIds']):
   row.update(status='ignored',reasons=['original_excluded_by_review']);ignored.add(row['id'])
 for candidate in result.get('candidates',[]):
  if candidate['region_id'] in ignored:
   for component in candidate['components']:component['decision'].update(status='reject_group_quality',quality_tier='rejected',reason_codes=['original_excluded_by_review'])
 return result

def recompose(constructor,bridge,policy,camera,composition,payload):
 """Rebuild complete group instances through the same export vectorizer."""
 from annotation_reprojection.dataset_constructor import ComposedInstance,RoiMask,_rows_for_instances,_union_masks,_prepare_components,_rasterize_rows,_mask_fidelity
 if policy.projection_composition=='source_only' or not payload.get('group_quality'):return composition
 payload=normalize_payload(apply_source_reviews(payload,constructor.configuration.settings.get('source_quality_reviews',{})))
 selection=constructor._selection_document()['bridges'][bridge.bridge_id]['selection_groups'][policy.selection_group]
 nominated={gid for gid,rows in selection.items() if any(str(row['camera_id'])==camera for row in rows)}
 instances=[];ignore=composition.ignore.copy();physical=composition.physical.copy();shape=physical.shape
 rows=payload['group_quality'];ordered=sorted(rows,key=lambda r:(not r['hasOriginal'],r['id']));occupied=np.zeros(shape,bool)
 for row in ordered:
  mask,full,(x,y)=decode_binary_mask_roi(row['mask_rle']);h,w=mask.shape;physical[y:y+h,x:x+w]|=mask
  accepted=(row['status']=='accepted' or not policy.quality_screening) and (row['id'] in nominated or row['hasOriginal'] and policy.source_selection=='required')
  if not accepted:
   if policy.failed_quality_pixels=='ignore_255':ignore[y:y+h,x:x+w]|=mask
   continue
  owned,_=fill_holes(mask&~occupied[y:y+h,x:x+w])
  if not owned.any():continue
  occupied[y:y+h,x:x+w]|=owned
  roi=RoiMask(shape,x,y,owned)
  instances.append(ComposedInstance(instance_id=row['id']+'::'+camera+'::group',region_id=row['id'],source_region_id=None,mask=roi,
    source_kind='human' if row['hasOriginal'] else 'projected',score=1.,reason_codes=tuple(row['reasons']),prepared_components=_prepare_components(roi)))
 labels,valid,failed,vectors,failures=_rows_for_instances(instances,image_shape=shape,stride=int(constructor.configuration.settings['tiling']['stride_px']),preserve_human_polygon=True)
 # No surviving sliver may represent a failed whole damage after vectorization.
 rejected={item.region_id for item in instances if any(np.any(failed[part.y:part.y+part.height,part.x:part.x+part.width]&part.values) for part in [item.mask])}
 if rejected:
  for item in instances:
   if item.region_id in rejected and policy.failed_quality_pixels=='ignore_255':ignore[item.mask.y:item.mask.y+item.mask.height,item.mask.x:item.mask.x+item.mask.width]|=item.mask.values
  kept=[(line,item,vector) for line,item,vector in zip(labels,valid,vectors) if item.region_id not in rejected]
  labels=[v[0] for v in kept];valid=[v[1] for v in kept];vectors=[v[2] for v in kept]
 foreground=_union_masks((item.mask for item in valid),shape);ignore&=~foreground
 fidelity=_mask_fidelity(foreground,_rasterize_rows(labels,shape));eligible=not foreground.any() or min(fidelity)>=float(constructor.configuration.settings['vectorization']['minimum_union_fidelity'])
 composition.foreground=foreground;composition.ignore=ignore;composition.physical=physical;composition.instances=valid;composition.label_rows=labels;composition.vectorization=vectors;composition.format_failures=failures;composition.foreground_components=None
 composition.training_eligible=eligible;composition.eligibility_reasons=[] if eligible else ['full_frame_group_label_mask_fidelity_failed']
 composition.observations += [{'source_kind':'physical_group_quality','region_id':r['id'],'verdict':r['status'],'reason_codes':r['reasons']} for r in rows]
 return composition

def build(job,workers=GROUP_QUALITY_DEFAULT_WORKERS):
 from concurrent.futures import ThreadPoolExecutor
 from review_groups import identity_groups
 from quality_repair import revised_paths
 job=Path(job);sig=signature(job);folder=job/'review-quality/group-v2'/sig;manifest=folder/'complete.json'
 if manifest.exists():value=read_json(manifest);atomic_json(job/'group-quality.json',value);return value
 membership=identity_groups(job);labels=read_json(job/'processing/runs/surface/input_manifest.json')['labels'];sources={l['region_id']:{'label':l,'source_camera_id':l['source_camera_id']} for l in labels}
 images={Path(row['#name']).stem:row['labell3d_image_binding'] for row in camera_rows(job/'inputs/cameras.csv')};settings=yaml.safe_load((job/'config/quality.yaml').read_text(encoding='utf-8'));settings['_job_root']=str(job)
 units=read_json(job/'processing/runs/spatial/checkpoints/candidate_learnability.manifest.json')['units'];counts=Counter()
 inputs=revised_paths(job,{Path(u['name']).stem:job/'processing/runs/spatial/checkpoints/candidate_learnability'/u['name'] for u in units})
 try:previous=active(job)
 except ValueError:previous=None  # Changed thresholds/identities require a fresh build.
 previous_folder=job/previous['folder']/'candidates' if previous and not previous.get('labelMaskPolicy') else None
 def one(unit):
  path=job/'processing/runs/spatial/checkpoints/candidate_learnability'/unit['name'];target=folder/'candidates'/path.name
  if target.exists():return read_json(target)['summary']
  if sha(path)!=unit['sha256']:raise ValueError('Projection checkpoint integrity failed.')
  old=read_json(previous_folder/path.name)['payload'] if previous_folder else None
  holes={row['id']:normalize_rle(row['mask_rle'])[1] for row in old.get('group_quality',[])} if old else {}
  if old and not any(holes.values()):result=normalize_payload(old)
  else:
   payload={**old,'candidates':old['individual_candidates']} if old else read_json(inputs[path.stem])['payload']
   payload.setdefault('camera_id',path.stem)
   result=revise_camera(payload,membership,sources,settings,images.get(path.stem))
   for row in result['group_quality']:
    row['labelMaskNormalization']={'policy':LABEL_POLICY,'filledPixels':holes.get(row['id'],GROUP_QUALITY_DEFAULT_FILLEDPIXELS)}
  summary=dict(Counter(row['status'] for row in result['group_quality']));atomic_json(target,{'payload':result,'summary':summary,'parentSHA256':unit['sha256']});return summary
 with ThreadPoolExecutor(max_workers=workers) as pool:
  for i,summary in enumerate(pool.map(one,units),1):
   counts.update(summary)
   if i%50==0 or i==len(units):
    atomic_json(job/'review-display/group-quality-progress.json',{'status':'running','completed':i,'total':len(units),'signature':sig});print(f'Group quality {i}/{len(units)}',flush=True)
 value={'policy':POLICY,'labelMaskPolicy':LABEL_POLICY,'signature':sig,'folder':str(folder.relative_to(job)),'summary':dict(counts),'cameraCount':len(units),'createdAt':time.time()}
 atomic_json(manifest,value);atomic_json(job/'group-quality.json',value);atomic_json(job/'review-display/group-quality-progress.json',{'status':'complete',**value});atomic_json(job/'split/STALE.json',{'reason':'physical_group_quality_changed','signature':sig});return value

if __name__=='__main__':
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine/src'))
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('job',type=Path);parser.add_argument('--workers',type=int,default=2);args=parser.parse_args();print(json.dumps(build(args.job,args.workers),indent=2))
