"""Vector display of complete group footprints and individual source provenance.
Display layers are separate from the final training mask and never modify it.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np
from shapely.geometry import Polygon, box
from shapely import make_valid,union_all
from shapely.affinity import translate
from annotation_reprojection.rle import decode_binary_mask_roi,encode_binary_mask_roi
from mask_vectors import rings
from surface_association import polygons
from project import read_json,sha
from label_masks import fill_holes

# Module parameters. Explicit configuration overrides take precedence.
MAPPING_DISPLAY_DEFAULT_NORMALIZE = True
MAPPING_DISPLAY_DEFAULT_SIMPLIFY = True
MAPPING_DISPLAY_DEFAULT_SOURCECLASS = 1
MAPPING_DISPLAY_OUTLINES_REGION_SYMMETRIC_DIFFERENCE_CANDIDATE_AREA_THRESHOLD = 0.005
MAPPING_DISPLAY_DEFAULT_CLASSID = 1
MAPPING_DISPLAY_DEFAULT_EXPORTVECTOR = False

_SOURCE_CACHE={}

def source_records(job):
 root=Path(job)/'processing/runs/surface/checkpoints';key=(str(job),sha(root/'labell3d_clean_surface.manifest.json'))
 if key not in _SOURCE_CACHE:
  # All display metadata is in the compact immutable input manifest. Avoid
  # parsing hundreds of full masks/components just to read camera and polygon.
  manifest=root.parent/'input_manifest.json'
  if manifest.exists():
   labels=read_json(manifest)['labels']
   records={row['region_id']:{'label':row,'source_camera_id':row['source_camera_id']} for row in labels}
  else:records={p.stem:read_json(p)['payload'] for p in (root/'labell3d_clean_surface').glob('*.json')}
  _SOURCE_CACHE.clear();_SOURCE_CACHE[key]=records
 return _SOURCE_CACHE[key]


def from_mask(mask,normalize=MAPPING_DISPLAY_DEFAULT_NORMALIZE):
 values,shape,offset=decode_binary_mask_roi(mask)
 if normalize:values,_=fill_holes(values)
 region=Polygon()
 for loop in rings(values):
  region=region.symmetric_difference(Polygon([(x+offset[0],y+offset[1]) for x,y in loop]))
 return make_valid(region)


def outlines(region,simplify=MAPPING_DISPLAY_DEFAULT_SIMPLIFY):
 # Vector display, with holes preserved. Bound simplification by both image-space
 # distance (2 px) and 0.5% symmetric area; never change the training mask.
 for tolerance in ((2.,1.,.5) if simplify else ()):
  candidate=region.simplify(tolerance,preserve_topology=True)
  if candidate.is_valid and not candidate.is_empty and region.symmetric_difference(candidate).area<=MAPPING_DISPLAY_OUTLINES_REGION_SYMMETRIC_DIFFERENCE_CANDIDATE_AREA_THRESHOLD*max(region.area,1):
   region=candidate;break
 return [[list(p) for p in list(loop.coords)[:-1]] for shape in polygons(region)
         for loop in [shape.exterior,*shape.interiors]]


def camera_mappings(job,camera_id,payload,variant):
 if payload.get('group_quality') and variant!='A':
  individual={k:v for k,v in payload.items() if k!='group_quality'}
  individual['candidates']=payload.get('individual_candidates',payload['candidates']);individual['keepIndividuals']=True
  base=camera_mappings(job,camera_id,individual,variant)
  classes={r['groupId']:r['classId'] for name in ('originals','individuals','combined') for r in base[name]}
  base['combined']=[{'id':r['id'],'groupId':r['id'],'classId':classes.get(r['id'],MAPPING_DISPLAY_DEFAULT_CLASSID),'kind':'group','region':from_mask(r['mask_rle']),
                    'qualityStatus':'accepted' if variant=='B' or r['status']=='accepted' else 'ignored','sourceIds':r['members']} for r in payload['group_quality']]
  ignored_sources={rid for r in payload['group_quality'] if r['status']=='ignored' for rid in r['originalIds']}
  for row in base['originals']:
   if row['id'] in ignored_sources:row['qualityStatus']='ignored'
  return base
 from review_groups import identity_groups
 job=Path(job);membership=identity_groups(job);owner={r:g for g,ids in membership.items() for r in ids}
 root=job/'processing/runs/surface';base=read_json(root/'labell3d_clean_surface_overlap_groups.json')
 result=read_json(job/'result.json');class_map=result.get('classMapping',{'0':result.get('sourceClass',MAPPING_DISPLAY_DEFAULT_SOURCECLASS)})
 independent=result.get('geometryContract')=='clean-before-render.v3'
 from geometry_policy import GEOMETRY_CONTRACT
 # Historical v5 captures still contain complete group masks. Reading them
 # does not make their geometry corrected or allow resuming them as v6.
 grouped_capture=result.get('geometryContract') in ('clean-group-render.v4','completed-group-render.v5',GEOMETRY_CONTRACT)
 originals=[];individuals=[];group_parts=defaultdict(list);good_parts=defaultdict(list);classes={};records=source_records(job)
 for rid,gid in owner.items():
  record=records[rid]
  cls=class_map.get(str(record['label'].get('class_id',0)),record['label'].get('class_id',0));classes[gid]=cls
  if record['source_camera_id'].casefold()!=camera_id.casefold():continue
  shape=make_valid(Polygon(record['label']['pixel_vertices']))
  row={'id':rid,'groupId':gid,'classId':cls,'kind':'original','qualityStatus':'original','region':shape,'sourceIds':[rid]}
  originals.append(row);group_parts[gid].append(shape);good_parts[gid].append(shape)
 if variant!='A':
  original_groups={row['groupId'] for row in originals}
  for candidate in payload.get('candidates',[]):
   rid=candidate['region_id'];gid=owner.get(rid)
   if gid is None:continue
   # A source photo already has the human boundary for this physical damage.
   # An offset projection from another member must not draw a second boundary,
   # or label the discrepancy between the two observations as ignored damage.
   if gid in original_groups and not payload.get('keepIndividuals'):continue
   sources=[rid] if independent else base.get('groups',{}).get(rid,[rid])
   for component in candidate.get('components',[]):
    mask=component.get('physical_mask_rle') or component.get('mask_rle')
    if not mask:continue
    region=from_mask(mask);status=component.get('decision',{}).get('status','unresolved')
    if status=='source_observation_not_duplicate_target':continue
    accepted=status=='accepted'
    individuals.append({'id':rid,'groupId':gid,'classId':classes[gid],'kind':'projection','sourceIds':sources,
                        'legacyCombined':len(sources)>1 and not grouped_capture,'groupedCapture':grouped_capture,'region':region,'qualityStatus':'accepted' if accepted else 'ignored'})
    group_parts[gid].append(region)
    if accepted:good_parts[gid].append(region)
 combined=[]
 for gid,parts in group_parts.items():
  whole=make_valid(union_all(parts));good=make_valid(union_all(good_parts[gid])) if good_parts[gid] else Polygon()
  # A failed source must never grey out a good observation of the same damage.
  bad=whole.difference(good)
  for region,status in ((good,'accepted'),(bad,'ignored')):
   if not region.is_empty:combined.append({'id':gid,'groupId':gid,'classId':classes[gid],'kind':'group','region':region,'qualityStatus':status})
 return {'combined':combined,'individuals':individuals,'originals':originals,
         'legacyCombined':any(r.get('legacyCombined') for r in individuals)}


def serialize_mappings(layers,tile=None):
 result={}
 for name in ('combined','individuals','originals'):
  rows=[]
  for item in layers[name]:
   region=item['region']
   if tile:
    x,y,w,h=tile;region=translate(region.intersection(box(x,y,x+w,y+h)),xoff=-x,yoff=-y)
   if region.is_empty:continue
   rows.append({**{k:v for k,v in item.items() if k!='region'},'rings':outlines(region,not item.get('exportVector',MAPPING_DISPLAY_DEFAULT_EXPORTVECTOR))})
  result[name]=rows
 full=defaultdict(list);metadata={}
 for row in layers['combined']:
  full[row['groupId']].append(row['region']);metadata[row['groupId']]=row
 result['allCombined']=[]
 for gid,parts in full.items():
  region=make_valid(union_all(parts))
  if tile:
   x,y,w,h=tile;region=translate(region.intersection(box(x,y,x+w,y+h)),xoff=-x,yoff=-y)
  if not region.is_empty:result['allCombined'].append({'id':gid,'groupId':gid,'classId':metadata[gid]['classId'],'kind':'group','rings':outlines(region)})
 # Stroke retained label support when it exists. The failed sibling footprint
 # is not a second annotation boundary; only fully ignored damages get black.
 result['contours']=[]
 for row in result['allCombined']:
  good=[r['region'] for r in layers['combined'] if r['groupId']==row['groupId'] and r['qualityStatus']=='accepted']
  region=make_valid(union_all(good)) if good else None
  if region is not None and tile:
   x,y,w,h=tile;region=translate(region.intersection(box(x,y,x+w,y+h)),xoff=-x,yoff=-y)
  accepted=region is not None and not region.is_empty
  result['contours'].append({**row,'rings':outlines(region) if accepted else row['rings'],'qualityStatus':'accepted' if accepted else 'ignored'})
 result['legacyCombined']=layers['legacyCombined']
 result['meaning']='Group union per image. Accepted support overrides overlapping failed observations. Quality grey is bounded damage only; full-frame export guards are warnings, not label polygons. Display simplification is <=2 px and <=0.5% symmetric area; final tile label vectors are supplied separately.'
 return result


def apply_export_vectors(layers,label_rows,instances,width,height,ignore_mask=None):
 """Use actual retained export polygons as positive display support, by group.
 Failed physical support stays bounded. No frame-wide ignore mask is a label.
 """
 positive=defaultdict(list)
 for line,item in zip(label_rows,instances,strict=True):
  values=list(map(float,line.split()[1:]));gid=item.region_id if hasattr(item,'region_id') else item['groupId']
  points=[(values[k]*width,values[k+1]*height) for k in range(0,len(values),2)]
  if len(points)>=3:positive[gid].append(make_valid(Polygon(points)))
 whole=defaultdict(list);rejected=defaultdict(list);classes={}
 for row in layers['combined']:
  whole[row['groupId']].append(row['region']);classes[row['groupId']]=row['classId']
  if row['qualityStatus']=='ignored':rejected[row['groupId']].append(row['region'])
 combined=[]
 for gid,parts in whole.items():
  good=make_valid(union_all(positive[gid])) if positive[gid] else Polygon()
  # A whole group rejected during polygon conversion must remain visible as
  # ignored. Use actual export semantics, bounded to this damage's footprint.
  # Do not turn harmless simplification differences of retained labels black.
  if good.is_empty and ignore_mask is not None:
   region=make_valid(union_all(parts))
   if not region.is_empty:
    x0,y0,x1,y1=region.bounds;x0=max(0,int(np.floor(x0)));y0=max(0,int(np.floor(y0)));x1=min(width,int(np.ceil(x1)));y1=min(height,int(np.ceil(y1)))
    if x1>x0 and y1>y0:
     values=ignore_mask[y0:y1,x0:x1]
     if values.any():
      ignored=from_mask(encode_binary_mask_roi(values,image_shape=(height,width),offset_xy=(x0,y0)),normalize=False).intersection(region)
      if not ignored.is_empty:rejected[gid].append(ignored)
  # Export polygon simplification is not a quality rejection. Only support
  # explicitly rejected by quality may be displayed as ignored.
  bad=make_valid(union_all(rejected[gid])).difference(good) if rejected[gid] else Polygon()
  for shape,status in [(good,'accepted'),(bad,'ignored')]:
   if not shape.is_empty:combined.append({'id':gid,'groupId':gid,'classId':classes[gid],'kind':'group','region':shape,'qualityStatus':status,'exportVector':status=='accepted'})
 layers['combined']=combined
 return layers
