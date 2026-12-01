"""Exact fixed-grid export preview using the same constructor as dataset export.
No geometry, labels or scientific checkpoints are edited. Preview != released dataset.
"""
from pathlib import Path
import threading,hashlib,json
from collections import OrderedDict
import numpy as np
from project import read_json,atomic_json,sha
from pipeline import dataset_constructor
from export_vectors import with_export_vectors
from mask_vectors import vector_layers,rings
from mapping_display import camera_mappings,serialize_mappings,apply_export_vectors
from annotation_reprojection.rle import decode_binary_mask_roi
from annotation_reprojection.dataset_constructor import fixed_grid_origins,_rows_for_instances,_union_masks,_rasterize_rows,_mask_fidelity

# Sampling and execution defaults.
EXPORT_PREVIEW_PARAM_PREVIEW_CAMERA_VARIANT = 'C'


# Module parameters. Explicit configuration overrides take precedence.
EXPORT_PREVIEW_DEFAULT_INCLUDE_TILES = True
EXPORT_PREVIEW_PREVIEW_CAMERA_LEN_COMPOSITIONS_THRESHOLD = 2

_LOCK=threading.RLock()
_CONTEXTS={}

def signature(job,variant):
 from stages.s06_group_quality import ensure_group_quality
 ensure_group_quality(job)
 identity=job/'review-identities.json'
 evidence=[job/'regrouped-identities.json',job/'review-quality.json',job/'group-quality.json',job/'source-quality.json',Path(__file__).with_name('stages')/'s07_export.py',Path(__file__).with_name('group_quality.py'),Path(__file__).with_name('quality_repair.py'),Path(__file__).with_name('export_vectors.py')]+[job/'processing/runs/spatial'/name for name in ('run_manifest.json','hardened_exact_surface_overlap_groups.json','checkpoints/candidate_learnability.manifest.json','checkpoints/source_learnability.manifest.json')]
 evidence.extend([job/'review-revisions.json',job/'review-decisions.json',Path(__file__).with_name('review_revision.py'),Path(__file__).with_name('review_export.py')])
 evidence.extend([job/'review-view-revisions.json',Path(__file__).with_name('view_review.py')])
 evidence_hashes={str(p):sha(p) for p in evidence if p.exists()}
 return hashlib.sha256(json.dumps({'evidence':evidence_hashes,'result':sha(job/'result.json'),'identities':sha(identity) if identity.exists() else None,'adapter':sha(Path(__file__).with_name('pipeline.py')),'preview':sha(Path(__file__)),'vectors':sha(Path(__file__).with_name('mask_vectors.py')),'labelMasks':sha(Path(__file__).with_name('label_masks.py')),'mappings':sha(Path(__file__).with_name('mapping_display.py')),'variant':variant},sort_keys=True).encode()).hexdigest()

@with_export_vectors
def final_tile(constructor,composition,policy,x,y):
 from annotation_reprojection import dataset_constructor as native_export
 settings=constructor.configuration.settings;tiling=settings['tiling'];mask,instances,decisions,invalid=constructor._tile_instances(composition,policy=policy,x=x,y=y)
 identities={item.instance_id:item.region_id for item in composition.instances}
 decisions=[{**d,'region_id':identities.get(d.get('instance_id'))} for d in decisions]
 reason=None;rows=[];fidelity=None;valid=[];failures=[]
 if not composition.training_eligible:reason='frame_ineligible'
 elif invalid:reason='tile_fragment_requires_exclusion'
 elif not np.any(mask==1):reason='no_retained_foreground_after_crop_rules'
 else:
  rows,valid,failed,vectors,failures=native_export._rows_for_instances(instances,image_shape=(int(tiling['height']),int(tiling['width'])),stride=int(tiling['stride_px']),preserve_human_polygon=True)
  if failed.any():
   if policy.tile_fragment_policy=='ignore_255':
    mask[failed]=255;mask[_union_masks((item.mask for item in valid),mask.shape)]=1
   else:reason='polygon_conversion_requires_exclusion'
  if not rows or not np.any(mask==1):reason='no_foreground_after_polygon_conversion'
  else:
   fidelity=_mask_fidelity(mask==1,_rasterize_rows(rows,mask.shape))
   if min(fidelity)<float(settings['vectorization']['minimum_union_fidelity']):reason='tile_label_mask_fidelity_failed'
 return {'x':x,'y':y,'width':int(tiling['width']),'height':int(tiling['height']),'status':'omitted' if reason else 'would_export','reason':reason,'decisions':decisions,'labels':rows,'exportLabels':[{'groupId':item.region_id,'rings':[[[float(v)*int(tiling['width']) if i%2==0 else float(v)*int(tiling['height']) for i,v in enumerate(row.split()[1:])][j:j+2] for j in range(0,len(row.split())-1,2)]]} for row,item in zip(rows,valid)],'labelMaskFidelity':list(fidelity) if fidelity is not None else None,'layers':vector_layers(mask),'ignoreMask':mask==255,'vectorFailures':failures}

def preview_camera(state,job_id,camera_id,variant=EXPORT_PREVIEW_PARAM_PREVIEW_CAMERA_VARIANT,include_tiles=EXPORT_PREVIEW_DEFAULT_INCLUDE_TILES,tile_box=None):
 if variant not in ('A','B','C','D'):raise ValueError('Choose A, B, C or D.')
 job=state.processing_job(job_id)
 if Path(camera_id).name!=camera_id or any(c in camera_id for c in '/\\:'):raise ValueError('Invalid camera identifier.')
 if tile_box is not None:
  tile_box=np.asarray(tile_box,dtype=float)
  if tile_box.shape!=(2,2) or not np.isfinite(tile_box).all() or np.any(tile_box[1]<=tile_box[0]):raise ValueError('Invalid tile selection box.')
 sig=signature(job,variant)
 if variant=='D':sig=hashlib.sha256((sig+json.dumps(state.project.data.get('reviews',{}),sort_keys=True)).encode()).hexdigest()
 selection='tiles' if tile_box is None else 'tiles-'+hashlib.sha256(tile_box.tobytes()).hexdigest()[:20]
 file=job/'review-display/export-previews'/sig/variant/(selection if include_tiles else 'frames')/(camera_id+'.json')
 if file.exists():return read_json(file)
 with _LOCK:
  if file.exists():return read_json(file)
  key=(str(job),variant,sig)
  if key not in _CONTEXTS:
   options={**read_json(job/'result.json')['options'],'datasetVariant':variant}
   if variant=='D':options['reviewSnapshot']={'processingJob':job.name,'reviews':dict(state.project.data.get('reviews',{}))}
   folder=job/'review-display/preview-configuration'/sig;folder.mkdir(parents=True,exist_ok=True)
   constructor=dataset_constructor(state.project,folder,job,options,read_json(job/'workspace.json'));bridge=constructor.configuration.bridges[0];policy=constructor.configuration.variants['dataset'];human,regions=constructor._human_by_camera(bridge)
   selection_cache=folder/(variant+'-selections.json')
   if selection_cache.exists():
    saved=read_json(selection_cache)
    if saved.get('settings_sha256')==constructor.configuration.settings_sha256:constructor._selections=saved
   selected=set(constructor._selected_cameras(bridge,policy)[0])
   if not selection_cache.exists():atomic_json(selection_cache,constructor._selection_document())
   _CONTEXTS[key]=(constructor,bridge,policy,human,regions,selected,OrderedDict())
  constructor,bridge,policy,human,regions,selected,compositions=_CONTEXTS[key]
  context=constructor._context(bridge)
  if camera_id not in context['cameras']:raise ValueError('Unknown calibrated camera.')
  if camera_id not in compositions:
   compositions[camera_id]=constructor._compose_camera(bridge=bridge,policy=policy,camera_id=camera_id,human=human.get(camera_id,[]),region_by_observation=regions)
   while len(compositions)>EXPORT_PREVIEW_PREVIEW_CAMERA_LEN_COMPOSITIONS_THRESHOLD:compositions.popitem(last=False)
  compositions.move_to_end(camera_id);composition=compositions[camera_id]
  semantic=np.zeros(composition.foreground.shape,np.uint8);semantic[composition.ignore]=255;semantic[composition.foreground]=1
  tiles=[]
  for x,y in (fixed_grid_origins(semantic.shape,constructor.configuration.settings['tiling']) if include_tiles else []):
   if tile_box is not None:
    tiling=constructor.configuration.settings['tiling']
    if not(x<tile_box[1,0] and x+int(tiling['width'])>tile_box[0,0] and y<tile_box[1,1] and y+int(tiling['height'])>tile_box[0,1]):continue
   row=final_tile(constructor,composition,policy,x,y)
   if camera_id not in selected:row.update(status='omitted',reason='camera_not_nominated_by_stage')
   tiles.append(row)
  payload=state.camera(job_id,camera_id);decisions=[]
  mappings=camera_mappings(job,camera_id,payload,variant)
  if variant!='A':
   from review_revision import overlay_mappings
   mappings=overlay_mappings(job,camera_id,mappings,payload)
  for tile in tiles:
   from shapely.geometry import box,Polygon
   from shapely.affinity import translate
   from shapely import union_all,make_valid
   cropped={name:[{**row,'region':translate(row['region'].intersection(box(tile['x'],tile['y'],tile['x']+tile['width'],tile['y']+tile['height'])),xoff=-tile['x'],yoff=-tile['y'])} for row in mappings[name]] for name in ('combined','individuals','originals')}
   cropped['legacyCombined']=mappings['legacyCombined']
   # Keep explicit cropped-fragment rejects, never mask/vector differences.
   rejected={d['region_id'] for d in tile['decisions'] if d.get('tile_verdict')=='ignore_255'}
   for row in cropped['combined']:
    if row['groupId'] in rejected:row['qualityStatus']='ignored'
   apply_export_vectors(cropped,tile['labels'],[{'groupId':r['groupId']} for r in tile['exportLabels']],tile['width'],tile['height'],ignore_mask=tile.pop('ignoreMask'))
   tile_layers=serialize_mappings(cropped)
   tile['mappings']=tile_layers
  mappings=apply_export_vectors(mappings,composition.label_rows,composition.instances,semantic.shape[1],semantic.shape[0],ignore_mask=composition.ignore)
  for candidate in payload.get('candidates',[]):
   for component in candidate.get('components',[]):
    decision=component.get('decision',{})
    mask=component.get('physical_mask_rle') or component.get('mask_rle');footprint=[]
    decisions.append({'region':candidate['region_id'],'component':component.get('component_id'),'status':decision.get('status'),'reasons':decision.get('reason_codes',[]),'footprint':footprint})
  for failure in composition.format_failures:
   decisions.append({'region':failure['instance_id'].split('::')[0],'component':failure.get('component_index'),
                     'status':'reject_polygon_export','reasons':[failure['reason_code']],'footprint':[]})
  result={'schema':'labell3d.exact-export-preview.v1','job':job.name,'cameraId':camera_id,'variant':variant,'signature':sig,'full':vector_layers(semantic),'mappings':serialize_mappings(mappings),'tiles':tiles,'qualityDecisions':decisions,'groupQuality':group_quality_summary(mappings,decisions),'vectorFailures':composition.format_failures,'frameWarnings':payload.get('unresolved_meaningful_components',[]),'width':semantic.shape[1],'height':semantic.shape[0],'exported':False,'split':'pending_final_identity_and_leakage_audit','note':'Exact constructor preview, saved thresholds. Grid and final masks match this export stage; mixed train/validation release remains paused.'}
  atomic_json(file,result);return result


def group_quality_summary(mappings,decisions):
 """One decision per group/view, retaining local failed regions and provenance."""
 result={}
 for row in mappings['combined']:
  item=result.setdefault(row['groupId'],{'groupId':row['groupId'],'acceptedAreaPx2':0.,'ignoredAreaPx2':0.,'sourceIds':[],'reasons':[]})
  item['acceptedAreaPx2' if row['qualityStatus']=='accepted' else 'ignoredAreaPx2']+=row['region'].area
 for row in [*mappings['individuals'],*mappings['originals']]:
  # Polygon conversion/overlap can omit an otherwise accepted instance. Its
  # provenance still exists; it must not crash every overlay in this image or
  # be misreported as a quality ignore region.
  item=result.setdefault(row['groupId'],{'groupId':row['groupId'],'acceptedAreaPx2':0.,'ignoredAreaPx2':0.,'sourceIds':[],'reasons':[]})
  for rid in row.get('sourceIds',[]):
   if rid not in item['sourceIds']:item['sourceIds'].append(rid)
 for item in result.values():
  item['status']='mixed' if item['acceptedAreaPx2'] and item['ignoredAreaPx2'] else 'accepted' if item['acceptedAreaPx2'] else 'ignored' if item['ignoredAreaPx2'] else 'omitted'
  item['reasons']=sorted({reason for d in decisions if d['region'] in item['sourceIds'] for reason in d['reasons']})
 return list(result.values())
