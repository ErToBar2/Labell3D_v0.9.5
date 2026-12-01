"""Exact physical-area and exhaustive image-observation metrics; no split selection."""
from pathlib import Path
import sys,os,json,csv,time,collections,math,argparse,hashlib

# Module parameters. Explicit configuration overrides take precedence.
ENRICH_BRIDGE_METRICS_DEFAULT_PROCESSING_READY = False
ENRICH_BRIDGE_METRICS_IMAGE_VALUES_COUNT_STATS_SETTING = 8
ENRICH_BRIDGE_METRICS_IMAGE_VALUES_Q_SETTING = 0.05
ENRICH_BRIDGE_METRICS_IMAGE_VALUES_Q_SETTING_2 = 0.25
ENRICH_BRIDGE_METRICS_IMAGE_VALUES_Q_SETTING_3 = 0.5
ENRICH_BRIDGE_METRICS_IMAGE_VALUES_Q_SETTING_4 = 0.75
ENRICH_BRIDGE_METRICS_IMAGE_VALUES_Q_SETTING_5 = 0.95
ENRICH_BRIDGE_METRICS_DEFAULT_DARK_FRACTION_005 = 0.05
ENRICH_BRIDGE_METRICS_DEFAULT_BRIGHT_FRACTION_095 = 0.95
ENRICH_BRIDGE_METRICS_DEFAULT_UNRESOLVED_MEANINGFUL_COMPONENTS = 0

ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'local'));sys.path.insert(0,str(ROOT/'engine/src'));os.environ['ANNOTATION_REPROJECTION_ROOT']=str(ROOT/'engine')
import numpy as np
import cv2
from PIL import Image
from shapely.geometry import Polygon
from annotation_reprojection.config import load_configuration
from annotation_reprojection.robust_pipeline import _mesh_cache
from annotation_reprojection.inputs import load_cameras,load_polygon_labels
from annotation_reprojection.fast_pipeline import _exact_fallback_fragments_for_face
from annotation_reprojection.surface_paint import fragment_world_vertices,triangulate_fragment
from annotation_reprojection.implicit_union import _valid_polygonal_coverage,_polygon_parts
from annotation_reprojection.rle import decode_binary_mask_roi
from annotation_reprojection.learnability import target_mask_feature_metrics_rgb
from project import read_json,atomic_json,sha
from run_metrics import numeric,distribution
import yaml
cv2.setNumThreads(2)

def writecsv(path,rows,fields=None):
 rows=list(rows);fields=fields or sorted({k for r in rows for k in r})
 with Path(path).open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v,separators=(',',':')) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})

def face_geometry(record,label,camera,mesh,settings,face_ids):
 cover={};vertices=[]
 for face in face_ids:
  triangle=np.asarray(mesh.positions[mesh.faces[face]],np.float64)+mesh.origin_world
  fragments=_exact_fallback_fragments_for_face(int(face),mesh=mesh,camera=camera,label=label,tolerance_px=settings['maximum_roundtrip_error_px'],maximum_depth=settings['maximum_distortion_subdivision_depth'],edge_precision=settings['shared_edge_parameter_precision'])
  polygons=[]
  for frag in fragments:
   polygons.append(Polygon([(v[0],v[1]) for v in frag.barycentric_vertices]))
   world=fragment_world_vertices(frag,triangle)
   for indices in triangulate_fragment(frag):vertices.extend(world[list(indices)].reshape(-1).tolist())
  if polygons:cover[int(face)]=_valid_polygonal_coverage(polygons)
 return cover,vertices

def physical_stats(cover,mesh):
 area=0.;moment=np.zeros(3);minimum=np.full(3,np.inf);maximum=-minimum
 for face,poly in cover.items():
  tri=np.asarray(mesh.positions[mesh.faces[face]],np.float64)+mesh.origin_world
  scale=float(np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0])))
  mass=float(poly.area)*scale
  if mass<=0:continue
  c=poly.centroid;point=np.array([c.x,c.y,1-c.x-c.y])@tri;area+=mass;moment+=mass*point
  for part in _polygon_parts(poly):
   uv=np.asarray(part.exterior.coords);xyz=np.c_[uv,1-uv.sum(1)]@tri;minimum=np.minimum(minimum,xyz.min(0));maximum=np.maximum(maximum,xyz.max(0))
 return {'area_m2':area,'centroid_world':(moment/area).tolist() if area>0 else None,'bounds_world':[minimum.tolist(),maximum.tolist()] if area>0 else None,'painted_faces':len(cover),'area_method':'union of exact source-polygon clips on each mesh face; physical face area weighting'}

def image_values(rgb,x,y,mask):
 h,w=mask.shape;roi=rgb[y:y+h,x:x+w]
 if roi.shape[:2]!=mask.shape:raise ValueError('ROI outside calibrated image')
 m=mask.astype(bool);n=int(m.sum())
 if not n:return {'area_px':0,'measurement_status':'empty_mask'}
 luminance=cv2.transform(roi.astype(np.float32)/255,np.array([[.2126,.7152,.0722]],np.float32))
 values=luminance[m];gradient=cv2.magnitude(cv2.Sobel(luminance,cv2.CV_32F,1,0),cv2.Sobel(luminance,cv2.CV_32F,0,1));lap=cv2.Laplacian(luminance,cv2.CV_32F)
 ys,xs=np.where(m);q=np.quantile(values,[ENRICH_BRIDGE_METRICS_IMAGE_VALUES_Q_SETTING,ENRICH_BRIDGE_METRICS_IMAGE_VALUES_Q_SETTING_2,ENRICH_BRIDGE_METRICS_IMAGE_VALUES_Q_SETTING_3,ENRICH_BRIDGE_METRICS_IMAGE_VALUES_Q_SETTING_4,ENRICH_BRIDGE_METRICS_IMAGE_VALUES_Q_SETTING_5]);count,_,stats,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),ENRICH_BRIDGE_METRICS_IMAGE_VALUES_COUNT_STATS_SETTING)
 return {'measurement_status':'measured_all_foreground_pixels','area_px':n,'bbox_width_px':int(xs.max()-xs.min()+1),'bbox_height_px':int(ys.max()-ys.min()+1),'foreground_fraction_of_bbox':float(n/((xs.max()-xs.min()+1)*(ys.max()-ys.min()+1))),'components_2d':count-1,'largest_component_fraction':float(stats[1:,cv2.CC_STAT_AREA].max()/n),'luminance_mean':float(values.mean()),'luminance_std':float(values.std()),'luminance_min':float(values.min()),'luminance_p05':float(q[0]),'luminance_p25':float(q[1]),'luminance_median':float(q[2]),'luminance_p75':float(q[3]),'luminance_p95':float(q[4]),'luminance_max':float(values.max()),'dark_fraction_005':float((values<ENRICH_BRIDGE_METRICS_DEFAULT_DARK_FRACTION_005).mean()),'bright_fraction_095':float((values>ENRICH_BRIDGE_METRICS_DEFAULT_BRIGHT_FRACTION_095).mean()),'gradient_magnitude_mean':float(gradient[m].mean()),'laplacian_variance':float(lap[m].var())}

def manual_roi(label):
 v=np.asarray(label.pixel_vertices,float);x=max(0,int(np.floor(v[:,0].min())));y=max(0,int(np.floor(v[:,1].min())));r=min(label.image_width,int(np.ceil(v[:,0].max()))+1);b=min(label.image_height,int(np.ceil(v[:,1].max()))+1)
 mask=np.zeros((b-y,r-x),np.uint8);cv2.fillPoly(mask,[np.rint(v-[x,y]).astype(np.int32)],1)
 return x,y,mask

def unregistered_metrics(project):
 from types import SimpleNamespace
 if not (project/'original-inputs.json').exists():return []
 entries=read_json(project/'original-inputs.json').get('unregisteredAnnotations',[])
 if not entries:return []
 assets=read_json(project/'project.labell3d.json')['assets'];image_root=Path(assets['image_root'])
 if not image_root.is_absolute():image_root=project/image_root
 stems={Path(e['file']).stem.casefold() for e in entries};matches=collections.defaultdict(list)
 for path in image_root.rglob('*'):
  if path.is_file() and path.suffix.lower() in ['.jpg','.jpeg','.png','.tif','.tiff'] and path.stem.casefold() in stems:matches[path.stem.casefold()].append(path)
 rows=[]
 for e in entries:
  path=Path(e['file']);line=path.read_text(encoding='utf-8-sig').splitlines()[e['line']-1];fields=line.split();vertices=np.array(list(map(float,fields[1:]))).reshape(-1,2)
  row={**e,'label_sha256':hashlib.sha256(line.encode()).hexdigest(),'source_id':'uncalibrated_'+hashlib.sha256((str(path)+'|'+str(e['line'])+'|'+line).encode()).hexdigest()[:24],'camera_id':path.stem,'geometry_status':'no_registered_camera','area_m2':None,'split_constraint':'validation only; no projection fabricated','normalized_polygon_area':float(Polygon(vertices).area)}
  found=matches[path.stem.casefold()]
  if len(found)==1:
   with Image.open(found[0]) as opened:rgb=np.asarray(opened.convert('RGB'))
   h,w=rgb.shape[:2];label=SimpleNamespace(pixel_vertices=vertices*[w,h],image_width=w,image_height=h);x,y,mask=manual_roi(label)
   row.update(image_path=str(found[0]),image_sha256=sha(found[0]),image_width=w,image_height=h,original_polygon_area_px2=float(Polygon(label.pixel_vertices).area),image_metrics=image_values(rgb,x,y,mask))
  else:row.update(image_status='missing' if not found else 'ambiguous',image_matches=[str(x) for x in found])
  rows.append(row)
 return rows

def enrich(bridge,job,processing_ready=ENRICH_BRIDGE_METRICS_DEFAULT_PROCESSING_READY):
 job=Path(job);project=job.parent.parent;dest=job/'metrics/complete';dest.mkdir(parents=True,exist_ok=True)
 result=read_json(job/'result.json');assert processing_ready or read_json(job/'status.json')['status']=='complete'
 signature={'script_sha256':sha(Path(__file__)),'native_support_implementation_sha256':sha(OUT/'native_surface_guard.py'),'result_sha256':sha(job/'result.json'),'geometry_groups_sha256':sha(job/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json'),'input_files':{f:sha(job/f) for f in ['config/paths.yaml','config/pipeline.yaml','config/quality.yaml','inputs/cameras.csv','processing/runs/surface/input_manifest.json']}}
 if (dest/'complete.json').exists():
  assert read_json(dest/'complete.json')['signature']==signature
  print(bridge+' complete metric inventory already verified',flush=True);return
 unregistered=unregistered_metrics(project);atomic_json(dest/'unregistered_2d_labels.json',unregistered)
 config=load_configuration(job/'config/paths.yaml',job/'config/pipeline.yaml');mesh=_mesh_cache(config);cameras={c.camera_id:c for c in load_cameras(config.paths.camera_csv,config.paths.image_root)}
 labels={l.region_id:l for l in load_polygon_labels(config.paths.mapping_gt_root,{k.casefold():(c.width,c.height) for k,c in cameras.items()})};settings=config.pipeline['source_surface'];quality=yaml.safe_load((job/'config/quality.yaml').read_text(encoding='utf-8'))
 surface=job/'processing/runs/surface';spatial=job/'processing/runs/spatial';grouping=read_json(surface/'labell3d_clean_surface_overlap_groups.json');aliases=grouping['aliases']
 sources={};group_faces=collections.defaultdict(lambda:collections.defaultdict(list));group_geometric_faces=collections.defaultdict(lambda:collections.defaultdict(list));group_native_faces=collections.defaultdict(lambda:collections.defaultdict(list));raw_sources={}
 for path in sorted((surface/'checkpoints/implicit_surface_evidence').glob('*.json')):
  for rec in read_json(path)['payload']['labels']:raw_sources[rec['label']['region_id']]=rec
 from native_surface_guard import native_source_faces
 native=native_source_faces(bridge,job)
 for i,path in enumerate(sorted((surface/'checkpoints/labell3d_clean_surface').glob('*.json'))):
  record=read_json(path)['payload'];rid=record['label']['region_id'];label=labels[rid];camera=cameras[record['source_camera_id']];gid=aliases.get(rid,rid)
  cache=dest/'sources'/f'{rid}.json';cache.parent.mkdir(exist_ok=True)
  cover,vertices=face_geometry(record,label,camera,mesh,settings,record.get('accepted_face_ids',[]));physical=physical_stats(cover,mesh)
  for face,poly in cover.items():group_faces[gid][face].append(poly)
  geomfaces=raw_sources[rid].get('geometry_association',{}).get('geometric_face_ids',[])
  if set(geomfaces)==set(record.get('accepted_face_ids',[])):location=physical;diagnostic=cover
  else:
   diagnostic,_=face_geometry(record,label,camera,mesh,settings,geomfaces);location=physical_stats(diagnostic,mesh)
  for face,poly in diagnostic.items():group_geometric_faces[gid][face].append(poly)
  nativefaces=native[rid]['native_mesh_face_ids']
  if set(nativefaces)==set(geomfaces):native_cover=diagnostic;native_physical=location
  else:
   native_cover,_=face_geometry(record,label,camera,mesh,settings,nativefaces);native_physical=physical_stats(native_cover,mesh)
  for face,poly in native_cover.items():group_native_faces[gid][face].append(poly)
  source={'bridge':bridge,'source_id':rid,'group_id':gid,'source_camera_id':camera.camera_id,'source_file':str(label.source_file),'source_line_number':label.source_line_number,'source_line_sha256':label.source_line_sha256,'class_id':label.class_id,'original_polygon_area_px2':float(Polygon(label.pixel_vertices).area),'image_path':str(camera.image_path),'image_width':camera.width,'image_height':camera.height,'accepted_surface':physical,'geometric_location':location,'native_original_surface':native_physical,'native_original_pixel_coverage':{k:v for k,v in native[rid].items() if k not in ['native_mesh_face_ids','source_id','camera_id']},'geometry_status':'located' if max(location['area_m2'],native_physical['area_m2'])>0 else 'unlocated','source_status':record.get('filtered_status'),'source_reason_codes':record.get('filtered_reason_codes',[]),'source_geometry_metrics':record.get('source_metrics',{}),'source_clusters':record.get('source_surface_clusters',[]),'source_components':record.get('evidence_components',[])}
  source['native_original_pixel_coverage']['mesh_covered_fraction']=1-source['native_original_pixel_coverage']['original_pixels_without_mesh']/max(source['native_original_pixel_coverage']['native_original_pixels'],1)
  source['original_camera_distance_to_native_centroid_m']=float(np.linalg.norm(camera.center_world-np.asarray(native_physical['centroid_world']))) if native_physical['centroid_world'] is not None else None
  sources[rid]=source;atomic_json(cache,source)
  atomic_json(job/'review-geometry'/f'{rid}.json',{'vertices':vertices,'sourceSHA256':sha(path),'sourceCamera':camera.camera_id,'policy':'accepted faces, exact source-polygon clipping, 0.25px tolerance'})
  if i%25==0:print(bridge+' exact surfaces '+str(i+1)+'/'+str(len(labels)),flush=True)
 groups=[]
 for gid,members in grouping['groups'].items():
  union={face:_valid_polygonal_coverage(polys) for face,polys in group_faces[gid].items()};physical=physical_stats(union,mesh);geometric=physical_stats({face:_valid_polygonal_coverage(polys) for face,polys in group_geometric_faces[gid].items()},mesh);native_physical=physical_stats({face:_valid_polygonal_coverage(polys) for face,polys in group_native_faces[gid].items()},mesh)
  located=[sources[r]['geometric_location'] for r in members if sources[r]['geometric_location']['bounds_world'] is not None]
  if native_physical['bounds_world'] is not None:located.append(native_physical)
  bounds=[np.min([x['bounds_world'][0] for x in located],axis=0).tolist(),np.max([x['bounds_world'][1] for x in located],axis=0).tolist()] if located else None
  groups.append({'bridge':bridge,'group_id':gid,'members':members,'source_cameras':sorted({sources[r]['source_camera_id'] for r in members}),'source_count':len(members),'physical_surface':physical,'geometric_surface':geometric,'native_original_surface':native_physical,'surface_area_interpretation':'physical_surface is accepted projection support; geometric_surface includes pipeline geometric associations; native_original_surface uses every original label pixel before erosion or appearance gates','location_bounds_world':bounds,'location_status':'located' if bounds else 'unlocated','identity_status':'automatic_surface_continuity_unreviewed','grouping_rule':grouping['rule']})
 atomic_json(dest/'groups.json',groups);del group_faces,group_geometric_faces,group_native_faces
 observations=dest/'observations.jsonl';camera_rows=[];samples=collections.defaultdict(list);totals=collections.Counter();keys=collections.defaultdict(set);stage_counts=collections.Counter();instance_samples=collections.defaultdict(list);instance_totals=collections.Counter();obs_count=0;projected_count=0;source_count=0
 source_by_camera=collections.defaultdict(list)
 for rid,source in sources.items():source_by_camera[source['source_camera_id']].append(rid)
 def emit(stream,row):
  nonlocal obs_count
  stream.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n');obs_count+=1
  stage=row['stage'];stage_counts[stage]+=1;values=numeric(row['metrics']);owners=row['group_ids']
  for key,value in values.items():
   if key.endswith('gsd_m_per_px') and value is not None and value<=0:values[key]=None
  for rid in row.get('source_ids',([row['source_id']] if row.get('source_id') else [])):
   instance_totals[(rid,stage)]+=1
   for key,value in values.items():
    if value is not None:instance_samples[(rid,stage,key)].append(value)
  for gid in owners:
   totals[(gid,stage)]+=1;keys[stage].update(values)
   for key,value in values.items():
    if key.endswith('gsd_m_per_px') and value is not None and value<=0:value=None
    if value is not None:samples[(gid,stage,key)].append(value)
 with observations.open('w',encoding='utf-8') as stream:
  for rid,source in sources.items():
   emit(stream,{'bridge':bridge,'observation_id':'source_geometry/'+rid,'source_id':rid,'group_ids':[source['group_id']],'stage':'source_geometry','camera_id':source['source_camera_id'],'metrics':raw_sources[rid].get('source_metrics',{}),'quality_status':source['source_status']})
   emit(stream,{'bridge':bridge,'observation_id':'native_original_geometry/'+rid,'source_id':rid,'group_ids':[source['group_id']],'stage':'native_original_geometry','camera_id':source['source_camera_id'],'metrics':{'accepted_area_m2':source['accepted_surface']['area_m2'],'pipeline_geometric_area_m2':source['geometric_location']['area_m2'],'native_original_area_m2':source['native_original_surface']['area_m2'],'camera_distance_m':source['original_camera_distance_to_native_centroid_m'],**source['native_original_pixel_coverage']},'quality_status':'descriptive_geometry_before_quality'})
   quality_path=spatial/'checkpoints/source_learnability'/f'{rid}.json'
   if not quality_path.exists():raise RuntimeError('Missing source quality checkpoint: '+rid)
   quality_record=read_json(quality_path)['payload']
   emit(stream,{'bridge':bridge,'observation_id':'source_quality/'+rid,'source_id':rid,'group_ids':[source['group_id']],'stage':'source_quality','camera_id':source['source_camera_id'],'metrics':quality_record.get('metrics',{}),'quality_status':quality_record['source_status']})
  for n,(cid,camera) in enumerate(cameras.items()):
   rawfile=surface/'checkpoints/candidate_store'/f'{cid}.json';qualityfile=spatial/'checkpoints/candidate_learnability'/f'{cid}.json'
   if not rawfile.exists() or not qualityfile.exists():raise RuntimeError('Missing camera coverage checkpoint: '+cid)
   raw=read_json(rawfile)['payload'];evaluated=read_json(qualityfile)['payload'];lookup={(c['region_id'],x['component_id']):x for c in evaluated.get('candidates',[]) for x in c.get('components',[])}
   components=[(c,x) for c in raw.get('candidates',[]) for x in c.get('components',[])];rgb=None
   # Every camera is inventoried and hashed; every available label footprint is measured.
   image_hash=sha(camera.image_path)
   if components or evaluated.get('candidates') or cid in source_by_camera:
    with Image.open(camera.image_path) as opened:rgb=np.asarray(opened.convert('RGB'))
    assert rgb.shape[:2]==(camera.height,camera.width)
   measured=0
   for rid in source_by_camera.get(cid,[]):
    x,y,mask=manual_roi(labels[rid]);metrics=image_values(rgb,x,y,mask);sources[rid]['image_metrics']=metrics;sources[rid]['image_sha256']=image_hash
    atomic_json(dest/'sources'/f'{rid}.json',sources[rid]);emit(stream,{'bridge':bridge,'observation_id':'manual/'+rid,'source_id':rid,'group_ids':[aliases.get(rid,rid)],'stage':'original_manual','camera_id':cid,'image_path':str(camera.image_path),'image_sha256':image_hash,'metrics':metrics,'quality_status':sources[rid]['source_status']});source_count+=1
   for candidate,component in components:
    rle=component.get('mask_rle');rid=candidate['region_id'];owner_sources=sorted(set(candidate.get('semantic_owner_region_ids') or [rid]));gids=sorted({aliases.get(r,r) for r in (candidate.get('semantic_owner_region_ids') or [rid]) if aliases.get(r,r) in grouping['groups']});q=lookup.get((rid,component['component_id']),{});decision=q.get('decision',{})
    metric={'geometry':component.get('geometry_metrics',{}),'capture_appearance':component.get('appearance_metrics',{})}
    if rle:
     mask,shape,(x,y)=decode_binary_mask_roi(rle);metric['physical_image']=image_values(rgb,x,y,mask)
     # Compute descriptive P3 features even when the decision short-circuited.
     # This does not change the frozen quality verdict or promote rejected regions.
     metric['p3_descriptive_features']=target_mask_feature_metrics_rgb(rle,rgb,quality);measured+=1
    emit(stream,{'bridge':bridge,'observation_id':f'projected/{cid}/{rid}/{component["component_id"]}','source_id':None,'source_ids':owner_sources,'measurement_ownership':'captured component; shared union if multiple semantic owners','group_ids':gids,'stage':'all_captured_projections','camera_id':cid,'image_path':str(camera.image_path),'image_sha256':image_hash,'region_id':rid,'component_id':component['component_id'],'metrics':metric,'quality_status':decision.get('status','no_matching_quality_component'),'quality_reason_codes':decision.get('reason_codes',[]),'quality_checkpoint':str(qualityfile.relative_to(job)),'capture_checkpoint':str(rawfile.relative_to(job)),'descriptive_only':True});projected_count+=1
   # Quality stages may merge or split physical captures; retain their actual
   # component observations separately rather than forcing a one-to-one join.
   for candidate in evaluated.get('candidates',[]):
    rid=candidate['region_id'];owners=sorted(set(candidate.get('semantic_owner_region_ids') or [rid]));gids=sorted({aliases.get(r,r) for r in owners if aliases.get(r,r) in grouping['groups']})
    for component in candidate.get('components',[]):
     decision=component.get('decision',{});metric={k:decision.get(k,{}) for k in ['geometry_metrics','appearance_metrics']};rle=component.get('mask_rle') or component.get('annotation_mask_rle')
     if rle:
      mask,shape,(x,y)=decode_binary_mask_roi(rle);metric['physical_image']=image_values(rgb,x,y,mask)
     emit(stream,{'bridge':bridge,'observation_id':f'quality/{cid}/{rid}/{component["component_id"]}','source_ids':owners,'group_ids':gids,'stage':'quality_evaluated_projections','camera_id':cid,'image_path':str(camera.image_path),'image_sha256':image_hash,'region_id':rid,'component_id':component['component_id'],'metrics':metric,'quality_status':decision.get('status','unmeasured'),'quality_reason_codes':decision.get('reason_codes',[]),'quality_checkpoint':str(qualityfile.relative_to(job)),'measurement_ownership':'Actual quality-stage components; merged/split masks are separate from raw capture components'})
   camera_rows.append({'bridge':bridge,'camera_id':cid,'image_path':str(camera.image_path),'image_sha256':image_hash,'width':camera.width,'height':camera.height,'source_labels':len(source_by_camera.get(cid,[])),'captured_candidates':len(raw.get('candidates',[])),'captured_components':len(components),'measured_components':measured,'quality_candidates':len(evaluated.get('candidates',[])),'capture_checkpoint_sha256':sha(rawfile),'quality_checkpoint_sha256':sha(qualityfile),'camera_center_world':camera.center_world.tolist(),'camera_status':evaluated.get('camera_status'),'unresolved_meaningful_components':evaluated.get('unresolved_meaningful_components',ENRICH_BRIDGE_METRICS_DEFAULT_UNRESOLVED_MEANINGFUL_COMPONENTS)})
   if n%100==0:atomic_json(dest/'progress.json',{'status':'measuring_images','completed':n+1,'total':len(cameras),'observations':obs_count,'updatedAt':time.time()});print(bridge+' image metrics '+str(n+1)+'/'+str(len(cameras)),flush=True)
 writecsv(dest/'cameras.csv',camera_rows)
 writecsv(dest/'source_instances.csv',[{k:v for k,v in row.items() if k not in ['source_clusters','source_components']} for row in sources.values()])
 writecsv(dest/'instance_distributions.csv',({'source_id':rid,'group_id':aliases.get(rid,rid),'stage':stage,'metric':key,**distribution(instance_samples[(rid,stage,key)],total)} for (rid,stage),total in sorted(instance_totals.items()) for key in sorted(keys[stage])))
 writecsv(dest/'group_distributions.csv',({'group_id':gid,'stage':stage,'metric':key,**distribution(samples[(gid,stage,key)],total)} for (gid,stage),total in sorted(totals.items()) for key in sorted(keys[stage])))
 summary={'schema':'labell3d.complete-metrics.v2','bridge':bridge,'signature':signature,'observation_stages':dict(stage_counts), 'source_instances':len(sources),'original_manual_observations':source_count,'automatic_groups':len(groups),'registered_cameras':len(cameras),'camera_checkpoints_verified':len(camera_rows),'captured_projection_components':projected_count,'observations':obs_count,'unlocated_source_instances':sum(s['geometry_status']=='unlocated' for s in sources.values()),'scope':'All registered cameras inventoried and hashed; every original label and every captured projected mask measured. No sampled frames. Invisible/uncaptured damage has no fictitious 2D metric.','area_policy':'Exact union on mesh triangles; source areas are not added to represent physical group area. Geometric association is separate from accepted projection support.','photometry_policy':'All foreground pixels, full-resolution RGB. Descriptive P3 features are computed regardless of frozen quality rejection; expensive spatial matcher diagnostics remain those of the audited policy and may explicitly be unavailable.','identity_policy':'Source instances and automatic surface-continuity groups are retained separately. No physical-identity manual review is claimed.','unregistered_annotations':unregistered,'geometry_cache':{'root':str(mesh.root),'mesh_sha256':mesh.mesh_sha256,'positions_sha256':sha(mesh.root/'positions.npy'),'faces_sha256':sha(mesh.root/'faces.npy')},'metric_files_sha256':{name:sha(dest/name) for name in ['groups.json','source_instances.csv','cameras.csv','observations.jsonl','instance_distributions.csv','group_distributions.csv','unregistered_2d_labels.json','native-original-support/inventory.json']},'completedAt':time.time()}
 atomic_json(dest/'metric-catalog.json',{'schema':'labell3d.metric-catalog.v1','measurement_levels':['source manual polygon','source 3D surface instance','automatic surface-continuity group','camera projection component'],'statistics':['n_valid','n_missing','mean','std_population','min','p25','median','p75','max'],'missing_policy':'Null/unavailable is excluded from summary statistics, counted as n_missing; GSD <= 0 is unavailable. No-projection is not zero-valued image evidence.','units':{'area_px':'foreground pixel count','original_polygon_area_px2':'continuous polygon area in pixel squared','area_m2':'mesh square metres','geometry.gsd_m_per_px':'metres/pixel','geometry.camera_distance_m':'metres','physical_image.luminance_*':'linear weighted values of sRGB channels scaled to [0,1]; no gamma linearization','physical_image.laplacian_variance':'variance of 3x3 OpenCV Laplacian of weighted sRGB','geometry.incidence_*':'cosine incidence','*_fraction':'unitless proportion','*_px':'pixels'},'aggregation':'Unweighted observations/components. Repeated images are linked, not independent replicates. Group physical area is an exact mesh-surface union; it is not the sum of observed areas. Shared semantic-owner union observations remain marked shared.','group_identity':'Surface-continuity groups are automatic hypotheses; split constraints will also cover weaker/shared-surface relationships.','stage_metrics':{stage:sorted(v) for stage,v in keys.items()},'sources':'All raw source/capture/quality checkpoints retained in the job alongside implementation snapshots.'});atomic_json(dest/'complete.json',summary);atomic_json(dest/'progress.json',{'status':'complete','updatedAt':time.time()})
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--bridge',required=True);ap.add_argument('--job',required=True);a=ap.parse_args();enrich(a.bridge,a.job)
