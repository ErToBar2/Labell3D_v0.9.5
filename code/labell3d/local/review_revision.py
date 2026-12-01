"""Versioned corrections to a completed run. Frozen checkpoints stay unchanged.

Geometry is a Boolean region on each original mesh face. Native first-hit
G-buffers recalculate visibility; source photographs and virtual 3D views use
the same calibrated face clipping as the processing engine.
"""
from pathlib import Path
import copy,threading,time,uuid,traceback
import numpy as np
from shapely import union_all,make_valid,intersects_xy,constrained_delaunay_triangles
from shapely.geometry import Polygon,mapping,shape
from project import read_json,atomic_json,sha
from surfaces import footprint_context
from surface_association import polygons
from annotation_reprojection.models import Camera
from annotation_reprojection.inputs import load_cameras
from annotation_reprojection.gpu_renderer import ModernGLGBufferRenderer
from annotation_reprojection.roi import camera_for_roi
from annotation_reprojection.camera import project_world_physical
from annotation_reprojection.rle import encode_binary_mask_roi
from annotation_reprojection.surface_paint import clip_face_to_label

# Module parameters. Explicit configuration overrides take precedence.
REVIEW_REVISION_DEFAULT_WIDTH = 0
REVIEW_REVISION_DEFAULT_HEIGHT = 0
REVIEW_REVISION_OPERATION_CAMERA_MAX_W_H_THRESHOLD = 20000
REVIEW_REVISION_VISIBLE_MASK_DEPTH_THRESHOLD = 0.05
REVIEW_REVISION_DEFAULT_SOURCECLASS = 1
REVIEW_REVISION_POLYGON_FACES_3_THRESHOLD = 10000
REVIEW_REVISION_POLYGON_FACES_VALUE_AREA_THRESHOLD = 1e-15
REVIEW_REVISION_OPERATION_CAMERA_EYE_SETTING = 3
REVIEW_REVISION_DEFAULT_ATOL = 0.0001


_LOCK=threading.RLock()
_RUNNING=set()

def snapshot(job):
 file=Path(job)/'review-revisions.json'
 return read_json(file) if file.exists() else {'schema':'labell3d.geometry-review.v1','groups':{}}

def document(job,gid,index=None):
 item=(index or snapshot(job))['groups'].get(gid)
 if not item:return None
 return read_json(Path(job)/'review-revisions'/item/'revision.json')

def faces_from_document(doc):return {int(f):shape(g) for f,g in doc['faces'].items()}

def vertices_for_faces(fp,faces):
 vertices=[];area=0.
 for face,region in sorted(faces.items()):
  _,tri,xy=fp.frame(face);inverse=np.linalg.inv(np.column_stack((xy[1],xy[2])))
  area+=float(region.area)
  for polygon in polygons(region):
   for part in constrained_delaunay_triangles(polygon).geoms:
    coefficients=np.asarray(part.exterior.coords)[:3]@inverse.T
    world=tri[0]+coefficients[:,:1]*(tri[1]-tri[0])+coefficients[:,1:]*(tri[2]-tri[0])
    vertices.extend(world.reshape(-1).tolist())
 return vertices,area

def operation_camera(fp,change):
 if change['kind']=='2d':
  camera=fp.cameras.get(str(change['camera']).casefold())
  if camera is None:raise ValueError('Unknown calibrated camera.')
  return camera
 view=change.get('view') or {};w=int(view.get('width',REVIEW_REVISION_DEFAULT_WIDTH));h=int(view.get('height',REVIEW_REVISION_DEFAULT_HEIGHT))
 if min(w,h)<=0 or max(w,h)>REVIEW_REVISION_OPERATION_CAMERA_MAX_W_H_THRESHOLD:raise ValueError('Invalid frozen 3D view.')
 f=h/(2*np.tan(float(view['fov'])/2));rotation=np.asarray([view['right'],[-v for v in view['up']],view['forward']],float)
 if rotation.shape!=(3,3) or not np.isfinite(rotation).all() or not np.allclose(rotation@rotation.T,np.eye(REVIEW_REVISION_OPERATION_CAMERA_EYE_SETTING),atol=REVIEW_REVISION_DEFAULT_ATOL):raise ValueError('Invalid frozen view rotation.')
 return Camera(camera_id='REVIEW_3D',image_path=None,width=w,height=h,center_world=np.asarray(view['eye'],float),world_to_camera_rotation=rotation,fx=f,fy=f,cx=w/2,cy=h/2,skew=0.,k1=0.,k2=0.,k3=0.,k4=0.,t1=0.,t2=0.)

def polygon_faces(fp,camera,points,renderer):
 import cv2
 points=np.asarray(points,float)
 if points.ndim!=2 or points.shape[1]!=2 or not 3<=len(points)<=REVIEW_REVISION_POLYGON_FACES_3_THRESHOLD or not np.isfinite(points).all():raise ValueError('Invalid polygon vertices.')
 region=Polygon(points)
 if not region.is_valid or region.area<1:raise ValueError('Use a non-crossing polygon with at least one pixel of area.')
 if np.any(points<0) or np.any(points[:,0]>camera.width) or np.any(points[:,1]>camera.height):raise ValueError('Keep vertices inside the source view.')
 lo=np.maximum(0,np.floor(points.min(axis=0)).astype(int)-2);hi=np.minimum([camera.width,camera.height],np.ceil(points.max(axis=0)).astype(int)+3)
 roi=tuple(map(int,(*lo,*hi)));buffer=renderer.render(camera_for_roi(camera,roi))
 mask=np.zeros(buffer.primitive_id.shape,np.uint8);cv2.fillPoly(mask,[np.rint(points-lo).astype(np.int32)],1)
 face_ids=np.unique(buffer.primitive_id[mask.astype(bool)]);face_ids=face_ids[face_ids>0]-1
 # Clip the polygon to the exact original triangles, preserving corners.
 from types import SimpleNamespace
 label=SimpleNamespace(pixel_vertices=tuple(map(tuple,points)),region_id='review',class_id=0,source_line_sha256='manual-review')
 faces={}
 for face in face_ids:
  ids,tri,xy=fp.frame(int(face));parts=[]
  for fragment in clip_face_to_label(triangle_world=tri,vertex_ids=tuple(map(int,ids)),face_id=int(face),camera=camera,label=label,**fp.clip_options):
   parts.append(Polygon(np.asarray(fragment.barycentric_vertices)@xy))
  if parts:
   value=make_valid(union_all(parts))
   if value.area>REVIEW_REVISION_POLYGON_FACES_VALUE_AREA_THRESHOLD:faces[int(face)]=value
 return faces

def combine_faces(base,patch,operation):
 result=dict(base)
 for face,region in patch.items():
  old=result.get(face,Polygon())
  value=make_valid(old.difference(region) if operation=='subtract' else old.union(region))
  if value.is_empty:result.pop(face,None)
  else:result[face]=value
 return result

def authored_mask(fp,members,sources,camera):
 """A corrected 2D original remains evidence even outside the available mesh."""
 import cv2
 items=[]
 for rid in members:
  source=sources.get(rid,{'camera':fp.records[rid]['source_camera_id'],'points':fp.labels[rid].pixel_vertices})
  if source['camera'].casefold()==camera.camera_id.casefold():items.append((rid,np.asarray(source['points'],float)))
 if not items:return None,[]
 points=np.concatenate([p for _,p in items]);lo=np.maximum(0,np.floor(points.min(axis=0)).astype(int));hi=np.minimum([camera.width,camera.height],np.ceil(points.max(axis=0)).astype(int)+1)
 if np.any(hi<=lo):return None,[]
 mask=np.zeros((int(hi[1]-lo[1]),int(hi[0]-lo[0])),np.uint8)
 for _,points in items:cv2.fillPoly(mask,[np.rint(points-lo).astype(np.int32)],1)
 return encode_binary_mask_roi(mask.astype(bool),image_shape=(camera.height,camera.width),offset_xy=tuple(map(int,lo))),[r for r,_ in items]

def visible_mask(fp,faces,vertices,camera,renderer):
 """Classify only first-hit pixels by their barycentrics on the original mesh."""
 if not vertices:return None
 points=np.asarray(vertices,float).reshape(-1,3)
 pixels,depth=project_world_physical(points,camera)
 good=np.isfinite(pixels).all(axis=1)&(depth>REVIEW_REVISION_VISIBLE_MASK_DEPTH_THRESHOLD)
 if not good.any():return None
 if not good.all():lo=np.array([0,0]);hi=np.array([camera.width,camera.height])
 else:
  lo=np.maximum([0,0],np.floor(pixels[good].min(axis=0)).astype(int)-8)
  hi=np.minimum([camera.width,camera.height],np.ceil(pixels[good].max(axis=0)).astype(int)+9)
 if np.any(hi<=lo):return None
 buffer=renderer.render(camera_for_roi(camera,tuple(map(int,(*lo,*hi)))))
 ids=buffer.primitive_id.astype(np.int64)-1;mask=np.zeros(ids.shape,bool)
 # Work only on faces present in the correction, never through occluding faces.
 for face in np.intersect1d(np.unique(ids),list(faces)):
  yy,xx=np.where(ids==face);_,_,xy=fp.frame(int(face));local=buffer.barycentric[yy,xx]@xy
  mask[yy,xx]=intersects_xy(faces[int(face)],local[:,0],local[:,1])
 if not mask.any():return None
 yy,xx=np.where(mask);x0,x1,y0,y1=xx.min(),xx.max()+1,yy.min(),yy.max()+1
 return encode_binary_mask_roi(mask[y0:y1,x0:x1],image_shape=(camera.height,camera.width),offset_xy=(int(lo[0]+x0),int(lo[1]+y0)))

def status(job):
 file=Path(job)/'review-revision-status.json'
 return read_json(file) if file.exists() else {'status':'idle'}

def undo(state,job_id,gid):
 from review_groups import group_views
 job=state.processing_job(job_id)
 with _LOCK,state.lock:
  if str(job) in _RUNNING:raise ValueError('Wait for geometry recalculation to finish.')
  index=snapshot(job);doc=document(job,gid,index)
  if not doc:raise ValueError('This group has no correction to undo.')
  cameras={v['cameraId'] for v in doc['views']}
  if doc.get('parent'):index['groups'][gid]=doc['parent']
  else:index['groups'].pop(gid,None)
  atomic_json(job/'review-revisions.json',index)
  from view_review import drop_group
  drop_group(job,gid)
  cameras.update(v['cameraId'] for v in group_views(job,gid)['views'])
  reviews=state.project.data.setdefault('reviews',{});prefix=job.name+'/'
  for key in list(reviews):
   if key==prefix+'groups/'+gid or any(key.startswith(prefix+c+'/') for c in cameras):reviews.pop(key,None)
  atomic_json(job/'review-decisions.json',{'reviews':reviews});state.project.save()
  atomic_json(job/'split/STALE.json',{'reason':'manual_geometry_revision_undone'})
  return {'reviews':reviews,'group':gid}

def start(state,job_id,change):
 from review_groups import identity_groups
 job=state.processing_job(job_id);gid=change.get('group');members=identity_groups(job).get(gid)
 if not members:raise ValueError('Select an existing saved damage group.')
 if change.get('operation') not in ('replace','add','subtract') or change.get('kind') not in ('2d','3d'):raise ValueError('Invalid correction operation.')
 if change['operation']=='replace' and change.get('member') not in members:raise ValueError('Select an original member to edit.')
 with _LOCK:
  if str(job) in _RUNNING:raise ValueError('Wait for the current geometry revision to finish.')
  _RUNNING.add(str(job));atomic_json(job/'review-revision-status.json',{'status':'running','stage':'Build corrected surface','percent':0})
 from types import SimpleNamespace
 owner=SimpleNamespace(project=state.project,lock=state.lock)
 def work():
  try:build(owner,job,copy.deepcopy(change),members)
  except Exception as error:
   atomic_json(job/'review-revision-status.json',{'status':'failed','error':str(error),'traceback':traceback.format_exc()})
  finally:
   with _LOCK:_RUNNING.discard(str(job))
 threading.Thread(target=work,daemon=True,name='geometry-review-revision').start()
 return {'status':'running'}

def build(state,job,change,members):
 from review_groups import group_views
 old_views=group_views(job,change['group'])['views']
 root=Path(job)/'processing/runs/surface/checkpoints'
 units=read_json(root/'labell3d_clean_surface.manifest.json')['units']
 for unit in units:
  if Path(unit['name']).stem in members and sha(root/'labell3d_clean_surface'/unit['name'])!=unit['sha256']:raise ValueError('Source checkpoint integrity failed.')
 fp=footprint_context(job);gid=change['group'];index=snapshot(job);previous=document(job,gid,index)
 renderer=ModernGLGBufferRenderer(fp.mesh.positions,fp.mesh.faces,fp.mesh.origin_world)
 try:
  sources=copy.deepcopy(previous.get('sources',{})) if previous else {}
  patches=copy.deepcopy(previous.get('patches',[])) if previous else []
  camera=operation_camera(fp,change);patch=polygon_faces(fp,camera,change['points'],renderer)
  if not patch and change['operation']!='replace':raise ValueError('The correction does not touch visible mesh surface.')
  if change['operation']=='replace':sources[change['member']]={'camera':camera.camera_id,'points':change['points'],'faces':{str(f):mapping(g) for f,g in patch.items()}}
  else:patches.append({'operation':change['operation'],'faces':{str(f):mapping(g) for f,g in patch.items()},'view':change.get('view'),'points':change['points']})
  faces={}
  for rid in members:
   part={int(f):shape(g) for f,g in sources[rid]['faces'].items()} if rid in sources else {int(f):fp.footprint(rid,int(f)) for f in fp.records[rid].get('accepted_face_ids',[])}
   faces=combine_faces(faces,part,'add')
  for item in patches:faces=combine_faces(faces,{int(f):shape(g) for f,g in item['faces'].items()},item['operation'])
  vertices,area=vertices_for_faces(fp,faces);revision=uuid.uuid4().hex;folder=job/'review-revisions'/revision
  cameras=load_cameras(job/'inputs/cameras.csv',job/'inputs/images');views=[]
  for i,target in enumerate(cameras):
   if target.camera_id.startswith('L3D_SOURCE_'):continue
   mask=visible_mask(fp,faces,vertices,target,renderer)
   original_ids=[]
   if not patches:
    authored,original_ids=authored_mask(fp,members,sources,target)
    if authored:mask=authored
   if mask:
    from annotation_reprojection.rle import decode_binary_mask_roi
    values,_,(x,y)=decode_binary_mask_roi(mask);h,w=values.shape
    # Fresh geometry has fresh visibility. Automatic appearance evidence from
    # the old footprint cannot certify it; human decisions in D resolve it.
    metrics={};reasons=['geometry_revision_requires_manual_review']
    try:
     from PIL import Image
     from annotation_reprojection.learnability import _target_feature_metrics
     import yaml
     settings=yaml.safe_load((job/'config/quality.yaml').read_text(encoding='utf-8'))
     with Image.open(target.image_path) as image:metrics=_target_feature_metrics(mask,image,settings)
    except (OSError,ValueError):reasons.append('image_features_unavailable')
    payload={'id':gid,'members':members,'status':'ignored','reasons':reasons,'mask_rle':mask,'originalIds':original_ids,'hasOriginal':bool(original_ids),'metrics':metrics,'geometryRevision':revision}
    atomic_json(folder/'cameras'/(target.camera_id+'.json'),payload)
    views.append({'cameraId':target.camera_id,'box':[[x,y],[x+w,y+h]],'original':any(fp.records[r]['source_camera_id']==target.camera_id for r in members),'regionIds':[gid]})
   if i%10==0 or i==len(cameras)-1:atomic_json(job/'review-revision-status.json',{'status':'running','stage':f'Recalculate visibility and image features {i+1}/{len(cameras)}','percent':int(100*(i+1)/len(cameras))})
  views.sort(key=lambda r:(not r['original'],r['cameraId']))
  doc={'schema':'labell3d.geometry-revision.v1','id':revision,'group':gid,'members':members,'parent':index['groups'].get(gid),'sources':sources,'patches':patches,'faces':{str(f):mapping(g) for f,g in faces.items()},'vertices':vertices,'surfaceAreaM2':area,'views':views,'change':change,'createdAt':time.time(),'qualityPolicy':'New visible footprints require manual review; saved appearance decisions are not reused.'}
  atomic_json(folder/'revision.json',doc)
  with state.lock:
   index['groups'][gid]=revision;atomic_json(job/'review-revisions.json',index)
   from view_review import drop_group
   drop_group(job,gid)
   reviews=state.project.data.setdefault('reviews',{});prefix=job.name+'/'
   affected={v['cameraId'] for v in [*old_views,*views]}
   from review_groups import group_views
   # Invalidate every prior linked view, including those now fully occluded.
   from review_groups import view_index
   for rows in view_index(job).values():
    for view in rows:
     if set(view.get('regionIds',[])).intersection(members):affected.add(view['cameraId'])
   affected.update(fp.records[r]['source_camera_id'] for r in members)
   for key in list(reviews):
    if key==prefix+'groups/'+gid or any(key.startswith(prefix+c+'/') for c in affected) or any(key.startswith(prefix+r+'/') for r in members):reviews.pop(key,None)
   atomic_json(job/'review-decisions.json',{'reviews':reviews});state.project.save()
  atomic_json(job/'split/STALE.json',{'reason':'manual_geometry_revision','revision':revision})
  atomic_json(job/'review-revision-status.json',{'status':'complete','group':gid,'revision':revision,'views':len(views),'percent':100})
 finally:renderer.release()

def overlay_payload(job,camera,payload,index=None,view_index=None):
 index=index or snapshot(job)
 if not index['groups']:
  from view_review import overlay
  return overlay(job,camera,payload,view_index)
 result=copy.deepcopy(payload)
 for gid,revision in index['groups'].items():
  doc=document(job,gid,index);members=set(doc['members'])|{gid}
  result['candidates']=[c for c in result.get('candidates',[]) if c['region_id'] not in members]
  result['individual_candidates']=[c for c in result.get('individual_candidates',[]) if c['region_id'] not in members]
  result['group_quality']=[r for r in result.get('group_quality',[]) if r['id']!=gid]
  file=Path(job)/'review-revisions'/revision/'cameras'/(camera+'.json')
  if file.exists():
   row=read_json(file);result['group_quality'].append(row)
   candidate={'region_id':gid,'member_region_ids':doc['members'],'components':[{'component_id':0,'mask_rle':row['mask_rle'],'physical_mask_rle':row['mask_rle'],'decision':{'status':'reject_revision_requires_review','reason_codes':row['reasons']}}]}
   result['candidates'].append(candidate);result['individual_candidates'].append(candidate)
 from view_review import overlay
 return overlay(job,camera,result,view_index)

def overlay_mappings(job,camera,layers,payload):
 from mapping_display import from_mask
 index=snapshot(job)
 for gid,revision in index['groups'].items():
  doc=document(job,gid,index)
  for name in ('combined','individuals','originals'):layers[name]=[r for r in layers[name] if r['groupId']!=gid]
  row=next((r for r in payload.get('group_quality',[]) if r['id']==gid),None)
  if row:
   cls=read_json(Path(job)/'result.json').get('sourceClass',REVIEW_REVISION_DEFAULT_SOURCECLASS)
   value={'id':gid,'groupId':gid,'classId':cls,'kind':'group','region':from_mask(row['mask_rle'],normalize=False),'sourceIds':doc['members'],'qualityStatus':'accepted' if row['status']=='accepted' else 'ignored','geometryRevision':revision}
   layers['combined'].append(value);layers['individuals'].append({**value,'kind':'projection'})
 for row in payload.get('group_quality',[]):
  if not row.get('viewRevision'):continue
  gid=row['id']
  for name in ('combined','individuals','originals'):layers[name]=[r for r in layers[name] if r['groupId']!=gid]
  cls=read_json(Path(job)/'result.json').get('sourceClass',REVIEW_REVISION_DEFAULT_SOURCECLASS)
  value={'id':gid,'groupId':gid,'classId':cls,'kind':'group','region':from_mask(row['mask_rle'],normalize=False),'sourceIds':[], 'qualityStatus':'ignored','viewRevision':row['viewRevision']}
  layers['combined'].append(value);layers['individuals'].append({**value,'kind':'projection'})
 return layers
