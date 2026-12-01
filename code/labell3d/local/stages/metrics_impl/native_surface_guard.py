"""Native-resolution mesh ownership guards, separate from projection/quality.
Every retained train/validation pixel refers to a mesh face with one role.
Unknown mesh pixels are never allowed into training. Original validation
annotations may retain unknown pixels because those pixels cannot enter train.
"""
from pathlib import Path
import sys,os,json,time,collections,itertools

# Sampling and execution defaults.
NATIVE_SURFACE_GUARD_PARAM_FREEZE_FACE_ROLES_INTEGER_LIMIT = 200000


# Sampling and execution defaults.
NATIVE_SURFACE_GUARD_PARAM_RENDER_IDS_NUMERICAL_CONTROL = 0.05
NATIVE_SURFACE_GUARD_PARAM_RENDER_IDS_NUMERICAL_CONTROL_2 = 500.0


# Module parameters. Explicit configuration overrides take precedence.
NATIVE_SURFACE_GUARD_FREEZE_FACE_ROLES_BASE_MAXIMUM_BP_CUTOFF_M_SETTING = 2
NATIVE_SURFACE_GUARD_DEFAULT_VALID = 2
NATIVE_SURFACE_GUARD_BUILD_GUARDS_LOOKUP_IDS_THRESHOLD = 2

ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'local'));sys.path.insert(0,str(ROOT/'engine/src'));os.environ['ANNOTATION_REPROJECTION_ROOT']=str(ROOT/'engine')
import numpy as np
import cv2
from PIL import Image
from project import read_json,atomic_json,sha
from annotation_reprojection.config import load_configuration
from annotation_reprojection.inputs import load_cameras
from annotation_reprojection.robust_pipeline import _mesh_cache
from annotation_reprojection.gpu_renderer import _VERTEX_SHADER,_GEOMETRY_SHADER,ModernGLGBufferRenderer
from annotation_reprojection.surface_split import protect_group_footprints
from annotation_reprojection.rle import decode_binary_mask_roi

FRAGMENT="""#version 430
in vec3 g_camera_position;flat in uint g_primitive_id;
layout(location=0) out uint out_primitive;
uniform float near_plane;uniform float maximum_normalized_radius;
void main(){if(g_camera_position.z<=near_plane)discard;vec2 n=g_camera_position.xy/g_camera_position.z;if(dot(n,n)>maximum_normalized_radius*maximum_normalized_radius)discard;out_primitive=g_primitive_id;}
"""
class FaceRenderer(ModernGLGBufferRenderer):
 def __init__(self,mesh):
  import moderngl
  self._moderngl=moderngl;self.ctx=moderngl.create_standalone_context(require=430);self.origin_world=np.asarray(mesh.origin_world,np.float64)
  self.program=self.ctx.program(vertex_shader=_VERTEX_SHADER,geometry_shader=_GEOMETRY_SHADER,fragment_shader=FRAGMENT)
  self.position_buffer=self.ctx.buffer(np.ascontiguousarray(mesh.positions,np.float32).tobytes());self.index_buffer=self.ctx.buffer(np.ascontiguousarray(mesh.faces,np.uint32).tobytes());self.vao=self.ctx.vertex_array(self.program,[(self.position_buffer,'3f','in_position')],index_buffer=self.index_buffer,index_element_size=4)
 def render_ids(self,camera):
  ctx=self.ctx;texture=ctx.texture((camera.width,camera.height),1,dtype='u4');depth=ctx.depth_texture((camera.width,camera.height));fb=ctx.framebuffer([texture],depth)
  try:
   fb.use();fb.clear(0,0,0,0,depth=1);ctx.enable(self._moderngl.DEPTH_TEST);self._set_uniforms(camera,NATIVE_SURFACE_GUARD_PARAM_RENDER_IDS_NUMERICAL_CONTROL,NATIVE_SURFACE_GUARD_PARAM_RENDER_IDS_NUMERICAL_CONTROL_2);self.vao.render(self._moderngl.TRIANGLES);ctx.finish()
   return np.flipud(np.frombuffer(texture.read(alignment=1),'<u4').reshape(camera.height,camera.width)).copy()
  finally:fb.release();depth.release();texture.release()


def load_bridge(job):
 cfg=load_configuration(job/'config/paths.yaml',job/'config/pipeline.yaml');mesh=_mesh_cache(cfg);cameras={c.camera_id:c for c in load_cameras(cfg.paths.camera_csv,cfg.paths.image_root)}
 sources=collections.defaultdict(list)
 for cp in (job/'processing/runs/surface/checkpoints/implicit_surface_evidence').glob('*.json'):
  for r in read_json(cp)['payload']['labels']:sources[r['source_camera_id']].append(r['label'])
 return mesh,cameras,sources


def polygon_mask(label,shape):
 mask=np.zeros(shape,np.uint8);cv2.fillPoly(mask,[np.rint(label['pixel_vertices']).astype(np.int32)],1);return mask.astype(bool)


def native_source_faces(bridge,job):
 dest=job/'metrics/complete/native-original-support';dest.mkdir(parents=True,exist_ok=True);mesh,cameras,sources=load_bridge(job);renderer=FaceRenderer(mesh);result={}
 try:
  for i,(cid,labels) in enumerate(sorted(sources.items())):
   cache=dest/(cid+'.json')
   if cache.exists():
    saved=read_json(cache)
    if saved['projection_result_sha256']!=sha(job/'result.json') or saved['implementation_sha256']!=sha(__file__):raise RuntimeError('Native source support cache changed')
    rows=saved['sources']
   else:
    ids=renderer.render_ids(cameras[cid]);rows=[]
    for label in labels:
     mask=polygon_mask(label,ids.shape);faces=np.unique(ids[mask]);rows.append({'source_id':label['region_id'],'camera_id':cid,'native_mesh_face_ids':(faces[faces>0]-1).tolist(),'native_original_pixels':int(mask.sum()),'original_pixels_without_mesh':int((mask&(ids==0)).sum())})
    atomic_json(cache,{'schema':'native-original-polygon-support.v1','projection_result_sha256':sha(job/'result.json'),'implementation_sha256':sha(__file__),'sources':rows})
   for row in rows:result[row['source_id']]=row
   if i%25==0:print(bridge+' native source support '+str(i+1)+'/'+str(len(sources)),flush=True)
 finally:renderer.release()
 atomic_json(dest/'inventory.json',result);return result


def freeze_face_roles(mesh,bp,native):
 """Whole-face assignment is deliberately conservative at coarse-mesh boundaries.
 It prevents the same reconstructed texture triangle from entering both splits.
 """
 groups=bp['groups'];aliases={r:g for g,v in groups.items() for r in v['members']};support=collections.defaultdict(set)
 for rid,r in native.items():support[aliases[rid]].update(r['native_mesh_face_ids'])
 axis=np.asarray(bp['axis']);origin=np.asarray(bp['origin_world']);vertices=(np.asarray(mesh.positions,np.float64)+mesh.origin_world-origin)@axis;minimum=np.empty(len(mesh.faces));maximum=np.empty(len(mesh.faces));boxes_min=np.empty((len(mesh.faces),3),np.float32);boxes_max=np.empty_like(boxes_min)
 for begin in range(0,len(mesh.faces),200000):
  end=min(len(mesh.faces),begin+NATIVE_SURFACE_GUARD_PARAM_FREEZE_FACE_ROLES_INTEGER_LIMIT);faces=mesh.faces[begin:end];s=vertices[faces];minimum[begin:end]=s.min(1);maximum[begin:end]=s.max(1);xyz=np.asarray(mesh.positions[faces],np.float32)+np.asarray(mesh.origin_world,np.float32);boxes_min[begin:end]=xyz.min(1);boxes_max[begin:end]=xyz.max(1)
 base=np.zeros(len(mesh.faces),np.uint8);base[maximum<bp['cutoff_m']]=NATIVE_SURFACE_GUARD_FREEZE_FACE_ROLES_BASE_MAXIMUM_BP_CUTOFF_M_SETTING;base[minimum>bp['cutoff_m']+bp['context_m']]=1
 original={gid:g['role'] for gid,g in groups.items()};passes=0
 while True:
  passes+=1;roles=base.copy()
  for gid,g in groups.items():
   if g['role']!='valid':continue
   faces=np.array(sorted(support[gid]),int);roles[faces]=2
   box=g['location_bounds_world']
   if box is not None:
    lo,hi=np.asarray(box);near=((boxes_max>=lo-bp['context_m'])&(boxes_min<=hi+bp['context_m'])).all(1);roles[near&(roles==1)]=0
  changed=set()
  for gid,g in groups.items():
   if g['role']=='train' and (not support[gid] or np.any(roles[np.array(sorted(support[gid]),int)]!=1)):changed.add(g['split_family'])
  if not changed:break
  for gid,g in groups.items():
   if g['split_family'] in changed:g.update(role='valid',assignment_reason='native original pixels touch validation, its context guard, or an ambiguous mesh boundary')
  if passes>len(groups)+1:raise AssertionError('Monotonic validation assignment did not converge')
 if not any(g['role']=='train' for g in groups.values()):raise RuntimeError('Conservative whole-surface isolation leaves no training groups; review spatial geometry before exporting.')
 bp['native_face_policy']={'status':'frozen','passes':passes,'boundary_groups_moved_to_validation':[g for g in groups if original[g]=='train' and groups[g]['role']=='valid'],'native_source_support':'All pixels of every original polygon, before ray erosion, appearance or quality gates','surface_context_m':bp['context_m'],'mesh_face_counts':{'train':int((roles==1).sum()),'valid':int((roles==NATIVE_SURFACE_GUARD_DEFAULT_VALID).sum()),'excluded':int((roles==0).sum())},'limitation':'Whole-face ownership is more conservative than clipped polygon ownership; actual validation share can exceed 25%.'}
 return roles


def build_guards():
 if (OUT/'STOP-FINALIZATION').exists() or (OUT/'split/STALE.json').exists():raise RuntimeError('Guard generation paused; finalize reviewed identities and split first')
 plan=read_json(OUT/'split/plan.json');frames=read_json(OUT/'split/frames.json');planhash=sha(OUT/'split/plan.json');dest=OUT/'split/guards';dest.mkdir(exist_ok=True);allrecords=[]
 for bridge,bp in plan['bridges'].items():
  selected=[r for r in frames if r['bridge']==bridge and r['role']!='unused'];job=Path(bp['job_folder']);whole=bp.get('whole_bridge_role');mesh,cameras,sources=load_bridge(job);renderer=None if whole else FaceRenderer(mesh);roles=None if whole else np.load(bp['face_roles_path']);aliases={r:g for g,v in bp['groups'].items() for r in v['members']};seen={'train':set(),'valid':set()}
  try:
   for n,row in enumerate(selected):
    if (OUT/'STOP-FINALIZATION').exists() or (OUT/'split/STALE.json').exists():raise RuntimeError('Guard generation stopped; completed camera checkpoints preserved')
    cid=row['camera_id'];role=row['role'];cam=cameras[cid];cp=dest/bridge/(cid+'.json');maskpath=dest/bridge/(cid+'.png')
    if cp.exists():
     record=read_json(cp)
     if record['plan_sha256']!=planhash or sha(maskpath)!=record['mask_sha256']:raise RuntimeError('Guard cache mismatch')
     allrecords.append(record);continue
    if whole:keep=np.ones((cam.height,cam.width),bool);ids=None;guards=[];kept_faces=[]
    else:
     ids=renderer.render_ids(cam);lookup=np.r_[0,roles];wanted=1 if role=='train' else 2;keep=lookup[ids]==wanted
     if role=='valid':
      for label in sources.get(cid,[]):
       if bp['groups'][aliases[label['region_id']]]['role']=='valid':
        manual=polygon_mask(label,ids.shape)
        if np.any(manual&(lookup[ids]==1)):raise AssertionError('Validation original sees a training-owned mesh face')
        keep|=manual
     physical=read_json(job/'processing/runs/surface/checkpoints/candidate_store'/f'{cid}.json')['payload']['candidates']
     source_polys=[{'region_id':l['region_id'],'vertices':l['pixel_vertices']} for l in sources.get(cid,[])]
     guards=protect_group_footprints({role:keep},physical,source_polys,bp['groups'],aliases,halo_px=64)
     # Opposing surface pixels receive an additional native pixel guard.
     opposite=(lookup[ids]==(NATIVE_SURFACE_GUARD_BUILD_GUARDS_LOOKUP_IDS_THRESHOLD if role=='train' else 1)).astype(np.uint8)
     keep[cv2.dilate(opposite,np.ones((129,129),np.uint8))>0]=False
     for g in guards:
      x0,y0,x1,y1=g['box'];assert not keep[y0:y1,x0:x1].any()
     kept_faces=np.unique(ids[keep&(ids>0)])-1
     assert np.all((roles[kept_faces]==wanted)|((role=='valid')&(roles[kept_faces]==0)))
    coverage=collections.defaultdict(lambda:collections.Counter())
    for label in sources.get(cid,[]):
     gid=aliases[label['region_id']];m=polygon_mask(label,keep.shape);coverage[gid]['original_pixels_before']+=int(m.sum());coverage[gid]['original_pixels_kept']+=int((m&keep).sum())
    raw=read_json(job/'processing/runs/surface/checkpoints/candidate_store'/f'{cid}.json')['payload']
    for c in raw.get('candidates',[]):
     owners={aliases.get(r,r) for r in (c.get('semantic_owner_region_ids') or [c['region_id']])}
     for comp in c.get('components',[]):
      if not comp.get('mask_rle'):continue
      m,_,(x,y)=decode_binary_mask_roi(comp['mask_rle']);h,w=m.shape;kept=int((m&keep[y:y+h,x:x+w]).sum())
      for gid in owners:coverage[gid]['projected_pixels_before']+=int(m.sum());coverage[gid]['projected_pixels_kept']+=kept
    for gid,counts in coverage.items():
     if bp['groups'][gid]['role']!=role and sum(v for k,v in counts.items() if k.endswith('_kept')):raise AssertionError('Opposing damage survives native guard')
    maskpath.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(keep.astype(np.uint8)*255).save(maskpath);facepath=maskpath.with_suffix('.faces.npz');np.savez_compressed(facepath,faces=np.asarray(kept_faces,np.uint32))
    record={'bridge':bridge,'camera_id':cid,'role':role,'image_path':row['image_path'],'image_sha256':row['image_sha256'],'mask_path':str(maskpath.resolve()),'mask_sha256':sha(maskpath),'plan_sha256':planhash,'allowed_pixels':int(keep.sum()),'excluded_pixels':int(keep.size-keep.sum()),'label_coverage':{g:dict(c) for g,c in coverage.items()},'known_opposing_footprint_guards':guards,'face_ids_file':str(facepath.resolve()),'face_ids_sha256':sha(facepath),'observed_mesh_face_count':len(kept_faces),'image_policy':'Outside mask: RGB=0 and label=255; apply before augmentation and tile export','native_resolution':[cam.width,cam.height],'whole_bridge_role':whole,'requires_masked_export':True}
    atomic_json(cp,record);allrecords.append(record)
    if n%50==0:atomic_json(dest/'progress.json',{'bridge':bridge,'completed':n+1,'total':len(selected),'updatedAt':time.time()});print(bridge+' pixel guards '+str(n+1)+'/'+str(len(selected)),flush=True)
   # Re-read records to include resumed frames in the independent overlap count.
   train_faces=set();valid_faces=set()
   for r in allrecords:
    if r['bridge']!=bridge:continue
    if r['role']=='train':train_faces.update(np.load(r['face_ids_file'])['faces'].tolist())
    if r['role']=='valid':valid_faces.update(np.load(r['face_ids_file'])['faces'].tolist())
   if train_faces&valid_faces:raise AssertionError('A mesh triangle is visible in both splits after blackout')
  finally:
   if renderer:renderer.release()
 atomic_json(dest/'manifest.json',{'schema':'camera-ready-native-split-guards.v1','plan_sha256':planhash,'records':allrecords,'status':'native pixel guards complete; use these masks in every subsequent crop export','implementation_sha256':sha(__file__)})
 print('All native split guards complete',flush=True)


def apply_guard(rgb,label,keep):
 if rgb.shape[:2]!=label.shape or keep.shape!=label.shape:raise ValueError('Native shapes differ')
 image=rgb.copy();truth=label.copy();image[~keep]=0;truth[~keep]=255;return image,truth

if __name__=='__main__':build_guards()
