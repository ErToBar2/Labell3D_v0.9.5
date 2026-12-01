"""Lazy, exact 3D review geometry clipped by the paper's surface routine."""
from pathlib import Path
import json,os,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ENGINE=HERE.parent/'engine'
sys.path.insert(0,str(ENGINE/'src'));os.environ['ANNOTATION_REPROJECTION_ROOT']=str(ENGINE)
from annotation_reprojection.config import load_configuration
from annotation_reprojection.robust_pipeline import _mesh_cache
from annotation_reprojection.inputs import load_cameras,load_polygon_labels
from annotation_reprojection.fast_pipeline import _exact_fallback_fragments_for_face
from annotation_reprojection.surface_paint import fragment_world_vertices,triangulate_fragment
from project import sha,read_json,atomic_json
from archive_store import exists

def surface_geometry(job,identifier):
 job=Path(job);stage=job/'processing/runs/surface/checkpoints/labell3d_clean_surface';manifest=read_json(stage.parent/'labell3d_clean_surface.manifest.json');unit=next((u for u in manifest['units'] if Path(u['name']).stem==identifier),None)
 if unit is None:raise ValueError('Unknown surface.')
 path=stage/unit['name']
 if sha(path)!=unit['sha256']:raise ValueError('Surface checkpoint changed.')
 cached=job/'review-geometry'/(identifier+'.json')
 if exists(cached):
  result=read_json(cached)
  if result.get('sourceSHA256')==unit['sha256']:return result
 record=read_json(path)['payload'];configuration=load_configuration(job/'config/paths.yaml',job/'config/pipeline.yaml');mesh=_mesh_cache(configuration);cameras=load_cameras(configuration.paths.camera_csv,configuration.paths.image_root);camera=next(c for c in cameras if c.camera_id==record['source_camera_id']);dimensions={c.camera_id.casefold():(c.width,c.height) for c in cameras};labels=load_polygon_labels(configuration.paths.mapping_gt_root,dimensions);label=next(l for l in labels if l.region_id==identifier);vertices=[];settings=configuration.pipeline['source_surface']
 for face in record.get('accepted_face_ids',[]):
  triangle=np.asarray(mesh.positions[mesh.faces[face]],np.float64)+mesh.origin_world
  if face in record.get('surface_completion',{}).get('added_face_ids',[]):
   vertices.extend(triangle.reshape(-1).tolist())
   continue
  fragments=_exact_fallback_fragments_for_face(int(face),mesh=mesh,camera=camera,label=label,tolerance_px=settings['maximum_roundtrip_error_px'],maximum_depth=settings['maximum_distortion_subdivision_depth'],edge_precision=settings['shared_edge_parameter_precision'])
  for fragment in fragments:
   world=fragment_world_vertices(fragment,triangle)
   for indices in triangulate_fragment(fragment):vertices.extend(world[list(indices)].reshape(-1).tolist())
 result={'vertices':vertices,'sourceSHA256':unit['sha256'],'sourceCamera':camera.camera_id,'policy':'accepted faces, exact source-polygon clipping, 0.25px tolerance'};atomic_json(cached,result);return result

# The source geometry is immutable within a run; reuse camera/mesh parsing across
# group unions instead of opening the complete bridge for every group.
_SCENES={}

def footprint_context(job, policy=None):
 from surface_association import SurfaceFootprints
 job=Path(job);key=str(job.resolve())
 if key not in _SCENES:
  root=job/'processing/runs/surface/checkpoints/labell3d_clean_surface'
  records=[read_json(p)['payload'] for p in sorted(root.glob('*.json'))]
  configuration=load_configuration(job/'config/paths.yaml',job/'config/pipeline.yaml')
  mesh=_mesh_cache(configuration)
  cameras=load_cameras(configuration.paths.camera_csv,configuration.paths.image_root)
  labels=load_polygon_labels(configuration.paths.mapping_gt_root,{c.camera_id.casefold():(c.width,c.height) for c in cameras},skip_uncalibrated_camera_labels=True)
  _SCENES.clear();_SCENES[key]=(records,{l.region_id:l for l in labels},{c.camera_id.casefold():c for c in cameras},mesh)
 records,labels,cameras,mesh=_SCENES[key]
 return SurfaceFootprints(records,labels,cameras,mesh,policy)


def combined_geometry(job,members,context=None):
 import hashlib
 members=sorted(members)
 if len(members)==1:return surface_geometry(job,members[0])
 manifest=Path(job)/'processing/runs/surface/checkpoints/labell3d_clean_surface.manifest.json'
 signature=hashlib.sha256(json.dumps({'members':members,'sources':sha(manifest),'version':2},sort_keys=True).encode()).hexdigest()
 file=Path(job)/'review-geometry-unions'/(signature+'.json')
 if exists(file):return read_json(file)
 fp=context or footprint_context(job);value=fp.union_geometry(members)
 value.update(members=members,signature=signature,policy='Exact per-face union; overlapping source patches drawn once; holes preserved.')
 atomic_json(file,value);return value
