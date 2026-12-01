"""Maintained stage implementation; called by both notebook and reviewer."""
from .common import *
from geometry_policy import GEOMETRY_CONTRACT
from source_completion import MeshTopology, complete_source, completion_policy


class CleanSurfacePipeline(AnnotationReprojectionPipeline):
 engine_schema='labell3d_completed_surface_capture_v6_canonical_edge_connectivity'
 def run(self):
  with source_render_hooks():return super().run()
 def project_sources(self,cameras,labels,mesh,meshlets,run_identity):
  records,aliases=super().project_sources(cameras,labels,mesh,meshlets,run_identity)
  policy=policy_config(self.configuration.pipeline.get('labell3d_association'));clean=[];camera_map={c.camera_id:c for c in cameras};label_map={l.region_id:l for l in labels};surface_settings=self.configuration.pipeline['source_surface'];store=CheckpointStore(self.run_root/'checkpoints',run_identity=run_identity)
  footprint=SurfaceFootprints(records,label_map,{k.casefold():v for k,v in camera_map.items()},mesh,policy)
  topology=MeshTopology(mesh)
  completion=completion_policy(self.configuration.pipeline.get('labell3d_surface_completion'))
  provenance_path=self.configuration.paths.mapping_gt_root.parent/'source-provenance.json'
  provenance=read_json(provenance_path) if provenance_path.exists() else []
  source_metadata={(r.get('cameraId'),r.get('stagedLine')):r for r in provenance if r.get('stagedLine')}
  for record in records:
   filtered=filter_source(record,mesh,label_map,{k.casefold():v for k,v in camera_map.items()},policy,footprint).record
   filtered=complete_source(filtered,mesh,footprint,topology,completion)
   footprint.records[record['label']['region_id']]=filtered
   for key in [k for k in footprint.cache if k[0]==record['label']['region_id']]:
    footprint.cache.pop(key)
   metadata=source_metadata.get((record['source_camera_id'],record['label']['source_line_number']),{})
   filtered['association_provenance']=metadata.get('associationProvenance',{})
   # Reapply the selected face set to the same implicit polygon-on-surface
   # renderer BEFORE any target pixel is captured. Keep raw evidence separately.
   # Accepted triangle bounds can be far larger than the annotation on a
   # coarse mesh. Exact clipped bounds avoid false '99.9% clipped' decisions
   # and excessive camera/tile lookup, while retaining the polygon constraint.
   support=[];camera=camera_map[record['source_camera_id']];label=label_map[record['label']['region_id']]
   for face in filtered.get('accepted_face_ids',[]):
    triangle=np.asarray(mesh.positions[mesh.faces[face]],np.float64)+mesh.origin_world
    if face in filtered.get('surface_completion',{}).get('added_face_ids',[]):
     support.extend(triangle)
     continue
    fragments=_exact_fallback_fragments_for_face(int(face),mesh=mesh,camera=camera,label=label,tolerance_px=surface_settings['maximum_roundtrip_error_px'],maximum_depth=surface_settings['maximum_distortion_subdivision_depth'],edge_precision=surface_settings['shared_edge_parameter_precision'])
    for fragment in fragments:support.extend(fragment_world_vertices(fragment,triangle))
   if support:
    values=np.asarray(support);filtered['world_bounds']=[values.min(axis=0).tolist(),values.max(axis=0).tolist()];filtered['bounds_policy']='exact-source-polygon-clipping'
   elif filtered.get('accepted_face_ids'):
    raise ValueError('Accepted surface could not be clipped to its source polygon; review calibration.')
   clean.append(filtered)
   store.write_unit('labell3d_clean_surface',record['label']['region_id'],filtered)
  store.freeze_stage('labell3d_clean_surface')
  coverage=[{'region_id':r['label']['region_id'],'source_camera_id':r['source_camera_id'],
             **r['surface_completion']} for r in clean]
  atomic_json(self.run_root/'source_surface_coverage.json',
              {'schema':'labell3d.source-surface-coverage.v1',
               'connectivity_policy':'canonical-barycentric-edge-intervals.v1',
               'requires_review':[r['region_id'] for r in coverage if r['requires_review']],
               'sources':coverage})
  footprint.records={r['label']['region_id']:r for r in clean}
  associations=associate(clean,label_map,{k.casefold():v for k,v in camera_map.items()},mesh,policy,cannot_link=policy.get("cannot_link",[]),footprints=footprint)
  atomic_json(self.run_root/'labell3d_clean_surface_overlap_groups.json',associations)
  atomic_json(self.run_root/'labell3d_geometry_contract.json',{'schema':'labell3d.'+GEOMETRY_CONTRACT,'sourcePolicy':policy,'sourcePolicySHA256':canonical_json_sha256(policy),'surfaceCompletion':completion,'rawSources':'implicit_surface_evidence','renderedSources':'labell3d_clean_surface','cameraCalibration':'locked-input-csv','targetIdentity':'surface-group','captureGroupsSHA256':canonical_json_sha256(associations['groups'])})
  # Assign the group identity before rasterisation and early capture tests.
  # Source records remain separate only as geometry and appearance provenance.
  return clean,associations['aliases']


