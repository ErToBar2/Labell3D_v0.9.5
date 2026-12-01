"""Maintained stage implementation; called by both notebook and reviewer."""
from .common import *
from .configuration import dump_yaml
from export_vectors import with_export_vectors,normalized_instance,POLICY as VECTOR_POLICY
from label_masks import normalize_payload

# Module parameters. Explicit configuration overrides take precedence.
S07_EXPORT_NORMALIZE_HUMAN_CROP_LEN_VALUES_THRESHOLD = 3
S07_EXPORT_NORMALIZE_HUMAN_CROP_POLYGON_AREA_THRESHOLD = 1e-12
S07_EXPORT_DEFAULT_QUALITY = True
S07_EXPORT_NORMALIZE_HUMAN_CROP_OVERFLOW_THRESHOLD = 0.5
S07_EXPORT_NORMALIZE_HUMAN_CROP_OVERFLOW_THRESHOLD_2 = 1e-07
S07_EXPORT_DEFAULT_CLASSID = 1



def normalize_human_crop(instance):
 """Keep authored crop vertices when valid; reconcile raster-only containment.

 A rounded mask can be fully contained while a vertex lies up to half a pixel
 outside the crop. Snap only when the emitted polygon's raster is identical.
 A genuine crop intersection uses the existing clipped-mask vectorizer.
 """
 from dataclasses import replace
 from annotation_reprojection import dataset_constructor as engine
 points=instance.normalized_vertices
 if instance.source_kind!='human' or not points or engine._valid_polygon(points):return instance
 values=np.asarray(points,dtype=np.float64)
 if values.ndim!=2 or values.shape[1:]!=(2,) or len(values)<S07_EXPORT_NORMALIZE_HUMAN_CROP_LEN_VALUES_THRESHOLD or not np.isfinite(values).all():
  raise engine.DatasetConstructorError('invalid human crop polygon: '+instance.instance_id)
 polygon=engine.Polygon(values)
 if not polygon.is_valid or polygon.is_empty or polygon.area<=S07_EXPORT_NORMALIZE_HUMAN_CROP_POLYGON_AREA_THRESHOLD:
  raise engine.DatasetConstructorError('invalid human crop polygon: '+instance.instance_id)
 roi=engine._as_roi(instance.mask)
 if roi is None:return replace(instance,normalized_vertices=None)
 height,width=roi.image_shape;scale=np.array([width,height])
 clipped=np.clip(values,0.,1.);vertices=tuple(map(tuple,clipped))
 overflow=float((np.abs(values-clipped)*scale).max())
 if overflow<=S07_EXPORT_NORMALIZE_HUMAN_CROP_OVERFLOW_THRESHOLD+S07_EXPORT_NORMALIZE_HUMAN_CROP_OVERFLOW_THRESHOLD_2 and engine._valid_polygon(vertices):
  before=engine._rasterize_rows([engine._row(points)],roi.image_shape)
  after=engine._rasterize_rows([engine._row(vertices)],roi.image_shape)
  if np.array_equal(before,after):
   return replace(instance,normalized_vertices=vertices,
       reason_codes=(*instance.reason_codes,'subpixel_crop_edge_snap_raster_unchanged'))
 return replace(instance,normalized_vertices=None,
     reason_codes=(*instance.reason_codes,'human_crop_uses_clipped_mask_vectorization'))


class PhotographDatasetConstructor(UniversalDatasetConstructor):
 def _recover_interrupted_writes(self,names):
  # Atomic writers can leave a temporary file if the process is interrupted.
  # Recover before starting workers; retain these files outside export folders
  # so the engine's strict one-to-one artifact validation stays meaningful.
  import re
  for name in names:
   policy=self.configuration.variants[name];root=self.configuration.paths.output_parent/policy.output_folder
   directories=[root/k/s for k in ('images','labels','masks','visuals') for s in ('train','valid','test')]
   directories.extend(p for bridge in (root/'FullFrame').glob('*') for p in (bridge/k for k in ('images','labels','masks','visuals')))
   moved=[];recovery=root/'interrupted-writes'/str(time.time_ns())
   for directory in directories:
    for source in directory.glob('.*.tmp'):
     if not source.is_file() or not re.fullmatch(r'\..+\.(?:png|txt)\.[\w-]+\.tmp',source.name):continue
     relative=source.relative_to(root);target=recovery/relative;target.parent.mkdir(parents=True,exist_ok=True)
     source.replace(target);moved.append(relative.as_posix())
   if moved:atomic_json(recovery/'manifest.json',{'reason':'Interrupted atomic writes; final artifacts are validated separately.','files':moved})

 def build(self,variant_name,**kwargs):
  self._recover_interrupted_writes([variant_name])
  return super().build(variant_name,**kwargs)

 def build_all(self,**kwargs):
  self._recover_interrupted_writes(self.configuration.variants)
  return super().build_all(**kwargs)

 def _context(self,bridge):
  from archive_store import locate,ArchivePath
  if locate(bridge.paths_config):
   from archive_constructor import context as archive_context
   context=archive_context(self,bridge)
  else:context=super()._context(bridge)
  if context.get('reviewed_identity_applied'):return context
  from quality_repair import active_revision,revised_paths
  quality_job=bridge.paths_config.parent.parent
  revision=active_revision(quality_job)
  if revision:
   context['candidate_paths']=revised_paths(quality_job,context['candidate_paths'])
   context['checkpoint_hashes']['review-quality.json']=sha(quality_job/'review-quality.json')
  from group_quality import active,paths
  if active(quality_job):
   context['candidate_paths']=paths(quality_job,context['candidate_paths'])
   context['checkpoint_hashes']['group-quality.json']=sha(quality_job/'group-quality.json')
  from review_groups import identity_groups
  job=bridge.paths_config.parent.parent;file=job/'review-identities.json'
  if (job/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json').exists():
   merged=identity_groups(job);canonical={rid:gid for gid,ids in merged.items() for rid in ids}
   context['aliases']={rid:canonical.get(gid,canonical.get(rid,gid)) for rid,gid in context['aliases'].items()}
   context['aliases'].update(canonical);context['groups']=merged
   source_cameras={gid:set() for gid in merged}
   for row in context['labels']:source_cameras.setdefault(context['aliases'].get(row['region_id'],row['region_id']),set()).add(row['source_camera_id'])
   context['source_cameras']=source_cameras
   for revision in (file,job/'regrouped-identities.json'):
    if revision.exists():context['checkpoint_hashes'][str(revision)]=sha(revision)
  context['reviewed_identity_applied']=True
  if locate(bridge.paths_config):context['candidate_paths']={key:ArchivePath(path) for key,path in context['candidate_paths'].items()}
  return context

 def _human_inventory(self,bridge):
  from archive_constructor import human_bridge
  return super()._human_inventory(human_bridge(self,bridge))

 @with_export_vectors
 def _compose_camera(self,*,bridge,policy,camera_id,human,region_by_observation,camera_record=None):
  from group_quality import recompose
  path=self._context(bridge)['candidate_paths'].get(camera_id)
  payload=normalize_payload(camera_record if camera_record is not None else read_json(path)['payload'] if path else {})
  from review_revision import overlay_payload
  payload=overlay_payload(bridge.paths_config.parent.parent,camera_id,payload,self.configuration.settings.get('geometry_review',{'groups':{}}),self.configuration.settings.get('view_review',{'views':{}}))
  result=super()._compose_camera(bridge=bridge,policy=policy,camera_id=camera_id,human=human,region_by_observation=region_by_observation,camera_record=payload)
  guards=[r for r in result.eligibility_reasons if r!='full_frame_label_mask_fidelity_failed']
  result=recompose(self,bridge,policy,camera_id,result,payload)
  from review_export import recompose as reviewed_composition
  result=reviewed_composition(self,bridge,policy,camera_id,result,payload)
  if guards:result.training_eligible=False;result.eligibility_reasons=list(dict.fromkeys([*guards,*result.eligibility_reasons]))
  result.review_camera_id=camera_id
  return result

 @with_export_vectors
 def _camera_unit(self,**kwargs):return super()._camera_unit(**kwargs)

 def _tile_instances(self,*args,**kwargs):
  from annotation_reprojection.dataset_constructor import _union_masks
  mask,instances,decisions,invalid=super()._tile_instances(*args,**kwargs)
  gate=getattr(getattr(self,'configuration',None),'settings',{}).get('manual_review_gate')
  composition=args[0] if args else kwargs.get('composition')
  camera=getattr(composition,'review_camera_id','')
  if gate and gate['reviews'].get(f"{gate['processingJob']}/{camera}/tiles/{kwargs['x']}/{kwargs['y']}")=='rejected':
   mask[:]=0;return mask,[],[{'tile_verdict':'rejected_by_reviewer','pixels':0}],True
  instances=[normalize_human_crop(normalized_instance(item)) for item in instances]
  mask[mask==1]=0;mask[_union_masks((item.mask for item in instances),mask.shape)]=1
  return mask,instances,decisions,invalid

 def _selected_cameras(self,bridge,policy):
  cameras,selections=super()._selected_cameras(bridge,policy)
  gate=self.configuration.settings.get('manual_review_gate')
  if gate is None:return cameras,selections
  if any(key.startswith(gate['processingJob']+'/') and key.endswith(('/source','/surface')) and value=='needs-correction' for key,value in gate['reviews'].items()):raise ValueError('Resolve source/surface correction flags and recompute before exporting D.')
  allowed=set(reviewed_cameras(gate['reviews'],gate['processingJob']))
  for source in self._context(bridge)['labels']:
   if any(gate['reviews'].get(gate['processingJob']+'/'+source['region_id']+'/'+stage)=='needs-correction' for stage in ('source','surface')):allowed.discard(source['source_camera_id'])
  cameras=[camera for camera in cameras if camera in allowed]
  if not cameras:raise ValueError('D has no eligible manually accepted images in the selected dataset.')
  return cameras,selections
 def _without_virtual(self,values):
  excluded=set(self.configuration.settings.get('excluded_camera_ids',[]))
  return {region:[row for row in rows if row['camera_id'] not in excluded] for region,rows in values.items()}
 def _reviewed_rankings(self,bridge,rows):
  aliases=self._context(bridge)['aliases'];merged={}
  for rid,items in self._without_virtual(rows).items():merged.setdefault(aliases.get(rid,rid),[]).extend(items)
  settings=self.configuration.settings;index=settings.get('geometry_review',{});gate=settings.get('manual_review_gate')
  from review_revision import document
  from review_decisions import effective
  from review_groups import identity_groups,group_views
  job=bridge.paths_config.parent.parent
  for gid in set(index.get('groups',{})) | (set(identity_groups(job)) if gate else set()):
   if gid in index.get('groups',{}):merged[gid]=[]
   for view in (document(job,gid,index)['views'] if gid in index.get('groups',{}) else group_views(job,gid)['views']):
    decision=effective(gate['reviews'],gate['processingJob'],gid,view['cameraId']) if gate else 'unreviewed'
    if gid not in index.get('groups',{}) and decision!='accepted':continue
    if any(r['camera_id']==view['cameraId'] for r in merged.get(gid,[])):continue
    pixels=max(1,int((view['box'][1][0]-view['box'][0][0])*(view['box'][1][1]-view['box'][0][1])))
    merged.setdefault(gid,[]).append({'camera_id':view['cameraId'],'observation_kind':'projected','score':float(pixels),'accepted_pixels':pixels,'physical_pixels':pixels,'accepted_physical_fraction':1.,'all_meaningful_components_accepted':decision=='accepted','source_region_ids':[gid]})
  return merged
 def _target_rankings(self,bridge):return self._reviewed_rankings(bridge,super()._target_rankings(bridge))
 def _geometric_target_rankings(self,bridge):return self._reviewed_rankings(bridge,super()._geometric_target_rankings(bridge))
 def _source_rankings(self,bridge):return self._reviewed_rankings(bridge,super()._source_rankings(bridge))
 def _human_by_camera(self,bridge):
  values,regions=super()._human_by_camera(bridge);excluded=set(self.configuration.settings.get('excluded_camera_ids',[]))
  return {k:v for k,v in values.items() if k not in excluded},regions


def dataset_constructor(project,job,processing_job,options,workspace):
 from .s06_group_quality import ensure_group_quality
 ensure_group_quality(processing_job)
 config_dir=processing_job/'config';csv_path=processing_job/'inputs/cameras.csv';label_root=processing_job/'inputs/labels';source_images=processing_job/'inputs/images'
 settings=yaml.safe_load((ENGINE/'configs/dataset_constructor.yaml').read_text());settings.pop('inventory_expectations',None);settings['class_name']=next((c['name'] for c in workspace.get('classes',[]) if c['id']==int(options.get('classId',S07_EXPORT_DEFAULT_CLASSID))),'Class '+str(options.get('classId',S07_EXPORT_DEFAULT_CLASSID)));settings['excluded_camera_ids']=[Path(str(r['#name'])).stem for r in camera_rows(csv_path) if r.get('labell3d_virtual_source')=='1']
 # The submitted paper uses a fixed native-resolution grid. Legacy adaptive
 # helpers remain available for historical reproducibility, not this export UI.
 settings['export_contract']='paper_grid_manual_v1'
 settings['export_vector_policy']=VECTOR_POLICY
 from quality_repair import active_revision
 revision=active_revision(processing_job)
 settings['quality_revision']={'policy':revision['policy'],'revision':revision['revision']} if revision else {'policy':'saved'}
 from group_quality import active
 grouped=active(processing_job)
 if grouped:settings['group_quality_revision']={'policy':grouped['policy'],'signature':grouped['signature']}
 from group_quality import source_exclusions
 settings['source_quality_reviews']=source_exclusions(processing_job)
 from review_revision import snapshot
 settings['geometry_review']=copy.deepcopy(options.get('geometrySnapshot',snapshot(processing_job))) if options.get('datasetVariant')!='A' else {'groups':{}}
 settings['review_rejected_labels']=options.get('reviewRejectedLabels','ignore_255')
 from view_review import snapshot as view_snapshot
 settings['view_review']=copy.deepcopy(options.get('viewSnapshot',view_snapshot(processing_job))) if options.get('datasetVariant')!='A' else {'views':{}}
 settings['tiling']['strategy']='fixed_grid'
 settings['tiling']['positives_only']=True
 settings['bridges']=[{'bridge_id':project.data['id'],'site_folder':'project','paths_config':str(config_dir/'paths.yaml'),'pipeline_config':str(config_dir/'pipeline.yaml'),'spatial_run':'spatial','human_labels':str(label_root),'source_images':str(source_images)}]
 rejected=options.get('rejectedPixels','ignore_255')
 if rejected!='ignore_255':raise ValueError('Invalid rejected-projection pixel policy.')
 choice=options.get('datasetVariant')
 if choice is not None and choice not in VARIANTS:raise ValueError('Build one dataset variant at a time.')
 quality=choice not in ('A','B') if choice else options.get('quality',S07_EXPORT_DEFAULT_QUALITY)
 variant=copy.deepcopy(settings['variants']['B2-H+3P' if quality else 'B1-H+3P-NF']);variant.update(output_folder=VARIANTS[choice][0] if choice else 'dataset',selection_group='local',target_nominations=options.get('targets','all'),spatial_restrictions='safe_automatic' if options.get('spatial')=='enforce' else 'physical')
 if choice=='A':variant.update(target_nominations=0,projection_composition='source_only',quality_screening=False)
 if choice=='D':
  require_reviewed_export(options,processing_job.name)
  settings['manual_review_gate']=copy.deepcopy(options['reviewSnapshot'])
  settings['manual_review_policy']='Whole images accepted by the reviewer. Group rejection overrides views; individual rejections survive group acceptance. Geometry and decisions are snapshotted.'
 variant.update(failed_quality_pixels=rejected,failed_pixels=rejected,source_quality='always_foreground')
 if str(variant['target_nominations']).lower()!='all':variant['target_nominations']=int(variant['target_nominations'])
 settings['variants']={'dataset':variant};settings['execution']={'workers':1,'maximum_in_flight':1};settings['output']['copy_full_frame_images']=False
 dataset_parent=job/'exports';dataset_parent.mkdir(exist_ok=True);dp={'schema_version':'annotation_reprojection_dataset_constructor_paths_v1','human_raw_root':str(label_root),'projection_processing_root':str(source_images),'output_parent':str(dataset_parent),'shared_tile_cache':str(dataset_parent/'tile-cache')}
 output_config=job/'export-config'
 if choice:output_config=output_config/choice
 dump_yaml(output_config/'dataset.yaml',settings);dump_yaml(output_config/'dataset-paths.yaml',dp)
 return PhotographDatasetConstructor(load_constructor_configuration(config_file=output_config/'dataset.yaml',paths_file=output_config/'dataset-paths.yaml'))


def build_dataset(project,job,processing_job,options,workspace):
 constructor=dataset_constructor(project,job,processing_job,options,workspace)
 manifest=constructor.build('dataset',resume=True,workers=1);validation=constructor.validate('dataset')
 choice=options.get('datasetVariant');quality=choice not in ('A','B') if choice else options.get('quality',S07_EXPORT_DEFAULT_QUALITY);rejected=options.get('rejectedPixels','ignore_255')
 if choice:atomic_json(manifest.parent/'stage.json',{'stage':choice,'name':VARIANTS[choice][1],'processingJob':processing_job.name,'qualityScreening':quality,'rejectedPixels':rejected,'reviewSnapshot':options.get('reviewSnapshot') if choice=='D' else None,'geometrySnapshot':constructor.configuration.settings.get('geometry_review'),'reviewRejectedLabels':options.get('reviewRejectedLabels','ignore_255') if choice=='D' else None})
 return manifest,validation


def build_datasets(project,job,parent,options,workspace):
 choices=selected_variants(options);datasets={}
 for choice in choices:
  current={**options,**({'datasetVariant':choice} if choice else {})}
  atomic_json(job/'status.json',{'status':'running','stage':'Training tiles: '+(choice or 'dataset'),'percent':90,'updatedAt':time.time()})
  manifest,validation=build_dataset(project,job,parent,current,workspace)
  from run_metrics import write_run_metrics
  metrics_job=job
  if choice:
   metrics_job=job/'variant-metrics'/choice;metrics_job.mkdir(parents=True,exist_ok=True)
  write_run_metrics(project,parent,manifest.parent.parent,output_job=metrics_job)
  datasets[choice or 'dataset']={'dataset':str(manifest.parent.parent.relative_to(project.root)),'validation':validation}
 default=datasets.get('C',next(iter(datasets.values())))
 return default['dataset'],default['validation'],datasets


def export_dataset(project,job):
 spec=read_json(job/'job.json');parent=project.root/'jobs'/spec['parent'];result=read_json(parent/'result.json');options={**result['options'],**spec['options']};workspace=read_json(parent/'workspace.json')
 atomic_json(job/'status.json',{'status':'running','stage':'Exporting from saved projections','percent':0})
 dataset,validation,datasets=build_datasets(project,job,parent,options,workspace)
 result.update(job=job.name,parentJob=parent.name,options=options,dataset=dataset,datasets=datasets,validation=validation)
 atomic_json(job/'result.json',result);atomic_json(job/'status.json',{'status':'complete','stage':'Dataset exported','percent':100})


