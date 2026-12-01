"""Maintained stage implementation; called by both notebook and reviewer."""
from .common import *
from .configuration import dump_yaml
from .s01_inputs import stage_source
from .s02_surface_projection import CleanSurfacePipeline
from .s03_visibility import LockedCalibrationRobust
from .s04_quality import ContinuityLearnabilityPipeline
from .s05_effective_quality import run_effective
from .s06_spatial_quality import run_spatial
from .s06_group_quality import run_group_quality
from .s07_export import build_datasets, export_dataset
from .s00_prediction import is_prediction
from geometry_policy import GEOMETRY_CONTRACT
from source_completion import completion_policy

# Sampling and execution defaults.
ORCHESTRATOR_PARAM_RUN_RESOURCES = 'background'
ORCHESTRATOR_PARAM_RUN_SPATIAL = 'audit'
ORCHESTRATOR_PARAM_RUN_GROUPINGMODE = 'human'


# Module parameters. Explicit configuration overrides take precedence.
ORCHESTRATOR_DEFAULT_PROJECTIONONLY = False
ORCHESTRATOR_DEFAULT_COMPLETEMETRICS = False
ORCHESTRATOR_DEFAULT_MINIMUM_LOGICAL_PIXELS = 4
ORCHESTRATOR_DEFAULT_MINIMUM_LOGICAL_PIXELS_2 = 10000000
ORCHESTRATOR_DEFAULT_HARD_MINIMUM_TRANSVERSE_WIDTH_PX = 1000
ORCHESTRATOR_DEFAULT_MAIN_MINIMUM_TRANSVERSE_WIDTH_PX = 1000
ORCHESTRATOR_DEFAULT_CLASSID = 1
ORCHESTRATOR_DEFAULT_BOUNDARYUNCERTAINTYPX = 2


def run(project,job):
 project.write_launcher()
 spec=read_json(job/'job.json')
 from paper_alignment import verify_engine_alignment
 atomic_json(job/'paper-alignment-verification.json',verify_engine_alignment(ENGINE))
 from engine_integrity import verify_engine_integrity
 atomic_json(job/'engine-verification.json',verify_engine_integrity(ENGINE))
 code_files=sorted(list(HERE.rglob('*.py'))+list((ENGINE/'src/annotation_reprojection').glob('*.py'))+list((ENGINE/'configs').glob('*.yaml')))
 code_hashes={str(p.relative_to(HERE.parent)):sha(p) for p in code_files}
 code_id=canonical_json_sha256(code_hashes);snapshot=job/'code-snapshots'/code_id
 if not snapshot.exists():
  for source in code_files:
   target=snapshot/source.relative_to(HERE.parent);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
  atomic_json(snapshot/'manifest.json',{'sha256':code_hashes,'recordedAt':time.time()})
 atomic_json(job/'latest-code.json',{'snapshot':str(snapshot.relative_to(job)),'recordedAt':time.time()})
 if spec.get('operation')=='dataset':return export_dataset(project,job)
 if spec.get('operation') in ('dataset-delivery','publication-dataset'):
  from dataset_export import run as export_publication
  return export_publication(project,job)
 options=spec['options'];workspace=read_json(job/'workspace.json');status=job/'status.json'
 if options.get('resources',ORCHESTRATOR_PARAM_RUN_RESOURCES)=='background':os.environ['LABELL3D_BACKGROUND']='1'
 else:os.environ.pop('LABELL3D_BACKGROUND',None)
 def update(stage,percent,**kw):atomic_json(status,{'status':'running','stage':stage,'percent':percent,'updatedAt':time.time(),**kw});print(stage,flush=True)
 update('Validate inputs',1)
 if workspace.get('settings',{}).get('units','m')!='m':raise ValueError('Full processing requires OBJ and camera coordinates in metres. Convert both inputs together before starting a new project.')
 if is_prediction(options):
  from .s02_prediction_projection import run_prediction_branch
  return run_prediction_branch(project,job,options,workspace,update)
 if (job/'config/paths.yaml').exists():label_root,source_images,csv_path=job/'inputs/labels',job/'inputs/images',job/'inputs/cameras.csv'
 else:label_root,source_images,csv_path=stage_source(project,job,options,workspace)
 config_dir=job/'config';processing=job/'processing';processing.mkdir(exist_ok=True);runroot=processing/'runs';cache=project.root/'mesh-cache';cache.mkdir(exist_ok=True)
 # Output and cache share a generated-data root, with explicit input files.
 cache=project.root/'mesh-cache'
 paths={'mapping_gt_root':str(label_root),'camera_csv':str(csv_path),'image_root':str(source_images),'mesh_obj':project.data['assets']['mesh_obj'],'output_root':str(project.root),'run_root':str(runroot),'cache_root':str(cache),'production_inputs_complete':True,'explicit_input_files':True}
 if not paths['mesh_obj']:raise ValueError('Choose a model OBJ before projecting.')
 pipeline=yaml.safe_load((ENGINE/'configs/pipeline.yaml').read_text());pipeline['project_id']=project.data['id'];pipeline['class_ids']=[0];pipeline['labell3d_geometry_contract']=GEOMETRY_CONTRACT;pipeline['labell3d_association']=policy_config(options.get('associationPolicy',{'mode':options.get('groupingMode',ORCHESTRATOR_PARAM_RUN_GROUPINGMODE),'boundary_uncertainty_px':float(options.get('boundaryUncertaintyPx',ORCHESTRATOR_DEFAULT_BOUNDARYUNCERTAINTYPX))}))
 from surface_association import SOURCE_REVIEW_POLICY
 pipeline['labell3d_association_review_policy']=SOURCE_REVIEW_POLICY
 # Disable run-specific, manually authored review hints from the paper project.
 pipeline['labell3d_surface_completion']=completion_policy(options.get('surfaceCompletion'))
 quality=yaml.safe_load((ENGINE/'configs/learnability_p3_spatial_v1.yaml').read_text());quality.pop('review_feedback_file',None)
 overrides=options.get('thresholds',{})
 allowed={'minimum_logical_pixels':(ORCHESTRATOR_DEFAULT_MINIMUM_LOGICAL_PIXELS,ORCHESTRATOR_DEFAULT_MINIMUM_LOGICAL_PIXELS_2),'hard_minimum_transverse_width_px':(0,ORCHESTRATOR_DEFAULT_HARD_MINIMUM_TRANSVERSE_WIDTH_PX),'main_minimum_transverse_width_px':(0,ORCHESTRATOR_DEFAULT_MAIN_MINIMUM_TRANSVERSE_WIDTH_PX),'minimum_damage_contrast_retention':(0,1),'minimum_damage_gradient_retention':(0,1)}
 for key,value in overrides.items():
  if key not in allowed:raise ValueError('Unknown quality threshold: '+key)
  low,high=allowed[key];value=float(value)
  if not math.isfinite(value) or not low<=value<=high:raise ValueError('Quality threshold outside range: '+key)
  quality['target'][key]=value
 from quality_extensions import snapshot as snapshot_quality_filter
 extension=snapshot_quality_filter(options.get('qualityPlugin'),job)
 if extension:quality['quality_extension']=extension
 if not (config_dir/'paths.yaml').exists():
  dump_yaml(config_dir/'paths.yaml',paths);dump_yaml(config_dir/'pipeline.yaml',pipeline);dump_yaml(config_dir/'quality.yaml',quality)
 loaded=load_configuration(config_dir/'paths.yaml',config_dir/'pipeline.yaml')
 if loaded.pipeline.get('labell3d_geometry_contract')!=GEOMETRY_CONTRACT:raise ValueError('This saved run uses the previous source/grouping policy. Create a new run; frozen evidence cannot be overwritten.')
 if loaded.pipeline.get('labell3d_association_review_policy')!=SOURCE_REVIEW_POLICY:raise ValueError('Source-mapping association policy changed. Create a new run; saved group captures cannot be reused.')
 if policy_config(loaded.pipeline.get('labell3d_association'))!=pipeline['labell3d_association']:raise ValueError('Surface association settings changed. Create a new run; saved group captures cannot be reused.')
 if loaded.pipeline.get('labell3d_surface_completion')!=pipeline['labell3d_surface_completion']:raise ValueError('Source surface completion settings changed. Create a new run; captured geometry cannot be reused.')
 update('Clean surface and render all cameras',5)
 CleanSurfacePipeline(loaded,run_name='surface').run()
 update('Robust visibility and correspondence',45)
 robust=LockedCalibrationRobust(loaded,parent_run='surface',run_name='robust');robust.audit();robust.run()
 update('P3 quality',60)
 p3=ContinuityLearnabilityPipeline(loaded,parent_run='robust',run_name='p3',learnability_file=config_dir/'quality.yaml');p3.audit();p3.run()
 update('Effective quality',72)
 run_effective(loaded,config_dir/'quality.yaml')
 update('Spatial quality',82)
 run_spatial(loaded,config_dir/'quality.yaml',options.get('spatial',ORCHESTRATOR_PARAM_RUN_SPATIAL))
 update('Whole-group quality from saved projections',86)
 run_group_quality(job)
 if options.get('projectionOnly',ORCHESTRATOR_DEFAULT_PROJECTIONONLY):
  update('All projection metrics; export deferred',90)
  from run_metrics import write_run_metrics
  write_run_metrics(project,job,None)
  dataset,validation,datasets=None,{'exportDeferred':True},{}
 else:
  update('Training dataset and tiles',90)
  dataset,validation,datasets=build_datasets(project,job,job,options,workspace)
 atomic_json(job/'result.json',{'schema':'labell3d.processing-result.v1','job':job.name,'sourceClass':options.get('classId',ORCHESTRATOR_DEFAULT_CLASSID),'classMapping':{'0':options.get('classId',ORCHESTRATOR_DEFAULT_CLASSID)},'runs':{k:str((runroot/k).relative_to(project.root)) for k in ('surface','robust','p3','quality','spatial')},'dataset':dataset,'datasets':datasets,'validation':validation,'calibrationPolicy':'locked input; manual corrections require full rerender','geometryContract':GEOMETRY_CONTRACT,'options':options})
 if options.get('completeMetrics',ORCHESTRATOR_DEFAULT_COMPLETEMETRICS):
  update('Exhaustive image and surface metrics',96)
  from .s08_metrics import run_complete_metrics
  run_complete_metrics(project,job,options)
 atomic_json(status,{'status':'complete','stage':'Complete','percent':100,'updatedAt':time.time()})


