"""Shared CLI and compatibility API. Edit implementations in stages/, not here."""
from stages.common import *
from stages.configuration import dump_yaml
from stages.s01_inputs import stage_source
from stages.s02_surface_projection import CleanSurfacePipeline
from stages.s03_visibility import LockedCalibrationRobust
from stages.s04_quality import ContinuityLearnabilityPipeline
from stages.s07_export import PhotographDatasetConstructor, dataset_constructor, build_dataset, build_datasets, export_dataset
from stages.orchestrator import run

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--project',required=True);parser.add_argument('--job',required=True);args=parser.parse_args();job=Path(args.job).resolve()
 try:run(Project(args.project),job)
 except Exception as exc:
  traceback.print_exc();atomic_json(job/'status.json',{'status':'failed','stage':'Needs attention','percent':0,'error':str(exc),'updatedAt':time.time()});raise SystemExit(1)
