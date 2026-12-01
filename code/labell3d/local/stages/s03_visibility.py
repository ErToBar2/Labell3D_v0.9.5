"""Maintained stage implementation; called by both notebook and reviewer."""
from .common import *


class LockedCalibrationRobust(RobustProjectionPipeline):
 def audit(self):
  with guarded_robust_hooks(self.configuration):return super().audit()
 def _alignment_stage(self,cameras,mesh,identity):
  # Never attach masks rendered under one camera to a corrected camera.
  # Calibration edits require a new full projection run. Trajectory diagnostics
  # are still recorded by the upstream audit and surfaced for manual review.
  store=CheckpointStore(self.run_root/'checkpoints',run_identity=identity);out={}
  for camera in cameras:
   payload={'schema_version':'camera_alignment_v2','camera_id':camera.camera_id,'status':'locked_input_calibration','correction_matrix':np.eye(4).tolist(),'diagnostics':{'refinement_applied':False,'policy':'manual-calibration-then-full-rerender'},'triggered':False}
   store.write_unit('camera_alignment',camera.camera_id,payload);out[camera.camera_id]=payload
  store.freeze_stage('camera_alignment');return out


