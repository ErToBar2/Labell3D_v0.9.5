"""Labell3d adapter to the frozen paper engine; never writes into its original tree."""
from __future__ import annotations
import argparse,base64,copy,csv,json,math,os,shutil,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
from graphics import configure as configure_graphics
configure_graphics()
ENGINE=HERE.parent/'engine'
sys.path.insert(0,str(ENGINE/'src'));os.environ['ANNOTATION_REPROJECTION_ROOT']=str(ENGINE)
from project import Project,atomic_json,read_json,sha,camera_rows
from dataset_variants import VARIANTS,selected_variants,reviewed_cameras,require_reviewed_export
import numpy as np
import yaml
from annotation_reprojection.config import load_configuration
from annotation_reprojection.fast_pipeline import AnnotationReprojectionPipeline, _exact_fallback_fragments_for_face
from annotation_reprojection.surface_paint import fragment_world_vertices
from annotation_reprojection.robust_pipeline import RobustProjectionPipeline,load_robustness_configuration
from annotation_reprojection.robust_surface import filter_source_record
from annotation_reprojection.checkpoints import CheckpointStore
from annotation_reprojection.hashing import canonical_json_sha256
from surface_association import associate, SurfaceFootprints, policy_config
from source_guard import filter_source
from geometry_policy import source_render_hooks, guarded_robust_hooks, association_quality_hooks
from annotation_reprojection.learnability import LearnabilityPipeline
from annotation_reprojection.effective_quality import EffectiveQualityPipeline
from annotation_reprojection.spatial_quality import SpatialQualityPipeline
from annotation_reprojection.dataset_constructor import load_constructor_configuration,UniversalDatasetConstructor


__all__ = [name for name in globals() if not name.startswith('__')]
