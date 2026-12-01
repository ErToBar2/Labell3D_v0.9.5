"""Spatial restrictions: audit by default; enforcement must be selected."""
from .common import SpatialQualityPipeline

# Sampling and execution defaults.
S06_SPATIAL_QUALITY_PARAM_RUN_SPATIAL_MODE = 'audit'


def run_spatial(configuration, quality_file, mode=S06_SPATIAL_QUALITY_PARAM_RUN_SPATIAL_MODE):
    stage = SpatialQualityPipeline(configuration, parent_run='quality', run_name='spatial', learnability_file=quality_file, mode=mode)
    stage.audit()
    stage.run()
