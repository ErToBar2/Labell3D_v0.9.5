"""Combine recorded P3 evidence into effective quality."""
from .common import EffectiveQualityPipeline

def run_effective(configuration, quality_file):
    stage = EffectiveQualityPipeline(configuration, base_learnability_run='p3', run_name='quality', learnability_file=quality_file)
    stage.audit()
    stage.run()
