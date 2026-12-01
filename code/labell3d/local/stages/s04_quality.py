"""Maintained stage implementation; called by both notebook and reviewer."""
from .common import *


class ContinuityLearnabilityPipeline(LearnabilityPipeline):
 def audit(self):
  with association_quality_hooks(self.configuration):return super().audit()


