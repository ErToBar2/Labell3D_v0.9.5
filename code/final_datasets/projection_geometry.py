"""Permissive geometric admissibility; never read learned/appearance quality.

Only original depth-tested capture masks are authoritative. Derived quality
masks may have filled occlusion holes and must never supply foreground pixels.
"""
import math

POLICY = dict(revision='raw-visible-geometry.v1', minimum_visible_fraction=0.10,
    minimum_incidence_p10=0.10, maximum_clipped_fraction_exclusive=0.90,
    mask_source='surface/checkpoints/candidate_store:mask_rle',
    fill_holes=False, missing_geometry='ignore', applies_to=['B','C'])


def evaluate(component):
    metrics=component.get('geometry_metrics',{})
    evidence={name:metrics.get(name) for name in
              ('visible_fraction','incidence_p10','clipped_fraction')}
    reasons=[]
    for name,value in evidence.items():
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
            reasons.append('missing_or_invalid_'+name)
    if not reasons:
        if evidence['visible_fraction'] < POLICY['minimum_visible_fraction']:
            reasons.append('almost_fully_occluded')
        if evidence['incidence_p10'] < POLICY['minimum_incidence_p10']:
            reasons.append('extreme_grazing_angle')
        if evidence['clipped_fraction'] >= POLICY['maximum_clipped_fraction_exclusive']:
            reasons.append('almost_fully_outside_sensor')
    return dict(**evidence,passed=not reasons,reasons=reasons)
