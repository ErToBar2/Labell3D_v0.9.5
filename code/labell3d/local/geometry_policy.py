"""Scoped hooks into frozen engine stages; consistent geometry and identity contracts.

Hooks live only inside the local processing subprocess and are restored on error.
The original engine tree remains hash-verified and unchanged.
"""
from contextlib import contextmanager
from pathlib import Path
import copy
from project import read_json

GEOMETRY_CONTRACT = 'completed-group-render.v6'


def require_capture_grouping(job, membership):
    """A grouped capture cannot be split or regrouped from its saved pixels.

    Legacy individual captures remain editable. New grouped captures require
    a new projection run when membership changes, because even a merge can
    change the early visibility test and recover previously uncaptured views.
    """
    root = Path(job) / 'processing/runs/surface'
    contract = root / 'labell3d_geometry_contract.json'
    if not contract.exists() or read_json(contract).get('targetIdentity') != 'surface-group':
        return
    captured = read_json(root / 'labell3d_clean_surface_overlap_groups.json')['groups']
    partition = lambda groups: {frozenset(ids) for ids in groups.values()}
    if partition(captured) != partition(membership):
        raise ValueError('Group membership changed. Start a new projection run so complete '
                         'groups are rendered and screened together; saved group masks '
                         'cannot be reused for different groups.')

@contextmanager
def source_render_hooks():
    from annotation_reprojection import fast_pipeline
    from source_guard import retain_refined_components
    from source_completion import record_face_support
    old=fast_pipeline.adopt_supersampled_face_associations
    old_build=fast_pipeline.build_implicit_label_evidence
    def build(**kwargs):
        record=old_build(**kwargs)
        return record_face_support(record,kwargs['label'],kwargs['gbuffer'],kwargs['roi_xyxy'])
    fast_pipeline.adopt_supersampled_face_associations=lambda native,refined,**kw:retain_refined_components(old,native,refined,**kw)
    fast_pipeline.build_implicit_label_evidence=build
    try:yield
    finally:
        fast_pipeline.adopt_supersampled_face_associations=old
        fast_pipeline.build_implicit_label_evidence=old_build

@contextmanager
def guarded_robust_hooks(configuration):
    from annotation_reprojection import robust_pipeline
    from annotation_reprojection.robust_surface import SourceClusterResult
    root=configuration.paths.run_root/'surface'
    old_filter,old_write=robust_pipeline.filter_source_record,robust_pipeline.atomic_write_json
    def retained(record,mesh,settings):
        rid=record['label']['region_id'];path=root/'checkpoints/labell3d_clean_surface'/(rid+'.json')
        value=read_json(path)['payload']
        if value.get('source_guard',{}).get('schema')!='labell3d.source-boundary-guard.v1':
            raise ValueError('Source guard is missing; start a new processing version.')
        return SourceClusterResult(value,set(value['accepted_face_ids'])!=set(record['accepted_face_ids']))
    def write(path,value):
        if Path(path).name=='exact_surface_overlap_groups.json':
            data=read_json(root/'labell3d_clean_surface_overlap_groups.json')
            value={**value,'aliases':copy.deepcopy(data['aliases']),'groups':copy.deepcopy(data['groups']),
                'identity_role':'Complete surface groups for capture and quality; source records retain provenance.'}
        return old_write(path,value)
    robust_pipeline.filter_source_record,robust_pipeline.atomic_write_json=retained,write
    try:yield
    finally:robust_pipeline.filter_source_record,robust_pipeline.atomic_write_json=old_filter,old_write

@contextmanager
def association_quality_hooks(configuration):
    from annotation_reprojection import learnability
    root=configuration.paths.run_root/'surface'
    data=read_json(root/'labell3d_clean_surface_overlap_groups.json')
    old_alias,old_write=learnability.hardened_exact_implicit_overlap_aliases,learnability.atomic_write_json
    def alias(records,*args,**kwargs):
        if {r['label']['region_id'] for r in records}!=set(data['aliases']):
            raise ValueError('Quality-stage sources differ from the grouping evidence.')
        return copy.deepcopy(data['aliases']),copy.deepcopy(data['relations'])
    def write(path,value):
        if Path(path).name=='hardened_exact_surface_overlap_groups.json':
            value={**copy.deepcopy(data),'pair_diagnostics':copy.deepcopy(data['relations'])}
        return old_write(path,value)
    learnability.hardened_exact_implicit_overlap_aliases,learnability.atomic_write_json=alias,write
    try:yield
    finally:learnability.hardened_exact_implicit_overlap_aliases,learnability.atomic_write_json=old_alias,old_write
