"""File identities, verified copies and source signatures for tile exports."""
import hashlib
import json
import os
import shutil
from pathlib import Path
from project import sha
from .artifact_integrity import sha as artifact_sha

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def link(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if artifact_sha(source)!=artifact_sha(target):
            raise RuntimeError('Existing artifact differs: '+str(target))
        return
    try:
        os.link(source,target)
    except OSError:
        shutil.copy2(source,target)


def inputs_signature(job):
    files=['config/quality.yaml','metrics/complete/complete.json','metrics/complete/groups.json',
           'metrics/complete/unregistered_2d_labels.json',
           'metrics/complete/native-original-support/inventory.json','group-quality.json','review-quality.json',
           'review-identities.json','regrouped-identities.json','source-quality.json',
           'processing/runs/surface/labell3d_clean_surface_overlap_groups.json']
    return {name:sha(job/name) for name in files if (job/name).exists()}


def safe_stage(state,camera):
    base=(Path(state)/'inflight').resolve();path=(base/camera).resolve()
    if path.parent!=base or path==base:raise ValueError('Unsafe camera staging path')
    return path
