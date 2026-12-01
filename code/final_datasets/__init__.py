"""Reproducible spatial A/B/C release exports from saved Labell3d v3 runs."""
from pathlib import Path
import os
import sys

_CODE = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get('FINAL_DATASET_WORKSPACE', str(_CODE.parent if _CODE.name=='code' else Path.cwd()))).resolve()
APP = Path(os.environ.get('FINAL_DATASET_APP', str(_CODE / 'labell3d'))).resolve()
sys.path[:0] = [str(APP / 'local'), str(APP / 'engine/src')]
os.environ['ANNOTATION_REPROJECTION_ROOT'] = str(APP / 'engine')

VARIANTS = {'A': 'A_OriginalOnly', 'B': 'B_ProjectedAll', 'C': 'C_QualityFilter'}
ROLES = ('train', 'valid', 'test')


def pipeline_implementation():
    """Fingerprint the exact dependency tree used by this process's workers."""
    import hashlib
    return {p.relative_to(APP).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for tree in ('local','engine/src','engine/configs')
            for p in sorted((APP/tree).rglob('*')) if p.suffix in ('.py','.yaml')}
