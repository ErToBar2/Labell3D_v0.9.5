"""Read saved quality in release processes; never refresh completed source jobs.

The interactive constructor normally refreshes stale quality. Export releases
must instead verify their sealed inputs, even when dependencies are relocated.
Hooks are local to the controller/worker process, not the reviewer application.
"""
from pathlib import Path
from project import read_json,sha

# Module parameters. Explicit configuration overrides take precedence.
FROZEN_QUALITY_DEFAULT_WORKERS = 2


_EXPECTED={}


def _active(job):
    job=Path(job).resolve();expected=_EXPECTED.get(job)
    if expected is None:raise RuntimeError('Unregistered frozen quality job: '+str(job))
    for name in ('group-quality.json','review-quality.json','config/quality.yaml',
                 'review-identities.json','regrouped-identities.json','source-quality.json'):
        path=job/name
        actual=sha(path) if path.exists() else None
        if actual!=expected.get(name):raise RuntimeError('Frozen quality input changed: '+str(path))
    return read_json(job/'group-quality.json')


def _ensure(job,workers=FROZEN_QUALITY_DEFAULT_WORKERS):
    grouped=_active(job)
    return dict(policy='read-only-release-quality',groupSignature=grouped['signature'])


def _no_refresh(*args,**kwargs):
    raise RuntimeError('A release export must not recompute saved quality')


def activate(job,inputs):
    import group_quality
    import stages.s06_group_quality as stage
    _EXPECTED[Path(job).resolve()]=dict(inputs)
    _active(job)
    group_quality.active=_active
    group_quality.build=_no_refresh
    stage.ensure_group_quality=_ensure
    stage.run_group_quality=_no_refresh
