"""Standard post-projection quality policy, shared by new and saved v3 runs."""
from pathlib import Path
import hashlib,json,threading
from project import read_json,atomic_json,camera_rows,sha

# Module parameters. Explicit configuration overrides take precedence.
S06_GROUP_QUALITY_DEFAULT_WORKERS = 2


_LOCK=threading.RLock()


def _standard(individual,grouped):
    return {'schema':'labell3d.standard-quality.v1','individualPolicy':individual['policy'],
            'groupPolicy':grouped['policy'],'labelMaskPolicy':grouped['labelMaskPolicy'],
            'groupSignature':grouped['signature'],'cameraCount':grouped['cameraCount'],
            'summary':grouped['summary']}


def ensure_group_quality(job,workers=S06_GROUP_QUALITY_DEFAULT_WORKERS):
    """Use saved archive decisions, or ensure current quality for working runs."""
    import quality_repair
    from group_quality import active
    from label_masks import POLICY
    job=Path(job)
    from archive_store import locate
    archive=locate(job)
    if archive:
        archive.validate_quality()
        individual=quality_repair.active_revision(job)
        grouped=active(job)
        if grouped and grouped.get('folder')==json.loads(archive.read('group-quality.json'))['folder']:
            return _standard(individual,grouped)
    with _LOCK:
        try:
            individual=quality_repair.active_revision(job)
            expected=hashlib.sha256(json.dumps({'evidence':quality_repair.evidence(job),
                'code':sha(Path(quality_repair.__file__)),'policy':quality_repair.POLICY},sort_keys=True).encode()).hexdigest()
            grouped=active(job)
            current=individual and individual['revision']==expected and grouped and grouped.get('labelMaskPolicy')==POLICY
        except ValueError:current=False
        if not current:return run_group_quality(job,workers)
        result=_standard(individual,grouped)
        file=job/'standard-quality.json'
        if not file.exists() or read_json(file)!=result:atomic_json(file,result)
        return result


def run_group_quality(job,workers=S06_GROUP_QUALITY_DEFAULT_WORKERS):
    job=Path(job)
    spatial=job/'processing/runs/spatial'
    state=read_json(spatial/'pipeline_state.json')
    if state.get('status')!='complete' or state.get('stage')!='spatial_quality_complete':
        raise ValueError('Finish spatial quality before applying group quality.')
    units=read_json(spatial/'checkpoints/candidate_learnability.manifest.json')['units']
    cameras={Path(row['#name']).stem for row in camera_rows(job/'inputs/cameras.csv')}
    if cameras!={Path(unit['name']).stem for unit in units}:
        raise ValueError('Group quality requires a checkpoint for every calibrated camera.')
    from quality_repair import repair
    from group_quality import build,active
    from label_masks import POLICY
    individual=repair(job,require_completed=False)
    try:grouped=active(job)
    except ValueError:grouped=None
    if not grouped or grouped.get('labelMaskPolicy')!=POLICY:grouped=build(job,workers=workers)
    result=_standard(individual,grouped)
    atomic_json(job/'standard-quality.json',result)
    return result
