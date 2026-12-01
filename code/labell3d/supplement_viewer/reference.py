"""Reviewed identity merges over immutable source labels and source surfaces."""
from pathlib import Path
from project import read_json,sha


def applicable_reference_merges(job, merge_file):
    """A reviewed override expires when the referenced label job is replaced.

    A fresh pipeline run owns its automatic identities. Never transfer old
    public GT numbers to that run, even when a settings file is reused.
    """
    if not merge_file:return None
    path=Path(merge_file);document=read_json(path)
    if document.get('schema')!='labell3d.review-reference-merges.v1':
        raise ValueError('Unsupported reference merge document')
    bound=document.get('referenceJob')
    if bound and Path(bound).resolve()!=Path(job).resolve():return None
    return str(path)


def reference_partition(job, merge_file=None):
    base=Path(job)/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json'
    groups=read_json(base)['groups']
    rows={f'GT-{i+1:03d}':dict(id=f'GT-{i+1:03d}',sourceId=gid,
          sourceIds=list(members),mergedFrom=[f'GT-{i+1:03d}'])
          for i,(gid,members) in enumerate(sorted(groups.items()))}
    aliases={gid:gid for gid in rows}
    if merge_file:
        if applicable_reference_merges(job,merge_file) is None:
            raise ValueError('Reference merges belong to a different label job')
        document=read_json(Path(merge_file))
        if document.get('schema')!='labell3d.review-reference-merges.v1':
            raise ValueError('Unsupported reference merge document')
        if document.get('baseGroupingSHA256')!=sha(base):
            raise ValueError('Reference merges belong to a different frozen grouping')
        used=set()
        for merge in document.get('merges',[]):
            members=merge.get('sources',[]);target=merge.get('target')
            if (len(members)<2 or len(set(members))!=len(members) or target not in members
                    or any(g not in rows or g in used for g in members)):
                raise ValueError('Reference merges must be disjoint sets of existing groups with a retained target ID')
            used.update(members)
            row=dict(rows[target]);row['mergedFrom']=sorted(members)
            row['sourceIds']=sorted({rid for gid in members for rid in rows[gid]['sourceIds']})
            for gid in members:
                rows.pop(gid);aliases[gid]=target
            rows[target]=row
    return [rows[key] for key in sorted(rows)],aliases
