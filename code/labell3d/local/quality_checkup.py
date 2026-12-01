"""Repair completed v3 runs from saved projections and audit every label mask.

Usage: python local/quality_checkup.py JOB --report REPORT [--frames]
Backups preserve prior revision pointers; scientific checkpoints are never edited.
"""
from pathlib import Path
import argparse,json,sys,time,shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

# Module parameters. Explicit configuration overrides take precedence.
QUALITY_CHECKUP_DEFAULT_WORKERS = 4
QUALITY_CHECKUP_DEFAULT_FRAMES = False

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine/src'))
from project import read_json,atomic_json,sha
from stages.s06_group_quality import ensure_group_quality
from group_quality import active,apply_source_reviews,source_exclusions
from label_masks import POLICY,normalize_rle
from geometry_policy import GEOMETRY_CONTRACT


def checkup(job,report,workers=QUALITY_CHECKUP_DEFAULT_WORKERS,frames=QUALITY_CHECKUP_DEFAULT_FRAMES):
    job=Path(job).resolve();report=Path(report).resolve();report.mkdir(parents=True,exist_ok=True)
    assert read_json(job/'status.json')['status']=='complete','Only completed runs can be repaired.'
    assert read_json(job/'result.json')['geometryContract'] in ('clean-before-render.v3','clean-group-render.v4','completed-group-render.v5',GEOMETRY_CONTRACT),'A geometry rerun is required.'
    before=report/'before';before.mkdir(exist_ok=True)
    for name in ('group-quality.json','review-quality.json','standard-quality.json','source-quality.json','result.json'):
        if (job/name).exists() and not (before/name).exists():shutil.copy2(job/name,before/name)
    evidence=['inputs/cameras.csv','processing/runs/surface/input_manifest.json',
              'processing/runs/surface/labell3d_clean_surface_overlap_groups.json',
              'processing/runs/surface/checkpoints/labell3d_clean_surface.manifest.json',
              'processing/runs/spatial/checkpoints/candidate_learnability.manifest.json',
              'processing/runs/spatial/checkpoints/source_learnability.manifest.json']
    hashes={name:sha(job/name) for name in evidence};atomic_json(before/'evidence.json',hashes)
    started=time.perf_counter();standard=ensure_group_quality(job,workers)
    revision=active(job);assert revision['labelMaskPolicy']==POLICY
    folder=job/revision['folder']/'candidates';exclusions=source_exclusions(job)
    units=read_json(job/'processing/runs/spatial/checkpoints/candidate_learnability.manifest.json')['units']
    prior=read_json(before/'group-quality.json') if (before/'group-quality.json').exists() else None
    counts=Counter();changes=[]
    def audit(unit):
        raw=job/'processing/runs/spatial/checkpoints/candidate_learnability'/unit['name']
        assert sha(raw)==unit['sha256'],str(raw)
        data=read_json(folder/unit['name']);assert data['parentSHA256']==unit['sha256']
        payload=apply_source_reviews(data['payload'],exclusions);count=Counter(cameras=1);changed=[]
        assert payload['labelMaskPolicy']==POLICY
        assert {r['id'] for r in payload['group_quality']}=={r['region_id'] for r in payload['candidates']}
        documents=[r['mask_rle'] for r in payload['group_quality']]
        for name in ('candidates','individual_candidates'):
            documents.extend(c[k] for r in payload.get(name,[]) for c in r['components']
                             for k in ('mask_rle','physical_mask_rle') if c.get(k))
        for document in documents:
            count['maskDocuments']+=1;assert normalize_rle(document)[1]==0,f'Hole remains in {unit["name"]}'
        count.update(r['status'] for r in payload['group_quality'])
        if prior:
            old=apply_source_reviews(read_json(job/prior['folder']/'candidates'/unit['name'])['payload'],exclusions)
            originals={r['id']:r for r in old['group_quality']}
            for row in payload['group_quality']:
                previous=originals.get(row['id'])
                if previous:
                    filled=normalize_rle(previous['mask_rle'])[1]
                    count['filledPixels']+=filled;count['repairedGroupViews']+=bool(filled)
                    if row['status']!=previous['status']:changed.append({'camera':raw.stem,'group':row['id'],'before':previous['status'],'after':row['status'],'reasons':row['reasons']})
        return count,changed
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(count,changed) in enumerate(pool.map(audit,units),1):
            counts.update(count);changes.extend(changed)
            if i%500==0:print(f'Audit {job.name}: {i}/{len(units)}',flush=True)
    assert counts['cameras']==standard['cameraCount']
    assert all(sha(job/name)==value for name,value in hashes.items())
    result={'job':str(job),'standard':standard,'audit':dict(counts),'remainingLabelHoles':0,
            'qualityDecisionChanges':changes,'rawEvidenceUnchanged':True,'seconds':time.perf_counter()-started}
    atomic_json(report/'checkup.json',result)
    if frames:
        from review_frames import precompute
        precompute(job);result['frameCache']=read_json(job/'review-display/frame-progress.json')
        atomic_json(report/'checkup.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='qualityDecisionChanges'},indent=2),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('job',type=Path)
    parser.add_argument('--report',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--frames',action='store_true');args=parser.parse_args()
    checkup(args.job,args.report,args.workers,args.frames)
