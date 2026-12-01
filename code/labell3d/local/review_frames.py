"""Precomputed display vectors; no dataset constructor on image navigation."""
from pathlib import Path
import hashlib,json,time,threading
from project import read_json,atomic_json,sha
from surfaces import ENGINE
from mapping_display import camera_mappings,serialize_mappings
from quality_repair import revised_payload
from group_quality import camera_payload
from archive_store import exists,locate

# Module parameters. Explicit configuration overrides take precedence.
REVIEW_FRAMES_DEFAULT_MAX_WORKERS = 6

_LOCK=threading.RLock()
_SIGNATURES={}

def signature(job):
 job=Path(job).resolve();files=[job/name for name in ('result.json','review-quality.json','group-quality.json','source-quality.json','review-identities.json','regrouped-identities.json')]+[Path(__file__),Path(__file__).with_name('mapping_display.py'),Path(__file__).with_name('group_quality.py'),Path(__file__).with_name('label_masks.py')]
 files.extend([job/'review-revisions.json',Path(__file__).with_name('review_revision.py')])
 files.extend([job/'review-view-revisions.json',Path(__file__).with_name('view_review.py')])
 stamp=tuple((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in files if p.exists());key=str(job)
 if key not in _SIGNATURES or _SIGNATURES[key][0]!=stamp:
  _SIGNATURES[key]=(stamp,hashlib.sha256(json.dumps({str(p):sha(p) for p in files if p.exists()},sort_keys=True).encode()).hexdigest())
 return _SIGNATURES[key][1]

def frame(job,camera):
 job=Path(job).resolve()
 if Path(camera).name!=camera or any(c in camera for c in '/\\:'):raise ValueError('Invalid camera identifier.')
 sig=signature(job);file=job/'review-display/frames'/sig/(camera+'.json')
 if file.exists():return read_json(file)
 with _LOCK:
  if file.exists():return read_json(file)
  path=job/'processing/runs/spatial/checkpoints/candidate_learnability'/(camera+'.json')
  if not exists(path):raise ValueError('No saved camera projection.')
  payload=camera_payload(job,camera,revised_payload(job,camera,read_json(path)['payload']))
  from review_revision import overlay_payload,overlay_mappings
  payload=overlay_payload(job,camera,payload)
  mappings=camera_mappings(job,camera,payload,'C')
  mappings=overlay_mappings(job,camera,mappings,payload)
  summaries=[{k:v for k,v in row.items() if k!='mask_rle'} for row in payload.get('group_quality',[])]
  result={'schema':'labell3d.review-frame.v2','cameraId':camera,'signature':sig,'mappings':serialize_mappings(mappings),'groupQuality':summaries,
          'note':'One physical-group outline. Grey denotes ignored damage. Individuals retain the original evidence.'}
  atomic_json(file,result);return result

def _prepare(item):
 job,camera=item;frame(job,camera);return camera


def precompute(job):
 job=Path(job).resolve();files=sorted((job/'processing/runs/spatial/checkpoints/candidate_learnability').glob('*.json'));sig=signature(job)
 # Start with the views people see first, then all remaining registered images.
 from review_groups import identity_groups,group_views
 first=[]
 for gid in identity_groups(job):first.extend(v['cameraId'] for v in group_views(job,gid)['views'][:4])
 cameras=list(dict.fromkeys([*first,*(p.stem for p in files)]))
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=REVIEW_FRAMES_DEFAULT_MAX_WORKERS) as pool:
  for i,camera in enumerate(pool.map(_prepare,((job,camera) for camera in cameras),chunksize=8),1):
   if signature(job)!=sig:raise ValueError('Review evidence changed while precomputing; restart preparation.')
   if i%25==0 or i==len(cameras):
    atomic_json(job/'review-display/frame-progress.json',{'status':'complete' if i==len(cameras) else 'running','completed':i,'total':len(cameras),'signature':sig,'updatedAt':time.time()})
    print(f'Review vectors {i}/{len(cameras)}',flush=True)
 return {'signature':sig,'cameras':len(cameras)}

_JOBS={}

def schedule(job):
 """Warm every saved view without delaying the visible image or quality toggle."""
 if locate(job):return  # ZIP-backed runs build display vectors only as requested.
 job=Path(job).resolve();sig=signature(job);key=str(job)
 progress=job/'review-display/frame-progress.json'
 if progress.exists():
  value=read_json(progress)
  if value.get('signature')==sig and value.get('status')=='complete':return
 with _LOCK:
  previous=_JOBS.get(key)
  if previous and previous.is_alive():return
  def work():
   try:precompute(job)
   except Exception as error:atomic_json(progress,{'status':'failed','signature':sig,'error':str(error),'updatedAt':time.time()})
  thread=threading.Thread(target=work,daemon=True,name='review-vector-cache');_JOBS[key]=thread;thread.start()

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('job',type=Path);args=parser.parse_args();print(precompute(args.job))
