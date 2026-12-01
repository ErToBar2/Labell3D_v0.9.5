"""Human decisions layered over saved geometry, independent of automatic quality."""
import copy
from pathlib import Path
from project import atomic_json

DECISIONS=('unreviewed','accepted','rejected')

def effective(reviews,run,group,camera=None):
 group_value=reviews.get(f'{run}/groups/{group}','unreviewed')
 if group_value=='rejected':return 'rejected'
 key=f'{run}/{camera}/labels/{group}'
 return reviews[key] if camera and key in reviews else group_value

def review_label(state,job_id,gid,camera,decision):
 from review_groups import group_views
 if decision not in DECISIONS:raise ValueError('Invalid label decision.')
 job=state.processing_job(job_id)
 if camera not in {v['cameraId'] for v in group_views(job,gid)['views']}:raise ValueError('This damage is not visible in that camera.')
 reviews=state.project.data.setdefault('reviews',{});key=f'{job.name}/{camera}/labels/{gid}'
 value='unreviewed' if effective(reviews,job.name,gid,camera)==decision and decision!='unreviewed' else decision
 reviews[key]=value;state.project.save()
 atomic_json(job/'review-decisions.json',{'reviews':reviews})
 return {'reviews':reviews,'decision':value,'effective':effective(reviews,job.name,gid,camera)}

def apply_payload(payload,reviews,run,camera,aliases=None):
 """Used for D only. Acceptance can retain a manually reviewed visible footprint."""
 aliases=aliases or {};result=copy.deepcopy(payload)
 for row in result.get('group_quality',[]):
  value=effective(reviews,run,row['id'],camera)
  row['manualDecision']=value
  if value in ('accepted','rejected'):
   row.update(status='accepted' if value=='accepted' else 'ignored',reasons=['manual_'+value])
 for candidate in result.get('candidates',[]):
  gid=aliases.get(candidate['region_id'],candidate['region_id']);value=effective(reviews,run,gid,camera)
  for component in candidate.get('components',[]):
   if value in ('accepted','rejected'):
    component['decision']={**component.get('decision',{}),'status':'accepted' if value=='accepted' else 'reject_manual_review','reason_codes':['manual_'+value]}
 return result
