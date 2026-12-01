"""Immutable, camera-local corrections. Source/3D edits use review_revision instead."""
from pathlib import Path
import copy, hashlib, json, time, uuid
import numpy as np
from shapely.geometry import Polygon
from shapely import union_all,intersects_xy
from project import read_json, atomic_json
from annotation_reprojection.rle import decode_binary_mask_roi, encode_binary_mask_roi
from mask_vectors import rings

# Module parameters. Explicit configuration overrides take precedence.
VIEW_REVIEW_SAVE_3_THRESHOLD = 10000



def snapshot(job):
    path=Path(job)/'review-view-revisions.json'
    return read_json(path) if path.exists() else {'schema':'labell3d.view-review.v1','views':{}}


def document(job,camera,group,index=None):
    revision=(snapshot(job) if index is None else index)['views'].get(camera+'/'+group)
    if not revision:return None
    return read_json(Path(job)/'review-view-revisions'/revision/'revision.json')


def ring_key(values):
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


def prepare(state,run,group,camera):
    job=state.processing_job(run)
    row=next((r for r in state.camera(run,camera).get('group_quality',[]) if r['id']==group),None)
    if row is None:raise ValueError('This group has no visible label in this image.')
    mask,shape,(x,y)=decode_binary_mask_roi(row['mask_rle'])
    values=[[[float(a+x),float(b+y)] for a,b in loop] for loop in rings(mask)]
    def role(loop):
        a=np.asarray(loop);return 'outer' if float((a[:,0]*np.roll(a[:,1],-1)-a[:,1]*np.roll(a[:,0],-1)).sum())>0 else 'hole'
    return dict(group=group,camera=camera,rings=values,roles=[role(v) for v in values],base=ring_key(values),width=shape[1],height=shape[0])


def save(state,run,change):
    from review_revision import status
    job=state.processing_job(run)
    if status(job).get('status')=='running':raise ValueError('Wait for the 3D correction to finish.')
    with state.lock:
        current=prepare(state,run,change['group'],change['camera'])
        if change.get('base')!=current['base']:raise ValueError('This label changed. Reopen its editor before saving.')
        part=int(change['part']);values=current['rings']
        if not 0<=part<len(values):raise ValueError('Choose an existing polygon component.')
        points=np.asarray(change['points'],float)
        if points.ndim!=2 or points.shape[1:]!=(2,) or not 3<=len(points)<=VIEW_REVIEW_SAVE_3_THRESHOLD or not np.isfinite(points).all():raise ValueError('Invalid polygon vertices.')
        if np.any(points<0) or np.any(points[:,0]>current['width']) or np.any(points[:,1]>current['height']):raise ValueError('Keep vertices inside the image.')
        polygon=Polygon(points)
        if not polygon.is_valid or polygon.area<1:raise ValueError('Use a non-crossing polygon with at least one pixel of area.')
        original=[Polygon(loop) for loop in values]
        parents={i:min((j for j,role in enumerate(current['roles']) if role=='outer' and original[j].covers(original[i])),key=lambda j:original[j].area)
            for i,role in enumerate(current['roles']) if role=='hole'}
        values[part]=points.tolist()
        all_points=np.concatenate([np.asarray(p,float) for p in values])
        low=np.maximum(0,np.floor(all_points.min(0)).astype(int))
        high=np.minimum([current['width'],current['height']],np.ceil(all_points.max(0)).astype(int)+1)
        regions=[Polygon(loop) for loop in values]
        region=union_all([regions[i].difference(union_all([regions[h] for h,p in parents.items() if p==i]))
            for i,role in enumerate(current['roles']) if role=='outer'])
        yy,xx=np.ogrid[low[1]:high[1],low[0]:high[0]]
        # Ring coordinates are exact pixel-cell edges, not pixel centres.
        # Sampling centres preserves untouched boundaries and occlusion holes.
        mask=intersects_xy(region,xx+.5,yy+.5)
        if not mask.any():raise ValueError('The edited instance is empty.')
        revision=uuid.uuid4().hex;index=snapshot(job);key=current['camera']+'/'+current['group']
        doc=dict(schema='labell3d.view-correction.v1',id=revision,parent=index['views'].get(key),
            camera=current['camera'],group=current['group'],rings=values,roles=current['roles'],createdAt=time.time(),
            mask_rle=encode_binary_mask_roi(mask.astype(bool),image_shape=(current['height'],current['width']),offset_xy=tuple(map(int,low))))
        atomic_json(job/'review-view-revisions'/revision/'revision.json',doc)
        index['views'][key]=revision;atomic_json(job/'review-view-revisions.json',index)
        reviews=state.project.data.setdefault('reviews',{});prefix=job.name+'/'+current['camera']+'/'
        for k in list(reviews):
            if k.startswith(prefix) and (k.endswith('/image') or '/tiles/' in k):reviews.pop(k)
        reviews[prefix+'labels/'+current['group']]='unreviewed'
        atomic_json(job/'review-decisions.json',{'reviews':reviews});state.project.save()
        return dict(revision=revision,reviews=reviews,group=current['group'])


def undo(state,run,group,camera):
    job=state.processing_job(run)
    with state.lock:
        index=snapshot(job);doc=document(job,camera,group,index)
        if not doc:raise ValueError('This 2D label has no camera-local correction to undo.')
        key=camera+'/'+group
        if doc.get('parent'):index['views'][key]=doc['parent']
        else:index['views'].pop(key)
        atomic_json(job/'review-view-revisions.json',index)
        reviews=state.project.data.setdefault('reviews',{});prefix=job.name+'/'+camera+'/'
        for k in list(reviews):
            if k.startswith(prefix) and (k.endswith('/image') or '/tiles/' in k):reviews.pop(k)
        reviews[prefix+'labels/'+group]='unreviewed'
        atomic_json(job/'review-decisions.json',{'reviews':reviews});state.project.save()
        return dict(reviews=reviews,group=group)


def drop_group(job,group):
    index=snapshot(job);index['views']={k:v for k,v in index['views'].items() if not k.endswith('/'+group)}
    atomic_json(Path(job)/'review-view-revisions.json',index)


def adjust_views(job,group,views):
    result=copy.deepcopy(views)
    for row in result:
        doc=document(job,row['cameraId'],group)
        if not doc:continue
        values,_,(x,y)=decode_binary_mask_roi(doc['mask_rle']);h,w=values.shape
        row['box']=[[x,y],[x+w,y+h]];row['viewRevision']=doc['id']
    return result


def overlay(job,camera,payload,index=None):
    index=snapshot(job) if index is None else index
    changed=[key.split('/',1)[1] for key in index['views'] if key.startswith(camera+'/')]
    if not changed:return payload
    result=copy.deepcopy(payload)
    for group in changed:
        doc=document(job,camera,group,index)
        row=next((r for r in result.get('group_quality',[]) if r['id']==group),{})
        result['group_quality']=[r for r in result.get('group_quality',[]) if r['id']!=group]
        result['group_quality'].append({**row,'id':group,'mask_rle':doc['mask_rle'],'viewRevision':doc['id'],
            'status':'ignored','reasons':['view_correction_requires_manual_review']})
    return result
