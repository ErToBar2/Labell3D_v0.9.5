"""Fill all enclosed holes in derived labels before quality and vectorisation.

Captured mesh visibility stays immutable. No size threshold, dilation, closing,
convex hull or bridging of open gaps is applied to label masks.
"""
import cv2
import numpy as np
from annotation_reprojection.rle import decode_binary_mask_roi,encode_binary_mask_roi

POLICY='hole-free-labels.v1'

def fill_holes(values):
    values=np.asarray(values,dtype=bool)
    if values.ndim!=2:raise ValueError('A label mask must be two dimensional.')
    if not values.size or not values.any():return values.copy(),0
    background=np.pad((~values).astype(np.uint8),1,constant_values=1)
    cv2.floodFill(background,None,(0,0),2,flags=4)
    holes=background[1:-1,1:-1]==1
    return values|holes,int(np.count_nonzero(holes))

def normalize_rle(document):
    if not document:return document,0
    values,shape,offset=decode_binary_mask_roi(document);filled,count=fill_holes(values)
    return (encode_binary_mask_roi(filled,image_shape=shape,offset_xy=offset) if count else document),count

def normalize_candidates(candidates):
    result=[];total=0
    for candidate in candidates:
        row={**candidate,'components':[]}
        for component in candidate.get('components',[]):
            part=dict(component);counts={}
            for key in ('mask_rle','physical_mask_rle'):
                if part.get(key):part[key],counts[key]=normalize_rle(part[key])
            count=max(counts.values(),default=0);total+=count
            if count:part['labelMaskNormalization']={'policy':POLICY,'filledPixels':count}
            row['components'].append(part)
        result.append(row)
    return result,total

def normalize_payload(payload):
    """Read compatibility for saved runs; repaired runs store this result."""
    if payload.get('labelMaskPolicy')==POLICY:return payload
    result=dict(payload)
    for key in ('candidates','individual_candidates'):
        if key in payload:result[key],_=normalize_candidates(payload[key])
    if 'group_quality' in payload:
        result['group_quality']=[]
        for row in payload['group_quality']:
            document,count=normalize_rle(row['mask_rle'])
            result['group_quality'].append({**row,'mask_rle':document,
                'labelMaskNormalization':{'policy':POLICY,'filledPixels':count}})
    result['labelMaskPolicy']=POLICY
    return result
