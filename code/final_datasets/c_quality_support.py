"""Paper size/width gates on the actual C fragment after all clipping."""
import cv2
import numpy as np

DISTANCE_TRANSFORM_MASK_SIZE = 5
RIDGE_NEIGHBORHOOD_PIXELS = 3
RIDGE_TOLERANCE_PX = 1e-6
SIZE_TOLERANCE_PX = 1e-6
STABLE_WIDTH_QUANTILE = 0.20
STABLE_WIDTH_WEIGHT_POWER = 2

POLICY=dict(revision='c-paper-crop-500px-16px.v1',minimum_fragment_pixels=500,
    minimum_principal_minor_axis_px=16.,minimum_stable_transverse_width_px=16.,
    connectivity=8,stage='after raw visibility, crop and split clipping',
    rejected_value=255,applies_to=['C'])


def support(mask):
    good=np.zeros_like(mask,dtype=bool);decisions=[]
    yy,xx=np.nonzero(mask)
    if not len(xx):return good,decisions
    ox,oy=int(xx.min()),int(yy.min());w,h=int(xx.max())-ox+1,int(yy.max())-oy+1
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask[oy:oy+h,ox:ox+w].astype(np.uint8),connectivity=POLICY['connectivity'])
    for k in range(1,n):
        x,y,cw,ch,area=map(int,stats[k]);part=labels[y:y+ch,x:x+cw]==k
        reasons=[];minor=None;width=None
        if area<POLICY['minimum_fragment_pixels']:reasons.append('c_crop_below_500_pixels')
        if not reasons:
            points=np.column_stack(np.nonzero(part)).astype(np.float64)
            points-=points.mean(axis=0)
            _,basis=np.linalg.eigh(points.T@points)
            minor=float(np.min(np.ptp(points@basis,axis=0)+1.))
            distance=cv2.distanceTransform(np.pad(part.astype(np.uint8),1),cv2.DIST_L2,DISTANCE_TRANSFORM_MASK_SIZE)[1:-1,1:-1]
            ridge=(distance>=cv2.dilate(distance,np.ones((RIDGE_NEIGHBORHOOD_PIXELS,RIDGE_NEIGHBORHOOD_PIXELS),np.uint8))-RIDGE_TOLERANCE_PX)&(distance>0)
            widths=np.sort(2*distance[ridge]);weights=widths.astype(float)**STABLE_WIDTH_WEIGHT_POWER
            width=float(widths[min(len(widths)-1,np.searchsorted(np.cumsum(weights),STABLE_WIDTH_QUANTILE*weights.sum()))]) if len(widths) else 0.
            if minor<POLICY['minimum_principal_minor_axis_px']-SIZE_TOLERANCE_PX:reasons.append('c_crop_minor_axis_below_16_pixels')
            if width<POLICY['minimum_stable_transverse_width_px']-SIZE_TOLERANCE_PX:reasons.append('c_crop_transverse_width_below_16_pixels')
        if not reasons:good[oy+y:oy+y+ch,ox+x:ox+x+cw]|=part
        decisions.append(dict(box=[ox+x,oy+y,cw,ch],pixels=area,principal_minor_axis_px=minor,
            stable_transverse_width_px=width,passed=not reasons,reasons=reasons))
    return good,decisions
