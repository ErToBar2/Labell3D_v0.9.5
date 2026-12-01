"""Hole-free YOLO polygons for ignored annotation pixels, class 99.

Use exact contour vertices. Split masks with holes before tracing so a rejected
ring cannot cover an accepted foreground label. Thin/degenerate components use
pixel-aligned rectangles instead of being silently discarded.
"""
import cv2
import numpy as np
from shapely.geometry import Polygon
from annotation_reprojection import dataset_constructor as dc

# Module parameters. Explicit configuration overrides take precedence.
REJECTED_LABELS_DEFAULT_X = 0
REJECTED_LABELS_DEFAULT_Y = 0
REJECTED_LABELS_DEFAULT_CONNECTIVITY = 8


REJECTED_CLASS=99


def _rectangles(mask,x=REJECTED_LABELS_DEFAULT_X,y=REJECTED_LABELS_DEFAULT_Y):
    active={};result=[]
    for iy,line in enumerate(mask):
        edges=np.flatnonzero(np.diff(np.pad(line.astype(np.int8),(1,1))))
        spans={(int(a),int(b)) for a,b in zip(edges[::2],edges[1::2])}
        for span,start in list(active.items()):
            if span not in spans:
                a,b=span;result.append((a+x,start+y,b+x,iy+y));del active[span]
        for span in spans:active.setdefault(span,iy)
    for (a,b),start in active.items():result.append((a+x,start+y,b+x,len(mask)+y))
    return [np.array([[a-.24,c-.24],[b-1+.24,c-.24],[b-1+.24,d-1+.24],[a-.24,d-1+.24]])
            for a,c,b,d in result]


def _polygons(mask,x=REJECTED_LABELS_DEFAULT_X,y=REJECTED_LABELS_DEFAULT_Y):
    if not mask.any():return []
    contours,hierarchy=cv2.findContours(mask.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    holes=[i for i,r in enumerate(hierarchy[0]) if r[3]>=0]
    if holes:
        bx,by,bw,bh=cv2.boundingRect(contours[holes[0]])
        # Split through a hole, not through a foreground polygon approximation.
        if mask.shape[1]>=mask.shape[0]:
            cut=max(1,min(mask.shape[1]-1,bx+bw//2))
            return _polygons(mask[:,:cut],x,y)+_polygons(mask[:,cut:],x+cut,y)
        cut=max(1,min(mask.shape[0]-1,by+bh//2))
        return _polygons(mask[:cut],x,y)+_polygons(mask[cut:],x,y+cut)
    result=[]
    for contour in contours:
        points=contour.reshape(-1,2)
        if len(points)<3 or not Polygon(points).is_valid or Polygon(points).area<=0:
            # A full-mask fallback also handles diagonal self-touching contours.
            return _rectangles(mask,x,y)
        result.append(points+np.array([x,y]))
    return result


def rows_for_rejected(mask):
    mask=np.asarray(mask,bool)
    if not mask.any():return []
    height,width=mask.shape
    def encode(polygons):
        return ['99 '+' '.join(f'{v:.8f}' for v in np.clip(p/np.array([width,height]),0,1).ravel()) for p in polygons]
    # A disconnected point must not force a rectangle decomposition of a large
    # neighbouring polygon. Encode each connected ROI independently.
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=REJECTED_LABELS_DEFAULT_CONNECTIVITY)
    polygons=[]
    for k in range(1,count):
        x,y,w,h,_=map(int,stats[k])
        polygons.extend(_polygons(labels[y:y+h,x:x+w]==k,x,y))
    rows=encode(polygons)
    if not np.array_equal(dc._rasterize_rows(rows,mask.shape),mask):
        rows=encode(_rectangles(mask))
    if not np.array_equal(dc._rasterize_rows(rows,mask.shape),mask):
        raise RuntimeError('Rejected YOLO polygons do not match ignored annotation pixels')
    return rows


def classes(rows):
    output={0:[],99:[]}
    for row in rows:
        value=int(row.split()[0])
        if value not in output:raise RuntimeError('Unexpected YOLO class: '+str(value))
        output[value].append(row)
    return output
