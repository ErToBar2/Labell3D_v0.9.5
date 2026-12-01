"""Export v1.1: preserve A, use permissive 50-pixel geometry for B/C.

Legacy 500-pixel support remains solely for the unchanged A baseline.
B/C geometric checks never consult the observation quality filter.
"""
import cv2
import numpy as np

# Sampling and execution defaults.
CROP_SUPPORT_PARAM_USABLE_SUPPORT_VARIANT = 'B'


MINIMUM_FRAGMENT_PIXELS = 500
POLICY = dict(minimum_fragment_pixels=MINIMUM_FRAGMENT_PIXELS,
              connectivity=8, minimum_solid_block=[2, 2],
              unusable_fragment_value=255, applies_to=['A', 'B', 'C'])

BC_REVISION = 'bc-geometry-50px-visible.v1'
BC_POLICY = dict(revision=BC_REVISION, minimum_fragment_pixels=50, connectivity=8,
    minimum_solid_block=[3,3], minimum_core_fraction=0.10,
    clipping_edge_band_pixels=3, maximum_edge_band_fraction=0.90,
    unusable_fragment_value=255, applies_to=['B','C'])
SEAM_NEIGHBOR_RADIUS_PX = 1


def legacy_support(mask):
    """Return usable support and per-component reasons without changing pixels.

    A solid 2x2 block rules out points and raster lines, including curved or
    diagonal one-pixel traces. Disconnected specks cannot pool their areas.
    Analyze the tight ROI to avoid full-tile connected-component work.
    """
    mask = np.asarray(mask, bool)
    good = np.zeros_like(mask)
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return good, []
    x0, y0, x1, y1 = int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1
    roi = mask[y0:y1, x0:x1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(roi.astype(np.uint8), connectivity=POLICY['connectivity'])
    decisions = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        component = labels[y:y+h, x:x+w] == index
        reasons = []
        if area < POLICY['minimum_fragment_pixels']:
            reasons.append('below_export_fragment_area')
        kernel_height,kernel_width = POLICY['minimum_solid_block']
        two_dimensional = w >= kernel_width and h >= kernel_height and bool(np.any(
            cv2.erode(component.astype(np.uint8),np.ones((kernel_height,kernel_width),np.uint8),
                      borderType=cv2.BORDER_CONSTANT,borderValue=0)))
        if not two_dimensional:
            reasons.append('no_two_dimensional_pixel_interior')
        if not reasons:
            good[y0+y:y0+y+h, x0+x:x0+x+w] |= component
        decisions.append(dict(pixels=area, box=[x0+x, y0+y, w, h],
                              usable=not reasons, reasons=reasons))
    return good, decisions





def _across(edge, line, origin, shape, reference):
    """Does this connected crop fragment continue across this internal seam?"""
    if reference is None:return False
    rx,ry,values=reference;ox,oy=origin;h,w=shape
    positions=np.flatnonzero(line)
    for shift in range(-SEAM_NEIGHBOR_RADIUS_PX,SEAM_NEIGHBOR_RADIUS_PX+1):
        if edge in ('left','right'):
            xx=np.full(len(positions),ox-1 if edge=='left' else ox+w)-rx
            yy=positions+oy+shift-ry
        else:
            xx=positions+ox+shift-rx
            yy=np.full(len(positions),oy-1 if edge=='top' else oy+h)-ry
        valid=(xx>=0)&(yy>=0)&(xx<values.shape[1])&(yy<values.shape[0])
        if np.any(values[yy[valid],xx[valid]]):return True
    return False


def usable_support(mask, *, variant=CROP_SUPPORT_PARAM_USABLE_SUPPORT_VARIANT, origin=(0,0), sensor_shape=None, reference=None, validation_only=False):
    if variant=='A':return legacy_support(mask)
    mask=np.asarray(mask,bool);good=np.zeros_like(mask);decisions=[]
    yy,xx=np.nonzero(mask)
    if not len(xx):return good,decisions
    x0,y0,x1,y1=int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask[y0:y1,x0:x1].astype(np.uint8),connectivity=BC_POLICY['connectivity'])
    for k in range(1,count):
        x,y,w,h,area=map(int,stats[k]);part=labels[y:y+h,x:x+w]==k
        core=cv2.erode(part.astype(np.uint8),np.ones(tuple(BC_POLICY['minimum_solid_block']),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        core_pixels=int(core.sum());reasons=[]
        if area<BC_POLICY['minimum_fragment_pixels']:reasons.append('below_export_fragment_area')
        if core_pixels==0 or (not validation_only and core_pixels/area<BC_POLICY['minimum_core_fraction']):reasons.append('near_one_dimensional_support')
        gx,gy=x0+x,y0+y;edges=[];frame_edges=[];rim=np.zeros_like(part)
        if not validation_only:
            sides={'left':(gx==0,part[:,0],gy), 'right':(gx+w==mask.shape[1],part[:,-1],gy),
                   'top':(gy==0,part[0],gx),'bottom':(gy+h==mask.shape[0],part[-1],gx)}
            for side,(touches,trace,start) in sides.items():
                if not touches or not trace.any():continue
                physical=sensor_shape is not None and {'left':origin[0]==0,'top':origin[1]==0,
                    'right':origin[0]+mask.shape[1]==sensor_shape[1],
                    'bottom':origin[1]+mask.shape[0]==sensor_shape[0]}[side]
                line=np.zeros(mask.shape[0] if side in ('left','right') else mask.shape[1],bool)
                line[start:start+len(trace)]=trace
                if not physical and not _across(side,line,origin,mask.shape,reference):continue
                edges.append(side)
                if physical:frame_edges.append(side)
                if side=='left':rim[:,:BC_POLICY['clipping_edge_band_pixels']]=True
                elif side=='right':rim[:,-BC_POLICY['clipping_edge_band_pixels']:]=True
                elif side=='top':rim[:BC_POLICY['clipping_edge_band_pixels'],:]=True
                else:rim[-BC_POLICY['clipping_edge_band_pixels']:,:]=True
        edge_pixels=int((part&rim).sum())
        if edges and edge_pixels/area>=BC_POLICY['maximum_edge_band_fraction']:
            reasons.append('frame_edge_only_remnant' if frame_edges else 'tile_edge_only_remnant')
        if not reasons:good[gy:gy+h,gx:gx+w]|=part
        decisions.append(dict(pixels=area,box=[gx,gy,w,h],core_pixels=core_pixels,
            clipping_edges=edges,frame_edges=frame_edges,edge_band_pixels=edge_pixels,
            usable=not reasons,reasons=reasons))
    return good,decisions
