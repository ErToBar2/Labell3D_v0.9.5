"""Compact, class-0-only YOLO contours. Never encode pixels as rectangles."""
import cv2
import numpy as np
from shapely.geometry import Polygon,LineString,Point,box
from shapely import make_valid,set_precision
from shapely.ops import split,unary_union,nearest_points
from shapely.errors import ShapelyError
from .crop_support import usable_support
from .hole_cleanup import fill_small_holes, POLICY as HOLE_POLICY

# Sampling and execution defaults.
CLEAN_LABELS_PARAM_CELL_OUTLINE_VARIANT = 'B'
CLEAN_LABELS_PARAM_CELL_OUTLINE_SAMPLING_SCHEDULE = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)
CLEAN_LABELS_PARAM_CONTOURS_VARIANT = 'B'
CLEAN_LABELS_PARAM_SERIALIZE_POLYGON_SNAPPED = 1e-06
CLEAN_LABELS_PARAM_CONTOURS_SAMPLING_SCHEDULE = (0.51, 0.76)
CLEAN_LABELS_PARAM_CONTOURS_SAMPLING_SCHEDULE_2 = (0.0, 0.24)
CLEAN_LABELS_PARAM_CONTOURS_SAMPLING_SCHEDULE_3 = (1.0, 0.75, 0.5, 0.25, 0.0)


# Module parameters. Explicit configuration overrides take precedence.
CLEAN_LABELS_WITHOUT_HOLES_OPENING_SETTING = 0.01
CLEAN_LABELS_DEFAULT_CAP_STYLE = 3
CLEAN_LABELS_DEFAULT_JOIN_STYLE = 2
CLEAN_LABELS_CELL_OUTLINE_GEOMETRY_SETTING = 0.01
CLEAN_LABELS_DEFAULT_CONNECTIVITY = 8
CLEAN_LABELS_RASTERIZE_LEN_FIELDS_THRESHOLD = 7
CLEAN_LABELS_CELL_OUTLINE_BUFFER_SETTING = 0.02
CLEAN_LABELS_DEFAULT_CAP_STYLE_2 = 2
CLEAN_LABELS_CONTOURS_LEN_TRACED_J_THRESHOLD = 3


POLICY=dict(revision='yolo-contours-class0.v3',classes=[0],coordinate_decimals=6,maximum_simplification_px=1.0,
    minimum_component_iou=.85,minimum_precision=.90,minimum_recall=.90,
    minimum_polygon_pixels=50,rectangle_fallback=False,maximum_topology_repair_buffer_px=.24,
    holes='fill enclosed same-class voids up to 256 native pixels; preserve larger holes, open gaps and forbidden pixels',
    tiny_hole_cleanup=HOLE_POLICY,
    masks='binary rasterization of the final YOLO polygons')


def polygons(geometry):
    if geometry.is_empty:return []
    if geometry.geom_type=='Polygon':return [geometry] if geometry.area>0 else []
    return [p for part in getattr(geometry,'geoms',[]) for p in polygons(part)]


def without_holes(poly):
    """Encode a void in one simple outline via a 0.02 px connecting opening."""
    if not poly.interiors:return [poly]
    hole=Polygon(poly.interiors[0]);point=hole.representative_point()
    first,last=nearest_points(hole.boundary,poly.exterior)
    opening=LineString([first,last]).buffer(CLEAN_LABELS_WITHOUT_HOLES_OPENING_SETTING,cap_style=CLEAN_LABELS_DEFAULT_CAP_STYLE,join_style=CLEAN_LABELS_DEFAULT_JOIN_STYLE)
    opened=polygons(poly.difference(opening))
    if opened and sum(len(p.interiors) for p in opened)<len(poly.interiors):
        return [part for p in opened for part in without_holes(p)]
    x0,y0,x1,y1=poly.bounds;options=[]
    for line in (LineString([(x0-1,point.y),(x1+1,point.y)]),
                 LineString([(point.x,y0-1),(point.x,y1+1)])):
        pieces=polygons(split(poly,line))
        if len(pieces)>1 and sum(len(p.interiors) for p in pieces)<len(poly.interiors):
            options.append(pieces)
    if not options:raise ValueError('Cannot represent occlusion hole as simple contour polygons')
    pieces=min(options,key=lambda ps:(len(ps),sum(len(p.exterior.coords) for p in ps)))
    return [part for p in pieces for part in without_holes(p)]


def rasterize(rows,shape):
    mask=np.zeros(shape,np.uint8)
    for row in rows:
        fields=row.split()
        if fields[0]!='0' or len(fields)<CLEAN_LABELS_RASTERIZE_LEN_FIELDS_THRESHOLD or len(fields)%2!=1:
            raise ValueError('Expected a class 0 YOLO segmentation polygon')
        points=np.array(list(map(float,fields[1:])),float).reshape(-1,2)
        if not np.isfinite(points).all() or np.any(points<0) or np.any(points>1):
            raise ValueError('Polygon extends outside the crop')
        points=np.rint(points*[shape[1],shape[0]]).astype(np.int32)
        cv2.fillPoly(mask,[points],1)
    return mask.astype(bool)


def serialize_polygon(poly,offset,shape):
    """Snap topology to the actual six-decimal YOLO grid before writing text.

    Checking a high-precision polygon before decimal serialization is insufficient:
    near-coincident hole openings can cross after rounding. GEOS precision reduction
    removes collapsed edges while preserving valid polygon topology.
    """
    absolute=np.clip(np.asarray(poly.exterior.coords[:-1])+offset,[0,0],[shape[1]-1,shape[0]-1])
    try:
        normalized=make_valid(Polygon(absolute/[shape[1],shape[0]]))
        snapped=set_precision(normalized,CLEAN_LABELS_PARAM_SERIALIZE_POLYGON_SNAPPED,mode='valid_output')
    except ShapelyError:return []
    rows=[]
    for part in polygons(snapped):
        if part.interiors:return []
        coords=np.asarray(part.exterior.coords[:-1])
        line='0 '+' '.join(f'{value:.6f}' for value in coords.ravel())
        written=Polygon(np.array(list(map(float,line.split()[1:]))).reshape(-1,2))
        if not written.is_valid or written.area<=0 or not Polygon(np.asarray(written.exterior.coords)*[shape[1],shape[0]]).is_valid:return []
        rows.append(line)
    return rows


def cell_outline(part,offset,shape,blocked,variant=CLEAN_LABELS_PARAM_CELL_OUTLINE_VARIANT):
    """Trace the union of pixel cells when centre-line contours lose thin necks.

    Horizontal runs are only an internal raster-to-boundary construction. Export
    the dissolved outline, never individual cells/runs or rectangle substitutes.
    A tiny inset makes rounding land on the captured pixel centres. Narrow links
    retain diagonal foreground contact without filling adjacent background pixels.
    """
    runs=[]
    for y,row in enumerate(part):
        ends=np.flatnonzero(np.diff(np.pad(row.astype(np.int8),(1,1))))
        for a,b in ends.reshape(-1,2):runs.append(box(a-.5,y-.5,b-.5,y+.5))
    geometry=unary_union(runs).buffer(-CLEAN_LABELS_CELL_OUTLINE_GEOMETRY_SETTING,join_style=CLEAN_LABELS_DEFAULT_JOIN_STYLE);links=[]
    for y,x in np.argwhere(part[:-1,:-1]&part[1:,1:]&~part[1:,:-1]&~part[:-1,1:]):
        links.append(LineString([(x,y),(x+1,y+1)]).buffer(CLEAN_LABELS_CELL_OUTLINE_BUFFER_SETTING,cap_style=CLEAN_LABELS_DEFAULT_CAP_STYLE_2,join_style=CLEAN_LABELS_DEFAULT_JOIN_STYLE))
    for y,x in np.argwhere(part[1:,:-1]&part[:-1,1:]&~part[:-1,:-1]&~part[1:,1:]):
        links.append(LineString([(x+1,y),(x,y+1)]).buffer(CLEAN_LABELS_CELL_OUTLINE_BUFFER_SETTING,cap_style=CLEAN_LABELS_DEFAULT_CAP_STYLE_2,join_style=CLEAN_LABELS_DEFAULT_JOIN_STYLE))
    geometry=unary_union([geometry,*links]);area=int(part.sum())
    for tolerance in CLEAN_LABELS_PARAM_CELL_OUTLINE_SAMPLING_SCHEDULE:
        rows=[]
        for poly in polygons(geometry):
            for candidate in without_holes(poly.simplify(tolerance,preserve_topology=True)):
                values=serialize_polygon(candidate,offset,shape)
                if not values:rows=[];break
                rows.extend(values)
            if not rows:break
        if not rows:continue
        local=np.zeros(part.shape,np.uint8);valid=True
        for line in rows:
            coords=np.rint(np.array(list(map(float,line.split()[1:]))).reshape(-1,2)*[shape[1],shape[0]]).astype(np.int32)-offset
            piece=np.zeros(part.shape,np.uint8);cv2.fillPoly(piece,[coords.astype(np.int32)],1)
            core_size=2 if variant=='A' else 3
            if piece.sum()<POLICY['minimum_polygon_pixels'] or not cv2.erode(piece,np.ones((core_size,core_size),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).any():valid=False;break
            local|=piece
        candidate=local.astype(bool);intersection=int((candidate&part).sum());pixels=int(candidate.sum())
        precision=intersection/max(1,pixels);recall=intersection/max(1,area);iou=intersection/max(1,int((candidate|part).sum()))
        if not valid or precision<POLICY['minimum_precision'] or recall<POLICY['minimum_recall'] or iou<POLICY['minimum_component_iou'] or (candidate&blocked).any():continue
        if not np.array_equal(usable_support(candidate,variant=variant,validation_only=True)[0],candidate):continue
        if fill_small_holes(candidate,blocked)[1]['pixels_filled']:continue
        return rows,candidate,dict(input_pixels=area,output_pixels=pixels,iou=iou,precision=precision,recall=recall,
            tolerance_px=tolerance,polygons=len(rows),vertices=[(len(r.split())-1)//2 for r in rows],
            method='dissolved_pixel_cell_outline',holes=sum(len(p.interiors) for p in polygons(geometry)))
    return None


def contours(mask,forbidden=None,*,variant=CLEAN_LABELS_PARAM_CONTOURS_VARIANT):
    """One outline per simple component; simplify by at most one native pixel."""
    mask=np.asarray(mask,bool);shape=mask.shape;output=np.zeros(shape,bool);rows=[];evidence=[]
    core_size=2 if variant=='A' else 3
    minimum_component=500 if variant=='A' else 50
    if not mask.any():return rows,output,evidence
    forbidden=np.zeros(shape,bool) if forbidden is None else np.asarray(forbidden,bool)
    original=mask
    mask,_=fill_small_holes(mask,forbidden)
    filled_holes=mask&~original
    yy,xx=np.where(mask);ox,oy=int(xx.min()),int(yy.min())
    roi=mask[oy:int(yy.max())+1,ox:int(xx.max())+1]
    count,labels,stats,_=cv2.connectedComponentsWithStats(roi.astype(np.uint8),connectivity=CLEAN_LABELS_DEFAULT_CONNECTIVITY)
    for k in range(1,count):
        x,y,w,h,area=map(int,stats[k]);part=labels[y:y+h,x:x+w]==k
        traced,hierarchy=cv2.findContours(part.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        bases=[]
        for i,ring in enumerate(traced):
            if hierarchy[0,i,3]>=0 or len(ring)<3:continue
            holes=[traced[j].reshape(-1,2) for j in range(len(traced)) if hierarchy[0,j,3]==i and len(traced[j])>=CLEAN_LABELS_CONTOURS_LEN_TRACED_J_THRESHOLD]
            bases.append(make_valid(Polygon(ring.reshape(-1,2),holes)))
        # Enclosed background is protected independently from the outer boundary.
        from scipy.ndimage import binary_fill_holes
        protected=binary_fill_holes(part)&~part
        blocked=forbidden[oy+y:oy+y+h,ox+x:ox+x+w]|protected
        # Pixel-centre contours can lose a one-pixel hole when validity repair
        # removes a self-touch. Explicit void footprints keep these pixels out.
        voids=[]
        for ring in cv2.findContours(blocked.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            coords=ring.reshape(-1,2)
            geometry=Point(coords[0]) if len(coords)==1 else LineString(coords) if len(coords)==2 else make_valid(Polygon(coords))
            voids.append(geometry)
        void_cache={};by_repair={}
        chosen=None;attempts=[]
        for clearance,repair,tolerance in ((c,r,t) for c in CLEAN_LABELS_PARAM_CONTOURS_SAMPLING_SCHEDULE for r in CLEAN_LABELS_PARAM_CONTOURS_SAMPLING_SCHEDULE_2 for t in CLEAN_LABELS_PARAM_CONTOURS_SAMPLING_SCHEDULE_3):
            try:
                if clearance not in void_cache:void_cache[clearance]=unary_union([g.buffer(clearance,cap_style=CLEAN_LABELS_DEFAULT_CAP_STYLE,join_style=CLEAN_LABELS_DEFAULT_JOIN_STYLE) for g in voids])
                void=void_cache[clearance];key=(clearance,repair)
                if key not in by_repair:
                    processed=[g.buffer(repair,join_style=CLEAN_LABELS_DEFAULT_JOIN_STYLE,mitre_limit=1.) if repair else g for g in bases]
                    if not void.is_empty:processed=[g.difference(void) for g in processed]
                    by_repair[key]=[p for g in processed for p in polygons(g)]
                shapes=by_repair[key]
                pieces=[q for p in shapes for q in without_holes(p.simplify(tolerance,preserve_topology=True))]
            except ShapelyError:continue
            local_rows=[];valid=True
            for p in pieces:
                coords=np.asarray(p.exterior.coords[:-1],float)
                if len(coords)<3 or not p.is_valid or p.area<=0:valid=False;break
                serialized=serialize_polygon(p,np.array([ox+x,oy+y]),shape)
                if not serialized:valid=False;break
                local_rows.extend(serialized)
            if not valid or not local_rows:continue
            # Evaluate locally, using the exact normalization/rounding of YOLO.
            local=np.zeros((h,w),np.uint8);retained_rows=[]
            for line in local_rows:
                coords=np.rint(np.array(list(map(float,line.split()[1:]))).reshape(-1,2)*[shape[1],shape[0]]).astype(np.int32)-[ox+x,oy+y]
                piece=np.zeros((h,w),np.uint8);cv2.fillPoly(piece,[coords.astype(np.int32)],1)
                if piece.sum()<POLICY['minimum_polygon_pixels'] or not cv2.erode(piece,np.ones((core_size,core_size),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).any():continue
                local|=piece;retained_rows.append(line)
            local_rows=retained_rows
            candidate=local.astype(bool);intersection=int((candidate&part).sum())
            pixels=int(candidate.sum());union=int((candidate|part).sum())
            precision=intersection/max(1,pixels);recall=intersection/max(1,area);iou=intersection/max(1,union)
            core=cv2.erode(local,np.ones((core_size,core_size),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            attempts.append(dict(repair=repair,tolerance=tolerance,pixels=pixels,precision=precision,recall=recall,iou=iou,blocked=int((candidate&blocked).sum()),polygons=len(local_rows)))
            if (pixels<minimum_component or not core.any() or iou<POLICY['minimum_component_iou'] or precision<POLICY['minimum_precision'] or recall<POLICY['minimum_recall'] or (candidate&blocked).any()):continue
            if not np.array_equal(usable_support(candidate,variant=variant,validation_only=True)[0],candidate):continue
            if fill_small_holes(candidate,blocked)[1]['pixels_filled']:continue
            chosen=(local_rows,candidate,dict(input_pixels=area,output_pixels=pixels,iou=iou,
                precision=precision,recall=recall,tolerance_px=tolerance,polygons=len(local_rows),
                vertices=[(len(line.split())-1)//2 for line in local_rows],holes=sum(len(p.interiors) for p in shapes),topology_repair_buffer_px=repair,void_clearance_px=clearance))
            break
        if chosen is None:chosen=cell_outline(part,np.array([ox+x,oy+y]),shape,blocked,variant=variant)
        if chosen is None:
            raise RuntimeError(f'Usable component has no faithful simple contour: {area} pixels at {(ox+x,oy+y,w,h)}; refusing to omit it; attempts={attempts}')
        component_rows,candidate,decision=chosen
        decision.update(tiny_hole_cleanup_policy=HOLE_POLICY['revision'],
                        tiny_hole_pixels_filled=int(filled_holes[oy+y:oy+y+h,ox+x:ox+x+w].sum()))
        rows.extend(component_rows);output[oy+y:oy+y+h,ox+x:ox+x+w]|=candidate;evidence.append(decision)
    rows=list(dict.fromkeys(rows))
    if not np.array_equal(rasterize(rows,shape),output):raise RuntimeError('YOLO contour rasterization mismatch')
    return rows,output,evidence
