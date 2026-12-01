"""Prevent boundary spill while retaining mapped continuity over uneven surfaces.

First-hit, calibrated rendering remains in the frozen engine. This guard only
changes accepted source associations BEFORE target rendering. It never expands a
polygon, fills a gap, changes the mesh or treats appearance as geometric truth.
"""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import copy
import math
import cv2
import numpy as np
from annotation_reprojection.rle import decode_binary_mask_roi, encode_binary_mask_roi
from annotation_reprojection.robust_surface import SourceClusterResult
from surface_association import SurfaceFootprints, policy_config

# Module parameters. Explicit configuration overrides take precedence.
SOURCE_GUARD_DISTANCE_IMAGE_DISTANCETRANSFORM_SETTING = 5
SOURCE_GUARD_CONNECTED_PLANE_REVIEW_LENGTH_THRESHOLD = 1e-12
SOURCE_GUARD_CONNECTED_PLANE_REVIEW_AREA_THRESHOLD = 1e-12
SOURCE_GUARD_CONNECTED_PLANE_REVIEW_CORE_AREA_THRESHOLD = 0.8
SOURCE_GUARD_CONNECTED_PLANE_REVIEW_PRIMARY_CORE_PRIMARY_AREA_CORE_AREA_THRESHOLD = 0.15
SOURCE_GUARD_DEFAULT_SCALE = 1
SOURCE_GUARD_CONNECTED_PLANE_REVIEW_FLOAT_NP_DOT_ROW_1_ANCHOR_THRESHOLD = 0.5
SOURCE_GUARD_CONNECTED_PLANE_REVIEW_0_005_THRESHOLD = 0.005
SOURCE_GUARD_CONNECTED_PLANE_REVIEW_0_005_THRESHOLD_2 = 0.35
SOURCE_GUARD_DEFAULT_OFFSET_XY = 0
SOURCE_GUARD_FILTER_SOURCE_FP_FOOTPRINT_RID_FA_INTERSECTION_FP_FOOTPRINT_RID_FB_AREA_THRESHOLD = 1e-12
SOURCE_GUARD_FILTER_SOURCE_FP_CONTACT_RID_FA_RID_FB_EDGE_THRESHOLD = 1e-10
SOURCE_GUARD_DEFAULT_MEDIAN_DEPTH_M = 0


SOURCE_RASTER_PADDING_BEFORE_PX = 3
SOURCE_RASTER_PADDING_AFTER_PX = 4

SCHEMA = 'labell3d.source-boundary-guard.v1'


def retain_refined_components(adopt, native, supersampled, **kwargs):
    result = adopt(native, supersampled, **kwargs)
    result['refined_evidence_components'] = copy.deepcopy(supersampled['evidence_components'])
    result['refined_evidence_transform'] = {'scale':kwargs['scale'], 'offset_xy':list(kwargs['roi_xyxy'][:2])}
    if 'face_support' in supersampled:
        result['face_support'] = copy.deepcopy(supersampled['face_support'])
    return result


def _distance_image(label):
    p = np.asarray(label['pixel_vertices'], dtype=float)
    x0,y0 = np.floor(p.min(axis=0)).astype(int)-SOURCE_RASTER_PADDING_BEFORE_PX
    x1,y1 = np.ceil(p.max(axis=0)).astype(int)+SOURCE_RASTER_PADDING_AFTER_PX
    mask = np.zeros((y1-y0,x1-x0), np.uint8)
    cv2.fillPoly(mask,[np.rint(p-[x0,y0]).astype(np.int32)],1)
    return cv2.distanceTransform(mask,cv2.DIST_L2,SOURCE_GUARD_DISTANCE_IMAGE_DISTANCETRANSFORM_SETTING),(x0,y0)


def connected_plane_review(rid, faces, mesh, footprints):
    """Flag weak border support on a second plane without cutting real corners.

    A normal change alone is never a rejection. Interior-backed extensions stay
    intact; ambiguous minority planes are exposed for source correction.
    """
    samples=[]
    for face in faces:
        triangle=np.asarray(mesh.positions)[np.asarray(mesh.faces[face],int)]
        normal=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0]);length=np.linalg.norm(normal)
        if length<=SOURCE_GUARD_CONNECTED_PLANE_REVIEW_LENGTH_THRESHOLD:continue
        area=footprints.footprint(rid,face).area
        if area<=SOURCE_GUARD_CONNECTED_PLANE_REVIEW_AREA_THRESHOLD:continue
        core=footprints.footprint(rid,face,True).area
        samples.append((int(face),normal/length,float(area),float(core)))
    if not samples:return []
    anchor=max(samples,key=lambda row:row[3])[1]
    other=[row for row in samples if float(np.dot(row[1],anchor))<SOURCE_GUARD_CONNECTED_PLANE_REVIEW_FLOAT_NP_DOT_ROW_1_ANCHOR_THRESHOLD]
    primary=[row for row in samples if float(np.dot(row[1],anchor))>=SOURCE_GUARD_CONNECTED_PLANE_REVIEW_FLOAT_NP_DOT_ROW_1_ANCHOR_THRESHOLD]
    total=sum(row[2] for row in samples);area=sum(row[2] for row in other);core=sum(row[3] for row in other)
    primary_area=sum(row[2] for row in primary);primary_core=sum(row[3] for row in primary)
    if not other or not primary_area or not SOURCE_GUARD_CONNECTED_PLANE_REVIEW_0_005_THRESHOLD<area/total<SOURCE_GUARD_CONNECTED_PLANE_REVIEW_0_005_THRESHOLD_2:return []
    # Substantial interior support means an intentional corner remains possible.
    # Only disproportionate border support warrants a review flag, never a cut.
    if core/area>=SOURCE_GUARD_CONNECTED_PLANE_REVIEW_CORE_AREA_THRESHOLD or primary_core/primary_area-core/area<SOURCE_GUARD_CONNECTED_PLANE_REVIEW_PRIMARY_CORE_PRIMARY_AREA_CORE_AREA_THRESHOLD:return []
    return [{'reason':'connected_secondary_plane_needs_source_review','faceIds':[row[0] for row in other],
             'areaFraction':area/total,'interiorFraction':core/area,
             'action':'retained_for_review','allowsIntentionalCorners':True}]


def filter_source(record, mesh, labels, cameras, policy=None, footprints=None):
    policy=policy_config(policy); result=copy.deepcopy(record);rid=record['label']['region_id']
    refined=record.get('refined_evidence_components')
    components=refined or record.get('evidence_components',[])
    transform=record.get('refined_evidence_transform',{}) if refined else {}
    scale=float(transform.get('scale',SOURCE_GUARD_DEFAULT_SCALE)); origin=np.asarray(transform.get('offset_xy',[SOURCE_GUARD_DEFAULT_OFFSET_XY,SOURCE_GUARD_DEFAULT_OFFSET_XY]))
    distance,origin_distance=_distance_image(record['label']); band=policy['boundary_uncertainty_px']
    fp=footprints or SurfaceFootprints([record],labels,cameras,mesh,policy)
    valid=[];details=[];local_masks=[]
    for component in components:
        faces=set(map(int,component.get('primitive_ids',[])))
        if not faces:continue
        mask,shape,offset=decode_binary_mask_roi(component['mask_rle'])
        ys,xs=np.nonzero(mask)
        nx=np.floor(origin[0]+(xs+offset[0]+.5)/scale).astype(int)
        ny=np.floor(origin[1]+(ys+offset[1]+.5)/scale).astype(int)
        xx,yy=nx-origin_distance[0],ny-origin_distance[1]
        inside=(xx>=0)&(yy>=0)&(xx<distance.shape[1])&(yy<distance.shape[0])
        depths=np.zeros(len(xs));depths[inside]=distance[yy[inside],xx[inside]]
        finite=[fp.uncertainty(rid,face) for face in faces]
        finite=[v for v in finite if math.isfinite(v)]
        details.append({'component_id':component['component_id'],'face_count':len(faces),
            'pixel_count_native_equivalent':float(len(xs)/(scale*scale)),
            'interior_pixels_native_equivalent':float(np.count_nonzero(depths>band)/(scale*scale)),
            'maximum_polygon_interior_distance_px':float(depths.max(initial=0)),
            'interior_weight':float(np.square(np.maximum(depths-band,0)).sum()/(scale*scale)),
            'median_depth_m':float(component.get('median_depth_m',SOURCE_GUARD_DEFAULT_MEDIAN_DEPTH_M)),
            'surface_uncertainty_m':float(np.median(finite)) if finite else None,
            'original_status':component.get('status'),'original_reasons':component.get('reason_codes',[])})
        valid.append(faces);local_masks.append((nx,ny))
    graph=[set() for _ in valid];edge_owners=defaultdict(list)
    for i,faces in enumerate(valid):
        for face in faces:
            ids=list(map(int,mesh.faces[face]))
            for k in range(3):edge_owners[tuple(sorted((ids[k],ids[(k+1)%3])))].append((i,face))
    for edge,owners in edge_owners.items():
        for (a,fa),(b,fb) in combinations(set(owners),2):
            if a==b:continue
            # Whole-triangle adjacency is insufficient: painted portions must meet.
            touching=fp.footprint(rid,fa).intersection(fp.footprint(rid,fb)).area>SOURCE_GUARD_FILTER_SOURCE_FP_FOOTPRINT_RID_FA_INTERSECTION_FP_FOOTPRINT_RID_FB_AREA_THRESHOLD if fa==fb else fp.contact(rid,fa,rid,fb,edge)>SOURCE_GUARD_FILTER_SOURCE_FP_CONTACT_RID_FA_RID_FB_EDGE_THRESHOLD
            if touching:graph[a].add(b);graph[b].add(a)
    unseen=set(range(len(valid)));clusters=[]
    while unseen:
        stack=[min(unseen)];unseen.remove(stack[0]);cluster=[]
        while stack:
            i=stack.pop();cluster.append(i)
            for other in graph[i]&unseen:unseen.remove(other);stack.append(other)
        clusters.append(sorted(cluster))
    ranked=sorted(clusters,key=lambda c:(-sum(details[i]['interior_weight'] for i in c),
        -sum(details[i]['pixel_count_native_equivalent'] for i in c),min(c)))
    retained=set(ranked[0]) if ranked else set();review=False
    if retained:
        anchor=max(retained,key=lambda i:details[i]['interior_weight'])
        anchor_depth=details[anchor]['median_depth_m'];anchor_uncertainty=details[anchor]['surface_uncertainty_m']
        if not any(details[i]['interior_weight']>0 for i in retained):review=True
        for i,row in enumerate(details):
            if i in retained:
                row.update(action='retained',reason='surface_connected_to_interior_anchor')
                if row['interior_weight']==0:row['reason']='continuous_boundary_or_thin_surface'
            else:
                u=row['surface_uncertainty_m']
                separated=(u is not None and anchor_uncertainty is not None and row['median_depth_m']-anchor_depth>u+anchor_uncertainty)
                fringe=row['interior_pixels_native_equivalent']==0
                row.update(action='excluded_suspected_background' if fringe and separated else 'quarantined_for_review',
                    reason='disconnected_deeper_boundary_fragment' if fringe and separated else 'disconnected_surface_not_proven_background')
                review |= not(fringe and separated)
    selected=set().union(*(valid[i] for i in retained)) if retained else set()
    # A historical supersample checkpoint did not retain refined component masks.
    # Never restore a face that its refined render explicitly removed. Added
    # refined faces need a fresh guarded pass rather than guessed membership.
    missing_refined=bool(record.get('boundary_supersample',{}).get('scale') and not refined)
    if missing_refined:
        selected &= set(record.get('accepted_face_ids',[]));review=True
    image_shape=(record['label']['image_height'],record['label']['image_width'])
    if retained:
        coords=[local_masks[i] for i in retained];x=np.concatenate([v[0] for v in coords]);y=np.concatenate([v[1] for v in coords])
        inside=(x>=0)&(y>=0)&(x<image_shape[1])&(y<image_shape[0]);x,y=x[inside],y[inside]
        if len(x):
            x0,y0=int(x.min()),int(y.min());mask=np.zeros((int(y.max())-y0+1,int(x.max())-x0+1),bool);mask[y-y0,x-x0]=True
            result['accepted_mask_rle']=encode_binary_mask_roi(mask,image_shape=image_shape,offset_xy=(x0,y0))
    result['accepted_face_ids']=sorted(selected);result['accepted_face_count']=len(selected)
    if not selected:result['world_bounds']=[[],[]]
    result['surface_appearance_samples']=[s for s in record.get('surface_appearance_samples',[]) if int(s['face_id']) in selected]
    result['status']='accepted' if selected else 'no_accepted_surface_evidence'
    result['filtered_status']='accepted_connected_surface' if selected else 'no_accepted_source_surface'
    result['filtered_reason_codes']=['source_boundary_guard_changed_association'] if selected!=set(record.get('accepted_face_ids',[])) else []
    result['selected_cluster_ids']=[0] if retained else []
    plane_reviews=connected_plane_review(rid,selected,mesh,fp)
    # A retained second-plane warning is advisory. Grouping separately scopes
    # requires_review to its link evidence; possible intentional corners alone
    # must not split otherwise supported groups, unlike a missing evidence audit.
    result['source_guard']={'schema':SCHEMA,'policy':policy,'components':details,'requires_review':review,
        'historical_refined_components_missing':missing_refined,'connected_plane_reviews':plane_reviews,
        'retained_face_count':len(selected),'quarantined_face_ids':sorted(set().union(*valid)-selected) if valid else [],
        'normal_angle_used_as_rejection':False,'polygon_modified':False,
        'limitation':'A connected inaccurate mesh sheet can still require human correction; geometry alone cannot prove intended damage.'}
    return SourceClusterResult(result,selected!=set(record.get('accepted_face_ids',[])))
