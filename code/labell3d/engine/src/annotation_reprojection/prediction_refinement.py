"""Deterministic footprint reconstruction and final prediction consensus.

Consumes only saved prediction evidence and calibration, never GT. Raw results
remain immutable. Every retained surface records its source component lineage.
"""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,time
import numpy as np
import shapely
from .hashing import atomic_write_json,sha256_file,canonical_json_sha256
from .mesh_cache import MeshCache
from .meshlets import MeshletCache
from .meshlet_renderer import MeshletGBufferRenderer
from .models import Camera
from .rle import decode_binary_mask_roi
from .prediction_surface import CELL_DTYPE,ensure_surface_cell_face_resolutions,surface_cell_area_m2,atomic_write_npz,merge_component_rois
from .prediction_pipeline import _UnionFind,SemanticPredictionProjectionPipeline
from .prediction_footprints import from_visible_pixels,read_shapes,write_shapes
from .prediction_lineage import read_producer_ids

POLICY={'schema':'native-footprint-consensus.v1','enabled':False,'minimum_distinct_cameras':2,
        'strong_single_view_score':.9,'strong_single_view_pixels':512}

def packed(cells):
    if len(cells) and (cells['face_id'].max()>=2**23 or cells['u'].max()>=2**20 or cells['v'].max()>=2**20):
        raise ValueError('Surface cell exceeds lossless key layout')
    return (cells['face_id'].astype(np.uint64)<<np.uint64(41))|(cells['u'].astype(np.uint64)<<np.uint64(21))|(cells['v'].astype(np.uint64)<<np.uint64(1))|cells['orientation'].astype(np.uint64)

def consensus_support(owner,starts,component_cameras,strong_components,policy):
    """One vote per calibrated photograph, regardless of its fragment count."""
    if not len(owner):return np.empty(0,bool),np.empty(0,int),np.empty(0,bool)
    count=np.diff(np.r_[starts,len(owner)])
    camera_base=int(np.max(component_cameras))+1
    cells=np.repeat(np.arange(len(starts),dtype=np.uint64),count)
    pairs=np.unique(cells*camera_base+component_cameras[owner])
    support=np.bincount((pairs//camera_base).astype(np.int64),minlength=len(starts))
    strong=np.logical_or.reduceat(strong_components[owner],starts)
    keep=(support>=policy['minimum_distinct_cameras'])|strong if policy['enabled'] else np.ones(len(starts),bool)
    return keep,support,strong

def run(base_review,output_root,policy=None,workers=8):
    policy={**POLICY,**(policy or {})};output_root=Path(output_root);output_root.mkdir(parents=True,exist_ok=True)
    if policy['minimum_distinct_cameras']<1 or not 0<=policy['strong_single_view_score']<=1 or policy['strong_single_view_pixels']<1:
        raise ValueError('Invalid final surface evidence thresholds')
    base_review=Path(base_review);base=json.loads(base_review.read_text());dest=output_root/'review/prediction_review.json'
    implementation={p.name:sha256_file(p) for p in [Path(__file__),Path(__file__).with_name('prediction_footprints.py')]}
    identity=canonical_json_sha256(dict(base=sha256_file(base_review),policy=policy,implementation=implementation))
    complete=output_root/'complete.json'
    if complete.exists() and json.loads(complete.read_text()).get('identity')==identity:return dest
    def progress(stage,**kw):
        value=dict(status='running',stage=stage,**kw);atomic_write_json(output_root/'status.json',value);print(json.dumps(value),flush=True)
    mesh=MeshCache.open(Path(base['mesh_cache_root']));resolutions,resolution_hash=ensure_surface_cell_face_resolutions(mesh,Path(base['cache_root']),edge_m=float(base['surface_coordinate_system']['nominal_cell_edge_m']))
    cameras={c['camera_id']:Camera(c['camera_id'],Path(c['image_path']),c['width'],c['height'],np.array(c['center_world']),np.array(c['world_to_camera_rotation']),**c['intrinsics'],**c['distortion']) for c in base['camera_registry']}
    with Path(base['predictions_jsonl']).open(encoding='utf-8') as stream:
        encoding=json.loads(stream.readline()).get('inference',{})
    mask_cleanup=encoding.get('postprocessing')
    if mask_cleanup is None and encoding.get('input_format')=='native_binary_png.v1':
        mask_cleanup={}
    source_ids=read_producer_ids(base['predictions_jsonl'])
    components=sorted({o['component_id']:dict(o) for p in base['proposals'] for o in p['contributing_observations']}.values(),key=lambda o:o['component_id'])
    by_camera=defaultdict(list)
    for i,o in enumerate(components):by_camera[o['source_camera_id']].append(i)
    folder=output_root/'raw-observations';folder.mkdir(exist_ok=True)
    geometry_signature=canonical_json_sha256(dict(base=sha256_file(base_review),footprints=implementation['prediction_footprints.py']))
    def prepare(index,faces,xs,ys):
        o=components[index];shapes,cells,audit=from_visible_pixels(mesh,cameras[o['source_camera_id']],faces,xs,ys,resolutions)
        area=sum(s.area*np.linalg.norm(np.cross(*(np.asarray(mesh.positions[mesh.faces[f]],float)[1:]-mesh.positions[mesh.faces[f][0]]))) for f,s in shapes.items())
        path=folder/f'{index:06d}.npz'
        atomic_write_npz(path,faces=np.array(list(shapes),np.uint32),wkb=np.array([shapely.to_wkb(s,hex=True) for s in shapes.values()]),cells=cells)
        atomic_write_json(path.with_suffix('.json'),dict(identity=geometry_signature,area_m2=float(area),audit=audit))
    renderer=None;submitted=[]
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for count,(cid,indexes) in enumerate(by_camera.items()):
                pending=[i for i in indexes if not (folder/f'{i:06d}.json').exists() or json.loads((folder/f'{i:06d}.json').read_text()).get('identity')!=geometry_signature]
                if pending:
                    if renderer is None:
                        from graphics import configure
                        configure();renderer=MeshletGBufferRenderer(mesh,MeshletCache.open(mesh.root/'meshlets_512'))
                    rois=[]
                    for i in pending:
                        x,y,w,h=components[i]['source_mask_rle']['roi'];rois.append((i,(x,y,x+w,y+h)))
                    for roi,ids in merge_component_rois(rois):
                        buffer,_=renderer.render_roi(cameras[cid],roi)
                        for i in ids:
                            mask,_,offset=decode_binary_mask_roi(components[i]['source_mask_rle']);x,y=offset;h,w=mask.shape
                            face=buffer.primitive_id[y-roi[1]:y-roi[1]+h,x-roi[0]:x-roi[0]+w]
                            valid=mask&(face>0)&np.isin(face-1,components[i]['accepted_face_ids'])
                            ys,xs=np.nonzero(valid)
                            submitted.append(pool.submit(prepare,i,(face[ys,xs]-1).astype(np.uint32),xs+x,ys+y))
                            if len(submitted)>=workers*3:submitted.pop(0).result()
                if count%20==0:progress('Reconstruct visible native pixel footprints',cameras=count+1,total_cameras=len(by_camera))
            for future in submitted:future.result()
    finally:
        if renderer is not None:renderer.release()
    progress('Fuse filled surface evidence and count distinct camera support')
    parts=[];owners=[];camera_names=sorted(cameras);camera_index={cid:i for i,cid in enumerate(camera_names)}
    for i in range(len(components)):
        with np.load(folder/f'{i:06d}.npz',allow_pickle=False) as a:cells=a['cells']
        parts.append(cells);owners.append(np.full(len(cells),i,np.uint32))
    all_cells=np.concatenate(parts) if parts else np.empty(0,CELL_DTYPE);owner=np.concatenate(owners) if owners else np.empty(0,np.uint32);del owners
    keys=packed(all_cells);order=np.argsort(keys,kind='stable');keys=keys[order];owner=owner[order]
    starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1] if len(keys) else np.empty(0,np.int64)
    unique_cells=all_cells[order[starts]];del all_cells,order
    count_per_cell=np.diff(np.r_[starts,len(keys)])
    cams=np.array([camera_index[o['source_camera_id']] for o in components],np.uint32)
    strong=np.array([o.get('prediction_confidence') is not None and o['prediction_confidence']>=policy['strong_single_view_score'] and o['source_positive_pixels']>=policy['strong_single_view_pixels'] for o in components],bool)
    keep,camera_support,strong_support=consensus_support(owner,starts,cams,strong,policy)
    quality_keys=keys[starts][keep];retained_occurrence=np.repeat(keep,count_per_cell)
    support_summary=dict(raw_unique_cells=len(keep),retained_unique_cells=int(keep.sum()),
                         multi_camera_cells=int(np.count_nonzero(camera_support>=policy['minimum_distinct_cameras'])),
                         strong_single_view_cells=int(np.count_nonzero(strong_support)),distinct_cameras=len(np.unique(cams)))
    del camera_support,strong_support,keep
    # Share only actual surface support. No metric-space dilation can join
    # adjacent but disconnected mesh sheets or erase an open source gap.
    union=_UnionFind(len(components));same=(keys[1:]==keys[:-1])&retained_occurrence[1:]
    del retained_occurrence
    first,second=owner[:-1][same],owner[1:][same]
    edges=np.unique(np.minimum(first,second).astype(np.uint64)*len(components)+np.maximum(first,second));del first,second,same,keys,owner
    for edge in edges:union.union(int(edge)//len(components),int(edge)%len(components))
    del edges,unique_cells,starts,count_per_cell
    by_parent=defaultdict(list)
    for i,o in enumerate(components):by_parent[(o['source_camera_id'],o['parent_component_id'])].append(i)
    def accepted_part(cells):
        k=packed(cells);at=np.searchsorted(quality_keys,k);valid=at<len(quality_keys);valid[valid]&=quality_keys[at[valid]]==k[valid]
        return cells[valid],valid
    boundary_parts={}
    def boundary_part(index):
        if index not in boundary_parts:
            cells=accepted_part(parts[index])[0]
            on_edge=(cells['orientation']==0)&((cells['u']==0)|(cells['v']==0)|(cells['u']+cells['v']==cells['resolution']-1))
            boundary_parts[index]=cells[on_edge]
        return boundary_parts[index]
    for indexes in by_parent.values():
        for n,i in enumerate(indexes):
            for j in indexes[n+1:]:
                if union.find(i)==union.find(j):continue
                if SemanticPredictionProjectionPipeline._component_shared_real_edge(boundary_part(i),boundary_part(j),mesh):union.union(i,j)
    del boundary_parts
    progress('Apply final surface consensus and preserve source lineage')
    final_folder=output_root/'observations';final_folder.mkdir(exist_ok=True);groups=defaultdict(list);removed=0;retained_parts={}
    def finalize(i):
        o,cells=components[i],parts[i]
        accepted,valid=accepted_part(cells)
        if not len(accepted):return i,None
        path=final_folder/f'{i:06d}.npz'
        clipping_identity=canonical_json_sha256(dict(raw=geometry_signature,cells=hashlib.sha256(accepted.tobytes()).hexdigest(),clipping='exact-native-footprint-supported-cells.v1'))
        receipt=path.with_suffix('.json')
        if not (path.exists() and receipt.exists() and json.loads(receipt.read_text()).get('identity')==clipping_identity):
            shapes=read_shapes(folder/f'{i:06d}.npz')
            if not np.all(valid):
                # Clip only unsupported cells; preserve native boundaries.
                from .prediction_footprints import cell_shapes
                support=cell_shapes(accepted)
                shapes={f:s.intersection(support[f]) for f,s in shapes.items() if f in support}
                shapes={f:s for f,s in shapes.items() if not s.is_empty and s.area>1e-15}
            atomic_write_npz(path,faces=np.array(list(shapes),np.uint32),wkb=np.array([shapely.to_wkb(s,hex=True) for s in shapes.values()]),cells=accepted)
            atomic_write_json(receipt,dict(identity=clipping_identity))
        o.update(producer_region_id=source_ids.get(o['source_camera_id'],{}).get(int(o['parent_component_id']),int(o['parent_component_id'])),
            continuous_shapes_file=str(path.resolve()),surface_cells_file=str(path.resolve()),surface_cell_start=0,surface_cell_count=len(accepted),surface_cells_sha256=sha256_file(path),
            surface_area_m2=surface_cell_area_m2(mesh,accepted),accepted_face_ids=np.unique(accepted['face_id']).astype(int).tolist(),
            refinement=dict(policy=policy['schema'],raw_cells=len(cells),retained_cells=len(accepted),raw_shapes=str((folder/f'{i:06d}.npz').resolve())))
        return i,accepted
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for completed,(i,accepted) in enumerate(pool.map(finalize,range(len(components)))):
            if accepted is None:removed+=1
            else:retained_parts[i]=accepted;groups[union.find(i)].append(i)
            if completed%500==0:progress('Apply final surface consensus and preserve source lineage',completed=completed+1,total=len(components))
    proposals=[];proposal_parts=[];offsets=[0]
    for indexes in sorted(groups.values(),key=lambda ids:min(components[i]['component_id'] for i in ids)):
        members=[components[i] for i in indexes];cells=np.unique(np.concatenate([retained_parts[i] for i in indexes]));representative=max(members,key=lambda o:o['mapped_pixel_count'])
        ids=[o['component_id'] for o in members];cids=sorted({o['source_camera_id'] for o in members});bounds=np.array([o['bounds_local'] for o in members])
        scores=[o['prediction_confidence'] for o in members if o.get('prediction_confidence') is not None]
        proposals.append(dict(schema_version='annotation_reprojection_surface_prediction_v2',region_id='a3p_'+canonical_json_sha256(dict(members=ids,refinement=identity))[:32],
            observation_origin='model_prediction',is_ground_truth=False,class_id=0,status='unreviewed',instance_identity='derived_connected_surface_proposal',
            component_ids=ids,contributing_observations=members,representative_source_camera_id=representative['source_camera_id'],normalized_polygon=representative['normalized_polygon'],source_mask_rle=representative['source_mask_rle'],
            prediction_confidence=max(scores,default=None),confidence_kind='maximum_contributing_region_mean_raw_model_score' if scores else 'unavailable_binary_semantic',
            accepted_face_ids=np.unique(cells['face_id']).astype(int).tolist(),evidence_support=dict(supporting_camera_count=len(cids),supporting_camera_ids=cids,component_count=len(members)),
            surface_area_m2=surface_cell_area_m2(mesh,cells),surface_cell_count=len(cells),surface_cell_start=offsets[-1],bounds_local=[bounds[:,0].min(0).tolist(),bounds[:,1].max(0).tolist()]))
        proposal_parts.append(cells);offsets.append(offsets[-1]+len(cells))
    path=output_root/'prediction_surface_proposal_cells.npz';digest=atomic_write_npz(path,cells=np.concatenate(proposal_parts) if proposal_parts else np.empty(0,CELL_DTYPE),proposal_offsets=np.array(offsets,np.uint64))
    refined={**base,'run_root':str(output_root.resolve()),'surface_cells_file':str(path.resolve()),'surface_cells_sha256':digest,'proposals':proposals,
        'summary':{**base['summary'],'proposal_count':len(proposals),'source_component_count':sum(len(p['contributing_observations']) for p in proposals)},
        'refinement':dict(identity=identity,policy=policy,mask_cleanup=mask_cleanup,implementation=implementation,base_review=str(base_review),removed_components=removed,
            raw_components=len(components),support_summary=support_summary,geometry='visible native pixel footprints clipped to original mesh faces',gt_used=False)}
    atomic_write_json(dest,refined);atomic_write_json(complete,dict(identity=identity,status='complete',review=str(dest),proposals=len(proposals),removed_components=removed,policy=policy))
    progress('complete',proposals=len(proposals),removed_components=removed)
    return dest
