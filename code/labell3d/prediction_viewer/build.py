"""Prepare interactive review from a saved 3D prediction run."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import base64,hashlib,html,json,os,shutil,time
import numpy as np
import shapely
from shapely import affinity
from PIL import Image
from project import read_json,atomic_json,sha,Project
from annotation_reprojection.mesh_cache import MeshCache
from .geometry import cell_uv,cell_shapes,shape_vertices,save_shapes,read_shapes,boundary_segments,ribbons
from .reference import reference_partition,applicable_reference_merges
from .scoring import instance_matches, metrics, packed

HERE=Path(__file__).resolve().parent
CONTRACT='labell3d.supplement-review.v1'
PIXELS=[0,50,75,100,150,250,500,750,1000,2000,5000,10000]
CONFIDENCE=[0,.5,.6,.65,.7,.75,.8,.825,.85,.875,.9,.925,.95,.975,.99]

@lru_cache(maxsize=1)
def _worker_mesh(root):
    return MeshCache.open(Path(root))

@lru_cache(maxsize=8)
def _worker_cells(path):
    with np.load(path,allow_pickle=False) as a:return a['cells']

def prepare_observation_geometry(task):
    """Independent process task: triangulation has substantial Python work."""
    index,o,out,run_root,mesh_root,geometry_key=task
    mesh=_worker_mesh(mesh_root);start=o['surface_cell_start']
    part=_worker_cells(str(Path(run_root)/o['surface_cells_file']))[start:start+o['surface_cell_count']]
    continuous=o.get('continuous_shapes_file')
    key=hashlib.sha256(part.tobytes()+mesh.mesh_sha256.encode()+geometry_key.encode()+(sha(Path(continuous)).encode() if continuous else b'')).hexdigest()
    folder=Path(out)/'geometry/observations';shape_file=folder/f'{index:06d}.npz';vertex_file=folder/f'{index:06d}.f32';receipt=folder/f'{index:06d}.json'
    if receipt.exists() and read_json(receipt).get('identity')==key and shape_file.exists() and vertex_file.exists():
        xyz=np.fromfile(vertex_file,'<f4').reshape(-1,3)
    else:
        shapes=read_shapes(Path(continuous)) if continuous else cell_shapes(part)
        save_shapes(shape_file,shapes);xyz=shape_vertices(shapes,mesh,part)
        xyz.tofile(vertex_file);atomic_json(receipt,dict(identity=key))
    return part,xyz

def latest_job(project,prediction=True):
    found=[]
    for p in (project.root/'jobs').glob('*/result.json'):
        status=p.parent/'status.json'
        if not status.exists() or read_json(status).get('status')!='complete':continue
        result=read_json(p)
        if result.get('parentJob'):continue
        if (bool(result.get('prediction3d')) if prediction else bool(result.get('runs'))):found.append(p.parent)
    if not found:raise ValueError('No completed '+('prediction' if prediction else 'label')+' run in '+str(project.root))
    return max(found,key=lambda p:p.name)

def settings(project):
    path=project.root/'reviewer-settings.json'
    value=read_json(path) if path.exists() else {}
    for key in ('referenceProject','displayMesh','reviewerRoot','referenceMerges'):
        if value.get(key):value[key]=str((project.root/value[key]).resolve())
    return value

def package_hash():
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return hashlib.sha256(json.dumps({p.relative_to(HERE).as_posix():sha(p) for p in files},sort_keys=True).encode()).hexdigest()

def identity(project,job):
    cfg=settings(project);inputs={str(job/'result.json'):sha(job/'result.json')}
    review=(project.root/read_json(job/'result.json')['prediction3d']['review']).resolve()
    inputs[str(review)]=sha(review)
    reference=None
    if cfg.get('referenceProject'):
        reference=latest_job(Project(cfg['referenceProject']),prediction=False)
        for name in ['result.json','config/paths.yaml','config/pipeline.yaml','inputs/cameras.csv','processing/runs/surface/labell3d_clean_surface_overlap_groups.json','metrics/complete/native-original-support/inventory.json']:
            p=reference/name
            if not p.is_file():raise ValueError('Reference needs completed native-original support: '+str(p))
            inputs[str(p)]=sha(p)
        for p in sorted((reference/'inputs/labels').glob('*.txt')):inputs[str(p)]=sha(p)
        configured_merge=cfg.get('referenceMerges')
        cfg['referenceMerges']=applicable_reference_merges(reference,configured_merge)
        if configured_merge and not cfg['referenceMerges']:
            cfg['inactiveReferenceMerges']=dict(path=configured_merge,reason='Reference label job replaced; use its new automatic identities')
        if cfg.get('referenceMerges'):
            merge_file=Path(cfg['referenceMerges']);reference_partition(reference,merge_file)
            inputs[str(merge_file)]=sha(merge_file)
    if cfg.get('displayMesh'):inputs[cfg['displayMesh']]=sha(Path(cfg['displayMesh']))
    # UI/service updates refresh assets without recomputing scientific geometry.
    implementation={name:sha(HERE/name) for name in ('build.py','evidence.py','geometry.py','reference.py','scoring.py')}
    payload=dict(contract=CONTRACT,dataImplementation=implementation,inputs=inputs,settings=cfg)
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),payload,review,reference

def js(path,name,value):
    path.write_text('window.'+name+'='+json.dumps(value,separators=(',',':'),allow_nan=False)+';\n',encoding='utf-8')

def binary_bundle(path,arrays):
    descriptors={};offset=0
    with path.open('wb') as stream:
        for name,a in arrays.items():
            a=np.asarray(a);padding=(-offset)%8
            stream.write(bytes(padding));offset+=padding
            descriptors[name]=dict(dtype=a.dtype.str,offset=offset,length=a.size,shape=list(a.shape))
            stream.write(a.tobytes());offset+=a.nbytes
    return descriptors

def reference_identity(job,merge_file=None):
    files=[job/p for p in ['config/paths.yaml','config/pipeline.yaml','inputs/cameras.csv','processing/runs/surface/labell3d_clean_surface_overlap_groups.json','metrics/complete/native-original-support/inventory.json']]
    files+=sorted((job/'inputs/labels').glob('*.txt'))
    if merge_file:files.append(Path(merge_file))
    return hashlib.sha256(json.dumps({str(p):sha(p) for p in files},sort_keys=True).encode()).hexdigest()

def reference_geometry(job,mesh,merge_file=None):
    if job is None:return [],[],[],{}
    from annotation_reprojection.config import load_configuration
    from annotation_reprojection.inputs import load_cameras,load_polygon_labels
    from stages.metrics_impl.enrich_bridge_metrics import face_geometry
    config=load_configuration(job/'config/paths.yaml',job/'config/pipeline.yaml')
    cams={c.camera_id:c for c in load_cameras(config.paths.camera_csv,config.paths.image_root)}
    labels={l.region_id:l for l in load_polygon_labels(config.paths.mapping_gt_root,{k.casefold():(c.width,c.height) for k,c in cams.items()})}
    partitions,aliases=reference_partition(job,merge_file)
    original,_=reference_partition(job)
    original_ids={rid:row['id'] for row in original for rid in row['sourceIds']}
    native=read_json(job/'metrics/complete/native-original-support/inventory.json')
    base_cache=job.parent.parent/'reviewer/reference-cache'/job.name
    signature=reference_identity(job,merge_file)
    cache=base_cache/'reviewed'/signature[:20] if merge_file else base_cache
    receipt=cache/'complete.json'
    cached=receipt.exists() and read_json(receipt).get('identity')==signature
    base_receipt=base_cache/'complete.json'
    base_cached=bool(merge_file and base_receipt.exists() and read_json(base_receipt).get('identity')==reference_identity(job))
    geometry=[];annotations=[];rows=[]
    for partition in partitions:
        public=partition['id'];gid=partition['sourceId'];members=partition['sourceIds'];byface=defaultdict(list);cids=[]
        if not cached and base_cached:
            for old_public in partition['mergedFrom']:
                for fid,shape in read_shapes(base_cache/(old_public+'.npz')).items():byface[fid].append(shape)
        for rid in members:
            label=labels[rid];cid=label.source_camera_id;cids.append(cid)
            if not cached and not base_cached:
                cover,_=face_geometry(None,label,cams[cid],mesh,config.pipeline['source_surface'],native[rid]['native_mesh_face_ids'])
                for fid,shape in cover.items():byface[fid].append(affinity.affine_transform(shape,[0,1,-1,-1,0,1]))
            pixel=np.asarray(label.pixel_vertices,float)
            annotations.append(dict(id=rid,imageId=cid,gtId=public,originalGtId=original_ids[rid],points=(pixel/[cams[cid].width,cams[cid].height]).tolist(),
                                    pixelPoints=pixel.tolist(),role='original',classId=0,matchedPredictionId=None))
        shapes=read_shapes(cache/(public+'.npz')) if cached else {f:shapely.union_all(v) for f,v in byface.items()}
        if not cached:save_shapes(cache/(public+'.npz'),shapes)
        geometry.append(shapes)
        rows.append(dict(partition,sourceCameras=sorted(set(cids))))
    if not cached:atomic_json(receipt,dict(identity=signature))
    return geometry,rows,annotations,cams

def display_mesh(mesh,cfg):
    if cfg.get('displayMesh'):
        text=Path(cfg['displayMesh']).read_text(encoding='utf-8');value=json.loads(text[text.index('{'):text.rfind(';')])
        if value['sourceFingerprint']!=mesh.mesh_sha256:raise ValueError('Context mesh belongs to a different scientific mesh')
        value['groundTruth']=dict(vertexCount=0,positionsQ16='')
        return value
    # A standalone installation needs no bridge-specific supplemental payload.
    # The complete source mesh is used as context when no verified textured LOD is supplied.
    lo=np.asarray(mesh.positions).min(0).astype(float);hi=np.asarray(mesh.positions).max(0).astype(float);extent=np.maximum(hi-lo,1e-9)
    points=np.asarray(mesh.positions[mesh.faces]).reshape(-1,3)
    q=np.rint(np.clip((points-lo)/extent,0,1)*65535).astype('<u2')
    import io
    stream=io.BytesIO();Image.new('RGB',(1,1),(128,136,138)).save(stream,format='PNG')
    return dict(schemaVersion='br05_mesh_payload_v1',bounds=dict(min=lo.tolist(),max=hi.tolist()),quantization=dict(min=lo.tolist(),extent=extent.tolist()),
        base=dict(triangleCount=len(mesh.faces),vertexCount=len(points),positionsQ16=base64.b64encode(q.tobytes()).decode(),
                  texcoordsQ16=base64.b64encode(np.zeros((len(points),2),'<u2').tobytes()).decode(),texture='data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()),
        groundTruth=dict(vertexCount=0,positionsQ16=''),sourceFingerprint=mesh.mesh_sha256,displayMeshFingerprint=mesh.mesh_sha256)

def write_assets(out,project):
    for p in (HERE/'assets').iterdir():shutil.copy2(p,out/'ReviewerTool/assets'/p.name)
    page=(HERE/'ReviewerToolWACV_UBID-3D.html').read_text(encoding='utf-8').replace('__PROJECT__',html.escape(project.data['name']))
    (out/'ReviewerTool/ReviewerToolWACV_UBID-3D.html').write_text(page,encoding='utf-8')

def prediction_images(project, job, cameras, out):
    """Locate producer artwork or recover native PNG evidence from the saved masks."""
    from annotation_reprojection.semantic_predictions import (
        SEMANTIC_PREDICTIONS_DEFAULT_CONNECTIVITY,
        decode_compressed_coco_rle, iter_jsonl, mask_packbits_sha256,
    )
    from .evidence import paths_from_mask
    import cv2

    result = read_json(job / 'result.json')
    inventory = job / 'inputs' / 'predictions.jsonl'
    if sha(inventory) != result['input_inventory_sha256']:
        raise ValueError('Saved prediction inventory checksum changed')
    records = iter_jsonl(inventory)
    _, header = next(records)
    if header.get('inference', {}).get('input_format') != 'native_binary_png.v1':
        records.close()
        folder = project.root / result['prediction2d']['folder']
        contract_file = folder / 'run_contract.json'
        folders = {'polygons.json': 'polygons_json', 'clean.png': 'masks_clean'}
        if contract_file.is_file():
            contract = read_json(contract_file)['contract']
            folders = contract['configuration']['p08_exports']['ARTIFACT_SUBFOLDERS']
        return ({cid: str(folder / folders['polygons.json'] / (cid + '.json')) for cid in cameras},
                {cid: str(folder / folders['clean.png'] / (cid + '.png')) for cid in cameras})

    cache = out / 'cache' / 'source-masks'
    cache.mkdir(parents=True, exist_ok=True)
    documents, masks = {}, {}
    for _, row in records:
        cid = row['image_id']
        camera = cameras[cid]
        mask = decode_compressed_coco_rle(row['segmentation'])
        if (mask.shape != (camera['height'], camera['width'])
                or mask_packbits_sha256(mask) != row['mask_packbits_sha256']):
            raise ValueError(f'Saved mask differs for {cid}')
        base = cache / str(int(row['source_index']))
        mask_path, document_path = base.with_suffix('.png'), base.with_suffix('.json')
        Image.fromarray(mask.astype(bool)).save(mask_path)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=SEMANTIC_PREDICTIONS_DEFAULT_CONNECTIVITY)
        regions = []
        for component in range(1, count):
            x, y, width, height, area = map(int, stats[component])
            inside = labels[y:y + height, x:x + width] == component
            regions.append(dict(region_id=component, area_pixels=area, mean_confidence=None,
                                polygons=paths_from_mask(inside, (x, y, x + width, y + height))))
        atomic_json(document_path, dict(regions=regions))
        documents[cid], masks[cid] = str(document_path), str(mask_path)
    if documents.keys() != cameras.keys():
        raise ValueError('Saved mask inventory differs from the registered cameras')
    return documents, masks


def build(project,job=None):
    job=job or latest_job(project);key,provenance,review_path,reference=identity(project,job)
    out=Path(settings(project).get('reviewerRoot',project.root/'reviewer'))/job.name
    done=out/'complete.json'
    if done.exists() and read_json(done).get('identity')==key:
        write_assets(out,project)
        return out
    for name in ['ReviewerTool/data','ReviewerTool/assets','geometry/observations','geometry/groups','analysis/exploration_v3','cache']:(out/name).mkdir(parents=True,exist_ok=True)
    def progress(stage,**kw):
        value=dict(status='building',stage=stage,**kw);atomic_json(out/'status.json',value);print(json.dumps(value),flush=True)
    progress('Bind saved prediction and reference results')
    review=read_json(review_path);mesh=MeshCache.open(Path(review['mesh_cache_root']));assert mesh.mesh_sha256==review['mesh_sha256']
    if sha(Path(review['surface_cells_file']))!=review['surface_cells_sha256']:raise ValueError('Saved prediction surface checksum changed')
    with np.load(review['surface_cells_file'],allow_pickle=False) as a:pcells=a['cells'];offsets=a['proposal_offsets'].astype(np.int64)
    proposals=review['proposals'];G=len(proposals)
    if not G:raise ValueError('This prediction run has no projected 3D components to review.')
    owners=np.repeat(np.arange(G,dtype=np.uint32),np.diff(offsets))
    order=np.argsort(packed(pcells));keys=packed(pcells)[order];cells=pcells[order];cell_group=owners[order]
    if len(keys)>1 and np.any(keys[1:]==keys[:-1]):raise ValueError('Frozen proposal groups overlap on the cell lattice; ownership must be resolved before review.')
    face_ids=np.unique(cells['face_id']);parents=np.asarray(mesh.positions[mesh.faces[face_ids]],float)
    scales=np.zeros(len(mesh.faces));scales[face_ids]=np.linalg.norm(np.cross(parents[:,1]-parents[:,0],parents[:,2]-parents[:,0]),axis=1)
    weights=scales[cells['face_id']]/(2*cells['resolution'].astype(float)**2)
    area=np.bincount(cell_group,weights=weights,minlength=G)
    assert np.allclose(area,[p['surface_area_m2'] for p in proposals],rtol=1e-8,atol=1e-10)
    np.save(out/'geometry/prediction-cells.npy',pcells);np.save(out/'geometry/prediction-offsets.npy',offsets)
    np.asarray(mesh.positions,'<f4').tofile(out/'geometry/depth-positions.f32');np.asarray(mesh.faces,'<u4').tofile(out/'geometry/depth-indices.u32')
    merge_file=provenance['settings'].get('referenceMerges')
    gt_shapes,gt_rows,annotations,refcams=reference_geometry(reference,mesh,merge_file)
    reference_rows,reference_aliases=reference_partition(reference,merge_file) if reference else ([],{})
    reference_rows={r['id']:r for r in reference_rows}
    cameras={c['camera_id']:c for c in review['camera_registry']}
    for cid,c in refcams.items():
        r=cameras[cid]
        assert np.array_equal(c.center_world,r['center_world']) and np.array_equal(c.world_to_camera_rotation,r['world_to_camera_rotation'])
        assert (c.width,c.height)==(r['width'],r['height'])
        assert all(getattr(c,k)==v for category in ('intrinsics','distortion') for k,v in r[category].items())
    union_by_face=defaultdict(list)
    for shapes in gt_shapes:
        for fid,shape in shapes.items():union_by_face[fid].append(shape)
    union_shapes={f:shapely.union_all(v) for f,v in union_by_face.items()}
    all_faces=set(union_shapes)
    for f in all_faces:
        p=np.asarray(mesh.positions[mesh.faces[f]],float);scales[f]=np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))
    gt_area=np.array([sum(shape.area*scales[f] for f,shape in s.items()) for s in gt_shapes])
    global_gt_area=sum(s.area*scales[f] for f,s in union_shapes.items())
    tp_weights=np.zeros(len(cells));gt_cells=[];gt_weights=[];intersections=np.zeros((len(gt_rows),G))
    face_order=np.argsort(cells['face_id'],kind='stable');sorted_faces=cells['face_id'][face_order]
    for gi,shapes in enumerate([union_shapes,*gt_shapes]):
        indexes=[];values=[]
        for fid,shape in shapes.items():
            lo,hi=np.searchsorted(sorted_faces,[fid,fid+1]);ids=face_order[lo:hi]
            if not len(ids):continue
            w=shapely.area(shapely.intersection(shape,shapely.polygons(cell_uv(cells[ids]))))*scales[fid]
            positive=w>0;indexes.extend(ids[positive]);values.extend(w[positive])
        ids=np.asarray(indexes,np.uint32);vals=np.asarray(values,float)
        if gi==0:tp_weights[ids]=vals
        else:
            gt_cells.append(ids);gt_weights.append(vals);intersections[gi-1]=np.bincount(cell_group[ids],weights=vals,minlength=G)
    assert np.all(tp_weights<=weights+1e-9)
    np.savez_compressed(out/'geometry/reference-overlap.npz',intersection=intersections,gt_area=gt_area,prediction_area=area)
    render_receipt=out/'geometry/reference-render.json'
    render_key=hashlib.sha256(json.dumps(dict(reference=reference_identity(reference,merge_file) if reference else None,mesh=mesh.mesh_sha256,geometry=sha(HERE/'geometry.py')),sort_keys=True).encode()).hexdigest()
    if render_receipt.exists() and read_json(render_receipt).get('identity')==render_key:
        gt_rows=read_json(render_receipt)['rows']
    else:
        cursor=0;outline_cursor=0
        from annotation_reprojection.camera import project_world_physical
        with (out/'geometry/gt.f32').open('wb') as stream,(out/'geometry/gt-outlines.f32').open('wb') as outlines:
            for i,(shapes,row) in enumerate(zip(gt_shapes,gt_rows)):
                save_shapes(out/'geometry/groups'/(row['id']+'.npz'),shapes)
                xyz=shape_vertices(shapes,mesh);segments=boundary_segments(shapes,mesh);keep=np.zeros(len(segments),bool)
                for cid in row['sourceCameras']:
                    camera=refcams[cid];uv,z=project_world_physical(xyz.astype(float)+mesh.origin_world,camera);uv=uv.reshape(-1,3,2);z=z.reshape(-1,3)
                    polygons=shapely.polygons(uv[np.isfinite(uv).all((1,2))&(z.min(1)>0)])
                    polygons=polygons[shapely.is_valid(polygons)&(shapely.area(polygons)>1e-8)]
                    if not len(polygons):continue
                    silhouette=shapely.buffer(shapely.buffer(shapely.union_all(polygons),.125,join_style='mitre'),-.125,join_style='mitre')
                    from .geometry import polygons as parts
                    border=shapely.union_all([shapely.LineString(p.exterior.coords) for p in parts(silhouette)])
                    screen,depth=project_world_physical(segments.mean(1)+mesh.origin_world,camera);valid=np.isfinite(screen).all(1)&(depth>0)
                    keep[valid]|=shapely.distance(shapely.points(screen[valid]),border)<.4
                outline=ribbons(segments[keep]);xyz.tofile(stream);outline.astype('<f4').tofile(outlines)
                centre=(xyz.min(0)+xyz.max(0))/2;radius=max(.01,float(np.linalg.norm(xyz-centre,axis=1).max()))
                camera=cameras[row['sourceCameras'][0]];direction=np.asarray(camera['center_world'])-mesh.origin_world-centre;direction/=max(np.linalg.norm(direction),1e-12)
                indexes=np.flatnonzero(intersections[i]>0).tolist();tp=float(intersections[i].sum());pa=float(area[indexes].sum());m=metrics(tp,pa,gt_area[i]);m.update(coverage=tp/gt_area[i],prediction_indexes=indexes,source_cameras=row['sourceCameras'])
                row.update(surfaceStart=cursor,surfaceCount=len(xyz),outlineStart=outline_cursor,outlineCount=len(outline),focus=centre.tolist(),focusRadius=radius,radius=radius,
                    viewDirection=direction.tolist(),areaCm2=gt_area[i]*1e4,analysisPredictionIds=[f'PRED3D-{j+1:04d}' for j in indexes],predictionIds=[f'PRED3D-{j+1:04d}' for j in indexes],
                    outcome='recovered' if tp>0 else 'missed',segmentation=m,referenceStatus='reference',referenceId=row['id'],sourceGtIds=[row['id']],associationGtIds=[row['id']],associationMetrics=m)
                cursor+=len(xyz);outline_cursor+=len(outline)
        atomic_json(render_receipt,dict(identity=render_key,rows=gt_rows))
    # Render buffers depend on reference geometry, whereas associations and
    # scores must always come from this prediction run, including cache reuse.
    for i,row in enumerate(gt_rows):
        row['mergedFrom']=reference_rows[row['id']]['mergedFrom']
        indexes=np.flatnonzero(intersections[i]>0).tolist();tp=float(intersections[i].sum());pa=float(area[indexes].sum())
        m=metrics(tp,pa,gt_area[i]);m.update(coverage=tp/gt_area[i],prediction_indexes=indexes,source_cameras=row['sourceCameras'])
        for old_key in list(row):
            if old_key.startswith('canoni'):row.pop(old_key)
        row.update(analysisPredictionIds=[f'PRED3D-{j+1:04d}' for j in indexes],predictionIds=[f'PRED3D-{j+1:04d}' for j in indexes],
                   outcome='recovered' if tp>0 else 'missed',segmentation=m,referenceStatus='reference',referenceId=row['id'],associationMetrics=m)
    atomic_json(render_receipt,dict(identity=render_key,rows=gt_rows))
    cfg=provenance['settings'];mesh_data=display_mesh(mesh,cfg);js(out/'ReviewerTool/data/mesh-data.js','BR05_MESH',mesh_data)
    # Source components already retain exact cell offsets, scores and camera IDs.
    from concurrent.futures import ProcessPoolExecutor
    from annotation_reprojection.prediction_lineage import read_producer_ids
    producer_ids=read_producer_ids(review['predictions_jsonl'])
    observation_geometry_key=sha(HERE/'geometry.py')
    gt_sorted=[]
    for indexes,values in zip(gt_cells,gt_weights):
        order=np.argsort(indexes);gt_sorted.append((indexes[order],values[order]))
    observations=[];membership=[];observation_ids=[];cursor=0
    with ProcessPoolExecutor(max_workers=8) as pool,(out/'geometry/observations.f32').open('wb') as points_file,(out/'geometry/observation-ids.u32').open('wb') as ids_file:
        for group,p in enumerate(proposals):
            source_obs=p['contributing_observations'];first=len(observations)
            fields=('surface_cell_start','surface_cell_count','surface_cells_file','continuous_shapes_file')
            prepared=pool.map(prepare_observation_geometry,[(first+j,{k:o[k] for k in fields if k in o},str(out),review['run_root'],review['mesh_cache_root'],observation_geometry_key) for j,o in enumerate(source_obs)])
            for o,(part,xyz) in zip(source_obs,prepared):
                index=len(observations)
                ids=np.searchsorted(keys,packed(part));assert np.all(ids<len(keys)) and np.array_equal(keys[ids],packed(part)) and np.all(cell_group[ids]==group)
                xyz.tofile(points_file);np.full(len(xyz),index,'<u4').tofile(ids_file)
                score=o.get('prediction_confidence');score=float(score) if score is not None else 0.
                producer_id = o.get('producer_region_id')
                if producer_id is None:
                    parent = int(o['parent_component_id'])
                    producer_id = producer_ids.get(o['source_camera_id'], {}).get(parent, parent)
                overlap={}
                for gi in np.flatnonzero(intersections[:,group]>0):
                    indexes,values=gt_sorted[gi];at=np.searchsorted(indexes,ids);valid=at<len(indexes);valid[valid]&=indexes[at[valid]]==ids[valid]
                    value=float(np.sum(values[at[valid]]))
                    if value>0:overlap[gt_rows[gi]['id']]=value
                observations.append(dict(id=f'{index:06d}',component_id=o['component_id'],group=group,camera_id=o['source_camera_id'],parent_id=o['parent_component_id'],
                    producer_id=producer_id,gt_overlap=overlap,
                    pixels=o['source_positive_pixels'],confidence=score,mapped_fraction=o.get('parent_mapped_pixel_count',o['mapped_pixel_count'])/max(1,o['source_positive_pixels']),
                    surfaceStart=cursor,surfaceCount=len(xyz)))
                cursor+=len(xyz);membership.append(ids.astype(np.uint32));observation_ids.append(np.full(len(ids),index,np.uint32))
            if group%150==0:progress('Prepare lossless prediction surfaces',completed=group+1,total=G,observations=len(observations))
    all_ids=np.concatenate(membership);all_obs=np.concatenate(observation_ids);del membership,observation_ids
    sort=np.argsort(all_ids,kind='stable');all_ids=all_ids[sort];all_obs=all_obs[sort];del sort
    unique,starts=np.unique(all_ids,return_index=True);assert np.array_equal(unique,np.arange(len(cells)))
    del all_ids,unique
    filter_meta,filter_arrays=build_filters(out,observations,proposals,cameras,mesh,cell_group,weights,tp_weights,gt_cells,gt_weights,gt_area,global_gt_area,all_obs,starts,progress)
    if review.get('refinement'):
        filter_meta['surface_consensus']=review['refinement']['policy']
        atomic_json(out/'analysis/exploration_v3/filter-cache.json',filter_meta)
        preset_file=out/'analysis/exploration_v3/optimization.json';preset=read_json(preset_file)
        preset['note']=('Surface consensus was enabled for this saved run. Live filters apply to the retained cells.'
                        if filter_meta['surface_consensus']['enabled'] else
                        'The saved run has surface consensus disabled. Live filters only change this review.')
        atomic_json(preset_file,preset)
    del all_obs,starts
    images=[];pred2d=[];annotation_by_camera=defaultdict(list)
    for a in annotations:annotation_by_camera[a['imageId']].append(a)
    documents, masks = prediction_images(project, job, cameras, out)
    for cid,camera in cameras.items():
        document=read_json(Path(documents[cid]));pids=[]
        for region in document['regions']:
            pid=f'{cid}__region_{region["region_id"]}';pids.append(pid)
            pred2d.append(dict(id=pid,imageId=cid,meanConfidence=region['mean_confidence'],areaPixels=region['area_pixels'],outcome='prediction',polygons=[],regionId=region['region_id']))
        images.append(dict(id=cid,cameraId=cid,file=f'/api/v2/image/{cid}/full.jpg',width=camera['width'],height=camera['height'],annotationIds=[a['id'] for a in annotation_by_camera[cid]],predictionIds=pids))
    projection_views=defaultdict(lambda:defaultdict(int));source_group={rid:r['id'] for r in gt_rows for rid in r['sourceIds']}
    if reference:
        for path in (reference/'processing/runs/surface/checkpoints/candidate_store').glob('*.json'):
            for c in read_json(path)['payload'].get('candidates',[]):
                gid=source_group.get(c['region_id'])
                if gid:projection_views[gid][path.stem]+=c.get('coverage_pixels',0)
    group_obs=defaultdict(list)
    for i,o in enumerate(observations):group_obs[o['group']].append(i)
    details=[];records=[];valid=[];edges=[];views={};benchmark_groups=[]
    pred_tp=np.bincount(cell_group,weights=tp_weights,minlength=G)
    for i,p in enumerate(proposals):
        obs=[observations[j] for j in group_obs[i]];cids=sorted({o['camera_id'] for o in obs});focus=np.mean(p['bounds_local'],axis=0);radius=max(.01,float(np.linalg.norm(np.diff(p['bounds_local'],axis=0))/2))
        direction=np.asarray(cameras[p['representative_source_camera_id']]['center_world'])-mesh.origin_world-focus;direction/=max(np.linalg.norm(direction),1e-12)
        tp=float(pred_tp[i])
        ident=f'PRED3D-{i+1:04d}';score=max(o['confidence'] for o in obs)
        detail=dict(id=ident,sourceId=p['region_id'],index=i,focus=focus.tolist(),focusRadius=radius,viewDirection=direction.tolist(),sourceCameras=cids,score=score,
            representativeCamera=p['representative_source_camera_id'],prediction_area_m2=float(area[i]),tp_area_m2=tp,fp_area_m2=float(area[i]-tp),precision=tp/area[i] if area[i] else 0.)
        details.append(detail);matched=np.flatnonzero(intersections[:,i]>0).tolist()
        records.append([ident,int(bool(matched)),score,max(o['pixels'] for o in obs),float(area[i]*1e4),len(cids),len(obs),len(obs),0,0])
        if matched:valid.append(dict(id=ident,gtIds=[gt_rows[g]['id'] for g in matched],areaCm2=area[i]*1e4,confidence=score,supportingCameras=len(cids),observations=len(obs),components=len(obs)))
        for g in matched:
            overlap=float(intersections[g,i]);edges.append(dict(id=f'EDGE-{len(edges)+1:04d}',gtId=gt_rows[g]['id'],predictionId=ident,
                iou=overlap/(gt_area[g]+area[i]-overlap),gtCoverage=overlap/gt_area[g],predictionPurity=overlap/area[i],sharedCells=0))
    for row in gt_rows:
        gid=row['id'];anns=[a for a in annotations if a['gtId']==gid];cids=row['sourceCameras'];predids=row['segmentation']['prediction_indexes']
        contributions=defaultdict(float)
        for o in observations:
            if o['gt_overlap'].get(gid,0)>0:contributions[o['camera_id']]+=o['gt_overlap'][gid]
        contributing=sorted(contributions,key=lambda cid:(-contributions[cid],cid))
        ranked=sorted(projection_views[gid],key=lambda cid:(-projection_views[gid][cid],cid))
        original=[dict(kind='annotation',imageId=cid,annotationIds=[a['id'] for a in anns if a['imageId']==cid],role='original') for cid in cids]
        projected=[dict(kind='surface_reprojection',imageId=cid,role='projected',gtMaskUrl=f'/api/v2/surface/{gid}/{cid}/gt.png') for cid in ranked if cid not in cids]
        predcards=[dict(kind='current_predictions_frame',imageId=cid,role='prediction',tpContributionM2=contributions[cid],predictionMaskDataUri=f'/api/v2/prediction-mask/{cid}/full.png') for cid in contributing]
        aggregate=dict(kind='current_aggregate',imageId=cids[0],role='aggregate',predictionIds=row['analysisPredictionIds'],sharedGroup=False,associationGtIds=[gid],gtMaskUrl=f'/api/v2/surface/{gid}/{cids[0]}/gt.png',predictionMaskDataUri=f'/api/v2/surface/{gid}/{cids[0]}/prediction.png')
        views[gid]=dict(originalAnnotationCards=original,projectionCards=projected,predictionCards=predcards,aggregatedPredictionCard=aggregate)
        benchmark_groups.append(dict(id=gid,annotationIds=[a['id'] for a in anns],imageIds=cids,annotationCount=len(anns),tpAnnotations=0,fnAnnotations=0))
    retired=[source for source,target in reference_aliases.items() if source!=target]
    reference_review=dict(referenceGtCount=len(gt_rows),submittedGtCount=len(reference_aliases),supersededGtCount=len(retired),supersededIds=retired,warning='',referenceBySourceGtId=reference_aliases,referenceIds=[g['id'] for g in gt_rows])
    detection=dict(inspector_many_to_many_metrics=dict(matched_ground_truth_region_count=int(np.count_nonzero(intersections.sum(1)))),one_to_one_metrics=dict(thresholds={}))
    iou=intersections/np.maximum(1e-30,gt_area[:,None]+area[None,:]-intersections)
    for threshold in (0,.1,.25,.5,.75,1):
        count=int(np.count_nonzero(instance_matches(iou,threshold)>=0))
        detection['one_to_one_metrics']['thresholds'][str(threshold)]=dict(true_positive_instances=count,false_positive_instances=G-count,false_negative_instances=len(gt_rows)-count,precision=count/max(1,G),recall=count/max(1,len(gt_rows)))
    baseline=filter_meta['baseline']
    aggregation=dict(schemaVersion=CONTRACT,hasRegionConfidence=any(r['meanConfidence'] is not None for r in pred2d),groundTruth=gt_rows,validPredictions=valid,associations=edges,referenceReview=reference_review,displayMeshFingerprint=mesh_data['displayMeshFingerprint'],meshSha256=mesh.mesh_sha256,
        currentMetrics=baseline,detection=detection,candidateDetails=details,observations=observations,geometryVersion=3,gtAliases={g:t for g,t in reference_aliases.items() if g!=t},
        precisePredictionSurface=dict(records=[]),binary=dict(gt='/geometry/gt.f32',gtRibbons='/geometry/gt-outlines.f32',observationPositions='/geometry/observations.f32',observationIds='/geometry/observation-ids.u32',depthPositions='/geometry/depth-positions.f32',depthIndices='/geometry/depth-indices.u32'),binaryTypes=dict(observationIds='Uint32Array',depthIndices='Uint32Array'))
    js(out/'ReviewerTool/data/aggregation-data.js','BR05_AGGREGATION',aggregation)
    js(out/'ReviewerTool/data/benchmark-data.js','BR05_BENCHMARK',dict(images=images,annotations=annotations,predictions=pred2d,groundTruthRegions=benchmark_groups,metrics={},referenceReview=reference_review))
    js(out/'ReviewerTool/data/analysis-views.js','BR05_ANALYSIS_VIEWS',dict(regions=views))
    js(out/'ReviewerTool/data/candidate-data.js','BR05_CANDIDATES',dict(displayMeshFingerprint=mesh_data['displayMeshFingerprint'],fields=['id','automaticMatch','confidence','polygonPixels','areaCm2','views','observations','components','surfaceStart','surfaceCount'],records=records,summary=dict(candidates=G,predictionImages=len(images),contributingObservations=len(observations))))
    write_assets(out,project)
    atomic_json(out/'context.json',dict(project=str(project.root),job=str(job),review=str(review_path),referenceJob=str(reference) if reference else None,
        masks=masks,public_gt_ids=[r['id'] for r in gt_rows],observations=observations,group_obs=dict(group_obs),
        cluster_by_gt=[r['segmentation']['prediction_indexes'] for r in gt_rows],annotations=annotations,documents=documents,identity=key,
        referenceMerges=merge_file,gt_aliases={g:t for g,t in reference_aliases.items() if g!=t}))
    atomic_json(out/'provenance.json',provenance)
    (out/'analysis/exploration_v3/REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>Labell3D prediction review</title><h1>Saved prediction run</h1><p>Surface measurements use the saved surface cells. Reference surfaces use the union of manual annotations and any configured group merges.</p><a href="/provenance.json">Run inputs and checksums</a>',encoding='utf-8')
    result=dict(status='complete',identity=key,contract=CONTRACT,viewer='supplement-ReviewerTool-v3',revision='2026-10-30.2',reference_groups=len(gt_rows),prediction_groups=G,observations=len(observations),cameras=len(images),dataset_export=False,baseline=baseline)
    atomic_json(done,result);atomic_json(out/'status.json',result);print(json.dumps(result),flush=True)
    return out

def build_filters(out,obs,proposals,cameras,mesh,owner,weights,tp_weights,gt_cells,gt_weights,gt_area,ga,sorted_obs,starts,progress):
    G=len(proposals);O=len(obs);S=len(PIXELS)*len(CONFIDENCE)
    groups=np.array([o['group'] for o in obs],np.uint32);px=np.array([o['pixels'] for o in obs],np.uint32);conf=np.array([o['confidence'] for o in obs]);mapped=np.array([o['mapped_fraction'] for o in obs])
    names=sorted({o['camera_id'] for o in obs});name_index={name:i for i,name in enumerate(names)};cam=np.array([name_index[o['camera_id']] for o in obs],np.uint32)
    directions=np.array([np.asarray(cameras[o['camera_id']]['center_world'])-mesh.origin_world-np.mean(proposals[o['group']]['bounds_local'],axis=0) for o in obs]);directions/=np.maximum(1e-20,np.linalg.norm(directions,axis=1))[:,None]
    areas=np.zeros((S,G),'<f8');views=np.zeros((S,G),'<u4');best=np.zeros((S,G),'<f4');spans=np.zeros((S,G),'<f4');maps=np.zeros((S,G),'<f4');tp=np.zeros((S,G),'<f8')
    gt_atoms=[];gt_ids=[];gt_values=[];gt_offsets=[0];state=0
    for minimum in PIXELS:
        eligible=px>=minimum
        maximum=np.maximum.reduceat(np.where(eligible[sorted_obs],conf[sorted_obs],-1.),starts)
        for threshold in CONFIDENCE:
            alive=maximum+1e-7>=threshold;oa=eligible&(conf+1e-7>=threshold)
            areas[state]=np.bincount(owner[alive],weights=weights[alive],minlength=G);tp[state]=np.bincount(owner[alive],weights=tp_weights[alive],minlength=G)
            distinct=np.unique(groups[oa].astype(np.uint64)*len(names)+cam[oa]);views[state]=np.bincount((distinct//len(names)).astype(int),minlength=G)
            np.maximum.at(best[state],groups[oa],conf[oa]);np.maximum.at(maps[state],groups[oa],mapped[oa])
            active=np.flatnonzero(oa);unique,begin,count=np.unique(groups[active],return_index=True,return_counts=True)
            for g,b,n in zip(unique,begin,count):
                if n>1:
                    d=directions[active[b:b+n]];spans[state,g]=np.degrees(np.arccos(np.clip(np.min(d@d.T),-1,1)))
            for gi,(indexes,values) in enumerate(zip(gt_cells,gt_weights)):
                keep=alive[indexes];sums=np.bincount(owner[indexes[keep]],weights=values[keep],minlength=G);nonzero=np.flatnonzero(sums>0)
                gt_atoms.extend((nonzero+state*G).tolist());gt_ids.extend([gi]*len(nonzero));gt_values.extend(sums[nonzero].tolist())
            gt_offsets.append(len(gt_atoms))
            if state%15==0:progress('Prepare exact live-filter accounting',completed=state+1,total=S)
            state+=1
    baseline=metrics(tp[0].sum(),areas[0].sum(),ga)
    arrays=dict(groupArea=areas,groupViews=views,groupConfidence=best,groupMapped=maps,groupAngle=spans,
        atomArea=areas.ravel(),atomTP=tp.ravel(),atomOffsets=np.arange(S+1,dtype='<u4')*G,
        ownerOffsets=np.arange(S*G+1,dtype='<u4'),ownerGroups=np.tile(np.arange(G,dtype='<u4'),S),
        gtOffsets=np.array(gt_offsets,'<u4'),gtAtoms=np.array(gt_atoms,'<u4'),gtIds=np.array(gt_ids,'<u4'),gtWeights=np.array(gt_values,'<f8'),
        obsGroup=groups,obsPixels=px,obsConfidence=conf.astype('<f8'),obsNonempty=np.ones(O,'u1'),gtArea=gt_area.astype('<f8'))
    folder=out/'analysis/exploration_v3';descriptors=binary_bundle(folder/'filter-cache.bin',arrays)
    baseline_settings=dict(minPixels=0,minRegionConfidence=0,minArea=0,minViews=1,minBestConfidence=0,minAngle=0,minMapped=0)
    meta=dict(schema=CONTRACT,pixels=PIXELS,confidence=CONFIDENCE,groups=G,gt_instances=len(gt_area),observations=O,states=S,arrays=descriptors,
              binary='/analysis/exploration_v3/filter-cache.bin',baseline=baseline,baseline_settings=baseline_settings,pixel_probability_threshold=.5,pixel_probability_adjustable=False)
    atomic_json(folder/'filter-cache.json',meta)
    presets=dict(configurations_evaluated=0,selected=dict(settings={**baseline_settings,'minRegionConfidence':.9}),strict=dict(settings={**baseline_settings,'minViews':3}),global_only=dict(settings={**baseline_settings,'minPixels':1000}),note='Display presets for the saved prediction run.')
    atomic_json(folder/'optimization.json',presets)
    return meta,arrays
