"""Native image evidence from the refined supplement viewer, bound to this run."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,threading
import numpy as np
import shapely
from PIL import Image,ImageDraw
from project import read_json as read
from .filter_model import FilterModel
from .geometry import read_shapes,polygons,cell_shapes
def clean_surface_projection(mask,visible=None):
    """Bound target-image artefacts without changing saved 3D evidence.

    Both label and prediction projections use the maintained P3 budgets.
    Repairs cannot paint outside the first-hit visible supporting mesh faces.
    """
    if visible is not None and visible.shape!=mask.shape:raise ValueError('Visible support dimensions changed')
    if not mask.size:return mask.copy(),dict(source_island_pixels=0,removed_island_pixels=0,source_hole_pixels=0,repaired_hole_pixels=0,policy='Labell3D P3 bounded topology repair')
    from annotation_reprojection.vectorization import _remove_bounded_islands,_repair_bounded_holes,vectorize_mask_p3
    from inspect import signature
    settings=signature(vectorize_mask_p3).parameters
    maximum_pixels=settings['maximum_remove_island_pixels'].default
    maximum_fraction=settings['maximum_remove_island_fraction'].default
    cleaned,source,removed=_remove_bounded_islands(mask,
        maximum_island_pixels=maximum_pixels,maximum_removed_fraction=maximum_fraction)
    hole_fraction=settings['maximum_repair_hole_fraction'].default
    # Same bounded repair budget as vectorize_mask_p3; native vector edges are
    # kept for HQ display rather than applying its additional simplification.
    hole_budget=max(64,int(np.count_nonzero(cleaned)*hole_fraction))
    cleaned,holes,repaired=_repair_bounded_holes(cleaned,maximum_pixels=hole_budget,maximum_fraction=hole_fraction)
    excluded=0
    if visible is not None:
        excluded=int(np.count_nonzero(cleaned&~visible));cleaned&=visible
    return cleaned,dict(source_island_pixels=source,removed_island_pixels=int(np.count_nonzero(mask&~cleaned)),
        source_hole_pixels=holes,repaired_hole_pixels=int(np.count_nonzero(cleaned&~mask)),
        candidate_removed_island_pixels=removed,candidate_repaired_hole_pixels=repaired,
        maximum_repair_hole_fraction=hole_fraction,
        maximum_island_pixels=maximum_pixels,maximum_removed_fraction=maximum_fraction,
        excluded_nonvisible_pixels=excluded,display_cleanup_only=True,policy='Labell3D P3 bounded topology repair')


def clean_gt_projection(mask):
    """Compatibility entry point for label projection cleanup."""
    return clean_surface_projection(mask)


def paths_from_mask(mask,roi):
    x0,y0,_,_=map(int,roi)
    transitions=np.diff(np.pad(mask.astype(np.int8),((0,0),(1,1))),axis=1)
    ys,starts=np.nonzero(transitions==1);ye,ends=np.nonzero(transitions==-1)
    if not len(ys):return []
    shape=shapely.union_all(shapely.box(starts+x0,ys+y0,ends+x0,ys+y0+1))
    return [[np.asarray(r.coords)[:-1].tolist() for r in [part.exterior,*part.interiors]] for part in polygons(shape)]


def inside_shapes(shapes,faces,u,v):
    output=np.zeros(len(faces),bool)
    if not len(faces):return output
    unique,starts,counts=np.unique(faces,return_index=True,return_counts=True)
    for face,start,count in zip(unique,starts,counts):
        geometry=shapes.get(int(face))
        if geometry is not None:output[start:start+count]=shapely.intersects_xy(geometry,u[start:start+count],v[start:start+count])
    return output


class EvidenceService:
    def __init__(self,root):
        from annotation_reprojection.models import Camera
        from annotation_reprojection.mesh_cache import MeshCache
        self.root=Path(root);self.context=read(self.root/'context.json')
        self.prediction=read(self.context['review']);self.mesh=MeshCache.open(Path(self.prediction['mesh_cache_root']))
        self.cameras={}
        for c in self.prediction['camera_registry']:
            c=dict(c);c.update(c['intrinsics']);c.update(c['distortion'])
            c['image_path']=Path(c['image_path']) if c.get('image_path') else None
            for key in ['center_world','world_to_camera_rotation']:c[key]=np.asarray(c[key])
            self.cameras[c['camera_id']]=Camera(**{k:v for k,v in c.items() if k in Camera.__dataclass_fields__})
        self.public_gt_ids=self.context['public_gt_ids'];self.gt_aliases=self.context.get('gt_aliases',{})
        self.public_to_index={gid:i for i,gid in enumerate(self.public_gt_ids)}
        self.model=FilterModel(self.root);self.v3_index=self.context
        self.obs_index=self.context['observations'];self.group_obs={int(g):v for g,v in self.context['group_obs'].items()}
        self.gt_shapes=[read_shapes(self.root/'geometry/groups'/(gid+'.npz')) for gid in self.public_gt_ids]
        combined={}
        for group in self.gt_shapes:
            for f,s in group.items():combined.setdefault(f,[]).append(s)
        self.all_gt_shapes={f:shapely.union_all(v) for f,v in combined.items()}
        self.cache=self.root/'cache';self.cache.mkdir(exist_ok=True)
        self.identity=self.context['identity'][:20];self.visible_locks={};self.visible_lock=threading.Lock()
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='SupplementSurfaceGPU');self.renderer=None
        self.p_cells=np.load(self.root/'geometry/prediction-cells.npy',mmap_mode='r')
        self.p_offsets=np.load(self.root/'geometry/prediction-offsets.npy',mmap_mode='r')

    def regions(self,cid):
        if cid not in self.cameras:raise KeyError(cid)
        return Path(self.context['documents'][cid])

    @lru_cache(maxsize=1024)
    def observation_shapes(self,index):
        return read_shapes(self.root/'geometry/observations'/(self.obs_index[index]['id']+'.npz'))

    @lru_cache(maxsize=48)
    def group_shapes(self,index):
        lo,hi=self.p_offsets[index:index+2]
        return cell_shapes(self.p_cells[lo:hi])

    def rgba_mask(self,cid,original=False):
        if cid not in self.cameras:raise KeyError(cid)
        label='original' if original else 'prediction';target=self.cache/f'{self.identity}.{cid}.{label}.native.png'
        if target.exists():return target
        camera=self.cameras[cid]
        if original:
            image=Image.new('1',(camera.width,camera.height));draw=ImageDraw.Draw(image)
            for a in self.context['annotations']:
                if a['imageId']==cid:draw.polygon([tuple(p) for p in a['pixelPoints']],fill=1)
            mask=np.asarray(image,dtype=bool)
        else:
            path=Path(self.context['sourceFolder'])/'masks_clean'/(cid+'.png')
            with Image.open(path) as image:mask=np.asarray(image,dtype=bool)
        if mask.shape!=(camera.height,camera.width):raise RuntimeError('Native mask dimensions changed')
        rgba=np.zeros((*mask.shape,4),np.uint8);rgba[mask]=[240,228,66,51] if original else [0,114,178,85]
        self._save_image(target,rgba);return target

    def source_image(self,cid):
        if cid not in self.cameras:raise KeyError(cid)
        path=self.cameras[cid].image_path
        # Preserve the native decoded pixel grid even for files with an EXIF
        # orientation that a browser would otherwise rotate automatically.
        with Image.open(path) as image:
            if image.size!=(self.cameras[cid].width,self.cameras[cid].height):raise RuntimeError('Native source dimensions changed')
            if image.getexif().get(274,1)==1:return path
            target=self.cache/(cid+'.native.png')
            if not target.exists():image.convert('RGB').save(target)
            return target

    @staticmethod
    def _save_image(path,values):
        import uuid,os
        temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        Image.fromarray(values).save(temporary,format='PNG');os.replace(temporary,path)

    def _gpu_visibility(self,gid,cid,target):
        from annotation_reprojection.meshlets import MeshletCache
        from annotation_reprojection.meshlet_renderer import MeshletGBufferRenderer
        from annotation_reprojection.camera import project_world_physical
        if self.renderer is None:
            from graphics import configure
            configure();self.renderer=MeshletGBufferRenderer(self.mesh,MeshletCache.open(self.mesh.root/'meshlets_512'))
        index=None if gid=='ALL-GT' else self.public_to_index[gid]
        faces=set(self.all_gt_shapes if index is None else self.gt_shapes[index])
        for group in ([] if index is None else self.v3_index['cluster_by_gt'][index]):
            lo,hi=self.p_offsets[group:group+2];faces.update(np.unique(self.p_cells['face_id'][lo:hi]).tolist())
        supported=np.asarray(sorted(faces),np.uint32)
        camera=self.cameras[cid];points=np.asarray(self.mesh.positions[self.mesh.faces[supported]],np.float64).reshape(-1,3)+self.mesh.origin_world
        uv,z=project_world_physical(points,camera);valid=np.isfinite(uv).all(1)&(z>.05)
        if not np.any(valid):
            np.savez_compressed(target,faces=np.empty(0,np.uint32),u=np.empty(0),v=np.empty(0),xs=np.empty(0,np.uint32),ys=np.empty(0,np.uint32),roi=[0,0,0,0],gt=np.empty(0,bool),all_gt=np.empty(0,bool));return
        lo=np.maximum([0,0],np.floor(uv[valid].min(0)).astype(int)-3);hi=np.minimum([camera.width,camera.height],np.ceil(uv[valid].max(0)).astype(int)+4)
        x0,y0=map(int,lo);x1,y1=map(int,hi)
        if x0>=x1 or y0>=y1:
            np.savez_compressed(target,faces=np.empty(0,np.uint32),u=np.empty(0),v=np.empty(0),xs=np.empty(0,np.uint32),ys=np.empty(0,np.uint32),roi=[0,0,0,0],gt=np.empty(0,bool),all_gt=np.empty(0,bool));return
        buffer,_=self.renderer.render_roi(camera,(x0,y0,x1,y1))
        visible=np.isin(buffer.primitive_id,supported+1)&np.isfinite(buffer.linear_depth)&(buffer.linear_depth>0)
        ys,xs=np.nonzero(visible);faces=buffer.primitive_id[ys,xs]-1;bary=buffer.barycentric[ys,xs]
        order=np.argsort(faces,kind='stable');faces=faces[order];xs=xs[order].astype(np.uint32);ys=ys[order].astype(np.uint32);u=bary[order,1];v=bary[order,2]
        gt=inside_shapes(self.all_gt_shapes if index is None else self.gt_shapes[index],faces,u,v);all_gt=inside_shapes(self.all_gt_shapes,faces,u,v)
        np.savez_compressed(target,faces=faces,u=u,v=v,xs=xs,ys=ys,roi=[x0,y0,x1,y1],gt=gt,all_gt=all_gt)

    def _visibility_file(self,gid,cid):
        target=self.cache/f'{self.identity}.{gid}.{cid}.visibility.npz'
        with self.visible_lock:lock=self.visible_locks.setdefault((gid,cid),threading.Lock())
        with lock:
            if not target.exists():self.executor.submit(self._gpu_visibility,gid,cid,target).result()
        return target

    def _configuration(self,query):
        state=int(query.get('state',['0'])[0]);config={name:float(query.get(key,[default])[0]) for name,key,default in [('minArea','area','0'),('minViews','views','1'),('minBestConfidence','best','0'),('minAngle','angle','0'),('minMapped','mapped','0')]}
        if not 0<=state<self.model.meta['states'] or any(not np.isfinite(v) or v<0 for v in config.values()):raise KeyError('Unknown filter state')
        return state,config

    def all_labels(self,cid):
        if cid not in self.cameras:raise KeyError(cid)
        target=self.cache/f'{self.identity}.ALL-GT.{cid}.json'
        if target.exists():return target
        with np.load(self._visibility_file('ALL-GT',cid),allow_pickle=False) as a:
            faces=a['faces'];u=a['u'];v=a['v'];xs=a['xs'];ys=a['ys'];roi=a['roi']
        x0,y0,x1,y1=map(int,roi);labels=[]
        for i,shapes in enumerate(self.gt_shapes):
            bits=inside_shapes(shapes,faces,u,v)
            if not np.any(bits):continue
            mask=np.zeros((y1-y0,x1-x0),bool);mask[ys,xs]=bits
            mask,audit=clean_gt_projection(mask)
            labels.append(dict(gt_id=self.public_gt_ids[i],polygons=paths_from_mask(mask,roi),cleanup=audit))
        value=dict(schema='all-visible-gt-labels.v3.1',camera_id=cid,width=self.cameras[cid].width,height=self.cameras[cid].height,labels=labels)
        self._save_json(target,value);return target

    @staticmethod
    def _save_json(target,value):
        import os,uuid
        temporary=target.with_name(target.name+'.'+uuid.uuid4().hex+'.tmp');temporary.write_text(json.dumps(value,separators=(',',':')),encoding='utf-8');os.replace(temporary,target)

    def surface_polygons(self,gid,cid,query):
        gid=self.gt_aliases.get(gid,gid)
        if gid not in self.public_to_index or cid not in self.cameras:raise KeyError('Unknown surface')
        state,config=self._configuration(query);digest=hashlib.sha256(json.dumps([state,config],sort_keys=True).encode()).hexdigest()[:16]
        target=self.cache/f'{self.identity}.disjoint-v6.{gid}.{cid}.{digest}.json'
        if target.exists():return target
        visible_file=self._visibility_file(gid,cid);index=self.public_to_index[gid]
        active_groups=self.model.groups(state,config);active_obs=self.model.observations(state,active_groups)
        selected=[o for g in self.v3_index['cluster_by_gt'][index] for o in self.group_obs[g] if active_obs[o]]
        combined={}
        for observation in selected:
            for face,shape in self.observation_shapes(observation).items():combined.setdefault(face,[]).append(shape)
        shapes={f:shapely.union_all(items) for f,items in combined.items()}
        with np.load(visible_file,allow_pickle=False) as a:
            faces=a['faces'];u=a['u'];v=a['v'];xs=a['xs'];ys=a['ys'];roi=a['roi'];gt=a['gt'];all_gt=a['all_gt']
        prediction=inside_shapes(shapes,faces,u,v);x0,y0,x1,y1=map(int,roi);arrays={}
        visible=np.zeros((y1-y0,x1-x0),bool);visible[ys,xs]=True
        gt_mask=np.zeros_like(visible);gt_mask[ys,xs]=gt
        gt_mask,cleanup=clean_surface_projection(gt_mask,visible);gt=gt_mask[ys,xs]
        prediction_mask=np.zeros_like(visible);prediction_mask[ys,xs]=prediction
        prediction_visible=np.zeros_like(visible)
        prediction_visible[ys,xs]=np.isin(faces,np.asarray(list(shapes),dtype=faces.dtype))
        prediction_mask,prediction_cleanup=clean_surface_projection(prediction_mask,prediction_visible)
        prediction=prediction_mask[ys,xs]
        for name,bits in dict(gt=gt,prediction=prediction,tp=gt&prediction,fn=gt&~prediction,fp=prediction&~gt,prediction_without_tp=prediction&~gt).items():
            mask=np.zeros((y1-y0,x1-x0),bool);mask[ys,xs]=bits
            arrays[name]=paths_from_mask(mask,roi)
        value=dict(schema='native-continuous-visible-surface-polygons.v4',width=self.cameras[cid].width,height=self.cameras[cid].height,
            gt_id=gid,camera_id=cid,configuration=dict(state=state,**config),gt_source_contract='labell3d.clean-before-render.v3',
            prediction_source_contract='saved-filtered-surface-with-bounded-target-cleanup.v1',
            target_cleanup=cleanup,prediction_cleanup=prediction_cleanup,**arrays)
        self._save_json(target,value)
        return target

    def image_options(self,cid):
        """Display the saved label-quality decisions and the actual paper grid."""
        if cid not in self.cameras:raise KeyError(cid)
        from annotation_reprojection.dataset_constructor import fixed_grid_origins
        from annotation_reprojection.rle import decode_binary_mask_roi
        camera=self.cameras[cid];target=self.cache/f'{self.identity}.image-options-v1.{cid}.json'
        job=Path(self.context['referenceJob']) if self.context.get('referenceJob') else None
        rows=[]
        if job:
            if not job.is_dir():raise ValueError('Missing saved reference job for label quality')
            from group_quality import apply_source_reviews,source_exclusions
            from label_masks import normalize_payload
            manifest=job/'group-quality.json'
            if manifest.is_file():
                quality=read(manifest);path=job/quality['folder']/'candidates'/(cid+'.json')
                payload=normalize_payload(apply_source_reviews(read(path)['payload'],source_exclusions(job)))
                rows=payload.get('group_quality',[])
        ignored=np.zeros((camera.height,camera.width),bool);accepted=np.zeros_like(ignored)
        for row in rows:
            if not row.get('mask_rle'):continue
            mask,shape,(x,y)=decode_binary_mask_roi(row['mask_rle'])
            dest=accepted if row['status']=='accepted' else ignored
            dest[y:y+mask.shape[0],x:x+mask.shape[1]]|=mask
        ignored&=~accepted
        source_map={}
        if (self.root/'geometry/reference-render.json').exists():
            for group in read(self.root/'geometry/reference-render.json')['rows']:
                for source in [group['sourceId'],*group.get('sourceIds',[])]:source_map[source]=group['id']
        quality_labels=[]
        for row in rows:
            if row['status']=='accepted' or not row.get('mask_rle'):continue
            mask,_,(x,y)=decode_binary_mask_roi(row['mask_rle']);h,w=mask.shape
            mask=mask&~accepted[y:y+h,x:x+w]
            quality_labels.append(dict(gt_id=source_map.get(row['id']),polygons=paths_from_mask(mask,(x,y,x+w,y+h))))
        tile=dict(width=1216,height=1120)
        origins=fixed_grid_origins((camera.height,camera.width),tile) if camera.width>=1216 and camera.height>=1120 else []
        value=dict(camera_id=cid,quality_available=bool(rows),ignored=paths_from_mask(ignored,(0,0,camera.width,camera.height)),
                   quality_policy='physical-group-quality-v2',quality_labels=quality_labels,grid=dict(**tile,origins=origins),
                   quality=[dict(id=r['id'],status=r['status'],reasons=r.get('reasons',[])) for r in rows])
        self._save_json(target,value);return target

    def surface_mask(self,gid,cid,kind):
        # Legacy image URLs now receive the corrected continuous footprint.
        if kind not in ('gt','prediction','tp','fn','fp'):raise KeyError(kind)
        source=self.surface_polygons(gid,cid,{})
        target=source.with_name(source.stem+'.'+kind+'.png')
        if target.exists():return target
        import cv2
        value=read(source);rgba=np.zeros((value['height'],value['width'],4),np.uint8);mask=np.zeros(rgba.shape[:2],np.uint8)
        for part in value[kind]:
            rings=[np.rint(ring).astype(np.int32) for ring in part];cv2.fillPoly(mask,rings,1)
        colors=dict(gt=[240,228,66,51],prediction=[0,114,178,90],tp=[0,158,115,125],fn=[213,94,0,125],fp=[0,114,178,100]);rgba[mask.astype(bool)]=colors[kind];self._save_image(target,rgba);return target
