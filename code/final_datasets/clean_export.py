"""Image, label and mask operations shared by the A/B/C tile exporter."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, os
import cv2, numpy as np
from PIL import Image
from . import VARIANTS
from .contract import Observation, union
from .projection_geometry import evaluate
from .instance_context import relations as instance_relations
from .artifact_integrity import sha as artifact_sha
from project import read_json, sha
from annotation_reprojection.rle import decode_binary_mask_roi

CLEAN_EXPORT_PARAM_CSV_ROWS_VARIANT = 'B'
CSV_FIELDS=['image','label','mask','bridge','dataset','split','source_image','source_camera_id',
    'camera_unit_id','tile_id','tile_x','tile_y','tile_width','tile_height','source_width','source_height',
    'damage_groups','foreground_pixels','polygon_count','vertex_count','ignored_pixels','ignored_polygon_count',
    'image_sha256','source_image_sha256']


def csv_rows(record,bridge,variant=CLEAN_EXPORT_PARAM_CSV_ROWS_VARIANT):
    prefix=Path('Meta')/VARIANTS[variant]
    for row in record['tiles'][variant]:
        yield dict(image=Path(row['files']['images']).relative_to(prefix).as_posix(),
            label=Path(row['files']['labels']).relative_to(prefix).as_posix(),
            mask=Path(row['files']['masks']).relative_to(prefix).as_posix(),bridge=bridge,dataset=variant,
            split=record['role'],source_image=record['source_image'],source_camera_id=record['camera_id'],
            camera_unit_id=record['unit_id'],tile_id=row['tile_id'],tile_x=row['x'],tile_y=row['y'],
            tile_width=row['width'],tile_height=row['height'],source_width=record['native_shape'][1],
            source_height=record['native_shape'][0],damage_groups=json.dumps(row['groups'],separators=(',',':')),
            foreground_pixels=row['foreground_pixels'],polygon_count=row['polygons'],vertex_count=row['vertices'],
            ignored_pixels=row.get('ignored_pixels',0),ignored_polygon_count=row.get('ignored_polygons',0),
            image_sha256=row['sha256']['images'],source_image_sha256=record['image_sha256'])


def file_identity(path):
    s=Path(path).stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def write_lossless_rgb(path,rgb):
    """PNG level 3 changes compression effort, never the decoded sensor pixels."""
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.writing.png')
    Image.fromarray(rgb).save(temporary,format='PNG',compress_level=3)
    os.replace(temporary,path)


class CleanWorker:
    def __init__(self,job,root,signature):
        cv2.setNumThreads(1)
        self.job=Path(job);self.root=Path(root);self.state=self.root;self.output=self.root.parent.parent
        self.phase=self.state/'phases/BC'
        self.signature=signature;self.plan=read_json(self.state/'plan.json')
        self.aliases={rid:gid for gid,g in self.plan['groups'].items() for rid in g['members']}
        self.photos=read_json(self.state/'local-photos/inventory.json')
        manifest=read_json(self.job/'processing/runs/surface/input_manifest.json')
        self.sources={(r['source_camera_id'],r['source_line_sha256']):r['region_id'] for r in manifest['labels']}
        self.relations=instance_relations(read_json(self.job/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json'),self.aliases)
        frozen=read_json(self.state/'inputs.json')
        self.compatible_signatures={self.signature,*frozen.get('compatible_signatures',[])}
        self.previous=Path(frozen['release'].get('supersedes',self.output))/self.root.name
        self.variants=frozen['release'].get('enabled_variants',['B','C'])
        self.quality_folder=None;self.source_reviews={}
        if 'C' in self.variants:
            for name in ('group-quality.json','source-quality.json'):
                path=self.job/name
                if (sha(path) if path.exists() else None)!=frozen['inputs'].get(name):raise RuntimeError('Frozen C quality changed')
            self.quality_folder=self.job/read_json(self.job/'group-quality.json')['folder']/'candidates'
            if (self.job/'source-quality.json').exists():self.source_reviews=read_json(self.job/'source-quality.json').get('sources',{})
        self.rgb_cache=None

    def close(self):self.rgb_cache=None

    def observations(self,frame):
        cid=frame['camera_id'];shape=(int(frame['height']),int(frame['width']))
        path=self.job/'processing/runs/surface/checkpoints/candidate_store'/(cid+'.json')
        fingerprint=sha(path)
        if fingerprint!=frame['raw_projection_sha256']:raise RuntimeError('Raw captured projection changed: '+cid)
        raw=read_json(path)['payload']
        if raw['camera_id']!=cid:raise RuntimeError('Wrong capture camera')
        pieces=defaultdict(list);verdicts=[]
        for candidate in raw.get('candidates',[]):
            gid=self.aliases[candidate['region_id']]
            for component in candidate.get('components',[]):
                values,full,(x,y)=decode_binary_mask_roi(component['mask_rle'])
                if tuple(full)!=shape or x<0 or y<0 or x+values.shape[1]>shape[1] or y+values.shape[0]>shape[0]:
                    raise RuntimeError('Captured support exceeds photograph')
                verdict=evaluate(component);key=(gid,verdict['passed'])
                pieces[key].append((x,y,values))
                verdicts.append(dict(group=gid,region=candidate['region_id'],component=component['component_id'],**verdict))
        source=self.job/'inputs/labels'/(cid+'.txt')
        if source.exists():
            for raw_line in source.read_bytes().splitlines(keepends=True):
                line=raw_line.decode('utf-8-sig').strip();fields=line.split()
                if not fields or fields[0]!='0':continue
                rid=self.sources[cid,hashlib.sha256(raw_line).hexdigest()];gid=self.aliases[rid]
                points=np.rint(np.array(list(map(float,fields[1:]))).reshape(-1,2)*[shape[1],shape[0]]).astype(np.int32)
                lo=np.maximum(0,points.min(axis=0));hi=np.minimum([shape[1]-1,shape[0]-1],points.max(axis=0))
                if (hi<lo).any():raise RuntimeError('Original annotation outside photograph')
                values=np.zeros((hi[1]-lo[1]+1,hi[0]-lo[0]+1),np.uint8)
                cv2.fillPoly(values,[points-lo],1);pieces[gid,True].append((int(lo[0]),int(lo[1]),values.astype(bool)))
        result=[]
        for (gid,passed),parts in sorted(pieces.items()):
            x,y,values=union(parts)
            if values.any():result.append(Observation(gid,gid,'original_and_raw_projection',x,y,values,
                sensor_shape=shape,geometry_passed=passed))
        return result,shape,fingerprint,verdicts

    def native_rgb(self,frame,shape):
        cid=frame['camera_id'];path=Path(self.photos[cid]['path'])
        if self.rgb_cache is not None and self.rgb_cache[0]==cid:return self.rgb_cache[1]
        if artifact_sha(path)!=frame['image_sha256']:raise RuntimeError('Original photo changed: '+cid)
        with Image.open(path) as im:rgb=np.array(im.convert('RGB'))
        if rgb.shape!=(*shape,3):raise RuntimeError('Original sensor size changed')
        self.rgb_cache=(cid,rgb)
        return rgb

    def quality(self,frame):
        if self.quality_folder is None:return {},None
        path=self.quality_folder/(frame['camera_id']+'.json');fingerprint=sha(path)
        if fingerprint!=frame['projection_payload_sha256']:raise RuntimeError('Frozen C camera quality changed')
        payload=read_json(path)['payload']
        if payload['camera_id']!=frame['camera_id']:raise RuntimeError('C quality belongs to another camera')
        from group_quality import apply_source_reviews
        payload=apply_source_reviews(payload,self.source_reviews)
        return {row['id']:dict(passed=row['status']=='accepted',reasons=row.get('reasons',[])) for row in payload.get('group_quality',[])},fingerprint
