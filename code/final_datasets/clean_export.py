"""Meta-only B/C export from raw visibility, with serialized YOLO validation."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import argparse,csv,hashlib,json,os,shutil,time,traceback
import cv2,numpy as np,yaml
from PIL import Image
from shapely.geometry import Polygon
from . import ROOT,APP,VARIANTS,ROLES,pipeline_implementation
from .contract import Observation,union,fragment
from .crop_support import usable_support,BC_POLICY
from .projection_geometry import evaluate,POLICY as GEOMETRY_POLICY
from .c_quality_support import support as c_support,POLICY as C_POLICY
from .clean_labels import contours,rasterize,POLICY as VECTOR_POLICY
from .c_ignore import annotations as c_annotations,split_rows,rasterize_ignored,POLICY as IGNORE_POLICY
from .hole_cleanup import fill_small_holes
from .instance_context import relations as instance_relations,instances as crop_instances
from .instance_semantics import SemanticConflict,validate as validate_semantics
from .damage_split import foreign_guard,POLICY as SPLIT_POLICY
from .artifact_integrity import sha as artifact_sha
from .exporter import digest,inputs_signature,link
from .execution import run as execute,Options,ExportStopped
from .parallel import safe_stage
from project import read_json,atomic_json,sha
from annotation_reprojection.rle import decode_binary_mask_roi
from annotation_reprojection.dataset_constructor import fixed_grid_origins,_atomic_png,_atomic_rgb_png,_atomic_text

# Sampling and execution defaults.
CLEAN_EXPORT_PARAM_CSV_ROWS_VARIANT = 'B'
CLEAN_EXPORT_PARAM_REBUILD_CSV_VARIANT = 'B'
CLEAN_EXPORT_PARAM_APPEND_CSV_VARIANT = 'B'
CLEAN_EXPORT_PARAM_MAIN_WORKERS = 4
CLEAN_EXPORT_PARAM_MAIN_MAX_WORKERS = 12
CLEAN_EXPORT_PARAM_MAIN_ADAPTIVE = True
CLEAN_EXPORT_PARAM_MAIN_CAMERA_TIMEOUT_SECONDS = 7200.0


# Module parameters. Explicit configuration overrides take precedence.
CLEAN_EXPORT_DEFAULT_HASH_IMAGES = False
CLEAN_EXPORT_DEFAULT_ALLOW_LEGACY_IGNORE = False
CLEAN_EXPORT_DEFAULT_WORKERS = 1
CLEAN_EXPORT_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD = 5
CLEAN_EXPORT_DEFAULT_WIDTH = 1216
CLEAN_EXPORT_DEFAULT_FOREIGN_DAMAGE_MARGIN = 200
CLEAN_EXPORT_RUN_ABS_PSUTIL_PROCESS_PREVIOUS_PID_CREATE_TIME_PREVIOUS_CREATEDAT_THRESHOLD = 2
CLEAN_EXPORT_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD_2 = 1024
CLEAN_EXPORT_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD_3 = 3
CLEAN_EXPORT_PROCESS_PIECE_ACCEPTED_SUM_MAX_1_PIECE_SUM_THRESHOLD = 0.9
CLEAN_EXPORT_VALIDATE_RECORD_ROW_VERTICES_THRESHOLD = 2


CONTRACT='export-v1.1-clean-bc-polygons.v4'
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


def rebuild_csv(output,bridges,variant=CLEAN_EXPORT_PARAM_REBUILD_CSV_VARIANT,phase='BC'):
    """Reconstruct the live index from committed checkpoints; safe after interruption."""
    path=Path(output)/'Meta'/VARIANTS[variant]/'image_index.csv';path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.writing.csv');indexed=set()
    with temporary.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=CSV_FIELDS);writer.writeheader()
        for bridge in bridges:
            for checkpoint in sorted((Path(output)/'_audit'/bridge/'phases'/phase/'cameras').glob('*.json')):
                record=read_json(checkpoint);writer.writerows(csv_rows(record,bridge,variant))
                indexed.add((bridge,record['unit_id']))
    os.replace(temporary,path)
    return indexed


def append_csv(output,record,bridge,variant=CLEAN_EXPORT_PARAM_APPEND_CSV_VARIANT):
    path=Path(output)/'Meta'/VARIANTS[variant]/'image_index.csv'
    with path.open('a',newline='',encoding='utf-8') as stream:
        csv.DictWriter(stream,fieldnames=CSV_FIELDS).writerows(csv_rows(record,bridge,variant))


def file_identity(path):
    s=Path(path).stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def dataset_yaml(root):
    root=Path(root)
    for role in ROLES:
        for kind in ('images','labels','masks'):(root/role/kind).mkdir(parents=True,exist_ok=True)
    metadata=dict(path=str(root.resolve()),train='train/images',val='valid/images',test='test/images',names={0:'Delamination'})
    if root.name==VARIANTS['C']:
        metadata.update(names={0:'Delamination',255:'ignored'},ignore_index=255,
            ignored_label_id=255,trainable_class_ids=[0])
    (root/'dataset.yaml').write_text(yaml.safe_dump(metadata,sort_keys=False),encoding='utf-8')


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

    def process(self,frame):
        cid=frame['camera_id'];uid=frame['unit_id'];saved=self.phase/'cameras'/(uid+'.json')
        if saved.exists():
            rec=read_json(saved)
            if rec['input_signature'] not in self.compatible_signatures:raise RuntimeError('Incompatible camera checkpoint')
            validate_record(self.output,rec,hash_images=True)
            return dict(resumed=True,tiles={v:len(rec['tiles'][v]) for v in self.variants})
        if shutil.disk_usage(self.root).free<CLEAN_EXPORT_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD*CLEAN_EXPORT_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD_2**CLEAN_EXPORT_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD_3:raise RuntimeError('Less than 5 GB free on export volume')
        stage=safe_stage(self.phase,uid)
        if stage.exists():
            archive=self.phase/'failed-attempts'/f'{uid}-{time.time_ns()}';archive.parent.mkdir(parents=True,exist_ok=True)
            stage.replace(archive)
        stage.mkdir(parents=True)
        observations,shape,raw_sha,geometry=self.observations(frame)
        quality,quality_sha=self.quality(frame)
        forbidden,guard=foreign_guard(observations,self.plan,frame['role'],shape)
        all_own=[o for o in observations if self.plan['groups'][o.group]['role']==frame['role']]
        own=[o for o in all_own if o.geometry_passed]
        authored={self.aliases[rid] for (source,_),rid in self.sources.items() if source==cid}
        rec=dict(export_name='Export v1.1',export_contract=CONTRACT,variant='BC',unit_id=uid,camera_id=cid,
            role=frame['role'],input_signature=self.signature,native_shape=list(shape),image_sha256=frame['image_sha256'],
            source_image=str(Path(self.photos[cid]['path'])),artifact_layout='meta-only.v1',
            raw_capture_sha256=raw_sha,quality_capture_sha256=quality_sha,quality_screening={'B':False,'C':True},vector_policy=VECTOR_POLICY,
            c_crop_quality_policy=C_POLICY,ignore_annotation_policy=IGNORE_POLICY,quality_decisions=quality,
            split_rgb_policy=SPLIT_POLICY,geometry_policy=GEOMETRY_POLICY,geometry_decisions=geometry,
            blacked_out_pixels=int(forbidden.sum()),guard=guard,tiles={v:[] for v in self.variants},
            omissions=[],validation='serialized class0 foreground and class255 ignore, exact semantic masks and native RGB verified before commit')
        oldpath=self.previous/'_audit/phases/B/cameras'/(uid+'.json')
        old=read_json(oldpath) if oldpath.exists() else {'tiles':{'B':[]}}
        previous={r['tile_id']:r for r in old['tiles']['B']}
        for x,y in fixed_grid_origins(shape,{'width':CLEAN_EXPORT_DEFAULT_WIDTH,'height':1120}):
            border=forbidden[y:y+1120,x:x+1216]
            variants={v:dict(rows=[],groups=[],decisions=[]) for v in self.variants}
            group_rows=defaultdict(list)
            for item in own:
                local=fragment(item,x,y,(1120,1216))
                if local is None:continue
                local &= ~border
                local,hole_cleanup=fill_small_holes(local,border)
                usable,components=usable_support(local,variant='B',origin=(x,y),sensor_shape=shape,reference=(item.x,item.y,item.values))
                if not usable.any():continue
                lines,represented,evidence=contours(usable,border)
                variants['B']['decisions'].append(dict(group=item.group,components=components,
                    vectorization=evidence,tiny_hole_cleanup=hole_cleanup))
                variants['B']['rows'].extend(lines);variants['B']['groups'].append(item.group)
                group_rows[item.group].extend(lines)
                if 'C' in variants:
                    if item.group not in quality:raise RuntimeError('Missing saved C group quality decision: '+item.group)
                    kept=[];raw_decisions=[];written_decisions=[]
                    if quality[item.group]['passed']:
                        accepted,raw_decisions=c_support(usable)
                        written_accepted,written_decisions=c_support(represented)
                        for line in lines:
                            piece=rasterize([line],(1120,1216))
                            if not (piece&~written_accepted).any() and (piece&accepted).sum()/max(1,piece.sum())>=CLEAN_EXPORT_PROCESS_PIECE_ACCEPTED_SUM_MAX_1_PIECE_SUM_THRESHOLD:kept.append(line)
                    variants['C']['decisions'].append(dict(group=item.group,quality=quality[item.group],
                        raw_crop_components=raw_decisions,written_crop_components=written_decisions,retained_polygons=len(kept)))
                    if kept:variants['C']['rows'].extend(kept);variants['C']['groups'].append(item.group)
            tile_id=self.root.name+'__'+uid+f'__x{x:04d}_y{y:04d}'
            b_image=None;b_mask=None
            for variant,data in variants.items():
                rows=list(dict.fromkeys(data['rows']))
                if not rows:
                    if variant=='C' and variants['B']['rows']:
                        rec['omissions'].append(dict(variant='C',tile_id=tile_id,reason='No actual class-0 damage remains'))
                    continue
                mask=rasterize(rows,(1120,1216))
                if (mask&border).any():raise RuntimeError('Polygon crosses foreign-damage blackout')
                if variant=='C' and (b_mask is None or (mask&~b_mask).any()):raise RuntimeError('C foreground is not a subset of B')
                semantic=mask.astype(np.uint8);written_rows=rows;ignore_counts={}
                if variant=='C':
                    try:
                        tile=dict(x=x,y=y,width=CLEAN_EXPORT_DEFAULT_WIDTH,height=1120,groups=data['groups'])
                        owners=crop_instances(all_own,self.plan,frame['role'],tile,group_rows,rows,authored)
                        written_rows,semantic,ignore_counts=c_annotations(rows,owners,self.relations,border,b_mask,group_rows)
                        rows=split_rows(written_rows)[0]
                    except SemanticConflict as error:
                        rec['omissions'].append(dict(variant='C',tile_id=tile_id,reason=str(error),review_required=True))
                        continue
                paths={kind:stage/'dataset'/'Meta'/VARIANTS[variant]/frame['role']/kind/(tile_id+('.txt' if kind=='labels' else '.png')) for kind in ('images','labels','masks')}
                reused=False
                if variant=='B':
                    rgb=self.native_rgb(frame,shape)[y:y+1120,x:x+1216].copy();rgb[border]=0
                    prior=previous.get(tile_id)
                    if prior:
                        imagepath=self.previous/prior['files']['images']
                        if imagepath.exists() and artifact_sha(imagepath)==prior['sha256']['images']:
                            with Image.open(imagepath) as im:existing=np.asarray(im)
                            if np.array_equal(existing,rgb):link(imagepath,paths['images']);reused=True
                    if not reused:write_lossless_rgb(paths['images'],rgb)
                    with Image.open(paths['images']) as im:
                        if not np.array_equal(np.asarray(im),rgb):raise RuntimeError('Lossless RGB encoding changed pixels')
                    b_image=paths['images'];b_mask=mask
                else:
                    link(b_image,paths['images']);reused=True
                _atomic_png(paths['masks'],semantic);_atomic_text(paths['labels'],''.join(r+'\n' for r in written_rows))
                row=dict(tile_id=tile_id,x=x,y=y,width=CLEAN_EXPORT_DEFAULT_WIDTH,height=1120,role=frame['role'],camera_id=cid,
                    groups=sorted(set(data['groups'])),foreground_pixels=int(mask.sum()),ignored_pixels=int((semantic==255).sum()),
                    polygons=len(rows),vertices=sum((len(r.split())-1)//2 for r in rows),decisions=data['decisions'],
                    files={k:p.relative_to(stage/'dataset').as_posix() for k,p in paths.items()},
                    sha256={k:artifact_sha(p) for k,p in paths.items()},reused_identical_rgb=reused)
                row.update(ignore_counts)
                rec['tiles'][variant].append(row)
        validate_record(stage/'dataset',rec,hash_images=True)
        for row in [r for values in rec['tiles'].values() for r in values]:
            for rel in row['files'].values():
                target=self.output/rel;target.parent.mkdir(parents=True,exist_ok=True)
                os.replace(stage/'dataset'/rel,target)
            row['file_identity']={k:file_identity(self.output/rel) for k,rel in row['files'].items()}
        guard_path=self.phase/'guards'/(uid+'.forbidden.png')
        _atomic_png(guard_path,forbidden.astype(np.uint8));rec['guard_sha256']=sha(guard_path)
        atomic_json(saved,rec)
        shutil.rmtree(safe_stage(self.phase,uid))
        return dict(resumed=False,tiles={v:len(rec['tiles'][v]) for v in self.variants})


def validate_record(root,record,hash_images=CLEAN_EXPORT_DEFAULT_HASH_IMAGES,allow_legacy_ignore=CLEAN_EXPORT_DEFAULT_ALLOW_LEGACY_IGNORE,variants=None):
    b_tiles={row['tile_id']:row for row in record['tiles']['B']}
    for variant,row in [(v,r) for v,rows in record['tiles'].items() for r in rows]:
        if variants is not None and variant not in variants:continue
        files={k:Path(root)/v for k,v in row['files'].items()}
        for kind,path in files.items():
            if kind!='images' or hash_images:
                if artifact_sha(path)!=row['sha256'][kind]:raise RuntimeError('Release artifact changed: '+str(path))
            elif file_identity(path)!=row['file_identity'][kind]:raise RuntimeError('Image changed after pixel verification')
        lines=files['labels'].read_text().splitlines()
        if not lines:raise RuntimeError('Empty positive tile')
        classified=split_rows(lines)
        if variant!='C' and classified[255]:raise RuntimeError('Ignore class exported outside C')
        for line in lines:
            fields=line.split()
            coords=np.array(list(map(float,fields[1:]))).reshape(-1,2)*[1216,1120]
            p=Polygon(coords)
            if not p.is_valid or p.area<=0:raise RuntimeError('Degenerate or self-crossing contour')
        expected=rasterize(classified[0],(1120,1216))
        if not expected.any():raise RuntimeError('Empty positive tile')
        with Image.open(files['masks']) as im:mask=np.asarray(im)
        if not set(np.unique(mask))<=({0,1,255} if variant=='C' else {0,1}) or not np.array_equal(mask==1,expected):raise RuntimeError('Mask foreground differs from final polygons')
        if int((mask==1).sum())!=row['foreground_pixels']:raise RuntimeError('Foreground count mismatch')
        if not np.array_equal(usable_support(mask==1,variant='B',validation_only=True)[0],mask==1):raise RuntimeError('Unusable annotation component')
        if variant=='C':
            if not allow_legacy_ignore:
                if record.get('ignore_annotation_policy')!=IGNORE_POLICY:raise RuntimeError('C needs class-255 ignore migration')
                if not np.array_equal(rasterize_ignored(classified[255],mask.shape),mask==255):raise RuntimeError('C ignore polygons differ from semantic mask')
                if row.get('ignored_pixels')!=int((mask==255).sum()) or row.get('ignored_polygons')!=len(classified[255]):raise RuntimeError('C ignore count mismatch')
                if row['polygons']!=len(classified[0]) or row['vertices']!=sum((len(line.split())-1)//CLEAN_EXPORT_VALIDATE_RECORD_ROW_VERTICES_THRESHOLD for line in classified[0]):
                    raise RuntimeError('C foreground polygon/vertex count mismatch')
                validate_semantics(lines,mask.shape)
                ownership=row.get('instance_ownership',{})
                if ownership.get('mixed_instance_classes')!=0 or set(ownership.get('accepted_groups',[]))!=set(row['groups']):
                    raise RuntimeError('Missing or inconsistent C physical-instance ownership')
                assigned=ownership.get('instance_class_ids',{})
                if any(assigned.get(gid)!=0 for gid in ownership['accepted_groups']) or any(assigned.get(gid)!=255 for gid in ownership.get('rejected_groups',[])):
                    raise RuntimeError('Physical instance has inconsistent class assignment')
            if not np.array_equal(c_support(mask==1)[0],mask==1):raise RuntimeError('C violates paper area / secondary-axis / width limits')
            baseline=b_tiles.get(row['tile_id'])
            if baseline is None or baseline['sha256']['images']!=row['sha256']['images']:raise RuntimeError('B/C RGB mismatch')
            with Image.open(Path(root)/baseline['files']['masks']) as im:b_mask=np.asarray(im)==1
            if ((mask==1)&~b_mask).any():raise RuntimeError('C is not a B foreground subset')


def initialize(*args):return CleanWorker(*args)
def process(worker,frame):return worker.process(frame)


def _verify_checkpoint(task):
    """Read-only validation in a worker; keep OpenCV from oversubscribing CPUs."""
    output,path=task
    cv2.setNumThreads(1)
    record=read_json(path)
    validate_record(output,record)
    return record


def _verified_records(output,paths,workers):
    tasks=((str(output),str(path)) for path in paths)
    if workers<=1:
        for task in tasks:yield _verify_checkpoint(task)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(_verify_checkpoint,tasks,chunksize=1)


def verify_release(output,config,progress,workers=CLEAN_EXPORT_DEFAULT_WORKERS):
    variants=config['enabled_variants'];index={v:[] for v in variants};counts={v:Counter() for v in variants}
    summaries={};expected={v:set() for v in variants}
    for bridge in config['jobs']:
        state=output/'_audit'/bridge;phase=state/'phases/BC';summaries[bridge]=read_json(phase/'complete.json')
        records=sorted((phase/'cameras').glob('*.json'))
        wanted={r['unit_id'] for r in read_json(state/'frames.json') if r['role']!='unused' and not r.get('uncalibrated')}
        if {p.stem for p in records}!=wanted:raise RuntimeError('Missing or extra camera checkpoint: '+bridge)
        frozen=read_json(state/'inputs.json');signatures={frozen['signature'],*frozen.get('compatible_signatures',[])}
        for i,rec in enumerate(_verified_records(output,records,workers)):
            if rec['input_signature'] not in signatures:raise RuntimeError('Checkpoint belongs to another release')
            for variant in variants:
                for row in rec['tiles'][variant]:
                    for rel in row['files'].values():
                        artifact=str(output/rel)
                        if artifact in expected[variant]:raise RuntimeError('Duplicate Meta artifact identity')
                        expected[variant].add(artifact)
                    index[variant].append(dict(bridge=bridge,variant=variant,**{k:row[k] for k in ('tile_id','role','files','sha256','groups','foreground_pixels','polygons','vertices')},
                        ignored_pixels=row.get('ignored_pixels',0),ignored_polygons=row.get('ignored_polygons',0)))
                    counts[variant][rec['role']]+=1
            if i%100==0:progress('Verify B/C labels, masks and complete camera inventory',bridge=bridge,completed=i,total=len(records))
    audit={}
    for variant in variants:
        meta=output/'Meta'/VARIANTS[variant]
        actual={str(p) for role in ROLES for kind in ('images','labels','masks') for p in (meta/role/kind).iterdir() if p.is_file()}
        if actual!=expected[variant]:raise RuntimeError('Missing or orphan Meta artifacts: '+variant)
        rebuild_csv(output,config['jobs'],variant)
        csv_path=meta/'image_index.csv'
        with csv_path.open(newline='',encoding='utf-8-sig') as stream:csv_images=[str(meta/row['image']) for row in csv.DictReader(stream)]
        if len(csv_images)!=len(index[variant]) or set(csv_images)!={p for p in expected[variant] if Path(p).parent.name=='images'}:
            raise RuntimeError('CSV does not cover each exported image exactly once: '+variant)
        atomic_json(meta/'manifest.json',dict(status='complete',export_contract=CONTRACT,bridges=summaries,
            tiles=index[variant],counts=dict(counts[variant]),class_ids=[0,255] if variant=='C' else [0],mask_values=[0,1,255] if variant=='C' else [0,1],
            trainable_class_ids=[0],ignore_annotation_policy=IGNORE_POLICY if variant=='C' else None,
            vector_policy=VECTOR_POLICY,split_rgb_policy=SPLIT_POLICY,createdAt=time.time(),artifact_layout='meta-only.v1',
            image_index='image_index.csv',image_index_sha256=sha(csv_path)))
        audit[variant]=dict(tiles=len(index[variant]),counts=dict(counts[variant]),csv_rows=len(csv_images),image_index_sha256=sha(csv_path))
    folder=ROOT/config['audit_output'];folder.mkdir(parents=True,exist_ok=True)
    atomic_json(folder/'complete.json',dict(status='verified',datasets=audit,class_99_rows=0,
        masks_match_yolo_foreground=True,all_original_RGB_verified_during_commit=True,foreign_damage_margin=CLEAN_EXPORT_DEFAULT_FOREIGN_DAMAGE_MARGIN,
        C_is_B_subset=True,C_paper_limits=C_POLICY,artifact_layout='meta-only.v1',
        C_has_no_empty_positive_crops=True,C_physical_instance_ownership_verified=True,
        C_has_no_cross_class_overlap=True,C_has_no_redundant_contained_polygons=True))
    return {v:len(index[v]) for v in variants}


def run(config,args):
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    if 'C' in config['enabled_variants'] and config.get('ignore_annotation_policy')!=IGNORE_POLICY:raise RuntimeError('The C export uses a different ignore-mask policy. Regenerate it in a new output directory.')
    if APP!=(ROOT/config['pipeline_runtime']).resolve():raise RuntimeError('Wrong frozen dependency runtime')
    if pipeline_implementation()!=config['pipeline_implementation']:raise RuntimeError('Frozen dependency changed')
    for name,expected in config['export_implementation'].items():
        if sha(ROOT/name)!=expected:raise RuntimeError('Exporter implementation changed: '+name)
    import psutil
    lock=output/'controller.lock'
    if lock.exists():
        previous=read_json(lock)
        if psutil.pid_exists(previous['pid']) and abs(psutil.Process(previous['pid']).create_time()-previous['createdAt'])<CLEAN_EXPORT_RUN_ABS_PSUTIL_PROCESS_PREVIOUS_PID_CREATE_TIME_PREVIOUS_CREATEDAT_THRESHOLD:
            raise RuntimeError('Clean B/C controller already running')
    atomic_json(lock,dict(pid=os.getpid(),createdAt=psutil.Process().create_time()))
    def progress(stage,status='running',**kw):
        atomic_json(output/'progress.json',dict(stage=stage,status=status,pid=os.getpid(),updatedAt=time.time(),variant='BC',**kw))
        print(stage,kw,flush=True)
    try:
        variants=config['enabled_variants'];indexed={}
        for variant in variants:
            dataset_yaml(output/'Meta'/VARIANTS[variant]);indexed[variant]=rebuild_csv(output,config['jobs'],variant)
        for bridge in ([args.bridge] if args.bridge else config['jobs']):
            root=output/'_audit'/bridge;state=root;phase=state/'phases/BC'
            if (phase/'complete.json').exists():continue
            frozen=read_json(state/'inputs.json');job=Path(frozen['job'])
            if frozen['release']!=config or frozen['inputs']!=inputs_signature(job):raise RuntimeError('Frozen source/config changed')
            if read_json(state/'split-integrity.json')!={n:sha(state/n) for n in ('plan.json','frames.json')}:raise RuntimeError('Frozen split/camera inventory changed')
            phase.mkdir(parents=True,exist_ok=True)
            frames=[r for r in read_json(state/'frames.json') if r['role']!='unused' and not r.get('uncalibrated')]
            if args.camera:frames=[r for r in frames if r['camera_id'] in args.camera]
            if args.camera_limit:frames=frames[:args.camera_limit]
            counts={v:Counter() for v in variants};committed=0
            def accepted(uid,result):
                nonlocal committed
                rec=read_json(phase/'cameras'/(uid+'.json'))
                if rec['input_signature'] not in {frozen['signature'],*frozen.get('compatible_signatures',[])}:raise RuntimeError('Wrong camera commit')
                for variant in variants:
                    if (bridge,uid) not in indexed[variant]:
                        append_csv(output,rec,bridge,variant);indexed[variant].add((bridge,uid))
                    counts[variant][rec['role']]+=len(rec['tiles'][variant])
                committed+=1
            def event(info):
                progress('Export B/C: original-format polygons and 200px damage blackout',bridge=bridge,tiles={v:sum(counts[v].values()) for v in variants},**info)
            options=Options(workers=args.workers,maximum=args.max_workers,adaptive=args.adaptive,
                timeout=args.camera_timeout_seconds,stop_file=str(output/'STOP_REQUEST'))
            execute([(r['unit_id'],r) for r in frames],initialize,process,(str(job),str(root),frozen['signature']),options,accepted,event)
            summary=dict(status='partial' if args.camera or args.camera_limit else 'complete',bridge=bridge,variant='BC',
                cameras_completed=committed,cameras_total=len(frames),tiles={v:sum(counts[v].values()) for v in variants},split_tiles={v:dict(counts[v]) for v in variants},
                input_signature=frozen['signature'],export_contract=CONTRACT,completedAt=time.time())
            atomic_json(phase/('partial.json' if summary['status']=='partial' else 'complete.json'),summary)
            if summary['status']=='partial':progress('B/C limited export complete','partial',bridge=bridge,**dict(completed=committed,total=len(frames)));return
        if args.bridge:return
        totals=verify_release(output,config,progress,workers=args.workers)
        progress('B and C export and verification complete','complete',completed=sum(totals.values()),total=sum(totals.values()),tiles=totals)
    except ExportStopped:
        progress('B/C stopped after active camera commits','stopped')
    except Exception as e:
        progress(str(e),'failed',traceback=traceback.format_exc());raise
    finally:lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=ROOT/'manifests/final-datasets.json')
    parser.add_argument('--bridge');parser.add_argument('--camera',action='append');parser.add_argument('--camera-limit',type=int)
    parser.add_argument('--workers',type=int,default=CLEAN_EXPORT_PARAM_MAIN_WORKERS);parser.add_argument('--max-workers',type=int,default=CLEAN_EXPORT_PARAM_MAIN_MAX_WORKERS)
    parser.add_argument('--adaptive',action=argparse.BooleanOptionalAction,default=CLEAN_EXPORT_PARAM_MAIN_ADAPTIVE);parser.add_argument('--camera-timeout-seconds',type=float,default=CLEAN_EXPORT_PARAM_MAIN_CAMERA_TIMEOUT_SECONDS)
    args=parser.parse_args();run(read_json(args.config),args)


if __name__=='__main__':main()
