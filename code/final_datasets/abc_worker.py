"""Camera transactions for original-only A, unscreened B and instance-owned C."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import hashlib,os,shutil,time
import cv2
import numpy as np
from PIL import Image
from . import VARIANTS
from .clean_export import CleanWorker,file_identity,write_lossless_rgb
from .clean_labels import contours,rasterize,POLICY as VECTOR_POLICY
from .c_ignore import annotations,split_rows,POLICY as IGNORE_POLICY
from .c_quality_support import support as c_support,POLICY as C_POLICY
from .contract import Observation,union,fragment
from .crop_support import usable_support
from .hole_cleanup import fill_small_holes
from .damage_split import foreign_guard,POLICY as SPLIT_POLICY
from .instance_semantics import Instance,SemanticConflict,remove_contained
from .abc_validation import validate_camera
from .exporter import link
from .projection_inputs import inputs_signature
from .exporter import safe_stage
from project import read_json,atomic_json,sha
from annotation_reprojection.dataset_constructor import fixed_grid_origins,_atomic_png,_atomic_text

# Module parameters. Explicit configuration overrides take precedence.
ABC_WORKER_PROCESS_SHUTIL_DISK_USAGE_SELF_OUTPUT_FREE_THRESHOLD = 30
ABC_WORKER_PROCESS_SHUTIL_DISK_USAGE_SELF_OUTPUT_FREE_THRESHOLD_2 = 1024
ABC_WORKER_PROCESS_SHUTIL_DISK_USAGE_SELF_OUTPUT_FREE_THRESHOLD_3 = 3
ABC_WORKER_DEFAULT_WIDTH = 1216
ABC_WORKER_DEFAULT_PASSED = False
ABC_WORKER_PROCESS_PIECE_RAW_GOOD_SUM_MAX_1_PIECE_SUM_THRESHOLD = 0.9


CONTRACT='clean-abc-export.v1'


def enabled_variants(release,role):
    return [v for v in release['enabled_variants'] if not
            (role=='valid' and v in release.get('suppress_validation',[]))]


class ABCWorker(CleanWorker):
    def include_tile(self,variant,tile,rows,semantic):
        if self.release.get('ignore_manual_review_status',False):return True
        status=self.release.get('review_status','all')
        if status=='all':return True
        from review_decisions import effective
        snapshot=self.release.get('review_snapshot',{})
        return any(effective(snapshot.get('reviews',{}),snapshot.get('processingJob',self.job.name),gid,tile['camera_id'])==status for gid in tile.get('groups',[]))

    def split_guard(self,observations,frame,shape):
        return foreign_guard(observations,self.plan,frame['role'],shape)

    def __init__(self,job,state,signature):
        super().__init__(job,state,signature)
        self.phase=self.state/'phases/ABC'
        self.release=read_json(self.state/'inputs.json')['release']
        if self.release.get('ignore_manual_review_status',False):self.source_reviews={}
        self.source_output=Path(self.release['reuse_from']) if self.release.get('reuse_from') else None
        self.source_state=self.source_output/'_audit'/self.root.name if self.source_output else None
        self.source_plan=None
        if self.source_state and (self.source_state/'inputs.json').exists():
            frozen=read_json(self.source_state/'inputs.json')
            if frozen['inputs']==inputs_signature(self.job):self.source_plan=read_json(self.source_state/'plan.json')

    def quality(self,frame):
        path=self.quality_folder/(frame['camera_id']+'.json') if self.quality_folder else None
        if path is not None and not path.exists():
            if frame.get('projection_payload_sha256') is not None:raise RuntimeError('Frozen quality capture disappeared')
            return {},None
        return super().quality(frame)

    def authored_observations(self,cid,shape):
        parts=defaultdict(list);path=self.job/'inputs/labels'/(cid+'.txt')
        if not path.exists():return []
        for raw in path.read_bytes().splitlines(keepends=True):
            fields=raw.decode('utf-8-sig').strip().split()
            if not fields or fields[0]!='0':continue
            rid=self.sources[cid,hashlib.sha256(raw).hexdigest()];gid=self.aliases[rid]
            points=np.rint(np.asarray(list(map(float,fields[1:]))).reshape(-1,2)*[shape[1],shape[0]]).astype(np.int32)
            low=np.maximum(0,points.min(0));high=np.minimum([shape[1]-1,shape[0]-1],points.max(0))
            if (high<low).any():raise RuntimeError('Authored polygon outside photograph')
            values=np.zeros((high[1]-low[1]+1,high[0]-low[0]+1),np.uint8)
            cv2.fillPoly(values,[points-low],1)
            parts[gid].append((int(low[0]),int(low[1]),values.astype(bool)))
        return [Observation(gid,gid,'human',*union(values),sensor_shape=shape) for gid,values in sorted(parts.items())]

    def reusable(self,frame):
        if self.release.get('full_test_grid',False):return None
        if self.release.get('tiling',{}).get('mode')=='custom':return None
        if not self.source_plan:return None
        phase='ABC' if (self.source_state/'phases/ABC').exists() else 'BC'
        path=self.source_state/'phases'/phase/'cameras'/(frame['unit_id']+'.json')
        if not path.exists():return None
        old=read_json(path)
        if old.get('include_ignore_only_test',False) != self.release.get('include_ignore_only_test',False): return None
        if any(row.get('ignore_only') for row in old.get('tiles',{}).get('C',[])): return None
        if old.get('vector_policy')!=VECTOR_POLICY or old.get('split_rgb_policy')!=SPLIT_POLICY:return None
        if old['tiles'].get('C') and old.get('ignore_annotation_policy')!=IGNORE_POLICY:return None
        known={g['group'] for g in old.get('geometry_decisions',[])}
        known.update(old.get('quality_decisions',{}));known.update(old.get('guard',{}).get('foreign_groups',[]))
        known.update(self.aliases[rid] for (cid,_),rid in self.sources.items() if cid==frame['camera_id'])
        if any(gid not in self.source_plan['groups'] or self.source_plan['groups'][gid]['role']!=self.plan['groups'][gid]['role'] for gid in known):return None
        if old['image_sha256']!=frame['image_sha256'] or old['raw_capture_sha256']!=frame['raw_projection_sha256']:
            raise RuntimeError('Reusable camera provenance changed')
        old['_phase']=str(self.source_state/'phases'/phase)
        return old

    def process(self,frame):
        uid=frame['unit_id'];cid=frame['camera_id'];saved=self.phase/'cameras'/(uid+'.json')
        if saved.exists():
            rec=read_json(saved)
            if rec['input_signature']!=self.signature:raise RuntimeError('Camera belongs to a different split release')
            validate_camera(self.output,rec,plan=self.plan)
            return dict(resumed=True,tiles={v:len(rows) for v,rows in rec['tiles'].items()})
        if shutil.disk_usage(self.output).free<ABC_WORKER_PROCESS_SHUTIL_DISK_USAGE_SELF_OUTPUT_FREE_THRESHOLD*ABC_WORKER_PROCESS_SHUTIL_DISK_USAGE_SELF_OUTPUT_FREE_THRESHOLD_2**ABC_WORKER_PROCESS_SHUTIL_DISK_USAGE_SELF_OUTPUT_FREE_THRESHOLD_3:raise RuntimeError('Less than 30 GiB available for export')
        stage=safe_stage(self.phase,uid)
        if stage.exists():
            archive=self.phase/'failed-attempts'/f'{uid}-{time.time_ns()}'
            if not stage.resolve().is_relative_to(self.output.resolve()) or not archive.resolve().is_relative_to(self.output.resolve()):
                raise RuntimeError('Unsafe camera retry path')
            archive.parent.mkdir(parents=True,exist_ok=True);stage.replace(archive)
        stage.mkdir(parents=True)
        root=stage/'dataset';shape=(int(frame['height']),int(frame['width']))
        active=enabled_variants(self.release,frame['role'])
        full_test_grid=self.release.get('full_test_grid',False)
        test_tile_content=self.release.get('test_tile_content','all')
        if full_test_grid and (frame['role']!='test' or active!=['C'] or self.plan.get('whole_bridge_role')!='test'):
            raise RuntimeError('Full grid export requires a whole-bridge C-only test set')
        allow_ignore_only = (self.release.get('include_ignore_only_test',False) or full_test_grid) and frame['role']=='test'
        old=self.reusable(frame)
        manual=self.authored_observations(cid,shape) if 'A' in active else []
        if old:
            guardpath=Path(old['_phase'])/'guards'/(uid+'.forbidden.png')
            if sha(guardpath)!=old['guard_sha256']:raise RuntimeError('Reusable blackout changed')
            with Image.open(guardpath) as im:forbidden=np.asarray(im)>0
            observations=[];raw_sha=old['raw_capture_sha256'];geometry=old.get('geometry_decisions',[])
            quality=old['quality_decisions'];quality_sha=old.get('quality_capture_sha256');guard=old['guard']
        else:
            observations,shape,raw_sha,geometry=self.observations(frame)
            quality,quality_sha=self.quality(frame)
            forbidden,guard=self.split_guard(observations,frame,shape)
        rec=dict(export_contract=CONTRACT,unit_id=uid,camera_id=cid,role=frame['role'],input_signature=self.signature,
            native_shape=list(shape),image_sha256=frame['image_sha256'],source_image=str(self.photos[cid]['path']),
            raw_capture_sha256=raw_sha,quality_capture_sha256=quality_sha,quality_decisions=quality,
            geometry_decisions=geometry,vector_policy=VECTOR_POLICY,split_rgb_policy=SPLIT_POLICY,
            ignore_annotation_policy=IGNORE_POLICY,c_crop_quality_policy=C_POLICY,guard=guard,
            tiles={v:[] for v in self.variants},omissions=[],reused_projection_and_rgb=bool(old),
            include_ignore_only_test=self.release.get('include_ignore_only_test',False),
            full_test_grid=full_test_grid,tiling=self.release.get('tiling'),
            test_tile_content=test_tile_content,excluded_background_tiles=[],
            ignore_manual_review_status=self.release.get('ignore_manual_review_status',False))
        images={};unavailable_quality=set(old.get('quality_unavailable_groups',[])) if old else set()
        def write(variant,tile,rows,semantic,counts=None,reuse_image=None,reuse_mask=None):
            if full_test_grid and test_tile_content=='annotated' and not semantic.any():
                if rows:raise RuntimeError('Background test tile still contains annotations')
                rec['excluded_background_tiles'].append(dict(
                    x=tile['x'],y=tile['y'],width=tile['width'],height=tile['height'],
                    foreground_pixels=0,ignored_pixels=0,reason='no_class_0_or_255'))
                return
            positives=split_rows(rows)[0]
            if not positives or not (semantic==1).any():
                if not (variant=='C' and full_test_grid) and not (variant=='C' and allow_ignore_only and (semantic==255).any()
                        and (counts or {}).get('known_ignored_damage_pixels',0)>0):return
            if not self.include_tile(variant,tile,rows,semantic):return
            tile_id=tile['tile_id'];xy=tile['x'],tile['y']
            paths={kind:root/'Meta'/VARIANTS[variant]/frame['role']/kind/(tile_id+('.txt' if kind=='labels' else '.png')) for kind in ('images','labels','masks')}
            if xy in images:link(images[xy],paths['images'])
            elif reuse_image:link(reuse_image,paths['images']);images[xy]=paths['images']
            else:
                x,y=xy;rgb=self.native_rgb(frame,shape)[y:y+tile['height'],x:x+tile['width']].copy()
                rgb[forbidden[y:y+tile['height'],x:x+tile['width']]]=0
                write_lossless_rgb(paths['images'],rgb)
                with Image.open(paths['images']) as im:
                    if not np.array_equal(np.asarray(im),rgb):raise RuntimeError('Lossless native RGB changed')
                images[xy]=paths['images']
            if reuse_mask:link(reuse_mask,paths['masks'])
            else:_atomic_png(paths['masks'],semantic)
            _atomic_text(paths['labels'],''.join(row+'\n' for row in rows))
            row=dict(tile,foreground_pixels=int((semantic==1).sum()),polygons=len(positives),
                vertices=sum((len(line.split())-1)//2 for line in positives),
                ignored_pixels=int((semantic==255).sum()),ignored_polygons=len(split_rows(rows)[255]),
                files={k:p.relative_to(root).as_posix() for k,p in paths.items()},sha256={k:sha(p) for k,p in paths.items()})
            row.update(counts or {});rec['tiles'][variant].append(row)
        if old:
            old_b={r['tile_id']:r for r in old['tiles'].get('B',[])}
            for variant in ('B','C'):
                if variant not in active:continue
                for row in old['tiles'].get(variant,[]):
                    paths={k:self.source_output/p for k,p in row['files'].items()}
                    if any(sha(path)!=row['sha256'][kind] for kind,path in paths.items()):raise RuntimeError('Reusable artifact changed')
                    lines,_=remove_contained(paths['labels'].read_text().splitlines(),(row['height'],row['width']))
                    with Image.open(paths['masks']) as im:semantic=np.asarray(im)
                    tile={k:deepcopy(v) for k,v in row.items() if k not in ('files','sha256','file_identity','polygons','vertices','foreground_pixels','ignored_pixels','ignored_polygons')}
                    if variant=='C':
                        base=old_b.get(row['tile_id'])
                        if base:tile['baseline_foreground_rows']=(self.source_output/base['files']['labels']).read_text().splitlines()
                        elif 'baseline_foreground_rows' not in tile:raise RuntimeError('Missing reusable B support')
                    write(variant,tile,lines,semantic,reuse_image=paths['images'],reuse_mask=paths['masks'])
        own=[o for o in observations if self.plan['groups'][o.group]['role']==frame['role']]
        good=[o for o in own if o.geometry_passed]
        authored={o.group for o in manual} or {self.aliases[rid] for (camera,_),rid in self.sources.items() if camera==cid}
        from .tiling import normalize,origins
        tiling=normalize(self.release.get('tiling'));tw,th=tiling['width'],tiling['height']
        for x,y in origins(shape,tiling):
            border=forbidden[y:y+th,x:x+tw];tile_id=self.root.name+'__'+uid+f'__x{x:04d}_y{y:04d}'
            base=dict(tile_id=tile_id,x=x,y=y,width=tw,height=th,role=frame['role'],camera_id=cid)
            if not old and any(v in active for v in ('B','C')):
                b_groups=defaultdict(list);c_groups=defaultdict(list);decisions=[]
                manual_background=np.zeros(border.shape,bool)
                for item in good:
                    part=fragment(item,x,y,(th,tw))
                    if part is None:continue
                    part&=~border
                    protected=border
                    if item.source_kind=='manual_review':
                        # An explicitly erased hole in a human correction is an
                        # instruction, not projection noise to normalize away.
                        closed,_=fill_small_holes(part,maximum_pixels=part.size)
                        authored_voids=closed&~part
                        manual_background|=authored_voids
                        protected=border|authored_voids
                    part,hole_cleanup=fill_small_holes(part,protected)
                    usable,components=usable_support(part,variant='B',origin=(x,y),sensor_shape=shape,reference=(item.x,item.y,item.values))
                    if not usable.any():continue
                    lines,represented,evidence=contours(usable,protected)
                    b_groups[item.group].extend(lines);decisions.append(dict(group=item.group,components=components,
                        vectorization=evidence,tiny_hole_cleanup=hole_cleanup))
                    if 'C' in active and item.group not in quality:unavailable_quality.add(item.group)
                    if 'C' in active and quality.get(item.group,{}).get('passed',ABC_WORKER_DEFAULT_PASSED):
                        raw_good,_=c_support(usable);written_good,_=c_support(represented)
                        for line in lines:
                            piece=rasterize([line],border.shape)
                            if not (piece&~written_good).any() and (piece&raw_good).sum()/max(1,piece.sum())>=ABC_WORKER_PROCESS_PIECE_RAW_GOOD_SUM_MAX_1_PIECE_SUM_THRESHOLD:c_groups[item.group].append(line)
                b_rows,_=remove_contained(list(dict.fromkeys(r for lines in b_groups.values() for r in lines)),border.shape)
                b_mask=rasterize(b_rows,border.shape)
                if 'B' in active and b_rows:write('B',dict(base,groups=sorted(b_groups),decisions=decisions),b_rows,b_mask.astype(np.uint8))
                positive=list(dict.fromkeys(r for lines in c_groups.values() for r in lines))
                if 'C' in active and (positive or allow_ignore_only):
                    known=defaultdict(lambda:np.zeros(border.shape,bool))
                    for item in own:
                        part=fragment(item,x,y,border.shape)
                        if part is not None:known[item.group]|=part
                    owners=[Instance(gid,known[gid],rasterize(b_groups.get(gid,[]),border.shape),rasterize(c_groups.get(gid,[]),border.shape),gid in authored)
                            for gid in sorted(set(known)|set(b_groups))]
                    try:
                        lines,semantic,counts=annotations(positive,owners,self.relations,border,b_mask,b_groups,
                            protected_background=manual_background, allow_ignore_only=allow_ignore_only,allow_empty=full_test_grid)
                        write('C',dict(base,groups=sorted(gid for gid,rows in c_groups.items() if rows),
                            baseline_foreground_rows=b_rows),lines,semantic,counts)
                    except SemanticConflict as error:
                        if full_test_grid:raise RuntimeError('Full test grid cannot omit an ambiguous tile: '+tile_id+': '+str(error)) from error
                        rec['omissions'].append(dict(tile_id=tile_id,variant='C',reason=str(error),review_required=True))
            if 'A' in active and manual:
                lines=[];groups=set()
                for item in manual:
                    if self.plan['groups'][item.group]['role']!=frame['role']:continue
                    part=fragment(item,x,y,border.shape)
                    if part is None:continue
                    part&=~border;part,_=fill_small_holes(part,border);usable,_=usable_support(part,variant='A')
                    if not usable.any():continue
                    values,represented,_=contours(usable,border,variant='A')
                    written_good,_=usable_support(represented,variant='A')
                    kept=[r for r in values if not (rasterize([r],border.shape)&~written_good).any()]
                    if kept:lines.extend(kept);groups.add(item.group)
                lines,_=remove_contained(list(dict.fromkeys(lines)),border.shape)
                if lines:write('A',dict(base,groups=sorted(groups)),lines,rasterize(lines,border.shape).astype(np.uint8))
        rec['quality_unavailable_groups']=sorted(unavailable_quality)
        validate_camera(root,rec,hash_images=True,plan=self.plan)
        for rows in rec['tiles'].values():
            for row in rows:
                for relative in row['files'].values():
                    target=self.output/relative;target.parent.mkdir(parents=True,exist_ok=True)
                    os.replace(root/relative,target)
                row['file_identity']={k:file_identity(self.output/p) for k,p in row['files'].items()}
        target_guard=self.phase/'guards'/(uid+'.forbidden.png')
        if old:link(guardpath,target_guard)
        else:_atomic_png(target_guard,forbidden.astype(np.uint8))
        rec['guard_sha256']=sha(target_guard);atomic_json(saved,rec)
        checked=safe_stage(self.phase,uid)
        if not checked.resolve().is_relative_to(self.output.resolve()):raise RuntimeError('Unsafe staging cleanup')
        shutil.rmtree(checked)
        return dict(resumed=False,reused=bool(old),tiles={v:len(rows) for v,rows in rec['tiles'].items()})


def initialize(*args):return ABCWorker(*args)
def process(worker,frame):return worker.process(frame)
