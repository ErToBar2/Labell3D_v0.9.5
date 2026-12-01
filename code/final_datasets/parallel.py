"""Persistent camera workers; publish each camera only after full validation."""
from pathlib import Path
from dataclasses import replace
import os
import shutil
import time

import cv2
import numpy as np

from . import VARIANTS
from .exporter import saved_project,export_camera,validate_unit,link
from .spatial import native_guard,original_tile_forbidden,exported_faces
from .local_photos import activate,local_path,IMAGE_POLICY,SPLIT_POLICY
from project import read_json,atomic_json
from stages.s07_export import PhotographDatasetConstructor,load_constructor_configuration
from stages.metrics_impl.native_surface_guard import FaceRenderer,load_bridge
from annotation_reprojection import dataset_constructor as dc

# Sampling and execution defaults.
PARALLEL_PARAM_INIT_VARIANT = 'A'


# Module parameters. Explicit configuration overrides take precedence.
PARALLEL_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD = 5
PARALLEL_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD_2 = 1024
PARALLEL_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD_3 = 3
PARALLEL_PROCESS_SELF_ROLES_FACES_THRESHOLD = 2



def safe_stage(state,camera):
    base=(Path(state)/'inflight').resolve();path=(base/camera).resolve()
    if path.parent!=base or path==base:raise ValueError('Unsafe camera staging path')
    return path


def publish_camera(stage,root,state,camera,record):
    """Artifacts precede the atomic camera checkpoint; interrupted commits retry.

    Staged files remain intact until commit finishes. Existing published files
    must match exactly, including hardlinked B/C RGB; conflicts fail closed.
    """
    for rows in record['tiles'].values():
        for row in rows:
            for rel in row['files'].values():
                destination=(root/rel).resolve()
                if not destination.is_relative_to(root.resolve()):raise ValueError('Unsafe export path')
                link(stage/'dataset'/rel,destination)
    guard_dir=stage/'guards'
    if guard_dir.exists():
        target=state/'guards';target.mkdir(parents=True,exist_ok=True)
        for source in guard_dir.iterdir():
            os.replace(source,target/source.name)
    atomic_json(state/'cameras'/(camera+'.json'),record)


class CameraWorker:
    def __init__(self,job,root,signature,empty_policy,variant=PARALLEL_PARAM_INIT_VARIANT):
        self.job=Path(job);self.root=Path(root);self.state=self.root/'_audit'
        self.variant=variant;self.phase=self.state/'phases'/variant
        self.signature=signature;self.empty_policy=empty_policy
        frozen=read_json(self.state/'inputs.json')
        if frozen['release'].get('export_contract')=='export-v1.1':
            from .frozen_quality import activate as freeze_quality
            freeze_quality(self.job,frozen['inputs'])
        self.export_contract=frozen['release'].get('export_contract')
        self.previous=None
        if self.export_contract in ('border-only-shared-grid-abc.v3','export-v1.1') and frozen['release'].get('reuse_geometry_from'):
            from . import ROOT
            previous=ROOT/frozen['release']['reuse_geometry_from']/self.root.name
            saved=read_json(previous/'_audit/inputs.json') if (previous/'_audit/inputs.json').is_file() else {}
            if saved.get('inputs')==frozen['inputs'] and saved.get('release',{}).get('export_contract') in (
                    'border-only-shared-grid-abc.v2','border-only-shared-grid-abc.v3','export-v1.1'):
                self.previous=previous
                self.previous_signature=saved['signature']
        cv2.setNumThreads(1)
        saved_project(self.job)
        activate(self.state)
        config=self.state/'export-config/B'
        self.constructor=PhotographDatasetConstructor(load_constructor_configuration(
            config_file=config/'dataset.yaml',paths_file=config/'dataset-paths.yaml'))
        self.bridge=self.constructor.configuration.bridges[0]
        base=self.constructor.configuration.variants['dataset']
        self.policies={'A':replace(base,name='A',target_nominations=0,projection_composition='source_only',quality_screening=False),
                      'B':base,'C':replace(base,name='C',quality_screening=True,projection_composition='visibility_filtered')}
        selection=self.phase/'selections.json' if (self.phase/'selections.json').exists() else self.state/'selections.json'
        self.constructor._selections=read_json(selection)
        self.human,self.regions=self.constructor._human_by_camera(self.bridge)
        if self.export_contract and self.export_contract!='export-v1.1':
            from .contract import include_uncalibrated_originals
            self.human,self.regions=include_uncalibrated_originals(self.job,self.human,self.regions)
        self.context=self.constructor._context(self.bridge)
        self.local_root=Path(read_json(self.state/'local-photos/manifest.json')['source']['image_root'])
        self.photo_inventory=read_json(self.state/'local-photos/inventory.json')
        for camera in self.context['cameras'].values():local_path(camera.image_path,self.local_root)
        self.plan=read_json(self.state/'plan.json')
        self.roles=np.load(self.plan['face_roles_path']) if self.plan.get('face_roles_path') else None
        self.renderer=None;self.renderer_name=None;self.cameras=None

    def close(self):
        if self.renderer:self.renderer.release();self.renderer=None

    def process(self,frame):
        cid=frame['camera_id'];uid=frame['unit_id'];metadata=self.phase/'cameras'/(uid+'.json')
        if metadata.exists():
            record=read_json(metadata)
            if record['input_signature']!=self.signature:raise RuntimeError('Camera checkpoint signature differs')
            validate_unit(self.root,record)
            if self.roles is not None:
                faces=np.load(self.phase/'guards'/(uid+'.faces.npz'))['faces']
                if not np.all(self.roles[faces]==(1 if frame['role']=='train' else PARALLEL_PROCESS_SELF_ROLES_FACES_THRESHOLD)):
                    raise RuntimeError('Committed native guard crossed a split')
            return dict(resumed=True,renderer=self.renderer_name)
        if shutil.disk_usage(self.root).free<PARALLEL_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD*PARALLEL_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD_2**PARALLEL_PROCESS_SHUTIL_DISK_USAGE_SELF_ROOT_FREE_THRESHOLD_3:raise RuntimeError('Less than 5 GB free')
        stage=safe_stage(self.phase,uid)
        if stage.exists():
            # Preserve failed-attempt evidence, never mix it with final artifacts.
            archive=self.phase/'failed-attempts'/f'{uid}-{time.time_ns()}'
            archive.parent.mkdir(parents=True,exist_ok=True);stage.replace(archive)
        stage.mkdir(parents=True)
        cached_record=None;cached_guard=None
        caches=[]
        for prior_variant in ('B','A'):
            if prior_variant<self.variant:
                caches.append((self.root,prior_variant,self.signature))
        if self.previous:
            caches.append((self.previous,self.variant,self.previous_signature))
        if self.roles is not None:
            for cache_root,cache_variant,cache_signature in caches:
                prior=cache_root/'_audit/phases'/cache_variant
                prior_record=prior/'cameras'/(uid+'.json')
                prior_guard=prior/'guards'/(uid+'.forbidden.png')
                cache_plan=cache_root/'_audit/plan.json'
                if not all(p.is_file() for p in (cache_plan,prior_record,prior_guard,
                        prior/'guards'/(uid+'.faces.json'),prior/'guards'/(uid+'.faces.npz'))):
                    continue
                old_plan=read_json(cache_plan)
                if old_plan.get('face_roles_sha256')!=self.plan.get('face_roles_sha256'):
                    continue
                candidate=read_json(prior_record)
                if candidate['input_signature']!=cache_signature:
                    raise RuntimeError('Historical guard checkpoint differs from frozen inputs')
                from PIL import Image
                with Image.open(prior_guard) as im:forbidden=np.asarray(im)>0
                if forbidden.shape!=tuple(candidate['native_shape']):
                    raise RuntimeError('Historical blackout dimensions differ from original image')
                if int(forbidden.sum())!=candidate['blacked_out_pixels']:
                    raise RuntimeError('Historical blackout mask differs from its checkpoint')
                cached_record=candidate;cached_guard=prior/'guards'
                facefile=stage/'guards'/(uid+'.faces.npz');facefile.parent.mkdir(parents=True)
                keep=~forbidden
                dc._atomic_png(facefile.with_suffix('.png'),keep.astype(np.uint8)*255)
                dc._atomic_png(facefile.with_name(uid+'.forbidden.png'),forbidden.astype(np.uint8)*255)
                from project import sha
                guard_info=read_json(cached_guard/(uid+'.faces.json'))
                guard_info.update(reused_guard_from=str(prior_guard),reused_guard_sha256=sha(prior_guard))
                atomic_json(facefile.with_suffix('.json'),guard_info)
                break
        if cached_record is None and self.cameras is None:
            if self.roles is not None:
                mesh,self.cameras,self.sources=load_bridge(self.job)
                self.renderer=FaceRenderer(mesh)
                self.renderer_name=self.renderer.ctx.info.get('GL_RENDERER','unknown')
                del mesh
            else:
                self.cameras=self.context['cameras'];self.sources={}
        camera=self.cameras.get(cid) if self.cameras is not None else None
        if cached_record is not None:
            pass
        elif self.renderer and camera is not None:
            ids=self.renderer.render_ids(camera)
            raw=read_json(self.job/'processing/runs/surface/checkpoints/candidate_store'/(cid+'.json'))['payload']
            keep,faces,guards=native_guard(ids,self.roles,self.plan,frame,self.sources.get(cid,[]),raw.get('candidates',[]))
            forbidden=original_tile_forbidden(ids,self.roles,frame['role'],guards)
            keep=~forbidden if self.export_contract else keep&~forbidden
            facefile=stage/'guards'/(uid+'.faces.npz');facefile.parent.mkdir(parents=True)
            dc._atomic_png(facefile.with_suffix('.png'),keep.astype(np.uint8)*255)
            dc._atomic_png(facefile.with_name(uid+'.forbidden.png'),forbidden.astype(np.uint8)*255)
            atomic_json(facefile.with_suffix('.json'),dict(camera_id=cid,role=frame['role'],
                opposite_footprint_guards=guards,allowed_pixels=int(keep.sum()),forbidden_pixels=int(forbidden.sum()),
                image_policy=IMAGE_POLICY,split_rgb_policy=SPLIT_POLICY))
        else:
            shape=(camera.height,camera.width) if camera is not None else (int(frame['image_height']),int(frame['image_width']))
            keep=np.ones(shape,bool);forbidden=np.zeros(shape,bool) if self.export_contract else None
            if self.roles is not None:
                facefile=stage/'guards'/(uid+'.faces.npz');facefile.parent.mkdir(parents=True,exist_ok=True)
                dc._atomic_png(facefile.with_suffix('.png'),keep.astype(np.uint8)*255)
                dc._atomic_png(facefile.with_name(uid+'.forbidden.png'),np.zeros(shape,np.uint8))
                atomic_json(facefile.with_suffix('.json'),dict(camera_id=cid,role=frame['role'],
                    opposite_footprint_guards=[],allowed_pixels=int(keep.sum()),forbidden_pixels=0,
                    uncalibrated_original=True,image_policy=IMAGE_POLICY,split_rgb_policy=SPLIT_POLICY))
                np.savez_compressed(facefile,faces=np.array([],dtype=np.uint32))
        payload=read_json(self.context['candidate_paths'][cid])['payload'] if cid in self.context['candidate_paths'] else {}
        if self.export_contract:
            from project import sha
            from group_quality import apply_source_reviews
            frame=dict(frame)
            frame['original_image_path']=frame.get('original_image_path') or self.photo_inventory[cid]['path']
            frame['payload_sha256']=sha(self.context['candidate_paths'][cid]) if cid in self.context['candidate_paths'] else None
            if frame.get('projection_payload_sha256')!=frame['payload_sha256']:
                raise RuntimeError('Captured projection masks changed since exhaustive frame inventory')
            payload=apply_source_reviews(payload,self.constructor.configuration.settings.get('source_quality_reviews',{}))
            if self.variant!='A':
                raw_path=self.job/'processing/runs/surface/checkpoints/candidate_store'/(cid+'.json')
                frame['raw_capture_sha256']=sha(raw_path)
                if frame.get('raw_projection_sha256')!=frame['raw_capture_sha256']:
                    raise RuntimeError('Depth-visible capture changed since frozen inventory')
                raw_capture=read_json(raw_path)['payload']
                if raw_capture['camera_id']!=cid:raise RuntimeError('Raw capture belongs to a different camera')
                payload=dict(payload,_export_raw_capture=raw_capture)
            if self.variant=='C':
                previous=read_json(self.state/'phases/B/cameras'/(uid+'.json'))
                if previous.get('payload_sha256')!=frame['payload_sha256']:
                    raise RuntimeError('C projection geometry differs from B')
                if previous.get('raw_capture_sha256')!=frame['raw_capture_sha256']:
                    raise RuntimeError('C raw visibility differs from B')
        baseline=read_json(self.state/'phases/B/cameras'/(uid+'.json'))['tiles']['B'] if self.variant=='C' else None
        rgb_sources={}
        if self.previous:
            prior_record=self.previous/'_audit/phases'/self.variant/'cameras'/(uid+'.json')
            if prior_record.exists():
                prior=read_json(prior_record)
                if prior['input_signature']!=self.previous_signature:
                    raise RuntimeError('Historical RGB checkpoint differs from frozen inputs')
                for row in prior['tiles'][self.variant]:
                    if (self.previous/row['files']['images']).is_file():
                        rgb_sources[row['tile_id']]={'path':str(self.previous/row['files']['images']),'sha256':row['sha256']['images']}
        for previous in ('A','B'):
            if previous>=self.variant:continue
            previous_record=self.state/'phases'/previous/'cameras'/(uid+'.json')
            if previous_record.exists():
                for row in read_json(previous_record)['tiles'][previous]:
                    rgb_sources[row['tile_id']]={'path':str(self.root/row['files']['images']),'sha256':row['sha256']['images']}
        record=export_camera(self.constructor,self.bridge,self.policies,self.human,self.regions,frame,self.plan,keep,
            stage/'dataset',stage/'camera.json',self.signature,self.empty_policy,payload,forbidden,self.variant,baseline,rgb_sources,
            export_contract=self.export_contract,release_root=self.root)
        if cached_record is not None:
            old_crops={(r['x'],r['y']) for r in cached_record['tiles'][cached_record['variant']]}
            new_crops={(r['x'],r['y']) for r in record['tiles'][self.variant]}
            if not new_crops:
                np.savez_compressed(facefile,faces=np.array([],dtype=np.uint32))
            elif old_crops==new_crops:
                cached_faces=np.load(cached_guard/(uid+'.faces.npz'))['faces']
                wanted=1 if frame['role']=='train' else 2
                if not np.all(self.roles[cached_faces]==wanted):
                    raise RuntimeError('Historical visible faces crossed a split')
                np.savez_compressed(facefile,faces=cached_faces)
            elif frame.get('uncalibrated'):
                np.savez_compressed(facefile,faces=np.array([],dtype=np.uint32))
            else:
                if self.cameras is None:
                    mesh,self.cameras,self.sources=load_bridge(self.job)
                    self.renderer=FaceRenderer(mesh)
                    self.renderer_name=self.renderer.ctx.info.get('GL_RENDERER','unknown');del mesh
                ids=self.renderer.render_ids(self.cameras[cid])
                faces=exported_faces(ids,self.roles,frame['role'],record,forbidden);del ids
                np.savez_compressed(facefile,faces=faces.astype(np.uint32))
        elif self.renderer and camera is not None:
            faces=exported_faces(ids,self.roles,frame['role'],record,forbidden);del ids
            np.savez_compressed(facefile,faces=faces.astype(np.uint32))
        publish_camera(stage,self.root,self.phase,uid,record)
        # safe_stage checks the resolved path is exactly one camera below inflight.
        shutil.rmtree(safe_stage(self.phase,uid))
        return dict(resumed=False,renderer=self.renderer_name)


def initialize(*arguments):return CameraWorker(*arguments)


def process(worker,frame):return worker.process(frame)
