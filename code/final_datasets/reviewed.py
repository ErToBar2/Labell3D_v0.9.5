"""D is an explicitly reviewed child of a frozen C release, with stable IDs/splits."""
from collections import Counter
from pathlib import Path
import copy,csv,hashlib,json,shutil,time,uuid
import numpy as np
from PIL import Image
import yaml
from .abc_worker import ABCWorker
from .abc_validation import validate_camera
from .contract import Observation
from .clean_export import CSV_FIELDS,file_identity
from .clean_labels import rasterize
from .c_ignore import split_rows,rasterize_ignored
from .instance_semantics import validate as validate_semantics
from .projection_inputs import inputs_signature
from project import read_json,atomic_json,sha
from review_decisions import effective
from review_revision import document as geometry_document
from view_review import document as view_document
from annotation_reprojection.rle import decode_binary_mask_roi

# Module parameters. Explicit configuration overrides take precedence.
REVIEWED_CHECK_GEOMETRY_OWNERSHIP_FACES_FACE_INTERSECTION_FP_FOOTPRINT_RID_FACE_AREA_THRESHOLD = 1e-12



def freeze_documents(job,review):
    review=copy.deepcopy(review);paths=[]
    for revision in review['geometry']['groups'].values():paths.extend((Path(job)/'review-revisions'/revision).rglob('*.json'))
    for revision in review['views']['views'].values():paths.append(Path(job)/'review-view-revisions'/revision/'revision.json')
    review['documents']={p.relative_to(job).as_posix():sha(p) for p in sorted(set(paths))}
    return review


def verify_documents(job,review):
    for relative,expected in review.get('documents',{}).items():
        path=(Path(job)/relative).resolve()
        if not path.is_relative_to(Path(job).resolve()) or sha(path)!=expected:raise ValueError('An immutable review correction changed during export.')


def preview(release,review,row):
    """Render a draft using the export worker; provisional passes never persist."""
    review=freeze_documents(release.job,review);run=release.job.name;cid=row['camera_id']
    for group in row['groups']:
        if effective(review['reviews'],run,group,cid)=='unreviewed':review['reviews'][run+'/'+cid+'/labels/'+group]='accepted'
    signature=hashlib.sha256(json.dumps(dict(review=review,tile=row['tile_id'],implementation=sha(Path(__file__))),sort_keys=True).encode()).hexdigest()
    output=release.job/'review-display/released-D-previews'/signature
    source_state=release.output/'_audit'/release.bridge;state=output/'_audit'/release.bridge
    frozen=read_json(source_state/'inputs.json')
    if not (state/'inputs.json').exists():
        for name in ('plan.json','frames.json','local-photos/inventory.json'):
            target=state/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source_state/name,target)
        config={**release.config,'output':str(output),'enabled_variants':['C']};config.pop('reuse_from',None);config.pop('supersedes',None)
        atomic_json(state/'inputs.json',{**frozen,'release':config,'signature':signature})
    worker=ReviewedWorker(release.job,state,signature,release.output,review,{row['tile_id']:row})
    try:
        verify_documents(release.job,review)
        frame=next(f for f in read_json(state/'frames.json') if f['unit_id']==row['camera_unit_id'])
        worker.process(frame)
        record=read_json(worker.phase/'cameras'/(frame['unit_id']+'.json'))
        tile=next((r for r in record['tiles']['C'] if r['tile_id']==row['tile_id']),None)
        if tile is None:return dict(previewOmitted=True,labelRows=[],vectors={'ignore':[]},preview=True)
        return dict(previewOmitted=False,paths={k:str(output/p) for k,p in tile['files'].items()},preview=True)
    finally:worker.close()


class ReviewedWorker(ABCWorker):
    def __init__(self,job,state,signature,source,review,allowed):
        super().__init__(job,state,signature)
        self.review=review;self.source=Path(source);self.allowed=allowed;self.run=Path(job).name
        self.source_output=None;self.source_plan=None
        self.check_geometry_ownership()

    def check_geometry_ownership(self):
        from surfaces import footprint_context
        from review_revision import faces_from_document
        if not self.review['geometry']['groups']:return
        fp=footprint_context(self.job)
        for gid in self.review['geometry']['groups']:
            if gid not in self.plan['groups']:raise ValueError('Group identities changed since C. Export a new C release before D.')
            faces=faces_from_document(geometry_document(self.job,gid,self.review['geometry']))
            role=self.plan['groups'][gid]['role']
            for other,group in self.plan['groups'].items():
                if group['role']==role:continue
                for rid in group['members']:
                    for face in set(faces).intersection(fp.records[rid].get('accepted_face_ids',[])):
                        if faces[face].intersection(fp.footprint(rid,face)).area>REVIEWED_CHECK_GEOMETRY_OWNERSHIP_FACES_FACE_INTERSECTION_FP_FOOTPRINT_RID_FACE_AREA_THRESHOLD:
                            raise ValueError('A corrected 3D group overlaps another split. Resolve ownership in a new C release before D.')

    def include_tile(self,variant,tile,rows,semantic):
        source=self.allowed.get(tile['tile_id'])
        return source is not None and all(effective(self.review['reviews'],self.run,g,tile['camera_id'])=='accepted' for g in tile['groups'])

    def quality(self,frame):
        baseline,fingerprint=super().quality(frame)
        for gid in self.plan['groups']:
            decision=effective(self.review['reviews'],self.run,gid,frame['camera_id'])
            baseline[gid]=dict(passed=decision=='accepted',reasons=['manual_'+decision])
        return baseline,fingerprint

    def observations(self,frame):
        rows,shape,fingerprint,verdicts=super().observations(frame);cid=frame['camera_id']
        changed=set(self.review['geometry']['groups'])
        changed.update(k.split('/',1)[1] for k in self.review['views']['views'] if k.startswith(cid+'/'))
        for gid in changed:
            if gid not in self.plan['groups']:raise ValueError('A corrected group is absent from the C split plan.')
            rows=[r for r in rows if r.group!=gid]
            view=view_document(self.job,cid,gid,self.review['views']);mask=view.get('mask_rle') if view else None
            if view is None:
                revision=self.review['geometry']['groups'].get(gid)
                path=self.job/'review-revisions'/revision/'cameras'/(cid+'.json') if revision else None
                if path and path.exists():mask=read_json(path)['mask_rle']
            if mask:
                values,full,(x,y)=decode_binary_mask_roi(mask)
                if tuple(full)!=shape:raise ValueError('Correction dimensions differ from C.')
                rows.append(Observation(gid,gid,'manual_review',x,y,values,sensor_shape=shape,geometry_passed=True))
        return rows,shape,fingerprint,verdicts

    def split_guard(self,observations,frame,shape):
        forbidden,evidence=super().split_guard(observations,frame,shape)
        path=self.source/'_audit'/self.root.name/'phases/ABC/guards'/(frame['unit_id']+'.forbidden.png')
        record=read_json(path.parent.parent/'cameras'/(frame['unit_id']+'.json'))
        if sha(path)!=record['guard_sha256']:raise ValueError('C split blackout integrity failed.')
        with Image.open(path) as image:original=np.asarray(image)>0
        if original.shape!=shape:raise ValueError('C split blackout dimensions changed.')
        return forbidden|original,dict(evidence,preserves_C_blackout=True)


def export(release,review,output,progress):
    """Run in a background thread with an immutable decision/geometry snapshot."""
    review=freeze_documents(release.job,review)
    output=Path(output).resolve()
    if output.exists():raise ValueError('Choose a new D output directory.')
    output.mkdir(parents=True)
    def report(stage,**extra):
        record=dict(status='running',stage=stage,output=str(output),updatedAt=time.time(),**extra)
        atomic_json(output/'progress.json',record);progress(record)
    try:
        if sha(release.root/'manifest.json')!=release.manifest_sha:raise ValueError('Source C manifest changed.')
        allowed={r['tile_id']:r for r in release.rows if not release.reasons(r,review['reviews'],review.get('pending'))}
        if not allowed:raise ValueError('Accept a whole image, its labels, and at least one C tile before exporting D.')
        source_state=release.output/'_audit'/release.bridge;state=output/'_audit'/release.bridge
        frozen=read_json(source_state/'inputs.json');before=inputs_signature(release.job)
        if before!=frozen['inputs']:raise ValueError('Saved projections changed since C. Build a new C release first.')
        for name in ('plan.json','frames.json','local-photos/inventory.json'):
            target=state/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source_state/name,target)
        config={**release.config,'output':str(output),'enabled_variants':['C']}
        config.pop('reuse_from',None);config.pop('supersedes',None)
        signature=hashlib.sha256(json.dumps(review,sort_keys=True).encode()).hexdigest()
        atomic_json(output/'review-snapshot.json',review)
        documents=output/'_audit/review-documents';documents.mkdir(parents=True,exist_ok=True)
        for relative,expected_hash in review['documents'].items():
            target=documents/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(release.job/relative,target)
            if sha(target)!=expected_hash:raise ValueError('A correction changed while copying the D review evidence.')
        atomic_json(state/'inputs.json',{**frozen,'release':config,'signature':signature})
        worker=ReviewedWorker(release.job,state,signature,release.output,review,allowed)
        cameras={r['camera_unit_id'] for r in allowed.values()}
        frames=[f for f in read_json(state/'frames.json') if f['unit_id'] in cameras]
        records=[]
        for i,frame in enumerate(frames):
            report('Export reviewed C tiles to D',completed=i,total=len(frames),camera=frame['camera_id'])
            worker.process(frame)
            record=read_json(worker.phase/'cameras'/(frame['unit_id']+'.json'))
            validate_camera(output,record,hash_images=True,plan=worker.plan);records.append(record)
        worker.close()
        if inputs_signature(release.job)!=before or sha(release.root/'manifest.json')!=release.manifest_sha:
            raise ValueError('C inputs changed during D export. This output is incomplete.')
        verify_documents(release.job,review)
        index=[];tiles=[];counts=Counter();expected=set()
        for record in records:
            for row in record['tiles']['C']:
                source=allowed[row['tile_id']];numeric=source['numeric_id'];files={}
                for kind,relative in row['files'].items():
                    original=output/relative;target=output/'Meta/D_Reviewed'/record['role']/kind/(numeric+original.suffix)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if target.exists():raise ValueError('Duplicate D numeric ID in one split.')
                    original.replace(target);files[kind]=target.relative_to(output).as_posix();expected.add(files[kind])
                row.update(files=files,numeric_id=numeric,file_identity={k:file_identity(output/p) for k,p in files.items()})
                lines=(output/files['labels']).read_text().splitlines();validate_semantics(lines,(row['height'],row['width']))
                with Image.open(output/files['masks']) as image:mask=np.asarray(image)
                classes=split_rows(lines)
                if not np.array_equal(mask==1,rasterize(classes[0],mask.shape)) or not np.array_equal(mask==255,rasterize_ignored(classes[255],mask.shape)):
                    raise ValueError('D labels and semantic masks disagree.')
                if any(worker.plan['groups'][g]['role']!=record['role'] for g in row['groups']):raise ValueError('D group crossed splits.')
                tiles.append(dict(bridge=release.bridge,variant='D',**row));counts[record['role']]+=1
                value={k:source.get(k,'') for k in CSV_FIELDS+['numeric_id']}
                value.update(image=files['images'].removeprefix('Meta/D_Reviewed/'),label=files['labels'].removeprefix('Meta/D_Reviewed/'),
                    mask=files['masks'].removeprefix('Meta/D_Reviewed/'),dataset='D',damage_groups=json.dumps(row['groups']),
                    foreground_pixels=row['foreground_pixels'],polygon_count=row['polygons'],vertex_count=row['vertices'],
                    ignored_pixels=row['ignored_pixels'],ignored_polygon_count=row['ignored_polygons'],image_sha256=row['sha256']['images'])
                index.append(value)
            atomic_json(state/'phases/D/cameras'/(record['unit_id']+'.json'),{**record,'tiles':{'D':record['tiles']['C']}})
            atomic_json(state/'phases/ABC/cameras'/(record['unit_id']+'.json'),record)
        if not tiles:raise ValueError('The accepted subset has no positive tiles after label rejection and crop quality checks.')
        root=output/'Meta/D_Reviewed'
        actual={p.relative_to(output).as_posix() for role in ('train','valid','test') for kind in ('images','labels','masks') for p in (root/role/kind).glob('*') if p.is_file()}
        if actual!=expected:raise ValueError('D artifact inventory mismatch.')
        with (root/'image_index.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=CSV_FIELDS+['numeric_id']);writer.writeheader();writer.writerows(sorted(index,key=lambda r:int(r['numeric_id'])))
        mapping=[dict(numeric_id=r['numeric_id'],original_tile_name=r['tile_id'],bridge=release.bridge,
            camera=allowed[r['tile_id']]['camera_id'],split=r['role'],x=r['x'],y=r['y'],
            source_image=allowed[r['tile_id']]['source_image'],datasets='D') for r in tiles]
        atomic_json(output/'tile_name_mapping.json',dict(rows=mapping,source_C=str(release.output),preserves_source_ids=True))
        with (output/'tile_name_mapping.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(mapping[0]));writer.writeheader();writer.writerows(mapping)
        from .numeric_names import workbook
        workbook(output)
        (root/'dataset.yaml').write_text(yaml.safe_dump(dict(path=str(root),train='train/images',val='valid/images',test='test/images',
            names={0:'Delamination',255:'ignored'},trainable_class_ids=[0],ignore_index=255,ignored_label_id=255),sort_keys=False),encoding='utf-8')
        summary=dict(status='complete',stage='D reviewed export verified',output=str(output),counts=dict(counts),tiles=len(tiles),
            reviewed_candidates=len(allowed),omitted_after_crop_or_label_rules=len(allowed)-len(tiles),completedAt=time.time())
        atomic_json(root/'manifest.json',{**summary,'export_contract':'reviewed-C-to-D.v1','tile_count':len(tiles),'tiles':tiles,
            'source_C':str(release.root),'source_C_manifest_sha256':release.manifest_sha,'review_snapshot_sha256':sha(output/'review-snapshot.json'),
            'image_index':'image_index.csv','image_index_sha256':sha(root/'image_index.csv'),'mask_values':[0,1,255],
            'class_ids':[0,255],'trainable_class_ids':[0],'ignore_index':255,
            'review_documents':'../../_audit/review-documents',
            'split_policy':'Frozen C physical-group ownership and blackouts','naming_policy':'Retain source C numeric IDs',
            'review_policy':'Accepted whole image + accepted tile + resolved C foreground groups; emitted groups must be accepted.',
            'scope':'Reviewed subset of the committed C tile population for '+release.bridge})
        atomic_json(output/'release.json',dict(schema='labell3d.reviewed-D.v1',source_C=str(release.output),bridge=release.bridge,
            source_job=str(release.job),geometry_snapshot=review['geometry'],view_snapshot=review['views']))
        atomic_json(output/'progress.json',summary);progress(summary)
        return summary
    except Exception as error:
        result=dict(status='failed',stage='D export incomplete',error=str(error),output=str(output),updatedAt=time.time())
        atomic_json(output/'progress.json',result);progress(result);raise
