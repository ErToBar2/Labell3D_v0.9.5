"""Export completed label state, without running projection or quality stages."""
from copy import deepcopy
from pathlib import Path, PureWindowsPath
import json
import time
from publication_codec import SCHEMA, FILENAME, pack, compact_payload, save
from project import read_json, sha


def require_saved_geometry(workspace, saved):
    """Do not combine newly edited annotations with older saved projections."""
    def labels(value):
        return {row['id']:{'classId':row.get('classId'),'world':row.get('world'),
            'source':{key:row.get('source',{}).get(key) for key in ('kind','cameraId','points','view')}}
            for row in value.get('labels',[])}
    def cameras(value):
        return {row['id']:{key:item for key,item in row.items() if key!='path'} for row in value.get('cameras',[])}
    if labels(workspace)!=labels(saved) or cameras(workspace)!=cameras(saved):
        raise ValueError('Annotations, classes or calibration changed since this run. Complete processing for the current geometry before exporting a publication project.')


def build(project, job_id, output=None, progress=None, source_job=None, asset_layout='flat.v1', *, numbered_asset_root=None):
    from archive_store import exists
    from review_groups import groups, group_views
    from group_quality import active, apply_source_reviews, source_exclusions
    from label_masks import normalize_payload
    if getattr(project, 'publication', False):
        raise ValueError('This is already a saved publication project.')
    # Packaging may stage portable assets beside the output while reading the
    # original immutable job in place. Keep absolute-path integrity signatures
    # valid rather than copying or rewriting processing checkpoints.
    job = Path(source_job).resolve() if source_job is not None else project.root/'jobs'/job_id
    if job.name != job_id:
        raise ValueError('The source job folder must match the requested job identifier.')
    if source_job is not None:
        import yaml
        saved_paths = yaml.safe_load((job/'config/paths.yaml').read_text(encoding='utf-8-sig'))
        if sha(saved_paths['mesh_obj']) != sha(project.data['assets']['mesh_obj']):
            raise ValueError('Staged model differs from the completed processing model.')
    result = read_json(job/'result.json')
    if read_json(job/'status.json').get('status') != 'complete':
        raise ValueError('Finish the processing run before exporting its saved state.')
    quality = active(job)
    if not quality:
        raise ValueError('The saved run has no completed group-quality results.')
    if asset_layout not in ('flat.v1', 'numbered-bridge.v1'):
        raise ValueError('Unsupported publication asset layout.')
    if numbered_asset_root is not None and asset_layout != 'numbered-bridge.v1':
        raise ValueError('An external asset root requires the numbered bridge layout.')
    asset_root = Path(numbered_asset_root).resolve() if numbered_asset_root else project.root
    output_root = project.root/'5_projection' if asset_layout == 'numbered-bridge.v1' else project.root
    output = Path(output) if output else output_root/FILENAME
    if output.parent.resolve() != output_root.resolve():
        raise ValueError('Save beside the bridge assets so relative links remain portable.')
    started = time.time()
    def update(stage, done=0, total=0):
        value = {'stage': stage, 'completed': done, 'total': total,
                 'seconds': round(time.time()-started, 1)}
        if progress: progress(value)
        else: print(json.dumps(value), flush=True)
    update('Read saved geometry and review state')
    source_workspace = read_json(job/'workspace.json')
    workspace = deepcopy(project.workspace() or source_workspace)
    require_saved_geometry(workspace,source_workspace)
    workspace.update(name=project.data['name'], version='0.9.5')
    workspace.setdefault('settings', {}).update(autoProject=False, reviewUIVersion=5)
    workspace['localView'] = {'run':job_id, 'stage':'projection', 'mode':'review'}
    report = project.refresh()
    if asset_layout == 'flat.v1':
        linked = [*report['bindings'].values(), *project.companions()]
        if any(not Path(path).resolve().is_relative_to(asset_root) for path in linked):
            raise ValueError('This snapshot needs local copies of the linked assets. Use Save all data… and '
                             'export from the copy, or run labell3d snapshot with --portable DIRECTORY.')
    images = {cid:Path(path).relative_to(asset_root).as_posix() for cid,path in report['bindings'].items()}
    for camera in workspace['cameras']:
        cid = PureWindowsPath(camera['id']).stem
        if cid not in images:
            raise ValueError('A saved camera has no linked image: '+cid)
        camera['path'] = images[cid]
    for label in workspace.get('labels', []):
        source = label.get('source', {})
        if source.get('originalFile'):
            source['originalFile'] = ('4_annotations/' if asset_layout == 'numbered-bridge.v1' else 'labels_original/')+PureWindowsPath(source['originalFile']).name
    reviews = read_json(job/'review-decisions.json').get('reviews', {}) if exists(job/'review-decisions.json') else {}
    reviews.update(project.data.get('reviews', {}))
    grouped = groups(job)
    group_rows = grouped['groups']
    source_root = job/'processing/runs/surface/checkpoints'
    sources = []
    manifest = read_json(source_root/'labell3d_clean_surface.manifest.json')
    for unit in manifest['units']:
        path = source_root/'labell3d_clean_surface'/unit['name']
        if sha(path) != unit['sha256']:
            raise ValueError('Saved surface changed: '+unit['name'])
        record = read_json(path)['payload']
        label = record['label']
        sources.append({'id':label['region_id'], 'cameraId':record['source_camera_id'],
            'source':{k:label[k] for k in ('region_id','class_id','pixel_vertices','source_camera_id','source_line_number') if k in label},
            'status':record.get('filtered_status'), 'faceCount':len(record.get('accepted_face_ids', [])),
            'reasons':record.get('filtered_reason_codes', [])})
    views = {row['id']:group_views(job,row['id'])['views'] for row in group_rows}
    model = project.companions()
    checks = {}
    checksum_file = asset_root/'asset_checksums.sha256'
    if checksum_file.exists():
        checks = dict(line.split('  ',1)[::-1] for line in checksum_file.read_text().splitlines() if '  ' in line)
    mesh = Path(project.data['assets']['mesh_obj'])
    mesh_relative = mesh.relative_to(asset_root).as_posix()
    mesh_hash = checks.get(mesh_relative) or sha(mesh)
    workspace['mesh'] = {'name':mesh.name, 'sha256':mesh_hash}
    exclusions = source_exclusions(job)
    source_notes = read_json(job/'source-boundary-reviews.json').get('sources',{}) if exists(job/'source-boundary-reviews.json') else {}
    document = {'schema':SCHEMA, 'version':1, 'name':project.data['name'],
        'id':project.data['id']+'-publication', 'createdAt':time.time(),
        'assets':{'images':images, 'model':[p.relative_to(asset_root).as_posix() for p in model]},
        'workspace':workspace, 'reviews':reviews,
        'run':{'id':job_id, 'status':'complete', 'stage':'Saved publication project', 'percent':100,
               'result':{'sourceClass':result['sourceClass'], 'classMapping':result.get('classMapping'),
                         'geometryContract':result.get('geometryContract'), 'publication':True}},
        'provenance':{'sourceJob':job_id, 'resultSHA256':sha(job/'result.json'),
                      'meshSHA256':mesh_hash, 'stages':list(result.get('runs',{})),
                      'scope':'Saved label geometry, calibration, classes, quality decisions and human reviews. Processing checkpoints and training exports are separate artifacts.'},
        'quality':{'policy':quality['policy'], 'summary':quality['summary'], 'sourceExclusions':exclusions},
        'sourceBoundaryReviews':source_notes,
        'geometry':pack({'groups':group_rows, 'sources':sources, 'views':views,
                         'workspaceSourceIds':[label['id'] for label in source_workspace.get('labels',[])]}),
        'frames':{}}
    if asset_layout != 'flat.v1': document['assetLayout'] = asset_layout
    units = read_json(job/'processing/runs/spatial/checkpoints/candidate_learnability.manifest.json')['units']
    revised = exists(job/'review-revisions.json') or exists(job/'review-view-revisions.json')
    observation_count = component_count = 0
    for index,unit in enumerate(units,1):
        camera = Path(unit['name']).stem
        path = job/quality['folder']/'candidates'/unit['name']
        payload = normalize_payload(apply_source_reviews(read_json(path)['payload'], exclusions))
        if revised:
            from review_revision import overlay_payload
            payload = overlay_payload(job,camera,payload)
        if payload.get('candidates') or payload.get('group_quality') or payload.get('unresolved_meaningful_components'):
            document['frames'][camera] = pack(compact_payload(payload))
        observation_count += len(payload.get('group_quality', []))
        component_count += sum(len(row.get('components',[])) for row in payload.get('individual_candidates',payload.get('candidates',[])))
        if index%100==0 or index==len(units): update('Copy saved image-label geometry',index,len(units))
    document['counts'] = {'cameras':len(images), 'annotations':len(workspace.get('labels',[])),
        'surfaces':len(sources), 'groups':len(group_rows), 'camerasWithLabels':len(document['frames']),
        'groupImageObservations':observation_count, 'individualComponents':component_count,
        'humanReviewDecisions':len(reviews)}
    save(output, document)
    update('Publication project saved',len(units),len(units))
    return {'path':str(output), 'bytes':output.stat().st_size, 'counts':document['counts'],
            'seconds':round(time.time()-started,1)}
