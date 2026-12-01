"""Explicit dataset delivery choices backed by the maintained clean exporter."""
from pathlib import Path
import copy
import csv
import json
import re
import secrets
import shutil
import time
import numpy as np
from PIL import Image
from project import atomic_json, read_json, sha
from split_preview import options as split_options, planned


def normalize(options):
    from final_datasets.tiling import normalize as normalize_tiling
    result = dict(stage=options.get('stage', 'C'), status=options.get('status', 'all'),
                  split=options.get('split', 'all'), format=options.get('format', 'both'),
                  insufficientQuality=options.get('insufficientQuality', 'ignore_255'),
                  tiling=normalize_tiling(options.get('tiling')), settings=options.get('settings', {}),
                  queue=options.get('queue', True), exportDialog=True,
                  include_ignore_only_test=options.get('include_ignore_only_test',False))
    choices = dict(stage=('A', 'B', 'C', 'ABC'), status=('all', 'accepted', 'rejected', 'unreviewed'),
                   split=('all', 'train', 'valid', 'test'), format=('both', 'masks', 'labels'),
                   insufficientQuality=('ignore_255',))
    for name, values in choices.items():
        if result[name] not in values:
            raise ValueError('Invalid dataset export option: ' + name)
    if not isinstance(result['queue'], bool):
        raise ValueError('Queue must be true or false')
    if not isinstance(result['include_ignore_only_test'],bool):
        raise ValueError('include_ignore_only_test must be true or false')
    split=split_options(result['settings'])
    # Viewer preferences can contain reviewer names and local path remaps. Only
    # the four export controls belong in a public dataset's option metadata.
    result['settings']=dict(exportTrainPercent=split['train_percent'],exportContext=split['context_m'],
                            exportBorderPercent=split['border_percent'],exportBridgeRole=split['role'])
    return result


def create(state, identifier, options):
    options = normalize(options)
    parent = state.processing_job(identifier)
    running = state.process and state.process.poll() is None
    if running and not options['queue']:
        raise ValueError('A job is already running; select Queue after active processing')
    if not (parent / 'result.json').exists() and not (running and options['queue'] and parent == state.active_job):
        raise ValueError('Choose a completed processing run')
    # Annotation changes cannot silently disappear from an export of old masks.
    # Compare authored geometry only; calculated previews and review choices
    # are allowed to differ from the immutable processing snapshot.
    return _create(state, parent, options, running)


def source_signature(workspace):
    def source(row):
        s = row.get('source', {})
        return dict(id=row['id'], classId=row.get('classId'), kind=s.get('kind'),
                    camera=s.get('cameraId'), points=s.get('points') if s.get('kind') == '2d' else row.get('world'))
    return sorted((source(r) for r in (workspace or {}).get('labels', [])), key=lambda r: r['id'])


def _create(state, parent, options, running):
    workspace = state.project.workspace()
    if (parent / 'workspace.json').exists() and source_signature(workspace) != source_signature(read_json(parent / 'workspace.json')):
        raise ValueError('Annotations changed since this run. Process the current annotations before exporting a dataset.')
    options['reviewSnapshot'] = dict(processingJob=parent.name, reviews={k:v for k,v in state.project.data.get('reviews', {}).items() if k.startswith(parent.name+'/')})
    folder = state.project.root / 'jobs' / (time.strftime('%Y%m%d-%H%M%S') + '-export-' + secrets.token_hex(3))
    folder.mkdir(parents=True)
    atomic_json(folder / 'job.json', dict(schema='labell3d.job.v1', operation='dataset-delivery',
                                        parent=parent.name, options=options, createdAt=time.time()))
    if options['queue'] and running:
        atomic_json(folder / 'status.json', dict(status='queued', stage='Dataset export queued', percent=0))
        return dict(job=folder.name, queued=True)
    return state.launch(folder)


def delivery(canonical, output, options, source_roots=None):
    """Produce a separately verified delivery, preserving the canonical audit."""
    from final_datasets import VARIANTS
    from final_datasets.c_ignore import split_rows, rasterize_ignored
    from final_datasets.clean_labels import rasterize
    output.mkdir(parents=True, exist_ok=True)
    formats = ('images', 'masks', 'labels') if options['format'] == 'both' else ('images', options['format'])
    result = {}
    for variant in ('A', 'B', 'C') if options['stage'] == 'ABC' else (options['stage'],):
        source = canonical / 'Meta' / VARIANTS[variant]
        root = output / VARIANTS[variant]
        root.mkdir(parents=True, exist_ok=True)
        manifest = read_json(source / 'manifest.json')
        records = []
        for row in manifest['tiles']:
            record = {k: copy.deepcopy(v) for k, v in row.items() if k not in ('files', 'sha256')}
            record.update(files={}, sha256={}, canonical_sha256=row['sha256'])
            for kind in formats:
                path = canonical / row['files'][kind]
                relative = Path(row['role']) / kind / path.name
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                record['files'][kind] = relative.as_posix()
                record['sha256'][kind] = sha(target)
            parts=row['tile_id'].split('__')
            coordinates=re.fullmatch(r'x(\d+)_y(\d+)',parts[-1])
            with Image.open(canonical/row['files']['images']) as image:
                width,height=image.size
            record.update(camera_id=row.get('camera_id',parts[1] if len(parts)>1 else parts[0]),x=row.get('x',int(coordinates[1]) if coordinates else 0),
                          y=row.get('y',int(coordinates[2]) if coordinates else 0),width=width,height=height)
            if 'masks' in formats and 'labels' in formats:
                lines = split_rows((root / record['files']['labels']).read_text(encoding='utf-8').splitlines())
                with Image.open(root / record['files']['masks']) as im:
                    values = np.asarray(im)
                if not np.array_equal(values == 1, rasterize(lines[0], values.shape)) or not np.array_equal(values == 255, rasterize_ignored(lines[255], values.shape)):
                    raise RuntimeError('Delivery mask and label pixels disagree')
            records.append(record)
        actual = {p.relative_to(root).as_posix() for role in ('train', 'valid', 'test') for kind in formats
                  for p in (root / role / kind).glob('*') if p.is_file()}
        expected = {p for r in records for p in r['files'].values()}
        if actual != expected:
            raise RuntimeError('Delivery has missing or orphan artifacts')
        delivered = dict(schema='labell3d.dataset-delivery.v1', version='0.9.5', status='complete',
                         variant=variant, options=options, tiles=records, counts=manifest['counts'],
                         mask_values=[0, 1] if variant != 'C' else [0, 1, 255],
                         canonical_manifest_sha256=sha(source / 'manifest.json'))
        atomic_json(root / 'manifest.json', delivered)
        # Paths remain relative to the YAML, including after uploading/unpacking.
        (root / 'dataset.yaml').write_text(
            'path: .\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: [Damage]\n'
            .replace('names: [Damage]','names: '+json.dumps([options.get('className','Damage')],ensure_ascii=False))
            + ('ignore_index: 255\n' if variant == 'C' else ''), encoding='utf-8')
        result[variant] = dict(folder=root.name, tiles=len(records), formats=list(formats))
    with (canonical/'tile_name_mapping.csv').open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames;mapping=list(reader)
    for row in mapping:
        if not row.get('source_image'):continue
        source=Path(row['source_image']);bridge=row.get('bridge','bridge')
        image_root=Path((source_roots or {}).get(bridge,'.')).resolve()
        relative=source.relative_to(image_root).as_posix() if source.is_absolute() and source.is_relative_to(image_root) else source.name
        row['source_image']=(Path('bridges')/bridge/'images'/relative).as_posix()
    with (output/'tile_name_mapping.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(mapping)
    atomic_json(output / 'delivery.json', dict(version='0.9.5', options=options, datasets=result,
                                              source_image_paths_relative_to='raw dataset root',
                                              canonical_verification=read_json(canonical / '_audit/complete.json')))
    return result


def open_delivery(state, path):
    root=Path(path).expanduser().resolve()
    if root.name=='manifest.json':root=root.parent
    if (root/'delivery.json').exists():
        values=read_json(root/'delivery.json')['datasets']
        choice='C' if 'C' in values else next(iter(values))
        root=root/values[choice]['folder']
    file=root/'manifest.json'
    if not file.exists():return None
    manifest=read_json(file)
    if manifest.get('schema')!='labell3d.dataset-delivery.v1':return None
    if manifest['options']['format']!='both':
        raise ValueError('Tile review requires masks and labels. Export both to use this viewer.')
    rows=[]
    for row in manifest['tiles']:
        assets={dict(images='image',masks='mask',labels='labels')[k]:v for k,v in row['files'].items()}
        for kind,relative in row['files'].items():
            target=(root/relative).resolve()
            if not target.is_relative_to(root) or sha(target)!=row['sha256'][kind]:
                raise ValueError('Exported dataset artifact changed')
        rows.append(dict(row,**assets,ignore_pixels=row.get('ignored_pixels',0)))
    state.dataset=root;state.tiles=rows;state.dataset_released=False
    return dict(count=len(rows),manifest=manifest,root=str(root))


def run(project, job):
    from final_datasets.abc_export import export_from_projection_jobs
    spec = read_json(job / 'job.json')
    parent = project.root / 'jobs' / spec['parent']
    options = spec['options']
    parent_result=read_json(parent/'result.json')
    source_workspace=read_json(parent/'workspace.json')
    options['className']=next((c['name'] for c in source_workspace.get('classes',[]) if c['id']==parent_result.get('sourceClass',1)),'Damage')
    def update(stage, percent):
        atomic_json(job / 'status.json', dict(status='running', stage=stage, percent=percent, updatedAt=time.time()))
    update('Plan export split', 2)
    split = planned(project, parent, options['settings'], options.get('tiling') if options.get('tiling', {}).get('mode') == 'custom' else None)
    bridge = split['plan']['bridge']
    atomic_json(job / 'planned-split.json', split)
    canonical = job / 'build/ABC'
    config = dict(enabled_variants=['A', 'B', 'C'] if options['stage'] == 'ABC' else [options['stage']],
                  suppress_validation=[], bridge_roles={}, planned_splits={bridge: split},
                  tiling=options['tiling'], review_status=options['status'], review_snapshot=options['reviewSnapshot'],
                  split_filter=options['split'], html_viewer=False,
                  include_ignore_only_test=options.get('include_ignore_only_test',False),
                  train_fraction=split['settings']['train_percent'] / 100, context_m=split['settings']['context_m'],class_name=options['className'])
    update('Export clean native tiles', 8)
    shared = read_json(parent / 'job.json').get('options', {}).get('resources') == 'background'
    result = export_from_projection_jobs({bridge: dict(job=str(parent), image_root=project.data['assets']['image_root'])},
                                         canonical, config, workers=1 if shared else 4,
                                         max_workers=1 if shared else 8, adaptive=not shared)
    if not result or not (canonical / '_audit/complete.json').exists():
        raise RuntimeError('Clean export did not complete verification')
    update('Prepare and verify selected masks and labels', 95)
    output = job / 'exports'
    datasets = delivery(canonical, output, options,source_roots={bridge:project.data['assets']['image_root']})
    atomic_json(job / 'result.json', dict(schema='labell3d.processing-result.v1', job=job.name, parentJob=parent.name,
                datasetExport=True, publicationExport=True, options=options, dataset=str(output.relative_to(project.root)),
                datasets={k: dict(dataset=str((output / r['folder']).relative_to(project.root)), validation=dict(tiles=r['tiles'], verified=True)) for k, r in datasets.items()},
                validation=dict(verified=True), runs=parent_result.get('runs', {})))
    atomic_json(job / 'status.json', dict(status='complete', stage='Dataset exported', percent=100, output=str(output), updatedAt=time.time()))
