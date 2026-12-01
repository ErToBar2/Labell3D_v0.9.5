"""Prepare a small project shell for a verified, ZIP-backed publication run."""
from pathlib import Path, PureWindowsPath
import csv
import hashlib
import io
import json
import os
import re
import shutil
import zipfile
import yaml


def _json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.preparing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(root):
    root = Path(root).resolve()
    marker = root / 'archive-project.json'
    if not marker.is_file():
        return
    record = _json(marker)
    job_id = record['job']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', job_id):
        raise ValueError('Invalid archived job identifier.')
    archive = (root / record['archive']).resolve()
    if not archive.is_relative_to(root):
        raise ValueError('Keep the projection ZIP inside its bridge folder.')
    stat = archive.stat()
    job = root / 'jobs' / job_id
    ready = record.get('prepared') and (job / 'result.json').is_file()
    unchanged = stat.st_size == record.get('archiveBytes') and stat.st_mtime_ns == record.get('archiveMtimeNs')
    if not unchanged:
        manifest = _json(root / 'full_projection.manifest.json')
        print('Verifying ' + root.name + ' projection archive (no full extraction)...', flush=True)
        if manifest['job'] != job_id or _sha(archive) != manifest['sha256']:
            raise ValueError('Projection archive checksum does not match its manifest.')
        record.update(archiveBytes=stat.st_size, archiveMtimeNs=stat.st_mtime_ns,
                      archiveSHA256=manifest['sha256'], schema='labell3d.archive-project.v1')
        _write(marker, record)
    if not ready:
        _initialize(root, job, archive)
        record['prepared'] = True
        _write(marker, record)
    # The saved group pointer includes absolute paths; rebind only verified inputs.
    from archive_store import register
    store = register(root)
    store.validate_quality()
    from group_quality import signature
    pointer = job / 'group-quality.json'
    grouped = _json(pointer)
    original = json.loads(store.read('group-quality.json'))
    if grouped.get('folder') == original.get('folder'):
        current = signature(job)
        if grouped['signature'] != current:
            grouped['signature'] = current
            grouped['archiveSHA256'] = record['archiveSHA256']
            _write(pointer, grouped)


def _initialize(root, job, archive):
    project = _json(root / 'project.labell3d.json')
    with zipfile.ZipFile(archive) as z:
        inventory = json.loads(z.read('CONTENTS.json'))
        proofs = {item['path']: item for item in inventory['files']}
        if len(proofs) != len(inventory['files']) or set(z.namelist()) != set(proofs) | {'CONTENTS.json'}:
            raise ValueError('Archive member inventory is inconsistent.')
        def read(name):
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != proofs[name]['sha256']:
                raise ValueError('Archive member checksum failed: ' + name)
            return data
        workspace = json.loads(read('workspace.json'))
        mesh_sha = (workspace.get('mesh') or {}).get('sha256')
        if not mesh_sha:
            checks = dict(line.split('  ',1)[::-1] for line in (root/'asset_checksums.sha256').read_text().splitlines() if '  ' in line)
            mesh_sha = checks.get(project['assets']['mesh_obj'])
        if not mesh_sha or _sha(root / project['assets']['mesh_obj']) != mesh_sha:
            raise ValueError('Published model does not match the saved projection run.')
        old = list(csv.DictReader(io.StringIO(read('inputs/cameras.csv').decode('utf-8-sig'))))
        with (root / project['assets']['camera_csv']).open(encoding='utf-8-sig', newline='') as stream:
            new = list(csv.DictReader(stream))
        ignore = {'imagePath', 'labell3d_image_binding', 'path'}
        if [{k:v for k,v in r.items() if k not in ignore} for r in old] != [{k:v for k,v in r.items() if k not in ignore} for r in new]:
            raise ValueError('Published cameras do not match the saved projection run.')
        copied = 0
        for name in proofs:
            parts = name.split('/')
            if '..' in parts or name.startswith('/') or any(':' in part or '\\' in part for part in parts):
                raise ValueError('Unsafe archive member: ' + name)
            shell = ('/' not in name and name != 'workspace.json') or name.startswith('config/')
            shell |= name == 'inputs/cameras.csv' or name.startswith('inputs/labels/')
            shell |= name.endswith('.manifest.json')
            shell |= name.startswith('processing/runs/') and len(parts) == 4 and proofs[name]['bytes'] < 1024 * 1024
            shell |= name == 'metrics/complete/complete.json'
            if not shell:
                continue
            target = job / name
            if target.exists():
                if _sha(target) != proofs[name]['sha256']:
                    raise ValueError('An existing job file differs; refusing to overwrite ' + name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            data = read(name)
            target.write_bytes(data)
            copied += len(data)
        (job / 'inputs/images').mkdir(exist_ok=True)
        (root / 'mesh-cache').mkdir(exist_ok=True)
        paths = yaml.safe_load(read('config/paths.yaml'))
        origin = json.loads(read('notebook-request.json'))['project']
        rules = {origin: '.', paths['mesh_obj']: project['assets']['mesh_obj']}
        camera_paths = {}
        csv_dir = (root / project['assets']['camera_csv']).parent
        for before, after in zip(old, new):
            current = (csv_dir / after['labell3d_image_binding']).resolve()
            if not current.is_relative_to(root / project['assets']['image_root']) or not current.is_file():
                raise ValueError('A calibrated publication photograph is missing.')
            previous = before['labell3d_image_binding'].replace('\\', '/')
            rules[previous.rsplit('/', 1)[0]] = current.parent.relative_to(root).as_posix()
            camera_paths[PureWindowsPath(before['#name']).stem] = current.relative_to(root).as_posix()
        _write(root / 'asset-relocations.json', {'schema':'labell3d.asset-relocations.v1',
            'rules':[{'from':old, 'to':new} for old,new in rules.items()]})
        saved = root / 'workspace.json'
        if saved.exists():
            existing = _json(saved)
            backup = root / 'viewer-backups/workspace-before-archive.json'
            if not backup.exists():
                backup.parent.mkdir(exist_ok=True)
                shutil.copy2(saved, backup)
            if existing.get('labels'):
                known = {item['id'] for item in existing['labels']}
                existing['labels'].extend(item for item in workspace['labels'] if item['id'] not in known)
                workspace = existing
        workspace['name'] = project['name']
        workspace['localView'] = {'run':job.name, 'stage':'projection', 'mode':'review'}
        workspace.setdefault('settings', {})['autoProject'] = False
        for camera in workspace.get('cameras', []):
            if PureWindowsPath(camera['id']).stem in camera_paths:
                camera['path'] = camera_paths[PureWindowsPath(camera['id']).stem]
        _write(saved, workspace)
        print(f'{root.name}: ZIP-backed saved run ready; {copied / 1e6:.1f} MB of project metadata.', flush=True)
