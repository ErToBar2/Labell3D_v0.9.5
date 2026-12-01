"""Local-only original photographs, with immutable calibration and pixel provenance.

Only the image-binding column is relocated. Projection, grouping and quality
checkpoints remain in their original jobs; no calibration value is rewritten.
"""
import collections
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from . import ROOT
from project import read_json, atomic_json, sha

# Module parameters. Explicit configuration overrides take precedence.
LOCAL_PHOTOS_LOCAL_PATH_CTYPES_WINDLL_KERNEL32_GETDRIVETYPEW_STR_PATH_ANCHOR_THRESHOLD = 4
LOCAL_PHOTOS_DEFAULT_MAX_WORKERS = 4


IMAGE_POLICY = 'original-photo-native-crops.v1'
SPLIT_POLICY = 'complementary-split-blackout.v1'


def local_path(value, root=None):
    path = Path(value)
    # Reject UNC and mapped network drives before touching the path.
    if str(path).startswith(('\\\\', '//')):
        raise ValueError('Original photos must be local: ' + str(path))
    if os.name == 'nt':
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor)) == LOCAL_PHOTOS_LOCAL_PATH_CTYPES_WINDLL_KERNEL32_GETDRIVETYPEW_STR_PATH_ANCHOR_THRESHOLD:
            raise ValueError('Network image drive is not permitted: ' + str(path))
    path = path.resolve(strict=True)
    if str(path).startswith(('\\\\', '//')):
        raise ValueError('Image link resolves to a network location: ' + str(path))
    if root is not None and not path.is_relative_to(Path(root).resolve(strict=True)):
        raise ValueError('Image is outside the configured local photo root: ' + str(path))
    return path


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return list(reader), reader.fieldnames


def prepare(job, state, image_root, expected_inputs, progress):
    root = local_path(image_root)
    directory = state / 'local-photos'
    directory.mkdir(parents=True, exist_ok=True)
    source = job / 'inputs/cameras.csv'
    metrics = job / 'metrics/complete/cameras.csv'
    inputs = {'cameras': sha(source), 'frames': sha(metrics)}
    if inputs != expected_inputs:
        raise RuntimeError('Camera calibration or photograph inventory changed')
    sealfile = directory / 'manifest.json'
    key = dict(job=str(job.resolve()), image_root=str(root), inputs=inputs)
    if sealfile.exists():
        saved = read_json(sealfile)
        if saved['source'] != key:
            raise RuntimeError('Local photo binding inputs changed; use a new release')
        for filename, expected in saved['files'].items():
            if sha(directory / filename) != expected:
                raise RuntimeError('Local photo binding file changed: ' + filename)
        activate(state)
        return saved
    rows, fields = csv_rows(source)
    frames, _ = csv_rows(metrics)
    by_camera = {row['camera_id']: row for row in frames}
    index = collections.defaultdict(list)
    progress('Index local original photos', image_root=str(root))
    for parent, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            path = Path(parent) / name
            if path.suffix.casefold() in ('.jpg', '.jpeg', '.png'):
                index[path.stem.casefold()].append(path)
    inventory = {}
    def bind(row):
        camera = Path(row['#name']).stem
        frame = by_camera[camera]
        candidates = index.get(camera.casefold(), [])
        if len(candidates) > 1:
            candidates = [p for p in candidates if sha(local_path(p, root)) == frame['image_sha256']]
        if not candidates:
            raise RuntimeError('No matching local original photograph: ' + camera)
        path = local_path(sorted(candidates, key=lambda p: (len(p.parts), str(p).casefold()))[0], root)
        with Image.open(path) as opened:
            if opened.size != (int(row['width']), int(row['height'])):
                raise RuntimeError('Local image dimensions differ from calibration: ' + camera)
        return camera,dict(path=str(path), sha256=frame['image_sha256'],
            width=int(row['width']), height=int(row['height']))
    # Local drive latency dominates opening JPEG headers. Bound the I/O queue
    # to four threads; no image arrays or whole-file buffers are queued here.
    with ThreadPoolExecutor(max_workers=LOCAL_PHOTOS_DEFAULT_MAX_WORKERS) as pool:
        for i,(camera,item) in enumerate(pool.map(bind,rows)):
            rows[i]['labell3d_image_binding']=item['path']
            inventory[camera]=item
            if i % 100 == 0 or i + 1 == len(rows):
                progress('Bind local original photos', completed=i + 1, total=len(rows), image_root=str(root))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    (directory / 'cameras.csv').write_text(buffer.getvalue(), encoding='utf-8', newline='')
    atomic_json(directory / 'inventory.json', inventory)
    # The existing configuration loader supports explicit path relocation.
    # Redirect only this CSV; all saved quality/geometry jobs stay untouched.
    rules = []
    previous = os.environ.get('LABELL3D_RELOCATIONS')
    if previous:
        for rule in read_json(previous)['rules']:
            rules.append(dict(rule, to=str((Path(previous).parent / rule['to']).resolve())))
    rules = [r for r in rules if Path(r['from']) != source]
    rules.append({'from': str(source.resolve()), 'to': str((directory / 'cameras.csv').resolve())})
    atomic_json(directory / 'relocations.json', {'rules': rules})
    saved = dict(source=key, camera_count=len(rows), image_policy=IMAGE_POLICY,
        byte_hash_policy='Check frozen original SHA-256 before every exported camera',
        files={name: sha(directory / name) for name in ('cameras.csv', 'inventory.json', 'relocations.json')})
    atomic_json(sealfile, saved)
    activate(state)
    return saved


def activate(state):
    directory = Path(state) / 'local-photos'
    seal = read_json(directory / 'manifest.json')
    for filename, expected in seal['files'].items():
        if sha(directory / filename) != expected:
            raise RuntimeError('Local photo inputs changed: ' + filename)
    os.environ['LABELL3D_RELOCATIONS'] = str(directory / 'relocations.json')


def original_rgb(path, expected_hash, shape):
    from .artifact_integrity import sha as artifact_sha
    path = local_path(path)
    if artifact_sha(path) != expected_hash:
        raise RuntimeError('Original photograph differs from the calibrated input: ' + str(path))
    with Image.open(path) as opened:
        # Do not transpose EXIF, undistort, resize, enhance or mask the RGB.
        # Calibration and saved polygons use the encoded sensor pixel grid.
        rgb = np.array(opened.convert('RGB'))
    if rgb.shape != (*shape, 3):
        raise RuntimeError('Original photograph dimensions differ from saved projection')
    return rgb


def write_crop(path,crop,reuse=None):
    """Share byte-identical A/B/C RGB on disk after checking actual pixels."""
    from .exporter import link
    from .artifact_integrity import sha as artifact_sha
    from annotation_reprojection.dataset_constructor import _atomic_rgb_png
    if reuse is None or not Path(reuse['path']).is_file():
        _atomic_rgb_png(path,crop)
        return
    source=Path(reuse['path'])
    if artifact_sha(source)!=reuse['sha256']:raise RuntimeError('Previously exported RGB changed')
    with Image.open(source) as opened:previous=np.asarray(opened)
    if not np.array_equal(previous,crop):raise RuntimeError('RGB crop/blackout differs between dataset variants')
    link(source,path)


def reuse_geometry(job, state, previous, settings_hash):
    """Reuse frozen geometry and nominations only, never historical RGB tiles."""
    from .exporter import inputs_signature
    if not previous or not (previous / 'inputs.json').exists():
        return
    frozen = read_json(previous / 'inputs.json')
    current_inputs=inputs_signature(job)
    additional=set(current_inputs)-set(frozen['inputs'])
    if (Path(frozen['job']).resolve() != job.resolve()
            or any(current_inputs.get(k)!=v for k,v in frozen['inputs'].items())
            or additional-{'metrics/complete/unregistered_2d_labels.json'}):
        raise RuntimeError('Cannot reuse geometry from different reviewed inputs')
    copied = []
    if not (state / 'selections.json').exists() and (previous / 'selections.json').exists():
        selection = read_json(previous / 'selections.json')
        if selection['settings_sha256'] == settings_hash:
            shutil.copy2(previous / 'selections.json', state / 'selections.json')
            atomic_json(state / 'selection-integrity.json', dict(
                sha256=sha(state / 'selections.json'), inputs=inputs_signature(job)))
            copied.append('selections.json')
    if not (state / 'plan.json').exists() and (previous / 'split-integrity.json').exists():
        integrity = read_json(previous / 'split-integrity.json')
        if integrity != {n: sha(previous / n) for n in ('plan.json', 'frames.json')}:
            raise RuntimeError('Historical spatial ownership cache is not intact')
        plan = read_json(previous / 'plan.json')
        if plan.get('face_roles_path'):
            facepath = Path(plan['face_roles_path'])
            if sha(facepath) != plan['face_roles_sha256']:
                raise RuntimeError('Historical mesh ownership changed')
            shutil.copy2(facepath, state / 'face-roles.npy')
            plan['face_roles_path'] = str((state / 'face-roles.npy').resolve())
            copied.append('face-roles.npy')
        atomic_json(state / 'plan.json', plan)
        # Frame roles are rebuilt: a boundary photograph can now have separate
        # train/valid copies with complementary spatial blackouts.
        copied.append('plan.json')
    if copied:
        atomic_json(state / 'geometry-reuse.json', dict(source=str(previous), reused=copied,
            note='Saved quality and geometry reused. Every RGB tile is exported again from local original photos.'))
