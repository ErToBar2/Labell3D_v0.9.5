"""Durable validation review state and snapshot exports; C is read-only."""
from collections import Counter, OrderedDict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock, Thread
from uuid import uuid4
import csv
import hashlib
import io
import json
import os
import shutil
import time

import numpy as np
from PIL import Image

from . import review_geometry as geometry
from .artifact_integrity import sha

# Sampling and execution defaults.
REVIEW_DATA_PARAM_START_EXPORT_MODE = 'all'


# Module parameters. Explicit configuration overrides take precedence.
REVIEW_DATA_DEFAULT_CHECK_IMAGE = True
REVIEW_DATA_DEFAULT_ORIGINAL = False
REVIEW_DATA_SOURCE_LEN_SELF_CACHE_THRESHOLD = 12
REVIEW_DATA_DEFAULT_CHANGED = False
REVIEW_DATA_DEFAULT_COUNT = 0



SCHEMA = 'validation-review.v1'
EXPORT_SCHEMA = 'reviewed-validation-dataset.v1'


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def png(values):
    stream = io.BytesIO()
    Image.fromarray(values).save(stream, format='PNG')
    return stream.getvalue()


def label_text(items):
    return ''.join(item['row'] + '\n' for item in items)


def snapshot(state):
    return deepcopy({key: state[key] for key in ('annotations', 'status', 'note')})


class ReviewStore:
    def __init__(self, source, work=None, output=None):
        self.root = Path(source).expanduser().resolve()
        if self.root.name == 'valid':
            self.root = self.root.parent
        self.release = self.root.parent.parent
        self.output = Path(output or self.root.parent / 'D_Reviewed').resolve()
        self.work = Path(work or self.release / '_review' / 'C_valid').resolve()
        # The export is a sibling variant, never a location inside C.
        if self.output.parent != self.root.parent or self.output == self.root:
            raise ValueError('D must be a separate sibling of the source dataset, e.g. Meta/D_Reviewed.')
        if self.work == self.root or self.work.is_relative_to(self.root):
            raise ValueError('Review state must be stored outside the source dataset.')
        self.manifest_path = self.root / 'manifest.json'
        self.manifest = json.loads(self.manifest_path.read_text(encoding='utf-8'))
        if self.manifest.get('status') != 'complete':
            raise ValueError('Choose a completed C dataset.')
        self.source_hash = sha(self.manifest_path)
        self.rows = sorted((r for r in self.manifest['tiles'] if r['role'] == 'valid'),
                           key=lambda r: int(r['numeric_id']))
        if not self.rows:
            raise ValueError('The source dataset has no validation tiles.')
        self.by_id = {r['numeric_id']: r for r in self.rows}
        if len(self.by_id) != len(self.rows):
            raise ValueError('Duplicate numeric validation IDs in the manifest.')
        self.index = {}
        with (self.root / 'image_index.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if row['split'] == 'valid':
                    self.index[row['numeric_id']] = row
        if set(self.index) != set(self.by_id):
            raise ValueError('The image index and validation manifest disagree.')
        if sha(self.root / 'image_index.csv') != self.manifest['image_index_sha256']:
            raise ValueError('C image index integrity failed.')
        self.lock = RLock()
        self.cache = OrderedDict()
        self.saved = {}
        self.revision = 0
        self.session = {}
        self.export_job = dict(status='idle')
        self.work.mkdir(parents=True, exist_ok=True)
        binding = self.work / 'source.json'
        expected = dict(schema=SCHEMA, source=str(self.root), manifest_sha256=self.source_hash)
        if binding.exists() and json.loads(binding.read_text(encoding='utf-8')) != expected:
            raise ValueError('This review belongs to a different C release. Choose another --work directory.')
        atomic_json(binding, expected)
        for path in sorted((self.work / 'tiles').glob('*.json')):
            data = json.loads(path.read_text(encoding='utf-8'))
            if path.stem not in self.by_id or data.get('source_sha256') != self.by_id[path.stem]['sha256']:
                raise ValueError('Review/source mismatch: ' + path.name)
            self.saved[path.stem] = data
            self.revision += int(data['version'])
        if (self.work / 'session.json').exists():
            self.session = json.loads((self.work / 'session.json').read_text(encoding='utf-8'))

    def source_path(self, row, kind):
        path = (self.release / row['files'][kind]).resolve()
        if not path.is_relative_to(self.root / 'valid' / kind) or path.stem != row['numeric_id']:
            raise ValueError('Source artifact path is outside the validation split.')
        return path

    def source(self, identity, check_image=REVIEW_DATA_DEFAULT_CHECK_IMAGE):
        row = self.by_id[identity]
        with self.lock:
            paths = {kind: self.source_path(row, kind) for kind in ('images', 'labels', 'masks')}
            for kind in ('labels', 'masks') + (('images',) if check_image else ()):
                if sha(paths[kind]) != row['sha256'][kind]:
                    raise ValueError('C artifact changed since release: ' + str(paths[kind]))
            if identity in self.cache:
                self.cache.move_to_end(identity)
                result = self.cache[identity]
                if check_image and result['protected'] is None:
                    with Image.open(paths['images']) as image:
                        rgb = np.asarray(image.convert('RGB'))
                    result['protected'] = np.all(rgb == 0, axis=2) & (result['mask'] == 255)
                return result
            with Image.open(paths['images']) as image:
                image_shape = (image.height, image.width)
                rgb = np.asarray(image.convert('RGB')) if check_image else None
            with Image.open(paths['masks']) as image:
                mask = np.asarray(image)
            if mask.ndim != 2 or mask.shape != image_shape or not np.isin(mask, [0, 1, 255]).all():
                raise ValueError('Invalid semantic mask for ' + identity)
            raw = paths['labels'].read_text(encoding='utf-8-sig')
            items = [geometry.annotation(line, 'c:' + str(i))
                     for i, line in enumerate(raw.splitlines()) if line.strip()]
            if not np.array_equal(geometry.semantic(items, mask.shape), mask):
                raise ValueError('C label/mask disagreement for ' + identity)
            result = dict(shape=mask.shape, annotations=items, mask=mask,
                          protected=(np.all(rgb == 0, axis=2) & (mask == 255)) if rgb is not None else None)
            self.cache[identity] = result
            while len(self.cache) > REVIEW_DATA_SOURCE_LEN_SELF_CACHE_THRESHOLD:
                self.cache.popitem(last=False)
            return result

    def state(self, identity):
        if identity not in self.by_id:
            raise ValueError('Unknown validation tile: ' + str(identity))
        if identity in self.saved:
            return deepcopy(self.saved[identity])
        source = self.source(identity)
        return dict(version=0, annotations=deepcopy(source['annotations']), status='pending', note='',
                    past=[], future=[], source_sha256=self.by_id[identity]['sha256'])

    def changed(self, identity, state):
        return [item['row'] for item in state['annotations']] != [item['row'] for item in self.source(identity, False)['annotations']]

    def brief(self, identity):
        state = self.saved.get(identity, {})
        return dict(status=state.get('status', 'pending'), changed=state.get('changed', REVIEW_DATA_DEFAULT_CHANGED),
                    note=state.get('note', ''), version=state.get('version', 0))

    def info(self):
        with self.lock:
            rows = []
            for row in self.rows:
                identity = row['numeric_id']
                original = self.index[identity]
                rows.append(dict(id=identity, bridge=row['bridge'], groups=row['groups'],
                                 camera=original['source_camera_id'], x=int(original['tile_x']),
                                 y=int(original['tile_y']), **self.brief(identity)))
            counts = Counter(row['status'] for row in rows)
            return dict(schema=SCHEMA, source=str(self.root), work=str(self.work), output=str(self.output),
                        rows=rows, counts=dict(counts), changed=sum(row['changed'] for row in rows),
                        session=self.session, revision=self.revision, export=deepcopy(self.export_job))

    def tile(self, identity):
        with self.lock:
            state = self.state(identity)
            source = self.source(identity)
            shape = source['shape']
            values = geometry.semantic(state['annotations'], shape)
            items = [dict(id=item['id'], classId=geometry.class_id(item),
                          points=geometry.points(item, shape).tolist()) for item in state['annotations']]
            return dict(id=identity, width=shape[1], height=shape[0], annotations=items,
                        status=state['status'], note=state['note'], version=state['version'],
                        changed=self.changed(identity, state), undo=bool(state['past']), redo=bool(state['future']),
                        foreground=int((values == 1).sum()), ignored=int((values == 255).sum()),
                        protected=int(source['protected'].sum()), metadata=self.index[identity])

    def mask(self, identity, original=REVIEW_DATA_DEFAULT_ORIGINAL):
        with self.lock:
            source = self.source(identity, False)
            if original:
                return source['mask']
            return geometry.semantic(self.state(identity)['annotations'], source['shape'])

    def update(self, identity, request):
        with self.lock:
            state = self.state(identity)
            if request.get('version') != state['version']:
                raise ValueError('This tile changed in another tab. Reload it before editing.')
            before = snapshot(state)
            kind = request.get('kind')
            if kind in ('undo', 'redo'):
                origin = state['past'] if kind == 'undo' else state['future']
                destination = state['future'] if kind == 'undo' else state['past']
                if origin:
                    destination.append(before)
                    state.update(origin.pop())
            else:
                if kind == 'decision':
                    if request.get('status') not in ('pending', 'reviewed', 'rejected'):
                        raise ValueError('Unknown review decision.')
                    state['status'] = request['status']
                elif kind == 'note':
                    state['note'] = str(request.get('note', ''))[:10000]
                elif kind == 'restore':
                    state['annotations'] = deepcopy(self.source(identity)['annotations'])
                    state['status'] = 'pending'
                else:
                    source = self.source(identity)
                    state['annotations'], _ = geometry.apply(state['annotations'], source['shape'], request,
                                                             source['protected'])
                    state['status'] = 'pending'
                if snapshot(state) != before:
                    state['past'].append(before)
                    state['past'] = state['past'][-40:]
                    state['future'] = []
            if snapshot(state) != before:
                state['version'] += 1
                state['changed'] = self.changed(identity, state)
                state['updated'] = stamp()
                atomic_json(self.work / 'tiles' / (identity + '.json'), state)
                self.saved[identity] = state
                self.revision += 1
            return self.tile(identity)

    def save_session(self, value):
        with self.lock:
            self.session = {key: value[key] for key in ('active', 'bridge', 'filter', 'search') if key in value}
            atomic_json(self.work / 'session.json', self.session)

    def start_export(self, mode=REVIEW_DATA_PARAM_START_EXPORT_MODE):
        if mode not in ('all', 'reviewed'):
            raise ValueError('Choose all kept tiles or reviewed tiles only.')
        with self.lock:
            if self.export_job['status'] == 'running':
                raise ValueError('An export is already running.')
            if sha(self.manifest_path) != self.source_hash:
                raise ValueError('C manifest changed. Export blocked.')
            states = {identity: snapshot(state) | dict(version=state['version'], changed=state['changed'])
                      for identity, state in self.saved.items()}
            selected = [row for row in self.rows if states.get(row['numeric_id'], {}).get('status', 'pending')
                        in (('pending', 'reviewed') if mode == 'all' else ('reviewed',))]
            if not selected:
                raise ValueError('There are no kept tiles in this export selection.')
            self.export_job = dict(status='running', completed=0, total=len(selected),
                                   started=stamp(), mode=mode, revision=self.revision, output=str(self.output))
            Thread(target=self._export, args=(selected, states, deepcopy(self.export_job)), daemon=True).start()
            return deepcopy(self.export_job)

    def _export(self, selected, states, job):
        stage = self.output.with_name(self.output.name + '.staging-' + uuid4().hex[:12])
        # All directory renames below are checked within the selected Meta root.
        if stage.parent.resolve() != self.root.parent:
            raise ValueError('Invalid staging path.')
        try:
            if self.output.exists():
                marker = self.output / 'review-export.json'
                if not marker.is_file() or json.loads(marker.read_text(encoding='utf-8')).get('schema') != EXPORT_SCHEMA:
                    raise ValueError('D already exists and was not created by this reviewer. Choose another --output.')
            for kind in ('images', 'labels', 'masks'):
                (stage / 'valid' / kind).mkdir(parents=True)
            manifest_rows = []
            csv_rows = []
            linked = 0
            for number, row in enumerate(selected, 1):
                identity = row['numeric_id']
                state = states.get(identity)
                source = self.source(identity, False)
                items = state['annotations'] if state is not None else source['annotations']
                values = geometry.semantic(items, source['shape'])
                geometry.validate([item['row'] for item in items], source['shape'])
                status = state['status'] if state else 'pending'
                files = {}
                hashes = {}
                for kind, suffix in (('images', '.png'), ('labels', '.txt'), ('masks', '.png')):
                    target = stage / 'valid' / kind / (identity + suffix)
                    original = self.source_path(row, kind)
                    if kind == 'images':
                        try:
                            os.link(original, target)
                            linked += 1
                        except OSError:
                            shutil.copy2(original, target)
                        # RGB is unedited. Reuse C's recorded digest; image data is
                        # verified on interactive open, not rehashed across GBs here.
                        hashes[kind] = row['sha256'][kind]
                    elif state is None or not state['changed']:
                        shutil.copy2(original, target)
                        hashes[kind] = row['sha256'][kind]
                    else:
                        target.write_bytes(label_text(items).encode('utf-8') if kind == 'labels' else png(values))
                        hashes[kind] = sha(target)
                    files[kind] = self.output.relative_to(self.release).as_posix() + '/valid/' + kind + '/' + target.name
                foreground = sum(geometry.class_id(item) == 0 for item in items)
                ignored = sum(geometry.class_id(item) == 255 for item in items)
                manifest_rows.append(dict(row, variant='D', files=files, sha256=hashes,
                    foreground_pixels=int((values == 1).sum()), ignored_pixels=int((values == 255).sum()),
                    polygons=foreground, ignored_polygons=ignored,
                    vertices=sum((len(item['row'].split()) - 1) // 2 for item in items if geometry.class_id(item) == 0),
                    review_status=status, reviewed=bool(status == 'reviewed'),
                    edited=bool(state and state['changed']), annotation_provenance='crop-local manual review of C'))
                index = dict(self.index[identity])
                for kind, column in (('images', 'image'), ('labels', 'label'), ('masks', 'mask')):
                    index[column] = 'valid/' + kind + '/' + identity + ('.txt' if kind == 'labels' else '.png')
                index.update(dataset='D', foreground_pixels=int((values == 1).sum()),
                             polygon_count=foreground, vertex_count=manifest_rows[-1]['vertices'],
                             ignored_pixels=int((values == 255).sum()), ignored_polygon_count=ignored,
                             review_status=status, edited=bool(state and state['changed']),
                             review_note=state['note'] if state else '')
                csv_rows.append(index)
                with self.lock:
                    self.export_job.update(completed=number, current=identity)
            index_path = stage / 'image_index.csv'
            with index_path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
                writer.writeheader()
                writer.writerows(csv_rows)
            counts = Counter(states.get(row['numeric_id'], {}).get('status', 'pending') for row in self.rows)
            shared = {split: dict(dataset='C', images=str(self.root / split / 'images'),
                                  masks=str(self.root / split / 'masks'), count=self.manifest['counts'].get(split, REVIEW_DATA_DEFAULT_COUNT))
                      for split in ('train', 'test')}
            metadata = dict(schema=EXPORT_SCHEMA, status='complete' if not counts['pending'] else 'draft',
                source=str(self.root), source_manifest_sha256=self.source_hash, created=stamp(),
                export_mode=job['mode'], review_revision=job['revision'], review_counts=dict(counts),
                exported=len(selected), rejected_ids=[row['numeric_id'] for row in self.rows
                    if states.get(row['numeric_id'], {}).get('status') == 'rejected'],
                image_storage=dict(hardlinks=linked, copies=len(selected) - linked,
                    hashes='Inherited from frozen C manifest; RGB checked on interactive open.'),
                mask_policy='0 background, 1 damage, 255 ignore; exact YOLO rasterization; holes preserved',
                negative_tiles='Kept if reviewed; exclude a tile explicitly to omit it.',
                edit_scope='2D crop only; frozen RGB and split ownership; no 3D or cross-view propagation',
                blackout_policy='C pixels that are both RGB black and ignored remain ignored',
                instance_provenance='Source groups retained for traceability; manual additions have crop-local ownership',
                work=str(self.work))
            atomic_json(stage / 'review-export.json', metadata)
            atomic_json(stage / 'manifest.json', dict(schema=EXPORT_SCHEMA, status=metadata['status'],
                export_contract='manual-validation-review.v1', tiles=manifest_rows,
                counts=dict(train=0, valid=len(selected), test=0),
                effective_counts=dict(train=shared['train']['count'], valid=len(selected), test=shared['test']['count']),
                shared_splits=shared, class_ids=[0, 255], trainable_class_ids=[0], mask_values=[0, 1, 255],
                validation_mask_values=[0, 1, 255], image_index='image_index.csv', image_index_sha256=sha(index_path),
                review=metadata))
            import yaml
            config = dict(path=str(self.output), train=str(self.root / 'train' / 'images'),
                          val='valid/images', test=str(self.root / 'test' / 'images'),
                          names={0: 'Delamination', 255: 'ignored'}, trainable_class_ids=[0],
                          ignore_index=255, ignored_label_id=255, val_masks='valid/masks', validation_dataset='D')
            (stage / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            (stage / 'README.txt').write_text(
                'Dataset D: manually reviewed C validation.\n'
                'Open dataset.yaml to use C training/test and D validation.\n'
                'RGB is linked to frozen C when possible. Labels and masks are separate files.\n'
                'Unreviewed crops are preserved in all-kept exports; see review-export.json.\n'
                'Rejected crops are omitted. Accepted background-only crops are retained.\n'
                'All edits are crop-local; source groups are provenance, not revised 3D identities.\n', encoding='utf-8')
            backup = None
            if self.output.exists():
                backup = self.work / 'previous_exports' / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:8])
                backup = backup.resolve()
                if not backup.is_relative_to(self.work) or self.output.resolve().parent != self.root.parent:
                    raise ValueError('Invalid export backup path.')
                backup.parent.mkdir(parents=True, exist_ok=True)
                self.output.rename(backup)
            try:
                stage.rename(self.output)
            except BaseException:
                if backup is not None and not self.output.exists():
                    backup.rename(self.output)
                raise
            with self.lock:
                self.export_job.update(status='complete', completed=len(selected), finished=stamp(),
                                       dataset_status=metadata['status'], backup=str(backup) if backup else None)
        except Exception as error:
            # Preserve failed staging artifacts for inspection; never delete C or
            # the previous D as part of error recovery.
            with self.lock:
                self.export_job.update(status='error', error=str(error), staging=str(stage))
