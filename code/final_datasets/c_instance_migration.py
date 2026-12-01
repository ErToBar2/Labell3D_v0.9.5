"""Resumable C instance-ownership hotfix; archive withdrawn triplets outside C.

Run with the frozen runtime: python -m final_datasets.c_instance_migration --workers 4
Fresh export and migration use the same c_ignore.annotations implementation.
"""
import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import psutil
from PIL import Image

from . import ROOT, APP, VARIANTS, pipeline_implementation
from .c_ignore import POLICY, annotations, split_rows
from .clean_export import CleanWorker, CONTRACT, dataset_yaml, file_identity, validate_record, verify_release
from .clean_labels import rasterize
from .instance_context import group_rows, instances
from .instance_semantics import SemanticConflict
from .exporter import digest, inputs_signature
from project import atomic_json, read_json, sha

# Sampling and execution defaults.
C_INSTANCE_MIGRATION_PARAM_MAIN_WORKERS = 4


# Module parameters. Explicit configuration overrides take precedence.
C_INSTANCE_MIGRATION_DEFAULT_HARDLINK = False
C_INSTANCE_MIGRATION_MAIN_ABS_PSUTIL_PROCESS_PREVIOUS_PID_CREATE_TIME_PREVIOUS_CREATEDAT_THRESHOLD = 2


_WORKERS = {}


def backup(source, destination, hardlink=C_INSTANCE_MIGRATION_DEFAULT_HARDLINK):
    source, destination = Path(source), Path(destination)
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        if hardlink:
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
        else:
            shutil.copy2(source, destination)


def _atomic_text(path, text):
    temporary = path.with_suffix('.instance.writing.txt')
    temporary.write_bytes(text.encode('utf-8'))
    os.replace(temporary, path)


def _atomic_png(path, values):
    temporary = path.with_suffix('.instance.writing.png')
    Image.fromarray(values).save(temporary, format='PNG')
    os.replace(temporary, path)


def withdraw(output, history, row):
    """Move only this C triplet, with restart-safe path and content checks."""
    output, history = Path(output).resolve(), Path(history).resolve()
    allowed = (output/'Meta'/VARIANTS['C']).resolve()
    for relative in row['files'].values():
        source = output/relative
        target = history/'withdrawn'/relative
        if not source.resolve().is_relative_to(allowed) or not target.resolve().is_relative_to(history):
            raise RuntimeError('Unsafe C withdrawal path: ' + relative)
        if source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if sha(target) != sha(source):
                    raise RuntimeError('Conflicting withdrawn artifact: ' + relative)
                source.unlink()
            else:
                source.replace(target)
        elif not target.exists():
            raise RuntimeError('Missing active and archived C artifact: ' + relative)


def prepare_tile(output, worker, frame, record, row, observations, blackout, labels):
    """Prepare a single candidate in memory; no files or checkpoints are changed."""
    output = Path(output)
    shape = row['height'], row['width']
    positives = split_rows(labels)[0]
    if not rasterize(positives, shape).any():
        raise SemanticConflict('No actual class-0 damage remains')
    baseline = next(item for item in record['tiles']['B'] if item['tile_id'] == row['tile_id'])
    b_labels, b_mask = output/baseline['files']['labels'], output/baseline['files']['masks']
    if sha(b_labels) != baseline['sha256']['labels'] or sha(b_mask) != baseline['sha256']['masks']:
        raise RuntimeError('B annotation changed')
    per_group = group_rows(baseline, b_labels.read_text().splitlines())
    authored = {worker.aliases[rid] for (source, _), rid in worker.sources.items() if source == frame['camera_id']}
    owned = instances(observations, worker.plan, frame['role'], row, per_group, positives, authored)
    with Image.open(b_mask) as image:
        b_foreground = np.asarray(image) == 1
    x, y = row['x'], row['y']
    return annotations(positives, owned, worker.relations,
                       blackout[y:y+shape[0], x:x+shape[1]], b_foreground, per_group)


def upgrade_camera(output, bridge, frame, worker, history):
    output, history = Path(output), Path(history)
    checkpoint = output/'_audit'/bridge/'phases/BC/cameras'/(frame['unit_id']+'.json')
    current = read_json(checkpoint)
    if current.get('instance_migration', {}).get('policy') == POLICY['revision']:
        validate_record(output, current, variants={'C'})
        return current['instance_migration']['totals']
    original = history/'cameras'/bridge/(frame['unit_id']+'.json')
    if not original.exists():
        # Commit all originals before changing any active file. RGB backup shares
        # immutable bytes; labels/masks are independent copies, replaced atomically.
        for row in current['tiles']['C']:
            for kind, relative in row['files'].items():
                source, target = output/relative, history/'artifacts'/relative
                if sha(source) != row['sha256'][kind]:
                    raise RuntimeError('Original C artifact changed: ' + relative)
                backup(source, target, hardlink=kind == 'images')
                if sha(target) != row['sha256'][kind]:
                    raise RuntimeError('C backup does not match checkpoint')
        atomic_json(original, current)
    before = read_json(original)
    record = deepcopy(before)
    observations, shape, fingerprint, _ = worker.observations(frame)
    if fingerprint != before['raw_capture_sha256']:
        raise RuntimeError('Raw provenance changed')
    guard = worker.phase/'guards'/(frame['unit_id']+'.forbidden.png')
    if sha(guard) != before['guard_sha256']:
        raise RuntimeError('Split blackout provenance changed')
    with Image.open(guard) as image:
        blackout = np.asarray(image) > 0
    if blackout.shape != tuple(shape):
        raise RuntimeError('Split blackout dimensions changed')
    totals = dict(cameras=1, original_crops=len(before['tiles']['C']), crops=0,
                  withdrawn=0, no_actual_damage=0, unresolved_identity=0, partial_instance=0,
                  vector_conflict=0, ignored_pixels=0, ignored_polygons=0,
                  redundant_polygons_removed=0, authored_overrides=0, removed_old_ignore_pixels=0)
    published, diagnostics = [], []
    for row in record['tiles']['C']:
        saved = {kind: history/'artifacts'/relative for kind, relative in row['files'].items()}
        for kind, path in saved.items():
            if sha(path) != row['sha256'][kind]:
                raise RuntimeError('Original C backup changed')
        labels = saved['labels'].read_text().splitlines()
        with Image.open(saved['masks']) as image:
            old_mask = np.asarray(image)
        try:
            lines, semantic, counts = prepare_tile(output, worker, frame, before, row, observations, blackout, labels)
        except SemanticConflict as error:
            reason = str(error)
            category = ('no_actual_damage' if reason.startswith('No actual') else
                        'unresolved_identity' if 'both class 0 and 255' in reason else
                        'partial_instance' if 'Partial class decision' in reason else 'vector_conflict')
            withdraw(output, history, row)
            totals['withdrawn'] += 1
            totals[category] += 1
            omission = dict(variant='C', tile_id=row['tile_id'], reason=reason,
                            category=category, review_required=category != 'no_actual_damage',
                            archived_triplet=str(history/'withdrawn'), policy=POLICY['revision'])
            record.setdefault('omissions', []).append(omission)
            diagnostics.append(dict(status='withdrawn', **omission))
            continue
        if not np.array_equal(semantic == 1, old_mask == 1):
            raise RuntimeError('Hotfix would change frozen C foreground')
        _atomic_text(output/row['files']['labels'], ''.join(line+'\n' for line in lines))
        if not np.array_equal(semantic, old_mask):
            _atomic_png(output/row['files']['masks'], semantic)
        row.update(counts)
        row['polygons'] = len(split_rows(lines)[0])
        row['vertices'] = sum((len(line.split())-1)//2 for line in split_rows(lines)[0])
        for kind, relative in row['files'].items():
            path = output/relative
            row['sha256'][kind] = sha(path)
            row['file_identity'][kind] = file_identity(path)
        if row['sha256']['images'] != sha(saved['images']):
            raise RuntimeError('C RGB changed')
        published.append(row)
        totals['crops'] += 1
        totals['ignored_pixels'] += counts['ignored_pixels']
        totals['ignored_polygons'] += counts['ignored_polygons']
        totals['redundant_polygons_removed'] += len(counts['redundant_polygons_removed'])
        totals['authored_overrides'] += len(counts['instance_ownership']['authored_projection_overrides'])
        totals['removed_old_ignore_pixels'] += int(((old_mask == 255) & (semantic != 255)).sum())
        diagnostics.append(dict(status='published', tile_id=row['tile_id'],
                                foreground_and_RGB_preserved=True, **counts))
    record['tiles']['C'] = published
    if record['tiles']['B'] != before['tiles']['B']:
        raise RuntimeError('B checkpoint was changed')
    record.update(export_contract=CONTRACT, ignore_annotation_policy=POLICY,
        instance_migration=dict(policy=POLICY['revision'], original_checkpoint=str(original),
            original_checkpoint_sha256=sha(original), totals=totals, completedAt=time.time()))
    validate_record(output, record, variants={'C'})
    atomic_json(history/'results'/bridge/(frame['unit_id']+'.json'), dict(totals=totals, tiles=diagnostics))
    atomic_json(checkpoint, record)
    return totals


def process_camera(task):
    output, bridge, frame, history = task
    cv2.setNumThreads(1)
    if bridge not in _WORKERS:
        state = Path(output)/'_audit'/bridge
        frozen = read_json(state/'inputs.json')
        _WORKERS[bridge] = CleanWorker(frozen['job'], state, frozen['signature'])
    return upgrade_camera(output, bridge, frame, _WORKERS[bridge], history)


def write_withdrawn_index(history, tasks):
    path = history/'withdrawn.csv'
    fields = ['bridge', 'role', 'tile_id', 'category', 'reason', 'review_required']
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for _, bridge, frame, _ in tasks:
            result = read_json(history/'results'/bridge/(frame['unit_id']+'.json'))
            for tile in result['tiles']:
                if tile['status'] == 'withdrawn':
                    writer.writerow(dict(bridge=bridge, role=frame['role'],
                        **{key: tile[key] for key in fields[2:]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'manifests/final-datasets.json')
    parser.add_argument('--workers', type=int, default=C_INSTANCE_MIGRATION_PARAM_MAIN_WORKERS)
    parser.add_argument('--history', type=Path, default=ROOT/'reports/c_instance_owned_hotfix_20261024')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    config, history = read_json(args.config), args.history.resolve()
    output = Path(config['output'])
    if APP != (ROOT/config['pipeline_runtime']).resolve() or pipeline_implementation() != config['pipeline_implementation']:
        raise RuntimeError('Select the original frozen dependency runtime with FINAL_DATASET_APP')
    lock = output/'controller.lock'
    if lock.exists():
        previous = read_json(lock)
        if psutil.pid_exists(previous['pid']) and abs(psutil.Process(previous['pid']).create_time()-previous['createdAt']) < C_INSTANCE_MIGRATION_MAIN_ABS_PSUTIL_PROCESS_PREVIOUS_PID_CREATE_TIME_PREVIOUS_CREATEDAT_THRESHOLD:
            raise RuntimeError('Dataset controller is running')
    atomic_json(lock, dict(pid=os.getpid(), createdAt=psutil.Process().create_time()))
    def progress(stage, status='migrating', **details):
        value = dict(stage=stage, status=status, pid=os.getpid(), updatedAt=time.time(), variant='C', **details)
        atomic_json(history/'progress.json', value)
        atomic_json(output/'progress.json', value)
        print(stage, details, flush=True)
    try:
        backup(args.config, history/'release-before.json')
        for variant in ('B', 'C'):
            for name in ('manifest.json', 'dataset.yaml', 'image_index.csv', 'README.txt'):
                source = output/'Meta'/VARIANTS[variant]/name
                if source.exists():
                    backup(source, history/'metadata/Meta'/VARIANTS[variant]/name)
        tasks = []
        progress('Validate frozen inputs and inventory')
        for bridge in config['jobs']:
            state = output/'_audit'/bridge
            frozen = read_json(state/'inputs.json')
            backup(state/'inputs.json', history/'metadata'/bridge/'inputs.json')
            backup(state/'phases/BC/complete.json', history/'metadata'/bridge/'complete.json')
            if frozen['inputs'] != inputs_signature(Path(frozen['job'])):
                raise RuntimeError('Frozen source changed: ' + bridge)
            if read_json(state/'split-integrity.json') != {name: sha(state/name) for name in ('plan.json', 'frames.json')}:
                raise RuntimeError('Frozen split changed: ' + bridge)
            frames = {r['unit_id']: r for r in read_json(state/'frames.json') if r['role'] != 'unused' and not r.get('uncalibrated')}
            paths = sorted((state/'phases/BC/cameras').glob('*.json'))
            if {path.stem for path in paths} != set(frames):
                raise RuntimeError('Camera inventory mismatch: ' + bridge)
            for path in paths:
                current = read_json(path)
                if current['tiles']['C'] or (history/'cameras'/bridge/path.name).exists():
                    tasks.append((str(output), bridge, frames[path.stem], str(history)))
            progress('Frozen bridge validated', bridge=bridge, cameras=len(paths), tasks=len(tasks))
        totals = Counter()
        pool = ProcessPoolExecutor(max_workers=args.workers)
        futures = []
        try:
            futures = [pool.submit(process_camera, task) for task in tasks]
            for future in as_completed(futures):
                totals.update(future.result())
                if totals['cameras'] % 25 == 0 or totals['cameras'] == len(tasks):
                    progress('Hotfix C instance ownership and contours', total=len(tasks), **dict(totals))
        except BaseException:
            # Finish active camera transactions, but do not silently execute the
            # entire pending queue after a failed future stops progress collection.
            for future in futures:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
        updated = deepcopy(config)
        write_withdrawn_index(history, tasks)
        updated.update(export_contract=CONTRACT, ignore_annotation_policy=POLICY,
                       label_class_ids={'B': [0], 'C': [0, 255]}, class_ids=[0, 255], trainable_class_ids=[0])
        updated['export_implementation'] = {path.relative_to(ROOT).as_posix(): sha(path) for path in (ROOT/'code/final_datasets').glob('*.py')}
        for name in ('Start Final Dataset Export.ps1', config['specification']):
            updated['export_implementation'][name] = sha(ROOT/name)
        for bridge in config['jobs']:
            state = output/'_audit'/bridge
            frozen = read_json(state/'inputs.json')
            compatible = sorted({frozen['signature'], *frozen.get('compatible_signatures', [])})
            signature = digest(dict(inputs=frozen['inputs'], release=updated, job=frozen['job']))
            atomic_json(state/'inputs.json', dict(signature=signature, inputs=frozen['inputs'], job=frozen['job'], release=updated,
                compatible_signatures=compatible, compatibility_evidence=str(history/'metadata'/bridge/'inputs.json')))
            counts = {v: Counter() for v in ('B', 'C')}
            for path in (state/'phases/BC/cameras').glob('*.json'):
                rec = read_json(path)
                for variant in counts:
                    counts[variant][rec['role']] += len(rec['tiles'][variant])
            summary = read_json(state/'phases/BC/complete.json')
            summary.update(export_contract=CONTRACT, ignore_annotation_policy=POLICY, instance_migration=str(history),
                input_signature=signature, tiles={v: sum(c.values()) for v, c in counts.items()},
                split_tiles={v: dict(c) for v, c in counts.items()})
            atomic_json(state/'phases/BC/complete.json', summary)
        atomic_json(args.config, updated)
        atomic_json(history/'release-after.json', updated)
        for variant in ('B', 'C'):
            root = output/'Meta'/VARIANTS[variant]
            dataset_yaml(root)
            (root/'README.txt').write_text((ROOT/updated['specification']).read_text(encoding='utf-8'), encoding='utf-8')
        counts = verify_release(output, updated, progress, workers=args.workers)
        atomic_json(history/'complete.json', dict(status='verified', counts=counts, totals=dict(totals), policy=POLICY,
            surviving_C_foreground_and_RGB_preserved=True, B_unchanged=True, no_empty_C_crops=True,
            completedAt=time.time()))
        progress('C hotfix and full release verified', 'complete', tiles=counts, **dict(totals))
    except Exception as error:
        progress(str(error), 'failed')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
