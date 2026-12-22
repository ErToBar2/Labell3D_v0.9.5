"""Run the BR-05 surface benchmark workflow in a portable workspace."""

import json
from pathlib import Path
import re
import sys

from .api import DEFAULT_PROCESSING, empty_workspace
from .benchmark3d import MESH_SHA256, export_job, file_digest
from .benchmark_inputs import prepare_masks
from .benchmark_submission import MAX_UPLOAD_BYTES, bundle, mask_folder, pack
from .runtime import APP
from project import Project, camera_rows, read_json
from server import State


BR05_CAMERA_COUNT = 2329
BR05_MESH = 'Pont-DeKennedy_TexturedSimplified_Shifted.obj'


def _missing_bridge_files(folder):
    missing = []
    if not (folder / '1_images').is_dir():
        missing.append('1_images')
    for item in ('2_cameras/cameras.csv', '3_model/' + BR05_MESH):
        if not (folder / item).is_file():
            missing.append(item)
    return ', '.join(missing)


def _missing_masks(path):
    if path.is_file() and path.suffix.casefold() == '.zip':
        return None
    folder = mask_folder(path)
    if not folder.is_dir() or not any(p.is_file() and p.suffix.lower() == '.png' for p in folder.iterdir()):
        return 'a folder of PNG masks, a PNG ZIP or a 2D submission ZIP'


def _input_folder(path, flag, label, check, prompt=False):
    while True:
        missing = check(path)
        interactive = sys.stdin and sys.stdin.isatty()
        if not missing and not (prompt and interactive):
            return path
        if missing:
            message = f'{label}: {path}\nMissing {missing}.'
            if not interactive:
                raise ValueError(f'{message} Specify {flag} "path to {label}".')
            print(message, flush=True)
        else:
            print(f'  Found {path}', flush=True)
        action = 'cancel' if missing else 'use this path'
        try:
            choice = input(f'Paste the {label} path ({flag}), or press Enter to {action}: ').strip()
        except EOFError:
            choice = ''
        if not choice:
            if not missing:
                return path
            raise ValueError('Cancelled before starting a job.')
        path = Path(choice.strip("'\"")).expanduser().resolve()
        prompt = False


def project_submission(workspace, resume, wait, *, surface_only=False, paper_mask_cleanup=False,
                       surface_consensus=False, bridge=None, masks=None, prompt=False):
    root = workspace.expanduser().resolve()
    output = root / 'Prediction'
    folder = output / 'BR-05-project'
    if resume:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', resume):
            raise ValueError('Invalid BR-05 job ID.')
        job = folder / 'jobs' / resume
        if not (job / 'job.json').is_file():
            raise ValueError(f'No saved job {resume} in {folder}. Check --workspace.')
        options = read_json(job / 'job.json')['options']
        saved = Path(options['predictionMasks'])
        if read_json(job / 'status.json')['status'] == 'complete':
            print('Projection already complete. Exporting the saved result only.', flush=True)
            return _export(folder, job, saved, surface_only)
        masks = saved
        if bridge is None:
            assets = read_json(folder / 'project.labell3d.json')['assets']
            bridge = Path(assets['image_root']).parent
        prompt = False

    bridge = _input_folder(bridge.expanduser().resolve() if bridge else root / 'BR-05',
                           '--bridge', 'BR-05 folder', _missing_bridge_files, prompt)
    default = output / 'masks'
    if _missing_masks(default) and (root / 'br05-2d.zip').is_file():
        default = root / 'br05-2d.zip'
    source = _input_folder(masks.expanduser().resolve() if masks else default,
                           '--masks', 'mask folder or ZIP', _missing_masks, prompt)
    images = bridge / '1_images'
    camera_csv = bridge / '2_cameras' / 'cameras.csv'
    mesh = bridge / '3_model' / BR05_MESH
    print(f'  Dataset   {bridge.resolve()}\n  Masks     {source}\n  Output    {output}', flush=True)
    print('Checking BR-05 cameras and original mesh...', flush=True)
    if len(camera_rows(camera_csv)) != BR05_CAMERA_COUNT or file_digest(mesh) != MESH_SHA256:
        raise ValueError(f'Use the complete BR-05 camera CSV and original benchmark mesh in {bridge}.')
    assets = {name: str(path.resolve()) for name, path in
              (('camera_csv', camera_csv), ('image_root', images), ('mesh_obj', mesh))}
    state = State()
    if (folder / 'project.labell3d.json').is_file():
        state.project = Project(folder)
        if any(state.project.data['assets'].get(name) != path for name, path in assets.items()):
            raise ValueError('The saved project uses different BR-05 assets. Point --bridge at the original BR-05 folder or choose a new --workspace.')
    elif resume:
        raise ValueError('No saved BR-05 benchmark project exists to resume.')

    if resume:
        if saved.resolve() != source.resolve():
            raise ValueError(f'Restore the saved masks in {saved} to resume this job.')
        state.adopt_worker()
        if state.process and state.process.poll() is None:
            raise ValueError('A job is already running in this project.')
        state.launch(job)
        if status := wait(state, resume):
            return status
    else:
        print('Preparing masks for projection...', flush=True)
        masks, scores = prepare_masks(source, output)
        if state.project is None:
            print('Linking registered photographs...', flush=True)
            state.project = Project.create(folder, assets, 'BR-05 predictions')
        options = dict(DEFAULT_PROCESSING, source='prediction', bridgeId='BR-05', predictionMasks=str(masks),
                       benchmarkPredictionMasks=True, predictionMaskCleanup=paper_mask_cleanup,
                       predictionSurfaceConsensus={'enabled': surface_consensus})
        if scores and scores.is_dir():
            options['predictionRegionScores'] = str(scores)
        identifier = state.start(options, empty_workspace(options['classId']))['job']
        print(f'BR-05 job {identifier}', flush=True)
        if status := wait(state, identifier):
            return status
        job = state.job(identifier)
    return _export(folder, job, masks, surface_only)


def _export(folder, job, masks, surface_only):
    print('Writing 3D submission ZIP...', flush=True)
    try:
        surface = export_job(folder, job)
    except (OSError, ValueError) as error:
        raise ValueError(f'Projection complete. Export failed: {error}\n'
                         f'Keep {job}. Retry export with --resume {job.name} --surface-only.') from error
    print(f"Project: {folder / 'project.labell3d.json'}\n3D-only ZIP: {surface}", flush=True)
    if surface_only:
        return 0
    inventory = job / 'inputs' / 'predictions.jsonl'
    result = read_json(job / 'result.json')
    if file_digest(inventory) != result.get('input_inventory_sha256'):
        raise ValueError('The saved prediction inventory changed. Start a new projection run.')
    expected_hashes = {}
    with inventory.open('rb') as stream:
        for line in stream:
            record = json.loads(line)
            if record.get('record_type') != 'prediction':
                continue
            camera = record['image_id'].casefold()
            digest = record.get('raw_mask_sha256') or record.get('producer_clean_mask_sha256')
            if camera in expected_hashes or not digest:
                raise ValueError('The saved run does not identify its original PNG masks. Start a new projection run.')
            expected_hashes[camera] = digest
    image = job / 'BR-05-2D-submission.zip'
    print('Packaging the original 2D masks…', flush=True)
    pack(APP / 'br05-frames.json', masks, image, expected_hashes=expected_hashes)
    print(f'2D-only ZIP: {image}', flush=True)
    if image.stat().st_size + surface.stat().st_size + 256 > MAX_UPLOAD_BYTES:
        print('Upload the two ZIPs together. A combined file would exceed 32 MiB.', flush=True)
        return 0
    combined = bundle(image, surface, job / 'BR-05-combined-submission.zip')
    print(f'Combined 2D and 3D ZIP: {combined}', flush=True)
    return 0
