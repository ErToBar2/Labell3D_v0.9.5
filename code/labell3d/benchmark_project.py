"""Run the BR-05 surface benchmark workflow in a portable workspace."""

import csv
import json
from pathlib import Path
import re
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from .api import DEFAULT_PROCESSING, empty_workspace
from .benchmark3d import MESH_SHA256, export_job, file_digest
from .benchmark_inputs import prepare_masks
from .benchmark_progress import InputProgress
from .benchmark_submission import MAX_UPLOAD_BYTES, bundle, embedded_frames, mask_folder, pack, workspace_submission
from .runtime import APP
from project import Project, camera_rows, read_json, resolve_images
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


def _input_folder(path, flag, label, check, prompt=False, *, validate=None):
    """Retry invalid user paths before there is a project or a running worker."""
    interactive = sys.stdin and sys.stdin.isatty()
    while True:
        try:
            missing = check(path)
            if missing:
                raise ValueError(f'Missing {missing}.')
            if not (prompt and interactive):
                return validate(path) if validate else path
            print(f'  Found {path}', flush=True)
            action = 'use this path'
        except (ValueError, OSError, BadZipFile, csv.Error, NotImplementedError) as error:
            message = f'{label}: {path}\n{error}'
            if not interactive:
                raise ValueError(f'{message} Specify {flag} "path to {label}".') from error
            print(f'\n{message}', flush=True)
            action = 'cancel'
        try:
            choice = input(f'Paste the {label} path ({flag}), or press Enter to {action}: ').strip()
        except EOFError:
            choice = ''
        if not choice:
            if action == 'cancel':
                raise ValueError('Cancelled before starting a job.')
        else:
            path = Path(choice.strip("'\"")).expanduser().resolve()
        prompt = False


def _check_bridge(bridge, project):
    """Use the projector's own photo bindings and calibration reader, without starting a job."""
    from annotation_reprojection.inputs import load_cameras
    images = bridge / '1_images'
    camera_csv = bridge / '2_cameras' / 'cameras.csv'
    mesh = bridge / '3_model' / BR05_MESH
    assets = {name: str(path.resolve()) for name, path in
              (('camera_csv', camera_csv), ('image_root', images), ('mesh_obj', mesh))}
    if project and any(project.get(name) != path for name, path in assets.items()):
        raise ValueError('Select the original BR-05 folder for this project or start in another workspace.')
    progress = InputProgress()
    rows = camera_rows(camera_csv)
    expected = {frame['frame_id']: frame['size'] for frame in json.loads(embedded_frames())['frames']}
    if len(rows) != len(expected):
        raise ValueError(f'Found {len(rows):,} cameras. Use the complete {len(expected):,}-row BR-05 cameras.csv.')
    progress("Checking bridge files", 1, 4)
    report = resolve_images(camera_csv, images)
    for problem in ('missing', 'ambiguous'):
        if names := report[problem]:
            raise ValueError(f'{len(names):,} {problem} photographs in 1_images, including {names[0]}. '
                             'Extract both BR-05 parts together.')
    for row in rows:
        stem = Path(row['#name'].replace('\\', '/')).stem
        if stem not in expected or [row.get('height'), row.get('width')] != list(map(str, expected[stem])):
            raise ValueError(f'Unexpected camera or image dimensions for {stem} in cameras.csv.')
        photo = Path(report['bindings'][stem])
        if photo.stem.casefold() != stem.casefold() or not photo.stat().st_size:
            raise ValueError(f'Expected an original photograph for {stem} in 1_images.')
        row['labell3d_image_binding'] = str(photo)
    progress("Checking bridge files", 2, 4)
    # Bind relative paths exactly as the projector will, without touching the supplied CSV.
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'cameras.csv'
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        try:
            load_cameras(path, images)
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f'Check camera calibration in {camera_csv}. {error}') from error
    progress("Checking bridge files", 3, 4)
    if file_digest(mesh) != MESH_SHA256:
        raise ValueError(f'Use the original BR-05 mesh. The file differs from the benchmark mesh at {mesh}.')
    progress("Checking bridge files", 4, 4)
    print(f'  Verified {len(rows):,} registered photographs, camera calibration and the BR-05 mesh.', flush=True)
    return assets


def _show_layout(root):
    print(f"""
Expected workspace
{root}
|-- BR-05/
|   |-- 1_images/    ({BR05_CAMERA_COUNT:,} registered photographs)
|   |-- 2_cameras/cameras.csv
|   +-- 3_model/{BR05_MESH}
|-- masks/  or  masks.zip    (one PNG per predicted view)
|-- {workspace_submission(root, '2d').name}    (alternative input)
+-- {workspace_submission(root, '3d').name}    (output)

Choose one mask source. Prediction/masks and other drives are supported too.
Omitted predictions count as empty. Keep the original BR-05 photographs together.
""", flush=True)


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
        prompt = False

    _show_layout(root)
    state = State()
    saved_assets = None
    if (folder / 'project.labell3d.json').is_file():
        # Project() resolves the linked photographs on construction. Check missing links first.
        stored = read_json(folder / 'project.labell3d.json')['assets']
        saved_assets = {k: str((folder / v).resolve()) for k, v in stored.items() if v}
        if bridge is None:
            bridge = Path(saved_assets['image_root']).parent
    elif resume:
        raise ValueError('No saved BR-05 benchmark project exists to resume.')

    assets = _input_folder(bridge.expanduser().resolve() if bridge else root / 'BR-05',
                           '--bridge', 'BR-05 folder', _missing_bridge_files, prompt,
                           validate=lambda path: _check_bridge(path, saved_assets))
    if saved_assets:
        state.project = Project(folder)
        state.adopt_worker()
        if state.process and state.process.poll() is None:
            raise ValueError('A job is already running in this project.')
    if masks is None:
        candidates = (root / 'masks', root / 'masks.zip', output / 'masks',
                      workspace_submission(root, '2d'), root / 'br05-2d.zip')
        masks = next((path for path in candidates if not _missing_masks(path)), candidates[0])

    def check_masks(source):
        if resume and saved.resolve() != source.resolve():
            raise ValueError(f'Restore the original masks in {saved} to resume this job.')
        print(f'Checking predictions in {source}...', flush=True)
        return prepare_masks(source, output, progress=InputProgress(), require_original=bool(resume))

    masks, scores = _input_folder(masks.expanduser().resolve(),
                                  '--masks', 'mask folder or ZIP', _missing_masks, prompt, validate=check_masks)
    print(f"\nReady to project\n  Dataset   {Path(assets['image_root']).parent}\n  Masks     {masks}"
          f"\n  3D ZIP    {workspace_submission(root, '3d')}", flush=True)

    if resume:
        state.launch(job)
        if status := wait(state, resume):
            return status
    else:
        if state.project is None:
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


def _keep_previous(path):
    """Keep earlier submissions if the same workspace is used for several runs."""
    if not path.is_file():
        return
    history = path.parent / 'Prediction' / 'submission-history'
    history.mkdir(parents=True, exist_ok=True)
    prior = history / f'{path.stem}-{file_digest(path)[:12]}.zip'
    if not prior.exists():
        copyfile(path, prior)
        print(f'Previous ZIP saved in {prior}', flush=True)


def _export(folder, job, masks, surface_only):
    root = folder.parents[1]
    destination = workspace_submission(root, '3d')
    print('Writing 3D submission ZIP...', flush=True)
    try:
        _keep_previous(destination)
        surface = export_job(folder, job, destination)
    except (OSError, ValueError) as error:
        raise ValueError(f'Projection complete. Export failed: {error}\n'
                         f'Keep {job}. Retry export with --resume {job.name} --surface-only.') from error
    print(f"3D submission ready\n  {surface}", flush=True)
    if (folder / 'project.labell3d.json').is_file():
        starter = APP.parents[1] / 'Start Labell3d.bat'
        command = ('python Submit3D.py --review' if (root / 'Submit3D.py').is_file()
                   else f'& "{starter}" --project "{folder}"')
        print(f"To review a saved job, run this in the workspace and choose Process.\n  {command}", flush=True)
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
    image = workspace_submission(root, '2d')
    _keep_previous(image)
    print('Packaging the original 2D masks…', flush=True)
    progress = InputProgress()
    pack(APP / 'br05-frames.json', masks, image, expected_hashes=expected_hashes,
         progress=lambda count, total: progress('Writing 2D ZIP', count, total))
    print(f'2D-only ZIP: {image}', flush=True)
    if image.stat().st_size + surface.stat().st_size + 256 > MAX_UPLOAD_BYTES:
        print('Upload the two ZIPs together. A combined file would exceed 32 MiB.', flush=True)
        return 0
    combined = bundle(image, surface, job / 'BR-05-combined-submission.zip',
                      frame_list=APP / 'br05-frames.json')
    print(f'Combined 2D and 3D ZIP: {combined}', flush=True)
    return 0
