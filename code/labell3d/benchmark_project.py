"""Run the BR-05 surface benchmark workflow in a portable workspace."""

import json

from .api import DEFAULT_PROCESSING, empty_workspace
from .benchmark3d import MESH_SHA256, export_job, file_digest
from .benchmark_submission import bundle, pack
from .runtime import APP
from project import Project, camera_rows, read_json
from server import State


BR05_CAMERA_COUNT = 2329
BR05_MESH = 'Pont-DeKennedy_TexturedSimplified_Shifted.obj'


def project_submission(workspace, resume, wait, *, surface_only=False, paper_mask_cleanup=False, surface_consensus=False):
    root = workspace.expanduser().resolve()
    bridge = root / 'BR-05'
    images = bridge / '1_images'
    camera_csv = bridge / '2_cameras' / 'cameras.csv'
    mesh = bridge / '3_model' / BR05_MESH
    output = root / 'Prediction'
    masks = output / 'masks'
    scores = output / 'polygons_json'
    if not (images.is_dir() and camera_csv.is_file() and mesh.is_file() and masks.is_dir()):
        raise ValueError('Place the extracted BR-05 data and Prediction/masks in the workspace.')
    if len(camera_rows(camera_csv)) != BR05_CAMERA_COUNT or file_digest(mesh) != MESH_SHA256:
        raise ValueError('Use the complete BR-05 camera CSV and original benchmark mesh.')
    assets = {name: str(path.resolve()) for name, path in
              (('camera_csv', camera_csv), ('image_root', images), ('mesh_obj', mesh))}
    folder = output / 'BR-05-project'
    state = State()
    if (folder / 'project.labell3d.json').is_file():
        state.project = Project(folder)
        if any(state.project.data['assets'].get(name) != path for name, path in assets.items()):
            raise ValueError('The saved benchmark project uses different BR-05 assets.')
    elif resume:
        raise ValueError('No saved BR-05 benchmark project exists to resume.')
    else:
        state.project = Project.create(folder, assets, 'BR-05 predictions')

    if resume:
        job = state.job(resume)
        options = read_json(job / 'job.json')['options']
        if options.get('predictionMasks') != str(masks):
            raise ValueError('Choose a BR-05 job created from this Prediction/masks folder.')
        if read_json(job / 'status.json')['status'] != 'complete':
            state.adopt_worker()
            if state.process and state.process.poll() is None:
                raise ValueError('A job is already running in this project.')
            state.launch(job)
            if status := wait(state, resume):
                return status
    else:
        options = dict(DEFAULT_PROCESSING, source='prediction', bridgeId='BR-05', predictionMasks=str(masks),
                       benchmarkPredictionMasks=True, predictionMaskCleanup=paper_mask_cleanup,
                       predictionSurfaceConsensus={'enabled': surface_consensus})
        if scores.exists():
            options['predictionRegionScores'] = str(scores)
        identifier = state.start(options, empty_workspace(options['classId']))['job']
        print(f'BR-05 job {identifier}', flush=True)
        if status := wait(state, identifier):
            return status
        job = state.job(identifier)

    surface = export_job(folder, job)
    print(f'Project: {state.project.file}\n3D-only ZIP: {surface}', flush=True)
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
    combined = bundle(image, surface, job / 'BR-05-combined-submission.zip')
    print(f'Combined 2D and 3D ZIP: {combined}', flush=True)
    return 0
