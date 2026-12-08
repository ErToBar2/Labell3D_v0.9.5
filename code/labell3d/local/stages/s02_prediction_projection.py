"""Source mask projection and surface fusion for model predictions.

This branch shares calibrated inputs with the annotation pipeline, while its
evidence remains semantic predictions rather than authored training labels.
"""
from pathlib import Path
import csv
import io
import json

from project import atomic_json, read_json, sha
from .s00_prediction import (stage_prediction, PREDICTION_INVENTORY_SCHEMA,
                             _digest, _require)
from .configuration import dump_yaml
from annotation_reprojection.prediction_surface import SURFACE_CELL_EDGE_M

# Geometry and processing controls for this branch.
MODULE_ORDER = 2
PREDICTION_SURFACE_CELL_EDGE_M = SURFACE_CELL_EDGE_M
PREDICTION_3D_OUTPUT_DIRECTORY = 'processing/predictions'
PREDICTION_GEOMETRY_CONTRACT = 'semantic-predictions.v1'


def load_prediction_inventory(path, cameras, verify_images=False):
    from annotation_reprojection.models import SemanticMaskObservation
    from annotation_reprojection.semantic_predictions import SemanticPredictionInventory
    path = Path(path).resolve(strict=True)
    metadata = None
    observations = []
    registered = {camera.camera_id.casefold(): camera for camera in cameras}
    seen = set()
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            _require(record.get('schema_version') == PREDICTION_INVENTORY_SCHEMA and
                     record.get('observation_role') == 'model_prediction' and record.get('is_ground_truth') is False,
                     'Expected the model prediction inventory')
            if record.get('record_type') == 'metadata':
                _require(metadata is None and not observations, 'Prediction metadata must be first and unique')
                metadata = record
                continue
            _require(metadata is not None and record.get('record_type') == 'prediction', 'Prediction record precedes metadata')
            expected = record.pop('record_sha256')
            _require(_digest(record) == expected, 'Prediction inventory record hash differs')
            _require(record['spec_sha256'] == metadata['spec_sha256'], 'Prediction operating points differ')
            key = record['image_id'].casefold()
            _require(key in registered and key not in seen, 'Unregistered or duplicate prediction camera')
            camera = registered[key]
            _require((camera.width, camera.height) == (record['width'], record['height']), 'Prediction and camera dimensions differ')
            if verify_images:
                _require(camera.image_path and camera.image_path.stat().st_size == record['source_byte_size'] and
                         sha(camera.image_path) == record['source_sha256'], 'Registered source image changed')
            seen.add(key)
            observations.append(SemanticMaskObservation(
                observation_id='prediction_' + expected[:32], source_index=record['source_index'],
                source_camera_id=camera.camera_id, relative_image_path=record['relative_image_path'],
                image_width=camera.width, image_height=camera.height,
                source_sha256=record['source_sha256'], source_byte_size=record['source_byte_size'],
                mask_packbits_sha256=record['mask_packbits_sha256'], positive_pixels=record['positive_pixels'],
                positive_fraction=record['positive_pixels'] / (camera.width * camera.height),
                input_category_id=record['category_id'], class_id=record['class_id'],
                decision_threshold=record['threshold'], segmentation=record['segmentation'], record_sha256=expected,
                confidence_kind=record['confidence_kind'], confidence=None,
                confidence_regions=tuple(record['confidence_regions'])))
    _require(metadata is not None and metadata['source']['image_count'] == len(cameras) and seen == set(registered),
             'Prediction inventory must include every registered camera, including negative images')
    observations.sort(key=lambda item: item.source_index)
    _require([item.source_index for item in observations] == list(range(len(observations))), 'Prediction source indices are not contiguous')
    return SemanticPredictionInventory(path=path, file_sha256=sha(path), metadata=metadata,
                                      observations=tuple(observations), input_category_to_class={1: 0})


def run_prediction_branch(project, job, options, workspace, update):
    from annotation_reprojection.config import load_configuration
    from annotation_reprojection.inputs import load_cameras
    from annotation_reprojection.prediction_pipeline import SemanticPredictionProjectionPipeline
    import yaml

    package = Path(__file__).resolve().parents[2]
    job = Path(job).resolve()
    update('Verify external prediction masks', 2)
    handoff = stage_prediction(project, job, options)
    inputs = job / 'inputs'
    (inputs / 'labels').mkdir(exist_ok=True)
    (inputs / 'images').mkdir(exist_ok=True)
    csv_path = inputs / 'cameras.csv'
    rows = handoff['camera_records']
    fields = list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    encoded = buffer.getvalue().encode('utf-8')
    if csv_path.exists():
        _require(csv_path.read_bytes() == encoded, 'Prediction camera calibration changed. Start a new job')
    else:
        csv_path.write_bytes(encoded)
    paths = dict(mapping_gt_root=str(inputs / 'labels'), camera_csv=str(csv_path),
                 image_root=str(inputs / 'images'), mesh_obj=project.data['assets']['mesh_obj'],
                 output_root=str(project.root), run_root=str(job / 'processing/runs'),
                 cache_root=str(project.root / 'mesh-cache'),
                 production_inputs_complete=True, explicit_input_files=True)
    _require(paths['mesh_obj'], 'Choose a model OBJ before projecting predictions')
    pipeline = yaml.safe_load((package / 'engine/configs/pipeline.yaml').read_text(encoding='utf-8'))
    pipeline.update(project_id=project.data['id'], class_ids=[0], labell3d_geometry_contract=PREDICTION_GEOMETRY_CONTRACT)
    config = job / 'config'
    for name, value in (('paths.yaml', paths), ('pipeline.yaml', pipeline)):
        path = config / name
        if path.exists():
            _require(yaml.safe_load(path.read_text(encoding='utf-8')) == value, 'Prediction geometry configuration changed. Start a new job')
        else:
            dump_yaml(path, value)
    loaded = load_configuration(config / 'paths.yaml', config / 'pipeline.yaml')
    inventory_path = Path(handoff['inventory'])

    class NativePredictionProjection(SemanticPredictionProjectionPipeline):
        engine_schema = 'labell3d_native_semantic_prediction_pipeline_v1'

        def _load_inputs(self, *, verify_masks, verify_images):
            _require(sha(inventory_path) == handoff['inventory_sha256'], 'Prediction handoff inventory changed')
            cameras = load_cameras(loaded.paths.camera_csv, loaded.paths.image_root)
            return cameras, load_prediction_inventory(inventory_path, cameras, verify_images=verify_images)

    update('Project prediction masks and fuse surface support', 30)
    cell_size = float(options.get('predictionSurfaceCellEdgeM', PREDICTION_SURFACE_CELL_EDGE_M))
    prediction = NativePredictionProjection(loaded, predictions=inventory_path,
                                           output_root=job / PREDICTION_3D_OUTPUT_DIRECTORY,
                                           surface_cell_edge_m=cell_size)
    raw_review = prediction.run()
    from annotation_reprojection.prediction_refinement import run as refine_prediction
    update('Reconstruct native footprints and fuse final surface support', 65)
    policy = options.get('predictionSurfaceConsensus')
    if policy is None and options.get('benchmarkPredictionMasks') and 'predictionMaskCleanup' not in options:
        policy = {'enabled': True}  # Preserve older benchmark jobs when resuming.
    review = refine_prediction(raw_review, prediction.output_root / 'refined',
                               policy=policy,
                               workers=int(options.get('predictionRefinementWorkers', 8)))
    result = dict(schema='labell3d.prediction-result.v1', job=job.name,
                  observation_role='model_prediction', is_ground_truth=False,
                  geometryContract=PREDICTION_GEOMETRY_CONTRACT, options=options,
                  prediction2d=dict(folder=handoff['prediction_folder'], producer_contract_sha256=handoff['producer_contract_sha256']),
                  prediction3d=dict(review=str(review.relative_to(project.root)),
                                    rawReview=str(raw_review.relative_to(project.root)),
                                    output=str(review.parent.parent.relative_to(project.root)), surface_cell_edge_m=cell_size),
                  input_inventory_sha256=handoff['inventory_sha256'], registered_cameras=handoff['registered_cameras'],
                  all_registered_cameras_present=True, dataset=None, datasets={},
                  validation=dict(prediction_role_preserved=True, automatic_training_export=False))
    atomic_json(job / 'result.json', result)
    atomic_json(job / 'status.json', dict(status='complete', stage='Prediction inspection complete', percent=100))
    return result
