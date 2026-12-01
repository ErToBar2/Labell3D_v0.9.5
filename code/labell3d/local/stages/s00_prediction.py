"""Verify externally generated semantic masks and bind them to calibrated photos."""
from pathlib import Path
import hashlib
import io
import json
import math

import cv2
import numpy as np
from PIL import Image
from project import atomic_json, camera_rows, read_json, sha

# Prediction input and interchange settings.
MODULE_ORDER = 0
PREDICTION_SOURCE_NAMES = ('prediction', 'predictions')
PREDICTION_FOREGROUND_CONNECTIVITY = 8
PREDICTION_INPUT_CATEGORY_ID = 1
PREDICTION_ENGINE_CLASS_ID = 0
PREDICTION_INVENTORY_SCHEMA = 'labell3d.prediction-mask-inventory.v1'
PREDICTION_CONFIDENCE_KIND = 'connected_region_mean_raw_model_score'
PREDICTION_INVENTORY_FILENAME = 'predictions.jsonl'
PREDICTION_REQUIRED_EXPORTS = ('SAVE_CLEAN_MASKS', 'EXPORT_JSON')


def is_prediction(options):
    return options.get('source') in PREDICTION_SOURCE_NAMES


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _bound_file(root, relative):
    path = (root / relative).resolve()
    _require(path.is_relative_to(root.resolve()), 'Prediction artifact escapes its output folder')
    return path


def encode_coco_rle(mask):
    """Encode the standard COCO signed differential counts without a dependency."""
    flat = np.asarray(mask, dtype=np.uint8).reshape(-1, order='F')
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.r_[0, boundaries, len(flat)]).tolist()
    if flat[0]:
        counts.insert(0, 0)
    encoded = []
    for index, count in enumerate(counts):
        value = int(count - (counts[index - 2] if index > 2 else 0))
        while True:
            code = value & 0x1f
            value >>= 5
            more = value != (-1 if code & 0x10 else 0)
            encoded.append(chr((code | (0x20 if more else 0)) + 48))
            if not more:
                break
    return dict(size=list(mask.shape), counts=''.join(encoded))


def _confidence_regions(mask, payload):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=PREDICTION_FOREGROUND_CONNECTIVITY)
    geometry = {}
    for index in range(1, count):
        geometry.setdefault(tuple(map(int, stats[index])), []).append(index)
    result = []
    for region in payload['regions']:
        x0, y0, x1, y1 = map(int, region['bbox_xyxy'])
        area = int(region['area_pixels'])
        candidates = geometry.get((x0, y0, x1 - x0, y1 - y0, area), [])
        _require(len(candidates) == 1, 'Prediction region geometry differs from the canonical clean mask')
        index = candidates.pop()
        mean = float(region['mean_confidence'])
        _require(math.isfinite(mean) and 0 <= mean <= 1, 'Invalid parent region confidence')
        result.append(dict(region_id=index, producer_region_id=int(region['region_id']),
                           bbox_xywh=[x0, y0, x1 - x0, y1 - y0], area_pixels=area, mean_confidence=mean))
    _require(len(result) == count - 1 and not any(geometry.values()), 'Prediction region inventory is incomplete')
    return sorted(result, key=lambda row: row['region_id'])


def stage_prediction(project, job, options, workspace=None, progress=None):
    """Import native PNG masks or a completed prediction-results directory."""
    if options.get('predictionConfig'):
        raise ValueError('Run inference in your prediction environment, then set predictionMasks or predictionResults.')
    masks = options.get('predictionMasks')
    results = options.get('predictionResults')
    _require(bool(masks) != bool(results), 'Choose one input: predictionMasks or predictionResults.')
    job = Path(job).resolve()
    root = (project.root / Path(masks or results).expanduser()).resolve()
    if masks:
        return _stage_png_masks(project, job, root)
    document = read_json(root / 'run_contract.json')
    contract, contract_hash = document['contract'], document['contract_sha256']
    _require(_digest(contract) == contract_hash, 'Prediction run contract hash differs')
    inventory = read_json(root / 'input_inventory.json')
    _require(_digest(inventory) == contract['input_inventory_sha256'], 'Prediction input inventory changed')
    summary = read_json(root / 'summary.json')
    _require(summary.get('status') == 'complete' and summary.get('contract_sha256') == contract_hash,
             'Prediction run is not complete for this contract')
    config = contract['configuration']
    for key in PREDICTION_REQUIRED_EXPORTS:
        _require(config['p08_exports'][key], key + ' is required for the prediction handoff')
    _require(config['p06_postprocessing']['FOREGROUND_CONNECTIVITY'] == PREDICTION_FOREGROUND_CONNECTIVITY,
             'The current 3D prediction stage requires 8 connected foreground regions')
    report = project.refresh()
    _require(not report['missing'] and not report['ambiguous'], 'Resolve missing or ambiguous registered camera images before prediction projection')
    cameras = camera_rows(project.data['assets']['camera_csv'])
    images = {}
    for item in inventory['records']:
        key = item['camera_id'].casefold()
        _require(key not in images, 'Duplicate prediction camera identity')
        images[key] = item
    _require(summary['images'] == len(inventory['records']), 'Completed prediction image count differs')
    metadata = dict(schema_version=PREDICTION_INVENTORY_SCHEMA, record_type='metadata',
                    spec_sha256=contract_hash, observation_role='model_prediction', is_ground_truth=False,
                    source=dict(image_count=len(cameras)),
                    model=dict(checkpoint_sha256=contract['checkpoint_sha256'], selected_checkpoint=document['selected_checkpoint']),
                    inference=dict(threshold=config['p06_postprocessing']['PIXEL_PROBABILITY_THRESHOLD'],
                                   postprocessing=config['p06_postprocessing'], tiling=config['p03_tiling']),
                    execution_code=contract['code_sha256'],
                    confidence=dict(kind=PREDICTION_CONFIDENCE_KIND, calibration='uncalibrated', dense_scores_available=False))
    output = [json.dumps(metadata, allow_nan=False)]
    camera_records = []
    for index, camera in enumerate(cameras):
        cid = Path(str(camera['#name']).replace('\\', '/')).stem
        item = images.get(cid.casefold())
        _require(item is not None, 'Missing prediction for registered camera ' + cid)
        source = Path(report['bindings'][cid])
        _require(source.stat().st_size == item['bytes'] and sha(source) == item['sha256'], 'Source photo identity differs for ' + cid)
        _require((int(camera['width']), int(camera['height'])) == (item['width'], item['height']), 'Camera and prediction dimensions differ for ' + cid)
        receipt = read_json(root / 'completed' / (item['image_id'] + '.json'))
        _require(receipt.get('status') == 'complete' and receipt['contract_sha256'] == contract_hash and receipt['source_sha256'] == item['sha256'], 'Invalid prediction completion receipt for ' + cid)
        artifacts = {}
        for artifact in receipt['artifacts']:
            path = _bound_file(root, artifact['path'])
            _require(path.is_file() and path.stat().st_size == artifact['bytes'] and sha(path) == artifact['sha256'], 'Changed prediction artifact ' + str(path))
            artifacts[path.relative_to(root).as_posix()] = path
        folders = config['p08_exports']['ARTIFACT_SUBFOLDERS']
        clean_path = Path(folders['clean.png']) / (item['image_id'] + '.png')
        json_path = Path(folders['polygons.json']) / (item['image_id'] + '.json')
        _require(clean_path.as_posix() in artifacts and json_path.as_posix() in artifacts, 'Prediction receipt omits its canonical mask or geometry')
        with Image.open(artifacts[clean_path.as_posix()]) as image:
            _require(image.mode == '1' and image.size == (item['width'], item['height']), 'Expected the canonical native 1 bit mask')
            mask = np.asarray(image, dtype=bool).copy()
        payload = read_json(artifacts[json_path.as_posix()])
        _require(payload['schema'] == 'ubid3d-prediction-v1' and payload['contract_sha256'] == contract_hash and
                 payload['source_sha256'] == item['sha256'] and payload['camera_id'].casefold() == cid.casefold() and
                 (payload['width'], payload['height']) == (item['width'], item['height']), 'Prediction geometry identity differs')
        _require(payload['postprocessing'] == config['p06_postprocessing'], 'Prediction cleanup settings differ from its run contract')
        positive = int(mask.sum())
        _require(positive == payload['statistics']['clean_foreground_pixels'], 'Prediction mask area differs from its geometry receipt')
        output.append(_prediction_row(index, cid, item, mask, contract_hash,
                                      metadata['inference']['threshold'], PREDICTION_CONFIDENCE_KIND,
                                      _confidence_regions(mask, payload), sha(artifacts[clean_path.as_posix()])))
        camera_records.append(dict(camera, labell3d_image_binding=str(source)))
    return _save_inventory(job, root, output, camera_records, contract_hash,
                           len(images) - len(cameras), PREDICTION_CONFIDENCE_KIND)


def _prediction_row(index, cid, item, mask, contract_hash, threshold, confidence_kind, regions, mask_sha):
    pixels = np.packbits(mask.reshape(-1, order='F'), bitorder='little')
    record = dict(schema_version=PREDICTION_INVENTORY_SCHEMA, record_type='prediction',
                  observation_role='model_prediction', is_ground_truth=False, spec_sha256=contract_hash,
                  source_index=index, image_id=cid, relative_image_path=item['relative_path'],
                  width=item['width'], height=item['height'], source_sha256=item['sha256'],
                  source_byte_size=item['bytes'], category_id=PREDICTION_INPUT_CATEGORY_ID,
                  class_id=PREDICTION_ENGINE_CLASS_ID, threshold=threshold, positive_pixels=int(mask.sum()),
                  mask_packbits_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                  segmentation=encode_coco_rle(mask), confidence_kind=confidence_kind,
                  confidence_regions=regions, producer_clean_mask_sha256=mask_sha)
    record['record_sha256'] = _digest(record)
    return json.dumps(record, allow_nan=False)


def _stage_png_masks(project, job, root):
    _require(root.is_dir(), 'Choose a folder containing one PNG mask per registered camera.')
    by_camera = {}
    for path in root.iterdir():
        if path.is_file() and path.suffix.casefold() == '.png':
            key = path.stem.casefold()
            _require(key not in by_camera, 'Duplicate prediction mask for ' + path.stem)
            by_camera[key] = path

    report = project.refresh()
    _require(not report['missing'] and not report['ambiguous'], 'Resolve missing or ambiguous registered photos.')
    cameras = camera_rows(project.data['assets']['camera_csv'])
    kind = 'unavailable_binary_semantic'
    # This threshold describes the decoded zero/one labels. Upstream scores are unknown.
    inference = dict(input_format='native_binary_png.v1', threshold=0.5, threshold_domain='decoded_binary_label')
    spec = _digest(inference)
    metadata = dict(schema_version=PREDICTION_INVENTORY_SCHEMA, record_type='metadata', spec_sha256=spec,
                    observation_role='model_prediction', is_ground_truth=False, source=dict(image_count=len(cameras)),
                    inference=inference, confidence=dict(kind=kind, dense_scores_available=False))
    output = [json.dumps(metadata, allow_nan=False)]
    camera_records = []
    for index, camera in enumerate(cameras):
        cid = Path(str(camera['#name']).replace('\\', '/')).stem
        path = by_camera.get(cid.casefold())
        _require(path is not None, 'Missing prediction mask for registered camera ' + cid)
        source = Path(report['bindings'][cid])
        size = (int(camera['width']), int(camera['height']))
        with Image.open(source) as photo:
            _require(photo.size == size, 'Photo dimensions differ from calibration for ' + cid)
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            _require(image.format == 'PNG' and image.mode in ('1', 'L') and image.size == size,
                     'Expected a native-size single-channel PNG mask for ' + cid)
            values = np.asarray(image)
            if image.mode == 'L':
                foreground = int(values.max())
                _require(foreground in (0, 1, 255) and np.all((values == 0) | (values == foreground)),
                         'Expected binary values 0/1 or 0/255 for ' + cid)
            mask = values != 0
        item = dict(relative_path=source.name, width=size[0], height=size[1],
                    bytes=source.stat().st_size, sha256=sha(source))
        output.append(_prediction_row(index, cid, item, mask, spec, inference['threshold'],
                                      kind, [], hashlib.sha256(data).hexdigest()))
        camera_records.append(dict(camera, labell3d_image_binding=str(source)))
    return _save_inventory(job, root, output, camera_records, spec, len(by_camera) - len(cameras), kind)


def _save_inventory(job, root, output, camera_records, contract_hash, extra_images, confidence_kind):
    path = job / 'inputs' / PREDICTION_INVENTORY_FILENAME
    content = ('\n'.join(output) + '\n').encode('utf-8')
    if path.exists():
        _require(path.read_bytes() == content, 'Prediction handoff changed. Start a new job')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.jsonl.tmp')
        temporary.write_bytes(content)
        temporary.replace(path)
    handoff = dict(schema='labell3d.prediction-handoff.v1', observation_role='model_prediction', is_ground_truth=False,
                   prediction_folder=str(root), inventory=str(path), inventory_sha256=sha(path),
                   producer_contract_sha256=contract_hash, registered_cameras=len(camera_records),
                   extra_uncalibrated_images=extra_images, all_registered_cameras_present=True,
                   confidence_kind=confidence_kind, camera_records=camera_records)
    atomic_json(job / 'prediction-handoff.json', handoff)
    return handoff
