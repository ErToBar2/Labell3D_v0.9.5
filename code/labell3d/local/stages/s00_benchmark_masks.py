"""Import native binary predictions without requiring an inference run."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image

from labell3d import benchmark_mask_cleanup
from project import camera_rows, read_json, sha
from .s00_prediction import (
    PREDICTION_CONFIDENCE_KIND,
    PREDICTION_ENGINE_CLASS_ID,
    PREDICTION_INPUT_CATEGORY_ID,
    PREDICTION_INVENTORY_SCHEMA,
    _confidence_regions,
    _digest,
    _require,
    _save_inventory,
    encode_coco_rle,
)


def registered_files(folder, suffix, camera_names):
    _require(folder.is_dir(), f'Open a folder containing {suffix} files: {folder}')
    files = {}
    for path in folder.iterdir():
        if path.suffix.casefold() != suffix or not path.is_file():
            continue
        key = path.stem.casefold()
        _require(key not in files, f'Duplicate prediction file for {path.stem}.')
        files[key] = path
    missing = camera_names.keys() - files.keys()
    extra = files.keys() - camera_names.keys()
    if missing:
        raise ValueError(f'{len(missing)} {suffix} files missing, including {camera_names[min(missing)]}.')
    if extra:
        raise ValueError(f'{len(extra)} {suffix} files have no calibrated camera, including {files[min(extra)].name}.')
    return files


def checked_bytes(path, digest):
    data = path.read_bytes()
    _require(hashlib.sha256(data).hexdigest() == digest, f'Input changed during processing: {path.name}.')
    return data


def clean_prediction(data, size, path, cleanup):
    with Image.open(BytesIO(data)) as png:
        _require(png.format == 'PNG' and png.size == size,
                 f'{path.name} must be a {size[0]} × {size[1]} PNG.')
        values = np.asarray(png)
    _require(values.ndim == 2, f'{path.name} must be a single-channel PNG.')
    if values.dtype != np.bool_:
        foreground = int(values.max())
        _require(foreground in (0, 1, 255) and not np.any((values != 0) & (values != foreground)),
                 f'{path.name} must be a binary prediction mask.')
        values = values != 0
    if not cleanup:
        return values
    rows = np.flatnonzero(values.any(axis=1))
    clean = np.zeros(values.shape, dtype=bool, order='F')
    if rows.size:
        columns = np.flatnonzero(values.any(axis=0))
        box = np.s_[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
        _, cleaned, _, _, _ = benchmark_mask_cleanup.clean_mask(values[box], cleanup)
        clean[box] = cleaned
    return clean


def stage_masks(project, job, mask_folder, score_folder=None, progress=None, *, paper_cleanup=False):
    root = Path(mask_folder).resolve()
    score_root = Path(score_folder).resolve() if score_folder else None
    # Older benchmark jobs had implicit paper cleanup. Keep their saved inputs resumable.
    cleanup = ({key: getattr(benchmark_mask_cleanup, key) for key in benchmark_mask_cleanup.PARAMETERS}
               if paper_cleanup is not False else {})
    cameras = camera_rows(project.data['assets']['camera_csv'])
    names = [Path(row['#name'].replace('\\', '/')).stem for row in cameras]
    by_name = {name.casefold(): name for name in names}
    _require(bool(names) and len(by_name) == len(names), 'The camera CSV has missing or duplicate camera IDs.')
    masks = registered_files(root, '.png', by_name)
    scores = registered_files(score_root, '.json', by_name) if score_root else {}
    digests = {key: (sha(masks[key]), sha(scores[key]) if scores else None) for key in by_name}
    bindings = project.refresh()
    _require(not bindings['missing'] and not bindings['ambiguous'],
             'Place the complete BR-05 photographs in 1_images and resolve any duplicate image names.')
    camera_records = [dict(row, labell3d_image_binding=bindings['bindings'][name])
                      for name, row in zip(names, cameras)]
    identity = _digest(dict(cameras=cameras, cleanup=cleanup, inputs=digests))
    confidence_kind = PREDICTION_CONFIDENCE_KIND if scores else None
    handoff_path = job / 'prediction-handoff.json'
    if handoff_path.is_file():
        saved = read_json(handoff_path)
        inventory = Path(saved['inventory'])
        _require(saved['producer_contract_sha256'] == identity and saved['camera_records'] == camera_records
                 and inventory.is_file() and sha(inventory) == saved['inventory_sha256'],
                 'Prediction inputs changed. Start a new projection job.')
        return saved
    encoding = dict(postprocessing=cleanup)
    if paper_cleanup is not None:
        encoding.update(input_format='native_binary_png.v1', threshold=.5, threshold_domain='decoded_binary_label')
    metadata = dict(schema_version=PREDICTION_INVENTORY_SCHEMA, record_type='metadata',
                    observation_role='model_prediction', is_ground_truth=False, spec_sha256=identity,
                    source=dict(image_count=len(cameras), kind='binary_png'), inference=encoding,
                    confidence=dict(kind=confidence_kind, dense_scores_available=False))

    def frame(item):
        index, (name, camera) = item
        key = name.casefold()
        width, height = int(camera['width']), int(camera['height'])
        mask_hash, score_hash = digests[key]
        photo = Path(bindings['bindings'][name])
        mask = clean_prediction(checked_bytes(masks[key], mask_hash), (width, height), masks[key], cleanup)
        positive = int(mask.sum())
        confidence_regions = []
        if score_hash:
            payload = json.loads(checked_bytes(scores[key], score_hash))
            _require(payload['camera_id'].casefold() == key and (payload['width'], payload['height']) == (width, height)
                     and payload['statistics']['clean_foreground_pixels'] == positive,
                     f'{scores[key].name} does not match the cleaned prediction mask.')
            confidence_regions = _confidence_regions(mask, payload) if positive else []
            _require(positive or not payload['regions'], f'{scores[key].name} contains scores for an empty mask.')
        # Both the packed mask digest and COCO encoder read columns first.
        # Share the layout conversion instead of transposing a native mask twice.
        mask = np.asfortranarray(mask, dtype=np.uint8)
        record = dict(schema_version=PREDICTION_INVENTORY_SCHEMA, record_type='prediction',
                      observation_role='model_prediction', is_ground_truth=False, spec_sha256=identity,
                      source_index=index, image_id=name, relative_image_path=camera['#name'].replace('\\', '/'),
                      width=width, height=height, source_sha256=sha(photo), source_byte_size=photo.stat().st_size,
                      category_id=PREDICTION_INPUT_CATEGORY_ID, class_id=PREDICTION_ENGINE_CLASS_ID,
                      threshold=None, positive_pixels=positive,
                      mask_packbits_sha256=hashlib.sha256(np.packbits(mask.reshape(-1, order='F'), bitorder='little').tobytes()).hexdigest(),
                      segmentation=encode_coco_rle(mask), confidence_kind=confidence_kind,
                      confidence_regions=confidence_regions, raw_mask_sha256=mask_hash)
        record['record_sha256'] = _digest(record)
        return json.dumps(record, allow_nan=False)

    output = [json.dumps(metadata, allow_nan=False)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, record in enumerate(pool.map(frame, enumerate(zip(names, cameras))), 1):
            output.append(record)
            if progress and (count % 50 == 0 or count == len(cameras)):
                progress(dict(stage='Import native PNG masks', completed=count, total=len(cameras)))
    return _save_inventory(job, root, output, camera_records, identity, 0, confidence_kind)
