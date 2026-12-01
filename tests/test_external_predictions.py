"""Model-independent prediction input and archived-result compatibility."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from labell3d.api import create_project
from labell3d.runtime import APP, bootstrap

bootstrap()
from project import atomic_json, sha
from stages.s00_prediction import _digest, stage_prediction
from annotation_reprojection.semantic_predictions import decode_compressed_coco_rle


@pytest.fixture
def local_project(tmp_path):
    examples = APP / 'examples'
    return create_project(tmp_path / 'project', {
        'camera_csv': examples / 'cameras.csv', 'image_root': examples / 'images',
        'mesh_obj': examples / 'panel.obj', 'labels_root': None,
    })


@pytest.fixture
def masks(local_project, tmp_path):
    folder = tmp_path / 'masks'
    folder.mkdir()
    for i, cid in enumerate(local_project.report['bindings']):
        pixels = np.zeros((800, 1000), dtype='uint8')
        if i < 3:
            pixels[300:390, 410:580] = 1 if i == 1 else 255
            pixels[340:355, 490:500] = 0
        Image.fromarray(pixels).save(folder / (cid + '.png'))
    return folder


def test_external_masks_retain_pixels_and_absent_confidence(local_project, masks, tmp_path):
    job = tmp_path / 'job'
    handoff = stage_prediction(local_project, job, {'predictionMasks': masks})
    rows = [json.loads(line) for line in Path(handoff['inventory']).read_bytes().splitlines()]
    assert len(rows) == 6 and sum(row['positive_pixels'] == 0 for row in rows[1:]) == 2
    for row in rows[1:]:
        assert row['is_ground_truth'] is False
        assert row['confidence_regions'] == [] and row['confidence_kind'] == 'unavailable_binary_semantic'
        with Image.open(masks / (row['image_id'] + '.png')) as im:
            np.testing.assert_array_equal(decode_compressed_coco_rle(row['segmentation']), np.asarray(im) != 0)
    assert stage_prediction(local_project, job, {'predictionMasks': masks}) == handoff


@pytest.mark.parametrize('bad_input', ['missing', 'size', 'grayscale', 'mixed'])
def test_external_masks_reject_incomplete_or_ambiguous_inputs(local_project, masks, tmp_path, bad_input):
    path = masks / 'panel-1.png'
    if bad_input == 'missing':
        path.unlink()
    elif bad_input == 'size':
        Image.new('1', (25, 30)).save(path)
    else:
        values = np.zeros((800, 1000), dtype='uint8')
        values[0, :2] = [1, 255] if bad_input == 'mixed' else [25, 90]
        Image.fromarray(values).save(path)
    job = tmp_path / 'invalid'
    with pytest.raises(ValueError):
        stage_prediction(local_project, job, {'predictionMasks': masks})
    assert not (job / 'prediction-handoff.json').exists()


def test_completed_prediction_folders_still_keep_component_scores(local_project, masks, tmp_path):
    old = tmp_path / 'completed-predictions'
    regions = dict(PIXEL_PROBABILITY_THRESHOLD=0.5, FOREGROUND_CONNECTIVITY=8)
    config = dict(p03_tiling={}, p06_postprocessing=regions,
                  p08_exports=dict(SAVE_CLEAN_MASKS=True, EXPORT_JSON=True,
                                   ARTIFACT_SUBFOLDERS={'clean.png': 'masks', 'polygons.json': 'geometry'}))
    frames = []
    for cid, source in local_project.report['bindings'].items():
        photo = Path(source)
        frames.append(dict(camera_id=cid, image_id=cid, relative_path=photo.name, sha256=sha(photo),
                           bytes=photo.stat().st_size, width=1000, height=800))
    inventory = {'records': frames}
    contract = dict(configuration=config, checkpoint_sha256='1' * 64, code_sha256={},
                    input_inventory_sha256=_digest(inventory))
    spec = _digest(contract)
    atomic_json(old / 'run_contract.json', dict(contract=contract, contract_sha256=spec, selected_checkpoint={}))
    atomic_json(old / 'input_inventory.json', inventory)
    for frame in frames:
        cid = frame['camera_id']
        mask = old / 'masks' / (cid + '.png')
        mask.parent.mkdir(exist_ok=True)
        with Image.open(masks / (cid + '.png')) as im:
            binary = np.asarray(im) != 0
        Image.fromarray(binary).save(mask)
        area = int(binary.sum())
        regions_for_frame = [dict(bbox_xyxy=[410, 300, 580, 390], area_pixels=area,
                                  region_id=7, mean_confidence=0.86)] if area else []
        geo = old / 'geometry' / (cid + '.json')
        atomic_json(geo, dict(schema='ubid3d-prediction-v1', contract_sha256=spec, source_sha256=frame['sha256'],
                              camera_id=cid, width=1000, height=800, postprocessing=regions,
                              statistics={'clean_foreground_pixels': area}, regions=regions_for_frame))
        files = [dict(path=p.relative_to(old).as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p in (mask, geo)]
        atomic_json(old / 'completed' / (cid + '.json'), dict(status='complete', contract_sha256=spec,
                    source_sha256=frame['sha256'], artifacts=files))
    atomic_json(old / 'summary.json', dict(status='complete', contract_sha256=spec, images=len(frames)))
    handoff = stage_prediction(local_project, tmp_path / 'archived-job', {'predictionResults': old})
    rows = [json.loads(line) for line in Path(handoff['inventory']).read_bytes().splitlines()][1:]
    positive = [row for row in rows if row['positive_pixels']]
    assert len(positive) == 3
    for row in positive:
        assert row['confidence_regions'][0]['mean_confidence'] == 0.86
        assert row['confidence_regions'][0]['producer_region_id'] == 7
