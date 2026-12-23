import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from zipfile import ZipFile

import numpy as np
from PIL import Image

from labell3d.runtime import bootstrap

bootstrap()

from labell3d.benchmark_inputs import prepare_masks, _decode
from labell3d.benchmark_project import project_submission
from labell3d.benchmark_submission import pack, encode_coco_rle
from labell3d.local.stages.s00_benchmark_masks import stage_masks


class MaskInputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "source"
        self.src.mkdir()
        self.roster = dict(frames=[dict(frame_id=name, size=[23, 41]) for name in ("positive", "negative")],
                           submission_manifest=dict(schema="ubid-er-3d.2d-submission.v1", track="2d-test"))
        frames = json.dumps(self.roster)
        self.file = self.root / "frames.json"
        self.file.write_text(frames)
        fake = patch("labell3d.benchmark_inputs.embedded_frames", return_value=frames.encode())
        fake.start()
        self.addCleanup(fake.stop)
        self.mask = np.zeros((23, 41), dtype=np.uint8)
        self.mask[0, 0] = self.mask[-1, -1] = self.mask[9, 21] = 255
        Image.fromarray(self.mask).save(self.src / "positive.png")

    def test_folder_png_zip_and_packed_zip_pass_identical_pixels_to_the_projector(self):
        raw = self.root / "nested.zip"
        with ZipFile(raw, "w") as archive:
            archive.write(self.src / "positive.png", "Prediction/masks/positive.png")
        packed = self.root / "packed.zip"
        self.assertEqual(pack(self.file, self.src, packed), 1)
        packed2 = self.root / "packed2.zip"
        self.assertEqual(pack(self.file, raw, packed2), 1)
        self.assertEqual(packed.read_bytes(), packed2.read_bytes())
        records = []
        cameras = [{"#name": x + ".jpg", "width": 41, "height": 23} for x in ("positive", "negative")]
        project = Mock(data={"assets": {"camera_csv": "test"}})
        project.refresh.return_value = dict(missing=[], ambiguous=[],
                                            bindings={name: str(self.file) for name in ("positive", "negative")})
        for i, source in enumerate((self.src, raw, packed)):
            masks, _ = prepare_masks(source, self.root / "results")
            with Image.open(masks / "positive.png") as im:
                np.testing.assert_array_equal(np.asarray(im) > 0, self.mask > 0)
            with Image.open(masks / "negative.png") as im:
                self.assertEqual(im.size, (41, 23))
                self.assertIsNone(im.getbbox())
            with patch("labell3d.local.stages.s00_benchmark_masks.camera_rows", return_value=cameras):
                result = stage_masks(project, self.root / f"job{i}", masks)
            rows = list(map(json.loads, Path(result["inventory"]).read_bytes().splitlines()))[1:]
            self.assertEqual([x["positive_pixels"] for x in rows], [3, 0])
            records.append([x["segmentation"] for x in rows])
        self.assertEqual(records[0], records[1])
        self.assertEqual(records[0], records[2])
        self.assertEqual([p.name for p in self.src.iterdir()], ["positive.png"])

    def test_rle_round_trip_dense_and_empty(self):
        for mask in (np.ones_like(self.mask), np.zeros_like(self.mask), np.indices(self.mask.shape)[0] % 2):
            image = _decode(encode_coco_rle(mask), self.roster["frames"][0])
            np.testing.assert_array_equal(np.asarray(image), mask.astype(bool))
        with self.assertRaises(ValueError):
            _decode(dict(size=[23, 41], counts="0"), self.roster["frames"][0])

    def test_unknown_and_duplicate_zip_members(self):
        for names in (["../unknown.png"], ["a/positive.png", "b/POSITIVE.PNG"]):
            raw = self.root / "invalid.zip"
            with ZipFile(raw, "w") as archive:
                for name in names:
                    archive.writestr(name, b"")
            with self.assertRaises(ValueError):
                prepare_masks(raw, self.root / "results")
            self.assertFalse((self.root / "unknown.png").exists())

    def test_completed_job_needs_no_bridge_masks_or_worker(self):
        job = self.root / "Prediction/BR-05-project/jobs/old-job"
        job.mkdir(parents=True)
        (job / "job.json").write_text(json.dumps({"options": {"predictionMasks": "missing"}}))
        (job / "status.json").write_text('{"status":"complete"}')
        with patch("labell3d.benchmark_project.export_job", return_value="result.zip") as export:
            status = project_submission(self.root, "old-job", self.fail, surface_only=True)
        self.assertEqual(status, 0)
        export.assert_called_once_with(job.parents[1], job, self.root / f"Submission_{self.root.name}br05-3d.zip")
