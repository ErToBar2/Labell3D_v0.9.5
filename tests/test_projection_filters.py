import json
import tempfile
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from labell3d.runtime import bootstrap

bootstrap()

from annotation_reprojection.prediction_refinement import POLICY, consensus_support
from labell3d import benchmark3d
from labell3d.local.archive_store import Store
from labell3d.local.stages.s00_benchmark_masks import clean_prediction


class ProjectionFilters(unittest.TestCase):
    def test_binary_mask_preserves_small_regions_without_cleanup(self):
        image = np.zeros((20, 20), np.uint8)
        image[2, 2] = 255
        image[10:18, 10:18] = 255
        image[12, 12] = 0
        stream = BytesIO()
        Image.fromarray(image).save(stream, format="PNG")

        mask = clean_prediction(stream.getvalue(), (20, 20), Path("frame.png"), {})

        np.testing.assert_array_equal(mask, image > 0)

    def test_single_camera_cells_are_retained_by_default(self):
        owners = np.array([0, 0, 1], np.uint32)
        starts = np.array([0, 1])
        cameras = np.array([0, 1], np.uint32)
        strong = np.array([False, False])

        keep, camera_count, _ = consensus_support(owners, starts, cameras, strong, POLICY)
        filtered, _, _ = consensus_support(owners, starts, cameras, strong, {**POLICY, "enabled": True})

        np.testing.assert_array_equal(camera_count, [1, 2])
        np.testing.assert_array_equal(keep, [True, True])
        np.testing.assert_array_equal(filtered, [False, True])

    def test_export_retains_filter_settings_and_accepts_legacy_archives(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cells = root / "cells.npz"
            np.savez_compressed(cells, cells=np.empty(0, benchmark3d.CELL_DTYPE),
                                proposal_offsets=np.array([0], dtype="<u8"))
            review = root / "prediction_review.json"
            review.write_text(json.dumps({
                "surface_coordinate_system": benchmark3d.MANIFEST,
                "surface_cells_file": cells.name,
                "surface_cells_sha256": benchmark3d.file_digest(cells),
                "refinement": {"mask_cleanup": {}, "policy": POLICY},
            }))

            submitted = benchmark3d.export_review(review, root / "submitted.zip")
            _, _, filters = benchmark3d._load_submission(submitted)
            self.assertEqual(filters, {
                "mask_cleanup": {"enabled": False}, "surface_consensus": {"enabled": False},
            })

            legacy = benchmark3d.write_submission(cells, root / "legacy.zip")
            self.assertIsNone(benchmark3d._load_submission(legacy)[2])

    def test_projection_archive_reads_valid_metadata_and_streams_assets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "projection.zip"
            asset = b"portable bridge asset"
            with ZipFile(path, "w") as archive:
                archive.writestr("CONTENTS.json", json.dumps({
                    "job": "test-run",
                    "files": [{"path": "asset", "bytes": len(asset), "sha256": sha256(asset).hexdigest()}],
                }))
                archive.writestr("asset", asset)
            stat = path.stat()
            store = Store(root, {
                "job": "test-run", "archive": path.name,
                "archiveBytes": stat.st_size, "archiveMtimeNs": stat.st_mtime_ns,
            })
            with store.zip:
                self.assertEqual(store.read("asset"), asset)
                with store.open("asset") as stream:
                    stream.seek(9)
                    self.assertEqual(stream.read(6), b"bridge")


if __name__ == "__main__":
    unittest.main()
