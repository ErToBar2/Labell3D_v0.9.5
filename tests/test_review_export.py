"""Reviewed exports are explicit and use saved cells, never new projections."""
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from zipfile import ZipFile

import numpy as np

from labell3d import benchmark3d as bench
from labell3d.prediction_viewer.benchmark_selection import group_cells, select_groups
from labell3d.prediction_viewer.review_export import ReviewedDownload, export_prediction


class ReviewExport(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name) / "Example run"
        self.root = self.workspace / "Prediction/BR-05-project"
        self.job = self.root / "jobs/job_1"
        refined = self.job / "processing/predictions/refined"
        (refined / "observations").mkdir(parents=True)
        self.review_path = refined / "review/prediction_review.json"
        self.review_path.parent.mkdir()
        (self.job / "status.json").write_text(json.dumps({"status": "complete"}))
        (self.job / "job.json").write_text("{}")
        (self.job / "result.json").write_text(json.dumps({
            "prediction3d": {"review": self.review_path.relative_to(self.root).as_posix()}}))
        self.cells = np.array([(0, 0, i // 2, i % 2, 4) for i in range(6)], dtype=bench.CELL_DTYPE)
        saved = refined / "prediction_surface_proposal_cells.npz"
        np.savez_compressed(saved, cells=self.cells, proposal_offsets=np.array([0, 4, 5, 6], "<u8"))

        def observation(i, camera, start, end, pixels, confidence):
            path = refined / "observations" / f"{i:06d}.npz"
            np.savez_compressed(path, cells=self.cells[start:end])
            return dict(source_camera_id=camera, source_positive_pixels=pixels, prediction_confidence=confidence,
                        mapped_pixel_count=pixels // 2, surface_cells_file=str(path), surface_cell_start=0,
                        surface_cell_count=end-start, surface_cells_sha256=bench.file_digest(path),
                        surface_area_m2=(end-start) * .001)

        mesh = refined.parent / "cache/mesh_example"
        mesh.mkdir(parents=True)
        (mesh / "manifest.json").write_text(json.dumps({"mesh_sha256": bench.MESH_SHA256}))
        np.save(mesh / "faces.npy", [[0, 1, 2]])
        np.save(mesh / "positions.npy", [[0., 0, 0], [.2, 0, 0], [0, .16, 0]])
        self.review = dict(
            surface_coordinate_system={**bench.MANIFEST, "mesh_origin_world": [0, 0, 0]},
            surface_cells_file=str(saved), surface_cells_sha256=bench.file_digest(saved),
            mesh_sha256=bench.MESH_SHA256, mesh_cache_root=str(mesh),
            refinement=dict(policy=dict(enabled=False), mask_cleanup={}),
            camera_registry=[dict(camera_id="a", center_world=[1, 0, 0]),
                             dict(camera_id="b", center_world=[0, 1, 0])],
            proposals=[
                dict(surface_area_m2=.004, bounds_local=[[0, 0, 0], [0, 0, 0]], contributing_observations=[
                    observation(0, "a", 0, 2, 100, .9), observation(1, "b", 1, 3, 250, .85),
                    observation(2, "b", 2, 4, 10, .7)]),
                dict(surface_area_m2=.001, contributing_observations=[observation(3, "a", 4, 5, 75, .9)]),
                dict(surface_area_m2=.001, contributing_observations=[observation(4, "a", 5, 6, 200, None)])])
        self.review_path.write_text(json.dumps(self.review))

    def test_partial_group_union_and_live_thresholds(self):
        settings = dict(minPixels=100, minRegionConfidence=.8, minViews=2, minAngle=90,
                        minBestConfidence=.9, minArea=.0025, minMapped=.5, excludedGroups=[2])
        kept, summary = select_groups(self.review_path, self.review, settings)
        self.assertEqual(kept, [0])
        self.assertTrue(summary["manual_edit"])
        self.assertEqual(summary["excluded_groups"], 1)
        subset = group_cells(self.review_path, self.review, settings, 0, self.cells[:4])
        np.testing.assert_array_equal(subset, self.cells[:3])
        for name, threshold in (("minAngle", 91), ("minViews", 3), ("minRegionConfidence", .9),
                                ("minBestConfidence", .91), ("minMapped", .51), ("minArea", .005)):
            with self.subTest(name=name):
                self.assertEqual(select_groups(self.review_path, self.review, {**settings, name: threshold})[0], [])
        self.review["proposals"][0]["contributing_observations"][1]["surface_cells_file"] = "000000.npz"
        self.review["proposals"][0]["contributing_observations"][1]["surface_cells_sha256"] = (
            self.review["proposals"][0]["contributing_observations"][0]["surface_cells_sha256"])
        self.assertEqual(select_groups(self.review_path, self.review, settings)[0], [])

    def test_saved_files_unchanged_and_zip_contains_actual_selection(self):
        before = self.review_path.read_bytes()
        original = export_prediction(self.root, self.job)
        unmodified = original.read_bytes()
        reviewed = export_prediction(self.root, self.job, dict(minPixels=100, excludedGroups=[2]))
        self.assertEqual(reviewed, self.workspace / "Submission_Example runbr05-3d-reviewed.zip")
        self.assertEqual(original.read_bytes(), unmodified)
        self.assertEqual(self.review_path.read_bytes(), before)
        with ZipFile(reviewed) as archive:
            summary = json.loads(archive.read("manifest.json"))["review"]
            self.assertEqual(summary["filters"]["minPixels"], 100)
            self.assertEqual(summary["original_groups"], 3)
            self.assertEqual(summary["exported_groups"], 1)
            self.assertEqual(summary["excluded_groups"], 1)
            self.assertTrue(summary["manual_edit"])
            runs, offsets = bench._read_cells(io.BytesIO(archive.read("surface_cells.npz")))
            self.assertEqual(offsets.tolist(), [0, 1])
            self.assertEqual(runs.start.tolist(), [0])
            self.assertEqual(runs.length.tolist(), [3])
        with self.assertRaises(ValueError):
            export_prediction(self.root, self.job, dict(excludedGroups=[3]))
        with self.assertRaises(ValueError):
            export_prediction(self.root, self.job, dict(minViews=0))
        with self.assertRaises(ValueError):
            export_prediction(self.root, self.job, dict(minMapped=float("nan")))
        target = self.review_path.parent.parent / "observations/000000.npz"
        target.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differ"):
            export_prediction(self.root, self.job, dict(minPixels=100))

    def test_local_reviewer_download_rejects_cross_origin_and_allows_empty_result(self):
        class Handler(ReviewedDownload, BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.job, server.project_root = self.job, self.root
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                for origin, expected in (("https://example.org", 403), (f"http://127.0.0.1:{server.server_port}", 200)):
                    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    connection.request("POST", "/api/v3/export-reviewed", json.dumps({"minViews": 50}),
                                       {"Origin": origin, "Content-Type": "application/json"})
                    response = connection.getresponse()
                    body = response.read()
                    connection.close()
                    self.assertEqual(response.status, expected, body[:100])
                    if expected == 200:
                        with ZipFile(io.BytesIO(body)) as archive:
                            summary = json.loads(archive.read("manifest.json"))["review"]
                            self.assertFalse(summary["manual_edit"])
                            self.assertEqual(summary["exported_groups"], 0)
            finally:
                server.shutdown()
                thread.join()
