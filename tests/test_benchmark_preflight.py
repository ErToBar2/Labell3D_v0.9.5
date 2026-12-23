"""Launcher checks use tiny fixtures and never invoke the projection worker."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from labell3d.runtime import bootstrap

bootstrap()

from labell3d import benchmark_project as launcher
from labell3d.benchmark3d import CELL_DTYPE, write_submission
from labell3d.benchmark_inputs import prepare_masks
from labell3d.benchmark_progress import BenchmarkProgress, snapshot
from labell3d.benchmark_submission import workspace_submission


class PreflightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "My predictions"
        self.root.mkdir()
        self.data = self.root / "Bridge data"
        self.masks = self.root / "Masks"
        self.masks.mkdir()
        self.frames = self.root / "frames.json"
        roster = {"frames": [{"frame_id": "View", "size": [2, 3]}],
                  "submission_manifest": {"schema": "ubid-er-3d.2d-submission.v1", "track": "2d-test"}}
        self.frames.write_text(json.dumps(roster))
        for module in ("benchmark_project", "benchmark_inputs"):
            self.enterContext(patch(f"labell3d.{module}.embedded_frames", return_value=self.frames.read_bytes()))
        self.console = self.enterContext(redirect_stdout(io.StringIO()))

    def make_bridge(self):
        for name in ("1_images", "2_cameras", "3_model"):
            (self.data / name).mkdir(parents=True)
        csv = self.data / "2_cameras" / "cameras.csv"
        csv.write_text("#name,width,height,x,y,z,R00,R01,R02,R10,R11,R12,R20,R21,R22,fx,fy,cx,cy\n"
                       "View.JPG,3,2,1,1,1,1,0,0,0,1,0,0,0,1,3,3,1,1\n")
        mesh = self.data / "3_model" / launcher.BR05_MESH
        mesh.write_text("test mesh")
        self.enterContext(patch.object(launcher, "MESH_SHA256", launcher.file_digest(mesh)))

    def test_missing_image_rejected_before_projection_and_calibration_checked(self):
        self.make_bridge()
        with patch("sys.stdin", io.StringIO()), patch.object(launcher.State, "start") as start:
            with self.assertRaisesRegex(ValueError, "missing photographs"):
                launcher.project_submission(self.root, None, self.fail, bridge=self.data)
            start.assert_not_called()
        self.assertIn("2_cameras/cameras.csv", self.console.getvalue())
        (self.data / "1_images/View.JPG").write_bytes(b"fixture")
        launcher._check_bridge(self.data, None)
        csv = self.data / "2_cameras/cameras.csv"
        csv.write_text(csv.read_text().replace("R01", "bad"))
        with self.assertRaisesRegex(ValueError, "calibration"):
            launcher._check_bridge(self.data, None)

    def test_invalid_archive_and_nonbinary_mask_reprompt_without_starting_worker(self):
        self.make_bridge()
        (self.data / "1_images/View.JPG").write_bytes(b"fixture")
        invalid = self.root / "bad.zip"
        invalid.write_bytes(b"bad")
        Image.new("L", (3, 2), 42).save(self.masks / "View.png")
        with patch("sys.stdin.isatty", return_value=True), patch.object(launcher.State, "start") as start, \
                patch("builtins.input", side_effect=[f'"{self.masks}"', ""]):
            with self.assertRaisesRegex(ValueError, "Cancelled"):
                launcher.project_submission(self.root, None, self.fail, bridge=self.data, masks=invalid)
            start.assert_not_called()
        self.assertIn("binary", self.console.getvalue())
        self.assertFalse((self.root / "Prediction/BR-05-project").exists())

    def test_png_suffix_and_opaque_rgb_are_normalized_without_changing_original(self):
        path = self.masks / "View.JPG_pred.png"
        Image.new("RGB", (3, 2), "white").save(path)
        original = path.read_bytes()
        target, _ = prepare_masks(self.masks, self.root / "Prediction")
        self.assertNotEqual(target, self.masks)
        self.assertEqual(path.read_bytes(), original)
        with Image.open(target / "View.png") as image:
            self.assertEqual(image.mode, "L")
            self.assertEqual(image.getextrema(), (255, 255))

    def test_completed_projection_exports_both_zips_and_preserves_a_reviewed_result(self):
        path = self.masks / "View.png"
        Image.new("L", (3, 2), 255).save(path)
        job = self.root / "Prediction/BR-05-project/jobs/saved"
        (job / "inputs").mkdir(parents=True)
        inventory = job / "inputs/predictions.jsonl"
        inventory.write_text(json.dumps({"record_type": "prediction", "image_id": "View",
                                         "raw_mask_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
        (job / "result.json").write_text(json.dumps({"input_inventory_sha256": launcher.file_digest(inventory)}))
        (job / "job.json").write_text(json.dumps({"options": {"predictionMasks": str(self.masks)}}))
        (job / "status.json").write_text('{"status":"complete"}')
        np.savez_compressed(job / "cells.npz", cells=np.empty(0, CELL_DTYPE), proposal_offsets=np.array([0], "<u8"))
        reviewed = workspace_submission(self.root, "3d-reviewed")
        reviewed.write_bytes(b"curated")
        original = workspace_submission(self.root, "3d")
        original.write_bytes(b"earlier run")

        def export(project, saved, destination):
            self.assertEqual(saved, job)
            return write_submission(job / "cells.npz", destination)

        with patch.object(launcher, "APP", self.root), patch.object(launcher, "export_job", side_effect=export):
            (self.root / "br05-frames.json").write_bytes(self.frames.read_bytes())
            self.assertEqual(launcher.project_submission(self.root, "saved", self.fail), 0)
        self.assertEqual(reviewed.read_bytes(), b"curated")
        self.assertEqual(next((self.root / "Prediction/submission-history").glob("*.zip")).read_bytes(), b"earlier run")
        for track in ("3d", "2d"):
            with ZipFile(self.root / f"Submission_My predictionsbr05-{track}.zip") as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn("manifest.json", archive.namelist())

    def test_late_viewer_link_without_opening_a_browser(self):
        with patch("webbrowser.open") as browser, BenchmarkProgress(False) as monitor:
            monitor.value = dict(status="running", percent=30, stagePercent=38, job="fixture")
            monitor.open_viewer(launcher.State())
            browser.assert_not_called()
            url = f"http://127.0.0.1:{monitor.http.server_port}"
            self.assertIn(url + "/benchmark.html", self.console.getvalue())
            with urlopen(url + "/api/benchmark-progress", timeout=5) as response:
                self.assertEqual(json.load(response)["stagePercent"], 38)
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(url + "/api/cancel", data=b"{}"), timeout=5)
            self.assertEqual(error.exception.code, 403)
            error.exception.close()

    def test_workspace_zip_is_found_without_a_mask_folder_or_prompt(self):
        self.make_bridge()
        (self.data / "1_images/View.JPG").write_bytes(b"fixture")
        png = io.BytesIO()
        Image.new("L", (3, 2), 1).save(png, format="PNG")
        with ZipFile(self.root / "masks.zip", "w") as archive:
            archive.writestr("Prediction/masks/View.png", png.getvalue())
        with patch("sys.stdin", io.StringIO()), patch.object(launcher.State, "start",
                                                               return_value={"job": "fixture"}) as start:
            # Stop at the wait callback. A real projection is unnecessary for preflight tests.
            self.assertEqual(launcher.project_submission(self.root, None, lambda state, job: 1,
                                                          bridge=self.data, surface_only=True), 1)
        options = start.call_args.args[0]
        self.assertEqual((Path(options["predictionMasks"]) / "View.png").read_bytes(), png.getvalue())
        self.assertFalse(options["predictionMaskCleanup"])
        self.assertEqual(options["predictionSurfaceConsensus"], {"enabled": False})
        self.assertIn("Submission_My predictionsbr05-3d.zip", self.console.getvalue())

    def test_mesh_status_uses_current_bridge_and_real_count(self):
        job = self.root / "job"
        progress = job / "processing/predictions"
        progress.mkdir(parents=True)
        status = {"status": "running", "stage": "Projection", "percent": 30}
        (job / "status.json").write_text(json.dumps(status))
        (progress / "pipeline_state.json").write_text(json.dumps({
            "current_id": "unrelated.obj", "stage": "prediction_mesh_read", "completed": 5, "total": 20,
        }))
        summary = snapshot(job, status)
        self.assertEqual(summary["stage"], "Checking BR-05 mesh")
        self.assertEqual(summary["stagePercent"], 25)
        self.assertNotIn("unrelated.obj", json.dumps(summary))
