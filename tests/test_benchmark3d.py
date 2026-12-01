"""Regression checks for the BR-05 prediction exchange format."""
import hashlib
import json
from pathlib import PureWindowsPath
from zipfile import ZipFile

import numpy as np
import pytest
from shapely.geometry import Polygon

from labell3d import benchmark3d as benchmark


def save_cells(path, rows, offsets):
    np.savez_compressed(
        path, cells=np.array(rows, dtype=benchmark.CELL_DTYPE),
        proposal_offsets=np.array(offsets, dtype="<u8"),
    )


def test_relocated_job_preserves_all_cells_and_groups(tmp_path):
    job = tmp_path / "jobs" / "prediction"
    output = job / "processing" / "refined"
    review = output / "review" / "prediction_review.json"
    review.parent.mkdir(parents=True)
    cells = output / "prediction_surface_proposal_cells.npz"
    save_cells(cells, [(0, 0, 0, 0, 2), (0, 1, 0, 0, 2)], [0, 1, 2])
    (job / "status.json").write_text(json.dumps({"status": "complete"}))
    (job / "result.json").write_text(json.dumps({
        "prediction3d": {"review": str(PureWindowsPath(review.relative_to(tmp_path)))},
        "is_ground_truth": False,
    }))
    metadata = dict(
        surface_coordinate_system=benchmark.MANIFEST,
        refinement={"gt_used": False},
        surface_cells_file="previous-location/" + cells.name,
        surface_cells_sha256=hashlib.sha256(cells.read_bytes()).hexdigest(),
    )
    review.write_text(json.dumps(metadata))
    submission = benchmark.export_job(tmp_path, job)
    with ZipFile(submission) as bundle:
        assert bundle.namelist() == ["manifest.json", "surface_cells.npz"]
        assert json.loads(bundle.read("manifest.json")) == benchmark.MANIFEST
        assert bundle.read("surface_cells.npz") == cells.read_bytes()
    copy = benchmark.write_submission(cells, tmp_path / "custom.zip")
    assert copy.read_bytes() == submission.read_bytes()

    metadata["surface_coordinate_system"] = dict(benchmark.MANIFEST, mesh_sha256="wrong")
    review.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different mesh or grid"):
        benchmark.export_job(tmp_path, job, copy)
    metadata["surface_coordinate_system"] = benchmark.MANIFEST
    metadata["refinement"] = {}
    review.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="final refined"):
        benchmark.export_job(tmp_path, job, copy)
    metadata["refinement"] = {"gt_used": False}
    metadata["surface_cells_sha256"] = "wrong"
    review.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="differ from"):
        benchmark.export_job(tmp_path, job, copy)
    (job / "status.json").write_text(json.dumps({"status": "running"}))
    with pytest.raises(ValueError, match="completed"):
        benchmark.export_job(tmp_path, job, copy)
    assert copy.read_bytes() == submission.read_bytes()


@pytest.mark.parametrize("offsets", [[], [1, 1], [0, 0, 1], [0, 2]])
def test_pack_rejects_invalid_groups_before_writing(tmp_path, offsets):
    cells, submission = tmp_path / "cells.npz", tmp_path / "submission.zip"
    save_cells(cells, [(0, 0, 0, 0, 2)], offsets)
    with pytest.raises(ValueError, match="offsets"):
        benchmark.write_submission(cells, submission)
    assert not submission.exists()


def test_surface_union_and_instance_matches(tmp_path, monkeypatch):
    polygon = Polygon([(0, 0), (0.5, 0), (0, 0.25)])
    monkeypatch.setattr(benchmark, "REFERENCE_IDS", ("GT-001",))
    monkeypatch.setattr(benchmark, "_reference", lambda _: (
        np.array([2], dtype="<u4"), np.array([1.0]), [{0: polygon}],
    ))
    cells, submission = tmp_path / "cells.npz", tmp_path / "submission.zip"
    rows = [(0, 0, 0, 0, 2)] * 2
    save_cells(cells, rows, [0, 1, 2])
    benchmark.write_submission(cells, submission)
    report = benchmark.score_submission(submission, None)
    assert report["prediction_area_m2"] == pytest.approx(0.25)
    assert report["tp_area_m2"] == pytest.approx(0.125)
    assert [row["found"] for row in report["instance_detection"].values()] == [1, 1, 1, 0]
    assert report["instance_detection"]["0.50"]["precision"] == 0.5

    save_cells(cells, rows, [0, 2])
    benchmark.write_submission(cells, submission)
    with pytest.raises(ValueError, match="duplicate cells"):
        benchmark.score_submission(submission, None)

    save_cells(cells, [], [0])
    benchmark.write_submission(cells, submission)
    report = benchmark.score_submission(submission, None)
    assert report["iou"] == report["dice"] == 0
    assert report["prediction_groups"] == 0 and report["reference_instances"] == 1
