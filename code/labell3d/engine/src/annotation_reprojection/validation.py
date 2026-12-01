from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import LoadedConfiguration
from .hashing import canonical_json_sha256, sha256_file
from .inputs import discover_polygon_label_files, load_cameras, load_polygon_labels


def validate_run(configuration: LoadedConfiguration) -> dict[str, Any]:
    cameras = load_cameras(configuration.paths.camera_csv, configuration.paths.image_root)
    dimensions = {camera.camera_id.casefold(): (camera.width, camera.height) for camera in cameras}
    uncalibrated_source_files = sorted(
        path.relative_to(configuration.paths.mapping_gt_root).as_posix()
        for path in discover_polygon_label_files(configuration.paths.mapping_gt_root)
        if path.stem.casefold() not in dimensions
    )
    skip_uncalibrated = (
        configuration.pipeline.get("uncalibrated_source_policy", "error")
        == "record_and_skip"
    )
    labels = load_polygon_labels(
        configuration.paths.mapping_gt_root,
        dimensions,
        class_ids=(0,),
        label_enlargement_factor=1.0,
        skip_uncalibrated_camera_labels=skip_uncalibrated,
    )
    errors: list[str] = []
    warnings: list[str] = []
    if uncalibrated_source_files:
        if skip_uncalibrated:
            warnings.append(
                f"{len(uncalibrated_source_files)} source label file(s) recorded but skipped "
                "because no calibrated camera exists"
            )
        else:
            errors.append("source labels without calibrated cameras are present")
    missing_images = sorted(camera.camera_id for camera in cameras if camera.image_path is None)
    if any(label.class_id != 0 for label in labels):
        errors.append("non-class-0 label entered the inventory")
    if any(not label.pixel_vertices for label in labels):
        errors.append("empty effective source polygon")

    run_name = configuration.pipeline["checkpoints"]["run_name"]
    run_root = configuration.paths.run_root / run_name
    manifest_path = run_root / "input_manifest.json"
    manifest_status = "not_created"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_status = "valid"
        if manifest.get("class0_polygon_count") != len(labels):
            errors.append("frozen class-0 polygon count differs from current raw input")
        for item in manifest.get("label_files", []):
            path = configuration.paths.mapping_gt_root / item["relative_path"]
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                errors.append(f"protected label changed: {item['relative_path']}")
        if sha256_file(configuration.paths.camera_csv) != manifest.get("camera_csv_sha256"):
            errors.append("protected camera CSV changed")

    checkpoint_manifests: dict[str, str] = {}
    checkpoint_root = run_root / "checkpoints"
    for stage_manifest in sorted(checkpoint_root.glob("*.manifest.json")):
        document = json.loads(stage_manifest.read_text(encoding="utf-8"))
        status = "valid"
        for item in document.get("units", []):
            unit = checkpoint_root / document["stage"] / item["name"]
            if not unit.is_file() or sha256_file(unit) != item["sha256"]:
                status = "invalid"
                errors.append(f"checkpoint changed: {unit.name}")
        checkpoint_manifests[document["stage"]] = status

    return {
        "schema_version": "annotation_reprojection_validation_v1",
        "status": "valid" if not errors else "invalid",
        "configuration_identity": configuration.identity,
        "camera_count": len(cameras),
        "camera_without_local_image_count": len(missing_images),
        "camera_without_local_images": missing_images,
        "class0_polygon_count": len(labels),
        "effective_coordinate_set_sha256": canonical_json_sha256(
            [label.effective_coordinate_fingerprint for label in labels]
        ),
        "label_enlargement_factor": 1.0,
        "production_inputs_complete": configuration.paths.production_inputs_complete,
        "uncalibrated_source_label_count": len(uncalibrated_source_files),
        "uncalibrated_source_labels": uncalibrated_source_files,
        "input_manifest_status": manifest_status,
        "checkpoint_manifests": checkpoint_manifests,
        "warnings": warnings,
        "errors": errors,
    }
