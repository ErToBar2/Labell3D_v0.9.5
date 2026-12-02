"""Input manifests and camera clipping for the dense projection pipeline."""
from __future__ import annotations
from typing import Any
import numpy as np
from .camera import project_world_physical
from .config import LoadedConfiguration
from .hashing import sha256_file
from .inputs import discover_polygon_label_files
from .models import Camera, PolygonLabel
from .serialization import label_to_dict

PIPELINE_PROJECTED_CLIPPED_FRACTION_AREA_THRESHOLD = 1e-09
PIPELINE_PROJECTED_CLIPPED_FRACTION_DEPTH_THRESHOLD = 0.05


class PipelineError(RuntimeError):
    pass


def _input_manifest(configuration: LoadedConfiguration, cameras: tuple[Camera, ...], labels: tuple[PolygonLabel, ...]) -> dict[str, Any]:
    label_files = discover_polygon_label_files(configuration.paths.mapping_gt_root)
    calibrated_camera_ids = {camera.camera_id.casefold() for camera in cameras}
    uncalibrated_sources = [
        {
            "relative_path": path.relative_to(configuration.paths.mapping_gt_root).as_posix(),
            "sha256": sha256_file(path),
            "reason_code": "missing_calibrated_camera",
        }
        for path in label_files
        if path.stem.casefold() not in calibrated_camera_ids
    ]
    return {
        "schema_version": "approach3_input_manifest_v2",
        "project_id": configuration.pipeline["project_id"],
        "production_inputs_complete": configuration.paths.production_inputs_complete,
        "provisional_development_snapshot": not configuration.paths.production_inputs_complete,
        "class_ids": [0],
        "label_enlargement_factor": 1.0,
        "camera_count": len(cameras),
        "class0_polygon_count": len(labels),
        "source_label_file_count": len(label_files),
        "uncalibrated_source_label_count": len(uncalibrated_sources),
        "uncalibrated_source_labels": uncalibrated_sources,
        "camera_csv_sha256": sha256_file(configuration.paths.camera_csv),
        "label_files": [
            {
                "relative_path": path.relative_to(configuration.paths.mapping_gt_root).as_posix(),
                "sha256": sha256_file(path),
            }
            for path in label_files
        ],
        "labels": [label_to_dict(label) for label in labels],
    }


def _projected_clipped_fraction(points_world: np.ndarray, camera: Camera) -> float:
    projected, depth = project_world_physical(points_world, camera)
    front = (depth > PIPELINE_PROJECTED_CLIPPED_FRACTION_DEPTH_THRESHOLD) & np.isfinite(projected).all(axis=1)
    if not np.any(front):
        return 1.0
    points = projected[front]
    minimum_x, minimum_y = np.min(points, axis=0)
    maximum_x, maximum_y = np.max(points, axis=0)
    area = max(0.0, maximum_x-minimum_x) * max(0.0, maximum_y-minimum_y)
    if area <= PIPELINE_PROJECTED_CLIPPED_FRACTION_AREA_THRESHOLD:
        return 1.0
    clipped_width = max(0.0, min(maximum_x, camera.width)-max(minimum_x, 0.0))
    clipped_height = max(0.0, min(maximum_y, camera.height)-max(minimum_y, 0.0))
    return float(np.clip(1.0-(clipped_width*clipped_height)/area, 0.0, 1.0))
