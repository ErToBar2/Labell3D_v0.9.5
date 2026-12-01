from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import LoadedConfiguration
from .hashing import atomic_write_bytes, atomic_write_json, sha256_file
from .inputs import load_cameras
from .rle import decode_binary_mask
from .visible_dataset import _copy_verified, _safe_external_output_root, _source_rows


class DebugVisualExportError(RuntimeError):
    pass


def _camera_interval(cameras: tuple[Any, ...], start_id: str, end_id: str) -> tuple[Any, ...]:
    positions = {camera.camera_id.casefold(): index for index, camera in enumerate(cameras)}
    try:
        start = positions[start_id.casefold()]
        end = positions[end_id.casefold()]
    except KeyError as error:
        raise DebugVisualExportError(
            f"camera is absent from the calibrated registry: {error.args[0]}"
        ) from error
    if start > end:
        raise DebugVisualExportError("start camera occurs after end camera in CSV order")
    return cameras[start : end + 1]


def _component_rows(
    candidate: dict[str, Any], component: dict[str, Any]
) -> tuple[list[str], list[dict[str, Any]]]:
    """Create debug-only YOLO rows without policy or minimum-area filtering."""
    document = component["mask_rle"]
    image_height, image_width = (int(value) for value in document["size"])
    roi = document.get("roi")
    if roi is None:
        mask, offset_x, offset_y = decode_binary_mask(document), 0, 0
    else:
        offset_x, offset_y, width, height = (int(value) for value in roi)
        local = {**document, "size": [height, width]}
        local.pop("roi", None)
        mask = decode_binary_mask(local)

    contours, hierarchy = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    hierarchy_rows = hierarchy[0] if hierarchy is not None else []
    rows: list[str] = []
    records: list[dict[str, Any]] = []
    outer_indices = [
        index
        for index in range(len(contours))
        if len(hierarchy_rows) == 0 or int(hierarchy_rows[index][3]) == -1
    ]
    for contour_index in outer_indices:
        points = contours[contour_index].reshape(-1, 2).astype(np.float64)
        vector_basis = "raw_mask_outer_contour"
        # OpenCV gives no polygonal area to a one-pixel or one-pixel-wide mask.
        # Keep it as occupied-cell bounds in this explicitly diagnostic export.
        if len(points) < 3 or abs(float(cv2.contourArea(points.astype(np.float32)))) < 0.5:
            active_y, active_x = np.nonzero(mask)
            if not len(active_x):
                continue
            x0, x1 = float(active_x.min()), float(active_x.max() + 1)
            y0, y1 = float(active_y.min()), float(active_y.max() + 1)
            points = np.asarray(
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64
            )
            vector_basis = "raw_mask_thin_cell_bounds"
        else:
            points += 0.5
        points[:, 0] += offset_x
        points[:, 1] += offset_y
        normalized = [
            [
                round(float(np.clip(x / image_width, 0.0, 1.0)), 6),
                round(float(np.clip(y / image_height, 0.0, 1.0)), 6),
            ]
            for x, y in points
        ]
        rows.append(
            "0 "
            + " ".join(f"{value:.6f}" for vertex in normalized for value in vertex)
        )
        nested_ring_count = (
            sum(1 for item in hierarchy_rows if int(item[3]) == contour_index)
            if len(hierarchy_rows)
            else 0
        )
        records.append(
            {
                "region_id": candidate["region_id"],
                "component_id": component.get("component_id"),
                "raw_contour_index": contour_index,
                "normalized_vertices": normalized,
                "vector_basis": vector_basis,
                "nested_ring_count_not_represented_in_yolo": nested_ring_count,
                "authoritative_mask_rle": document,
                "geometry_metrics": component.get("geometry_metrics", {}),
                "appearance_metrics_recorded_but_not_filtered": component.get(
                    "appearance_metrics", {}
                ),
            }
        )
    return rows, records


def export_unfiltered_debug_visuals(
    configuration: LoadedConfiguration,
    *,
    parent_run: str,
    output_path: Path,
    start_camera_id: str,
    end_camera_id: str,
) -> Path:
    """Export a CSV-ordered camera slice from capture-floor masks, before policy."""
    parent_root = configuration.paths.run_root / parent_run
    input_manifest_path = parent_root / "input_manifest.json"
    candidate_root = parent_root / "checkpoints" / "candidate_store"
    if not input_manifest_path.is_file() or not candidate_root.is_dir():
        raise DebugVisualExportError(f"parent candidate store is incomplete: {parent_root}")
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    cameras = load_cameras(configuration.paths.camera_csv, configuration.paths.image_root)
    selected = _camera_interval(cameras, start_camera_id, end_camera_id)
    output_root = _safe_external_output_root(configuration, output_path)
    for relative in ("images", "labels", "metadata"):
        (output_root / relative).mkdir(parents=True, exist_ok=True)

    labels_by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_cameras: dict[str, set[str]] = defaultdict(set)
    for label in input_manifest["labels"]:
        labels_by_camera[label["source_camera_id"]].append(label)
        source_cameras[label["region_id"]].add(label["source_camera_id"].casefold())

    camera_records: list[dict[str, Any]] = []
    totals = defaultdict(int)
    for camera in selected:
        if camera.image_path is None:
            raise DebugVisualExportError(f"source image unavailable: {camera.camera_id}")
        checkpoint_path = candidate_root / f"{camera.camera_id}.json"
        if not checkpoint_path.is_file():
            raise DebugVisualExportError(f"candidate checkpoint unavailable: {camera.camera_id}")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        payload = checkpoint["payload"]
        source_rows, source_records = _source_rows(labels_by_camera.get(camera.camera_id, []))
        rows = list(source_rows)
        records = [
            dict(record, provenance="human_authored_source") for record in source_records
        ]
        captured_candidates = 0
        raw_components = 0
        for candidate in sorted(
            payload.get("candidates", []), key=lambda item: item["region_id"]
        ):
            # Prefer the exact human annotation in its own source camera and do
            # not duplicate it with a target projection of the same region.
            if camera.camera_id.casefold() in source_cameras.get(
                candidate["region_id"], set()
            ):
                continue
            components = [
                component
                for component in candidate.get("components", [])
                if component.get("mask_rle") is not None
            ]
            if not components:
                continue
            captured_candidates += 1
            for component in components:
                component_rows, component_records = _component_rows(candidate, component)
                base_index = len(rows)
                rows.extend(component_rows)
                records.extend(
                    dict(
                        record,
                        row_index=base_index + index,
                        provenance="prefilter_capture_mask",
                    )
                    for index, record in enumerate(component_records)
                )
                raw_components += 1

        _copy_verified(camera.image_path, output_root / "images" / camera.image_path.name)
        label_path = output_root / "labels" / f"{camera.camera_id}.txt"
        atomic_write_bytes(
            label_path,
            (("\n".join(rows) + "\n") if rows else "").encode("utf-8"),
        )
        metadata = {
            "schema_version": "approach3_unfiltered_debug_camera_v1",
            "camera_id": camera.camera_id,
            "image_name": camera.image_path.name,
            "source_label_count": len(source_rows),
            "captured_candidate_count": captured_candidates,
            "raw_component_count": raw_components,
            "written_row_count": len(rows),
            "filtering": {
                "policy_filtering_applied": False,
                "area_filtering_applied": False,
                "appearance_filtering_applied": False,
                "robust_surface_filtering_applied": False,
                "geometric_occlusion_from_parent_capture_preserved": True,
                "parent_capture_floor_preserved": True,
            },
            "label_rows": records,
            "parent_checkpoint": {
                "path": checkpoint_path.relative_to(parent_root).as_posix(),
                "sha256": sha256_file(checkpoint_path),
            },
        }
        metadata_path = output_root / "metadata" / f"{camera.camera_id}.json"
        atomic_write_json(metadata_path, metadata)
        camera_records.append(
            {
                "camera_id": camera.camera_id,
                "image_file": f"images/{camera.image_path.name}",
                "label_file": f"labels/{camera.camera_id}.txt",
                "metadata_file": f"metadata/{camera.camera_id}.json",
                "written_row_count": len(rows),
                "captured_candidate_count": captured_candidates,
            }
        )
        totals["images"] += 1
        totals["label_files"] += 1
        totals["label_rows"] += len(rows)
        totals["captured_candidates"] += captured_candidates
        totals["raw_components"] += raw_components

    manifest = {
        "schema_version": "approach3_unfiltered_debug_export_v1",
        "parent_run": parent_run,
        "camera_interval_basis": "inclusive_camera_csv_order",
        "start_camera_id": start_camera_id,
        "end_camera_id": end_camera_id,
        "counts": dict(sorted(totals.items())),
        "filtering": {
            "policy_filtering_applied": False,
            "area_filtering_applied": False,
            "appearance_filtering_applied": False,
            "robust_surface_filtering_applied": False,
            "note": "All masks present in the permissive parent capture checkpoint are written.",
        },
        "cameras": camera_records,
    }
    manifest_path = output_root / "metadata" / "debug_manifest.json"
    atomic_write_json(manifest_path, manifest)
    return manifest_path
