from __future__ import annotations

import copy
import json
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import cv2
from PIL import Image

from .config import LoadedConfiguration
from .hashing import atomic_write_bytes, atomic_write_json, canonical_json_sha256, sha256_file
from .inputs import build_image_index, load_cameras, load_polygon_labels
from .progress import ProgressReporter
from .rle import decode_binary_mask, encode_binary_mask_roi
from .serialization import label_to_dict
from .visible_dataset import (
    _copy_checkpoint_stage,
    _copy_verified,
    _safe_external_output_root,
    _source_rows,
    _target_rows_with_diagnostics,
    TargetRowsResult,
)


class RobustExportError(RuntimeError):
    pass


def _write_rows(path: Path, rows: list[str]) -> None:
    atomic_write_bytes(path, (("\n".join(rows) + "\n") if rows else "").encode("utf-8"))


def _without_source_camera_targets(camera: dict[str, Any], sources: dict[str, set[str]]) -> dict[str, Any]:
    value = copy.deepcopy(camera)
    camera_id = value["camera_id"].casefold()
    for candidate in value.get("candidates", []):
        if camera_id not in {item.casefold() for item in sources.get(candidate["region_id"], set())}:
            continue
        for component in candidate.get("components", []):
            component["decision"] = {
                **component["decision"], "status": "source_observation_not_duplicate_target",
                "reason_codes": ["source_camera_excluded_from_target_projection"],
            }
    return value


def _provisional_trainable(component: dict[str, Any]) -> bool:
    """Defence-in-depth gates for non-training review TXT rows."""
    if "mask_rle" not in component:
        return False
    pixels = int(decode_binary_mask(component["mask_rle"]).sum())
    if pixels < 500:
        return False
    geometry = component.get("decision", {}).get("geometry_metrics", {})
    long_axis = float(geometry.get("projected_long_axis_px", 0.0))
    short_axis = float(geometry.get("projected_short_axis_px", 0.0))
    if (
        long_axis / max(short_axis, 1e-9) >= 4.0
        and float(geometry.get("transverse_width_p20_px", 0.0)) < 8.0
    ):
        return False
    return True


def _provisional_camera(camera: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(camera)
    for candidate in value.get("candidates", []):
        ambiguous = [
            component for component in candidate.get("components", [])
            if (
                component["decision"]["status"] == "ambiguous"
                and _provisional_trainable(component)
            )
        ]
        # Pathological raster fragmentation is authoritative in metadata but
        # must not make provisional YOLO writing quadratic. Collapse it to one
        # logical-region mask; this remains provisional and is never mixed with
        # training labels.
        if len(ambiguous) > 16:
            local_masks: list[tuple[np.ndarray, int, int]] = []
            for component in ambiguous:
                document = component["mask_rle"]
                roi = document.get("roi")
                if roi is None:
                    local_masks.append((decode_binary_mask(document), 0, 0))
                else:
                    x, y, width, height = (int(item) for item in roi)
                    local = {**document, "size": [height, width]}; local.pop("roi", None)
                    local_masks.append((decode_binary_mask(local), x, y))
            x0 = min(item[1] for item in local_masks); y0 = min(item[2] for item in local_masks)
            x1 = max(item[1] + item[0].shape[1] for item in local_masks)
            y1 = max(item[2] + item[0].shape[0] for item in local_masks)
            union = np.zeros((y1-y0, x1-x0), dtype=bool)
            for mask, x, y in local_masks:
                union[y-y0:y-y0+mask.shape[0], x-x0:x-x0+mask.shape[1]] |= mask
            image_shape = tuple(int(item) for item in ambiguous[0]["mask_rle"]["size"])
            first = copy.deepcopy(ambiguous[0])
            first["component_id"] = 0
            first["mask_rle"] = encode_binary_mask_roi(
                union, image_shape=image_shape, offset_xy=(x0, y0)
            )
            first["decision"] = {
                **first["decision"], "status": "accepted",
                "reason_codes": sorted(set(first["decision"].get("reason_codes", [])) | {
                    "provisional_only", "provisional_fragment_union"
                }),
            }
            candidate["components"] = [
                component for component in candidate["components"] if component not in ambiguous
            ] + [first]
            continue
        for component in candidate.get("components", []):
            if (
                component["decision"]["status"] == "ambiguous"
                and _provisional_trainable(component)
            ):
                component["decision"] = {
                    **component["decision"], "status": "accepted",
                    "reason_codes": sorted(set(component["decision"].get("reason_codes", [])) | {"provisional_only"}),
                }
    return value


def _fast_provisional_rows(camera: dict[str, Any]) -> TargetRowsResult:
    """Fast contours for explicitly non-training provisional annotations."""
    rows: list[str] = []
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for candidate in sorted(camera.get("candidates", []), key=lambda value: value["region_id"]):
        for component in candidate.get("components", []):
            if component["decision"]["status"] != "accepted" or "mask_rle" not in component:
                continue
            document = component["mask_rle"]
            image_height, image_width = (int(value) for value in document["size"])
            roi = document.get("roi")
            if roi is None:
                mask, offset_x, offset_y = decode_binary_mask(document), 0, 0
            else:
                offset_x, offset_y, width, height = (int(value) for value in roi)
                local = {**document, "size": [height, width]}; local.pop("roi", None)
                mask = decode_binary_mask(local)
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            contours = sorted(contours, key=lambda value: (-float(cv2.contourArea(value)), tuple(value.reshape(-1, 2)[0])))
            emitted = 0
            for contour in contours:
                approximation = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
                if len(approximation) < 3 or abs(float(cv2.contourArea(approximation))) < 0.5:
                    continue
                vertices = [
                    [
                        round(float(np.clip((x + offset_x + 0.5) / image_width, 0.0, 1.0)), 6),
                        round(float(np.clip((y + offset_y + 0.5) / image_height, 0.0, 1.0)), 6),
                    ]
                    for x, y in approximation
                ]
                row_index = len(rows)
                rows.append("0 " + " ".join(f"{value:.6f}" for vertex in vertices for value in vertex))
                records.append({
                    "row_index": row_index, "class_id": 0,
                    "region_id": candidate["region_id"],
                    "component_id": component.get("component_id"),
                    "normalized_vertices": vertices,
                    "visibility_basis": "provisional_fast_contour_non_training",
                    "authoritative_mask_rle": document,
                    "decision": component["decision"],
                })
                emitted += 1
            if not emitted:
                failures.append({
                    "region_id": candidate["region_id"],
                    "component_id": component.get("component_id"),
                    "reason_code": "provisional_contour_unavailable",
                    "authoritative_mask_rle": document,
                })
    return TargetRowsResult(rows=rows, records=records, failures=failures)


def export_robust_dataset(configuration: LoadedConfiguration, *, run_name: str,
                          output_path: Path) -> Path:
    run_root = configuration.paths.run_root / run_name
    summary_path = run_root / "summary.json"
    if not summary_path.is_file():
        raise RobustExportError("robust pipeline has not completed")
    run_manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
    parent_root = configuration.paths.run_root / run_manifest["parent_run"]
    input_manifest = json.loads((parent_root / "input_manifest.json").read_text(encoding="utf-8"))
    output_root = _safe_external_output_root(configuration, output_path)
    output_root.mkdir(parents=True, exist_ok=True)
    for relative in (
        "images", "labels", "metadata/images", "metadata/container",
        "NeedsReview/images", "NeedsReview/labels_provisional",
        "NeedsReview/metadata",
    ):
        (output_root / relative).mkdir(parents=True, exist_ok=True)

    cameras = {camera.camera_id: camera for camera in load_cameras(
        configuration.paths.camera_csv, configuration.paths.image_root
    )}
    labels_by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_cameras: dict[str, set[str]] = defaultdict(set)
    for label in input_manifest["labels"]:
        labels_by_camera[label["source_camera_id"]].append(label)
        source_cameras[label["region_id"]].add(label["source_camera_id"])
    source_only_images: dict[str, Path] = {}
    uncalibrated_specs = input_manifest.get("uncalibrated_source_labels", [])
    if uncalibrated_specs:
        image_index = build_image_index(configuration.paths.image_root)
        source_only_dimensions: dict[str, tuple[int, int]] = {}
        for spec in uncalibrated_specs:
            camera_id = Path(spec["relative_path"]).stem
            image_path = image_index.get(camera_id.casefold())
            if image_path is None:
                raise RobustExportError(
                    f"uncalibrated source image is unavailable: {camera_id}"
                )
            with Image.open(image_path) as opened:
                source_only_dimensions[camera_id.casefold()] = opened.size
            source_only_images[camera_id] = image_path
        source_only_labels = load_polygon_labels(
            configuration.paths.mapping_gt_root,
            source_only_dimensions,
            class_ids=(0,),
            label_enlargement_factor=1.0,
            skip_uncalibrated_camera_labels=True,
        )
        for label in source_only_labels:
            document = label_to_dict(label)
            labels_by_camera[label.source_camera_id].append(document)
            source_cameras[label.region_id].add(label.source_camera_id)

    assignments: list[dict[str, Any]] = []
    main_ids: set[str] = set()
    difficult_ids: set[str] = set()
    counts = defaultdict(int)
    delta_stage = str(
        json.loads(summary_path.read_text(encoding="utf-8")).get(
            "candidate_delta_stage", "candidate_delta_v3"
        )
    )
    delta_paths = sorted((run_root / "checkpoints" / delta_stage).glob("*.json"))
    progress = ProgressReporter(run_root / "export_state.json")
    copy_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="approach3-export")
    copy_futures: list[Future[None]] = []
    try:
      for index, path in enumerate(delta_paths, start=1):
        delta = json.loads(path.read_text(encoding="utf-8"))["payload"]
        camera_id = delta["camera_id"]
        if index % 25 == 0 or index == len(delta_paths):
            progress.update(stage="robust_dataset_export", completed=index - 1,
                            total=len(delta_paths), current_id=camera_id)
        camera = cameras[camera_id]
        if camera.image_path is None:
            continue
        clean = _without_source_camera_targets(delta, source_cameras)
        source_rows, source_records = _source_rows(labels_by_camera.get(camera_id, []))
        role = delta["camera_status"]
        unresolved = list(delta.get("unresolved_meaningful_components", []))
        target = (
            _target_rows_with_diagnostics(clean, allow_exact_cell_fallback=False)
            if role == "main_eligible"
            else TargetRowsResult(rows=[], records=[], failures=[])
        )
        unresolved.extend(target.failures)
        if role == "main_eligible" and not unresolved:
            rows = source_rows + target.rows
            if not rows:
                continue
            if camera_id in difficult_ids:
                raise RobustExportError(f"camera assigned to both main and NeedsReview: {camera_id}")
            main_ids.add(camera_id)
            image_target = output_root / "images" / camera.image_path.name
            label_target = output_root / "labels" / f"{camera_id}.txt"
            metadata_target = output_root / "metadata" / "images" / f"{camera_id}.json"
            records = source_records + [dict(item, row_index=item["row_index"] + len(source_rows)) for item in target.records]
            assignment = "main"
        elif role == "needs_review" or unresolved:
            if camera_id in main_ids:
                raise RobustExportError(f"camera assigned to both main and NeedsReview: {camera_id}")
            difficult_ids.add(camera_id)
            provisional = _fast_provisional_rows(_provisional_camera(clean))
            rows = source_rows + provisional.rows
            if not rows and not unresolved:
                continue
            image_target = output_root / "NeedsReview" / "images" / camera.image_path.name
            label_target = output_root / "NeedsReview" / "labels_provisional" / f"{camera_id}.txt"
            metadata_target = output_root / "NeedsReview" / "metadata" / f"{camera_id}.json"
            records = source_records + [dict(item, row_index=item["row_index"] + len(source_rows)) for item in provisional.records]
            assignment = "needs_review"
            unresolved.extend(provisional.failures)
        else:
            continue
        copy_futures.append(copy_pool.submit(_copy_verified, camera.image_path, image_target))
        _write_rows(label_target, rows)
        metadata = {
            "schema_version": "approach3_robust_export_image_v1",
            "camera_id": camera_id, "image_name": camera.image_path.name,
            "assignment": assignment, "label_file": label_target.relative_to(output_root).as_posix(),
            "label_rows": records, "unresolved": unresolved,
            "camera_alignment": delta["alignment"],
            "parent_candidate_sha256": delta["parent_candidate_sha256"],
            "candidate_delta_sha256": sha256_file(path),
        }
        atomic_write_json(metadata_target, metadata)
        assignments.append({
            "camera_id": camera_id, "assignment": assignment,
            "image_file": image_target.relative_to(output_root).as_posix(),
            "label_file": label_target.relative_to(output_root).as_posix(),
            "metadata_file": metadata_target.relative_to(output_root).as_posix(),
            "row_count": len(rows), "unresolved_count": len(unresolved),
        })
        counts[assignment] += 1
        counts["label_rows"] += len(rows)
      for camera_id, image_path in sorted(source_only_images.items()):
        rows, records = _source_rows(labels_by_camera[camera_id])
        if not rows:
            continue
        if camera_id in main_ids or camera_id in difficult_ids:
            raise RobustExportError(
                f"uncalibrated source camera unexpectedly has a rendered assignment: {camera_id}"
            )
        main_ids.add(camera_id)
        image_target = output_root / "images" / image_path.name
        label_target = output_root / "labels" / f"{camera_id}.txt"
        metadata_target = output_root / "metadata" / "images" / f"{camera_id}.json"
        for record in records:
            record["source_camera_calibration"] = "unavailable"
            record["projection_eligibility"] = "source_only"
        copy_futures.append(copy_pool.submit(_copy_verified, image_path, image_target))
        _write_rows(label_target, rows)
        metadata = {
            "schema_version": "approach3_robust_export_image_v1",
            "camera_id": camera_id,
            "image_name": image_path.name,
            "assignment": "main",
            "label_file": label_target.relative_to(output_root).as_posix(),
            "label_rows": records,
            "unresolved": [],
            "camera_alignment": None,
            "parent_candidate_sha256": None,
            "candidate_delta_sha256": None,
            "source_only_uncalibrated_camera": True,
            "reason_code": "missing_calibrated_camera",
        }
        atomic_write_json(metadata_target, metadata)
        assignments.append({
            "camera_id": camera_id,
            "assignment": "main",
            "image_file": image_target.relative_to(output_root).as_posix(),
            "label_file": label_target.relative_to(output_root).as_posix(),
            "metadata_file": metadata_target.relative_to(output_root).as_posix(),
            "row_count": len(rows),
            "unresolved_count": 0,
            "source_only_uncalibrated_camera": True,
        })
        counts["main"] += 1
        counts["label_rows"] += len(rows)
        counts["source_only_uncalibrated_images"] += 1
        counts["source_only_uncalibrated_label_rows"] += len(rows)
      for future in copy_futures:
          future.result()
    finally:
      copy_pool.shutdown(wait=True, cancel_futures=True)

    if main_ids & difficult_ids:
        raise RobustExportError("main and NeedsReview image sets overlap")
    container_root = output_root / "metadata" / "container"
    stage_records = {
        stage: _copy_checkpoint_stage(run_root, container_root, stage)
        for stage in ("filtered_surface_evidence", "camera_alignment", delta_stage)
    }
    for name in ("run_manifest.json", "robustness_audit.json", "trajectory_audit.json",
                 "summary.json", "exact_surface_overlap_groups.json"):
        source = run_root / name
        if source.is_file():
            _copy_verified(source, container_root / name)
    parent_references = {}
    for name in ("input_manifest.json", "checkpoints/implicit_surface_evidence.manifest.json",
                 "checkpoints/candidate_store.manifest.json"):
        source = parent_root / name
        parent_references[name] = {"sha256": sha256_file(source), "size": source.stat().st_size}
    manifest = {
        "schema_version": "approach3_robust_dataset_manifest_v2",
        "run_name": run_name, "parent_run": run_manifest["parent_run"],
        "input_identity": input_manifest["input_identity"],
        "class_ids": [0], "label_enlargement_factor": 1.0,
        "source_label_count": len(input_manifest["labels"]) + counts["source_only_uncalibrated_label_rows"],
        "projectable_source_label_count": len(input_manifest["labels"]),
        "source_only_uncalibrated_label_count": counts["source_only_uncalibrated_label_rows"],
        "assignments": sorted(assignments, key=lambda item: item["camera_id"]),
        "counts": dict(sorted(counts.items())),
        "main_and_needs_review_disjoint": not bool(main_ids & difficult_ids),
        "review_folder": "NeedsReview",
        "provisional_labels_are_training_labels": False,
        "parent_checkpoint_references": parent_references,
        "container_checkpoint_units": stage_records,
        "visual_overlay_tree_generated": False,
    }
    manifest_path = output_root / "metadata" / "approach3_robust_dataset_manifest.json"
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(output_root / "metadata" / "summary.json", {
        "schema_version": "approach3_robust_export_summary_v2",
        "main_image_count": len(main_ids), "needs_review_image_count": len(difficult_ids),
        "label_row_count": counts["label_rows"],
        "manifest_sha256": sha256_file(manifest_path),
        "export_identity": canonical_json_sha256({
            "run_identity": run_manifest["run_identity"],
            "assignments": manifest["assignments"],
        }),
    })
    progress.update(stage="robust_dataset_export", completed=len(delta_paths),
                    total=len(delta_paths), current_id=run_name, status="complete")
    return manifest_path
