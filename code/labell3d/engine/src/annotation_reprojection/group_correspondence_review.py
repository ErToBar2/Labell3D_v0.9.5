from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .group_correspondence_evaluation import _load_cells, _resolve_recorded_path, _split_cells
from .hashing import atomic_write_bytes, atomic_write_json, canonical_json_sha256, sha256_file
from .mesh_cache import MeshCache
from .prediction_surface import CELL_DTYPE, atomic_write_npz
from .surface_evaluation import _bounds_for_cells, _face_areas, _membership, cell_areas


PROJECT_REVIEW_SCHEMA = "annotation_reprojection_surface_comparison_review_v2"
GT_ONLY_CLASS_ID = 100
PREDICTION_ONLY_CLASS_ID = 101
OVERLAP_CLASS_ID = 102
FULL_GT_REFERENCE_CLASS_ID = 103


class GroupCorrespondenceReviewError(RuntimeError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GroupCorrespondenceReviewError(f"cannot read JSON object {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise GroupCorrespondenceReviewError(f"JSON root is not an object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"line {line_number} is not an object")
                result.append(value)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise GroupCorrespondenceReviewError(f"cannot read JSONL {path}: {exc}") from exc
    return result


def _polygon_pixel_area(polygon: list[list[float]], width: int, height: int) -> int:
    if len(polygon) < 3:
        return 0
    values = np.asarray(polygon, dtype=np.float64)
    x = values[:, 0] * float(width)
    y = values[:, 1] * float(height)
    area = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    return max(0, int(round(area)))


def _gt_contributors(
    manifest: dict[str, Any],
    observations: dict[str, dict[str, Any]],
    fallback_observations: dict[str, dict[str, Any]],
    cameras: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    result = []
    for observation_id in manifest.get("contributing_observation_ids", []):
        raw = observations.get(str(observation_id))
        fallback = fallback_observations.get(str(observation_id))
        if raw is None and fallback is not None:
            raw = {
                "camera_id": fallback.get("image_id", ""),
                "observation_id": observation_id,
                "polygon_normalized": fallback.get("normalized_points", []),
            }
        if raw is None:
            continue
        raw_camera_id = str(raw.get("camera_id", ""))
        camera_id = next(
            (value for value in cameras if value.casefold() == raw_camera_id.casefold()),
            raw_camera_id,
        )
        camera = cameras.get(camera_id, {})
        polygon = raw.get("polygon_normalized", [])
        if not isinstance(polygon, list) or len(polygon) < 3:
            continue
        result.append({
            "schema_version": "annotation_reprojection_comparison_contributor_v1",
            "comparison_evidence_role": "ground_truth",
            "source_camera_id": camera_id,
            "observation_id": str(raw.get("observation_id", observation_id)),
            "component_id": str(raw.get("observation_id", observation_id)),
            "mapped_pixel_count": _polygon_pixel_area(
                polygon, int(camera.get("width", 0)), int(camera.get("height", 0))
            ),
            "normalized_polygon": polygon,
            "source_mask_rle": {},
            "prediction_confidence": None,
        })
    return result


def _prediction_contributors(
    prediction_ids: list[str], prediction_by_id: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for prediction_id in prediction_ids:
        for raw in prediction_by_id[prediction_id].get("contributing_observations", []):
            if not isinstance(raw, dict):
                continue
            result.append({
                **dict(raw),
                "comparison_evidence_role": "prediction",
                "prediction_id": prediction_id,
            })
    return result


def _representative(values: list[dict[str, Any]]) -> dict[str, Any]:
    if not values:
        raise GroupCorrespondenceReviewError("comparison instance has no source observation")
    return max(values, key=lambda item: (
        int(item.get("mapped_pixel_count", 0)),
        str(item.get("source_camera_id", "")),
    ))


def _unique_union(values: list[np.ndarray]) -> np.ndarray:
    present = [np.asarray(value, dtype=CELL_DTYPE) for value in values if len(value)]
    if not present:
        return np.empty(0, dtype=CELL_DTYPE)
    if len(present) == 1:
        return np.unique(present[0])
    return np.unique(np.concatenate(present))


def build_group_correspondence_project_review(
    *,
    mapped_gt_summary: Path,
    prediction_review: Path,
    correspondence_diagnostics: Path,
    mesh_cache_root: Path,
    gt_damage_manifest: Path,
    gt_projection_observations: Path,
    output_root: Path,
    hq_mesh_obj: Path | None = None,
    low_quality_supplement_mesh_obj: Path | None = None,
) -> Path:
    """Create a read-only project-wide visual branch for group correspondence.

    Navigation is one item per mapped GT instance.  For accepted merge/split
    groups, every group prediction is compared with each active GT instance;
    this keeps the pinned 2D GT panel singular and makes cross-GT bridge area
    visible as prediction-only surface for that active instance.
    """

    mapped_gt_summary = mapped_gt_summary.resolve(strict=True)
    prediction_review = prediction_review.resolve(strict=True)
    correspondence_diagnostics = correspondence_diagnostics.resolve(strict=True)
    mesh_cache_root = mesh_cache_root.resolve(strict=True)
    gt_damage_manifest = gt_damage_manifest.resolve(strict=True)
    gt_projection_observations = gt_projection_observations.resolve(strict=True)
    output_root = output_root.resolve(strict=False)
    output_root.mkdir(parents=True, exist_ok=True)

    baseline = _read_json(mapped_gt_summary)
    prediction = _read_json(prediction_review)
    diagnostics = _read_json(correspondence_diagnostics)
    mesh = MeshCache.open(mesh_cache_root)
    if baseline.get("identity", {}).get("mesh_sha256") != mesh.mesh_sha256:
        raise GroupCorrespondenceReviewError("mapped GT and review mesh identities differ")
    if prediction.get("mesh_sha256") != mesh.mesh_sha256:
        raise GroupCorrespondenceReviewError("mapped predictions and review mesh identities differ")

    ground_truth = baseline.get("ground_truth", {})
    gt_ids = [str(value) for value in ground_truth.get("group_ids", [])]
    gt_cells_path = _resolve_recorded_path(
        str(ground_truth["surface_cells_file"]), relative_to=mapped_gt_summary.parent
    )
    prediction_cells_path = _resolve_recorded_path(
        str(prediction["surface_cells_file"]), relative_to=prediction_review.parent
    )
    if sha256_file(gt_cells_path) != str(ground_truth["surface_cells_sha256"]):
        raise GroupCorrespondenceReviewError("mapped GT surface-cell hash differs")
    if sha256_file(prediction_cells_path) != str(prediction["surface_cells_sha256"]):
        raise GroupCorrespondenceReviewError("mapped prediction surface-cell hash differs")
    gt_cells, gt_offsets = _load_cells(
        gt_cells_path, cells_key="cells", offsets_key="group_offsets"
    )
    prediction_cells, prediction_offsets = _load_cells(
        prediction_cells_path, cells_key="cells", offsets_key="proposal_offsets"
    )
    gt_members = _split_cells(gt_cells, gt_offsets)
    prediction_members = _split_cells(prediction_cells, prediction_offsets)
    prediction_records = prediction.get("proposals", [])
    if len(prediction_records) != len(prediction_members):
        raise GroupCorrespondenceReviewError("prediction records and surface cells differ")
    prediction_by_id = {
        str(value["region_id"]): value for value in prediction_records
    }
    prediction_index = {
        str(value["region_id"]): index for index, value in enumerate(prediction_records)
    }

    cameras = {
        str(value["camera_id"]): value for value in prediction.get("camera_registry", [])
    }
    source_observations = {
        str(value["observation_id"]): value
        for value in _read_jsonl(gt_projection_observations)
    }
    polygon_manifest_path = gt_projection_observations.parent.parent / "polygon_manifest.jsonl"
    fallback_observations: dict[str, dict[str, Any]] = {}
    if polygon_manifest_path.is_file():
        for value in _read_jsonl(polygon_manifest_path):
            for observation_id in value.get("source_observation_ids", []):
                fallback_observations.setdefault(str(observation_id), value)
    damage_manifests = {
        str(value["damage_label"]): value for value in _read_jsonl(gt_damage_manifest)
    }
    missing_gt = sorted(set(gt_ids) - set(damage_manifests))
    if missing_gt:
        raise GroupCorrespondenceReviewError(
            f"GT source manifests are missing: {missing_gt[:5]}"
        )

    group_by_gt: dict[str, dict[str, Any]] = {}
    accepted_groups = diagnostics.get("accepted_groups", [])
    for group in accepted_groups:
        for gt_id in group.get("ground_truth_ids", []):
            if str(gt_id) in group_by_gt:
                raise GroupCorrespondenceReviewError(
                    f"accepted groups are not disjoint for {gt_id}"
                )
            group_by_gt[str(gt_id)] = group

    face_areas = _face_areas(mesh)
    visual_records: list[dict[str, Any]] = []
    visual_cells: list[np.ndarray] = []
    offsets = [0]
    aliases: dict[str, str] = {}
    comparison_instances: dict[str, dict[str, Any]] = {}

    def add_region(
        *, gt_id: str, suffix: str, cells: np.ndarray, class_id: int,
        category: str, contributors: list[dict[str, Any]], reasons: list[str],
        evidence: dict[str, Any],
    ) -> None:
        values = np.unique(np.asarray(cells, dtype=CELL_DTYPE))
        if not len(values):
            return
        representative = _representative(contributors)
        polygon = representative.get("normalized_polygon", [])
        if len(polygon) < 3:
            polygon = [[0.0, 0.0], [1e-6, 0.0], [0.0, 1e-6]]
        visual_id = f"{gt_id}::{suffix}"
        visual_records.append({
            "schema_version": "annotation_reprojection_surface_comparison_region_v2",
            "region_id": visual_id,
            "comparison_category": category,
            "observation_origin": "group_correspondence_project_review",
            "is_ground_truth": category in {"full_gt_reference", "fn"},
            "class_id": class_id,
            "status": "unreviewed",
            "reason_codes": reasons,
            "representative_source_camera_id": representative["source_camera_id"],
            "normalized_polygon": polygon,
            "source_mask_rle": representative.get("source_mask_rle", {}),
            "accepted_face_ids": np.unique(values["face_id"]).astype(int).tolist(),
            "component_ids": [visual_id],
            "contributing_observations": contributors,
            "evidence_support": evidence,
            "surface_area_m2": float(np.sum(cell_areas(face_areas, values))),
            "surface_cell_count": int(len(values)),
            "surface_cell_start": offsets[-1],
            "bounds_local": _bounds_for_cells(mesh, values),
        })
        visual_cells.append(values)
        offsets.append(offsets[-1] + len(values))
        aliases[visual_id] = gt_id

    for gt_index, gt_id in enumerate(gt_ids):
        gt = np.unique(np.asarray(gt_members[gt_index], dtype=CELL_DTYPE))
        gt_contributors = _gt_contributors(
            damage_manifests[gt_id], source_observations,
            fallback_observations, cameras
        )
        representative_gt = _representative(gt_contributors)
        group = group_by_gt.get(gt_id)
        prediction_ids = (
            [str(value) for value in group.get("prediction_ids", [])]
            if group is not None else []
        )
        missing_predictions = sorted(set(prediction_ids) - set(prediction_by_id))
        if missing_predictions:
            raise GroupCorrespondenceReviewError(
                f"group references missing predictions: {missing_predictions[:5]}"
            )
        pred = _unique_union([
            prediction_members[prediction_index[value]] for value in prediction_ids
        ])
        gt_in_pred, _ = _membership(pred, gt)
        pred_in_gt, _ = _membership(gt, pred)
        overlap = gt[gt_in_pred]
        gt_only = gt[~gt_in_pred]
        prediction_only = pred[~pred_in_gt]
        pred_contributors = _prediction_contributors(
            prediction_ids, prediction_by_id
        )
        correspondence_type = (
            str(group.get("correspondence_type", "matched"))
            if group is not None else "missed_gt"
        )
        group_id = str(group.get("group_id", "")) if group is not None else ""
        evidence = {
            "supporting_camera_count": len({
                str(value.get("source_camera_id", ""))
                for value in gt_contributors + pred_contributors
            }),
            "ground_truth_ids": [gt_id],
            "prediction_ids": prediction_ids,
            "match_kind": correspondence_type,
            "accepted_group_id": group_id or None,
        }
        add_region(
            gt_id=gt_id, suffix="00_gt_reference", cells=gt,
            class_id=FULL_GT_REFERENCE_CLASS_ID, category="full_gt_reference",
            contributors=gt_contributors, reasons=["full_ground_truth_reference"],
            evidence=evidence,
        )
        add_region(
            gt_id=gt_id, suffix="10_gt_only", cells=gt_only,
            class_id=GT_ONLY_CLASS_ID, category="fn",
            contributors=gt_contributors,
            reasons=["ground_truth_without_linked_prediction", correspondence_type],
            evidence=evidence,
        )
        if pred_contributors:
            add_region(
                gt_id=gt_id, suffix="20_prediction_only", cells=prediction_only,
                class_id=PREDICTION_ONLY_CLASS_ID, category="fp",
                contributors=pred_contributors,
                reasons=["linked_prediction_outside_active_gt", correspondence_type],
                evidence=evidence,
            )
            add_region(
                gt_id=gt_id, suffix="30_overlap", cells=overlap,
                class_id=OVERLAP_CLASS_ID, category="tp",
                contributors=gt_contributors + pred_contributors,
                reasons=["exact_gt_prediction_surface_overlap", correspondence_type],
                evidence=evidence,
            )
        match_label = (
            f"{group_id} · {correspondence_type} · "
            f"{len(prediction_ids)} prediction(s) / "
            f"{int(group.get('ground_truth_count', 1))} GT"
            if group is not None else
            "Missed GT · no accepted correspondence group"
        )
        comparison_instances[gt_id] = {
            "ground_truth": {
                "ground_truth_id": gt_id,
                "source_camera_id": representative_gt["source_camera_id"],
                "normalized_polygon": representative_gt["normalized_polygon"],
                "observation_id": representative_gt["observation_id"],
            },
            "accepted_group_id": group_id or None,
            "correspondence_type": correspondence_type,
            "group_ground_truth_ids": (
                list(map(str, group.get("ground_truth_ids", []))) if group else [gt_id]
            ),
            "prediction_ids": prediction_ids,
            "prediction_observations": pred_contributors,
            "match_label": match_label,
        }

    cells_path = output_root / "group_correspondence_project_cells.npz"
    cells_hash = atomic_write_npz(
        cells_path,
        cells=(
            np.concatenate(visual_cells)
            if visual_cells else np.empty(0, dtype=CELL_DTYPE)
        ),
        proposal_offsets=np.asarray(offsets, dtype=np.uint64),
    )
    hq_mesh = (hq_mesh_obj or Path(str(prediction["mesh_obj"]))).resolve(strict=True)
    supplement = (
        low_quality_supplement_mesh_obj.resolve(strict=True)
        if low_quality_supplement_mesh_obj is not None else None
    )
    evaluation_identity = canonical_json_sha256({
        "mapped_gt_summary_sha256": sha256_file(mapped_gt_summary),
        "prediction_review_sha256": sha256_file(prediction_review),
        "correspondence_diagnostics_sha256": sha256_file(correspondence_diagnostics),
        "mesh_sha256": mesh.mesh_sha256,
        "layout": "project_gt_instance_1_plus_3_v1",
    })
    review = {
        "schema_version": PROJECT_REVIEW_SCHEMA,
        "review_mode": "prediction_inspection",
        "analysis_mode": "surface_comparison",
        "run_identity": evaluation_identity,
        "run_root": str(output_root),
        "cache_root": str(prediction["cache_root"]),
        "mesh_obj": str(hq_mesh),
        "mesh_cache_root": str(mesh_cache_root),
        "mesh_sha256": mesh.mesh_sha256,
        "mesh_roles": {
            "visible_base": {
                "quality": "high",
                "mesh_obj": str(hq_mesh),
                "mesh_sha256": mesh.mesh_sha256,
            },
            "mapping_supplement": {
                "quality": "low",
                "mesh_obj": str(supplement) if supplement else None,
                "usage": "supplement_only_not_visible_base",
            },
        },
        "camera_csv": str(prediction["camera_csv"]),
        "image_root": str(prediction.get("image_root", "")),
        "predictions_jsonl": str(
            prediction.get("predictions_jsonl", prediction_review)
        ),
        "prediction_jsonl_sha256": prediction.get("prediction_jsonl_sha256"),
        "surface_coordinate_system": prediction["surface_coordinate_system"],
        "surface_cells_file": str(cells_path),
        "surface_cells_sha256": cells_hash,
        "camera_registry": prediction["camera_registry"],
        "class_catalog": [
            {"id": GT_ONLY_CLASS_ID, "name": "GT only / false negative", "color_rgb": [255, 212, 0]},
            {"id": PREDICTION_ONLY_CLASS_ID, "name": "Prediction only / false positive", "color_rgb": [22, 139, 255]},
            {"id": OVERLAP_CLASS_ID, "name": "GT + prediction / true positive", "color_rgb": [36, 199, 106]},
            {"id": FULL_GT_REFERENCE_CLASS_ID, "name": "Full GT reference", "color_rgb": [255, 212, 0]},
        ],
        "region_aliases": aliases,
        "comparison_instances": comparison_instances,
        "proposals": visual_records,
        "summary": {
            "ground_truth_instance_count": len(gt_ids),
            "accepted_group_count": len(accepted_groups),
            "accepted_prediction_count": len({
                str(prediction_id)
                for group in accepted_groups
                for prediction_id in group.get("prediction_ids", [])
            }),
            "total_prediction_count": len(prediction_records),
            "comparison_region_count": len(visual_records),
            "metrics_summary": str(mapped_gt_summary.parent.parent / "group_correspondence_v1" / "metrics_summary.json"),
        },
        "comparison_contract": {
            "navigation_unit": "one_canonical_mapped_gt_instance",
            "two_dimensional_layout": "one_gt_source_plus_three_prediction_images",
            "prediction_panel_content": "all_linked_prediction_regions_on_that_source_image",
            "yellow": "ground_truth_without_linked_prediction_false_negative",
            "blue": "linked_prediction_outside_active_ground_truth",
            "green": "exact_common_surface_cell",
            "unmatched_predictions": (
                "reported in project metrics but intentionally not attached to an arbitrary GT instance"
            ),
        },
    }
    review_path = output_root / "analysis_visual_review.json"
    atomic_write_json(review_path, review)
    repository = Path(__file__).resolve().parents[2]
    launcher = (
        "@echo off\r\n"
        "@chcp 65001 >nul\r\n"
        "setlocal\r\n"
        f"set \"ANNOTATION_REPROJECTION_ROOT={repository}\"\r\n"
        f"set \"PYTHONPATH={repository / 'src'}\"\r\n"
        f'"{Path(sys.executable).resolve()}" -m '
        "annotation_reprojection.surface_evaluation_cli open-review "
        '--output-root "%~dp0."\r\n'
        "if errorlevel 1 pause\r\n"
    )
    atomic_write_bytes(
        output_root / "Open_Project_Group_Comparison.bat",
        launcher.encode("utf-8-sig"),
    )
    return review_path
