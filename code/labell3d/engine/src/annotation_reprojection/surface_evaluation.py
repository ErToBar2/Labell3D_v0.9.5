from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment

from .hashing import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_sha256,
    sha256_file,
)
from .inputs import load_cameras
from .mesh_cache import MeshCache
from .meshlet_renderer import MeshletGBufferRenderer
from .meshlets import MeshletCache, ensure_meshlet_cache
from .prediction_surface import (
    CELL_DTYPE,
    SURFACE_CELL_SCHEMA,
    atomic_write_npz,
    ensure_surface_cell_face_resolutions,
    quantize_surface_cells,
)
from .rle import decode_binary_mask_roi


COMPARISON_SCHEMA = "annotation_reprojection_3d_surface_evaluation_v1"
VISUAL_REVIEW_SCHEMA = "annotation_reprojection_surface_comparison_review_v2"

GT_ONLY_CLASS_ID = 100
PREDICTION_ONLY_CLASS_ID = 101
OVERLAP_CLASS_ID = 102
FULL_GT_REFERENCE_CLASS_ID = 103


COMPARISON_CATEGORY_METADATA: dict[str, tuple[int, str, str]] = {
    "fn": (GT_ONLY_CLASS_ID, "false_negative_ground_truth_only", "rejected"),
    "fp": (PREDICTION_ONLY_CLASS_ID, "false_positive_prediction_only", "needs_review"),
    "tp": (OVERLAP_CLASS_ID, "true_positive_surface_overlap", "accepted"),
}


class SurfaceEvaluationError(RuntimeError):
    pass


@dataclass(frozen=True)
class InspectorMatchingPolicy:
    """Granularity-tolerant association plus an explicit anti-blanket guard.

    The overlap coefficient is intersection/min(area A, area B).  It is high
    when a small bar prediction lies inside a large GT annotation and when a
    large semantic prediction encloses several smaller GT annotations.  It is
    deliberately *not* used as a delineation score: surface-area precision is
    always reported beside it and prevents whole-bridge predictions from
    looking useful.
    """

    minimum_overlap_coefficient: float = 0.10
    minimum_shared_cells: int = 3
    minimum_surface_precision_guard: float = 0.10
    maximum_prediction_to_gt_area_ratio_guard: float = 10.0
    one_to_one_iou_thresholds: tuple[float, ...] = (0.10, 0.25, 0.50)

    def __post_init__(self) -> None:
        if not 0.0 < self.minimum_overlap_coefficient <= 1.0:
            raise ValueError("minimum_overlap_coefficient must be in (0, 1]")
        if self.minimum_shared_cells < 1:
            raise ValueError("minimum_shared_cells must be positive")
        if not 0.0 <= self.minimum_surface_precision_guard <= 1.0:
            raise ValueError("minimum_surface_precision_guard must be in [0, 1]")
        if self.maximum_prediction_to_gt_area_ratio_guard <= 0.0:
            raise ValueError("maximum_prediction_to_gt_area_ratio_guard must be positive")


class _UnionFind:
    def __init__(self, count: int):
        self.parent = list(range(count))
        self.rank = [0] * count

    def find(self, value: int) -> int:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            following = self.parent[value]
            self.parent[value] = root
            value = following
        return root

    def union(self, first: int, second: int) -> None:
        a, b = self.find(first), self.find(second)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator > 0.0 else None


def _f_beta(precision: float | None, recall: float | None, beta: float) -> float | None:
    if precision is None or recall is None:
        return None
    beta2 = beta * beta
    denominator = beta2 * precision + recall
    if denominator <= 0.0:
        return 0.0
    return float((1.0 + beta2) * precision * recall / denominator)


def confusion_metrics(tp: float, fp: float, fn: float) -> dict[str, Any]:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return {
        "true_positive_area_m2": float(tp),
        "false_positive_area_m2": float(fp),
        "false_negative_area_m2": float(fn),
        "precision": precision,
        "recall": recall,
        "f1_dice": _f_beta(precision, recall, 1.0),
        "f2": _f_beta(precision, recall, 2.0),
        "surface_iou": _ratio(tp, tp + fp + fn),
    }


def inspector_graph_metrics(
    *,
    gt_ids: list[str],
    prediction_ids: list[str],
    gt_areas: np.ndarray,
    prediction_areas: np.ndarray,
    intersection_areas: np.ndarray,
    intersection_cells: np.ndarray,
    surface: dict[str, Any],
    policy: InspectorMatchingPolicy,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Build granularity-invariant bipartite match components.

    Returns summary, edges, and deterministic GT/prediction cluster IDs.
    """

    gt_count, prediction_count = len(gt_ids), len(prediction_ids)
    if intersection_areas.shape != (gt_count, prediction_count):
        raise ValueError("intersection matrix shape differs from identifiers")
    denominator = np.minimum(gt_areas[:, None], prediction_areas[None, :])
    coefficient = np.divide(
        intersection_areas,
        denominator,
        out=np.zeros_like(intersection_areas, dtype=np.float64),
        where=denominator > 0.0,
    )
    edge_mask = (
        (coefficient >= policy.minimum_overlap_coefficient)
        & (intersection_cells >= policy.minimum_shared_cells)
    )
    gt_indexes, prediction_indexes = np.nonzero(edge_mask)
    union = _UnionFind(gt_count + prediction_count)
    edges: list[dict[str, Any]] = []
    for gt_index, prediction_index in zip(gt_indexes, prediction_indexes, strict=True):
        union.union(int(gt_index), gt_count + int(prediction_index))
        intersection = float(intersection_areas[gt_index, prediction_index])
        edges.append({
            "ground_truth_id": gt_ids[int(gt_index)],
            "prediction_id": prediction_ids[int(prediction_index)],
            "intersection_area_m2": intersection,
            "shared_cell_count": int(intersection_cells[gt_index, prediction_index]),
            "overlap_coefficient": float(coefficient[gt_index, prediction_index]),
            "ground_truth_coverage": _ratio(intersection, float(gt_areas[gt_index])),
            "prediction_purity": _ratio(intersection, float(prediction_areas[prediction_index])),
        })

    roots = sorted({union.find(index) for index in range(gt_count + prediction_count)})
    root_to_cluster = {root: index for index, root in enumerate(roots)}
    gt_clusters = np.asarray(
        [root_to_cluster[union.find(index)] for index in range(gt_count)], dtype=np.int32
    )
    prediction_clusters = np.asarray(
        [
            root_to_cluster[union.find(gt_count + index)]
            for index in range(prediction_count)
        ],
        dtype=np.int32,
    )
    matched_gt = np.unique(gt_indexes)
    matched_prediction = np.unique(prediction_indexes)
    detection_precision = _ratio(len(matched_prediction), prediction_count)
    detection_recall = _ratio(len(matched_gt), gt_count)
    inspector_f2 = _f_beta(detection_precision, detection_recall, 2.0)
    surface_precision = surface.get("precision")
    surface_f2 = surface.get("f2")
    prediction_to_gt_ratio = _ratio(
        float(np.sum(prediction_areas)), float(np.sum(gt_areas))
    )
    blanket_guard_passed = bool(
        surface_precision is not None
        and surface_precision >= policy.minimum_surface_precision_guard
        and prediction_to_gt_ratio is not None
        and prediction_to_gt_ratio <= policy.maximum_prediction_to_gt_area_ratio_guard
    )
    joint = None
    if inspector_f2 is not None and surface_f2 is not None:
        joint = (
            0.0
            if inspector_f2 + surface_f2 <= 0.0
            else float(2.0 * inspector_f2 * surface_f2 / (inspector_f2 + surface_f2))
        )
    summary = {
        "matching_strategy": "many_to_many_overlap_coefficient_graph",
        "ground_truth_region_count": gt_count,
        "prediction_proposal_count": prediction_count,
        "matched_ground_truth_region_count": int(len(matched_gt)),
        "matched_prediction_proposal_count": int(len(matched_prediction)),
        "unmatched_ground_truth_region_count": int(gt_count - len(matched_gt)),
        "unmatched_prediction_proposal_count": int(prediction_count - len(matched_prediction)),
        "precision": detection_precision,
        "recall": detection_recall,
        "f2": inspector_f2,
        "edge_count": len(edges),
        "match_cluster_count": len(roots),
        "prediction_to_gt_area_ratio": prediction_to_gt_ratio,
        "blanket_prediction_guard": {
            "passed": blanket_guard_passed,
            "surface_precision": surface_precision,
            "minimum_surface_precision": policy.minimum_surface_precision_guard,
            "maximum_prediction_to_gt_area_ratio": (
                policy.maximum_prediction_to_gt_area_ratio_guard
            ),
            "reason": (
                "inspector_detection_is_reportable_with_surface_guard"
                if blanket_guard_passed
                else "inspector_detection_must_not_be_reported_without_surface_metrics"
            ),
        },
        "joint_detection_delineation_f2": joint,
        "joint_score_kind": (
            "harmonic_mean_of_inspector_f2_and_surface_f2_nonstandard_summary"
        ),
    }
    return summary, edges, gt_clusters, prediction_clusters


def one_to_one_metrics(
    *,
    gt_ids: list[str],
    prediction_ids: list[str],
    gt_areas: np.ndarray,
    prediction_areas: np.ndarray,
    intersection_areas: np.ndarray,
    thresholds: Iterable[float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    union = gt_areas[:, None] + prediction_areas[None, :] - intersection_areas
    iou = np.divide(
        intersection_areas,
        union,
        out=np.zeros_like(intersection_areas, dtype=np.float64),
        where=union > 0.0,
    )
    if len(gt_ids) and len(prediction_ids):
        rows, columns = linear_sum_assignment(iou, maximize=True)
    else:
        rows = columns = np.empty(0, dtype=np.int64)
    assignments = [
        {
            "ground_truth_id": gt_ids[int(row)],
            "prediction_id": prediction_ids[int(column)],
            "iou": float(iou[row, column]),
            "intersection_area_m2": float(intersection_areas[row, column]),
        }
        for row, column in zip(rows, columns, strict=True)
        if intersection_areas[row, column] > 0.0
    ]
    metrics: dict[str, Any] = {
        "matching_strategy": "hungarian_maximum_iou_secondary_2d_comparability",
        "thresholds": {},
    }
    for threshold in thresholds:
        accepted = [item for item in assignments if item["iou"] >= float(threshold)]
        tp = len(accepted)
        fp = len(prediction_ids) - tp
        fn = len(gt_ids) - tp
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        metrics["thresholds"][f"{float(threshold):.2f}"] = {
            "true_positive_instances": tp,
            "false_positive_instances": fp,
            "false_negative_instances": fn,
            "precision": precision,
            "recall": recall,
            "f2": _f_beta(precision, recall, 2.0),
        }
    return metrics, assignments


def _cell_equality(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    result = np.ones(len(first), dtype=np.bool_)
    for field in CELL_DTYPE.names or ():
        result &= first[field] == second[field]
    return result


def _membership(sorted_cells: np.ndarray, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return exact membership and insertion indexes for structured cells."""

    if not len(queries):
        return np.empty(0, dtype=np.bool_), np.empty(0, dtype=np.int64)
    if not len(sorted_cells):
        return np.zeros(len(queries), dtype=np.bool_), np.zeros(len(queries), dtype=np.int64)
    indexes = np.searchsorted(sorted_cells, queries)
    inside = indexes < len(sorted_cells)
    matches = np.zeros(len(queries), dtype=np.bool_)
    valid = np.flatnonzero(inside)
    if len(valid):
        matches[valid] = _cell_equality(sorted_cells[indexes[valid]], queries[valid])
    return matches, indexes


def _unique_sorted_cells_with_owner(
    cells: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    counts = np.diff(offsets.astype(np.int64))
    owners = np.repeat(np.arange(len(counts), dtype=np.uint32), counts)
    if len(owners) != len(cells):
        raise SurfaceEvaluationError("surface-cell offsets do not cover the cell array")
    if not len(cells):
        return np.empty(0, CELL_DTYPE), owners, 0
    order = np.argsort(cells, order=CELL_DTYPE.names, kind="stable")
    ordered = np.asarray(cells[order], dtype=CELL_DTYPE)
    ordered_owners = owners[order]
    changed = np.ones(len(ordered), dtype=np.bool_)
    if len(ordered) > 1:
        changed[1:] = ~_cell_equality(ordered[1:], ordered[:-1])
    duplicate_count = int(len(ordered) - int(changed.sum()))
    return ordered[changed], ordered_owners[changed], duplicate_count


def _face_areas(mesh: MeshCache) -> np.ndarray:
    output = np.empty(len(mesh.faces), dtype=np.float64)
    for start in range(0, len(mesh.faces), 250_000):
        end = min(len(mesh.faces), start + 250_000)
        triangles = np.asarray(mesh.positions[mesh.faces[start:end]], dtype=np.float64)
        output[start:end] = 0.5 * np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 0],
            ),
            axis=1,
        )
    return output


def cell_areas(face_areas: np.ndarray, cells: np.ndarray) -> np.ndarray:
    if not len(cells):
        return np.empty(0, dtype=np.float64)
    resolutions = cells["resolution"].astype(np.float64)
    return face_areas[cells["face_id"].astype(np.int64)] / (resolutions * resolutions)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SurfaceEvaluationError(f"cannot read JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SurfaceEvaluationError(f"JSON root is not an object: {path}")
    return value


def _bounds_for_cells(mesh: MeshCache, cells: np.ndarray) -> list[list[float]]:
    if not len(cells):
        return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    face_ids = np.unique(cells["face_id"]).astype(np.int64)
    points = np.asarray(mesh.positions[mesh.faces[face_ids]], dtype=np.float64).reshape(-1, 3)
    return [points.min(axis=0).tolist(), points.max(axis=0).tolist()]


def _normalize_group_members(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    raise SurfaceEvaluationError("ground-truth overlap group has invalid members")


def _gt_contributor(record: dict[str, Any]) -> dict[str, Any]:
    mask = dict(record["accepted_mask_rle"])
    return {
        "schema_version": "annotation_reprojection_comparison_contributor_v1",
        "comparison_evidence_role": "ground_truth",
        "source_camera_id": str(record["source_camera_id"]),
        "observation_id": str(record["region_id"]),
        "component_id": str(record["region_id"]),
        "mapped_pixel_count": int(sum(mask.get("counts", [])[1::2])),
        "normalized_polygon": record["normalized_polygon"],
        "source_mask_rle": mask,
        "prediction_confidence": None,
    }


class SurfaceEvaluationRunner:
    """Independent comparison over frozen GT and prediction surface evidence."""

    def __init__(
        self,
        *,
        gt_run_root: Path,
        prediction_review: Path,
        mesh_cache_root: Path,
        camera_csv: Path,
        image_root: Path,
        output_root: Path,
        policy: InspectorMatchingPolicy | None = None,
    ):
        self.gt_run_root = gt_run_root.resolve(strict=True)
        self.prediction_review_path = prediction_review.resolve(strict=True)
        self.mesh_cache_root = mesh_cache_root.resolve(strict=True)
        self.camera_csv = camera_csv.resolve(strict=True)
        self.image_root = image_root.resolve(strict=True)
        self.output_root = output_root.resolve(strict=False)
        self.policy = policy or InspectorMatchingPolicy()

    @property
    def filtered_root(self) -> Path:
        return self.gt_run_root / "checkpoints" / "filtered_surface_evidence"

    @property
    def overlap_groups_path(self) -> Path:
        return self.gt_run_root / "exact_surface_overlap_groups.json"

    def _load_and_validate(self) -> tuple[dict[str, Any], MeshCache, np.ndarray, str]:
        prediction = _read_json(self.prediction_review_path)
        if prediction.get("schema_version") not in {
            "annotation_reprojection_prediction_inspection_review_v1",
            "annotation_reprojection_prediction_inspection_review_v2",
        }:
            raise SurfaceEvaluationError("unsupported prediction review schema")
        mesh = MeshCache.open(self.mesh_cache_root)
        if prediction.get("mesh_sha256") != mesh.mesh_sha256:
            raise SurfaceEvaluationError("prediction review and mesh cache hashes differ")
        coordinate = prediction.get("surface_coordinate_system", {})
        if coordinate.get("schema_version") != SURFACE_CELL_SCHEMA:
            raise SurfaceEvaluationError("prediction surface-cell schema is unsupported")
        if coordinate.get("mesh_sha256") != mesh.mesh_sha256:
            raise SurfaceEvaluationError("prediction coordinate system uses another mesh")
        if coordinate.get("camera_registry_sha256") != sha256_file(self.camera_csv):
            raise SurfaceEvaluationError("prediction and evaluator camera registries differ")
        robust_audit = _read_json(self.gt_run_root / "robustness_audit.json")
        integrity = robust_audit.get("parent_integrity", {})
        if integrity.get("mesh_sha256") != mesh.mesh_sha256:
            raise SurfaceEvaluationError("ground truth and prediction meshes differ")
        if integrity.get("camera_csv_sha256") != sha256_file(self.camera_csv):
            raise SurfaceEvaluationError("ground truth and prediction camera registries differ")
        if not self.filtered_root.is_dir():
            raise SurfaceEvaluationError("filtered ground-truth evidence directory is missing")
        edge_m = float(coordinate.get("nominal_cell_edge_m", 0.005))
        face_resolutions, resolution_hash = ensure_surface_cell_face_resolutions(
            mesh, Path(str(prediction["cache_root"])), edge_m=edge_m
        )
        if coordinate.get("face_cell_resolutions_sha256") != resolution_hash:
            raise SurfaceEvaluationError("surface-cell face-resolution hashes differ")
        return prediction, mesh, face_resolutions, resolution_hash

    def _identity(self, prediction: dict[str, Any], resolution_hash: str) -> dict[str, Any]:
        filtered_manifest = self.gt_run_root / "checkpoints" / "filtered_surface_evidence.manifest.json"
        return {
            "schema_version": COMPARISON_SCHEMA,
            "gt_filtered_manifest_sha256": sha256_file(filtered_manifest),
            "gt_overlap_groups_sha256": sha256_file(self.overlap_groups_path),
            "prediction_review_sha256": sha256_file(self.prediction_review_path),
            "prediction_surface_cells_sha256": str(prediction["surface_cells_sha256"]),
            "mesh_sha256": str(prediction["mesh_sha256"]),
            "camera_csv_sha256": sha256_file(self.camera_csv),
            "face_cell_resolutions_sha256": resolution_hash,
            "policy": self.policy.__dict__,
        }

    def _build_gt_cells(
        self,
        *,
        prediction: dict[str, Any],
        mesh: MeshCache,
        face_resolutions: np.ndarray,
        identity: dict[str, Any],
    ) -> tuple[list[str], list[dict[str, Any]], np.ndarray, np.ndarray]:
        manifest_path = self.output_root / "gt_surface_manifest.json"
        cells_path = self.output_root / "gt_surface_cells.npz"
        if manifest_path.is_file() and cells_path.is_file():
            manifest = _read_json(manifest_path)
            if manifest.get("evaluation_identity") != canonical_json_sha256(identity):
                raise SurfaceEvaluationError(
                    "existing GT comparison checkpoint belongs to different inputs"
                )
            if sha256_file(cells_path) != manifest.get("surface_cells_sha256"):
                raise SurfaceEvaluationError("GT comparison cell checkpoint hash differs")
            with np.load(cells_path, allow_pickle=False) as archive:
                cells = np.asarray(archive["cells"], dtype=CELL_DTYPE)
                offsets = np.asarray(archive["group_offsets"], dtype=np.uint64)
            return list(manifest["group_ids"]), list(manifest["groups"]), cells, offsets

        cameras = {item.camera_id: item for item in load_cameras(self.camera_csv, self.image_root)}
        meshlets_root = self.mesh_cache_root / "meshlets_512"
        meshlets = (
            MeshletCache.open(meshlets_root)
            if meshlets_root.is_dir()
            else ensure_meshlet_cache(mesh, meshlet_size=512)
        )
        renderer = MeshletGBufferRenderer(mesh, meshlets)
        raw_cells: dict[str, np.ndarray] = {}
        raw_records: dict[str, dict[str, Any]] = {}
        try:
            for checkpoint_path in sorted(self.filtered_root.glob("*.json")):
                checkpoint = _read_json(checkpoint_path)
                payload = checkpoint.get("payload", {})
                camera_id = str(payload.get("camera_id", ""))
                camera = cameras.get(camera_id)
                if camera is None:
                    raise SurfaceEvaluationError(f"GT camera is unavailable: {camera_id}")
                records = [
                    item for item in payload.get("labels", [])
                    if item.get("accepted_face_ids") and item.get("status") == "accepted"
                ]
                if not records:
                    continue
                rois = [decode_binary_mask_roi(item["accepted_mask_rle"])[2] + (
                    decode_binary_mask_roi(item["accepted_mask_rle"])[0].shape[1],
                    decode_binary_mask_roi(item["accepted_mask_rle"])[0].shape[0],
                ) for item in records]
                x0 = min(value[0] for value in rois)
                y0 = min(value[1] for value in rois)
                x1 = max(value[0] + value[2] for value in rois)
                y1 = max(value[1] + value[3] for value in rois)
                union_roi = (x0, y0, x1, y1)
                gbuffer, _ = renderer.render_roi(camera, union_roi)
                for record in sorted(records, key=lambda item: item["label"]["region_id"]):
                    mask, _, (mx, my) = decode_binary_mask_roi(record["accepted_mask_rle"])
                    local = np.zeros(gbuffer.primitive_id.shape, dtype=np.bool_)
                    lx, ly = mx - x0, my - y0
                    local[ly : ly + mask.shape[0], lx : lx + mask.shape[1]] = mask
                    valid = local & (gbuffer.primitive_id > 0)
                    ys, xs = np.nonzero(valid)
                    if len(xs):
                        faces = gbuffer.primitive_id[ys, xs].astype(np.int64) - 1
                        accepted_faces = np.asarray(record["accepted_face_ids"], dtype=np.int64)
                        keep = np.isin(faces, accepted_faces, assume_unique=False)
                        faces = faces[keep]
                        barycentric = np.asarray(gbuffer.barycentric[ys[keep], xs[keep]], dtype=np.float64)
                        cells = quantize_surface_cells(
                            mesh,
                            faces,
                            barycentric,
                            edge_m=float(prediction["surface_coordinate_system"]["nominal_cell_edge_m"]),
                            face_resolutions=face_resolutions,
                        )
                    else:
                        cells = np.empty(0, dtype=CELL_DTYPE)
                    label = record["label"]
                    region_id = str(label["region_id"])
                    if not len(cells):
                        raise SurfaceEvaluationError(
                            f"accepted GT region produced no common surface cells: {region_id}"
                        )
                    raw_cells[region_id] = cells
                    raw_records[region_id] = {
                        "region_id": region_id,
                        "source_camera_id": camera_id,
                        "normalized_polygon": label["normalized_vertices"],
                        "accepted_mask_rle": record["accepted_mask_rle"],
                        "source_line_sha256": label.get("source_line_sha256"),
                    }
        finally:
            renderer.release()

        groups_document = _read_json(self.overlap_groups_path)
        groups = groups_document.get("groups", {})
        if not isinstance(groups, dict):
            raise SurfaceEvaluationError("ground-truth overlap groups are invalid")
        group_ids: list[str] = []
        group_records: list[dict[str, Any]] = []
        cell_parts: list[np.ndarray] = []
        offsets = [0]
        represented: set[str] = set()
        for canonical_id in sorted(groups):
            members = [
                value for value in _normalize_group_members(groups[canonical_id])
                if value in raw_cells
            ]
            if not members:
                continue
            represented.update(members)
            combined = np.unique(np.concatenate([raw_cells[value] for value in members]))
            group_ids.append(str(canonical_id))
            cell_parts.append(combined)
            offsets.append(offsets[-1] + len(combined))
            group_records.append({
                "ground_truth_id": str(canonical_id),
                "member_region_ids": members,
                "source_observations": [raw_records[value] for value in members],
                "surface_cell_count": int(len(combined)),
            })
        missing = sorted(set(raw_cells) - represented)
        if missing:
            raise SurfaceEvaluationError(
                f"GT exact-overlap groups omit {len(missing)} projected regions"
            )
        combined_cells = np.concatenate(cell_parts) if cell_parts else np.empty(0, CELL_DTYPE)
        surface_hash = atomic_write_npz(
            cells_path,
            cells=combined_cells,
            group_offsets=np.asarray(offsets, dtype=np.uint64),
        )
        atomic_write_json(manifest_path, {
            "schema_version": "annotation_reprojection_gt_surface_cells_v1",
            "evaluation_identity": canonical_json_sha256(identity),
            "surface_coordinate_system": prediction["surface_coordinate_system"],
            "surface_cells_file": cells_path.name,
            "surface_cells_sha256": surface_hash,
            "group_ids": group_ids,
            "group_count": len(group_ids),
            "source_observation_count": len(raw_cells),
            "groups": group_records,
        })
        return group_ids, group_records, combined_cells, np.asarray(offsets, dtype=np.uint64)

    def run(self) -> Path:
        self.output_root.mkdir(parents=True, exist_ok=True)
        prediction, mesh, face_resolutions, resolution_hash = self._load_and_validate()
        identity_document = self._identity(prediction, resolution_hash)
        evaluation_identity = canonical_json_sha256(identity_document)
        gt_ids, gt_records, gt_cells, gt_offsets = self._build_gt_cells(
            prediction=prediction,
            mesh=mesh,
            face_resolutions=face_resolutions,
            identity=identity_document,
        )
        prediction_cells_path = Path(str(prediction["surface_cells_file"])).resolve(strict=True)
        if sha256_file(prediction_cells_path) != prediction["surface_cells_sha256"]:
            raise SurfaceEvaluationError("prediction surface-cell checkpoint hash differs")
        with np.load(prediction_cells_path, allow_pickle=False) as archive:
            prediction_cells = np.asarray(archive["cells"], dtype=CELL_DTYPE)
            prediction_offsets = np.asarray(archive["proposal_offsets"], dtype=np.uint64)
        prediction_records = list(prediction["proposals"])
        prediction_ids = [str(value["region_id"]) for value in prediction_records]
        if len(prediction_offsets) != len(prediction_ids) + 1:
            raise SurfaceEvaluationError("prediction offsets do not match proposals")

        face_areas = _face_areas(mesh)
        sorted_prediction, sorted_prediction_owner, duplicate_prediction_cells = (
            _unique_sorted_cells_with_owner(prediction_cells, prediction_offsets)
        )
        prediction_area_weights = cell_areas(face_areas, sorted_prediction)
        prediction_areas = np.bincount(
            sorted_prediction_owner.astype(np.int64),
            weights=prediction_area_weights,
            minlength=len(prediction_ids),
        )

        gt_group_cells = [
            np.asarray(gt_cells[int(gt_offsets[index]) : int(gt_offsets[index + 1])], dtype=CELL_DTYPE)
            for index in range(len(gt_ids))
        ]
        gt_areas = np.asarray(
            [float(np.sum(cell_areas(face_areas, values))) for values in gt_group_cells],
            dtype=np.float64,
        )
        gt_union = np.unique(np.concatenate(gt_group_cells)) if gt_group_cells else np.empty(0, CELL_DTYPE)
        gt_union_weights = cell_areas(face_areas, gt_union)
        gt_in_prediction, prediction_indexes_for_gt = _membership(sorted_prediction, gt_union)
        true_positive_area = float(np.sum(gt_union_weights[gt_in_prediction]))
        false_negative_area = float(np.sum(gt_union_weights[~gt_in_prediction]))
        prediction_total_area = float(np.sum(prediction_area_weights))
        false_positive_area = max(0.0, prediction_total_area - true_positive_area)
        surface = confusion_metrics(true_positive_area, false_positive_area, false_negative_area)
        surface.update({
            "ground_truth_area_m2": float(np.sum(gt_union_weights)),
            "prediction_area_m2": prediction_total_area,
            "ground_truth_surface_cell_count": int(len(gt_union)),
            "prediction_surface_cell_count": int(len(sorted_prediction)),
            "duplicate_prediction_surface_cell_count": duplicate_prediction_cells,
        })

        intersection_areas = np.zeros((len(gt_ids), len(prediction_ids)), dtype=np.float64)
        intersection_cells = np.zeros((len(gt_ids), len(prediction_ids)), dtype=np.uint32)
        for gt_index, values in enumerate(gt_group_cells):
            present, indexes = _membership(sorted_prediction, values)
            if not np.any(present):
                continue
            owners = sorted_prediction_owner[indexes[present]].astype(np.int64)
            weights = cell_areas(face_areas, values[present])
            unique_owners, inverse = np.unique(owners, return_inverse=True)
            intersection_areas[gt_index, unique_owners] = np.bincount(
                inverse, weights=weights, minlength=len(unique_owners)
            )
            intersection_cells[gt_index, unique_owners] = np.bincount(
                inverse, minlength=len(unique_owners)
            ).astype(np.uint32)

        inspector, edges, gt_clusters, prediction_clusters = inspector_graph_metrics(
            gt_ids=gt_ids,
            prediction_ids=prediction_ids,
            gt_areas=gt_areas,
            prediction_areas=prediction_areas,
            intersection_areas=intersection_areas,
            intersection_cells=intersection_cells,
            surface=surface,
            policy=self.policy,
        )
        one_to_one, assignments = one_to_one_metrics(
            gt_ids=gt_ids,
            prediction_ids=prediction_ids,
            gt_areas=gt_areas,
            prediction_areas=prediction_areas,
            intersection_areas=intersection_areas,
            thresholds=self.policy.one_to_one_iou_thresholds,
        )

        cluster_roots = sorted(set(gt_clusters.tolist()) | set(prediction_clusters.tolist()))
        clusters: list[dict[str, Any]] = []
        for cluster_id in cluster_roots:
            g = np.flatnonzero(gt_clusters == cluster_id)
            p = np.flatnonzero(prediction_clusters == cluster_id)
            cluster_intersection = float(np.sum(intersection_areas[np.ix_(g, p)])) if len(g) and len(p) else 0.0
            gt_area = float(np.sum(gt_areas[g]))
            prediction_area = float(np.sum(prediction_areas[p]))
            if len(g) == 1 and len(p) == 1:
                kind = "one_to_one"
            elif len(g) == 1 and len(p) > 1:
                kind = "one_gt_to_many_predictions"
            elif len(g) > 1 and len(p) == 1:
                kind = "many_gt_to_one_prediction"
            elif len(g) and len(p):
                kind = "many_to_many"
            elif len(g):
                kind = "unmatched_ground_truth"
            else:
                kind = "unmatched_prediction"
            clusters.append({
                "cluster_id": int(cluster_id),
                "kind": kind,
                "ground_truth_ids": [gt_ids[int(value)] for value in g],
                "prediction_ids": [prediction_ids[int(value)] for value in p],
                "ground_truth_area_m2_sum": gt_area,
                "prediction_area_m2_sum": prediction_area,
                "pairwise_intersection_area_m2_sum": cluster_intersection,
                "prediction_to_gt_area_ratio": _ratio(prediction_area, gt_area),
                "pairwise_gt_coverage": _ratio(cluster_intersection, gt_area),
                "pairwise_prediction_purity": _ratio(cluster_intersection, prediction_area),
            })

        summary_document = {
            "schema_version": COMPARISON_SCHEMA,
            "evaluation_identity": evaluation_identity,
            "input_identity": identity_document,
            "recommended_reporting": {
                "primary": [
                    "inspector_many_to_many_detection_f2",
                    "metric_surface_area_precision_recall_f2",
                ],
                "rule": (
                    "never_report_inspector_detection_without_surface_delineation; "
                    "the first is granularity tolerant and the second prevents blanket predictions"
                ),
                "secondary": "hungarian_one_to_one_for_2d_metric_comparability_only",
            },
            "surface_area_metrics": surface,
            "inspector_many_to_many_metrics": inspector,
            "one_to_one_metrics": one_to_one,
            "ground_truth_group_count": len(gt_ids),
            "prediction_proposal_count": len(prediction_ids),
            "overlap_edge_count": len(edges),
            "visual_semantics": {
                "full_ground_truth_reference": {
                    "class_id": FULL_GT_REFERENCE_CLASS_ID,
                    "color_rgb": [255, 212, 0],
                    "status": "unreviewed",
                },
                "ground_truth_only": {"class_id": GT_ONLY_CLASS_ID, "color_rgb": [255, 212, 0]},
                "prediction_only": {"class_id": PREDICTION_ONLY_CLASS_ID, "color_rgb": [22, 139, 255]},
                "overlap": {"class_id": OVERLAP_CLASS_ID, "color_rgb": [36, 199, 106]},
            },
        }
        atomic_write_json(self.output_root / "metrics_summary.json", summary_document)
        atomic_write_json(self.output_root / "many_to_many_edges.json", {
            "schema_version": "annotation_reprojection_many_to_many_edges_v1",
            "evaluation_identity": evaluation_identity,
            "edges": edges,
        })
        atomic_write_json(self.output_root / "one_to_one_assignments.json", {
            "schema_version": "annotation_reprojection_one_to_one_assignments_v1",
            "evaluation_identity": evaluation_identity,
            "assignments": assignments,
        })
        atomic_write_json(self.output_root / "match_clusters.json", {
            "schema_version": "annotation_reprojection_match_clusters_v1",
            "evaluation_identity": evaluation_identity,
            "clusters": clusters,
        })

        review_path = self._build_visual_review(
            evaluation_identity=evaluation_identity,
            prediction=prediction,
            mesh=mesh,
            gt_ids=gt_ids,
            gt_records=gt_records,
            gt_group_cells=gt_group_cells,
            prediction_records=prediction_records,
            prediction_cells=prediction_cells,
            prediction_offsets=prediction_offsets,
            sorted_prediction=sorted_prediction,
            gt_union=gt_union,
            gt_clusters=gt_clusters,
            prediction_clusters=prediction_clusters,
            face_areas=face_areas,
            clusters=clusters,
        )
        return review_path

    def _build_visual_review(
        self,
        *,
        evaluation_identity: str,
        prediction: dict[str, Any],
        mesh: MeshCache,
        gt_ids: list[str],
        gt_records: list[dict[str, Any]],
        gt_group_cells: list[np.ndarray],
        prediction_records: list[dict[str, Any]],
        prediction_cells: np.ndarray,
        prediction_offsets: np.ndarray,
        sorted_prediction: np.ndarray,
        gt_union: np.ndarray,
        gt_clusters: np.ndarray,
        prediction_clusters: np.ndarray,
        face_areas: np.ndarray,
        clusters: list[dict[str, Any]],
    ) -> Path:
        by_cluster: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
        for prediction_index in range(len(prediction_records)):
            values = np.asarray(
                prediction_cells[
                    int(prediction_offsets[prediction_index]) : int(prediction_offsets[prediction_index + 1])
                ],
                dtype=CELL_DTYPE,
            )
            in_gt, _ = _membership(gt_union, values)
            cluster = int(prediction_clusters[prediction_index])
            if np.any(in_gt):
                by_cluster[(cluster, "tp")].append(values[in_gt])
            if np.any(~in_gt):
                by_cluster[(cluster, "fp")].append(values[~in_gt])
        for gt_index, values in enumerate(gt_group_cells):
            in_prediction, _ = _membership(sorted_prediction, values)
            if np.any(~in_prediction):
                by_cluster[(int(gt_clusters[gt_index]), "fn")].append(values[~in_prediction])

        gt_by_id = {record["ground_truth_id"]: record for record in gt_records}
        prediction_by_id = {
            str(record["region_id"]): record for record in prediction_records
        }
        cluster_by_id = {int(item["cluster_id"]): item for item in clusters}
        visual_records: list[dict[str, Any]] = []
        visual_cells: list[np.ndarray] = []
        offsets = [0]

        # Keep a complete yellow GT reference independently switchable through
        # the existing ``unreviewed`` status filter.  Its IDs deliberately sort
        # before comparison fragments so accepted/review/rejected paint wins the
        # equal-depth draw when several status filters are enabled together.
        for gt_index, values in enumerate(gt_group_cells):
            values = np.unique(np.asarray(values, dtype=CELL_DTYPE))
            if not len(values):
                continue
            gt_record = gt_records[gt_index]
            contributors = [
                _gt_contributor(source)
                for source in gt_record["source_observations"]
            ]
            if not contributors:
                continue
            representative = max(
                contributors,
                key=lambda item: (
                    int(item.get("mapped_pixel_count", 0)),
                    str(item.get("source_camera_id", "")),
                ),
            )
            normalized = representative.get("normalized_polygon", [])
            if len(normalized) < 3:
                normalized = [[0.0, 0.0], [1e-6, 0.0], [0.0, 1e-6]]
            visual_id = f"00_gtref_{gt_index:05d}"
            visual_records.append({
                "schema_version": "annotation_reprojection_surface_comparison_region_v2",
                "region_id": visual_id,
                "comparison_category": "full_gt_reference",
                "observation_origin": "ground_truth_surface_reference",
                "is_ground_truth": True,
                "class_id": FULL_GT_REFERENCE_CLASS_ID,
                "status": "unreviewed",
                "reason_codes": ["full_ground_truth_reference"],
                "representative_source_camera_id": representative["source_camera_id"],
                "normalized_polygon": normalized,
                "source_mask_rle": representative.get("source_mask_rle", {}),
                "accepted_face_ids": np.unique(values["face_id"]).astype(int).tolist(),
                "component_ids": [visual_id],
                "contributing_observations": contributors,
                "evidence_support": {
                    "supporting_camera_count": len({
                        str(item.get("source_camera_id", "")) for item in contributors
                    }),
                    "ground_truth_ids": [gt_ids[gt_index]],
                    "prediction_ids": [],
                    "match_kind": "ground_truth_reference",
                },
                "surface_area_m2": float(np.sum(cell_areas(face_areas, values))),
                "surface_cell_count": int(len(values)),
                "surface_cell_start": offsets[-1],
                "bounds_local": _bounds_for_cells(mesh, values),
            })
            visual_cells.append(values)
            offsets.append(offsets[-1] + len(values))

        for (cluster_id, category) in sorted(by_cluster, key=lambda value: (value[0], value[1])):
            values = np.unique(np.concatenate(by_cluster[(cluster_id, category)]))
            if not len(values):
                continue
            class_id, reason, status = COMPARISON_CATEGORY_METADATA[category]
            cluster = cluster_by_id[cluster_id]
            gt_contributors = [
                _gt_contributor(source)
                for gt_id in cluster["ground_truth_ids"]
                for source in gt_by_id[gt_id]["source_observations"]
            ]
            prediction_contributors = [
                dict(item) | {"comparison_evidence_role": "prediction"}
                for prediction_id in cluster["prediction_ids"]
                for item in prediction_by_id[prediction_id].get("contributing_observations", [])
            ]
            contributors = (
                gt_contributors if category == "fn"
                else prediction_contributors if category == "fp"
                else gt_contributors + prediction_contributors
            )
            if not contributors:
                continue
            representative = max(
                contributors,
                key=lambda item: (
                    int(item.get("mapped_pixel_count", 0)),
                    str(item.get("source_camera_id", "")),
                ),
            )
            normalized = representative.get("normalized_polygon", [])
            if len(normalized) < 3:
                normalized = [[0.0, 0.0], [1e-6, 0.0], [0.0, 1e-6]]
            visual_id = f"cmp_{cluster_id:05d}_{category}"
            area = float(np.sum(cell_areas(face_areas, values)))
            visual_records.append({
                "schema_version": "annotation_reprojection_surface_comparison_region_v2",
                "region_id": visual_id,
                "comparison_cluster_id": cluster_id,
                "comparison_category": category,
                "observation_origin": "gt_prediction_surface_comparison",
                "is_ground_truth": category == "fn",
                "class_id": class_id,
                "status": status,
                "reason_codes": [reason, cluster["kind"]],
                "representative_source_camera_id": representative["source_camera_id"],
                "normalized_polygon": normalized,
                "source_mask_rle": representative.get("source_mask_rle", {}),
                "accepted_face_ids": np.unique(values["face_id"]).astype(int).tolist(),
                "component_ids": [visual_id],
                "contributing_observations": contributors,
                "evidence_support": {
                    "supporting_camera_count": len({
                        str(item.get("source_camera_id", "")) for item in contributors
                    }),
                    "ground_truth_ids": cluster["ground_truth_ids"],
                    "prediction_ids": cluster["prediction_ids"],
                    "match_kind": cluster["kind"],
                },
                "surface_area_m2": area,
                "surface_cell_count": int(len(values)),
                "surface_cell_start": offsets[-1],
                "bounds_local": _bounds_for_cells(mesh, values),
            })
            visual_cells.append(values)
            offsets.append(offsets[-1] + len(values))

        # V2 has a different proposal layout because it includes the independent
        # full-GT layer.  Write a new immutable cell file and retain V1 so an
        # existing saved review can still be reconstructed if needed.
        cells_path = self.output_root / "surface_confusion_cells_v2.npz"
        cells_hash = atomic_write_npz(
            cells_path,
            cells=(np.concatenate(visual_cells) if visual_cells else np.empty(0, CELL_DTYPE)),
            proposal_offsets=np.asarray(offsets, dtype=np.uint64),
        )
        review = {
            "schema_version": VISUAL_REVIEW_SCHEMA,
            # Use the existing source-only reviewer behavior.  The separate
            # analysis_mode prevents this artifact from being mistaken for a
            # model-prediction review while preserving contributor navigation.
            "review_mode": "prediction_inspection",
            "analysis_mode": "surface_comparison",
            "run_identity": evaluation_identity,
            "run_root": str(self.output_root),
            "cache_root": str(prediction["cache_root"]),
            "mesh_obj": str(prediction["mesh_obj"]),
            "mesh_cache_root": str(self.mesh_cache_root),
            "mesh_sha256": mesh.mesh_sha256,
            "camera_csv": str(self.camera_csv),
            "image_root": str(self.image_root),
            "predictions_jsonl": str(prediction.get("predictions_jsonl", self.prediction_review_path)),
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
            "proposals": visual_records,
            "summary": {
                "comparison_region_count": len(visual_records),
                "ground_truth_reference_region_count": len(gt_group_cells),
                "match_cluster_count": len(clusters),
                "ground_truth_group_count": len(gt_ids),
                "prediction_proposal_count": len(prediction_records),
                "metrics_summary": str(self.output_root / "metrics_summary.json"),
            },
            "comparison_contract": {
                "yellow": "ground_truth_without_prediction_false_negative",
                "blue": "prediction_without_ground_truth_false_positive",
                "green": "exact_common_surface_cell_true_positive",
                "status_assignment": {
                    "full_ground_truth_reference": "unreviewed",
                    "false_negative": "rejected",
                    "false_positive": "needs_review",
                    "true_positive": "accepted",
                },
                "two_dimensional_panels": (
                    "show_native_contributing_evidence_in_the_same_comparison_color; "
                    "3d_metric_categories_remain_authoritative"
                ),
            },
        }
        review_path = self.output_root / "analysis_visual_review.json"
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
            # %~dp0 always ends in a backslash.  Passing it immediately
            # before a closing quote makes Windows' argv parser preserve a
            # literal quote in the path.  A trailing dot denotes the same
            # directory and keeps the quote unambiguous.
            '--output-root "%~dp0."\r\n'
            "if errorlevel 1 (\r\n"
            "  echo.\r\n"
            "  echo 3D comparison reviewer failed.\r\n"
            "  pause\r\n"
            ")\r\n"
        )
        atomic_write_bytes(
            self.output_root / "Open_3D_Surface_Comparison.bat",
            launcher.encode("utf-8-sig"),
        )
        return review_path
