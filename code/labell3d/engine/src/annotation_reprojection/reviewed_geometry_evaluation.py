from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .mesh_cache import MeshCache
from .prediction_surface import (
    CELL_DTYPE,
    SURFACE_CELL_SCHEMA,
    atomic_write_npz,
    ensure_surface_cell_face_resolutions,
    quantize_surface_cells,
)
from .surface_evaluation import (
    InspectorMatchingPolicy,
    _face_areas,
    _membership,
    _unique_sorted_cells_with_owner,
    cell_areas,
    confusion_metrics,
    inspector_graph_metrics,
    one_to_one_metrics,
)


SCHEMA = "annotation_reprojection_reviewed_geometry_3d_evaluation_v1"
GT_GRID_SCHEMA = "annotation_reprojection_reviewed_geometry_surface_cells_v1"


class ReviewedGeometryEvaluationError(RuntimeError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ReviewedGeometryEvaluationError(f"JSON root is not an object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ReviewedGeometryEvaluationError(
                    f"JSONL row is not an object: {path}:{line_number}"
                )
            output.append(value)
    return output


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    denominator = precision + recall
    return 0.0 if denominator <= 0.0 else 2.0 * precision * recall / denominator


def _barycentric_on_face(
    points: np.ndarray, face_triangle: np.ndarray
) -> tuple[np.ndarray, float]:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    triangle = np.asarray(face_triangle, dtype=np.float64).reshape(3, 3)
    edge_1 = triangle[1] - triangle[0]
    edge_2 = triangle[2] - triangle[0]
    relative = points - triangle[0]
    d11 = float(np.dot(edge_1, edge_1))
    d12 = float(np.dot(edge_1, edge_2))
    d22 = float(np.dot(edge_2, edge_2))
    denominator = d11 * d22 - d12 * d12
    if denominator <= 1e-24:
        raise ReviewedGeometryEvaluationError("source mesh face is degenerate")
    r1 = relative @ edge_1
    r2 = relative @ edge_2
    b1 = (r1 * d22 - r2 * d12) / denominator
    b2 = (r2 * d11 - r1 * d12) / denominator
    barycentric = np.column_stack((1.0 - b1 - b2, b1, b2))
    reconstructed = barycentric @ triangle
    residual = float(
        np.max(np.linalg.norm(reconstructed - points, axis=1), initial=0.0)
    )
    return barycentric, residual


def _inside_triangle(points: np.ndarray, triangle: np.ndarray) -> np.ndarray:
    """Closed 2D point-in-triangle test with a scale-independent tolerance."""

    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    triangle = np.asarray(triangle, dtype=np.float64).reshape(3, 2)
    first = triangle[1] - triangle[0]
    second = triangle[2] - triangle[0]
    relative = points - triangle[0]
    denominator = first[0] * second[1] - first[1] * second[0]
    if abs(float(denominator)) <= 1e-18:
        return np.zeros(len(points), dtype=np.bool_)
    a = (relative[:, 0] * second[1] - relative[:, 1] * second[0]) / denominator
    b = (first[0] * relative[:, 1] - first[1] * relative[:, 0]) / denominator
    tolerance = 1e-10
    return (a >= -tolerance) & (b >= -tolerance) & (a + b <= 1.0 + tolerance)


def rasterize_barycentric_triangles(
    *, face_id: int, resolution: int, uv_triangles: np.ndarray
) -> np.ndarray:
    """Rasterize clipped face triangles by microtriangle-centre occupancy.

    A prediction cell represents one fixed triangle-local 5 mm microtriangle.
    Selecting cells by their centres gives a deterministic, non-expansive
    conversion of the authoritative clipped GT surface to the same domain.
    """

    n = int(resolution)
    if n < 1:
        raise ValueError("surface-cell resolution must be positive")
    selected: list[np.ndarray] = []
    for triangle in np.asarray(uv_triangles, dtype=np.float64).reshape(-1, 3, 2):
        low = np.floor(np.min(triangle, axis=0) * n - 1.0).astype(np.int64)
        high = np.ceil(np.max(triangle, axis=0) * n + 1.0).astype(np.int64)
        u0, v0 = np.maximum(0, low)
        u1, v1 = np.minimum(n - 1, high)
        if u1 < u0 or v1 < v0:
            continue
        uu, vv = np.meshgrid(
            np.arange(u0, u1 + 1, dtype=np.int64),
            np.arange(v0, v1 + 1, dtype=np.int64),
            indexing="xy",
        )
        u = uu.reshape(-1)
        v = vv.reshape(-1)
        for orientation in (0, 1):
            valid_domain = (
                (u + v <= n - 1) if orientation == 0 else (u + v <= n - 2)
            )
            if not np.any(valid_domain):
                continue
            cu = u[valid_domain]
            cv = v[valid_domain]
            offset = 1.0 / 3.0 if orientation == 0 else 2.0 / 3.0
            centres = np.column_stack(((cu + offset) / n, (cv + offset) / n))
            inside = _inside_triangle(centres, triangle)
            if not np.any(inside):
                continue
            cells = np.empty(int(np.count_nonzero(inside)), dtype=CELL_DTYPE)
            cells["face_id"] = int(face_id)
            cells["u"] = cu[inside].astype(np.uint32)
            cells["v"] = cv[inside].astype(np.uint32)
            cells["orientation"] = int(orientation)
            cells["resolution"] = n
            selected.append(cells)
    if not selected:
        return np.empty(0, dtype=CELL_DTYPE)
    return np.unique(np.concatenate(selected))


def _geometry_file_by_damage(
    geometry_root: Path, damage_rows: Iterable[dict[str, Any]]
) -> dict[str, Path]:
    files = sorted(geometry_root.glob("*.npz"))
    output: dict[str, Path] = {}
    for row in damage_rows:
        damage_id = str(row["damage_id"])
        matches = [path for path in files if damage_id in path.stem]
        if len(matches) != 1:
            raise ReviewedGeometryEvaluationError(
                f"expected one geometry NPZ for {damage_id}, found {len(matches)}"
            )
        output[damage_id] = matches[0]
    if len(output) != len(files):
        raise ReviewedGeometryEvaluationError(
            "geometry directory contains files outside the final damage manifest"
        )
    return output


def build_reviewed_gt_cells(
    *,
    gt_package: Path,
    mesh: MeshCache,
    face_resolutions: np.ndarray,
) -> tuple[list[str], list[dict[str, Any]], np.ndarray, np.ndarray]:
    metadata = gt_package / "metadata"
    damage_rows = sorted(
        _read_jsonl(metadata / "damage_manifest.jsonl"),
        key=lambda row: int(row["damage_ordinal"]),
    )
    if len(damage_rows) != 37:
        raise ReviewedGeometryEvaluationError(
            f"reviewed package must contain 37 final damages, found {len(damage_rows)}"
        )
    geometry_root = metadata / "intermediate" / "export_geometry"
    files = _geometry_file_by_damage(geometry_root, damage_rows)
    coverage_by_damage = {
        str(row["damage_id"]): row
        for row in _read_jsonl(metadata / "coverage_authority.jsonl")
    }
    ids: list[str] = []
    records: list[dict[str, Any]] = []
    cell_parts: list[np.ndarray] = []
    offsets = [0]
    for row in damage_rows:
        damage_id = str(row["damage_id"])
        path = files[damage_id]
        digest = sha256_file(path)
        with np.load(path, allow_pickle=False) as archive:
            vertices_world = np.asarray(archive["vertices_m"], dtype=np.float64)
            triangles = np.asarray(archive["triangles"], dtype=np.int64)
            source_faces = np.asarray(archive["source_face_ids"], dtype=np.int64)
        if len(triangles) != len(source_faces):
            raise ReviewedGeometryEvaluationError(
                f"triangle/source-face count differs for {damage_id}"
            )
        grouped_uv: dict[int, list[np.ndarray]] = {}
        maximum_residual = 0.0
        analytic_area = 0.0
        for triangle_indexes, face_id in zip(triangles, source_faces, strict=True):
            if face_id < 0 or face_id >= len(mesh.faces):
                raise ReviewedGeometryEvaluationError(
                    f"source face is outside the mesh for {damage_id}"
                )
            world_triangle = vertices_world[triangle_indexes]
            analytic_area += float(
                0.5
                * np.linalg.norm(
                    np.cross(
                        world_triangle[1] - world_triangle[0],
                        world_triangle[2] - world_triangle[0],
                    )
                )
            )
            face_world = (
                np.asarray(mesh.positions[mesh.faces[face_id]], dtype=np.float64)
                + mesh.origin_world
            )
            barycentric, residual = _barycentric_on_face(world_triangle, face_world)
            maximum_residual = max(maximum_residual, residual)
            if residual > 1e-4:
                raise ReviewedGeometryEvaluationError(
                    f"reviewed geometry is off its source face by {residual:.6g} m: {damage_id}"
                )
            if np.min(barycentric) < -5e-5 or np.max(barycentric) > 1.0 + 5e-5:
                raise ReviewedGeometryEvaluationError(
                    f"reviewed geometry is outside its source face: {damage_id}"
                )
            # The source package used float64 OBJ coordinates whereas the
            # identity-preserving renderer cache stores centred float32
            # positions.  Clamp the resulting sub-micrometre edge noise before
            # assigning triangle-local cells.
            barycentric = np.clip(barycentric, 0.0, 1.0)
            barycentric /= np.sum(barycentric, axis=1, keepdims=True)
            grouped_uv.setdefault(int(face_id), []).append(barycentric[:, 1:])
        coverage = coverage_by_damage.get(damage_id, {})
        certified_area = coverage.get("selected_surface_area_m2")
        if certified_area is not None and not np.isclose(
            analytic_area, float(certified_area), rtol=1e-9, atol=1e-12
        ):
            raise ReviewedGeometryEvaluationError(
                f"exported geometry area differs from certified area for {damage_id}"
            )
        damage_cell_parts = [
            rasterize_barycentric_triangles(
                face_id=face_id,
                resolution=int(face_resolutions[face_id]),
                uv_triangles=np.asarray(uv_triangles, dtype=np.float64),
            )
            for face_id, uv_triangles in sorted(grouped_uv.items())
        ]
        cells = np.unique(
            np.concatenate([part for part in damage_cell_parts if len(part)])
        ) if any(len(part) for part in damage_cell_parts) else np.empty(0, CELL_DTYPE)
        fallback = False
        if not len(cells):
            fallback = True
            fallback_parts: list[np.ndarray] = []
            for triangle_indexes, face_id in zip(triangles, source_faces, strict=True):
                face_world = (
                    np.asarray(mesh.positions[mesh.faces[face_id]], dtype=np.float64)
                    + mesh.origin_world
                )
                barycentric, _ = _barycentric_on_face(
                    vertices_world[triangle_indexes], face_world
                )
                fallback_parts.append(
                    quantize_surface_cells(
                        mesh,
                        np.asarray([face_id], dtype=np.int64),
                        np.mean(barycentric, axis=0, keepdims=True),
                        face_resolutions=face_resolutions,
                    )
                )
            cells = np.unique(np.concatenate(fallback_parts))
        ids.append(str(row["damage_label"]))
        cell_parts.append(cells)
        offsets.append(offsets[-1] + len(cells))
        records.append({
            "ground_truth_id": str(row["damage_label"]),
            "damage_id": damage_id,
            "damage_ordinal": int(row["damage_ordinal"]),
            "physical_damage_key": str(row["physical_damage_key"]),
            "geometry_file": str(path),
            "geometry_file_sha256": digest,
            "reviewed_geometry_identity_sha256": str(row["geometry_sha256"]),
            "certified_surface_area_m2": (
                float(certified_area) if certified_area is not None else None
            ),
            "review_status": str(row["coverage_completion_status"]),
            "analytic_surface_area_m2": analytic_area,
            "surface_cell_count": int(len(cells)),
            "maximum_source_face_residual_m": maximum_residual,
            "subcell_fallback_used": fallback,
        })
    combined = np.concatenate(cell_parts) if cell_parts else np.empty(0, CELL_DTYPE)
    return ids, records, combined, np.asarray(offsets, dtype=np.uint64)


def evaluate_reviewed_geometry(
    *,
    gt_package: Path,
    prediction_review: Path,
    mesh_cache_root: Path,
    output_root: Path,
    policy: InspectorMatchingPolicy | None = None,
) -> Path:
    gt_package = gt_package.resolve(strict=True)
    prediction_review = prediction_review.resolve(strict=True)
    mesh_cache_root = mesh_cache_root.resolve(strict=True)
    output_root = output_root.resolve(strict=False)
    output_root.mkdir(parents=True, exist_ok=True)
    selected_policy = policy or InspectorMatchingPolicy()

    prediction = _read_json(prediction_review)
    mesh = MeshCache.open(mesh_cache_root)
    if prediction.get("mesh_sha256") != mesh.mesh_sha256:
        raise ReviewedGeometryEvaluationError("prediction and mesh hashes differ")
    gt_run_manifest_path = gt_package / "metadata" / "run_manifest.json"
    gt_run_manifest = _read_json(gt_run_manifest_path)
    if gt_run_manifest.get("input_hashes", {}).get("mesh_sha256") != mesh.mesh_sha256:
        raise ReviewedGeometryEvaluationError("reviewed GT and prediction meshes differ")
    coordinate = prediction.get("surface_coordinate_system", {})
    if coordinate.get("schema_version") != SURFACE_CELL_SCHEMA:
        raise ReviewedGeometryEvaluationError("prediction surface-cell schema is unsupported")
    edge_m = float(coordinate.get("nominal_cell_edge_m", 0.005))
    face_resolutions, resolution_hash = ensure_surface_cell_face_resolutions(
        mesh, Path(str(prediction["cache_root"])), edge_m=edge_m
    )
    if coordinate.get("face_cell_resolutions_sha256") != resolution_hash:
        raise ReviewedGeometryEvaluationError("surface-cell resolution hashes differ")

    identity = {
        "schema_version": SCHEMA,
        "gt_run_manifest_sha256": sha256_file(gt_run_manifest_path),
        "gt_damage_manifest_sha256": sha256_file(
            gt_package / "metadata" / "damage_manifest.jsonl"
        ),
        "prediction_review_sha256": sha256_file(prediction_review),
        "prediction_surface_cells_sha256": str(prediction["surface_cells_sha256"]),
        "mesh_sha256": mesh.mesh_sha256,
        "face_cell_resolutions_sha256": resolution_hash,
        "gt_rasterization": "microtriangle_center_inside_reviewed_clipped_triangle",
        "nominal_cell_edge_m": edge_m,
        "policy": asdict(selected_policy),
    }
    evaluation_id = canonical_json_sha256(identity)

    gt_ids, gt_records, gt_cells, gt_offsets = build_reviewed_gt_cells(
        gt_package=gt_package, mesh=mesh, face_resolutions=face_resolutions
    )
    gt_cells_path = output_root / "reviewed_gt_surface_cells.npz"
    gt_cells_hash = atomic_write_npz(
        gt_cells_path, cells=gt_cells, group_offsets=gt_offsets
    )

    prediction_cells_path = Path(str(prediction["surface_cells_file"])).resolve(
        strict=True
    )
    if sha256_file(prediction_cells_path) != str(prediction["surface_cells_sha256"]):
        raise ReviewedGeometryEvaluationError("prediction surface-cell hash differs")
    with np.load(prediction_cells_path, allow_pickle=False) as archive:
        prediction_cells = np.asarray(archive["cells"], dtype=CELL_DTYPE)
        prediction_offsets = np.asarray(archive["proposal_offsets"], dtype=np.uint64)
    prediction_records = list(prediction["proposals"])
    prediction_ids = [str(record["region_id"]) for record in prediction_records]
    if len(prediction_offsets) != len(prediction_ids) + 1:
        raise ReviewedGeometryEvaluationError("prediction offsets do not match proposals")

    face_areas = _face_areas(mesh)
    sorted_prediction, sorted_prediction_owner, duplicate_prediction_cells = (
        _unique_sorted_cells_with_owner(prediction_cells, prediction_offsets)
    )
    prediction_weights = cell_areas(face_areas, sorted_prediction)
    prediction_areas = np.bincount(
        sorted_prediction_owner.astype(np.int64),
        weights=prediction_weights,
        minlength=len(prediction_ids),
    )
    gt_group_cells = [
        np.asarray(
            gt_cells[int(gt_offsets[index]) : int(gt_offsets[index + 1])],
            dtype=CELL_DTYPE,
        )
        for index in range(len(gt_ids))
    ]
    gt_areas = np.asarray(
        [float(np.sum(cell_areas(face_areas, cells))) for cells in gt_group_cells],
        dtype=np.float64,
    )
    for record, grid_area in zip(gt_records, gt_areas, strict=True):
        record["grid_surface_area_m2"] = float(grid_area)
        analytic = float(record["analytic_surface_area_m2"])
        record["grid_to_analytic_area_ratio"] = (
            float(grid_area / analytic) if analytic > 0.0 else None
        )

    gt_union = (
        np.unique(np.concatenate(gt_group_cells))
        if gt_group_cells
        else np.empty(0, CELL_DTYPE)
    )
    gt_union_weights = cell_areas(face_areas, gt_union)
    gt_in_prediction, _ = _membership(sorted_prediction, gt_union)
    tp_area = float(np.sum(gt_union_weights[gt_in_prediction]))
    fn_area = float(np.sum(gt_union_weights[~gt_in_prediction]))
    prediction_area = float(np.sum(prediction_weights))
    fp_area = max(0.0, prediction_area - tp_area)
    surface = confusion_metrics(tp_area, fp_area, fn_area)
    surface.update({
        "ground_truth_area_m2": float(np.sum(gt_union_weights)),
        "prediction_area_m2": prediction_area,
        "ground_truth_surface_cell_count": int(len(gt_union)),
        "prediction_surface_cell_count": int(len(sorted_prediction)),
        "duplicate_prediction_surface_cell_count": duplicate_prediction_cells,
    })

    intersection_areas = np.zeros(
        (len(gt_ids), len(prediction_ids)), dtype=np.float64
    )
    intersection_cells = np.zeros(
        (len(gt_ids), len(prediction_ids)), dtype=np.uint32
    )
    for gt_index, cells in enumerate(gt_group_cells):
        present, indexes = _membership(sorted_prediction, cells)
        if not np.any(present):
            continue
        owners = sorted_prediction_owner[indexes[present]].astype(np.int64)
        weights = cell_areas(face_areas, cells[present])
        unique_owners, inverse = np.unique(owners, return_inverse=True)
        intersection_areas[gt_index, unique_owners] = np.bincount(
            inverse, weights=weights, minlength=len(unique_owners)
        )
        intersection_cells[gt_index, unique_owners] = np.bincount(
            inverse, minlength=len(unique_owners)
        ).astype(np.uint32)

    many, edges, _, _ = inspector_graph_metrics(
        gt_ids=gt_ids,
        prediction_ids=prediction_ids,
        gt_areas=gt_areas,
        prediction_areas=prediction_areas,
        intersection_areas=intersection_areas,
        intersection_cells=intersection_cells,
        surface=surface,
        policy=selected_policy,
    )
    many["true_positive_ground_truth_instances"] = many[
        "matched_ground_truth_region_count"
    ]
    many["true_positive_prediction_instances"] = many[
        "matched_prediction_proposal_count"
    ]
    many["f1_dice"] = _f1(many["precision"], many["recall"])

    one, assignments = one_to_one_metrics(
        gt_ids=gt_ids,
        prediction_ids=prediction_ids,
        gt_areas=gt_areas,
        prediction_areas=prediction_areas,
        intersection_areas=intersection_areas,
        thresholds=selected_policy.one_to_one_iou_thresholds,
    )
    for values in one["thresholds"].values():
        values["f1_dice"] = _f1(values["precision"], values["recall"])

    result = {
        "schema_version": SCHEMA,
        "evaluation_id": evaluation_id,
        "identity": identity,
        "count_semantics": {
            "frames_with_positive_pixels": int(
                prediction["summary"]["nonempty_prediction_count"]
            ),
            "two_dimensional_prediction_instances_on_annotated_subset": 1225,
            "three_dimensional_ground_truth_physical_areas": len(gt_ids),
            "three_dimensional_fused_prediction_proposals": len(prediction_ids),
        },
        "ground_truth": {
            "group_count": len(gt_ids),
            "group_ids": gt_ids,
            "groups": gt_records,
            "surface_cells_file": str(gt_cells_path),
            "surface_cells_sha256": gt_cells_hash,
            "subcell_fallback_count": int(
                sum(bool(record["subcell_fallback_used"]) for record in gt_records)
            ),
        },
        "surface_area_metrics": surface,
        "one_to_one_instance_metrics": one,
        "many_to_many_instance_metrics": many,
        "many_to_many_edges": edges,
        "one_to_one_assignments": assignments,
        "interpretation": {
            "one_to_one": (
                "Hungarian maximum-IoU assignment; each GT and prediction can be used once."
            ),
            "many_to_many": (
                "Bipartite overlap graph; a GT area or prediction may connect to multiple "
                "counterparts when overlap coefficient >= 0.10 and at least 3 surface "
                "cells are shared. Surface metrics and the blanket guard remain mandatory."
            ),
            "ground_truth_unit": (
                "one reviewed physical ER area per final damage-manifest/geometry entry, "
                "not one source image polygon"
            ),
        },
    }
    output_path = output_root / "metrics_summary.json"
    atomic_write_json(output_path, result)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate fused prediction surfaces against reviewed NPZ geometry"
    )
    parser.add_argument("--gt-package", type=Path, required=True)
    parser.add_argument("--prediction-review", type=Path, required=True)
    parser.add_argument("--mesh-cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--minimum-overlap-coefficient", type=float, default=0.10)
    parser.add_argument("--minimum-shared-cells", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = evaluate_reviewed_geometry(
        gt_package=args.gt_package,
        prediction_review=args.prediction_review,
        mesh_cache_root=args.mesh_cache_root,
        output_root=args.output_root,
        policy=InspectorMatchingPolicy(
            minimum_overlap_coefficient=args.minimum_overlap_coefficient,
            minimum_shared_cells=args.minimum_shared_cells,
        ),
    )
    summary = _read_json(output)
    print(json.dumps({
        "metrics_summary": str(output),
        "count_semantics": summary["count_semantics"],
        "surface_area_metrics": summary["surface_area_metrics"],
        "one_to_one_instance_metrics": summary["one_to_one_instance_metrics"],
        "many_to_many_instance_metrics": summary["many_to_many_instance_metrics"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
