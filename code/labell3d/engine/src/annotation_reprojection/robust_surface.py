from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .camera import PROJECTION_DOMAIN_POLICY
from .hashing import canonical_json_sha256, sha256_file
from .mesh_cache import MeshCache
from .models import Camera
from .projection_integrity import validate_source_evidence_payload
from .rle import decode_binary_mask, encode_binary_mask_roi

# Sampling and execution defaults.
ROBUST_SURFACE_PARAM_FILTER_SOURCE_RECORD_SHARE = 1e-12
ROBUST_SURFACE_PARAM_FILTER_SOURCE_RECORD_RATIO = 1e-12
ROBUST_SURFACE_PARAM_FILTER_SOURCE_RECORD_SCORE = 1e-06
ROBUST_SURFACE_PARAM_FILTER_SOURCE_RECORD_ITEM_WEIGHTED_SUPPORT_SHARE = 1e-12


# Module parameters. Explicit configuration overrides take precedence.
ROBUST_SURFACE_POLYGON_DISTANCE_DISTANCETRANSFORM_SETTING = 5
ROBUST_SURFACE_DEFAULT_DISTANCE_UPPER_BOUND = 2.0



class RobustSurfaceError(RuntimeError):
    pass


@dataclass(frozen=True)
class SourceClusterResult:
    record: dict[str, Any]
    changed: bool


@dataclass(frozen=True)
class _MaskROI:
    mask: np.ndarray
    x: int
    y: int
    image_shape: tuple[int, int]

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.mask.shape[1], self.y + self.mask.shape[0]

    def contains(self, y: int, x: int) -> bool:
        return (
            self.x <= x < self.x + self.mask.shape[1]
            and self.y <= y < self.y + self.mask.shape[0]
            and bool(self.mask[y - self.y, x - self.x])
        )


def validate_frozen_parent(parent_root: Path, *, mapping_gt_root: Path, camera_csv: Path,
                           mesh_obj: Path, mesh: MeshCache,
                           cameras: dict[str, Camera],
                           maximum_roundtrip_error_px: float) -> dict[str, Any]:
    """Validate every immutable parent unit and all frozen input hashes."""
    input_path = parent_root / "input_manifest.json"
    if not input_path.is_file():
        raise RobustSurfaceError(f"parent input manifest is missing: {input_path}")
    manifest = json.loads(input_path.read_text(encoding="utf-8"))
    if sha256_file(camera_csv) != manifest["camera_csv_sha256"]:
        raise RobustSurfaceError("camera CSV differs from the parent run")
    changed_labels: list[str] = []
    for item in manifest["label_files"]:
        source = mapping_gt_root / item["relative_path"]
        if not source.is_file() or sha256_file(source) != item["sha256"]:
            changed_labels.append(item["relative_path"])
    if changed_labels:
        raise RobustSurfaceError(
            f"{len(changed_labels)} source label file(s) differ; first={changed_labels[0]}"
        )
    if mesh.mesh_sha256 != sha256_file(mesh_obj):
        raise RobustSurfaceError("mesh differs from its cache/parent identity")
    verified_units = 0
    for stage in ("implicit_surface_evidence", "candidate_store"):
        stage_manifest_path = parent_root / "checkpoints" / f"{stage}.manifest.json"
        if not stage_manifest_path.is_file():
            raise RobustSurfaceError(f"parent stage is not frozen: {stage}")
        stage_manifest = json.loads(stage_manifest_path.read_text(encoding="utf-8"))
        for unit in stage_manifest["units"]:
            path = parent_root / "checkpoints" / stage / unit["name"]
            if not path.is_file() or sha256_file(path) != unit["sha256"]:
                raise RobustSurfaceError(f"parent checkpoint changed: {path}")
            if stage == "implicit_surface_evidence":
                document = json.loads(path.read_text(encoding="utf-8"))
                payload = document.get("payload", {})
                if payload.get("schema_version") != "approach3_implicit_surface_evidence_v3":
                    raise RobustSurfaceError(
                        "parent source evidence predates the physical Brown-distortion "
                        f"domain guard and must be regenerated in a new fast run: {path}"
                    )
                for record in payload.get("labels", []):
                    domain = record.get("source_projection_domain", {})
                    if (
                        record.get("schema_version") != "approach3_implicit_label_evidence_v3"
                        or domain.get("policy")
                        != PROJECTION_DOMAIN_POLICY
                    ):
                        raise RobustSurfaceError(
                            "parent label evidence has no verified physical projection domain: "
                            f"{path}"
                        )
                camera_id = str(payload.get("camera_id", ""))
                camera = cameras.get(camera_id.casefold())
                if camera is None:
                    raise RobustSurfaceError(
                        f"source checkpoint camera is absent from the registry: {camera_id}"
                    )
                validate_source_evidence_payload(
                    payload,
                    camera=camera,
                    mesh=mesh,
                    maximum_roundtrip_error_px=maximum_roundtrip_error_px,
                )
            verified_units += 1
    return {
        "schema_version": "approach3_parent_integrity_audit_v1",
        "input_identity": manifest["input_identity"],
        "camera_csv_sha256": manifest["camera_csv_sha256"],
        "mesh_sha256": mesh.mesh_sha256,
        "label_file_count": len(manifest["label_files"]),
        "verified_checkpoint_unit_count": verified_units,
        "parent_input_manifest_sha256": sha256_file(input_path),
    }


def _component_masks(components: list[dict[str, Any]]) -> list[_MaskROI]:
    result: list[_MaskROI] = []
    for component in components:
        document = component["mask_rle"]
        image_shape = tuple(int(value) for value in document["size"])
        roi = document.get("roi")
        if roi is None:
            result.append(_MaskROI(decode_binary_mask(document), 0, 0, image_shape))
            continue
        x, y, width, height = (int(value) for value in roi)
        local_document = {**document, "size": [height, width]}
        local_document.pop("roi", None)
        result.append(_MaskROI(decode_binary_mask(local_document), x, y, image_shape))
    return result


def _share_mesh_edge(first: set[int], second: set[int], faces: np.ndarray) -> bool:
    if not first or not second:
        return False
    edges: set[tuple[int, int]] = set()
    for face_id in first:
        tri = faces[face_id]
        edges.update(
            tuple(sorted((int(tri[index]), int(tri[(index + 1) % 3]))))
            for index in range(3)
        )
    for face_id in second:
        tri = faces[face_id]
        for index in range(3):
            if tuple(sorted((int(tri[index]), int(tri[(index + 1) % 3])))) in edges:
                return True
    return False


def _verified_crack(first_faces: set[int], second_faces: set[int], first_mask: _MaskROI,
                    second_mask: _MaskROI, mesh: MeshCache, *, maximum_gap_m: float,
                    maximum_pixel_gap: int) -> bool:
    a_bounds, b_bounds = first_mask.bounds, second_mask.bounds
    if (
        a_bounds[2] + maximum_pixel_gap < b_bounds[0]
        or b_bounds[2] + maximum_pixel_gap < a_bounds[0]
        or a_bounds[3] + maximum_pixel_gap < b_bounds[1]
        or b_bounds[3] + maximum_pixel_gap < a_bounds[1]
    ):
        return False
    ay, ax = np.nonzero(first_mask.mask)
    by, bx = np.nonzero(second_mask.mask)
    first_pixels = np.column_stack((ax + first_mask.x, ay + first_mask.y))
    second_pixels = np.column_stack((bx + second_mask.x, by + second_mask.y))
    if not len(first_pixels) or not len(second_pixels):
        return False
    small_pixels, large_pixels = (
        (first_pixels, second_pixels) if len(first_pixels) <= len(second_pixels)
        else (second_pixels, first_pixels)
    )
    pixel_distances, _ = cKDTree(large_pixels).query(
        small_pixels, k=1, distance_upper_bound=np.sqrt(ROBUST_SURFACE_DEFAULT_DISTANCE_UPPER_BOUND) * maximum_pixel_gap
    )
    if not np.any(np.isfinite(pixel_distances)):
        return False
    first_vertices = np.unique(mesh.faces[np.fromiter(first_faces, dtype=np.int64)].reshape(-1))
    second_vertices = np.unique(mesh.faces[np.fromiter(second_faces, dtype=np.int64)].reshape(-1))
    if not len(first_vertices) or not len(second_vertices):
        return False
    a = np.asarray(mesh.positions[first_vertices], dtype=np.float64)
    b = np.asarray(mesh.positions[second_vertices], dtype=np.float64)
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    distances, _ = cKDTree(large).query(small, k=1, distance_upper_bound=maximum_gap_m)
    return bool(np.any(np.isfinite(distances)))


def _clusters(components: list[dict[str, Any]], masks: list[_MaskROI], mesh: MeshCache,
              *, maximum_crack_m: float, maximum_pixel_gap: int) -> list[list[int]]:
    face_sets = [set(map(int, item.get("primitive_ids", []))) for item in components]
    graph = [set() for _ in components]
    for first in range(len(components)):
        for second in range(first + 1, len(components)):
            connected = _share_mesh_edge(face_sets[first], face_sets[second], mesh.faces)
            if not connected:
                connected = _verified_crack(
                    face_sets[first], face_sets[second], masks[first], masks[second], mesh,
                    maximum_gap_m=maximum_crack_m, maximum_pixel_gap=maximum_pixel_gap,
                )
            if connected:
                graph[first].add(second)
                graph[second].add(first)
    groups: list[list[int]] = []
    unseen = set(range(len(components)))
    while unseen:
        seed = min(unseen)
        stack = [seed]
        group: list[int] = []
        unseen.remove(seed)
        while stack:
            value = stack.pop()
            group.append(value)
            for neighbor in sorted(graph[value], reverse=True):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    stack.append(neighbor)
        groups.append(sorted(group))
    return groups


def _polygon_distance(label: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int]]:
    vertices = np.asarray(label["pixel_vertices"], dtype=np.float64)
    image_width, image_height = int(label["image_width"]), int(label["image_height"])
    x0 = max(0, int(np.floor(vertices[:, 0].min())) - 2)
    y0 = max(0, int(np.floor(vertices[:, 1].min())) - 2)
    x1 = min(image_width, int(np.ceil(vertices[:, 0].max())) + 3)
    y1 = min(image_height, int(np.ceil(vertices[:, 1].max())) + 3)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    points = np.rint(vertices - np.asarray([x0, y0])).astype(np.int32)
    cv2.fillPoly(mask, [points], 1)
    return cv2.distanceTransform(mask, cv2.DIST_L2, ROBUST_SURFACE_POLYGON_DISTANCE_DISTANCETRANSFORM_SETTING), (x0, y0)


def _mask_in_box(value: _MaskROI, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    result = np.zeros((y1-y0, x1-x0), dtype=bool)
    vx0, vy0, vx1, vy1 = value.bounds
    ix0, iy0, ix1, iy1 = max(x0, vx0), max(y0, vy0), min(x1, vx1), min(y1, vy1)
    if ix1 > ix0 and iy1 > iy0:
        result[iy0-y0:iy1-y0, ix0-x0:ix1-x0] = value.mask[
            iy0-vy0:iy1-vy0, ix0-vx0:ix1-vx0
        ]
    return result


def filter_source_record(record: dict[str, Any], mesh: MeshCache, settings: dict[str, Any]) -> SourceClusterResult:
    accepted_components = [
        item for item in record.get("evidence_components", []) if item.get("status") == "accepted"
    ]
    parent_faces = set(map(int, record.get("accepted_face_ids", [])))
    base = dict(record)
    base["schema_version"] = "approach3_filtered_implicit_label_evidence_v3"
    base["parent_schema_version"] = record.get("schema_version")
    base["parent_record_sha256"] = canonical_json_sha256(record)
    if not accepted_components:
        base.update({
            "filtered_status": "no_accepted_source_surface",
            "filtered_reason_codes": ["no_accepted_source_surface"],
            "selected_cluster_ids": [], "source_surface_clusters": [],
        })
        return SourceClusterResult(base, False)

    masks = _component_masks(accepted_components)
    groups = _clusters(
        accepted_components, masks, mesh,
        maximum_crack_m=float(settings["maximum_verified_crack_m"]),
        maximum_pixel_gap=int(settings["maximum_adjacent_source_pixel_gap"]),
    )
    distance, offset = _polygon_distance(record["label"])
    x0, y0 = offset
    deepest_y, deepest_x = np.unravel_index(int(np.argmax(distance)), distance.shape)
    deepest_global = (deepest_y + y0, deepest_x + x0)
    cluster_records: list[dict[str, Any]] = []
    for cluster_id, indices in enumerate(groups):
        box = (x0, y0, x0 + distance.shape[1], y0 + distance.shape[0])
        local = np.logical_or.reduce([_mask_in_box(masks[index], box) for index in indices])
        weights = np.square(distance, dtype=np.float64)
        score = float(weights[local].sum())
        if score <= 0:
            score = float(np.count_nonzero(local)) * ROBUST_SURFACE_PARAM_FILTER_SOURCE_RECORD_SCORE
        faces = sorted({
            int(face_id) for index in indices
            for face_id in accepted_components[index].get("primitive_ids", [])
        })
        contains_deepest = any(masks[index].contains(*deepest_global) for index in indices)
        cluster_records.append({
            "cluster_id": cluster_id,
            "component_ids": [accepted_components[index]["component_id"] for index in indices],
            "weighted_support": score,
            "pixel_count": int(sum(np.count_nonzero(masks[index].mask) for index in indices)),
            "contains_deepest_polygon_support": contains_deepest,
            "face_ids": faces,
            "median_depth_m": float(np.median([
                accepted_components[index]["median_depth_m"] for index in indices
            ])),
        })
    total = sum(item["weighted_support"] for item in cluster_records)
    ranked = sorted(cluster_records, key=lambda item: (-item["weighted_support"], item["cluster_id"]))
    top = ranked[0]
    second = ranked[1]["weighted_support"] if len(ranked) > 1 else 0.0
    share = top["weighted_support"] / max(total, ROBUST_SURFACE_PARAM_FILTER_SOURCE_RECORD_SHARE)
    ratio = top["weighted_support"] / max(second, ROBUST_SURFACE_PARAM_FILTER_SOURCE_RECORD_RATIO)
    selected = (
        len(ranked) == 1
        or (
            top["contains_deepest_polygon_support"]
            and (
                share >= float(settings["minimum_weighted_support_share"])
                or ratio >= float(settings["minimum_top_to_next_ratio"])
            )
        )
    )
    for item in cluster_records:
        item["weighted_support_share"] = item["weighted_support"] / max(total, ROBUST_SURFACE_PARAM_FILTER_SOURCE_RECORD_ITEM_WEIGHTED_SUPPORT_SHARE)
        item["selected"] = bool(selected and item["cluster_id"] == top["cluster_id"])

    if selected:
        selected_faces = set(map(int, top["face_ids"]))
        selected_indices = next(group for group, item in zip(groups, cluster_records)
                                if item["cluster_id"] == top["cluster_id"])
        bounds = [masks[index].bounds for index in selected_indices]
        rx0, ry0 = min(item[0] for item in bounds), min(item[1] for item in bounds)
        rx1, ry1 = max(item[2] for item in bounds), max(item[3] for item in bounds)
        selected_mask = np.logical_or.reduce([
            _mask_in_box(masks[index], (rx0, ry0, rx1, ry1)) for index in selected_indices
        ])
        if np.any(selected_mask):
            base["accepted_mask_rle"] = encode_binary_mask_roi(
                selected_mask, image_shape=masks[selected_indices[0]].image_shape,
                offset_xy=(rx0, ry0),
            )
        base["accepted_face_ids"] = sorted(selected_faces)
        base["accepted_face_count"] = len(selected_faces)
        base["surface_appearance_samples"] = [
            sample for sample in record.get("surface_appearance_samples", [])
            if int(sample["face_id"]) in selected_faces
        ]
        base["filtered_status"] = "accepted_selected_cluster"
        base["filtered_reason_codes"] = ["source_surface_cluster_pruned"] if selected_faces != parent_faces else []
        base["selected_cluster_ids"] = [top["cluster_id"]]
    else:
        base["filtered_status"] = "ambiguous_source_surface"
        base["filtered_reason_codes"] = ["ambiguous_source_surface"]
        base["selected_cluster_ids"] = []
        base["accepted_face_ids"] = []
        base["accepted_face_count"] = 0
        base["surface_appearance_samples"] = []
    base["source_surface_clusters"] = cluster_records
    base["cluster_selection_metrics"] = {
        "top_weighted_support_share": share,
        "top_to_next_ratio": ratio,
        "top_contains_deepest_polygon_support": top["contains_deepest_polygon_support"],
    }
    return SourceClusterResult(base, set(base["accepted_face_ids"]) != parent_faces)


def load_parent_source_records(parent_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted((parent_root / "checkpoints" / "implicit_surface_evidence").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        records.extend(document["payload"].get("labels", []))
    return sorted(records, key=lambda value: value["label"]["region_id"])
