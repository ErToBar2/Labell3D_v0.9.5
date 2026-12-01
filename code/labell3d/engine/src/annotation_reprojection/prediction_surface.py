from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .camera import project_world_physical
from .gpu_renderer import GBuffer
from .hashing import atomic_write_json, sha256_file
from .mesh_cache import MeshCache
from .models import Camera
from .rle import encode_binary_mask_roi
from .source_evidence_fast import _conditional_roots

# Sampling and execution defaults.
PREDICTION_SURFACE_PARAM_ENSURE_SURFACE_CELL_FACE_RESOLUTIONS_INTEGER_LIMIT = 250000


# Sampling and execution defaults.
PREDICTION_SURFACE_PARAM_NORMALIZED_CONTOUR_SAMPLING_SCHEDULE = (0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032)
PREDICTION_SURFACE_PARAM_QUANTIZE_SURFACE_CELLS_U = 1e-09
PREDICTION_SURFACE_PARAM_QUANTIZE_SURFACE_CELLS_V = 1e-09


# Module parameters. Explicit configuration overrides take precedence.
PREDICTION_SURFACE_DEFAULT_PADDING_PX = 8
PREDICTION_SURFACE_DEFAULT_NORMAL_DEGREES = 100.0
PREDICTION_SURFACE_DEFAULT_DEPTH_ABSOLUTE_M = 0.08
PREDICTION_SURFACE_DEFAULT_DEPTH_RELATIVE = 0.015
PREDICTION_SURFACE_DEFAULT_DURABLE = True
PREDICTION_SURFACE_NORMALIZED_CONTOUR_LEN_POINTS_THRESHOLD = 64
PREDICTION_SURFACE_DEFAULT_CONNECTIVITY = 8
PREDICTION_SURFACE_NORMALIZED_CONTOUR_3_THRESHOLD = 3
PREDICTION_SURFACE_NORMALIZED_CONTOUR_3_THRESHOLD_2 = 64
PREDICTION_SURFACE_PROJECT_PREDICTION_ROI_EDGE_FRACTION_THRESHOLD = 0.25
PREDICTION_SURFACE_NORMALIZED_CONTOUR_ROUND_SETTING = 9
PREDICTION_SURFACE_PROJECT_PREDICTION_ROI_ROUNDTRIP_THRESHOLD = 0.25
PREDICTION_SURFACE_PROJECT_PREDICTION_ROI_ROUNDTRIP_THRESHOLD_2 = 1e-06
PREDICTION_SURFACE_ENSURE_SURFACE_CELL_FACE_RESOLUTIONS_IDENTITY_SETTING = 1000000
PREDICTION_SURFACE_PROJECT_PREDICTION_ROI_NP_MIN_BARYCENTRIC_AXIS_1_THRESHOLD = 0.02
PREDICTION_SURFACE_DEFAULT_PREDICTION_CONFIDENCE = 12
PREDICTION_SURFACE_NORMALIZED_CONTOUR_ROUND_SETTING_2 = 0.5
PREDICTION_SURFACE_NORMALIZED_CONTOUR_INDICES_SETTING = 64
PREDICTION_SURFACE_DEFAULT_EDGE_M = 1.0
PREDICTION_SURFACE_DEFAULT_FACE_COUNT = 1



SURFACE_CELL_SCHEMA = "annotation_reprojection_triangle_surface_cells_v1"
SURFACE_CELL_EDGE_M = 0.005


@dataclass(frozen=True)
class ProjectedPredictionComponent:
    document: dict[str, Any]
    cells: np.ndarray


CELL_DTYPE = np.dtype([
    ("face_id", "<u4"),
    ("u", "<u4"),
    ("v", "<u4"),
    ("orientation", "u1"),
    ("resolution", "<u4"),
])


def positive_component_rois(
    mask: np.ndarray, *, padding_px: int = PREDICTION_SURFACE_DEFAULT_PADDING_PX
) -> tuple[tuple[int, tuple[int, int, int, int]], ...]:
    values = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(values, connectivity=PREDICTION_SURFACE_DEFAULT_CONNECTIVITY)
    result: list[tuple[int, tuple[int, int, int, int]]] = []
    height, width = values.shape
    for component in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[component])
        if area <= 0:
            continue
        result.append((component, (
            max(0, x-padding_px), max(0, y-padding_px),
            min(width, x+w+padding_px), min(height, y+h+padding_px),
        )))
    return tuple(result)


def merge_component_rois(
    components: Iterable[tuple[int, tuple[int, int, int, int]]],
) -> tuple[tuple[tuple[int, int, int, int], tuple[int, ...]], ...]:
    """Merge intersecting padded bounds while retaining component identities."""

    groups: list[tuple[list[int], list[int]]] = []
    for component_id, roi in components:
        bounds = [int(value) for value in roi]
        matching: list[int] = []
        for index, (existing, _ids) in enumerate(groups):
            if not (
                bounds[2] < existing[0] or existing[2] < bounds[0]
                or bounds[3] < existing[1] or existing[3] < bounds[1]
            ):
                matching.append(index)
        ids = [int(component_id)]
        for index in reversed(matching):
            existing, existing_ids = groups.pop(index)
            bounds = [
                min(bounds[0], existing[0]), min(bounds[1], existing[1]),
                max(bounds[2], existing[2]), max(bounds[3], existing[3]),
            ]
            ids.extend(existing_ids)
        groups.append((bounds, ids))
    groups.sort(key=lambda item: (item[0][1], item[0][0], tuple(sorted(item[1]))))
    return tuple(
        (tuple(bounds), tuple(sorted(ids)))  # type: ignore[arg-type]
        for bounds, ids in groups
    )


def _normalized_contour(mask: np.ndarray, *, offset_xy: tuple[int, int], image_size: tuple[int, int]) -> list[list[float]]:
    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    perimeter = max(1.0, float(cv2.arcLength(contour, True)))
    simplified = contour
    for fraction in PREDICTION_SURFACE_PARAM_NORMALIZED_CONTOUR_SAMPLING_SCHEDULE:
        candidate = cv2.approxPolyDP(contour, perimeter*fraction, True)
        if PREDICTION_SURFACE_NORMALIZED_CONTOUR_3_THRESHOLD <= len(candidate) <= PREDICTION_SURFACE_NORMALIZED_CONTOUR_3_THRESHOLD_2:
            simplified = candidate
            break
    points = simplified.reshape(-1, 2)
    if len(points) > PREDICTION_SURFACE_NORMALIZED_CONTOUR_LEN_POINTS_THRESHOLD:
        indices = np.linspace(0, len(points)-1, PREDICTION_SURFACE_NORMALIZED_CONTOUR_INDICES_SETTING).round().astype(np.int64)
        points = points[indices]
    width, height = image_size
    ox, oy = offset_xy
    return [
        [round((ox+float(x)+PREDICTION_SURFACE_NORMALIZED_CONTOUR_ROUND_SETTING_2)/width, PREDICTION_SURFACE_NORMALIZED_CONTOUR_ROUND_SETTING), round((oy+float(y)+PREDICTION_SURFACE_NORMALIZED_CONTOUR_ROUND_SETTING_2)/height, PREDICTION_SURFACE_NORMALIZED_CONTOUR_ROUND_SETTING)]
        for x, y in points
    ]


def _face_resolution(mesh: MeshCache, face_ids: np.ndarray, edge_m: float) -> np.ndarray:
    triangles = np.asarray(mesh.positions[mesh.faces[face_ids]], dtype=np.float64)
    lengths = np.stack((
        np.linalg.norm(triangles[:, 1]-triangles[:, 0], axis=1),
        np.linalg.norm(triangles[:, 2]-triangles[:, 1], axis=1),
        np.linalg.norm(triangles[:, 0]-triangles[:, 2], axis=1),
    ), axis=1)
    return np.maximum(1, np.ceil(lengths.max(axis=1)/float(edge_m))).astype(np.uint32)


def ensure_surface_cell_face_resolutions(
    mesh: MeshCache, cache_root: Path, *, edge_m: float = SURFACE_CELL_EDGE_M
) -> tuple[np.ndarray, str]:
    """Create one bounded, reusable face-resolution lookup for a mesh."""

    identity = f"{round(float(edge_m)*PREDICTION_SURFACE_ENSURE_SURFACE_CELL_FACE_RESOLUTIONS_IDENTITY_SETTING):d}um"
    root = cache_root / "prediction_surface_cells"
    path = root / f"face_resolution_{identity}.npy"
    manifest_path = root / f"face_resolution_{identity}.json"
    if path.is_file() and manifest_path.is_file():
        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("mesh_sha256") != mesh.mesh_sha256
            or float(manifest.get("edge_m", -PREDICTION_SURFACE_DEFAULT_EDGE_M)) != float(edge_m)
            or int(manifest.get("face_count", -PREDICTION_SURFACE_DEFAULT_FACE_COUNT)) != len(mesh.faces)
            or sha256_file(path) != manifest.get("sha256")
        ):
            raise ValueError("surface-cell face-resolution cache identity differs")
        return np.load(path, mmap_mode="r"), str(manifest["sha256"])
    root.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=root
    )
    os.close(handle)
    temporary = Path(temporary_name)
    temporary.unlink(missing_ok=True)
    try:
        output = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.uint32, shape=(len(mesh.faces),)
        )
        for start in range(0, len(mesh.faces), 250_000):
            end = min(len(mesh.faces), start+PREDICTION_SURFACE_PARAM_ENSURE_SURFACE_CELL_FACE_RESOLUTIONS_INTEGER_LIMIT)
            ids = np.arange(start, end, dtype=np.int64)
            output[start:end] = _face_resolution(mesh, ids, edge_m)
        output.flush()
        del output
        digest = sha256_file(temporary)
        os.replace(temporary, path)
        atomic_write_json(manifest_path, {
            "schema_version": "annotation_reprojection_surface_cell_face_resolution_v1",
            "mesh_sha256": mesh.mesh_sha256,
            "edge_m": float(edge_m), "face_count": len(mesh.faces),
            "file": path.name, "sha256": digest,
        })
        return np.load(path, mmap_mode="r"), digest
    finally:
        temporary.unlink(missing_ok=True)


def quantize_surface_cells(
    mesh: MeshCache,
    face_ids: np.ndarray,
    barycentric: np.ndarray,
    *,
    edge_m: float = SURFACE_CELL_EDGE_M,
    face_resolutions: np.ndarray | None = None,
) -> np.ndarray:
    faces = np.asarray(face_ids, dtype=np.uint32).reshape(-1)
    bary = np.asarray(barycentric, dtype=np.float64).reshape(-1, 3)
    if len(faces) != len(bary):
        raise ValueError("face and barycentric sample counts differ")
    if not len(faces):
        return np.empty(0, dtype=CELL_DTYPE)
    resolution = (
        np.asarray(face_resolutions[faces], dtype=np.uint32)
        if face_resolutions is not None else _face_resolution(mesh, faces, edge_m)
    )
    x = np.clip(bary[:, 1], 0.0, 1.0)*resolution
    y = np.clip(bary[:, 2], 0.0, 1.0)*resolution
    u = np.floor(np.minimum(x, resolution-PREDICTION_SURFACE_PARAM_QUANTIZE_SURFACE_CELLS_U)).astype(np.uint32)
    v = np.floor(np.minimum(y, resolution-PREDICTION_SURFACE_PARAM_QUANTIZE_SURFACE_CELLS_V)).astype(np.uint32)
    overflow = (u.astype(np.uint64)+v.astype(np.uint64)) >= resolution
    if np.any(overflow):
        # Numerical interpolation at the face hypotenuse belongs to its last
        # upward microtriangle.
        excess = u[overflow].astype(np.int64)+v[overflow].astype(np.int64)-resolution[overflow].astype(np.int64)+1
        choose_u = u[overflow] >= v[overflow]
        adjusted_u = u[overflow].astype(np.int64)-np.where(choose_u, excess, 0)
        adjusted_v = v[overflow].astype(np.int64)-np.where(choose_u, 0, excess)
        u[overflow] = np.maximum(0, adjusted_u).astype(np.uint32)
        v[overflow] = np.maximum(0, adjusted_v).astype(np.uint32)
    fractional = (x-u)+(y-v)
    orientation = (
        (fractional > 1.0)
        & ((u.astype(np.uint64)+v.astype(np.uint64)+2) <= resolution)
    ).astype(np.uint8)
    cells = np.empty(len(faces), dtype=CELL_DTYPE)
    cells["face_id"] = faces
    cells["u"] = u
    cells["v"] = v
    cells["orientation"] = orientation
    cells["resolution"] = resolution
    return np.unique(cells)


def surface_cell_triangles(mesh: MeshCache, cells: np.ndarray) -> np.ndarray:
    values = np.asarray(cells, dtype=CELL_DTYPE).reshape(-1)
    if not len(values):
        return np.empty((0, 3, 3), dtype=np.float32)
    face_ids = values["face_id"].astype(np.int64)
    triangle = np.asarray(mesh.positions[mesh.faces[face_ids]], dtype=np.float64)
    n = values["resolution"].astype(np.float64)
    u = values["u"].astype(np.float64)
    v = values["v"].astype(np.float64)
    down = values["orientation"].astype(bool)
    uv = np.empty((len(values), 3, 2), dtype=np.float64)
    uv[:, 0] = np.column_stack((u, v))
    uv[:, 1] = np.column_stack((u+1.0, v))
    uv[:, 2] = np.column_stack((u, v+1.0))
    uv[down, 0] = np.column_stack((u[down]+1.0, v[down]))
    uv[down, 1] = np.column_stack((u[down]+1.0, v[down]+1.0))
    uv[down, 2] = np.column_stack((u[down], v[down]+1.0))
    uv /= n[:, None, None]
    bary = np.empty((len(values), 3, 3), dtype=np.float64)
    bary[:, :, 1:] = uv
    bary[:, :, 0] = 1.0-uv.sum(axis=2)
    return np.einsum("nvi,nij->nvj", bary, triangle).astype(np.float32)


def surface_cell_area_m2(mesh: MeshCache, cells: np.ndarray) -> float:
    values = np.asarray(cells, dtype=CELL_DTYPE).reshape(-1)
    if not len(values):
        return 0.0
    triangles = np.asarray(mesh.positions[mesh.faces[values["face_id"]]], dtype=np.float64)
    areas = 0.5*np.linalg.norm(
        np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1
    )
    n = values["resolution"].astype(np.float64)
    return float(np.sum(areas/(n*n)))


def project_prediction_roi(
    *,
    observation_id: str,
    source_camera_id: str,
    parent_component_id: int,
    class_id: int,
    full_mask: np.ndarray,
    component_mask_roi: np.ndarray | None = None,
    roi_xyxy: tuple[int, int, int, int],
    gbuffer: GBuffer,
    camera: Camera,
    mesh: MeshCache,
    normal_degrees: float = PREDICTION_SURFACE_DEFAULT_NORMAL_DEGREES,
    depth_absolute_m: float = PREDICTION_SURFACE_DEFAULT_DEPTH_ABSOLUTE_M,
    depth_relative: float = PREDICTION_SURFACE_DEFAULT_DEPTH_RELATIVE,
    surface_cell_edge_m: float = SURFACE_CELL_EDGE_M,
    face_resolutions: np.ndarray | None = None,
    parent_mean_confidence: float | None = None,
) -> tuple[ProjectedPredictionComponent, ...]:
    x0, y0, x1, y1 = roi_xyxy
    local_mask = np.asarray(
        full_mask[y0:y1, x0:x1] if component_mask_roi is None else component_mask_roi,
        dtype=np.bool_,
    )
    if local_mask.shape != gbuffer.primitive_id.shape:
        raise ValueError("mask ROI and G-buffer dimensions differ")
    valid = (
        local_mask & (gbuffer.primitive_id > 0)
        & np.isfinite(gbuffer.linear_depth) & (gbuffer.linear_depth > 0)
    )
    roots = _conditional_roots(
        valid,
        np.asarray(gbuffer.linear_depth, dtype=np.float64),
        np.asarray(gbuffer.world_normal, dtype=np.float64),
        float(depth_absolute_m), float(depth_relative),
        float(np.cos(np.deg2rad(normal_degrees))),
    )
    result: list[ProjectedPredictionComponent] = []
    image_height, image_width = full_mask.shape
    parent_pixels = int(local_mask.sum())
    mapped_total = int(valid.sum())
    for local_index, root in enumerate(np.unique(roots[roots >= 0])):
        component_mask = roots == root
        ys, xs = np.nonzero(component_mask)
        if not len(xs):
            continue
        face_ids = gbuffer.primitive_id[ys, xs].astype(np.int64)-1
        barycentric = np.asarray(gbuffer.barycentric[ys, xs], dtype=np.float64)
        cells = quantize_surface_cells(
            mesh, face_ids, barycentric, edge_m=surface_cell_edge_m,
            face_resolutions=face_resolutions,
        )
        triangles = np.asarray(mesh.positions[mesh.faces[face_ids]], dtype=np.float64)
        local_points = np.einsum("ni,nij->nj", barycentric, triangles)
        world_points = local_points+mesh.origin_world
        projected, projected_depth = project_world_physical(world_points, camera)
        valid_projection = (
            np.isfinite(projected).all(axis=1)
            & np.isfinite(projected_depth) & (projected_depth > 0)
        )
        source_pixels = np.column_stack((xs+x0+0.5, ys+y0+0.5))
        errors = np.linalg.norm(projected-source_pixels, axis=1)
        roundtrip = float(np.max(errors[valid_projection], initial=0.0))
        local_x0, local_y0 = int(xs.min()), int(ys.min())
        local_x1, local_y1 = int(xs.max())+1, int(ys.max())+1
        cropped = component_mask[local_y0:local_y1, local_x0:local_x1]
        face_unique = np.unique(face_ids).astype(np.uint32)
        edge_fraction = float(np.mean(np.min(barycentric, axis=1) < PREDICTION_SURFACE_PROJECT_PREDICTION_ROI_NP_MIN_BARYCENTRIC_AXIS_1_THRESHOLD))
        reasons: list[str] = []
        if roundtrip > PREDICTION_SURFACE_PROJECT_PREDICTION_ROI_ROUNDTRIP_THRESHOLD+PREDICTION_SURFACE_PROJECT_PREDICTION_ROI_ROUNDTRIP_THRESHOLD_2:
            reasons.append("source_roundtrip_exceeds_0_25px")
        if edge_fraction > PREDICTION_SURFACE_PROJECT_PREDICTION_ROI_EDGE_FRACTION_THRESHOLD:
            reasons.append("depth_edge_uncertain")
        if mapped_total < parent_pixels:
            reasons.append("partially_off_mesh_prediction")
        component_id = f"{observation_id}_c{parent_component_id:04d}_s{local_index:03d}"
        document = {
            "schema_version": "annotation_reprojection_projected_semantic_component_v1",
            "component_id": component_id,
            "parent_component_id": int(parent_component_id),
            "observation_id": observation_id,
            "source_camera_id": source_camera_id,
            "class_id": int(class_id),
            "status": "needs_review" if reasons else "unreviewed",
            "reason_codes": reasons,
            "source_mask_rle": encode_binary_mask_roi(
                cropped,
                image_shape=(image_height, image_width),
                offset_xy=(x0+local_x0, y0+local_y0),
            ),
            "normalized_polygon": _normalized_contour(
                cropped,
                offset_xy=(x0+local_x0, y0+local_y0),
                image_size=(image_width, image_height),
            ),
            "source_positive_pixels": parent_pixels,
            "mapped_pixel_count": int(len(xs)),
            "parent_mapped_pixel_count": mapped_total,
            "parent_off_mesh_pixel_count": int(parent_pixels-mapped_total),
            "prediction_confidence": (
                round(float(parent_mean_confidence), PREDICTION_SURFACE_DEFAULT_PREDICTION_CONFIDENCE)
                if parent_mean_confidence is not None else None
            ),
            "confidence_kind": (
                "raw_model_score_region_mean"
                if parent_mean_confidence is not None
                else "unavailable_binary_semantic"
            ),
            "accepted_face_ids": [int(value) for value in face_unique],
            "source_roundtrip_max_error_px": roundtrip,
            "mesh_edge_pixel_fraction": edge_fraction,
            "surface_area_m2": surface_cell_area_m2(mesh, cells),
            "bounds_local": [local_points.min(axis=0).tolist(), local_points.max(axis=0).tolist()],
            "surface_cell_count": int(len(cells)),
            "surface_cell_schema": SURFACE_CELL_SCHEMA,
        }
        result.append(ProjectedPredictionComponent(document=document, cells=cells))
    return tuple(result)


def atomic_write_npz(
    path: Path, *, durable: bool = PREDICTION_SURFACE_DEFAULT_DURABLE, **arrays: np.ndarray
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
        if path.exists():
            if sha256_file(path) != sha256_file(temporary):
                raise FileExistsError(f"completed surface-cell checkpoint differs: {path}")
        else:
            os.replace(temporary, path)
        return sha256_file(path)
    finally:
        temporary.unlink(missing_ok=True)


def concatenate_component_cells(
    components: Iterable[ProjectedPredictionComponent],
) -> tuple[np.ndarray, np.ndarray]:
    values = tuple(components)
    offsets = np.zeros(len(values)+1, dtype=np.uint64)
    parts = []
    for index, component in enumerate(values):
        parts.append(np.asarray(component.cells, dtype=CELL_DTYPE))
        offsets[index+1] = offsets[index]+len(component.cells)
    cells = np.concatenate(parts) if parts else np.empty(0, dtype=CELL_DTYPE)
    return cells, offsets
