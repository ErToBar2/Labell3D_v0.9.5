from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .camera import (
    PROJECTION_DOMAIN_POLICY,
    PROJECTION_DOMAIN_SCHEMA,
    project_world_physical,
    projection_domain,
)
from .gpu_renderer import GBuffer
from .mesh_cache import MeshCache
from .metrics import appearance_metrics_cached, geometry_metrics, prepare_appearance_cache
from .models import Camera, PolygonLabel
from .rle import encode_binary_mask_roi
from .roi import local_polygon
from .serialization import label_to_dict
from .source_evidence import source_appearance_support
from .source_evidence_fast import FastEvidenceComponent, split_source_evidence_fast
from .source_geometry import source_geometry_summary

# Module parameters. Explicit configuration overrides take precedence.
IMPLICIT_EVIDENCE_DEFAULT_MAXIMUM_SAMPLES = 2048
IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_FLOAT_MASK_SUM_THRESHOLD = 256.0
IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_BACKGROUND_FRACTION_THRESHOLD = 0.05
IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_EDGE_FRACTION_THRESHOLD = 0.1
IMPLICIT_EVIDENCE_SURFACE_AREA_FROM_GBUFFER_PIXELS_HEIGHT_THRESHOLD = 2
IMPLICIT_EVIDENCE_SURFACE_AREA_FROM_GBUFFER_PIXELS_WIDTH_THRESHOLD = 2
IMPLICIT_EVIDENCE_DEFAULT_AXIS = 2
IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_MAXIMUM_ROUNDTRIP_THRESHOLD = 1e-06
IMPLICIT_EVIDENCE_ADOPT_SUPERSAMPLED_FACE_ASSOCIATIONS_REFINED_ERROR_THRESHOLD = 1e-06
IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_MAXIMUM_ROUNDTRIP_THRESHOLD_2 = 0.5
IMPLICIT_EVIDENCE_DEFAULT_LEGACY_FALLBACK_REQUIRED = 1e-06
IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_NP_MIN_GBUFFER_BARYCENTRIC_FOREGROUND_BOUNDARY_AXIS_1_THRESH = 0.02
IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_ERODED_SETTING = 3



def _surface_area_from_gbuffer_pixels(
    accepted_mask: np.ndarray,
    gbuffer: GBuffer,
    mesh: MeshCache,
) -> float:
    """Estimate painted surface area from the local raster-to-surface Jacobian.

    This avoids materializing clipped polygons.  Interior pixels use two adjacent
    barycentric surface samples on the same original face; boundary pixels inherit
    the deterministic median footprint of that face (or the ROI median).
    """

    height, width = accepted_mask.shape
    if height < IMPLICIT_EVIDENCE_SURFACE_AREA_FROM_GBUFFER_PIXELS_HEIGHT_THRESHOLD or width < IMPLICIT_EVIDENCE_SURFACE_AREA_FROM_GBUFFER_PIXELS_WIDTH_THRESHOLD or not np.any(accepted_mask):
        return 0.0
    primitive = np.asarray(gbuffer.primitive_id, dtype=np.int64) - 1
    valid = primitive >= 0
    world = np.full((height, width, 3), np.nan, dtype=np.float64)
    ys, xs = np.nonzero(valid)
    face_ids = primitive[ys, xs]
    triangles = (
        np.asarray(mesh.positions[np.asarray(mesh.faces[face_ids])], dtype=np.float64)
        + mesh.origin_world
    )
    world[ys, xs] = np.einsum(
        "ni,nij->nj",
        np.asarray(gbuffer.barycentric[ys, xs], dtype=np.float64),
        triangles,
    )
    local_valid = (
        valid[:-1, :-1]
        & valid[:-1, 1:]
        & valid[1:, :-1]
        & (primitive[:-1, :-1] == primitive[:-1, 1:])
        & (primitive[:-1, :-1] == primitive[1:, :-1])
    )
    footprint = np.full((height, width), np.nan, dtype=np.float64)
    dx = world[:-1, 1:] - world[:-1, :-1]
    dy = world[1:, :-1] - world[:-1, :-1]
    areas = np.linalg.norm(np.cross(dx, dy), axis=IMPLICIT_EVIDENCE_DEFAULT_AXIS)
    footprint[:-1, :-1][local_valid] = areas[local_valid]
    finite = np.isfinite(footprint) & (footprint > 0.0)
    fallback = float(np.median(footprint[finite])) if np.any(finite) else 0.0
    total = 0.0
    accepted_faces = np.unique(primitive[accepted_mask & valid])
    for face_id in accepted_faces:
        face_accepted = accepted_mask & (primitive == face_id)
        face_finite = finite & (primitive == face_id)
        face_fallback = (
            float(np.median(footprint[face_finite]))
            if np.any(face_finite)
            else fallback
        )
        known = face_accepted & finite
        total += float(np.sum(footprint[known]))
        total += float(np.count_nonzero(face_accepted & ~finite)) * face_fallback
    return total


def _component_document(
    component: FastEvidenceComponent,
    *,
    image_shape: tuple[int, int],
    offset_xy: tuple[int, int],
) -> dict[str, Any]:
    return {
        "component_id": component.component_id,
        "status": component.status,
        "reason_codes": list(component.reason_codes),
        "pixel_count": component.pixel_count,
        "core_pixel_count": component.core_pixel_count,
        "median_depth_m": component.median_depth_m,
        "appearance_support_p75": component.appearance_support_p75,
        "boundary_fraction": component.boundary_fraction,
        "primitive_ids": list(component.primitive_ids),
        "mask_rle": encode_binary_mask_roi(
            component.mask, image_shape=image_shape, offset_xy=offset_xy
        ),
    }


def build_implicit_label_evidence(
    *,
    label: PolygonLabel,
    camera: Camera,
    mesh: MeshCache,
    roi_xyxy: tuple[int, int, int, int],
    gbuffer: GBuffer,
    image_roi_rgb: np.ndarray,
    source_config: dict[str, Any],
    maximum_samples: int = IMPLICIT_EVIDENCE_DEFAULT_MAXIMUM_SAMPLES,
) -> dict[str, Any]:
    x0, y0, x1, y1 = roi_xyxy
    shape = (y1 - y0, x1 - x0)
    polygon = np.rint(local_polygon(label, roi_xyxy)).astype(np.int32)
    label_mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(label_mask, [polygon], 1)
    mask = label_mask.astype(bool)
    appearance_cache = prepare_appearance_cache(image_roi_rgb)
    support = source_appearance_support(image_roi_rgb)
    components = split_source_evidence_fast(
        label_mask=mask,
        primitive_id=gbuffer.primitive_id,
        linear_depth=gbuffer.linear_depth,
        world_normal=gbuffer.world_normal,
        appearance_support=support,
        depth_absolute_m=float(source_config["component_depth_absolute_m"]),
        depth_relative=float(source_config["component_depth_relative"]),
        normal_degrees=float(source_config["component_normal_degrees"]),
        minimum_component_pixels=int(source_config["minimum_component_pixels"]),
        minimum_core_pixels=int(source_config["minimum_core_pixels"]),
        minimum_appearance_support=float(source_config["minimum_appearance_support"]),
    )
    accepted_mask = np.zeros(shape, dtype=bool)
    for component in components:
        if component.status == "accepted":
            accepted_mask |= component.mask
    accepted_values = gbuffer.primitive_id[accepted_mask]
    accepted_face_ids = np.unique(accepted_values[accepted_values > 0] - 1).astype(np.uint32)

    geometry = geometry_metrics(mask)
    appearance = appearance_metrics_cached(appearance_cache, mask, gradient_retention=1.0)
    source_metrics = {
        "area_px": float(mask.sum()),
        "long_axis_px": geometry["projected_long_axis_px"],
        "short_axis_px": geometry["projected_short_axis_px"],
        "transverse_width_p20_px": geometry["transverse_width_p20_px"],
        "gradient_mean": appearance["interior_gradient_mean"],
        "surface_area_m2_estimate": _surface_area_from_gbuffer_pixels(
            accepted_mask, gbuffer, mesh
        ),
        "surface_area_estimator": "source_gbuffer_local_jacobian_v1",
    }

    ys, xs = np.nonzero(accepted_mask)
    if len(xs) > maximum_samples:
        indices = np.linspace(0, len(xs) - 1, maximum_samples).round().astype(np.int64)
        ys, xs = ys[indices], xs[indices]
    samples: list[dict[str, Any]] = []
    maximum_roundtrip = 0.0
    if len(xs):
        face_ids = gbuffer.primitive_id[ys, xs].astype(np.int64) - 1
        barycentric = np.asarray(gbuffer.barycentric[ys, xs], dtype=np.float64)
        triangles = (
            np.asarray(mesh.positions[np.asarray(mesh.faces[face_ids])], dtype=np.float64)
            + mesh.origin_world
        )
        world = np.einsum("ni,nij->nj", barycentric, triangles)
        projected, _ = project_world_physical(world, camera)
        source_pixels = np.column_stack((xs + x0 + 0.5, ys + y0 + 0.5))
        errors = np.linalg.norm(projected - source_pixels, axis=1)
        maximum_roundtrip = float(np.max(errors, initial=0.0))
        for index in range(len(xs)):
            samples.append(
                {
                    "face_id": int(face_ids[index]),
                    "barycentric": [float(value) for value in barycentric[index]],
                    "source_pixel": [float(value) for value in source_pixels[index]],
                    "source_gradient": float(appearance_cache.gradient[ys[index], xs[index]]),
                    "source_luminance": float(appearance_cache.luminance[ys[index], xs[index]]),
                }
            )
    if len(accepted_face_ids):
        face_vertices = np.asarray(mesh.faces[accepted_face_ids], dtype=np.int64)
        world_vertices = (
            np.asarray(mesh.positions[face_vertices], dtype=np.float64).reshape(-1, 3)
            + mesh.origin_world
        )
        bounds = [world_vertices.min(axis=0).tolist(), world_vertices.max(axis=0).tolist()]
    else:
        bounds = [[], []]
    tolerance = float(source_config["maximum_roundtrip_error_px"])
    eroded = cv2.erode(label_mask, np.ones((IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_ERODED_SETTING, IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_ERODED_SETTING), dtype=np.uint8), iterations=1).astype(bool)
    boundary = mask & ~eroded
    boundary_count = int(boundary.sum())
    background_fraction = (
        float(np.count_nonzero(gbuffer.primitive_id[boundary] == 0)) / boundary_count
        if boundary_count
        else 1.0
    )
    edge_fraction = 0.0
    foreground_boundary = boundary & (gbuffer.primitive_id > 0)
    if np.any(foreground_boundary):
        edge_fraction = float(
            np.mean(np.min(gbuffer.barycentric[foreground_boundary], axis=1) < IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_NP_MIN_GBUFFER_BARYCENTRIC_FOREGROUND_BOUNDARY_AXIS_1_THRESH)
        )
    uncertainty_reasons: list[str] = []
    if not len(accepted_face_ids):
        uncertainty_reasons.append("no_native_accepted_face")
    if float(mask.sum()) < IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_FLOAT_MASK_SUM_THRESHOLD:
        uncertainty_reasons.append("small_source_polygon")
    if maximum_roundtrip > tolerance * IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_MAXIMUM_ROUNDTRIP_THRESHOLD_2 + IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_MAXIMUM_ROUNDTRIP_THRESHOLD:
        uncertainty_reasons.append("roundtrip_near_tolerance")
    if background_fraction > IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_BACKGROUND_FRACTION_THRESHOLD:
        uncertainty_reasons.append("boundary_background_association")
    if edge_fraction > IMPLICIT_EVIDENCE_BUILD_IMPLICIT_LABEL_EVIDENCE_EDGE_FRACTION_THRESHOLD:
        uncertainty_reasons.append("boundary_mesh_edge_association")
    component_documents = [
        _component_document(component, image_shape=(label.image_height, label.image_width),
                            offset_xy=(x0, y0))
        for component in components
    ]
    return {
        "schema_version": "approach3_implicit_label_evidence_v3",
        "label": label_to_dict(label),
        "source_camera_id": camera.camera_id,
        "source_projection_domain": {
            "schema_version": PROJECTION_DOMAIN_SCHEMA,
            "maximum_normalized_radius": projection_domain(camera).maximum_normalized_radius,
            "sensor_boundary_radius": projection_domain(camera).sensor_boundary_radius,
            "injective_radius": projection_domain(camera).injective_radius,
            "policy": PROJECTION_DOMAIN_POLICY,
        },
        "source_roi_xyxy": list(roi_xyxy),
        "source_metrics": source_metrics,
        "evidence_components": component_documents,
        "geometry_association": source_geometry_summary(component_documents, mesh),
        "accepted_mask_rle": encode_binary_mask_roi(
            accepted_mask,
            image_shape=(label.image_height, label.image_width),
            offset_xy=(x0, y0),
        ),
        "accepted_face_ids": [int(value) for value in accepted_face_ids],
        "accepted_face_count": int(len(accepted_face_ids)),
        "surface_appearance_samples": samples,
        "world_bounds": bounds,
        "source_roundtrip_max_error_px": maximum_roundtrip,
        "boundary_association": {
            "boundary_pixel_count": boundary_count,
            "background_fraction": background_fraction,
            "mesh_edge_fraction": edge_fraction,
            "uncertain": bool(uncertainty_reasons),
            "reason_codes": uncertainty_reasons,
        },
        "boundary_supersample_required": bool(uncertainty_reasons),
        "legacy_fallback_required": maximum_roundtrip > tolerance + IMPLICIT_EVIDENCE_DEFAULT_LEGACY_FALLBACK_REQUIRED,
        "legacy_fragments": [],
        "status": "accepted" if len(accepted_face_ids) else "no_accepted_surface_evidence",
    }


def adopt_supersampled_face_associations(
    native: dict[str, Any],
    supersampled: dict[str, Any],
    *,
    scale: int,
    roi_xyxy: tuple[int, int, int, int],
    mesh: MeshCache,
    tolerance_px: float,
) -> dict[str, Any]:
    """Adopt face/component evidence from a small high-resolution boundary tile.

    The native mask stays as the audit/display raster.  Only the face association,
    compact samples and confidence decision are refined; target membership continues
    to use the original continuous polygon analytically.
    """

    old_faces = {int(value) for value in native["accepted_face_ids"]}
    new_faces = {int(value) for value in supersampled["accepted_face_ids"]}
    native["accepted_face_ids"] = sorted(new_faces)
    if "geometry_association" in supersampled:
        native["geometry_association"] = supersampled["geometry_association"]
    native["accepted_face_count"] = len(new_faces)
    native["status"] = (
        "accepted" if new_faces else "no_accepted_surface_evidence"
    )
    if new_faces:
        face_vertices = np.asarray(mesh.faces[np.asarray(sorted(new_faces))], dtype=np.int64)
        world_vertices = (
            np.asarray(mesh.positions[face_vertices], dtype=np.float64).reshape(-1, 3)
            + mesh.origin_world
        )
        native["world_bounds"] = [
            world_vertices.min(axis=0).tolist(),
            world_vertices.max(axis=0).tolist(),
        ]
    else:
        native["world_bounds"] = [[], []]

    x0, y0, _, _ = roi_xyxy
    converted_samples: list[dict[str, Any]] = []
    for sample in supersampled.get("surface_appearance_samples", []):
        converted = dict(sample)
        point = sample["source_pixel"]
        converted["source_pixel"] = [
            float(x0 + float(point[0]) / scale),
            float(y0 + float(point[1]) / scale),
        ]
        converted_samples.append(converted)
    if converted_samples:
        native["surface_appearance_samples"] = converted_samples

    refined_error = float(supersampled["source_roundtrip_max_error_px"]) / scale
    native["source_roundtrip_max_error_px"] = refined_error
    native["legacy_fallback_required"] = refined_error > tolerance_px + IMPLICIT_EVIDENCE_ADOPT_SUPERSAMPLED_FACE_ASSOCIATIONS_REFINED_ERROR_THRESHOLD
    native["boundary_supersample"] = {
        "status": "accepted" if new_faces else "no_accepted_surface_evidence",
        "scale": int(scale),
        "native_face_count": len(old_faces),
        "refined_face_count": len(new_faces),
        "added_face_ids": sorted(new_faces - old_faces),
        "removed_face_ids": sorted(old_faces - new_faces),
        "refined_roundtrip_max_error_px": refined_error,
        "refined_component_statuses": [
            component["status"] for component in supersampled["evidence_components"]
        ],
        "refined_accepted_mask_rle": supersampled["accepted_mask_rle"],
    }
    return native
