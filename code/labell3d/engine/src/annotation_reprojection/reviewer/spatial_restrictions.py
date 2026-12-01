from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from annotation_reprojection.rle import encode_binary_mask_roi
from annotation_reprojection.spatial_quality import evaluate_spatial_component
from annotation_reprojection.vectorization import vectorize_mask_p3


class SpatialRestrictionError(RuntimeError):
    pass


DEFAULT_DEPTH_BLUR_RESTRICTION_POLICY: dict[str, Any] = {
    "minimum_surface_area_m2": 0.10,
    "minimum_depth_cells": 8,
    "minimum_depth_span_ratio": 1.08,
    "far_depth_quantile": 0.65,
    "minimum_far_blurred_cells": 4,
    "maximum_removed_fraction": 0.25,
}


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def document_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def decode_mask_roi(document: dict[str, Any]) -> tuple[np.ndarray, int, int, tuple[int, int]]:
    try:
        image_height, image_width = map(int, document["size"])
        x, y, width, height = map(int, document["roi"])
        counts = [int(value) for value in document["counts"]]
        starts_with = int(document.get("starts_with", 0))
    except (KeyError, TypeError, ValueError) as exc:
        raise SpatialRestrictionError("invalid spatial-restriction mask RLE") from exc
    if (
        min(x, y, width, height) < 0
        or x + width > image_width
        or y + height > image_height
        or starts_with not in {0, 1}
        or any(value < 0 for value in counts)
        or sum(counts) != width * height
    ):
        raise SpatialRestrictionError("spatial-restriction mask RLE leaves its image")
    flat = np.zeros(width * height, dtype=np.bool_)
    cursor = 0
    value = starts_with
    for count in counts:
        if value:
            flat[cursor : cursor + count] = True
        cursor += count
        value = 1 - value
    return flat.reshape(height, width), x, y, (image_height, image_width)


def _component_count(mask: np.ndarray) -> int:
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        np.asarray(mask, dtype=np.uint8), connectivity=8
    )
    return sum(int(stats[index, cv2.CC_STAT_AREA]) > 0 for index in range(1, count))


def _hole_count(mask: np.ndarray) -> int:
    inverse = ~np.pad(np.asarray(mask, dtype=np.bool_), 1, constant_values=False)
    count, labels = cv2.connectedComponents(inverse.astype(np.uint8), connectivity=8)
    outer = int(labels[0, 0])
    return sum(index != outer for index in range(1, count))


def depth_blur_restriction_masks(
    *,
    physical_mask_rle: dict[str, Any],
    spatial_quality: dict[str, Any],
    geometry_metrics: dict[str, Any],
    policy: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
    """Derive a conservative far-and-blurry subset from cached P3 cells.

    This is also used when opening older V7 artifacts. It prevents the
    reviewer from inheriting their broader exposure/contrast proposals.
    """

    selected_policy = {
        **DEFAULT_DEPTH_BLUR_RESTRICTION_POLICY,
        **(policy or {}),
    }
    area = geometry_metrics.get("surface_area_m2")
    if area is None or float(area) < float(selected_policy["minimum_surface_area_m2"]):
        return None
    grid = spatial_quality.get("cell_grid", {})
    cells = [dict(item) for item in grid.get("cells", ())]
    depth_cells = [
        item for item in cells if item.get("median_depth_m") is not None
    ]
    if len(depth_cells) < int(selected_policy["minimum_depth_cells"]):
        return None
    depths = np.asarray(
        [float(item["median_depth_m"]) for item in depth_cells], dtype=np.float64
    )
    p10 = float(np.quantile(depths, 0.10))
    p90 = float(np.quantile(depths, 0.90))
    span_ratio = p90 / max(p10, 1e-9)
    if span_ratio < float(selected_policy["minimum_depth_span_ratio"]):
        return None
    far_depth = float(np.quantile(depths, float(selected_policy["far_depth_quantile"])))
    occupied = {
        (int(item["grid_x"]), int(item["grid_y"])) for item in cells
    }
    weak = {
        (int(item["grid_x"]), int(item["grid_y"]))
        for item in depth_cells
        if float(item["median_depth_m"]) >= far_depth
        and "local_sharpness_not_retained" in item.get("reason_codes", ())
    }
    if len(weak) < int(selected_policy["minimum_far_blurred_cells"]):
        return None
    grid_x0 = min((x for x, _ in occupied), default=0)
    grid_y0 = min((y for _, y in occupied), default=0)
    grid_x1 = max((x for x, _ in occupied), default=-1)
    grid_y1 = max((y for _, y in occupied), default=-1)
    weak_grid = np.zeros(
        (max(0, grid_y1-grid_y0+1), max(0, grid_x1-grid_x0+1)), np.uint8
    )
    for x, y in weak:
        weak_grid[y-grid_y0, x-grid_x0] = 1
    count, labels = (
        cv2.connectedComponents(weak_grid, connectivity=8)
        if weak_grid.size else (1, weak_grid)
    )
    qualifying: set[tuple[int, int]] = set()
    minimum_cells = int(selected_policy["minimum_far_blurred_cells"])
    for label in range(1, count):
        ys, xs = np.nonzero(labels == label)
        group = {
            (int(x+grid_x0), int(y+grid_y0))
            for x, y in zip(xs, ys, strict=True)
        }
        if len(group) < minimum_cells:
            continue
        if any(
            any(
                (x+dx, y+dy) not in occupied
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
            for x, y in group
        ):
            qualifying.update(group)
    if not qualifying:
        return None
    physical, x0, y0, image_shape = decode_mask_roi(physical_mask_rle)
    removed = np.zeros_like(physical)
    stride = int(grid.get("stride_px", 8))
    for grid_x, grid_y in qualifying:
        lx0, ly0 = grid_x*stride-x0, grid_y*stride-y0
        lx1, ly1 = lx0+stride, ly0+stride
        mx0, my0 = max(0, lx0), max(0, ly0)
        mx1, my1 = min(physical.shape[1], lx1), min(physical.shape[0], ly1)
        if mx1 > mx0 and my1 > my0:
            removed[my0:my1, mx0:mx1] |= physical[my0:my1, mx0:mx1]
    proposed = physical & ~removed
    removed_fraction = float(removed.sum()) / max(int(physical.sum()), 1)
    if (
        not removed.any()
        or not proposed.any()
        or removed_fraction > float(selected_policy["maximum_removed_fraction"])
        or _component_count(proposed) != _component_count(physical)
        or _hole_count(proposed) > _hole_count(physical)
    ):
        return None
    proposed_rle = encode_binary_mask_roi(
        proposed, image_shape=image_shape, offset_xy=(x0, y0)
    )
    removed_rle = encode_binary_mask_roi(
        removed, image_shape=image_shape, offset_xy=(x0, y0)
    )
    metrics = {
        "schema_version": "approach3_depth_blur_restriction_eligibility_v1",
        "surface_area_m2": round(float(area), 8),
        "depth_cell_count": len(depth_cells),
        "depth_p10_m": round(p10, 8),
        "depth_p90_m": round(p90, 8),
        "depth_span_ratio": round(span_ratio, 8),
        "far_depth_threshold_m": round(far_depth, 8),
        "far_blurred_cell_count": len(qualifying),
        "removed_fraction": round(removed_fraction, 8),
        "policy": selected_policy,
    }
    return proposed_rle, removed_rle, metrics


def normalized_contours(document: dict[str, Any]) -> tuple[tuple[tuple[float, float], ...], ...]:
    mask, x, y, (image_height, image_width) = decode_mask_roi(document)
    contours, _hierarchy = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    values: list[tuple[tuple[float, float], ...]] = []
    for contour in sorted(contours, key=lambda item: -abs(cv2.contourArea(item))):
        points = contour.reshape(-1, 2).astype(np.float64)
        if len(points) < 3:
            continue
        normalized = tuple(
            (
                round((x + float(px)) / image_width, 8),
                round((y + float(py)) / image_height, 8),
            )
            for px, py in points
        )
        shape = Polygon(normalized)
        if shape.is_valid and not shape.is_empty and shape.area > 0.0:
            values.append(normalized)
    return tuple(values)


def _smooth_components(
    document: dict[str, Any], settings: dict[str, Any]
) -> tuple[tuple[tuple[float, float], ...], ...]:
    mask, x, y, (image_height, image_width) = decode_mask_roi(document)
    vector_settings = settings.get("vectorization", {})
    try:
        vector = vectorize_mask_p3(
            mask,
            stride_px=int(settings.get("model_head", {}).get("stride_px", 8)),
            minimum_p3_iou=float(vector_settings.get("minimum_p3_iou", 0.97)),
            minimum_native_iou=float(vector_settings.get("minimum_native_iou", 0.95)),
            maximum_boundary_p95_px=float(
                vector_settings.get("maximum_boundary_p95_px", 8.0)
            ),
            maximum_vertices=int(vector_settings.get("maximum_vertices", 64)),
            quadrilateral_minimum_p3_iou=float(
                vector_settings.get("quadrilateral_minimum_p3_iou", 0.98)
            ),
            quadrilateral_minimum_native_precision=float(
                vector_settings.get("quadrilateral_minimum_native_precision", 0.90)
            ),
            quadrilateral_minimum_native_recall=float(
                vector_settings.get("quadrilateral_minimum_native_recall", 0.90)
            ),
            maximum_repair_hole_fraction=float(
                vector_settings.get("maximum_repair_hole_fraction", 0.02)
            ),
            maximum_remove_island_pixels=int(
                vector_settings.get("maximum_remove_island_pixels", 64)
            ),
            maximum_remove_island_fraction=float(
                vector_settings.get("maximum_remove_island_fraction", 0.01)
            ),
            p3_comparison_mode=str(
                vector_settings.get("p3_comparison_mode", "fractional_coverage")
            ),
        )
    except ValueError:
        return ()
    points = tuple(
        (
            round((x + float(px)) / image_width, 8),
            round((y + float(py)) / image_height, 8),
        )
        for px, py in vector.pixel_vertices
    )
    return (points,) if len(points) >= 3 else ()


def build_restriction_proposal(
    *,
    region_id: str,
    camera_id: str,
    component_id: int | None,
    observation_kind: str,
    physical_mask_rle: dict[str, Any],
    proposed_mask_rle: dict[str, Any],
    removed_area_rle: dict[str, Any],
    outcome: str,
    reason_codes: Iterable[str],
    removed_fraction: float,
    settings: dict[str, Any],
    physical_components: Iterable[Iterable[Iterable[float]]] | None = None,
) -> dict[str, Any] | None:
    physical, px, py, physical_shape = decode_mask_roi(physical_mask_rle)
    proposed, ax, ay, proposed_shape = decode_mask_roi(proposed_mask_rle)
    removed, rx, ry, removed_shape = decode_mask_roi(removed_area_rle)
    if (px, py, physical_shape, physical.shape) != (
        ax, ay, proposed_shape, proposed.shape
    ) or (px, py, physical_shape, physical.shape) != (
        rx, ry, removed_shape, removed.shape
    ):
        raise SpatialRestrictionError("spatial restriction masks use different ROIs")
    if (
        not proposed.any()
        or np.any(proposed & ~physical)
        or np.array_equal(proposed, physical)
        or not np.array_equal(removed, physical & ~proposed)
    ):
        return None
    contours = _smooth_components(proposed_mask_rle, settings)
    vectorization_status = "p3_vectorized"
    if not contours:
        contours = normalized_contours(proposed_mask_rle)
        vectorization_status = "exact_raster_contour"
    if not contours:
        return None
    physical_values = (
        tuple(tuple(tuple(map(float, point)) for point in contour) for contour in physical_components)
        if physical_components is not None
        else normalized_contours(physical_mask_rle)
    )
    seed = {
        "region_id": str(region_id),
        "camera_id": str(camera_id),
        "component_id": component_id,
        "observation_kind": str(observation_kind),
        "physical_mask_sha256": document_sha256(physical_mask_rle),
        "proposed_mask_sha256": document_sha256(proposed_mask_rle),
    }
    proposal_id = "a3sq_" + document_sha256(seed)[:32]
    return {
        "schema_version": "approach3_spatial_restriction_proposal_v1",
        "proposal_id": proposal_id,
        "region_id": str(region_id),
        "camera_id": str(camera_id),
        "component_id": component_id,
        "observation_kind": str(observation_kind),
        "outcome": str(outcome),
        "reason_codes": sorted(set(map(str, reason_codes))),
        "removed_fraction": round(float(removed_fraction), 8),
        "physical_mask_rle": physical_mask_rle,
        "proposed_mask_rle": proposed_mask_rle,
        "removed_area_rle": removed_area_rle,
        "physical_mask_sha256": seed["physical_mask_sha256"],
        "proposed_mask_sha256": seed["proposed_mask_sha256"],
        "physical_components": [
            [list(point) for point in contour] for contour in physical_values
        ],
        "proposed_components": [
            [list(point) for point in contour] for contour in contours
        ],
        "vectorization_status": vectorization_status,
        "source_projection_compatible": bool(
            observation_kind != "source_annotation"
            # Source paint currently accepts one continuous polygon.  The
            # exact raster contour is still safe when P3 simplification could
            # not meet its fidelity gate; it is a strict subset and is
            # validated as simple above.  Multiple disconnected GT pieces
            # stay proposal-only until the source painter gains multipart
            # input support.
            or len(contours) == 1
        ),
    }


def source_restriction_proposal(
    *,
    region_id: str,
    camera_id: str,
    normalized_polygon: np.ndarray,
    image_path: Path,
    image_size: tuple[int, int],
    source_reference: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any] | None:
    # Source annotations do not contain an independent target-depth field.
    # The narrowed policy therefore cannot make a defensible depth/blur
    # suggestion for them. Future source G-buffers can opt in by supplying
    # depth-supported cells through the common evaluator.
    if str(settings.get("spatial_quality", {}).get("focus_mode", "")) == "depth_supported_blur":
        return None
    width, height = map(int, image_size)
    vertices = np.asarray(normalized_polygon, dtype=np.float64) * (width, height)
    x0 = max(0, int(np.floor(vertices[:, 0].min())) - 1)
    y0 = max(0, int(np.floor(vertices[:, 1].min())) - 1)
    x1 = min(width, int(np.ceil(vertices[:, 0].max())) + 2)
    y1 = min(height, int(np.ceil(vertices[:, 1].max())) + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    physical = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    local = vertices - (x0, y0)
    cv2.fillPoly(physical, [np.rint(local).astype(np.int32)], 1)
    with Image.open(image_path) as opened:
        image_rgb = np.asarray(opened.convert("RGB")).copy()
    spatial_settings = dict(settings.get("spatial_quality", {}))
    if not spatial_settings or str(spatial_settings.get("mode", "off")) == "off":
        return None
    spatial_settings["mode"] = "audit"
    result, _annotation = evaluate_spatial_component(
        physical.astype(bool),
        image_rgb,
        offset_xy=(x0, y0),
        image_shape=(height, width),
        source_reference=source_reference,
        settings=spatial_settings,
        sample_groups={},
        source_observation=True,
    )
    if result.get("outcome") not in {"trimmed", "mixed_requires_review"}:
        return None
    physical_rle = encode_binary_mask_roi(
        physical.astype(bool), image_shape=(height, width), offset_xy=(x0, y0)
    )
    return build_restriction_proposal(
        region_id=region_id,
        camera_id=camera_id,
        component_id=None,
        observation_kind="source_annotation",
        physical_mask_rle=physical_rle,
        proposed_mask_rle=result["annotation_mask_rle"],
        removed_area_rle=result["removed_area_rle"],
        outcome=str(result["outcome"]),
        reason_codes=result.get("reason_codes", ()),
        removed_fraction=float(result.get("removed_fraction", 0.0)),
        settings=settings,
        physical_components=(np.asarray(normalized_polygon, dtype=float).tolist(),),
    )
