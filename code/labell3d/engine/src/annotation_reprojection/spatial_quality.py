from __future__ import annotations

import copy
import csv
import json
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image

from .camera import project_world_physical
from .checkpoints import CheckpointStore
from .config import LoadedConfiguration
from .hashing import atomic_write_bytes, atomic_write_json, canonical_json_sha256, sha256_file
from .inputs import load_cameras
from .learnability import (
    _local_mask,
    evaluate_target_learnability,
    load_learnability_configuration,
    target_mask_feature_metrics_rgb,
)
from .metrics import geometry_metrics
from .mesh_cache import MeshCache
from .progress import ProgressReporter, SingleRunLock
from .resource_governor import automatic_limits, detect_hardware
from .rle import encode_binary_mask_roi
from .robust_pipeline import _mesh_cache
from .scheduler import DeterministicProcessScheduler, ScheduledItem

# Sampling and execution defaults.
SPATIAL_QUALITY_PARAM_CELL_QUALITY_KSIZE = 3
SPATIAL_QUALITY_PARAM_RUN_INTEGER_LIMIT = 10


# Sampling and execution defaults.
SPATIAL_QUALITY_PARAM_CELL_QUALITY_SOURCE_SHARPNESS = 1e-09
SPATIAL_QUALITY_PARAM_CELL_QUALITY_SOURCE_CONTRAST = 1e-09
SPATIAL_QUALITY_PARAM_EVALUATE_SPATIAL_COMPONENT_FOCUS_MODE = 'legacy_multi_signal'
SPATIAL_QUALITY_PARAM_SPATIAL_REQUIRES_IMAGE_FOCUS_MODE = 'legacy_multi_signal'
SPATIAL_QUALITY_PARAM_EVALUATE_SPATIAL_COMPONENT_DEPTH_RATIO = 1e-09
SPATIAL_QUALITY_PARAM_CELL_QUALITY_DEPTH_RATIO = 1e-09
SPATIAL_QUALITY_PARAM_CELL_QUALITY_GRADIENT_RETENTION = 0.01


# Module parameters. Explicit configuration overrides take precedence.
SPATIAL_QUALITY_DEFAULT_STRIDE_PX = 8
SPATIAL_QUALITY_DEFAULT_SOURCE_OBSERVATION = False
SPATIAL_QUALITY_ROUND_ROUND_SETTING = 6
SPATIAL_QUALITY_RANK_CORRELATION_LEN_FIRST_THRESHOLD = 3
SPATIAL_QUALITY_RANK_CORRELATION_FLOAT_NP_STD_FIRST_RANK_THRESHOLD = 1e-12
SPATIAL_QUALITY_RANK_CORRELATION_FLOAT_NP_STD_SECOND_RANK_THRESHOLD = 1e-12
SPATIAL_QUALITY_CORRELATION_LEN_FIRST_THRESHOLD = 3
SPATIAL_QUALITY_CORRELATION_FLOAT_NP_STD_FIRST_THRESHOLD = 1e-06
SPATIAL_QUALITY_CORRELATION_FLOAT_NP_STD_SECOND_THRESHOLD = 1e-06
SPATIAL_QUALITY_SAMPLE_GROUPS_NP_MAX_NP_ABS_PIXELS_AXIS_1_THRESHOLD = 1000000000000.0
SPATIAL_QUALITY_DEFAULT_CONNECTIVITY = 8
SPATIAL_QUALITY_DEFAULT_LOCAL_CHROMATIC_CONTRAST_MAGNITUDE = 0.0
SPATIAL_QUALITY_DEFAULT_WHERE = 1e-12
SPATIAL_QUALITY_DEFAULT_SHARPNESS = 0.0
SPATIAL_QUALITY_DEFAULT_DAMAGE_SPECIFIC_CONTRAST = 0.0
SPATIAL_QUALITY_CELL_QUALITY_NEAR_DEPTH_SETTING = 0.2
SPATIAL_QUALITY_DEFAULT_MINIMUM_SURFACE_AREA_M2 = 0.1
SPATIAL_QUALITY_DEFAULT_MINIMUM_DEPTH_SPAN_RATIO = 1.08
SPATIAL_QUALITY_DEFAULT_LOCAL_DEPTH_GSD_SUPPORTS_QUALITY_LOSS = 0
SPATIAL_QUALITY_DEFAULT_LOCAL_SHARPNESS_NOT_RETAINED = 0
SPATIAL_QUALITY_DEFAULT_LOCAL_EXPOSURE_FAILURE = 0
SPATIAL_QUALITY_DEFAULT_MAXIMUM_DEFAULT_SUGGESTIONS = 3
SPATIAL_QUALITY_DEFAULT_TRANSVERSE_WIDTH_P20_PX = 0.0
SPATIAL_QUALITY_DEFAULT_SOURCE_MASK_PIXELS = 0.0
SPATIAL_QUALITY_DEFAULT_IMAGE_DECODED = False
SPATIAL_QUALITY_CELL_QUALITY_INSIDE_LUMA_THRESHOLD = 0.96
SPATIAL_QUALITY_CELL_QUALITY_INSIDE_LUMA_THRESHOLD_2 = 0.04
SPATIAL_QUALITY_CELL_QUALITY_SOURCE_CHROMATIC_THRESHOLD = 0.01
SPATIAL_QUALITY_DEFAULT_MINIMUM_DEPTH_CELLS = 8
SPATIAL_QUALITY_EVALUATE_SPATIAL_COMPONENT_DEPTH_RATIO_SETTING = 0.9
SPATIAL_QUALITY_DEFAULT_INCIDENCE_P10 = 0.1
SPATIAL_QUALITY_CELL_QUALITY_ANNULUS_SETTING = 2
SPATIAL_QUALITY_DEFAULT_CHROMATIC_RETENTION = 0.01
SPATIAL_QUALITY_EVALUATE_SPATIAL_COMPONENT_DEPTH_RATIO_SETTING_2 = 0.1
SPATIAL_QUALITY_DEFAULT_FAR_DEPTH_QUANTILE = 0.65
SPATIAL_QUALITY_DEFAULT_MAX_WORKERS = 2
SPATIAL_QUALITY_RUN_LEN_PENDING_WRITES_THRESHOLD = 2
SPATIAL_QUALITY_DEFAULT_DEPTH_P10_M = 0.1
SPATIAL_QUALITY_DEFAULT_DEPTH_P90_M = 0.9
SPATIAL_QUALITY_DEFAULT_PHYSICAL_PIXELS = 0
SPATIAL_QUALITY_DEFAULT_REMOVED_FRACTION = 0.0
SPATIAL_QUALITY_DEFAULT_SCORE = 0.0



class SpatialQualityError(RuntimeError):
    pass


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SpatialQualityError(f"required spatial-quality input is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _payload(path: Path) -> dict[str, Any]:
    value = _read(path)
    if "payload" not in value:
        raise SpatialQualityError(f"atomic checkpoint has no payload: {path}")
    return value["payload"]


def _round(value: float | int | None) -> float | None:
    if value is None or not np.isfinite(float(value)):
        return None
    return round(float(value), SPATIAL_QUALITY_ROUND_ROUND_SETTING)


def _rank_correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < SPATIAL_QUALITY_RANK_CORRELATION_LEN_FIRST_THRESHOLD or len(second) != len(first):
        return None
    first_rank = np.argsort(np.argsort(first, kind="stable"), kind="stable").astype(np.float64)
    second_rank = np.argsort(np.argsort(second, kind="stable"), kind="stable").astype(np.float64)
    if float(np.std(first_rank)) < SPATIAL_QUALITY_RANK_CORRELATION_FLOAT_NP_STD_FIRST_RANK_THRESHOLD or float(np.std(second_rank)) < SPATIAL_QUALITY_RANK_CORRELATION_FLOAT_NP_STD_SECOND_RANK_THRESHOLD:
        return None
    return float(np.corrcoef(first_rank, second_rank)[0, 1])


def _correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < SPATIAL_QUALITY_CORRELATION_LEN_FIRST_THRESHOLD or len(second) != len(first):
        return None
    if float(np.std(first)) < SPATIAL_QUALITY_CORRELATION_FLOAT_NP_STD_FIRST_THRESHOLD or float(np.std(second)) < SPATIAL_QUALITY_CORRELATION_FLOAT_NP_STD_SECOND_THRESHOLD:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def build_surface_cell_grid(
    mask: np.ndarray,
    *,
    depth_m: np.ndarray,
    incidence: np.ndarray,
    primitive_ids: np.ndarray,
    offset_xy: tuple[int, int],
    stride_px: int = SPATIAL_QUALITY_DEFAULT_STRIDE_PX,
) -> dict[str, Any]:
    """Compact reductions from target buffers already resident during rendering."""
    values = np.asarray(mask, dtype=np.bool_)
    ys, xs = np.nonzero(values)
    depth = np.asarray(depth_m, dtype=np.float64).reshape(-1)
    angles = np.asarray(incidence, dtype=np.float64).reshape(-1)
    faces = np.asarray(primitive_ids, dtype=np.int64).reshape(-1)
    if not (len(xs) == len(depth) == len(angles) == len(faces)):
        raise ValueError("surface-cell inputs must follow mask nonzero order")
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (x, y) in enumerate(zip(xs, ys, strict=True)):
        groups[
            ((int(x) + int(offset_xy[0])) // stride_px, (int(y) + int(offset_xy[1])) // stride_px)
        ].append(index)
    cells = []
    for (grid_x, grid_y), indices in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        selected = np.asarray(indices, dtype=np.int64)
        cells.append(
            {
                "grid_x": grid_x,
                "grid_y": grid_y,
                "pixel_count": len(indices),
                "median_depth_m": _round(float(np.median(depth[selected]))),
                "incidence_p10": _round(float(np.quantile(angles[selected], SPATIAL_QUALITY_DEFAULT_INCIDENCE_P10))),
                "incidence_median": _round(float(np.median(angles[selected]))),
                "face_count": int(len(np.unique(faces[selected]))),
            }
        )
    return {
        "schema_version": "approach3_surface_cell_grid_v1",
        "stride_px": int(stride_px),
        "origin": "global_image_grid",
        "cells": cells,
    }


def _sample_groups(
    reference: dict[str, Any],
    *,
    camera: Any,
    mesh: Any,
    mask: np.ndarray,
    offset_xy: tuple[int, int],
    stride: int,
) -> dict[tuple[int, int], dict[str, list[float]]]:
    samples = list(reference.get("surface_appearance_samples", []))
    if not samples:
        return {}
    face_ids = np.asarray([int(item["face_id"]) for item in samples], dtype=np.int64)
    valid_faces = (face_ids >= 0) & (face_ids < len(mesh.faces))
    if not np.any(valid_faces):
        return {}
    samples = [item for item, valid in zip(samples, valid_faces, strict=True) if valid]
    face_ids = face_ids[valid_faces]
    barycentric = np.asarray([item["barycentric"] for item in samples], dtype=np.float64)
    triangles_local = np.asarray(mesh.positions[mesh.faces[face_ids]], dtype=np.float64)
    world_points = np.einsum("ni,nij->nj", barycentric, triangles_local) + mesh.origin_world
    pixels, camera_depth = project_world_physical(world_points, camera)
    finite_pixels = np.isfinite(pixels).all(axis=1) & (np.max(np.abs(pixels), axis=1) < SPATIAL_QUALITY_SAMPLE_GROUPS_NP_MAX_NP_ABS_PIXELS_AXIS_1_THRESHOLD)
    rounded = np.zeros((len(pixels), 2), dtype=np.int64)
    rounded[finite_pixels] = np.rint(pixels[finite_pixels]).astype(np.int64)
    local_x = rounded[:, 0] - int(offset_xy[0])
    local_y = rounded[:, 1] - int(offset_xy[1])
    inside = (
        finite_pixels
        & (camera_depth > 0.0)
        & (local_x >= 0)
        & (local_x < mask.shape[1])
        & (local_y >= 0)
        & (local_y < mask.shape[0])
    )
    selected = np.flatnonzero(inside)
    if len(selected):
        selected = selected[mask[local_y[selected], local_x[selected]]]
    if not len(selected):
        return {}
    vertices = np.asarray(mesh.positions[mesh.faces[face_ids[selected]]], dtype=np.float64)
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > SPATIAL_QUALITY_DEFAULT_WHERE)
    directions = camera.center_world - world_points[selected]
    direction_lengths = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = np.divide(
        directions,
        direction_lengths,
        out=np.zeros_like(directions),
        where=direction_lengths > SPATIAL_QUALITY_DEFAULT_WHERE,
    )
    incidences = np.abs(np.einsum("ij,ij->i", normals, directions))
    output: dict[tuple[int, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for local_index, sample_index in enumerate(selected):
        x, y = (int(value) for value in rounded[sample_index])
        group = output[(x // stride, y // stride)]
        group["x"].append(float(x))
        group["y"].append(float(y))
        group["source_luminance"].append(float(samples[sample_index]["source_luminance"]))
        group["source_gradient"].append(float(samples[sample_index]["source_gradient"]))
        group["depth"].append(float(camera_depth[sample_index]))
        group["incidence"].append(float(incidences[local_index]))
    return output


def _hole_count(mask: np.ndarray) -> int:
    inverse = ~np.pad(np.asarray(mask, dtype=np.bool_), 1, constant_values=False)
    count, labels = cv2.connectedComponents(inverse.astype(np.uint8), connectivity=SPATIAL_QUALITY_DEFAULT_CONNECTIVITY)
    outer = int(labels[0, 0])
    return sum(index != outer for index in range(1, count))


def _connected_count(mask: np.ndarray) -> int:
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        np.asarray(mask, dtype=np.uint8), connectivity=SPATIAL_QUALITY_DEFAULT_CONNECTIVITY
    )
    return sum(int(stats[index, cv2.CC_STAT_AREA]) > 0 for index in range(1, count))


def _cell_quality(
    mask: np.ndarray,
    image_rgb: np.ndarray,
    *,
    offset_xy: tuple[int, int],
    reference: dict[str, Any],
    sample_groups: dict[tuple[int, int], dict[str, list[float]]],
    settings: dict[str, Any],
    source_observation: bool = SPATIAL_QUALITY_DEFAULT_SOURCE_OBSERVATION,
) -> list[dict[str, Any]]:
    stride = int(settings["stride_px"])
    window = int(settings["window_px"])
    x0, y0 = (int(value) for value in offset_xy)
    height, width = mask.shape
    padding = window
    crop_x0 = max(0, x0 - padding)
    crop_y0 = max(0, y0 - padding)
    crop_x1 = min(image_rgb.shape[1], x0 + width + padding)
    crop_y1 = min(image_rgb.shape[0], y0 + height + padding)
    crop = image_rgb[crop_y0:crop_y1, crop_x0:crop_x1, :3].astype(np.float32) / 255.0
    crop_mask = np.zeros(crop.shape[:2], dtype=np.bool_)
    crop_mask[y0 - crop_y0 : y0 - crop_y0 + height, x0 - crop_x0 : x0 - crop_x0 + width] = mask
    luminance = 0.2126 * crop[..., 0] + 0.7152 * crop[..., 1] + 0.0722 * crop[..., 2]
    gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=SPATIAL_QUALITY_PARAM_CELL_QUALITY_KSIZE)
    gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=SPATIAL_QUALITY_PARAM_CELL_QUALITY_KSIZE)
    gradient = np.hypot(gx, gy)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    annulus = (
        cv2.dilate(crop_mask.astype(np.uint8), np.ones((SPATIAL_QUALITY_CELL_QUALITY_ANNULUS_SETTING * stride + 1,) * SPATIAL_QUALITY_CELL_QUALITY_ANNULUS_SETTING, np.uint8))
        .astype(bool)
        & ~crop_mask
    )
    source_sharpness = max(float(reference.get("sharpness", SPATIAL_QUALITY_DEFAULT_SHARPNESS)), SPATIAL_QUALITY_PARAM_CELL_QUALITY_SOURCE_SHARPNESS)
    source_contrast = max(float(reference.get("damage_specific_contrast", SPATIAL_QUALITY_DEFAULT_DAMAGE_SPECIFIC_CONTRAST)), SPATIAL_QUALITY_PARAM_CELL_QUALITY_SOURCE_CONTRAST)
    source_chromatic = float(reference.get("local_chromatic_contrast_magnitude", SPATIAL_QUALITY_DEFAULT_LOCAL_CHROMATIC_CONTRAST_MAGNITUDE))
    occupied_floor = float(settings["minimum_cell_mask_occupancy"])
    grid_x0 = x0 // stride
    grid_y0 = y0 // stride
    grid_x1 = (x0 + width - 1) // stride
    grid_y1 = (y0 + height - 1) // stride
    raw: list[dict[str, Any]] = []
    all_depths = [value for group in sample_groups.values() for value in group.get("depth", [])]
    near_depth = float(np.quantile(all_depths, SPATIAL_QUALITY_CELL_QUALITY_NEAR_DEPTH_SETTING)) if all_depths else None
    for grid_y in range(grid_y0, grid_y1 + 1):
        for grid_x in range(grid_x0, grid_x1 + 1):
            core_global_x0, core_global_y0 = grid_x * stride, grid_y * stride
            core_global_x1, core_global_y1 = core_global_x0 + stride, core_global_y0 + stride
            local_x0, local_y0 = core_global_x0 - x0, core_global_y0 - y0
            local_x1, local_y1 = local_x0 + stride, local_y0 + stride
            mx0, my0 = max(0, local_x0), max(0, local_y0)
            mx1, my1 = min(width, local_x1), min(height, local_y1)
            if mx1 <= mx0 or my1 <= my0:
                continue
            occupancy = float(mask[my0:my1, mx0:mx1].sum()) / float(stride * stride)
            if occupancy < occupied_floor:
                continue
            half_extra = (window - stride) // 2
            wx0 = max(0, core_global_x0 - half_extra - crop_x0)
            wy0 = max(0, core_global_y0 - half_extra - crop_y0)
            wx1 = min(crop.shape[1], core_global_x1 + half_extra - crop_x0)
            wy1 = min(crop.shape[0], core_global_y1 + half_extra - crop_y0)
            inside = crop_mask[wy0:wy1, wx0:wx1]
            ring = annulus[wy0:wy1, wx0:wx1]
            if not inside.any():
                continue
            inside_luma = luminance[wy0:wy1, wx0:wx1][inside]
            ring_luma = luminance[wy0:wy1, wx0:wx1][ring]
            reference_luma = (
                float(np.median(ring_luma))
                if len(ring_luma)
                else float(np.median(luminance[annulus])) if annulus.any() else float(np.median(inside_luma))
            )
            contrast = abs(float(np.median(inside_luma)) - reference_luma)
            sharpness = float(np.median(gradient[wy0:wy1, wx0:wx1][inside]))
            inside_lab = np.median(lab[wy0:wy1, wx0:wx1][inside], axis=0)
            if ring.any():
                ring_lab = np.median(lab[wy0:wy1, wx0:wx1][ring], axis=0)
                chromatic = float(np.linalg.norm((inside_lab[1:] - ring_lab[1:]) / 128.0))
            else:
                chromatic = 0.0
            highlight = float(np.mean(inside_luma >= SPATIAL_QUALITY_CELL_QUALITY_INSIDE_LUMA_THRESHOLD))
            dark = float(np.mean(inside_luma <= SPATIAL_QUALITY_CELL_QUALITY_INSIDE_LUMA_THRESHOLD_2))
            sample = sample_groups.get((grid_x, grid_y), {})
            sx = np.asarray(sample.get("x", []), dtype=np.int64) - crop_x0
            sy = np.asarray(sample.get("y", []), dtype=np.int64) - crop_y0
            valid = (
                (sx >= 0) & (sx < crop.shape[1]) & (sy >= 0) & (sy < crop.shape[0])
            )
            source_luma = np.asarray(sample.get("source_luminance", []), dtype=np.float64)[valid]
            source_gradient = np.asarray(sample.get("source_gradient", []), dtype=np.float64)[valid]
            target_luma = luminance[sy[valid], sx[valid]].astype(np.float64) if np.any(valid) else np.empty(0)
            target_gradient = gradient[sy[valid], sx[valid]].astype(np.float64) if np.any(valid) else np.empty(0)
            sample_count = int(len(target_luma))
            correlation = _correlation(source_luma, target_luma)
            rank = _rank_correlation(source_luma, target_luma)
            gradient_retention = (
                float(np.median(target_gradient / np.maximum(source_gradient, SPATIAL_QUALITY_PARAM_CELL_QUALITY_GRADIENT_RETENTION)))
                if sample_count else None
            )
            depths = np.asarray(sample.get("depth", []), dtype=np.float64)[valid]
            incidences = np.asarray(sample.get("incidence", []), dtype=np.float64)[valid]
            median_depth = float(np.median(depths)) if len(depths) else None
            depth_ratio = (
                median_depth / max(near_depth, SPATIAL_QUALITY_PARAM_CELL_QUALITY_DEPTH_RATIO)
                if median_depth is not None and near_depth is not None else None
            )
            correlation_available = sample_count >= int(settings["minimum_surface_samples"])
            correlation_failure = bool(
                correlation_available
                and (
                    (correlation is not None and correlation < float(settings["minimum_luminance_correlation"]))
                    or (rank is not None and rank < float(settings["minimum_rank_agreement"]))
                    or (
                        gradient_retention is not None
                        and gradient_retention < float(settings["minimum_gradient_retention"])
                    )
                )
            )
            blur_failure = sharpness / source_sharpness < float(settings["minimum_sharpness_retention"])
            contrast_failure = contrast / source_contrast < float(settings["minimum_contrast_retention"])
            chromatic_failure = bool(
                source_chromatic >= SPATIAL_QUALITY_CELL_QUALITY_SOURCE_CHROMATIC_THRESHOLD
                and chromatic / source_chromatic
                < float(settings["minimum_chromatic_contrast_retention"])
            )
            exposure_failure = bool(
                highlight > float(settings["maximum_highlight_fraction"])
                or dark > float(settings["maximum_dark_fraction"])
            )
            distant_support = bool(
                depth_ratio is not None
                and sample_count >= int(settings["minimum_surface_samples"])
                and depth_ratio >= float(settings["minimum_depth_ratio_for_support"])
            )
            failures = [blur_failure, contrast_failure, chromatic_failure, correlation_failure]
            minimum_failures = 2 if bool(settings["require_multiple_failure_signals"]) else 1
            # A human source annotation has no independent target-camera
            # correspondence or relative depth signal.  It may still receive
            # a *proposal* when two independent local appearance signals fail
            # against its own robust whole-label baseline.  Such a proposal is
            # never silently applied; the reviewer must accept it explicitly.
            weak = exposure_failure or (
                sum(bool(value) for value in failures) >= minimum_failures
                and (
                    source_observation
                    or correlation_failure
                    or distant_support
                )
            )
            strong = bool(
                not exposure_failure
                and not blur_failure
                and not contrast_failure
                and (not correlation_available or not correlation_failure)
            )
            reason_codes = []
            if exposure_failure:
                reason_codes.append("local_exposure_failure")
            if blur_failure:
                reason_codes.append("local_sharpness_not_retained")
            if contrast_failure:
                reason_codes.append("local_damage_contrast_not_retained")
            if chromatic_failure:
                reason_codes.append("local_chromatic_evidence_not_retained")
            if correlation_failure:
                reason_codes.append("local_source_target_correspondence_failed")
            if distant_support:
                reason_codes.append("local_depth_gsd_supports_quality_loss")
            raw.append(
                {
                    "grid_x": grid_x,
                    "grid_y": grid_y,
                    "occupancy": _round(occupancy),
                    "sharpness": _round(sharpness),
                    "sharpness_retention": _round(sharpness / source_sharpness),
                    "damage_contrast": _round(contrast),
                    "contrast_retention": _round(contrast / source_contrast),
                    "chromatic_contrast": _round(chromatic),
                    "chromatic_retention": (
                        _round(chromatic / source_chromatic) if source_chromatic >= SPATIAL_QUALITY_DEFAULT_CHROMATIC_RETENTION else None
                    ),
                    "highlight_fraction": _round(highlight),
                    "dark_fraction": _round(dark),
                    "sample_count": sample_count,
                    "luminance_correlation": _round(correlation),
                    "rank_agreement": _round(rank),
                    "gradient_retention": _round(gradient_retention),
                    "median_depth_m": _round(median_depth),
                    "near_depth_ratio": _round(depth_ratio),
                    "incidence_median": _round(float(np.median(incidences)) if len(incidences) else None),
                    "state": "weak" if weak else "strong" if strong else "uncertain",
                    "reason_codes": reason_codes,
                    "source_observation": bool(source_observation),
                }
            )
    return raw


def _spatial_size_summary(
    mask: np.ndarray, *, offset_xy: tuple[int, int], settings: dict[str, Any]
) -> dict[str, Any]:
    """Calculate the exact grid applicability without decoding image pixels."""

    stride = int(settings["stride_px"])
    occupied_floor = float(settings["minimum_cell_mask_occupancy"])
    x0, y0 = (int(value) for value in offset_xy)
    height, width = mask.shape
    occupied: set[tuple[int, int]] = set()
    for grid_y in range(y0 // stride, (y0 + height - 1) // stride + 1):
        for grid_x in range(x0 // stride, (x0 + width - 1) // stride + 1):
            local_x0, local_y0 = grid_x * stride - x0, grid_y * stride - y0
            mx0, my0 = max(0, local_x0), max(0, local_y0)
            mx1, my1 = min(width, local_x0 + stride), min(height, local_y0 + stride)
            if mx1 <= mx0 or my1 <= my0:
                continue
            occupancy = float(mask[my0:my1, mx0:mx1].sum()) / float(stride * stride)
            if occupancy >= occupied_floor:
                occupied.add((grid_x, grid_y))
    span = max(
        (max(x for x, _ in occupied) - min(x for x, _ in occupied) + 1)
        if occupied else 0,
        (max(y for _, y in occupied) - min(y for _, y in occupied) + 1)
        if occupied else 0,
    )
    size_applicable = bool(
        len(occupied) >= int(settings["minimum_component_cells"])
        or (
            len(occupied) >= int(settings["alternative_minimum_component_cells"])
            and span >= int(settings["minimum_longitudinal_span_cells"])
        )
    )
    return {
        "occupied": occupied,
        "occupied_cell_count": len(occupied),
        "longitudinal_span_cells": span,
        "size_applicable": size_applicable,
    }


def _spatial_requires_image(
    physical_mask: np.ndarray,
    *,
    offset_xy: tuple[int, int],
    settings: dict[str, Any],
    surface_area_m2: float | None,
) -> bool:
    if str(settings["mode"]) == "off":
        return False
    summary = _spatial_size_summary(
        physical_mask, offset_xy=offset_xy, settings=settings
    )
    if not summary["size_applicable"]:
        return False
    if str(settings.get("focus_mode", SPATIAL_QUALITY_PARAM_SPATIAL_REQUIRES_IMAGE_FOCUS_MODE)) == "depth_supported_blur":
        return bool(
            surface_area_m2 is not None
            and float(surface_area_m2)
            >= float(settings.get("minimum_surface_area_m2", SPATIAL_QUALITY_DEFAULT_MINIMUM_SURFACE_AREA_M2))
        )
    return True


def evaluate_spatial_component(
    physical_mask: np.ndarray,
    image_rgb: np.ndarray,
    *,
    offset_xy: tuple[int, int],
    image_shape: tuple[int, int],
    source_reference: dict[str, Any],
    settings: dict[str, Any],
    sample_groups: dict[tuple[int, int], dict[str, list[float]]] | None = None,
    source_observation: bool = SPATIAL_QUALITY_DEFAULT_SOURCE_OBSERVATION,
    surface_area_m2: float | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    mode = str(settings["mode"])
    physical = np.asarray(physical_mask, dtype=np.bool_)
    physical_pixels = int(physical.sum())
    physical_rle = encode_binary_mask_roi(physical, image_shape=image_shape, offset_xy=offset_xy)
    if mode == "off":
        return (
            {
                "schema_version": "approach3_spatial_quality_v1",
                "mode": "off",
                "evaluated": False,
                "outcome": "disabled",
                "reason_codes": ["spatial_quality_disabled"],
                "physical_pixels": physical_pixels,
                "annotation_pixels": physical_pixels,
                "removed_fraction": 0.0,
            },
            physical.copy(),
        )
    size_summary = _spatial_size_summary(
        physical, offset_xy=offset_xy, settings=settings
    )
    focus_mode = str(settings.get("focus_mode", SPATIAL_QUALITY_PARAM_EVALUATE_SPATIAL_COMPONENT_FOCUS_MODE))
    area_applicable = bool(
        focus_mode != "depth_supported_blur"
        or (
            surface_area_m2 is not None
            and float(surface_area_m2)
            >= float(settings.get("minimum_surface_area_m2", SPATIAL_QUALITY_DEFAULT_MINIMUM_SURFACE_AREA_M2))
        )
    )
    if not size_summary["size_applicable"] or not area_applicable:
        reason = (
            "spatial_quality_not_large_depth_blur_case"
            if focus_mode == "depth_supported_blur"
            else "spatial_quality_uniform_pass"
        )
        return (
            {
                "schema_version": "approach3_spatial_quality_v1",
                "mode": mode,
                "evaluated": False,
                "applicable": False,
                "metric_origin": "not_evaluated_not_applicable",
                "outcome": (
                    "not_applicable_depth_blur_focus"
                    if focus_mode == "depth_supported_blur"
                    else "not_applicable_small_component"
                ),
                "reason_codes": [reason],
                "physical_pixels": physical_pixels,
                "annotation_pixels": physical_pixels,
                "removed_fraction": 0.0,
                "observation_kind": (
                    "source_annotation" if source_observation else "projected_observation"
                ),
                "occupied_cell_count": size_summary["occupied_cell_count"],
                "longitudinal_span_cells": size_summary["longitudinal_span_cells"],
                "cell_grid": {
                    "stride_px": int(settings["stride_px"]),
                    "window_px": int(settings["window_px"]),
                    "origin": "global_image_grid",
                    "metric_origin": "not_evaluated_not_applicable",
                    "cells": [],
                },
                "physical_mask_rle": physical_rle,
                "annotation_mask_rle": physical_rle,
                "depth_blur_focus": {
                    "mode": focus_mode,
                    "surface_area_m2": _round(surface_area_m2),
                    "minimum_surface_area_m2": float(
                        settings.get("minimum_surface_area_m2", SPATIAL_QUALITY_DEFAULT_MINIMUM_SURFACE_AREA_M2)
                    ) if focus_mode == "depth_supported_blur" else None,
                    "large_enough": area_applicable,
                    "metric_origin": "not_evaluated_not_applicable",
                },
            },
            physical.copy(),
        )
    cells = _cell_quality(
        physical,
        image_rgb,
        offset_xy=offset_xy,
        reference=source_reference,
        sample_groups=sample_groups or {},
        settings=settings,
        source_observation=source_observation,
    )
    depth_focus: dict[str, Any] = {"mode": focus_mode}
    if focus_mode == "depth_supported_blur":
        usable_depths = np.asarray(
            [
                float(item["median_depth_m"])
                for item in cells
                if item.get("median_depth_m") is not None
            ],
            dtype=np.float64,
        )
        minimum_area = float(settings.get("minimum_surface_area_m2", SPATIAL_QUALITY_DEFAULT_MINIMUM_SURFACE_AREA_M2))
        minimum_span = float(settings.get("minimum_depth_span_ratio", SPATIAL_QUALITY_DEFAULT_MINIMUM_DEPTH_SPAN_RATIO))
        depth_ratio = (
            float(np.quantile(usable_depths, SPATIAL_QUALITY_EVALUATE_SPATIAL_COMPONENT_DEPTH_RATIO_SETTING))
            / max(float(np.quantile(usable_depths, SPATIAL_QUALITY_EVALUATE_SPATIAL_COMPONENT_DEPTH_RATIO_SETTING_2)), SPATIAL_QUALITY_PARAM_EVALUATE_SPATIAL_COMPONENT_DEPTH_RATIO)
            if len(usable_depths) >= int(settings.get("minimum_depth_cells", SPATIAL_QUALITY_DEFAULT_MINIMUM_DEPTH_CELLS))
            else None
        )
        far_depth = (
            float(np.quantile(usable_depths, float(settings.get("far_depth_quantile", SPATIAL_QUALITY_DEFAULT_FAR_DEPTH_QUANTILE))))
            if len(usable_depths) else None
        )
        large_enough = surface_area_m2 is not None and float(surface_area_m2) >= minimum_area
        depth_supported = depth_ratio is not None and depth_ratio >= minimum_span
        # This optional stage is deliberately narrow: only a farther, locally
        # blurred portion of a physically large damage may become weak. Pure
        # exposure/contrast changes remain the aggregate filter's concern.
        for item in cells:
            is_far = bool(
                depth_supported
                and far_depth is not None
                and item.get("median_depth_m") is not None
                and float(item["median_depth_m"]) >= far_depth
            )
            is_blurred = "local_sharpness_not_retained" in item.get("reason_codes", ())
            item["state"] = "weak" if is_far and is_blurred else "strong"
            item["depth_blur_focus_eligible"] = bool(is_far and is_blurred)
        depth_focus.update(
            {
                "surface_area_m2": _round(surface_area_m2),
                "minimum_surface_area_m2": minimum_area,
                "large_enough": bool(large_enough),
                "depth_cell_count": int(len(usable_depths)),
                "depth_p10_m": _round(float(np.quantile(usable_depths, SPATIAL_QUALITY_DEFAULT_DEPTH_P10_M)))
                if len(usable_depths) else None,
                "depth_p90_m": _round(float(np.quantile(usable_depths, SPATIAL_QUALITY_DEFAULT_DEPTH_P90_M)))
                if len(usable_depths) else None,
                "depth_span_ratio": _round(depth_ratio),
                "minimum_depth_span_ratio": minimum_span,
                "far_depth_threshold_m": _round(far_depth),
                "depth_supported": bool(depth_supported),
            }
        )
    occupied = {(int(item["grid_x"]), int(item["grid_y"])) for item in cells}
    span = max(
        (max(x for x, _ in occupied) - min(x for x, _ in occupied) + 1) if occupied else 0,
        (max(y for _, y in occupied) - min(y for _, y in occupied) + 1) if occupied else 0,
    )
    size_applicable = bool(
        len(occupied) >= int(settings["minimum_component_cells"])
        or (
            len(occupied) >= int(settings["alternative_minimum_component_cells"])
            and span >= int(settings["minimum_longitudinal_span_cells"])
        )
    )
    applicable = size_applicable
    if focus_mode == "depth_supported_blur":
        applicable = bool(
            size_applicable
            and depth_focus.get("large_enough")
            and depth_focus.get("depth_supported")
        )
    base = {
        "schema_version": "approach3_spatial_quality_v1",
        "mode": mode,
        "evaluated": True,
        "applicable": applicable,
        "physical_pixels": physical_pixels,
        "observation_kind": (
            "source_annotation" if source_observation else "projected_observation"
        ),
        "occupied_cell_count": len(occupied),
        "longitudinal_span_cells": span,
        "cell_grid": {
            "stride_px": int(settings["stride_px"]),
            "window_px": int(settings["window_px"]),
            "origin": "global_image_grid",
            "cells": cells,
        },
        "physical_mask_rle": physical_rle,
        "depth_blur_focus": depth_focus,
    }
    if not applicable:
        reason = (
            "spatial_quality_not_large_depth_blur_case"
            if focus_mode == "depth_supported_blur"
            else "spatial_quality_uniform_pass"
        )
        base.update(
            {
                "outcome": (
                    "not_applicable_depth_blur_focus"
                    if focus_mode == "depth_supported_blur"
                    else "not_applicable_small_component"
                ),
                "reason_codes": [reason],
                "annotation_pixels": physical_pixels,
                "removed_fraction": 0.0,
                "annotation_mask_rle": physical_rle,
            }
        )
        return base, physical.copy()
    weak = {(int(item["grid_x"]), int(item["grid_y"])) for item in cells if item["state"] == "weak"}
    strong = {(int(item["grid_x"]), int(item["grid_y"])) for item in cells if item["state"] == "strong"}
    if weak == occupied and len(weak) >= int(settings["minimum_weak_cells"]):
        base.update(
            {
                "outcome": "reject_no_learnable_core",
                "reason_codes": ["spatial_quality_no_learnable_core"],
                "annotation_pixels": 0,
                "removed_fraction": 1.0,
                "annotation_mask_rle": encode_binary_mask_roi(
                    np.zeros_like(physical), image_shape=image_shape, offset_xy=offset_xy
                ),
            }
        )
        return base, (
            physical.copy() if mode == "audit" else np.zeros_like(physical)
        )
    grid_x0 = min((x for x, _ in occupied), default=0)
    grid_y0 = min((y for _, y in occupied), default=0)
    grid_x1 = max((x for x, _ in occupied), default=-1)
    grid_y1 = max((y for _, y in occupied), default=-1)
    grid = np.zeros((max(0, grid_y1 - grid_y0 + 1), max(0, grid_x1 - grid_x0 + 1)), np.uint8)
    for x, y in weak:
        grid[y - grid_y0, x - grid_x0] = 1
    count, labels = cv2.connectedComponents(grid, connectivity=SPATIAL_QUALITY_DEFAULT_CONNECTIVITY) if grid.size else (1, grid)
    qualifying: set[tuple[int, int]] = set()
    minimum_cells = int(settings["minimum_weak_cells"])
    for label in range(1, count):
        gy, gx = np.nonzero(labels == label)
        group = {(int(x + grid_x0), int(y + grid_y0)) for x, y in zip(gx, gy, strict=True)}
        if len(group) < minimum_cells:
            continue
        touches_boundary = any(
            any((x + dx, y + dy) not in occupied for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)))
            for x, y in group
        )
        if touches_boundary and not (group & strong):
            qualifying.update(group)
    if not qualifying:
        base.update(
            {
                "outcome": "uniform_pass",
                "reason_codes": ["spatial_quality_uniform_pass"],
                "weak_cell_count": len(weak),
                "strong_cell_count": len(strong),
                "annotation_pixels": physical_pixels,
                "removed_fraction": 0.0,
                "annotation_mask_rle": physical_rle,
            }
        )
        return base, physical.copy()
    removed = np.zeros_like(physical)
    stride = int(settings["stride_px"])
    x0, y0 = offset_xy
    for grid_x, grid_y in qualifying:
        lx0, ly0 = grid_x * stride - x0, grid_y * stride - y0
        lx1, ly1 = lx0 + stride, ly0 + stride
        mx0, my0 = max(0, lx0), max(0, ly0)
        mx1, my1 = min(physical.shape[1], lx1), min(physical.shape[0], ly1)
        if mx1 > mx0 and my1 > my0:
            removed[my0:my1, mx0:mx1] |= physical[my0:my1, mx0:mx1]
    annotation = physical & ~removed
    removed_pixels = int(removed.sum())
    removed_fraction = removed_pixels / max(physical_pixels, 1)
    topology_valid = bool(
        annotation.any()
        and _connected_count(annotation) == _connected_count(physical)
        and _hole_count(annotation) <= _hole_count(physical)
    )
    too_large = removed_fraction > float(settings["maximum_automatic_removed_fraction"])
    reason_counts: dict[str, int] = defaultdict(int)
    for cell in cells:
        if (int(cell["grid_x"]), int(cell["grid_y"])) in qualifying:
            for reason in cell["reason_codes"]:
                reason_counts[str(reason)] += 1
    if too_large:
        outcome = "mixed_requires_review"
        reason_codes = ["spatial_quality_mixed_requires_review"]
        applied = physical
    elif not topology_valid:
        # Scattered low-quality cells are not the clean perspective-tail case
        # this stage is allowed to alter. The topology guard is deliberately a
        # no-op rather than a review explosion: the complete component already
        # passed the established aggregate visibility/learnability policy.
        outcome = "topology_guard_no_change"
        reason_codes = ["spatial_quality_topology_guard_preserved_physical_mask"]
        applied = physical
    else:
        distant = reason_counts.get("local_depth_gsd_supports_quality_loss", SPATIAL_QUALITY_DEFAULT_LOCAL_DEPTH_GSD_SUPPORTS_QUALITY_LOSS)
        blurred = reason_counts.get("local_sharpness_not_retained", SPATIAL_QUALITY_DEFAULT_LOCAL_SHARPNESS_NOT_RETAINED)
        reason_codes = [
            "weak_distant_boundary_trimmed" if distant else "weak_blurred_boundary_trimmed"
        ]
        if reason_counts.get("local_exposure_failure", SPATIAL_QUALITY_DEFAULT_LOCAL_EXPOSURE_FAILURE):
            reason_codes.append("weak_exposed_boundary_trimmed")
        outcome = "trimmed"
        applied = annotation
    annotation_rle = encode_binary_mask_roi(
        annotation, image_shape=image_shape, offset_xy=offset_xy
    )
    base.update(
        {
            "outcome": outcome,
            "reason_codes": sorted(set(reason_codes)),
            "weak_cell_count": len(weak),
            "strong_cell_count": len(strong),
            "proposed_removed_cell_count": len(qualifying),
            "proposed_removed_pixels": removed_pixels,
            "removed_fraction": _round(removed_fraction),
            "topology_valid": topology_valid,
            "automatic_fraction_valid": not too_large,
            "annotation_pixels": int(
                physical.sum() if outcome == "topology_guard_no_change" else annotation.sum()
            ),
            "annotation_mask_rle": (
                physical_rle if outcome == "topology_guard_no_change" else annotation_rle
            ),
            "removed_area_rle": encode_binary_mask_roi(
                removed, image_shape=image_shape, offset_xy=offset_xy
            ),
            "applied": mode == "enforce" and outcome == "trimmed",
        }
    )
    return base, (physical.copy() if mode == "audit" else applied.copy())


def _annotation_geometry(
    mask: np.ndarray,
    *,
    offset_xy: tuple[int, int],
    image_shape: tuple[int, int],
    reference: dict[str, Any],
) -> dict[str, float]:
    values = geometry_metrics(
        mask,
        source_transverse_width_px=float(reference.get("transverse_width_p20_px", SPATIAL_QUALITY_DEFAULT_TRANSVERSE_WIDTH_P20_PX)),
        source_area_px=float(reference.get("source_mask_pixels", SPATIAL_QUALITY_DEFAULT_SOURCE_MASK_PIXELS)),
        image_shape=image_shape,
        offset_xy=offset_xy,
    )
    retained_keys = {
        "visible_pixels",
        "projected_extent_px",
        "projected_long_axis_px",
        "projected_short_axis_px",
        "transverse_width_p20_px",
        "source_relative_transverse_width",
        "source_relative_projected_area",
        "source_relative_long_axis",
        "source_relative_short_axis",
        "border_clearance_px",
        "bbox_min_x",
        "bbox_min_y",
        "bbox_max_x",
        "bbox_max_y",
    }
    return {key: value for key, value in values.items() if key in retained_keys}


_SPATIAL_WORKER_CONTEXT: dict[str, Any] | None = None


def _initialize_spatial_worker(context: dict[str, Any]) -> None:
    global _SPATIAL_WORKER_CONTEXT
    cv2.setNumThreads(1)
    loaded = dict(context)
    loaded["cameras"] = {
        camera.camera_id: camera
        for camera in load_cameras(
            Path(context["camera_csv"]), Path(context["image_root"])
        )
    }
    loaded["mesh"] = (
        MeshCache.open(Path(context["mesh_root"]))
        if context["mesh_root"] is not None
        else None
    )
    _SPATIAL_WORKER_CONTEXT = loaded


def _process_spatial_camera(path_text: str) -> dict[str, Any]:
    context = _SPATIAL_WORKER_CONTEXT
    if context is None:
        raise RuntimeError("spatial-quality worker was not initialized")
    path = Path(path_text)
    camera_record = copy.deepcopy(_payload(path))
    camera_id = str(camera_record["camera_id"])
    camera = context["cameras"].get(camera_id)
    settings = context["settings"]
    spatial_settings = settings["spatial_quality"]
    mode = str(spatial_settings["mode"])
    needs_image = False
    if mode != "off":
        for candidate in camera_record.get("candidates", []):
            for component in candidate.get("components", []):
                decision = component.get("decision", {})
                if decision.get("status") != "accepted" or component.get("mask_rle") is None:
                    continue
                physical, offset_x, offset_y, _ = _local_mask(component["mask_rle"])
                surface_area = decision.get("geometry_metrics", {}).get("surface_area_m2")
                if _spatial_requires_image(
                    physical,
                    offset_xy=(offset_x, offset_y),
                    settings=spatial_settings,
                    surface_area_m2=(float(surface_area) if surface_area is not None else None),
                ):
                    needs_image = True
                    break
            if needs_image:
                break
    image_rgb: np.ndarray | None = None
    if needs_image and camera is not None and camera.image_path is not None:
        with Image.open(camera.image_path) as opened:
            image_rgb = np.asarray(opened.convert("RGB")).copy()
    unresolved = copy.deepcopy(camera_record.get("unresolved_meaningful_components", []))
    accepted = 0
    for candidate in camera_record.get("candidates", []):
        region_id = str(candidate["region_id"])
        reference = context["references"].get(region_id, {})
        for component in candidate.get("components", []):
            decision = component.get("decision", {})
            original_decision = copy.deepcopy(decision)
            if decision.get("status") != "accepted" or "mask_rle" not in component:
                if decision.get("status") == "accepted":
                    accepted += 1
                continue
            physical, offset_x, offset_y, image_shape = _local_mask(component["mask_rle"])
            surface_area = decision.get("geometry_metrics", {}).get("surface_area_m2")
            surface_area_m2 = float(surface_area) if surface_area is not None else None
            requires_image = _spatial_requires_image(
                physical,
                offset_xy=(offset_x, offset_y),
                settings=spatial_settings,
                surface_area_m2=surface_area_m2,
            )
            if mode != "off" and requires_image and image_rgb is None:
                spatial = {
                    "schema_version": "approach3_spatial_quality_v1",
                    "mode": mode,
                    "evaluated": False,
                    "outcome": "mixed_requires_review",
                    "reason_codes": ["spatial_quality_image_unavailable"],
                    "physical_pixels": int(physical.sum()),
                    "annotation_pixels": int(physical.sum()),
                    "removed_fraction": 0.0,
                }
                annotation = physical
            else:
                groups = (
                    _sample_groups(
                        reference,
                        camera=camera,
                        mesh=context["mesh"],
                        mask=physical,
                        offset_xy=(offset_x, offset_y),
                        stride=int(spatial_settings["stride_px"]),
                    )
                    if requires_image and context["mesh"] is not None and camera is not None
                    else {}
                )
                spatial, annotation = evaluate_spatial_component(
                    physical,
                    image_rgb if image_rgb is not None else np.zeros(image_shape + (3,), np.uint8),
                    offset_xy=(offset_x, offset_y),
                    image_shape=image_shape,
                    source_reference=reference,
                    settings=spatial_settings,
                    sample_groups=groups,
                    surface_area_m2=surface_area_m2,
                )
            if mode != "off":
                component["physical_mask_rle"] = component["mask_rle"]
                component["annotation_mask_rle"] = spatial.get(
                    "annotation_mask_rle", component["mask_rle"]
                )
                component["spatial_quality"] = spatial
            outcome = str(spatial["outcome"])
            if mode == "enforce" and outcome == "trimmed":
                working = copy.deepcopy(component)
                working["logical_fragment_group_pixels"] = int(annotation.sum())
                annotation_geometry = _annotation_geometry(
                    annotation,
                    offset_xy=(offset_x, offset_y),
                    image_shape=image_shape,
                    reference=reference,
                )
                working.setdefault("decision", {}).setdefault("geometry_metrics", {}).update(
                    annotation_geometry
                )
                features = target_mask_feature_metrics_rgb(
                    component["annotation_mask_rle"], image_rgb, settings
                )
                reevaluated = evaluate_target_learnability(
                    working, features, reference, settings
                )
                if reevaluated.get("status") == "accepted":
                    reevaluated["advisory_reason_codes"] = sorted(
                        set(map(str, reevaluated.get("advisory_reason_codes", [])))
                        | set(map(str, spatial["reason_codes"]))
                    )
                    reevaluated["spatial_quality_applied"] = True
                else:
                    spatial.update(
                        {
                            "outcome": "retained_gate_guard_no_change",
                            "reason_codes": [
                                "spatial_quality_retained_gate_guard_preserved_physical_mask"
                            ],
                            "annotation_pixels": int(physical.sum()),
                            "annotation_mask_rle": component["mask_rle"],
                            "applied": False,
                            "retained_gate_failure_reason_codes": sorted(
                                set(map(str, reevaluated.get("reason_codes", [])))
                            ),
                        }
                    )
                    component["annotation_mask_rle"] = component["mask_rle"]
                    component["spatial_quality"] = spatial
                    reevaluated = original_decision
                component["decision"] = reevaluated
            elif mode == "enforce" and outcome == "mixed_requires_review":
                decision["status"] = "ambiguous"
                decision["quality_tier"] = "needs_review"
                decision["reason_codes"] = sorted(
                    set(map(str, decision.get("reason_codes", [])))
                    | {"spatial_quality_mixed_requires_review"}
                )
                unresolved.append(
                    {
                        "region_id": region_id,
                        "component_id": component.get("component_id"),
                        "reason_codes": decision["reason_codes"],
                    }
                )
            elif mode == "enforce" and outcome == "reject_no_learnable_core":
                decision["status"] = "reject_p3_learnability"
                decision["quality_tier"] = "rejected"
                decision["reason_codes"] = sorted(
                    set(map(str, decision.get("reason_codes", [])))
                    | {"spatial_quality_no_learnable_core"}
                )
            if component.get("decision", {}).get("status") == "accepted":
                accepted += 1
    if unresolved:
        camera_status = "needs_review"
    elif accepted or camera_id in context["source_camera_ids"]:
        camera_status = "lqsource" if camera_record.get("contains_lqsource") else "main_eligible"
    else:
        camera_status = "excluded_no_verified_label"
    camera_record.update(
        {
            "schema_version": "approach3_candidate_spatial_quality_v1",
            "base_effective_quality_checkpoint_sha256": sha256_file(path),
            "camera_status": camera_status,
            "accepted_component_count": accepted,
            "unresolved_meaningful_components": unresolved,
            "spatial_quality_mode": mode,
            "spatial_quality_execution": {
                "image_decoded": bool(image_rgb is not None),
                "worker_model": "adaptive_bounded_process_pool",
            },
        }
    )
    return camera_record


class SpatialQualityPipeline:
    def __init__(
        self,
        configuration: LoadedConfiguration,
        *,
        parent_run: str,
        run_name: str,
        learnability_file: Path | None = None,
        mode: str | None = None,
    ) -> None:
        if parent_run == run_name:
            raise SpatialQualityError("spatial-quality run requires a new run name")
        self.configuration = configuration
        self.parent_name = parent_run
        self.parent_root = configuration.paths.run_root / parent_run
        self.run_name = run_name
        self.run_root = configuration.paths.validate_write_target(
            configuration.paths.run_root / run_name
        )
        self.settings = load_learnability_configuration(learnability_file)
        spatial = copy.deepcopy(self.settings.get("spatial_quality", {"mode": "off"}))
        if mode is not None:
            if mode not in {"enforce", "audit", "off"}:
                raise SpatialQualityError(f"unsupported spatial-quality mode: {mode}")
            spatial["mode"] = mode
        self.settings["spatial_quality"] = spatial
        self.progress = ProgressReporter(self.run_root / "pipeline_state.json")
        self.lock = SingleRunLock(self.run_root / "pipeline.lock")

    def _identity(self) -> str:
        return canonical_json_sha256(
            {
                "schema_version": "approach3_spatial_quality_run_identity_v1",
                "parent_run": self.parent_name,
                "parent_manifest_sha256": sha256_file(self.parent_root / "run_manifest.json"),
                "parent_summary_sha256": sha256_file(self.parent_root / "summary.json"),
                "parent_candidates_sha256": sha256_file(
                    self.parent_root / "checkpoints" / "candidate_learnability.manifest.json"
                ),
                "settings": self.settings,
            }
        )

    def audit(self) -> Path:
        parent_manifest = _read(self.parent_root / "run_manifest.json")
        if parent_manifest.get("schema_version") != "approach3_effective_quality_run_manifest_v1":
            raise SpatialQualityError("parent must be a completed effective-quality run")
        identity = self._identity()
        self.run_root.mkdir(parents=True, exist_ok=True)
        audit_path = self.run_root / "spatial_quality_audit.json"
        source_manifests = [
            self.run_root / "checkpoints" / f"{stage}.manifest.json"
            for stage in ("source_learnability", "source_reference")
        ]
        if audit_path.is_file() and all(path.is_file() for path in source_manifests):
            existing_audit = _read(audit_path)
            if existing_audit.get("run_identity") != identity:
                raise SpatialQualityError(
                    "completed spatial-quality audit identity differs from current inputs"
                )
            self.progress.update(
                stage="spatial_quality_audit_adopted",
                completed=1,
                total=1,
                status="stage_complete",
            )
            return audit_path
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=identity)
        stage_hashes: dict[str, str] = {}
        for stage in ("source_learnability", "source_reference"):
            paths = sorted((self.parent_root / "checkpoints" / stage).glob("*.json"))
            if not paths:
                raise SpatialQualityError(f"parent contains no {stage} checkpoints")
            for path in paths:
                store.write_unit(stage, path.stem, _payload(path))
            manifest_path = store.freeze_stage(stage)
            stage_hashes[stage] = sha256_file(manifest_path)
        for name in (
            "hardened_exact_surface_overlap_groups.json",
            "effective_source_references.json",
            "manual_review_feedback.json",
        ):
            source = self.parent_root / name
            if source.is_file():
                atomic_write_bytes(self.run_root / name, source.read_bytes())
        atomic_write_json(self.run_root / "learnability_settings.json", self.settings)
        robust_name = str(parent_manifest["parent_run"])
        audit = {
            "schema_version": "approach3_spatial_quality_audit_v1",
            "run_identity": identity,
            "run_name": self.run_name,
            "base_effective_quality_run": self.parent_name,
            "parent_run": robust_name,
            "mode": self.settings["spatial_quality"]["mode"],
            "source_stage_hashes": stage_hashes,
            "protected_parent_files": {
                "run_manifest.json": sha256_file(self.parent_root / "run_manifest.json"),
                "summary.json": sha256_file(self.parent_root / "summary.json"),
                "candidate_learnability.manifest.json": sha256_file(
                    self.parent_root / "checkpoints" / "candidate_learnability.manifest.json"
                ),
            },
        }
        atomic_write_json(audit_path, audit)
        atomic_write_json(
            self.run_root / "run_manifest.json",
            {
                "schema_version": "approach3_spatial_quality_run_manifest_v1",
                "run_identity": identity,
                "run_name": self.run_name,
                "base_effective_quality_run": self.parent_name,
                "parent_run": robust_name,
                "settings_sha256": canonical_json_sha256(self.settings),
                "spatial_quality_mode": self.settings["spatial_quality"]["mode"],
            },
        )
        self.progress.update(
            stage="spatial_quality_audit", completed=1, total=1, status="stage_complete"
        )
        return audit_path

    def run(self) -> Path:
        if not (self.run_root / "spatial_quality_audit.json").is_file():
            self.audit()
        identity = self._identity()
        audit = _read(self.run_root / "spatial_quality_audit.json")
        if audit.get("run_identity") != identity:
            raise SpatialQualityError("spatial-quality audit identity changed; use a new run name")
        mode = str(self.settings["spatial_quality"]["mode"])
        references = {
            path.stem: _payload(path)
            for path in sorted(
                (self.run_root / "checkpoints" / "source_reference").glob("*.json")
            )
        }
        source_camera_ids = {
            str(item.get("source_camera_id"))
            for item in (
                _payload(path)
                for path in sorted(
                    (self.run_root / "checkpoints" / "source_learnability").glob("*.json")
                )
            )
            if item.get("source_camera_id")
        }
        mesh = _mesh_cache(self.configuration) if mode != "off" else None
        parent_paths = sorted(
            (self.parent_root / "checkpoints" / "candidate_learnability").glob("*.json")
        )
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=identity)
        pending: list[Path] = []
        completed = 0
        for path in parent_paths:
            if store.read_unit("candidate_learnability", path.stem) is None:
                pending.append(path)
            else:
                completed += 1
        limits = automatic_limits(detect_hardware())
        workers = min(SPATIAL_QUALITY_PARAM_RUN_INTEGER_LIMIT, limits.cv_workers)
        cv2.setNumThreads(1)
        context = {
            "camera_csv": str(self.configuration.paths.camera_csv),
            "image_root": str(self.configuration.paths.image_root),
            "mesh_root": str(mesh.root) if mesh is not None else None,
            "settings": self.settings,
            "references": references,
            "source_camera_ids": source_camera_ids,
        }
        atomic_write_json(
            self.run_root / "analytics_execution.json",
            {
                "schema_version": "approach3_analytics_execution_v1",
                "stage": "spatial_quality",
                "decision_semantics": "decision_identical",
                "worker_model": "adaptive_bounded_process_pool",
                "analysis_workers": workers,
                "maximum_in_flight_cameras": limits.maximum_camera_batch,
                "checkpoint_writer_threads": 2,
                "opencv_worker_threads": 1,
                "maximum_ram_bytes": limits.maximum_ram_bytes,
                "not_applicable_cell_metrics": "not_evaluated_not_applicable",
                "resumed_completed_camera_count": completed,
            },
        )
        scheduler = DeterministicProcessScheduler(
            workers=workers,
            maximum_pending=limits.maximum_camera_batch,
            limits=limits,
            initializer=_initialize_spatial_worker,
            initargs=(context,),
        )
        scheduled = [
            ScheduledItem(unit_id=path.stem, value=str(path), estimated_ram_bytes=768 * 1024**2) for path in pending
        ]
        pending_writes: deque[tuple[str, Future[Any]]] = deque()

        def finish_write(unit_id: str, future: Future[Any]) -> None:
            nonlocal completed
            future.result()
            completed += 1
            if completed % 20 == 0 or completed == len(parent_paths):
                self.progress.update(
                    stage="spatial_quality_components",
                    completed=completed,
                    total=len(parent_paths),
                    current_id=unit_id,
                )

        try:
            with self.lock:
                with ThreadPoolExecutor(
                    max_workers=SPATIAL_QUALITY_DEFAULT_MAX_WORKERS, thread_name_prefix="annotation-checkpoint"
                ) as writers:
                    for unit_id, camera_record in scheduler.map_ordered(
                        scheduled, _process_spatial_camera
                    ):
                        pending_writes.append(
                            (
                                unit_id,
                                writers.submit(
                                    store.write_unit,
                                    "candidate_learnability",
                                    unit_id,
                                    camera_record,
                                ),
                            )
                        )
                        if len(pending_writes) >= SPATIAL_QUALITY_RUN_LEN_PENDING_WRITES_THRESHOLD:
                            finish_write(*pending_writes.popleft())
                    while pending_writes:
                        finish_write(*pending_writes.popleft())
        except Exception as error:
            self.progress.update(
                stage="spatial_quality_components",
                completed=completed,
                total=len(parent_paths),
                status="failed",
                error=str(error),
            )
            raise
        candidate_manifest = store.freeze_stage("candidate_learnability")

        counts: dict[str, int] = defaultdict(int)
        changes: list[dict[str, Any]] = []
        suggestions: dict[str, list[dict[str, Any]]] = defaultdict(list)
        image_decodes = 0
        for path in parent_paths:
            camera_record = store.read_unit("candidate_learnability", path.stem)
            if camera_record is None:
                raise SpatialQualityError(
                    f"frozen spatial camera checkpoint is unavailable: {path.stem}"
                )
            camera_id = str(camera_record["camera_id"])
            counts[str(camera_record.get("camera_status", "unknown"))] += 1
            image_decodes += int(
                camera_record.get("spatial_quality_execution", {}).get(
                    "image_decoded", SPATIAL_QUALITY_DEFAULT_IMAGE_DECODED
                )
            )
            for candidate in camera_record.get("candidates", []):
                region_id = str(candidate["region_id"])
                for component in candidate.get("components", []):
                    spatial = component.get("spatial_quality")
                    if not isinstance(spatial, dict):
                        continue
                    if component.get("decision", {}).get("status") == "accepted":
                        suggestions[region_id].append(
                            {
                                "camera_id": camera_id,
                                "component_id": component.get("component_id"),
                                "score": float(component["decision"].get("score", SPATIAL_QUALITY_DEFAULT_SCORE)),
                                "annotation_pixels": int(
                                    spatial.get(
                                        "annotation_pixels", spatial.get("physical_pixels", SPATIAL_QUALITY_DEFAULT_PHYSICAL_PIXELS)
                                    )
                                ),
                                "removed_fraction": float(
                                    spatial.get("removed_fraction", SPATIAL_QUALITY_DEFAULT_REMOVED_FRACTION)
                                ),
                            }
                        )
                    outcome = str(spatial.get("outcome", ""))
                    if outcome in {
                        "",
                        "uniform_pass",
                        "not_applicable_small_component",
                        "disabled",
                    }:
                        continue
                    changes.append(
                        {
                            "camera_id": camera_id,
                            "region_id": region_id,
                            "component_id": component.get("component_id"),
                            "mode": mode,
                            "outcome": outcome,
                            "reason_codes": spatial.get("reason_codes", []),
                            "physical_pixels": int(spatial.get("physical_pixels", SPATIAL_QUALITY_DEFAULT_PHYSICAL_PIXELS)),
                            "annotation_pixels": int(
                                spatial.get(
                                    "annotation_pixels", spatial.get("physical_pixels", SPATIAL_QUALITY_DEFAULT_PHYSICAL_PIXELS)
                                )
                            ),
                            "removed_fraction": float(
                                spatial.get("removed_fraction", SPATIAL_QUALITY_DEFAULT_REMOVED_FRACTION)
                            ),
                        }
                    )
        ranked = {
            region_id: sorted(
                values,
                key=lambda item: (
                    -float(item["score"]),
                    float(item["removed_fraction"]),
                    -int(item["annotation_pixels"]),
                    str(item["camera_id"]),
                    -1 if item["component_id"] is None else int(item["component_id"]),
                ),
            )
            for region_id, values in sorted(suggestions.items())
        }
        atomic_write_json(
            self.run_root / "spatial_suggestion_rankings.json",
            {
                "schema_version": "approach3_spatial_suggestion_rankings_v1",
                "maximum_default_suggestions": SPATIAL_QUALITY_DEFAULT_MAXIMUM_DEFAULT_SUGGESTIONS,
                "regions": {
                    region_id: {"selected": values[:3], "all_accepted": values}
                    for region_id, values in ranked.items()
                },
            },
        )
        ordered_changes = sorted(
            changes,
            key=lambda item: (
                item["camera_id"], item["region_id"], str(item["component_id"])
            ),
        )
        atomic_write_json(
            self.run_root / "spatial_quality_changes.json",
            {
                "schema_version": "approach3_spatial_quality_changes_v1",
                "mode": mode,
                "changes": ordered_changes,
            },
        )
        import io

        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            [
                "camera_id", "region_id", "component_id", "mode", "outcome",
                "reason_codes", "physical_pixels", "annotation_pixels", "removed_fraction",
            ]
        )
        writer.writerows(
            [
                item["camera_id"], item["region_id"], item["component_id"], item["mode"],
                item["outcome"], "|".join(item["reason_codes"]), item["physical_pixels"],
                item["annotation_pixels"], item["removed_fraction"],
            ]
            for item in ordered_changes
        )
        atomic_write_bytes(
            self.run_root / "spatial_quality_changes.csv",
            buffer.getvalue().encode("utf-8"),
        )
        summary = {
            "schema_version": "approach3_spatial_quality_summary_v1",
            "run_identity": identity,
            "run_name": self.run_name,
            "base_effective_quality_run": self.parent_name,
            "parent_run": audit["parent_run"],
            "mode": mode,
            "camera_counts": dict(sorted(counts.items())),
            "changed_component_count": len(changes),
            "trimmed_component_count": sum(item["outcome"] == "trimmed" for item in changes),
            "review_component_count": sum(
                item["outcome"] == "mixed_requires_review" for item in changes
            ),
            "rejected_component_count": sum(
                item["outcome"] == "reject_no_learnable_core" for item in changes
            ),
            "candidate_learnability_manifest_sha256": sha256_file(candidate_manifest),
            "computation": {
                "image_decodes": image_decodes,
                "mesh_loads": int(mesh is not None),
                "gpu_renders": 0,
                "global_surface_repaints": 0,
                "learned_matches": 0,
            },
            "protected_parent_files": audit["protected_parent_files"],
        }
        atomic_write_json(self.run_root / "summary.json", summary)
        from .quality_diagnostics import build_quality_diagnostics

        build_quality_diagnostics(self.configuration, run_name=self.run_name)
        self.progress.update(
            stage="spatial_quality_complete",
            completed=len(parent_paths),
            total=len(parent_paths),
            status="complete",
        )
        return self.run_root / "summary.json"

    def _run_legacy(self) -> Path:
        if not (self.run_root / "spatial_quality_audit.json").is_file():
            self.audit()
        identity = self._identity()
        audit = _read(self.run_root / "spatial_quality_audit.json")
        if audit.get("run_identity") != identity:
            raise SpatialQualityError("spatial-quality audit identity changed; use a new run name")
        mode = str(self.settings["spatial_quality"]["mode"])
        cameras = {
            camera.camera_id: camera
            for camera in load_cameras(
                self.configuration.paths.camera_csv, self.configuration.paths.image_root
            )
        }
        references = {
            path.stem: _payload(path)
            for path in sorted((self.run_root / "checkpoints" / "source_reference").glob("*.json"))
        }
        # Source-camera membership belongs to the immutable human annotation,
        # not to the currently promoted reviewer reference.  In particular, a
        # projected_source promotion must not make the real source image look
        # like an empty target camera during this derived policy pass.
        source_camera_ids = {
            str(item.get("source_camera_id"))
            for item in (
                _payload(path)
                for path in sorted(
                    (self.run_root / "checkpoints" / "source_learnability").glob("*.json")
                )
            )
            if item.get("source_camera_id")
        }
        mesh = _mesh_cache(self.configuration) if mode != "off" else None
        parent_paths = sorted(
            (self.parent_root / "checkpoints" / "candidate_learnability").glob("*.json")
        )
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=identity)
        counts: dict[str, int] = defaultdict(int)
        changes: list[dict[str, Any]] = []
        suggestions: dict[str, list[dict[str, Any]]] = defaultdict(list)
        image_decodes = 0
        with self.lock:
            for index, path in enumerate(parent_paths, start=1):
                existing = store.read_unit("candidate_learnability", path.stem)
                if existing is not None:
                    camera_record = existing
                else:
                    camera_record = copy.deepcopy(_payload(path))
                    camera_id = str(camera_record["camera_id"])
                    camera = cameras.get(camera_id)
                    image_rgb: np.ndarray | None = None
                    needs_image = False
                    if mode != "off":
                        for candidate in camera_record.get("candidates", []):
                            for component in candidate.get("components", []):
                                decision = component.get("decision", {})
                                if decision.get("status") != "accepted" or component.get("mask_rle") is None:
                                    continue
                                physical, offset_x, offset_y, _ = _local_mask(component["mask_rle"])
                                surface_area = decision.get("geometry_metrics", {}).get("surface_area_m2")
                                if _spatial_requires_image(
                                    physical,
                                    offset_xy=(offset_x, offset_y),
                                    settings=self.settings["spatial_quality"],
                                    surface_area_m2=(
                                        float(surface_area) if surface_area is not None else None
                                    ),
                                ):
                                    needs_image = True
                                    break
                            if needs_image:
                                break
                    if needs_image and camera is not None and camera.image_path is not None:
                        with Image.open(camera.image_path) as opened:
                            image_rgb = np.asarray(opened.convert("RGB")).copy()
                        image_decodes += 1
                    unresolved = copy.deepcopy(
                        camera_record.get("unresolved_meaningful_components", [])
                    )
                    accepted = 0
                    for candidate in camera_record.get("candidates", []):
                        region_id = str(candidate["region_id"])
                        reference = references.get(region_id, {})
                        for component in candidate.get("components", []):
                            decision = component.get("decision", {})
                            original_decision = copy.deepcopy(decision)
                            if decision.get("status") != "accepted" or "mask_rle" not in component:
                                if decision.get("status") == "accepted":
                                    accepted += 1
                                continue
                            physical, offset_x, offset_y, image_shape = _local_mask(component["mask_rle"])
                            surface_area = decision.get("geometry_metrics", {}).get("surface_area_m2")
                            surface_area_m2 = (
                                float(surface_area) if surface_area is not None else None
                            )
                            requires_image = _spatial_requires_image(
                                physical,
                                offset_xy=(offset_x, offset_y),
                                settings=self.settings["spatial_quality"],
                                surface_area_m2=surface_area_m2,
                            )
                            if mode != "off" and requires_image and image_rgb is None:
                                spatial = {
                                    "schema_version": "approach3_spatial_quality_v1",
                                    "mode": mode,
                                    "evaluated": False,
                                    "outcome": "mixed_requires_review",
                                    "reason_codes": ["spatial_quality_image_unavailable"],
                                    "physical_pixels": int(physical.sum()),
                                    "annotation_pixels": int(physical.sum()),
                                    "removed_fraction": 0.0,
                                }
                                annotation = physical
                            else:
                                groups = (
                                    _sample_groups(
                                        reference,
                                        camera=camera,
                                        mesh=mesh,
                                        mask=physical,
                                        offset_xy=(offset_x, offset_y),
                                        stride=int(self.settings["spatial_quality"]["stride_px"]),
                                    )
                                    if requires_image and mesh is not None and camera is not None
                                    else {}
                                )
                                spatial, annotation = evaluate_spatial_component(
                                    physical,
                                    image_rgb if image_rgb is not None else np.zeros(image_shape + (3,), np.uint8),
                                    offset_xy=(offset_x, offset_y),
                                    image_shape=image_shape,
                                    source_reference=reference,
                                    settings=self.settings["spatial_quality"],
                                    sample_groups=groups,
                                    surface_area_m2=surface_area_m2,
                                )
                            if mode != "off":
                                component["physical_mask_rle"] = component["mask_rle"]
                                component["annotation_mask_rle"] = spatial.get(
                                    "annotation_mask_rle", component["mask_rle"]
                                )
                                component["spatial_quality"] = spatial
                            outcome = str(spatial["outcome"])
                            if mode == "enforce" and outcome == "trimmed":
                                working = copy.deepcopy(component)
                                working["logical_fragment_group_pixels"] = int(annotation.sum())
                                annotation_geometry = _annotation_geometry(
                                    annotation,
                                    offset_xy=(offset_x, offset_y),
                                    image_shape=image_shape,
                                    reference=reference,
                                )
                                working.setdefault("decision", {}).setdefault(
                                    "geometry_metrics", {}
                                ).update(annotation_geometry)
                                features = target_mask_feature_metrics_rgb(
                                    component["annotation_mask_rle"], image_rgb, self.settings
                                )
                                reevaluated = evaluate_target_learnability(
                                    working, features, reference, self.settings
                                )
                                if reevaluated.get("status") == "accepted":
                                    reevaluated["advisory_reason_codes"] = sorted(
                                        set(map(str, reevaluated.get("advisory_reason_codes", [])))
                                        | set(map(str, spatial["reason_codes"]))
                                    )
                                    reevaluated["spatial_quality_applied"] = True
                                else:
                                    # The optional stage may improve a label, but it
                                    # must not downgrade a previously accepted one
                                    # merely because the smaller retained subset no
                                    # longer clears an aggregate gate.
                                    spatial.update(
                                        {
                                            "outcome": "retained_gate_guard_no_change",
                                            "reason_codes": [
                                                "spatial_quality_retained_gate_guard_preserved_physical_mask"
                                            ],
                                            "annotation_pixels": int(physical.sum()),
                                            "annotation_mask_rle": component["mask_rle"],
                                            "applied": False,
                                            "retained_gate_failure_reason_codes": sorted(
                                                set(map(str, reevaluated.get("reason_codes", [])))
                                            ),
                                        }
                                    )
                                    component["annotation_mask_rle"] = component["mask_rle"]
                                    component["spatial_quality"] = spatial
                                    reevaluated = original_decision
                                component["decision"] = reevaluated
                            elif mode == "enforce" and outcome == "mixed_requires_review":
                                decision["status"] = "ambiguous"
                                decision["quality_tier"] = "needs_review"
                                decision["reason_codes"] = sorted(
                                    set(map(str, decision.get("reason_codes", [])))
                                    | {"spatial_quality_mixed_requires_review"}
                                )
                                unresolved.append(
                                    {
                                        "region_id": region_id,
                                        "component_id": component.get("component_id"),
                                        "reason_codes": decision["reason_codes"],
                                    }
                                )
                            elif mode == "enforce" and outcome == "reject_no_learnable_core":
                                decision["status"] = "reject_p3_learnability"
                                decision["quality_tier"] = "rejected"
                                decision["reason_codes"] = sorted(
                                    set(map(str, decision.get("reason_codes", [])))
                                    | {"spatial_quality_no_learnable_core"}
                                )
                            if component.get("decision", {}).get("status") == "accepted":
                                accepted += 1
                                suggestions[region_id].append(
                                    {
                                        "camera_id": camera_id,
                                        "component_id": component.get("component_id"),
                                        "score": float(component["decision"].get("score", SPATIAL_QUALITY_DEFAULT_SCORE)),
                                        "annotation_pixels": int(
                                            spatial.get("annotation_pixels", int(physical.sum()))
                                        ),
                                        "removed_fraction": float(spatial.get("removed_fraction", SPATIAL_QUALITY_DEFAULT_REMOVED_FRACTION)),
                                    }
                                )
                            outcome = str(spatial["outcome"])
                            if outcome not in {
                                "uniform_pass",
                                "not_applicable_small_component",
                                "disabled",
                            }:
                                changes.append(
                                    {
                                        "camera_id": camera_id,
                                        "region_id": region_id,
                                        "component_id": component.get("component_id"),
                                        "mode": mode,
                                        "outcome": outcome,
                                        "reason_codes": spatial.get("reason_codes", []),
                                        "physical_pixels": int(physical.sum()),
                                        "annotation_pixels": int(
                                            spatial.get("annotation_pixels", int(physical.sum()))
                                        ),
                                        "removed_fraction": spatial.get("removed_fraction", SPATIAL_QUALITY_DEFAULT_REMOVED_FRACTION),
                                    }
                                )
                    if unresolved:
                        camera_status = "needs_review"
                    elif accepted or camera_id in source_camera_ids:
                        camera_status = (
                            "lqsource" if camera_record.get("contains_lqsource") else "main_eligible"
                        )
                    else:
                        camera_status = "excluded_no_verified_label"
                    camera_record.update(
                        {
                            "schema_version": "approach3_candidate_spatial_quality_v1",
                            "base_effective_quality_checkpoint_sha256": sha256_file(path),
                            "camera_status": camera_status,
                            "accepted_component_count": accepted,
                            "unresolved_meaningful_components": unresolved,
                            "spatial_quality_mode": mode,
                        }
                    )
                    store.write_unit("candidate_learnability", path.stem, camera_record)
                counts[str(camera_record.get("camera_status", "unknown"))] += 1
                if index % 20 == 0 or index == len(parent_paths):
                    self.progress.update(
                        stage="spatial_quality_components",
                        completed=index,
                        total=len(parent_paths),
                        current_id=path.stem,
                    )
        candidate_manifest = store.freeze_stage("candidate_learnability")

        # Reconstruct all aggregate reports from the frozen output stage.  Do
        # not rely on only the units computed by this invocation: that would
        # make a resumed run omit suggestions and change records for units
        # completed before interruption.
        counts = defaultdict(int)
        changes = []
        suggestions = defaultdict(list)
        for path in parent_paths:
            camera_record = store.read_unit("candidate_learnability", path.stem)
            if camera_record is None:
                raise SpatialQualityError(
                    f"frozen spatial camera checkpoint is unavailable: {path.stem}"
                )
            camera_id = str(camera_record["camera_id"])
            counts[str(camera_record.get("camera_status", "unknown"))] += 1
            for candidate in camera_record.get("candidates", []):
                region_id = str(candidate["region_id"])
                for component in candidate.get("components", []):
                    spatial = component.get("spatial_quality")
                    if not isinstance(spatial, dict):
                        continue
                    if component.get("decision", {}).get("status") == "accepted":
                        suggestions[region_id].append(
                            {
                                "camera_id": camera_id,
                                "component_id": component.get("component_id"),
                                "score": float(component["decision"].get("score", SPATIAL_QUALITY_DEFAULT_SCORE)),
                                "annotation_pixels": int(
                                    spatial.get("annotation_pixels", spatial.get("physical_pixels", SPATIAL_QUALITY_DEFAULT_PHYSICAL_PIXELS))
                                ),
                                "removed_fraction": float(spatial.get("removed_fraction", SPATIAL_QUALITY_DEFAULT_REMOVED_FRACTION)),
                            }
                        )
                    outcome = str(spatial.get("outcome", ""))
                    if outcome in {
                        "",
                        "uniform_pass",
                        "not_applicable_small_component",
                        "disabled",
                    }:
                        continue
                    changes.append(
                        {
                            "camera_id": camera_id,
                            "region_id": region_id,
                            "component_id": component.get("component_id"),
                            "mode": mode,
                            "outcome": outcome,
                            "reason_codes": spatial.get("reason_codes", []),
                            "physical_pixels": int(spatial.get("physical_pixels", SPATIAL_QUALITY_DEFAULT_PHYSICAL_PIXELS)),
                            "annotation_pixels": int(
                                spatial.get("annotation_pixels", spatial.get("physical_pixels", SPATIAL_QUALITY_DEFAULT_PHYSICAL_PIXELS))
                            ),
                            "removed_fraction": float(spatial.get("removed_fraction", SPATIAL_QUALITY_DEFAULT_REMOVED_FRACTION)),
                        }
                    )
        ranked = {
            region_id: sorted(
                values,
                key=lambda item: (
                    -float(item["score"]),
                    float(item["removed_fraction"]),
                    -int(item["annotation_pixels"]),
                    str(item["camera_id"]),
                    -1 if item["component_id"] is None else int(item["component_id"]),
                ),
            )
            for region_id, values in sorted(suggestions.items())
        }
        atomic_write_json(
            self.run_root / "spatial_suggestion_rankings.json",
            {
                "schema_version": "approach3_spatial_suggestion_rankings_v1",
                "maximum_default_suggestions": SPATIAL_QUALITY_DEFAULT_MAXIMUM_DEFAULT_SUGGESTIONS,
                "regions": {
                    region_id: {
                        "selected": values[:3],
                        "all_accepted": values,
                    }
                    for region_id, values in ranked.items()
                },
            },
        )
        atomic_write_json(
            self.run_root / "spatial_quality_changes.json",
            {
                "schema_version": "approach3_spatial_quality_changes_v1",
                "mode": mode,
                "changes": sorted(
                    changes,
                    key=lambda item: (
                        item["camera_id"], item["region_id"], str(item["component_id"])
                    ),
                ),
            },
        )
        csv_path = self.run_root / "spatial_quality_changes.csv"
        rows = [
            [
                item["camera_id"], item["region_id"], item["component_id"], item["mode"],
                item["outcome"], "|".join(item["reason_codes"]), item["physical_pixels"],
                item["annotation_pixels"], item["removed_fraction"],
            ]
            for item in sorted(changes, key=lambda value: (value["camera_id"], value["region_id"]))
        ]
        import io
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            [
                "camera_id", "region_id", "component_id", "mode", "outcome", "reason_codes",
                "physical_pixels", "annotation_pixels", "removed_fraction",
            ]
        )
        writer.writerows(rows)
        atomic_write_bytes(csv_path, buffer.getvalue().encode("utf-8"))
        summary = {
            "schema_version": "approach3_spatial_quality_summary_v1",
            "run_identity": identity,
            "run_name": self.run_name,
            "base_effective_quality_run": self.parent_name,
            "parent_run": audit["parent_run"],
            "mode": mode,
            "camera_counts": dict(sorted(counts.items())),
            "changed_component_count": len(changes),
            "trimmed_component_count": sum(item["outcome"] == "trimmed" for item in changes),
            "review_component_count": sum(
                item["outcome"] == "mixed_requires_review" for item in changes
            ),
            "rejected_component_count": sum(
                item["outcome"] == "reject_no_learnable_core" for item in changes
            ),
            "candidate_learnability_manifest_sha256": sha256_file(candidate_manifest),
            "computation": {
                "image_decodes": image_decodes,
                "mesh_loads": int(mesh is not None),
                "gpu_renders": 0,
                "global_surface_repaints": 0,
                "learned_matches": 0,
            },
            "protected_parent_files": audit["protected_parent_files"],
        }
        atomic_write_json(self.run_root / "summary.json", summary)
        from .quality_diagnostics import build_quality_diagnostics

        build_quality_diagnostics(self.configuration, run_name=self.run_name)
        self.progress.update(
            stage="spatial_quality_complete",
            completed=len(parent_paths),
            total=len(parent_paths),
            status="complete",
        )
        return self.run_root / "summary.json"
