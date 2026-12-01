from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

# Sampling and execution defaults.
METRICS_PARAM_PREPARE_APPEARANCE_CACHE_KSIZE = 3


# Sampling and execution defaults.
METRICS_PARAM_PREPARE_APPEARANCE_CACHE_SAMPLING_SCHEDULE = (0.0, 1.0, 2.0)
METRICS_PARAM_GEOMETRY_METRICS_AREA_SCALE = 1e-09
METRICS_PARAM_GEOMETRY_METRICS_NUMERICAL_CONTROL = 1e-09


# Module parameters. Explicit configuration overrides take precedence.
METRICS_DEFAULT_MINIMUM_PIXELS = 1
METRICS_DEFAULT_OFFSET_XY = 0
METRICS_APPEARANCE_METRICS_CACHED_DISTANCE_SETTING = 5
METRICS_SURFACE_GRADIENT_RETENTION_NP_COUNT_NONZERO_VALID_THRESHOLD = 4
METRICS_SURFACE_GRADIENT_RETENTION_RATIOS_SETTING = 2.0
METRICS_DEFAULT_CONNECTIVITY = 8
METRICS_TRANSVERSE_WIDTH_P20_DISTANCE_SETTING = 5
METRICS_SURFACE_GRADIENT_RETENTION_SOURCE_THRESHOLD = 1e-06
METRICS_TRANSVERSE_WIDTH_P20_DISTANCE_THRESHOLD = 1e-06
METRICS_TRANSVERSE_WIDTH_P20_QUANTILE_SETTING = 0.2
METRICS_APPEARANCE_METRICS_CACHED_DISTANCE_THRESHOLD = 1e-06
METRICS_DEFAULT_INCIDENCE_P10 = 0.1
METRICS_DEFAULT_INCIDENCE_P25 = 0.25
METRICS_DEFAULT_HIGHLIGHT_FRACTION = 0.96
METRICS_DEFAULT_DARK_FRACTION = 0.04
METRICS_DEFAULT_LUMINANCE_RANGE = 0.95
METRICS_DEFAULT_LUMINANCE_RANGE_2 = 0.05
METRICS_DEFAULT_LOW_INCIDENCE_FRACTION = 0.1
METRICS_APPEARANCE_METRICS_CACHED_DILATED_SETTING = 7
METRICS_DEFAULT_PROFILE_CONTRAST_SUPPORT = 0.02
METRICS_TRANSVERSE_WIDTH_P20_DISTANCE_THRESHOLD_2 = 3
METRICS_APPEARANCE_METRICS_CACHED_DISTANCE_THRESHOLD_2 = 3



@dataclass(frozen=True)
class ImageAppearanceCache:
    luminance: np.ndarray
    gradient: np.ndarray
    multiscale_gradients: tuple[np.ndarray, ...]


def prepare_appearance_cache(image_rgb: np.ndarray) -> ImageAppearanceCache:
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("image must be RGB")
    values = image[..., :3].astype(np.float32) / 255.0
    luminance = 0.2126 * values[..., 0] + 0.7152 * values[..., 1] + 0.0722 * values[..., 2]
    gradients: list[np.ndarray] = []
    for sigma in METRICS_PARAM_PREPARE_APPEARANCE_CACHE_SAMPLING_SCHEDULE:
        level = luminance if sigma == 0 else cv2.GaussianBlur(luminance, (0, 0), sigma)
        lx = cv2.Sobel(level, cv2.CV_32F, 1, 0, ksize=METRICS_PARAM_PREPARE_APPEARANCE_CACHE_KSIZE)
        ly = cv2.Sobel(level, cv2.CV_32F, 0, 1, ksize=METRICS_PARAM_PREPARE_APPEARANCE_CACHE_KSIZE)
        gradients.append(np.sqrt(lx * lx + ly * ly))
    return ImageAppearanceCache(
        luminance=luminance,
        gradient=gradients[0],
        multiscale_gradients=tuple(gradients),
    )


def connected_component_masks(mask: np.ndarray, *, minimum_pixels: int = METRICS_DEFAULT_MINIMUM_PIXELS) -> tuple[np.ndarray, ...]:
    values = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(values, connectivity=METRICS_DEFAULT_CONNECTIVITY)
    components = [
        labels == component
        for component in range(1, count)
        if int(stats[component, cv2.CC_STAT_AREA]) >= minimum_pixels
    ]
    components.sort(key=lambda value: (-int(value.sum()), np.flatnonzero(value)[0]))
    return tuple(components)


def _principal_extents(mask: np.ndarray) -> tuple[float, float]:
    points = np.column_stack(np.nonzero(mask))[:, ::-1].astype(np.float64)
    if len(points) < 2:
        return (1.0 if len(points) else 0.0, 1.0 if len(points) else 0.0)
    centered = points - points.mean(axis=0)
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ basis.T
    extents = np.ptp(projected, axis=0) + 1.0
    ordered = sorted((float(extents[0]), float(extents[1])), reverse=True)
    return ordered[0], ordered[1]


def transverse_width_p20(mask: np.ndarray) -> float:
    values = np.asarray(mask, dtype=np.uint8)
    if not values.any():
        return 0.0
    # A component may fill its tightly assembled ROI. OpenCV needs at least one
    # zero-valued background seed; otherwise it returns FLT_MAX and the width
    # percentile overflows to NaN.
    padded = np.pad(values, 1, mode="constant", constant_values=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, METRICS_TRANSVERSE_WIDTH_P20_DISTANCE_SETTING)[1:-1, 1:-1]
    ridge = (distance >= cv2.dilate(distance, np.ones((METRICS_TRANSVERSE_WIDTH_P20_DISTANCE_THRESHOLD_2, METRICS_TRANSVERSE_WIDTH_P20_DISTANCE_THRESHOLD_2), np.uint8)) - METRICS_TRANSVERSE_WIDTH_P20_DISTANCE_THRESHOLD) & (distance > 0)
    widths = 2.0 * distance[ridge].astype(np.float64)
    widths = widths[np.isfinite(widths)]
    return float(np.quantile(widths, METRICS_TRANSVERSE_WIDTH_P20_QUANTILE_SETTING)) if len(widths) else 0.0


def geometry_metrics(
    mask: np.ndarray,
    *,
    projected_unoccluded_pixels: int | None = None,
    projected_unclipped_pixels: int | None = None,
    incidence_values: np.ndarray | None = None,
    normal_values: np.ndarray | None = None,
    source_transverse_width_px: float | None = None,
    source_area_px: float | None = None,
    source_long_axis_px: float | None = None,
    source_short_axis_px: float | None = None,
    surface_area_m2: float | None = None,
    image_shape: tuple[int, int] | None = None,
    offset_xy: tuple[int, int] = (METRICS_DEFAULT_OFFSET_XY, METRICS_DEFAULT_OFFSET_XY),
) -> dict[str, float]:
    values = np.asarray(mask, dtype=np.bool_)
    height, width = image_shape or values.shape
    ys, xs = np.nonzero(values)
    xs = xs + int(offset_xy[0])
    ys = ys + int(offset_xy[1])
    pixels = int(len(xs))
    if pixels:
        minimum_x, maximum_x = int(xs.min()), int(xs.max())
        minimum_y, maximum_y = int(ys.min()), int(ys.max())
        border = float(min(minimum_x, minimum_y, width - 1 - maximum_x, height - 1 - maximum_y))
    else:
        minimum_x = minimum_y = maximum_x = maximum_y = 0
        border = 0.0
    long_axis, short_axis = _principal_extents(values)
    transverse = transverse_width_p20(values)
    unoccluded = projected_unoccluded_pixels if projected_unoccluded_pixels is not None else pixels
    unclipped = projected_unclipped_pixels if projected_unclipped_pixels is not None else max(unoccluded, pixels)
    incidence = np.asarray(incidence_values if incidence_values is not None else [], dtype=np.float64)
    incidence = incidence[np.isfinite(incidence)]
    source_width = float(source_transverse_width_px or transverse or 1.0)
    source_area = float(source_area_px or pixels or 1.0)
    source_long = float(source_long_axis_px or long_axis or 1.0)
    source_short = float(source_short_axis_px or short_axis or 1.0)
    area_scale = np.sqrt(max(pixels, 1) / max(source_area, METRICS_PARAM_GEOMETRY_METRICS_AREA_SCALE))
    normals = np.asarray(normal_values if normal_values is not None else [], dtype=np.float64).reshape(-1, 3)
    normal_lengths = np.linalg.norm(normals, axis=1) if len(normals) else np.asarray([])
    normals = normals[normal_lengths > 1e-8]
    if len(normals):
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        normal_dispersion = 1.0 - float(np.linalg.norm(np.mean(normals, axis=0)))
    else:
        normal_dispersion = 1.0
    visible_fraction = float(pixels / unoccluded) if unoccluded else 0.0
    visible_surface_area = float(surface_area_m2 or 0.0) * visible_fraction
    return {
        "visible_pixels": float(pixels),
        "projected_extent_px": float(max(long_axis, short_axis)),
        "projected_long_axis_px": float(long_axis),
        "projected_short_axis_px": float(short_axis),
        "transverse_width_p20_px": transverse,
        "source_relative_transverse_width": transverse / source_width,
        "source_relative_projected_area": pixels / source_area,
        "source_relative_long_axis": long_axis / source_long,
        "source_relative_short_axis": short_axis / source_short,
        "principal_foreshortening_long": (long_axis / source_long) / max(area_scale, METRICS_PARAM_GEOMETRY_METRICS_NUMERICAL_CONTROL),
        "principal_foreshortening_short": (short_axis / source_short) / max(area_scale, METRICS_PARAM_GEOMETRY_METRICS_NUMERICAL_CONTROL),
        "visible_fraction": visible_fraction,
        "clipped_fraction": float(max(0, unclipped - unoccluded) / unclipped) if unclipped else 1.0,
        "border_clearance_px": border,
        "incidence_mean": float(np.mean(incidence)) if len(incidence) else 0.0,
        "incidence_p10": float(np.quantile(incidence, METRICS_DEFAULT_INCIDENCE_P10)) if len(incidence) else 0.0,
        "incidence_p25": float(np.quantile(incidence, METRICS_DEFAULT_INCIDENCE_P25)) if len(incidence) else 0.0,
        "low_incidence_fraction": float(np.mean(incidence < METRICS_DEFAULT_LOW_INCIDENCE_FRACTION)) if len(incidence) else 1.0,
        "normal_dispersion": normal_dispersion,
        "surface_area_m2": float(surface_area_m2 or 0.0),
        "visible_surface_area_m2": visible_surface_area,
        "gsd_m_per_px": float(np.sqrt(visible_surface_area / pixels)) if pixels and visible_surface_area > 0 else 0.0,
        "bbox_min_x": float(minimum_x), "bbox_min_y": float(minimum_y),
        "bbox_max_x": float(maximum_x), "bbox_max_y": float(maximum_y),
    }


def appearance_metrics(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    gradient_retention: float | None = None,
) -> dict[str, float]:
    return appearance_metrics_cached(
        prepare_appearance_cache(image_rgb), mask, gradient_retention=gradient_retention
    )


def appearance_metrics_cached(
    cache: ImageAppearanceCache,
    mask: np.ndarray,
    *,
    gradient_retention: float | None = None,
    offset_xy: tuple[int, int] = (METRICS_DEFAULT_OFFSET_XY, METRICS_DEFAULT_OFFSET_XY),
) -> dict[str, float]:
    region = np.asarray(mask, dtype=np.bool_)
    x0, y0 = (int(value) for value in offset_xy)
    if region.shape == cache.luminance.shape and (x0, y0) == (0, 0):
        luminance = cache.luminance
        gradient = cache.gradient
        multiscale = cache.multiscale_gradients
    else:
        y1, x1 = y0 + region.shape[0], x0 + region.shape[1]
        luminance = cache.luminance[y0:y1, x0:x1]
        gradient = cache.gradient[y0:y1, x0:x1]
        multiscale = tuple(level[y0:y1, x0:x1] for level in cache.multiscale_gradients)
    if not region.any():
        return {
            "highlight_fraction": 1.0, "dark_fraction": 1.0,
            "luminance_range": 0.0, "multiscale_sharpness": 0.0,
            "annulus_contrast": 0.0, "profile_contrast_support": 0.0,
            "gradient_retention": 0.0,
        }
    dilated = cv2.dilate(region.astype(np.uint8), np.ones((METRICS_APPEARANCE_METRICS_CACHED_DILATED_SETTING, METRICS_APPEARANCE_METRICS_CACHED_DILATED_SETTING), np.uint8)).astype(bool)
    annulus = dilated & ~region
    interior = luminance[region]
    sharpness_levels = [float(np.mean(level[region])) for level in multiscale]
    annulus_mean = float(np.mean(luminance[annulus])) if annulus.any() else float(np.mean(interior))
    distance = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, METRICS_APPEARANCE_METRICS_CACHED_DISTANCE_SETTING)
    ridge = (distance >= cv2.dilate(distance, np.ones((METRICS_APPEARANCE_METRICS_CACHED_DISTANCE_THRESHOLD_2, METRICS_APPEARANCE_METRICS_CACHED_DISTANCE_THRESHOLD_2), np.uint8)) - METRICS_APPEARANCE_METRICS_CACHED_DISTANCE_THRESHOLD) & region
    ridge_points = np.column_stack(np.nonzero(ridge))
    profile_support: list[float] = []
    for y, x in ridge_points[:: max(1, len(ridge_points)//128)]:
        y0, y1 = max(0, y-3), min(region.shape[0], y+4)
        x0, x1 = max(0, x-3), min(region.shape[1], x+4)
        local_inside = region[y0:y1, x0:x1]
        local_annulus = annulus[y0:y1, x0:x1]
        if local_inside.any() and local_annulus.any():
            contrast = abs(
                float(np.mean(luminance[y0:y1, x0:x1][local_inside]))
                - float(np.mean(luminance[y0:y1, x0:x1][local_annulus]))
            )
            profile_support.append(contrast)
    return {
        "highlight_fraction": float(np.mean(interior >= METRICS_DEFAULT_HIGHLIGHT_FRACTION)),
        "dark_fraction": float(np.mean(interior <= METRICS_DEFAULT_DARK_FRACTION)),
        "luminance_range": float(np.quantile(interior, METRICS_DEFAULT_LUMINANCE_RANGE) - np.quantile(interior, METRICS_DEFAULT_LUMINANCE_RANGE_2)),
        "multiscale_sharpness": float(np.mean(sharpness_levels)),
        "annulus_contrast": abs(float(np.mean(interior)) - annulus_mean),
        "profile_contrast_support": float(np.mean(np.asarray(profile_support) >= METRICS_DEFAULT_PROFILE_CONTRAST_SUPPORT)) if profile_support else 0.0,
        "interior_gradient_mean": float(np.mean(gradient[region])),
        "gradient_retention": float(gradient_retention if gradient_retention is not None else 0.0),
    }


def surface_gradient_retention(source_gradients: np.ndarray, target_gradients: np.ndarray) -> float:
    source = np.asarray(source_gradients, dtype=np.float64).reshape(-1)
    target = np.asarray(target_gradients, dtype=np.float64).reshape(-1)
    valid = np.isfinite(source) & np.isfinite(target) & (source > METRICS_SURFACE_GRADIENT_RETENTION_SOURCE_THRESHOLD)
    if np.count_nonzero(valid) < METRICS_SURFACE_GRADIENT_RETENTION_NP_COUNT_NONZERO_VALID_THRESHOLD:
        return 0.0
    ratios = np.clip(target[valid] / source[valid], 0.0, METRICS_SURFACE_GRADIENT_RETENTION_RATIOS_SETTING)
    return float(np.median(ratios))
