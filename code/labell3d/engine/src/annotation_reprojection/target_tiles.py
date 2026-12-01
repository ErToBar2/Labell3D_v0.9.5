from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from .camera import project_world_injective, world_to_camera
from .implicit_renderer import ImplicitPaintRender
from .models import Camera

# Module parameters. Explicit configuration overrides take precedence.
TARGET_TILES_DEFAULT_TILE_SIZE = 1024
TARGET_TILES_DEFAULT_PADDING_PX = 32
TARGET_TILES_DEFAULT_NEAR_M = 0.05
TARGET_TILES_DEFAULT_FAR_M = 500.0
TARGET_TILES_DEFAULT_DISTORTION_SAFETY = 4.0



@dataclass(frozen=True)
class TilePlan:
    core_roi_xyxy: tuple[int, int, int, int]
    render_roi_xyxy: tuple[int, int, int, int]
    region_ids: tuple[str, ...]
    legacy_full_frame_fallback: bool = False


@dataclass(frozen=True)
class RegionRaster:
    region_id: str
    roi_xyxy: tuple[int, int, int, int]
    visible_mask: np.ndarray
    projected_mask: np.ndarray
    visible_primitive_id: np.ndarray
    visible_barycentric: np.ndarray


def combined_world_bounds(
    records: list[dict[str, Any]], aliases: dict[str, str]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    collected: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for record in records:
        bounds = record.get("world_bounds", [[], []])
        if not bounds[0]:
            continue
        raw = record["label"]["region_id"]
        collected[aliases.get(raw, raw)].append(
            (np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64))
        )
    return {
        region_id: (
            np.min(np.asarray([item[0] for item in values]), axis=0),
            np.max(np.asarray([item[1] for item in values]), axis=0),
        )
        for region_id, values in collected.items()
    }


def plan_camera_tiles(
    camera: Camera,
    bounds: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    tile_size: int = TARGET_TILES_DEFAULT_TILE_SIZE,
    padding_px: int = TARGET_TILES_DEFAULT_PADDING_PX,
    near_m: float = TARGET_TILES_DEFAULT_NEAR_M,
    far_m: float = TARGET_TILES_DEFAULT_FAR_M,
    distortion_safety: float = TARGET_TILES_DEFAULT_DISTORTION_SAFETY,
) -> tuple[TilePlan, ...]:
    if tile_size <= 0 or padding_px < 0:
        raise ValueError("tile dimensions must be positive")
    tile_regions: dict[tuple[int, int], set[str]] = defaultdict(set)
    uncertain_regions: set[str] = set()
    for region_id, (minimum, maximum) in sorted(bounds.items()):
        center = 0.5 * (minimum + maximum)
        radius = 0.5 * float(np.linalg.norm(maximum - minimum))
        camera_center = world_to_camera(center[None, :], camera)[0]
        depth = float(camera_center[2])
        if depth + radius < near_m or depth - radius > far_m:
            continue
        if depth - radius <= near_m:
            uncertain_regions.add(region_id)
            continue
        pixel, _ = project_world_injective(center[None, :], camera)
        if not np.all(np.isfinite(pixel)):
            uncertain_regions.add(region_id)
            continue
        radius_px = (
            max(abs(camera.fx), abs(camera.fy))
            * radius
            / max(depth - radius, near_m)
            * distortion_safety
            + padding_px
        )
        x0 = max(0, int(np.floor(pixel[0, 0] - radius_px)))
        y0 = max(0, int(np.floor(pixel[0, 1] - radius_px)))
        x1 = min(camera.width, int(np.ceil(pixel[0, 0] + radius_px)) + 1)
        y1 = min(camera.height, int(np.ceil(pixel[0, 1] + radius_px)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        for tile_y in range(y0 // tile_size, (y1 - 1) // tile_size + 1):
            for tile_x in range(x0 // tile_size, (x1 - 1) // tile_size + 1):
                tile_regions[(tile_x, tile_y)].add(region_id)
    if uncertain_regions:
        return (
            TilePlan(
                core_roi_xyxy=(0, 0, camera.width, camera.height),
                render_roi_xyxy=(0, 0, camera.width, camera.height),
                region_ids=tuple(sorted(set(bounds) | uncertain_regions)),
                legacy_full_frame_fallback=True,
            ),
        )
    output: list[TilePlan] = []
    for (tile_x, tile_y), region_ids in sorted(tile_regions.items(), key=lambda item: (item[0][1], item[0][0])):
        core_x0 = tile_x * tile_size
        core_y0 = tile_y * tile_size
        core_x1 = min(camera.width, core_x0 + tile_size)
        core_y1 = min(camera.height, core_y0 + tile_size)
        render = (
            max(0, core_x0 - padding_px),
            max(0, core_y0 - padding_px),
            min(camera.width, core_x1 + padding_px),
            min(camera.height, core_y1 + padding_px),
        )
        output.append(
            TilePlan(
                core_roi_xyxy=(core_x0, core_y0, core_x1, core_y1),
                render_roi_xyxy=render,
                region_ids=tuple(sorted(region_ids)),
            )
        )
    return tuple(output)


def assemble_region_rasters(
    plans_and_renders: list[tuple[TilePlan, ImplicitPaintRender]],
    numeric_region_ids: dict[str, int],
) -> dict[str, RegionRaster]:
    # Do not compare every region ID with every pixel.  A full 5280x3956
    # fallback frame with a few hundred regions made that O(regions*pixels)
    # loop the dominant production cost (~25 s/camera on Hermalle).  Scan each
    # ID attachment once, sort only its non-zero pixels by ID, then append one
    # deterministic group per region.  This is O(pixels + painted_pixels log
    # painted_pixels) and preserves the exact same pixel/primitive/barycentric
    # values as the former implementation.
    collected: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
        lambda: defaultdict(list)
    )
    inverse_numeric = {value: key for key, value in numeric_region_ids.items()}
    maximum_numeric = max(inverse_numeric, default=0)
    known_numeric = np.zeros(maximum_numeric + 1, dtype=np.bool_)
    if inverse_numeric:
        known_numeric[np.fromiter(inverse_numeric, dtype=np.int64)] = True

    def append_groups(
        region_image: np.ndarray,
        *,
        core_x0: int,
        core_y0: int,
        prefix: str,
        primitive_image: np.ndarray | None = None,
        barycentric_image: np.ndarray | None = None,
    ) -> None:
        flat_regions = np.asarray(region_image).reshape(-1)
        nonzero = np.flatnonzero(flat_regions)
        if not len(nonzero):
            return
        values = flat_regions[nonzero].astype(np.uint32, copy=False)
        within_range = values <= maximum_numeric
        valid = np.zeros(len(values), dtype=np.bool_)
        valid[within_range] = known_numeric[values[within_range]]
        if not np.all(valid):
            nonzero = nonzero[valid]
            values = values[valid]
        if not len(nonzero):
            return
        order = np.argsort(values, kind="stable")
        ordered_values = values[order]
        ordered_pixels = nonzero[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ordered_values)) + 1]
        ends = np.r_[starts[1:], len(ordered_values)]
        width = int(region_image.shape[1])
        primitive_flat = (
            np.asarray(primitive_image).reshape(-1) if primitive_image is not None else None
        )
        barycentric_flat = (
            np.asarray(barycentric_image).reshape(-1, 3)
            if barycentric_image is not None
            else None
        )
        for start, end in zip(starts, ends, strict=True):
            numeric = int(ordered_values[start])
            region_id = inverse_numeric[numeric]
            pixel_indices = ordered_pixels[start:end]
            local_y, local_x = np.divmod(pixel_indices, width)
            values_for_region = collected[region_id]
            values_for_region[f"{prefix}_x"].append(
                local_x.astype(np.int32, copy=False) + core_x0
            )
            values_for_region[f"{prefix}_y"].append(
                local_y.astype(np.int32, copy=False) + core_y0
            )
            if primitive_flat is not None and barycentric_flat is not None:
                values_for_region["primitive"].append(
                    primitive_flat[pixel_indices].astype(np.uint32, copy=False)
                )
                values_for_region["barycentric"].append(
                    barycentric_flat[pixel_indices].astype(np.float32, copy=False)
                )

    for plan, rendered in plans_and_renders:
        rx0, ry0, rx1, ry1 = rendered.roi_xyxy
        cx0, cy0, cx1, cy1 = plan.core_roi_xyxy
        intersection_x0 = max(cx0, rx0)
        intersection_y0 = max(cy0, ry0)
        intersection_x1 = min(cx1, rx1)
        intersection_y1 = min(cy1, ry1)
        if intersection_x1 <= intersection_x0 or intersection_y1 <= intersection_y0:
            continue
        local = (
            intersection_x0 - rx0,
            intersection_y0 - ry0,
            intersection_x1 - rx0,
            intersection_y1 - ry0,
        )
        lx0, ly0, lx1, ly1 = local
        visible_core = rendered.region_id[ly0:ly1, lx0:lx1]
        projected_core = rendered.projected_region_id[ly0:ly1, lx0:lx1]
        primitive_core = rendered.primitive_id[ly0:ly1, lx0:lx1]
        barycentric_core = rendered.barycentric[ly0:ly1, lx0:lx1]
        append_groups(
            visible_core,
            core_x0=intersection_x0,
            core_y0=intersection_y0,
            prefix="visible",
            primitive_image=primitive_core,
            barycentric_image=barycentric_core,
        )
        append_groups(
            projected_core,
            core_x0=intersection_x0,
            core_y0=intersection_y0,
            prefix="projected",
        )
    output: dict[str, RegionRaster] = {}
    for region_id, values in sorted(collected.items()):
        if not values.get("visible_x") and not values.get("projected_x"):
            continue
        visible_x = np.concatenate(values.get("visible_x", [np.empty(0, np.int32)]))
        visible_y = np.concatenate(values.get("visible_y", [np.empty(0, np.int32)]))
        projected_x = np.concatenate(values.get("projected_x", [np.empty(0, np.int32)]))
        projected_y = np.concatenate(values.get("projected_y", [np.empty(0, np.int32)]))
        all_x = np.concatenate((visible_x, projected_x))
        all_y = np.concatenate((visible_y, projected_y))
        x0, x1 = int(all_x.min()), int(all_x.max()) + 1
        y0, y1 = int(all_y.min()), int(all_y.max()) + 1
        shape = (y1 - y0, x1 - x0)
        visible = np.zeros(shape, dtype=bool)
        projected = np.zeros(shape, dtype=bool)
        primitive = np.zeros(shape, dtype=np.uint32)
        barycentric = np.zeros(shape + (3,), dtype=np.float32)
        if len(visible_x):
            local_x, local_y = visible_x - x0, visible_y - y0
            visible[local_y, local_x] = True
            primitive[local_y, local_x] = np.concatenate(values["primitive"])
            barycentric[local_y, local_x] = np.concatenate(values["barycentric"])
        if len(projected_x):
            projected[projected_y - y0, projected_x - x0] = True
        output[region_id] = RegionRaster(
            region_id=region_id,
            roi_xyxy=(x0, y0, x1, y1),
            visible_mask=visible,
            projected_mask=projected,
            visible_primitive_id=primitive,
            visible_barycentric=barycentric,
        )
    return output
