from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

import numpy as np

from .models import Camera

# Sampling and execution defaults.
TRAJECTORY_PARAM_OPTICAL_AXIS_WORLD_NUMERICAL_CONTROL = 1e-12


# Module parameters. Explicit configuration overrides take precedence.
TRAJECTORY_DEFAULT_COUNT = 5
TRAJECTORY_FIND_TEMPORAL_HOLES_LEN_NEARBY_THRESHOLD = 2
TRAJECTORY_DEFAULT_LOGICAL_VISIBLE_PIXELS = 0
TRAJECTORY_DEFAULT_FRAGMENTATION_CONFLICT = False



_TIMESTAMP = re.compile(r"DJI_(\d{14})_")


@dataclass(frozen=True)
class TrajectoryIndex:
    segment_by_camera: dict[str, int]
    position_by_camera: dict[str, int]
    cameras_by_segment: dict[int, tuple[str, ...]]
    break_reasons: tuple[dict[str, Any], ...]

    def neighbors(self, camera_id: str, count: int = TRAJECTORY_DEFAULT_COUNT) -> tuple[str, ...]:
        segment = self.segment_by_camera[camera_id]
        values = self.cameras_by_segment[segment]
        position = values.index(camera_id)
        before = values[max(0, position - count):position]
        after = values[position + 1:position + count + 1]
        return tuple(before + after)


def camera_timestamp(camera_id: str) -> datetime | None:
    match = _TIMESTAMP.search(camera_id)
    return datetime.strptime(match.group(1), "%Y%m%d%H%M%S") if match else None


def optical_axis_world(camera: Camera) -> np.ndarray:
    axis = np.asarray(camera.world_to_camera_rotation[2], dtype=np.float64)
    return axis / max(float(np.linalg.norm(axis)), TRAJECTORY_PARAM_OPTICAL_AXIS_WORLD_NUMERICAL_CONTROL)


def build_trajectory_index(cameras: Iterable[Camera], settings: dict[str, Any]) -> TrajectoryIndex:
    ordered = tuple(cameras)
    segment_by_camera: dict[str, int] = {}
    position_by_camera: dict[str, int] = {}
    groups: dict[int, list[str]] = {0: []}
    breaks: list[dict[str, Any]] = []
    segment = 0
    previous: Camera | None = None
    for position, camera in enumerate(ordered):
        reasons: list[str] = []
        if previous is not None:
            current_time = camera_timestamp(camera.camera_id)
            previous_time = camera_timestamp(previous.camera_id)
            if current_time is None or previous_time is None:
                reasons.append("timestamp_unavailable")
            elif abs((current_time - previous_time).total_seconds()) > float(settings["maximum_time_gap_seconds"]):
                reasons.append("time_gap")
            if float(np.linalg.norm(camera.center_world - previous.center_world)) > float(settings["maximum_position_gap_m"]):
                reasons.append("position_gap")
            dot = np.clip(float(np.dot(optical_axis_world(camera), optical_axis_world(previous))), -1.0, 1.0)
            if float(np.degrees(np.arccos(dot))) > float(settings["maximum_optical_axis_change_degrees"]):
                reasons.append("optical_axis_change")
        if previous is not None and reasons:
            breaks.append({
                "previous_camera_id": previous.camera_id,
                "camera_id": camera.camera_id,
                "reason_codes": reasons,
            })
            segment += 1
            groups[segment] = []
        segment_by_camera[camera.camera_id] = segment
        position_by_camera[camera.camera_id] = position
        groups[segment].append(camera.camera_id)
        previous = camera
    return TrajectoryIndex(
        segment_by_camera=segment_by_camera,
        position_by_camera=position_by_camera,
        cameras_by_segment={key: tuple(value) for key, value in groups.items()},
        break_reasons=tuple(breaks),
    )


def find_temporal_holes(
    trajectory: TrajectoryIndex,
    observations_by_camera: dict[str, dict[str, dict[str, Any]]],
    *,
    neighbor_count: int,
    meaningful_pixels: int,
) -> list[dict[str, Any]]:
    """Find missing/fragmented focal observations; never invent geometry."""
    all_regions = sorted({
        region_id for values in observations_by_camera.values() for region_id in values
    })
    result: list[dict[str, Any]] = []
    for camera_id in trajectory.position_by_camera:
        neighbor_ids = trajectory.neighbors(camera_id, neighbor_count)
        focal = observations_by_camera.get(camera_id, {})
        for region_id in all_regions:
            nearby = []
            for neighbor_id in neighbor_ids:
                value = observations_by_camera.get(neighbor_id, {}).get(region_id)
                if value and int(value.get("logical_visible_pixels", TRAJECTORY_DEFAULT_LOGICAL_VISIBLE_PIXELS)) >= meaningful_pixels:
                    nearby.append({
                        "camera_id": neighbor_id,
                        "relative_csv_offset": (
                            trajectory.position_by_camera[neighbor_id]
                            - trajectory.position_by_camera[camera_id]
                        ),
                        **value,
                    })
            if len(nearby) < TRAJECTORY_FIND_TEMPORAL_HOLES_LEN_NEARBY_THRESHOLD:
                continue
            current = focal.get(region_id)
            current_pixels = int(current.get("logical_visible_pixels", TRAJECTORY_DEFAULT_LOGICAL_VISIBLE_PIXELS)) if current else 0
            fragmented = bool(current and current.get("fragmentation_conflict", TRAJECTORY_DEFAULT_FRAGMENTATION_CONFLICT))
            if current_pixels >= meaningful_pixels and not fragmented:
                continue
            result.append({
                "camera_id": camera_id,
                "region_id": region_id,
                "reason_code": "temporal_fragmentation_conflict" if fragmented else "temporal_visibility_hole",
                "focal_visible_pixels": current_pixels,
                "supporting_neighbors": nearby,
                "action": "exact_region_specific_rerender_required",
            })
    return result
