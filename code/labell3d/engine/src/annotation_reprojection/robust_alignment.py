from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .models import AlignmentResult, Camera

# Sampling and execution defaults.
ROBUST_ALIGNMENT_PARAM_IMAGE_EDGES_INTEGER_LIMIT = 50
ROBUST_ALIGNMENT_PARAM_IMAGE_EDGES_INTEGER_LIMIT_2 = 140
ROBUST_ALIGNMENT_PARAM_ALIGN_INTEGER_LIMIT = 64
ROBUST_ALIGNMENT_PARAM_ALIGN_INTEGER_LIMIT_2 = 6


# Sampling and execution defaults.
ROBUST_ALIGNMENT_PARAM_RENDER_EDGES_THRESHOLD = 0.02


# Module parameters. Explicit configuration overrides take precedence.
ROBUST_ALIGNMENT_RENDER_EDGES_DX_THRESHOLD = 0.94
ROBUST_ALIGNMENT_RENDER_EDGES_DY_THRESHOLD = 0.94
ROBUST_ALIGNMENT_ALIGN_DISTANCE_SETTING = 3
ROBUST_ALIGNMENT_ALIGN_MAX_ABS_NP_DEGREES_YAW_ABS_NP_DEGREES_PITCH_THRESHOLD = 1e-09
ROBUST_ALIGNMENT_RENDER_EDGES_THRESHOLD_SETTING = 92
ROBUST_ALIGNMENT_EVALUATE_NP_COUNT_NONZERO_VALID_THRESHOLD = 0.8



def _rotation_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rotation_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def apply_angular_correction(camera: Camera, yaw_rad: float, pitch_rad: float) -> tuple[Camera, np.ndarray]:
    delta = _rotation_x(pitch_rad) @ _rotation_y(yaw_rad)
    corrected = replace(camera, world_to_camera_rotation=delta @ camera.world_to_camera_rotation)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = delta
    return corrected, matrix


def _render_edges(gbuffer: Any) -> np.ndarray:
    occupied = np.asarray(gbuffer.primitive_id) > 0
    kernel = np.ones((3, 3), dtype=np.uint8)
    silhouette = cv2.morphologyEx(occupied.astype(np.uint8), cv2.MORPH_GRADIENT, kernel) > 0
    depth = np.asarray(gbuffer.linear_depth, dtype=np.float32)
    valid_depth = depth[occupied & np.isfinite(depth)]
    depth_edges = np.zeros_like(occupied)
    if len(valid_depth):
        safe = np.where(occupied & np.isfinite(depth), depth, float(np.median(valid_depth)))
        gradient = np.hypot(cv2.Sobel(safe, cv2.CV_32F, 1, 0), cv2.Sobel(safe, cv2.CV_32F, 0, 1))
        threshold = max(ROBUST_ALIGNMENT_PARAM_RENDER_EDGES_THRESHOLD, float(np.percentile(gradient[occupied], ROBUST_ALIGNMENT_RENDER_EDGES_THRESHOLD_SETTING)))
        depth_edges = gradient >= threshold
    normals = np.asarray(gbuffer.world_normal, dtype=np.float32)
    normal_edges = np.zeros_like(occupied)
    if normals.ndim == 3:
        dx = np.sum(normals[:, 1:] * normals[:, :-1], axis=2)
        dy = np.sum(normals[1:] * normals[:-1], axis=2)
        normal_edges[:, 1:] |= dx < ROBUST_ALIGNMENT_RENDER_EDGES_DX_THRESHOLD
        normal_edges[1:] |= dy < ROBUST_ALIGNMENT_RENDER_EDGES_DY_THRESHOLD
    return (silhouette | (depth_edges & occupied) | (normal_edges & occupied)).astype(np.uint8)


def _image_edges(path: Path, size: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"image cannot be decoded: {path}")
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return cv2.Canny(resized, ROBUST_ALIGNMENT_PARAM_IMAGE_EDGES_INTEGER_LIMIT, ROBUST_ALIGNMENT_PARAM_IMAGE_EDGES_INTEGER_LIMIT_2) > 0


class StructuralEdgeAlignmentProvider:
    """Bounded, cached pose refinement from structural edge agreement."""

    provider_id = "camera_alignment_v2"

    def __init__(self, renderer: Any, settings: dict[str, Any]):
        self.renderer = renderer
        self.settings = settings

    def align(self, camera: Camera) -> AlignmentResult:
        if camera.image_path is None:
            return AlignmentResult(camera, np.eye(4), "alignment_unresolved", {"reason": "image_unavailable"})
        divisor = int(self.settings["low_resolution_divisor"])
        width = max(ROBUST_ALIGNMENT_PARAM_ALIGN_INTEGER_LIMIT, int(round(camera.width / divisor)))
        height = max(ROBUST_ALIGNMENT_PARAM_ALIGN_INTEGER_LIMIT, int(round(camera.height / divisor)))
        scaled = replace(
            camera, width=width, height=height,
            fx=camera.fx / divisor, fy=camera.fy / divisor,
            cx=camera.cx / divisor, cy=camera.cy / divisor, skew=camera.skew / divisor,
        )
        gbuffer, render_diagnostics = self.renderer.render_roi(scaled, (0, 0, width, height))
        rendered = _render_edges(gbuffer)
        image_edges = _image_edges(camera.image_path, (width, height))
        edge_count = int(np.count_nonzero(rendered))
        coverage = edge_count / max(1, rendered.size)
        if coverage < float(self.settings["minimum_edge_coverage"]):
            return AlignmentResult(camera, np.eye(4), "alignment_unresolved", {
                "reason": "insufficient_structural_edge_coverage", "edge_coverage": coverage,
                "render": render_diagnostics,
            })
        distance = cv2.distanceTransform((~image_edges).astype(np.uint8), cv2.DIST_L2, ROBUST_ALIGNMENT_ALIGN_DISTANCE_SETTING)
        limit_deg = float(self.settings["maximum_rotation_degrees"])
        max_x = max(1, int(np.ceil(np.deg2rad(limit_deg) * scaled.fx)))
        max_y = max(1, int(np.ceil(np.deg2rad(limit_deg) * scaled.fy)))
        ys, xs = np.nonzero(rendered)
        candidates: list[tuple[float, int, int]] = []

        def evaluate(dx: int, dy: int) -> None:
            xx, yy = xs + dx, ys + dy
            valid = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
            if np.count_nonzero(valid) < edge_count * ROBUST_ALIGNMENT_EVALUATE_NP_COUNT_NONZERO_VALID_THRESHOLD:
                return
            objective = float(np.mean(np.exp(-distance[yy[valid], xx[valid]] / 2.0)))
            candidates.append((objective, dx, dy))
        step_x, step_y = max(1, max_x // ROBUST_ALIGNMENT_PARAM_ALIGN_INTEGER_LIMIT_2), max(1, max_y // ROBUST_ALIGNMENT_PARAM_ALIGN_INTEGER_LIMIT_2)
        for dy in range(-max_y, max_y + 1, step_y):
            for dx in range(-max_x, max_x + 1, step_x):
                evaluate(dx, dy)
        if not candidates:
            return AlignmentResult(camera, np.eye(4), "alignment_unresolved", {"reason": "edge_search_empty"})
        coarse = max(candidates, key=lambda item: (item[0], -abs(item[1])-abs(item[2])))
        existing_shifts = {(item[1], item[2]) for item in candidates}
        for dy in range(max(-max_y, coarse[2]-step_y), min(max_y, coarse[2]+step_y)+1):
            for dx in range(max(-max_x, coarse[1]-step_x), min(max_x, coarse[1]+step_x)+1):
                if (dx, dy) not in existing_shifts:
                    evaluate(dx, dy)
        if (0, 0) not in {(item[1], item[2]) for item in candidates}:
            evaluate(0, 0)
        ranked = sorted(candidates, key=lambda item: (-item[0], abs(item[1]) + abs(item[2]), item[1], item[2]))
        baseline = next((value for value in candidates if value[1:] == (0, 0)), (0.0, 0, 0))
        best = ranked[0]
        nonlocal_second = next(
            (item for item in ranked[1:] if abs(item[1] - best[1]) + abs(item[2] - best[2]) > 1),
            ranked[-1],
        )
        improvement = best[0] - baseline[0]
        uniqueness = best[0] - nonlocal_second[0]
        diagnostics = {
            "edge_coverage": coverage,
            "objective_before": baseline[0], "objective_after": best[0],
            "objective_improvement": improvement, "uniqueness_margin": uniqueness,
            "shift_low_resolution_px": [best[1], best[2]],
            "render": render_diagnostics,
        }
        if (
            improvement < float(self.settings["minimum_objective_improvement"])
            or uniqueness < float(self.settings["minimum_uniqueness_margin"])
        ):
            return AlignmentResult(camera, np.eye(4), "alignment_unresolved", diagnostics)
        yaw = float(best[1] / scaled.fx)
        pitch = float(-best[2] / scaled.fy)
        if max(abs(np.degrees(yaw)), abs(np.degrees(pitch))) > limit_deg + ROBUST_ALIGNMENT_ALIGN_MAX_ABS_NP_DEGREES_YAW_ABS_NP_DEGREES_PITCH_THRESHOLD:
            return AlignmentResult(camera, np.eye(4), "alignment_unresolved", {**diagnostics, "reason": "bounded_pose_limit"})
        corrected, matrix = apply_angular_correction(camera, yaw, pitch)
        diagnostics.update({
            "rotation_degrees": [float(np.degrees(pitch)), float(np.degrees(yaw)), 0.0],
            "translation_m": [0.0, 0.0, 0.0], "refinement_applied": True,
        })
        return AlignmentResult(corrected, matrix, "corrected_high_confidence", diagnostics)
