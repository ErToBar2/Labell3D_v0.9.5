from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import project_world_physical
from .models import Camera, SurfacePaintFragment
from .surface_paint import triangulate_fragment

# Sampling and execution defaults.
SURFACE_SAMPLES_PARAM_GRADIENT_MAGNITUDE_KSIZE = 3
SURFACE_SAMPLES_PARAM_SAMPLE_FRAGMENT_APPEARANCE_INTEGER_LIMIT = 32


# Module parameters. Explicit configuration overrides take precedence.
SURFACE_SAMPLES_DEFAULT_SPACING_PX = 4.0
SURFACE_SAMPLES_DEFAULT_MAXIMUM_SAMPLES = 1024
SURFACE_SAMPLES_SAMPLE_FRAGMENT_APPEARANCE_KEY_SETTING = 10



@dataclass(frozen=True)
class SurfaceAppearanceSample:
    region_id: str
    face_id: int
    barycentric: tuple[float, float, float]
    source_pixel: tuple[float, float]
    source_gradient: float
    source_luminance: float


def gradient_magnitude(image_rgb: np.ndarray) -> np.ndarray:
    image = np.asarray(image_rgb, dtype=np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=SURFACE_SAMPLES_PARAM_GRADIENT_MAGNITUDE_KSIZE)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=SURFACE_SAMPLES_PARAM_GRADIENT_MAGNITUDE_KSIZE)
    return np.sqrt(gx * gx + gy * gy)


def luminance_image(image_rgb: np.ndarray) -> np.ndarray:
    values = np.asarray(image_rgb, dtype=np.float32)[..., :3] / 255.0
    return 0.2126 * values[..., 0] + 0.7152 * values[..., 1] + 0.0722 * values[..., 2]


def bilinear_sample(image: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float64)
    points = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    height, width = values.shape[:2]
    x = np.clip(points[:, 0], 0, width - 1)
    y = np.clip(points[:, 1], 0, height - 1)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, width - 1); y1 = np.minimum(y0 + 1, height - 1)
    wx = x - x0; wy = y - y0
    return (
        values[y0, x0] * (1-wx) * (1-wy)
        + values[y0, x1] * wx * (1-wy)
        + values[y1, x0] * (1-wx) * wy
        + values[y1, x1] * wx * wy
    )


def _sample_triangle_barycentrics(vertices: np.ndarray, divisions: int) -> list[np.ndarray]:
    output: list[np.ndarray] = []
    divisions = max(1, divisions)
    for first in range(divisions + 1):
        for second in range(divisions + 1 - first):
            third = divisions - first - second
            weights = np.asarray((first, second, third), dtype=np.float64) / divisions
            output.append(weights @ vertices)
    output.append(np.mean(vertices, axis=0))
    return output


def sample_fragment_appearance(
    fragment: SurfacePaintFragment,
    triangle_world: np.ndarray,
    camera: Camera,
    source_gradient: np.ndarray,
    source_luminance: np.ndarray,
    *,
    spacing_px: float = SURFACE_SAMPLES_DEFAULT_SPACING_PX,
    maximum_samples: int = SURFACE_SAMPLES_DEFAULT_MAXIMUM_SAMPLES,
) -> tuple[SurfaceAppearanceSample, ...]:
    polygon_bary = np.asarray(fragment.barycentric_vertices, dtype=np.float64)
    samples: dict[tuple[float, float, float], np.ndarray] = {}
    for indices in triangulate_fragment(fragment):
        bary_triangle = polygon_bary[list(indices)]
        world_triangle = bary_triangle @ np.asarray(triangle_world, dtype=np.float64)
        projected, depth = project_world_physical(world_triangle, camera)
        if np.any(depth <= 0):
            continue
        edge_lengths = [
            np.linalg.norm(projected[first]-projected[second])
            for first, second in ((0, 1), (1, 2), (2, 0))
        ]
        divisions = min(SURFACE_SAMPLES_PARAM_SAMPLE_FRAGMENT_APPEARANCE_INTEGER_LIMIT, max(1, int(np.ceil(max(edge_lengths) / spacing_px))))
        for barycentric in _sample_triangle_barycentrics(bary_triangle, divisions):
            normalized = barycentric / barycentric.sum()
            key = tuple(round(float(value), SURFACE_SAMPLES_SAMPLE_FRAGMENT_APPEARANCE_KEY_SETTING) for value in normalized)
            samples[key] = normalized
    ordered = [samples[key] for key in sorted(samples)]
    if len(ordered) > maximum_samples:
        indices = np.linspace(0, len(ordered)-1, maximum_samples).round().astype(int)
        ordered = [ordered[index] for index in indices]
    if not ordered:
        return ()
    world = np.asarray(ordered) @ np.asarray(triangle_world, dtype=np.float64)
    pixels, _ = project_world_physical(world, camera)
    gradients = bilinear_sample(source_gradient, pixels)
    luminance = bilinear_sample(source_luminance, pixels)
    return tuple(
        SurfaceAppearanceSample(
            region_id=fragment.region_id,
            face_id=fragment.face_id,
            barycentric=tuple(float(value) for value in barycentric),
            source_pixel=tuple(float(value) for value in pixel),
            source_gradient=float(gradient),
            source_luminance=float(light),
        )
        for barycentric, pixel, gradient, light in zip(ordered, pixels, gradients, luminance)
    )


def sample_to_dict(sample: SurfaceAppearanceSample) -> dict[str, object]:
    return {
        "region_id": sample.region_id,
        "face_id": sample.face_id,
        "barycentric": list(sample.barycentric),
        "source_pixel": list(sample.source_pixel),
        "source_gradient": sample.source_gradient,
        "source_luminance": sample.source_luminance,
    }
