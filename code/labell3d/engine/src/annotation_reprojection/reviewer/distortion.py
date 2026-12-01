from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .data import ViewerCamera


def distort_normalized(points: np.ndarray, camera: ViewerCamera) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    x, y = values[:, 0], values[:, 1]
    r2 = x*x + y*y
    radial = 1.0 + camera.k1*r2 + camera.k2*r2**2 + camera.k3*r2**3 + camera.k4*r2**4
    return np.column_stack((
        x*radial + 2.0*camera.t1*x*y + camera.t2*(r2 + 2.0*x*x),
        y*radial + camera.t1*(r2 + 2.0*y*y) + 2.0*camera.t2*x*y,
    ))


def inverse_distort_normalized(
    distorted: np.ndarray,
    camera: ViewerCamera,
    *,
    iterations: int = 20,
) -> np.ndarray:
    target = np.asarray(distorted, dtype=np.float64).reshape(-1, 2)
    estimate = target.copy()
    for _ in range(iterations):
        x, y = estimate[:, 0], estimate[:, 1]
        r2 = x*x + y*y
        radial = 1.0 + camera.k1*r2 + camera.k2*r2**2 + camera.k3*r2**3 + camera.k4*r2**4
        derivative = 2.0*camera.k1 + 4.0*camera.k2*r2 + 6.0*camera.k3*r2**2 + 8.0*camera.k4*r2**3
        dr_dx, dr_dy = derivative*x, derivative*y
        residual = distort_normalized(estimate, camera) - target
        j00 = radial + x*dr_dx + 2.0*camera.t1*y + 6.0*camera.t2*x
        j01 = x*dr_dy + 2.0*camera.t1*x + 2.0*camera.t2*y
        j10 = y*dr_dx + 2.0*camera.t1*x + 2.0*camera.t2*y
        j11 = radial + y*dr_dy + 6.0*camera.t1*y + 2.0*camera.t2*x
        determinant = j00*j11 - j01*j10
        stable = np.abs(determinant) > 1e-14
        if not np.all(stable):
            raise ValueError("Brown distortion inverse has a singular Jacobian")
        estimate[:, 0] -= (j11*residual[:, 0] - j01*residual[:, 1]) / determinant
        estimate[:, 1] -= (-j10*residual[:, 0] + j00*residual[:, 1]) / determinant
        if float(np.max(np.abs(residual), initial=0.0)) < 1e-12:
            break
    error = np.max(np.abs(distort_normalized(estimate, camera) - target), axis=1, initial=0.0)
    if np.any(error > 1e-8):
        raise ValueError("Brown distortion inverse did not converge")
    return estimate


@lru_cache(maxsize=12)
def _cached_distortion_maps(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    skew: float,
    k1: float,
    k2: float,
    k3: float,
    k4: float,
    t1: float,
    t2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an immutable-by-convention inverse Brown pixel map."""
    camera = ViewerCamera(
        camera_id="__distortion_map__", image_path=None, width=width, height=height,
        center_world=np.zeros(3), world_to_camera_rotation=np.eye(3),
        fx=fx, fy=fy, cx=cx, cy=cy, skew=skew,
        k1=k1, k2=k2, k3=k3, k4=k4, t1=t1, t2=t2,
    )
    yy, xx = np.indices((camera.height, camera.width), dtype=np.float64)
    yd = (yy.reshape(-1) - camera.cy) / camera.fy
    xd = (xx.reshape(-1) - camera.cx - camera.skew*yd) / camera.fx
    ideal = inverse_distort_normalized(np.column_stack((xd, yd)), camera)
    map_y = (camera.fy*ideal[:, 1] + camera.cy).reshape(camera.height, camera.width)
    map_x = (camera.fx*ideal[:, 0] + camera.skew*ideal[:, 1] + camera.cx).reshape(camera.height, camera.width)
    return map_x.astype(np.float32), map_y.astype(np.float32)


def distortion_maps(camera: ViewerCamera) -> tuple[np.ndarray, np.ndarray]:
    return _cached_distortion_maps(
        camera.width, camera.height, camera.fx, camera.fy, camera.cx, camera.cy,
        camera.skew, camera.k1, camera.k2, camera.k3, camera.k4, camera.t1, camera.t2,
    )


def warp_ideal_render_to_distorted(image: np.ndarray, camera: ViewerCamera) -> np.ndarray:
    map_x, map_y = distortion_maps(camera)
    return cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def warp_ideal_ids_to_distorted(values: np.ndarray, camera: ViewerCamera) -> np.ndarray:
    map_x, map_y = distortion_maps(camera)
    remapped = cv2.remap(
        np.asarray(values, dtype=np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.rint(remapped).astype(np.uint32)


def camera_rays_for_pixels(pixels: np.ndarray, camera: ViewerCamera) -> np.ndarray:
    values = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    yd = (values[:, 1] - camera.cy) / camera.fy
    xd = (values[:, 0] - camera.cx - camera.skew*yd) / camera.fx
    ideal = inverse_distort_normalized(np.column_stack((xd, yd)), camera)
    camera_rays = np.column_stack((ideal, np.ones(len(ideal))))
    camera_rays /= np.linalg.norm(camera_rays, axis=1, keepdims=True)
    world_rays = camera_rays @ camera.world_to_camera_rotation
    return world_rays / np.linalg.norm(world_rays, axis=1, keepdims=True)


def unproject_depth_pixel(
    pixel: tuple[float, float],
    depth_buffer_value: float,
    camera: ViewerCamera,
    *,
    near: float,
    far: float,
) -> np.ndarray | None:
    if not np.isfinite(depth_buffer_value) or depth_buffer_value >= 1.0:
        return None
    ndc_z = 2.0*float(depth_buffer_value)-1.0
    camera_z = (2.0*far*near)/(far+near-ndc_z*(far-near))
    ray_world = camera_rays_for_pixels(np.asarray([pixel]), camera)[0]
    ray_camera = camera.world_to_camera_rotation @ ray_world
    if ray_camera[2] <= 1e-9:
        return None
    return camera.center_world + ray_world*(camera_z/ray_camera[2])
