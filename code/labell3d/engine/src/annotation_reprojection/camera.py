from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .models import AlignmentResult, Camera

# Sampling and execution defaults.
CAMERA_PARAM_CACHED_PROJECTION_DOMAIN_ITERATIONS = 40
CAMERA_PARAM_CACHED_INJECTIVE_RADIUS_ITERATIONS = 48


# Sampling and execution defaults.
CAMERA_PARAM_CACHED_PROJECTION_DOMAIN_MAXIMUM = 1e-06
CAMERA_PARAM_CACHED_PROJECTION_DOMAIN_MAXIMUM_2 = 1.02
CAMERA_PARAM_CACHED_PROJECTION_DOMAIN_MAXIMUM_3 = 0.995


# Module parameters. Explicit configuration overrides take precedence.
CAMERA_CACHED_INJECTIVE_RADIUS_SEARCH_LIMIT_SETTING = 8.0
CAMERA_DEFAULT_ITERATIONS = 30
CAMERA_PROJECT_WORLD_DEPTH_THRESHOLD = 1e-09
CAMERA_PROJECT_WORLD_PHYSICAL_DEPTH_THRESHOLD = 1e-09
CAMERA_PROJECT_WORLD_INJECTIVE_DEPTH_THRESHOLD = 1e-09
CAMERA_CACHED_PROJECTION_DOMAIN_FLOAT_NP_MAX_NP_ABS_RESIDUAL_INITIAL_0_0_THRESHOLD = 1e-13
CAMERA_CACHED_INJECTIVE_RADIUS_DETERMINANTS_THRESHOLD = 1e-10
CAMERA_PIXELS_TO_UNDISTORTED_NORMALIZED_NP_ABS_DETERMINANT_THRESHOLD = 1e-14
CAMERA_PIXELS_TO_UNDISTORTED_NORMALIZED_FLOAT_NP_MAX_NP_ABS_RESIDUAL_INITIAL_0_0_THRESHOLD = 1e-13
CAMERA_PIXELS_TO_UNDISTORTED_NORMALIZED_FINAL_RESIDUAL_THRESHOLD = 1e-10
CAMERA_CACHED_PROJECTION_DOMAIN_NP_ABS_DETERMINANT_THRESHOLD = 1e-14
CAMERA_CACHED_PROJECTION_DOMAIN_FLOAT_NP_MAX_NP_ABS_RESIDUAL_INITIAL_0_0_THRESHOLD_2 = 1e-09
CAMERA_CACHED_INJECTIVE_RADIUS_MINIMUM_DETERMINANT_MIDDLE_THRESHOLD = 1e-10
CAMERA_PROJECT_WORLD_PHYSICAL_RADIUS2_THRESHOLD = 2
CAMERA_PROJECT_WORLD_INJECTIVE_RADIUS2_THRESHOLD = 2
CAMERA_PROJECT_WORLD_INJECTIVE_RADIUS2_THRESHOLD_2 = 0.995



PROJECTION_DOMAIN_SCHEMA = "approach3_injective_brown_domain_v1"
PROJECTION_DOMAIN_POLICY = "physical_sensor_branch_with_injective_guard"
PROJECTION_DOMAIN_CONTRACT = {
    "schema_version": PROJECTION_DOMAIN_SCHEMA,
    "policy": PROJECTION_DOMAIN_POLICY,
    "guard_margin": 0.995,
    "sensor_boundary_sampling": 129,
    "injective_angular_samples": 256,
}


class TrustedInputAlignment:
    provider_id = "trusted_input_alignment_v1"

    def align(self, camera: Camera) -> AlignmentResult:
        return AlignmentResult(
            camera=replace(camera),
            correction_matrix=np.eye(4, dtype=np.float64),
            status="trusted_input",
            diagnostics={"refinement_applied": False},
        )


@dataclass(frozen=True)
class ProjectionDomain:
    """The injective, physically observed branch of a Brown camera model."""

    maximum_normalized_radius: float
    sensor_boundary_radius: float
    injective_radius: float | None


def _distortion_and_jacobian(
    values: np.ndarray,
    *,
    k1: float,
    k2: float,
    k3: float,
    k4: float,
    t1: float,
    t2: float,
) -> tuple[np.ndarray, np.ndarray]:
    xy = np.asarray(values, dtype=np.float64).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    r2 = x*x+y*y
    radial = 1.0+k1*r2+k2*r2**2+k3*r2**3+k4*r2**4
    distorted = np.column_stack((
        x*radial+2.0*t1*x*y+t2*(r2+2.0*x*x),
        y*radial+t1*(r2+2.0*y*y)+2.0*t2*x*y,
    ))
    radial_derivative = 2.0*k1+4.0*k2*r2+6.0*k3*r2**2+8.0*k4*r2**3
    dr_dx, dr_dy = radial_derivative*x, radial_derivative*y
    j00 = radial+x*dr_dx+2.0*t1*y+6.0*t2*x
    j01 = x*dr_dy+2.0*t1*x+2.0*t2*y
    j10 = y*dr_dx+2.0*t1*x+2.0*t2*y
    j11 = radial+y*dr_dy+6.0*t1*y+2.0*t2*x
    determinant = j00*j11-j01*j10
    return distorted, determinant


@lru_cache(maxsize=256)
def _cached_projection_domain(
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
) -> tuple[float, float, float | None]:
    injective_radius = _cached_injective_radius(k1, k2, k3, k4, t1, t2)

    # Invert a dense native-image boundary from the origin-adjacent Newton
    # solution.  This selects the physical branch used by camera rays, rather
    # than another polynomial root that happens to map back into the sensor.
    horizontal = np.linspace(0.0, max(0.0, width-1.0), 129)
    vertical = np.linspace(0.0, max(0.0, height-1.0), 129)
    pixels = np.vstack((
        np.column_stack((horizontal, np.zeros_like(horizontal))),
        np.column_stack((horizontal, np.full_like(horizontal, height-1.0))),
        np.column_stack((np.zeros_like(vertical), vertical)),
        np.column_stack((np.full_like(vertical, width-1.0), vertical)),
    ))
    yd = (pixels[:, 1]-cy)/fy
    xd = (pixels[:, 0]-cx-skew*yd)/fx
    target = np.column_stack((xd, yd))
    estimate = target.copy()
    boundary_inverse_valid = True
    for _ in range(CAMERA_PARAM_CACHED_PROJECTION_DOMAIN_ITERATIONS):
        distorted, determinant = _distortion_and_jacobian(
            estimate, k1=k1, k2=k2, k3=k3, k4=k4, t1=t1, t2=t2
        )
        if np.any(np.abs(determinant) <= CAMERA_CACHED_PROJECTION_DOMAIN_NP_ABS_DETERMINANT_THRESHOLD):
            boundary_inverse_valid = False
            break
        x, y = estimate[:, 0], estimate[:, 1]
        r2 = x*x+y*y
        radial = 1.0+k1*r2+k2*r2**2+k3*r2**3+k4*r2**4
        radial_derivative = 2.0*k1+4.0*k2*r2+6.0*k3*r2**2+8.0*k4*r2**3
        dr_dx, dr_dy = radial_derivative*x, radial_derivative*y
        j00 = radial+x*dr_dx+2.0*t1*y+6.0*t2*x
        j01 = x*dr_dy+2.0*t1*x+2.0*t2*y
        j10 = y*dr_dx+2.0*t1*x+2.0*t2*y
        j11 = radial+y*dr_dy+6.0*t1*y+2.0*t2*x
        residual = distorted-target
        estimate -= np.column_stack((
            (j11*residual[:, 0]-j01*residual[:, 1])/determinant,
            (-j10*residual[:, 0]+j00*residual[:, 1])/determinant,
        ))
        if float(np.max(np.abs(residual), initial=0.0)) < CAMERA_CACHED_PROJECTION_DOMAIN_FLOAT_NP_MAX_NP_ABS_RESIDUAL_INITIAL_0_0_THRESHOLD:
            break
    if boundary_inverse_valid:
        residual = _distortion_and_jacobian(
            estimate, k1=k1, k2=k2, k3=k3, k4=k4, t1=t1, t2=t2
        )[0]-target
        boundary_inverse_valid = (
            np.all(np.isfinite(estimate))
            and float(np.max(np.abs(residual), initial=0.0)) <= CAMERA_CACHED_PROJECTION_DOMAIN_FLOAT_NP_MAX_NP_ABS_RESIDUAL_INITIAL_0_0_THRESHOLD_2
        )

    if boundary_inverse_valid:
        sensor_radius = float(np.max(np.linalg.norm(estimate, axis=1), initial=0.0))
    elif injective_radius is not None:
        # A calibrated Brown polynomial can fold before reaching the extreme
        # rectangular sensor corners.  Those corner pixels have no inverse on
        # the origin-connected physical branch.  The first injective fold is
        # nevertheless a conservative, complete radial domain for rendering:
        # points inside it are projected normally and the image viewport clips
        # off-screen results; points beyond it are never admitted through a
        # second polynomial root.
        sensor_radius = float(injective_radius)
    else:
        raise ValueError("camera sensor boundary cannot be inverted on the physical branch")

    maximum = sensor_radius*CAMERA_PARAM_CACHED_PROJECTION_DOMAIN_MAXIMUM_2+CAMERA_PARAM_CACHED_PROJECTION_DOMAIN_MAXIMUM
    if injective_radius is not None:
        maximum = min(maximum, injective_radius*CAMERA_PARAM_CACHED_PROJECTION_DOMAIN_MAXIMUM_3)
    if maximum <= 0.0 or not np.isfinite(maximum):
        raise ValueError("camera has no usable injective projection domain")
    return float(maximum), sensor_radius, injective_radius


@lru_cache(maxsize=64)
def _cached_injective_radius(
    k1: float,
    k2: float,
    k3: float,
    k4: float,
    t1: float,
    t2: float,
) -> float | None:
    """Return the first Brown-map fold, independent of the image crop.

    Tiled/ROI cameras share distortion coefficients but have different image
    dimensions and principal points.  Keeping this relatively expensive scan
    in its own cache avoids repeating it for every render tile.
    """

    # Find the first radius at which any angular direction loses local
    # injectivity.  A Brown polynomial can fold after this point and map a
    # completely unrelated, far-off-axis surface into an ordinary image pixel.
    angles = np.linspace(0.0, 2.0*np.pi, 257)[:-1]

    def minimum_determinant(radius: float) -> float:
        ring = radius*np.column_stack((np.cos(angles), np.sin(angles)))
        return float(np.min(_distortion_and_jacobian(
            ring, k1=k1, k2=k2, k3=k3, k4=k4, t1=t1, t2=t2
        )[1]))

    search_limit = CAMERA_CACHED_INJECTIVE_RADIUS_SEARCH_LIMIT_SETTING
    radii = np.linspace(0.0, search_limit, 4097)
    determinants = np.asarray([minimum_determinant(float(value)) for value in radii])
    invalid = np.flatnonzero(determinants <= CAMERA_CACHED_INJECTIVE_RADIUS_DETERMINANTS_THRESHOLD)
    injective_radius: float | None = None
    if len(invalid):
        index = int(invalid[0])
        low = float(radii[max(0, index-1)])
        high = float(radii[index])
        for _ in range(CAMERA_PARAM_CACHED_INJECTIVE_RADIUS_ITERATIONS):
            middle = 0.5*(low+high)
            if minimum_determinant(middle) > CAMERA_CACHED_INJECTIVE_RADIUS_MINIMUM_DETERMINANT_MIDDLE_THRESHOLD:
                low = middle
            else:
                high = middle
        injective_radius = high

    return injective_radius


def projection_domain(camera: Camera) -> ProjectionDomain:
    values = _cached_projection_domain(
        int(camera.width), int(camera.height),
        float(camera.fx), float(camera.fy), float(camera.cx), float(camera.cy),
        float(camera.skew), float(camera.k1), float(camera.k2), float(camera.k3),
        float(camera.k4), float(camera.t1), float(camera.t2),
    )
    return ProjectionDomain(*values)


def maximum_valid_normalized_radius(camera: Camera) -> float:
    return projection_domain(camera).maximum_normalized_radius


def world_to_camera(points_world: np.ndarray, camera: Camera) -> np.ndarray:
    points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    return (camera.world_to_camera_rotation @ (points - camera.center_world).T).T


def distort_normalized(points: np.ndarray, camera: Camera) -> np.ndarray:
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    r2 = x * x + y * y
    radial = 1.0 + camera.k1 * r2 + camera.k2 * r2**2 + camera.k3 * r2**3 + camera.k4 * r2**4
    x_distorted = x * radial + 2.0 * camera.t1 * x * y + camera.t2 * (r2 + 2.0 * x * x)
    y_distorted = y * radial + camera.t1 * (r2 + 2.0 * y * y) + 2.0 * camera.t2 * x * y
    return np.column_stack((x_distorted, y_distorted))


def normalized_to_pixels(points: np.ndarray, camera: Camera) -> np.ndarray:
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    u = camera.fx * xy[:, 0] + camera.skew * xy[:, 1] + camera.cx
    v = camera.fy * xy[:, 1] + camera.cy
    return np.column_stack((u, v))


def project_world(points_world: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    camera_points = world_to_camera(points_world, camera)
    depth = camera_points[:, 2]
    normalized = np.full((len(camera_points), 2), np.nan, dtype=np.float64)
    front = depth > CAMERA_PROJECT_WORLD_DEPTH_THRESHOLD
    normalized[front] = camera_points[front, :2] / depth[front, None]
    pixels = normalized_to_pixels(distort_normalized(normalized, camera), camera)
    return pixels, depth


def project_world_physical(points_world: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Project only points on the injective branch represented by the sensor.

    The algebraic :func:`project_world` remains available to adaptive triangle
    subdivision, where an out-of-domain vertex can bound a triangle that still
    crosses the valid camera domain.
    """

    pixels, depth = project_world(points_world, camera)
    camera_points = world_to_camera(points_world, camera)
    normalized = np.full((len(camera_points), 2), np.nan, dtype=np.float64)
    front = depth > CAMERA_PROJECT_WORLD_PHYSICAL_DEPTH_THRESHOLD
    normalized[front] = camera_points[front, :2]/depth[front, None]
    radius2 = np.einsum("ij,ij->i", normalized, normalized)
    physical = front & (radius2 <= maximum_valid_normalized_radius(camera)**CAMERA_PROJECT_WORLD_PHYSICAL_RADIUS2_THRESHOLD)
    pixels[~physical] = np.nan
    return pixels, depth


def project_world_injective(points_world: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Project points while rejecting only a non-injective Brown branch.

    This is intended for conservative off-screen culling.  Monotonic rays
    outside the sensor can safely be projected and rejected by viewport bounds;
    folded rays cannot, because they may algebraically return inside the image.
    """

    pixels, depth = project_world(points_world, camera)
    injective_radius = projection_domain(camera).injective_radius
    if injective_radius is None:
        return pixels, depth
    camera_points = world_to_camera(points_world, camera)
    normalized = np.full((len(camera_points), 2), np.nan, dtype=np.float64)
    front = depth > CAMERA_PROJECT_WORLD_INJECTIVE_DEPTH_THRESHOLD
    normalized[front] = camera_points[front, :2]/depth[front, None]
    radius2 = np.einsum("ij,ij->i", normalized, normalized)
    valid = front & (radius2 <= (injective_radius*CAMERA_PROJECT_WORLD_INJECTIVE_RADIUS2_THRESHOLD_2)**CAMERA_PROJECT_WORLD_INJECTIVE_RADIUS2_THRESHOLD)
    pixels[~valid] = np.nan
    return pixels, depth


def pixels_to_undistorted_normalized(
    pixels: np.ndarray,
    camera: Camera,
    *,
    iterations: int = CAMERA_DEFAULT_ITERATIONS,
    initial_estimate: np.ndarray | None = None,
) -> np.ndarray:
    values = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    yd = (values[:, 1] - camera.cy) / camera.fy
    xd = (values[:, 0] - camera.cx - camera.skew * yd) / camera.fx
    target = np.column_stack((xd, yd))
    estimate = (
        np.asarray(initial_estimate, dtype=np.float64).reshape(-1, 2).copy()
        if initial_estimate is not None
        else target.copy()
    )
    if estimate.shape != target.shape:
        raise ValueError("distortion inverse initial estimate shape differs from pixels")
    for _ in range(iterations):
        x, y = estimate[:, 0], estimate[:, 1]
        r2 = x*x + y*y
        radial = (
            1.0 + camera.k1*r2 + camera.k2*r2**2
            + camera.k3*r2**3 + camera.k4*r2**4
        )
        radial_derivative = (
            2.0*camera.k1 + 4.0*camera.k2*r2
            + 6.0*camera.k3*r2**2 + 8.0*camera.k4*r2**3
        )
        dr_dx = radial_derivative*x
        dr_dy = radial_derivative*y
        residual = distort_normalized(estimate, camera) - target
        j00 = radial + x*dr_dx + 2.0*camera.t1*y + 6.0*camera.t2*x
        j01 = x*dr_dy + 2.0*camera.t1*x + 2.0*camera.t2*y
        j10 = y*dr_dx + 2.0*camera.t1*x + 2.0*camera.t2*y
        j11 = radial + y*dr_dy + 6.0*camera.t1*y + 2.0*camera.t2*x
        determinant = j00*j11 - j01*j10
        stable = np.abs(determinant) > CAMERA_PIXELS_TO_UNDISTORTED_NORMALIZED_NP_ABS_DETERMINANT_THRESHOLD
        if not np.all(stable):
            raise ValueError("Brown distortion inverse has a singular Jacobian")
        delta_x = (j11*residual[:, 0] - j01*residual[:, 1]) / determinant
        delta_y = (-j10*residual[:, 0] + j00*residual[:, 1]) / determinant
        estimate -= np.column_stack((delta_x, delta_y))
        if float(np.max(np.abs(residual), initial=0.0)) < CAMERA_PIXELS_TO_UNDISTORTED_NORMALIZED_FLOAT_NP_MAX_NP_ABS_RESIDUAL_INITIAL_0_0_THRESHOLD:
            break
    final_residual = np.max(
        np.abs(distort_normalized(estimate, camera) - target), axis=1, initial=0.0
    )
    if np.any(final_residual > CAMERA_PIXELS_TO_UNDISTORTED_NORMALIZED_FINAL_RESIDUAL_THRESHOLD):
        raise ValueError("Brown distortion inverse did not converge")
    return estimate


def camera_ray_directions(
    pixels: np.ndarray,
    camera: Camera,
    *,
    initial_undistorted: np.ndarray | None = None,
) -> np.ndarray:
    normalized = pixels_to_undistorted_normalized(
        pixels, camera, initial_estimate=initial_undistorted
    )
    camera_directions = np.column_stack((normalized, np.ones(len(normalized))))
    camera_directions /= np.linalg.norm(camera_directions, axis=1, keepdims=True)
    world_directions = camera_directions @ camera.world_to_camera_rotation
    return world_directions / np.linalg.norm(world_directions, axis=1, keepdims=True)
