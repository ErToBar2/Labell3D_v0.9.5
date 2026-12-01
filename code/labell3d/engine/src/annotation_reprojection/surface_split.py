"""Spatial partition of the visible mesh, independent of label learnability.

An unseen part of the camera ray must not determine the visible pixel's split.
Unknown geometry and non-invertible pixels remain excluded. Open3D is an
optional CPU backend; importing this module does not load it or touch a GPU.
"""
from __future__ import annotations

import cv2
import numpy as np

from .camera import distort_normalized, maximum_valid_normalized_radius
from .models import Camera


def camera_rays_masked(pixels: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Invert each Brown-camera pixel independently on the physical branch.

    A bad corner no longer invalidates every good pixel in the photograph.
    Invalid rays are zero and accompanied by False, never used for ray casting.
    """
    pixels = np.asarray(pixels, np.float64).reshape(-1, 2)
    yd = (pixels[:, 1] - camera.cy) / camera.fy
    xd = (pixels[:, 0] - camera.cx - camera.skew * yd) / camera.fx
    target = np.column_stack((xd, yd))
    estimate = target.copy()
    valid = np.isfinite(target).all(1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(40):
            x, y = estimate.T
            r2 = x*x + y*y
            radial = 1 + camera.k1*r2 + camera.k2*r2**2 + camera.k3*r2**3 + camera.k4*r2**4
            derivative = 2*camera.k1 + 4*camera.k2*r2 + 6*camera.k3*r2**2 + 8*camera.k4*r2**3
            dx, dy = derivative*x, derivative*y
            j00 = radial + x*dx + 2*camera.t1*y + 6*camera.t2*x
            j01 = x*dy + 2*camera.t1*x + 2*camera.t2*y
            j10 = y*dx + 2*camera.t1*x + 2*camera.t2*y
            j11 = radial + y*dy + 6*camera.t1*y + 2*camera.t2*x
            det = j00*j11 - j01*j10
            residual = distort_normalized(estimate, camera) - target
            valid &= np.isfinite(det) & (det > 1e-14) & np.isfinite(residual).all(1)
            if not valid.any():
                break
            delta = np.zeros_like(estimate)
            delta[valid, 0] = ((j11*residual[:, 0] - j01*residual[:, 1]) / np.where(valid, det, 1))[valid]
            delta[valid, 1] = ((-j10*residual[:, 0] + j00*residual[:, 1]) / np.where(valid, det, 1))[valid]
            estimate[valid] -= delta[valid]
            estimate[~valid] = 0
            if np.max(np.abs(residual[valid]), initial=0) < 1e-13:
                break
        error = np.max(np.abs(distort_normalized(estimate, camera) - target), axis=1)
        valid &= np.isfinite(estimate).all(1) & (error <= 1e-10)
        valid &= np.linalg.norm(estimate, axis=1) <= maximum_valid_normalized_radius(camera)
    directions = np.column_stack((estimate, np.ones(len(estimate))))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions @ camera.world_to_camera_rotation
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions[~valid] = 0
    return directions, valid


class VisibleSurface:
    """First mesh hit in local coordinates; bounded CPU thread count."""

    def __init__(self, positions, faces, origin_world, *, threads=2):
        import open3d as o3d
        self.o3d = o3d
        self.origin = np.asarray(origin_world, np.float64)
        self.threads = int(threads)
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=self.threads)
        self.scene.add_triangles(
            o3d.core.Tensor(np.asarray(positions, np.float32)),
            o3d.core.Tensor(np.asarray(faces, np.uint32)),
        )

    def points(self, camera, pixels):
        directions, valid = camera_rays_masked(pixels, camera)
        result = np.full((len(directions), 3), np.nan, np.float64)
        if valid.any():
            rays = np.column_stack((
                np.broadcast_to(camera.center_world - self.origin, (int(valid.sum()), 3)),
                directions[valid],
            )).astype(np.float32)
            hit = self.scene.cast_rays(self.o3d.core.Tensor(rays), nthreads=self.threads)
            distance = hit["t_hit"].numpy()
            indices = np.flatnonzero(valid)
            good = np.isfinite(distance) & (distance > 0)
            indices = indices[good]
            result[indices] = camera.center_world + directions[indices] * distance[good, None]
        return result


def visible_surface_masks(camera, points_at_pixels, *, axis, origin, cutoff,
                          buffer_m=2.0, grid_px=16, boundary_halo_px=64):
    """Use first visible hits, excluding unknowns and buffering known hazards.

    This remains a sampled geometric guard, not proof of annotation completeness.
    The exporter must additionally remove every opposite/unknown label footprint.
    Do not erode valid thin surfaces just because a neighbouring ray misses the
    mesh. Those missing cells remain excluded; only known opposite/buffer hits
    expand the spatial guard. This uses geometry, never target-label shape.
    """
    h, w = camera.height, camera.width
    xs = np.unique(np.minimum(np.arange(0, w + grid_px, grid_px), w))
    ys = np.unique(np.minimum(np.arange(0, h + grid_px, grid_px), h))
    # Sample actual sensor pixel centres, including the edge cells.
    xx, yy = np.meshgrid(np.clip(xs, .5, w-.5), np.clip(ys, .5, h-.5))
    cx, cy = (xs[:-1]+xs[1:])/2, (ys[:-1]+ys[1:])/2
    mx, my = np.meshgrid(cx, cy)
    vertices = points_at_pixels(camera, np.column_stack((xx.ravel(), yy.ravel())))
    centres = points_at_pixels(camera, np.column_stack((mx.ravel(), my.ravel())))
    vs = ((vertices - origin) @ axis).reshape(len(ys), len(xs))
    cs = ((centres - origin) @ axis).reshape(len(cy), len(cx))
    result = {}
    for split, v, c in (
        ("valid", vs < cutoff-buffer_m, cs < cutoff-buffer_m),
        ("train", vs > cutoff+buffer_m, cs > cutoff+buffer_m),
    ):
        cells = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:] & c
        mask = np.repeat(np.repeat(cells, grid_px, 0), grid_px, 1)[:h, :w].astype(np.uint8)
        if boundary_halo_px:
            bad_v = np.isfinite(vs) & ~v
            bad_c = np.isfinite(cs) & ~c
            hazardous = bad_v[:-1, :-1] | bad_v[1:, :-1] | bad_v[:-1, 1:] | bad_v[1:, 1:] | bad_c
            hazard = np.repeat(np.repeat(hazardous, grid_px, 0), grid_px, 1)[:h, :w].astype(np.uint8)
            hazard = cv2.dilate(hazard, np.ones((2*boundary_halo_px+1, 2*boundary_halo_px+1), np.uint8),
                               borderType=cv2.BORDER_CONSTANT, borderValue=0)
            mask[hazard > 0] = 0
        result[split] = mask.astype(bool)
    if (result["train"] & result["valid"]).any():
        raise AssertionError("Visible-surface partitions overlap")
    return result


def crop_candidates(label, *, width, height, xs, ys, minimum_valid_fraction=.25):
    """Keep positives even when the usable background fraction is below 25%.

    Ignored pixels retain zero loss. The valid-support threshold applies only
    to background-only crops; it must not silently erase the last manual label.
    """
    rows = []
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            tile = label[y:y+height, x:x+width]
            if tile.shape != (height, width):
                raise ValueError("Crop lies outside image")
            valid, fg = int(np.count_nonzero(tile != 255)), int(np.count_nonzero(tile == 1))
            if not fg and valid < minimum_valid_fraction*height*width:
                continue
            rows.append(dict(x=x, y=y, grid_index=yi*len(xs)+xi,
                             foreground_pixels=fg, valid_pixels=valid,
                             role="positive" if fg else "background",
                             low_valid_support=valid < minimum_valid_fraction*height*width))
    return rows


def protect_group_footprints(masks, candidates, source_polygons, groups, aliases, *, halo_px=64):
    """Exclude unknown/opposing footprints, including every semantic owner.

    A multi-owner candidate cannot be admitted because just its representative
    ID belongs to a split. Return guards for independent export auditing.
    """
    observations = []
    for candidate in candidates:
        ids = set(candidate.get("semantic_owner_region_ids", []))
        ids.add(candidate["region_id"])
        for component in candidate.get("components", []):
            rle = component.get("mask_rle") or component.get("annotation_mask_rle")
            if rle:
                x, y, w, h = rle["roi"]
                observations.append((ids, (x, y, x+w, y+h)))
    for source in source_polygons:
        vertices = np.asarray(source["vertices"])
        observations.append(({source["region_id"]}, (*vertices.min(0), *vertices.max(0))))
    guards = []
    for ids, box in observations:
        roles = set()
        for rid in ids:
            group = groups.get(aliases.get(rid, rid), {})
            roles.add(group.get("role") if not group.get("boundary_excluded", False) else None)
        x0, y0, x1, y1 = box
        for split, mask in masks.items():
            if roles == {split}:
                continue
            h, w = mask.shape
            left, top = max(0, int(np.floor(x0))-halo_px), max(0, int(np.floor(y0))-halo_px)
            right, bottom = min(w, int(np.ceil(x1))+halo_px), min(h, int(np.ceil(y1))+halo_px)
            if right > left and bottom > top:
                mask[top:bottom, left:right] = False
                guards.append(dict(split=split, region_ids=sorted(ids), box=[left, top, right, bottom]))
    return guards
