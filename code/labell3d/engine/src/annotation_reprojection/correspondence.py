from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from .camera import project_world_physical
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .mesh_cache import MeshCache
from .models import Camera
from .rle import decode_binary_mask

# Sampling and execution defaults.
CORRESPONDENCE_PARAM_ANNULUS_CONTRAST_INTEGER_LIMIT = 9
CORRESPONDENCE_PARAM_GET_KSIZE = 3
CORRESPONDENCE_PARAM_ANNULUS_CONTRAST_INTEGER_LIMIT_2 = 8
CORRESPONDENCE_PARAM_BUILD_KSIZE = 3


# Module parameters. Explicit configuration overrides take precedence.
CORRESPONDENCE_DEFAULT_MAXIMUM_IMAGES = 4
CORRESPONDENCE_RANK_CORRELATION_LEN_FIRST_THRESHOLD = 3
CORRESPONDENCE_PEARSON_LEN_FIRST_THRESHOLD = 3
CORRESPONDENCE_PEARSON_FLOAT_NP_STD_FIRST_THRESHOLD = 1e-06
CORRESPONDENCE_PEARSON_FLOAT_NP_STD_SECOND_THRESHOLD = 1e-06
CORRESPONDENCE_SPATIAL_CORRESPONDENCE_NP_MAX_NP_ABS_PIXELS_AXIS_1_THRESHOLD = 1000000000000.0
CORRESPONDENCE_SPATIAL_CORRESPONDENCE_CORRELATION_THRESHOLD = 0.3
CORRESPONDENCE_SPATIAL_CORRESPONDENCE_TARGET_RANGE_SETTING = 95
CORRESPONDENCE_SPATIAL_CORRESPONDENCE_TARGET_RANGE_SETTING_2 = 5



class ImageFeatureCache:
    def __init__(self, maximum_images: int = CORRESPONDENCE_DEFAULT_MAXIMUM_IMAGES):
        self.maximum_images = maximum_images
        self._values: OrderedDict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()

    def get(self, camera: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        existing = self._values.pop(camera.camera_id, None)
        if existing is not None:
            self._values[camera.camera_id] = existing
            return existing
        if camera.image_path is None:
            raise ValueError(f"camera image is unavailable: {camera.camera_id}")
        image = cv2.imread(str(camera.image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"camera image cannot be decoded: {camera.image_path}")
        luminance = image.astype(np.float32) / 255.0
        gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=CORRESPONDENCE_PARAM_GET_KSIZE)
        gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=CORRESPONDENCE_PARAM_GET_KSIZE)
        value = (luminance, gx, gy)
        self._values[camera.camera_id] = value
        while len(self._values) > self.maximum_images:
            self._values.popitem(last=False)
        return value


@dataclass(frozen=True)
class PreparedCorrespondenceReference:
    """Exact source-side values for one region's fixed surface samples."""

    world_points: np.ndarray
    source_luminance: np.ndarray
    source_gx: np.ndarray
    source_gy: np.ndarray

    @property
    def sample_count(self) -> int:
        return int(self.world_points.shape[0])


class CorrespondenceReferenceBank:
    """Compact, immutable, memory-mapped correspondence reference samples."""

    SCHEMA_VERSION = "approach3_correspondence_reference_bank_v1"

    def __init__(self, root: Path) -> None:
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"correspondence reference bank is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError(f"unsupported correspondence reference bank: {manifest_path}")
        self.root = root
        self.identity = str(manifest["identity"])
        self.index = {
            str(key): value for key, value in manifest.get("regions", {}).items()
        }
        self.world_points = np.load(root / "world_points.npy", mmap_mode="r")
        self.source_luminance = np.load(root / "source_luminance.npy", mmap_mode="r")
        self.source_gx = np.load(root / "source_gx.npy", mmap_mode="r")
        self.source_gy = np.load(root / "source_gy.npy", mmap_mode="r")

    def get(self, region_id: str) -> PreparedCorrespondenceReference | None:
        record = self.index.get(str(region_id))
        if record is None:
            return None
        start = int(record["offset"])
        stop = start + int(record["count"])
        return PreparedCorrespondenceReference(
            world_points=self.world_points[start:stop],
            source_luminance=self.source_luminance[start:stop],
            source_gx=self.source_gx[start:stop],
            source_gy=self.source_gy[start:stop],
        )

    @classmethod
    def build(
        cls,
        cache_root: Path,
        *,
        references: dict[str, dict[str, Any]],
        cameras: dict[str, Camera],
        mesh: MeshCache,
        progress: Callable[[str, int, int, str], None] | None = None,
    ) -> "CorrespondenceReferenceBank":
        """Build or open a bank while decoding every source image at most once."""

        source_images: dict[str, dict[str, str]] = {}
        reference_signatures: dict[str, str] = {}
        for region_id, reference in sorted(references.items()):
            camera_id = str(reference.get("camera_id", ""))
            camera = cameras.get(camera_id)
            samples = list(reference.get("surface_appearance_samples", []))
            reference_signatures[region_id] = canonical_json_sha256(
                {
                    "camera_id": camera_id,
                    "samples": [
                        {
                            "face_id": item.get("face_id"),
                            "barycentric": item.get("barycentric"),
                            "source_pixel": item.get("source_pixel"),
                        }
                        for item in samples
                    ],
                }
            )
            if (
                camera is not None
                and camera.image_path is not None
                and samples
                and camera_id not in source_images
            ):
                source_images[camera_id] = {
                    "path": str(camera.image_path),
                    "sha256": sha256_file(camera.image_path),
                }
        identity = canonical_json_sha256(
            {
                "schema_version": cls.SCHEMA_VERSION,
                "mesh_sha256": mesh.mesh_sha256,
                "opencv_version": cv2.__version__,
                "source_images": source_images,
                "reference_signatures": reference_signatures,
            }
        )
        selected = cache_root / identity
        manifest_path = selected / "manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("identity") != identity:
                raise ValueError(f"correspondence bank identity mismatch: {selected}")
            return cls(selected)

        cache_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".reference_bank_", dir=cache_root))
        try:
            by_camera: dict[str, list[tuple[str, dict[str, Any]]]] = {}
            for region_id, reference in sorted(references.items()):
                by_camera.setdefault(str(reference.get("camera_id", "")), []).append(
                    (region_id, reference)
                )
            region_arrays: dict[
                str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            ] = {}
            grouped_cameras = sorted(by_camera.items())
            for camera_index, (camera_id, grouped) in enumerate(grouped_cameras, start=1):
                camera = cameras.get(camera_id)
                requires_image = any(
                    reference.get("surface_appearance_samples") for _, reference in grouped
                )
                if camera is None or camera.image_path is None:
                    if requires_image:
                        raise ValueError(f"source reference camera is unavailable: {camera_id}")
                    for region_id, _ in grouped:
                        region_arrays[region_id] = (
                            np.empty((0, 3), dtype=np.float64),
                            np.empty(0, dtype=np.float32),
                            np.empty(0, dtype=np.float32),
                            np.empty(0, dtype=np.float32),
                        )
                    continue
                image = cv2.imread(str(camera.image_path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError(f"source reference image cannot be decoded: {camera.image_path}")
                luminance = image.astype(np.float32) / 255.0
                gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=CORRESPONDENCE_PARAM_BUILD_KSIZE)
                gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=CORRESPONDENCE_PARAM_BUILD_KSIZE)
                for region_id, reference in grouped:
                    samples = list(reference.get("surface_appearance_samples", []))
                    if not samples:
                        region_arrays[region_id] = (
                            np.empty((0, 3), dtype=np.float64),
                            np.empty(0, dtype=np.float32),
                            np.empty(0, dtype=np.float32),
                            np.empty(0, dtype=np.float32),
                        )
                        continue
                    points = _sample_world(samples, mesh)
                    source_xy = np.rint(
                        np.asarray([item["source_pixel"] for item in samples])
                    ).astype(np.int64)
                    source_xy[:, 0] = np.clip(source_xy[:, 0], 0, camera.width - 1)
                    source_xy[:, 1] = np.clip(source_xy[:, 1], 0, camera.height - 1)
                    region_arrays[region_id] = (
                        points,
                        luminance[source_xy[:, 1], source_xy[:, 0]],
                        gx[source_xy[:, 1], source_xy[:, 0]],
                        gy[source_xy[:, 1], source_xy[:, 0]],
                    )
                del image, luminance, gx, gy
                if progress is not None:
                    progress("reference_bank", camera_index, len(grouped_cameras), camera_id)

            index: dict[str, dict[str, Any]] = {}
            world_parts: list[np.ndarray] = []
            luma_parts: list[np.ndarray] = []
            gx_parts: list[np.ndarray] = []
            gy_parts: list[np.ndarray] = []
            offset = 0
            for region_id in sorted(references):
                points, luma, gx, gy = region_arrays[region_id]
                count = int(points.shape[0])
                index[region_id] = {
                    "offset": offset,
                    "count": count,
                    "reference_sha256": reference_signatures[region_id],
                }
                offset += count
                world_parts.append(points)
                luma_parts.append(luma)
                gx_parts.append(gx)
                gy_parts.append(gy)
            np.save(
                temporary / "world_points.npy",
                np.concatenate(world_parts) if world_parts else np.empty((0, 3), np.float64),
            )
            np.save(
                temporary / "source_luminance.npy",
                np.concatenate(luma_parts) if luma_parts else np.empty(0, np.float32),
            )
            np.save(
                temporary / "source_gx.npy",
                np.concatenate(gx_parts) if gx_parts else np.empty(0, np.float32),
            )
            np.save(
                temporary / "source_gy.npy",
                np.concatenate(gy_parts) if gy_parts else np.empty(0, np.float32),
            )
            atomic_write_json(
                temporary / "manifest.json",
                {
                    "schema_version": cls.SCHEMA_VERSION,
                    "identity": identity,
                    "mesh_sha256": mesh.mesh_sha256,
                    "opencv_version": cv2.__version__,
                    "sample_count": offset,
                    "source_images": source_images,
                    "regions": index,
                },
            )
            try:
                os.replace(temporary, selected)
            except FileExistsError:
                shutil.rmtree(temporary)
            return cls(selected)
        except BaseException:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise


def _rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < CORRESPONDENCE_RANK_CORRELATION_LEN_FIRST_THRESHOLD:
        return 0.0
    first_rank = np.empty(len(first), dtype=np.float64)
    second_rank = np.empty(len(second), dtype=np.float64)
    first_rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    second_rank[np.argsort(second, kind="stable")] = np.arange(len(second))
    return float(np.corrcoef(first_rank, second_rank)[0, 1]) if np.std(first_rank) else 0.0


def _pearson(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < CORRESPONDENCE_PEARSON_LEN_FIRST_THRESHOLD or float(np.std(first)) < CORRESPONDENCE_PEARSON_FLOAT_NP_STD_FIRST_THRESHOLD or float(np.std(second)) < CORRESPONDENCE_PEARSON_FLOAT_NP_STD_SECOND_THRESHOLD:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def _sample_world(samples: list[dict[str, Any]], mesh: MeshCache) -> np.ndarray:
    face_ids = np.asarray([int(item["face_id"]) for item in samples], dtype=np.int64)
    barycentric = np.asarray([item["barycentric"] for item in samples], dtype=np.float64)
    triangles = np.asarray(mesh.positions[mesh.faces[face_ids]], dtype=np.float64) + mesh.origin_world
    return np.einsum("ni,nij->nj", barycentric, triangles)


def _decode_mask_roi(document: dict[str, Any]) -> tuple[np.ndarray, int, int]:
    roi = document.get("roi")
    if roi is None:
        return decode_binary_mask(document), 0, 0
    x, y, width, height = (int(value) for value in roi)
    local = {**document, "size": [height, width]}
    local.pop("roi", None)
    return decode_binary_mask(local), x, y


def _annulus_contrast(luminance: np.ndarray, mask: np.ndarray, offset_xy: tuple[int, int]) -> float:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0.0
    local_x0, local_y0 = offset_xy
    x0, y0 = max(0, local_x0 + int(xs.min()) - CORRESPONDENCE_PARAM_ANNULUS_CONTRAST_INTEGER_LIMIT_2), max(0, local_y0 + int(ys.min()) - CORRESPONDENCE_PARAM_ANNULUS_CONTRAST_INTEGER_LIMIT_2)
    x1 = min(luminance.shape[1], local_x0 + int(xs.max()) + CORRESPONDENCE_PARAM_ANNULUS_CONTRAST_INTEGER_LIMIT)
    y1 = min(luminance.shape[0], local_y0 + int(ys.max()) + CORRESPONDENCE_PARAM_ANNULUS_CONTRAST_INTEGER_LIMIT)
    roi_mask = np.zeros((y1-y0, x1-x0), dtype=bool)
    mx0, my0 = local_x0-x0, local_y0-y0
    roi_mask[my0:my0+mask.shape[0], mx0:mx0+mask.shape[1]] = mask
    dilated = cv2.dilate(roi_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    annulus = dilated & ~roi_mask
    inside_values = luminance[y0:y1, x0:x1][roi_mask]
    outside_values = luminance[y0:y1, x0:x1][annulus]
    if not len(inside_values) or not len(outside_values):
        return 0.0
    return float(abs(np.median(inside_values) - np.median(outside_values)))


def spatial_correspondence(
    *,
    samples: Iterable[dict[str, Any]],
    source_camera: Camera,
    target_camera: Camera,
    target_mask_rle: dict[str, Any],
    mesh: MeshCache,
    cache: ImageFeatureCache,
    settings: dict[str, Any],
    captured_appearance: dict[str, Any] | None = None,
    target_features: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    prepared_reference: PreparedCorrespondenceReference | None = None,
) -> dict[str, Any]:
    values = list(samples)
    mask, mask_x, mask_y = _decode_mask_roi(target_mask_rle)
    available_count = (
        prepared_reference.sample_count if prepared_reference is not None else len(values)
    )
    if not available_count:
        return {
            "status": "unresolved", "reason_codes": ["insufficient_correspondence_support"],
            "metrics": {"sample_count": 0},
        }
    points = (
        np.asarray(prepared_reference.world_points)
        if prepared_reference is not None
        else _sample_world(values, mesh)
    )
    pixels, depth = project_world_physical(points, target_camera)
    finite_pixels = (
        np.isfinite(pixels).all(axis=1)
        & (np.max(np.abs(pixels), axis=1) < CORRESPONDENCE_SPATIAL_CORRESPONDENCE_NP_MAX_NP_ABS_PIXELS_AXIS_1_THRESHOLD)
    )
    rounded = np.zeros((len(pixels), 2), dtype=np.int64)
    rounded[finite_pixels] = np.rint(pixels[finite_pixels]).astype(np.int64)
    in_frame = (
        finite_pixels & (depth > 0)
        & (rounded[:, 0] >= 0) & (rounded[:, 0] < target_camera.width)
        & (rounded[:, 1] >= 0) & (rounded[:, 1] < target_camera.height)
    )
    indices = np.flatnonzero(in_frame)
    if len(indices):
        local_x = rounded[indices, 0] - mask_x
        local_y = rounded[indices, 1] - mask_y
        inside_roi = (
            (local_x >= 0) & (local_x < mask.shape[1])
            & (local_y >= 0) & (local_y < mask.shape[0])
        )
        indices = indices[inside_roi]
        local_x = rounded[indices, 0] - mask_x
        local_y = rounded[indices, 1] - mask_y
        indices = indices[mask[local_y, local_x]]
    minimum = int(settings["minimum_samples"])
    if len(indices) < minimum:
        return {
            "status": "unresolved", "reason_codes": ["insufficient_correspondence_support"],
            "metrics": {"sample_count": int(len(indices)), "available_sample_count": available_count},
        }
    target_luma, target_gx, target_gy = target_features or cache.get(target_camera)
    target_xy = rounded[indices]
    if prepared_reference is not None:
        source_values = np.asarray(
            prepared_reference.source_luminance[indices], dtype=np.float64
        )
        selected_source_gx = np.asarray(prepared_reference.source_gx[indices])
        selected_source_gy = np.asarray(prepared_reference.source_gy[indices])
    else:
        source_luma, source_gx, source_gy = cache.get(source_camera)
        source_xy = np.rint(
            np.asarray([values[index]["source_pixel"] for index in indices])
        ).astype(np.int64)
        source_xy[:, 0] = np.clip(source_xy[:, 0], 0, source_camera.width - 1)
        source_xy[:, 1] = np.clip(source_xy[:, 1], 0, source_camera.height - 1)
        source_values = source_luma[source_xy[:, 1], source_xy[:, 0]].astype(np.float64)
        selected_source_gx = source_gx[source_xy[:, 1], source_xy[:, 0]]
        selected_source_gy = source_gy[source_xy[:, 1], source_xy[:, 0]]
    target_values = target_luma[target_xy[:, 1], target_xy[:, 0]].astype(np.float64)
    correlation = _pearson(source_values, target_values)
    rank = _rank_correlation(source_values, target_values)
    source_angles = np.arctan2(selected_source_gy, selected_source_gx)
    target_angles = np.arctan2(target_gy[target_xy[:, 1], target_xy[:, 0]], target_gx[target_xy[:, 1], target_xy[:, 0]])
    orientation = float(abs(np.mean(np.exp(2j * (target_angles - source_angles)))))
    annulus = _annulus_contrast(target_luma, mask, (mask_x, mask_y))
    target_range = float(np.percentile(target_values, CORRESPONDENCE_SPATIAL_CORRESPONDENCE_TARGET_RANGE_SETTING) - np.percentile(target_values, CORRESPONDENCE_SPATIAL_CORRESPONDENCE_TARGET_RANGE_SETTING_2))
    target_gradient = np.hypot(target_gx[target_xy[:, 1], target_xy[:, 0]], target_gy[target_xy[:, 1], target_xy[:, 0]])
    multiscale_sharpness = float(np.median(target_gradient))
    metrics = {
        "sample_count": int(len(indices)),
        "affine_luminance_correlation": correlation,
        "local_rank_agreement": rank,
        "gradient_orientation_agreement": orientation,
        "target_luminance_range": target_range,
        "target_multiscale_sharpness": multiscale_sharpness,
        "surrounding_annulus_contrast": annulus,
    }
    reasons: list[str] = []
    if correlation < float(settings["minimum_luminance_correlation"]) and rank < float(settings["minimum_rank_agreement"]):
        reasons.append("source_target_appearance_mismatch")
    if orientation < float(settings["minimum_gradient_orientation_agreement"]) and correlation < CORRESPONDENCE_SPATIAL_CORRESPONDENCE_CORRELATION_THRESHOLD:
        reasons.append("source_target_appearance_mismatch")
    captured = captured_appearance or {}
    captured_range = float(captured.get("luminance_range", target_range))
    captured_sharpness = float(captured.get("multiscale_sharpness", multiscale_sharpness))
    if (
        min(target_range, captured_range) < float(settings["minimum_luminance_range"])
        and min(multiscale_sharpness, captured_sharpness) < float(settings["minimum_multiscale_sharpness"])
    ):
        reasons.append("damage_detail_not_retained")
    if annulus < float(settings["minimum_annulus_advantage"]) and correlation < CORRESPONDENCE_SPATIAL_CORRESPONDENCE_CORRELATION_THRESHOLD:
        reasons.append("damage_detail_not_retained")
    reasons = sorted(set(reasons))
    return {
        "status": "rejected" if reasons else "verified",
        "reason_codes": reasons,
        "metrics": metrics,
    }
