from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera import project_world_injective, world_to_camera
from .hashing import atomic_write_json
from .mesh_cache import MeshCache
from .models import Camera

# Sampling and execution defaults.
MESHLETS_PARAM_OPEN_MMAP_MODE = 'r'
MESHLETS_PARAM_MORTON_CODES_EXTENT = 1e-12
MESHLETS_PARAM_MORTON_AND_CELL_CODES_EXTENT = 1e-12


# Module parameters. Explicit configuration overrides take precedence.
MESHLETS_DEFAULT_NEAR_M = 0.05
MESHLETS_DEFAULT_FAR_M = 500.0
MESHLETS_DEFAULT_DISTORTION_SAFETY = 4.0
MESHLETS_DEFAULT_PIXEL_MARGIN = 8.0
MESHLETS_DEFAULT_MESHLET_SIZE = 512
MESHLETS_ENSURE_MESHLET_CACHE_MESHLET_SIZE_THRESHOLD = 32
MESHLETS_ENSURE_MESHLET_CACHE_MESHLET_SIZE_THRESHOLD_2 = 4096
MESHLETS_MORTON_CODES_QUANTIZED_SETTING = 1023
MESHLETS_MORTON_AND_CELL_CODES_QUANTIZED_SETTING = 1023
MESHLETS_MORTON_CODES_QUANTIZED_SETTING_2 = 1023.0
MESHLETS_MORTON_AND_CELL_CODES_QUANTIZED_SETTING_2 = 1023.0
MESHLETS_DEFAULT_WHERE = 1e-12



class MeshletCacheError(RuntimeError):
    pass


@dataclass(frozen=True)
class MeshletCache:
    root: Path
    mesh_sha256: str
    meshlet_size: int
    ordered_faces: np.ndarray
    original_face_ids: np.ndarray
    offsets: np.ndarray
    counts: np.ndarray
    bounds_min_local: np.ndarray
    bounds_max_local: np.ndarray
    centers_local: np.ndarray
    radii_m: np.ndarray
    face_normals_local: np.ndarray
    indirect_commands: np.ndarray

    @classmethod
    def open(cls, root: Path, *, mmap_mode: str = MESHLETS_PARAM_OPEN_MMAP_MODE) -> "MeshletCache":
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise MeshletCacheError(f"meshlet manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        arrays = {
            name: np.load(root / file_name, mmap_mode=mmap_mode)
            for name, file_name in manifest["arrays"].items()
        }
        if len(arrays["offsets"]) != int(manifest["meshlet_count"]):
            raise MeshletCacheError("meshlet count differs from manifest")
        return cls(
            root=root,
            mesh_sha256=manifest["mesh_sha256"],
            meshlet_size=int(manifest["meshlet_size"]),
            ordered_faces=arrays["ordered_faces"],
            original_face_ids=arrays["original_face_ids"],
            offsets=arrays["offsets"],
            counts=arrays["counts"],
            bounds_min_local=arrays["bounds_min_local"],
            bounds_max_local=arrays["bounds_max_local"],
            centers_local=arrays["centers_local"],
            radii_m=arrays["radii_m"],
            face_normals_local=arrays["face_normals_local"],
            indirect_commands=arrays["indirect_commands"],
        )


@dataclass(frozen=True)
class MeshletWorldContext:
    """Immutable world-space meshlet values shared by every camera.

    The cache stores local float32 values to stay compact.  Expanding those
    values to world-space float64 for every tile was exact but needlessly
    repeated.  This context performs that conversion once per renderer.
    """

    centers_world: np.ndarray
    radii_m: np.ndarray

    @classmethod
    def from_cache(
        cls, cache: MeshletCache, mesh_origin_world: np.ndarray
    ) -> "MeshletWorldContext":
        return cls(
            centers_world=(
                np.asarray(cache.centers_local, dtype=np.float64)
                + np.asarray(mesh_origin_world, dtype=np.float64)
            ),
            radii_m=np.asarray(cache.radii_m, dtype=np.float64),
        )


@dataclass(frozen=True)
class CameraMeshletProjection:
    """Conservative camera projection reused by all tiles of one camera."""

    centers_world: np.ndarray
    depth: np.ndarray
    radius_m: np.ndarray
    depth_possible: np.ndarray
    uncertain: np.ndarray
    pixels: np.ndarray
    screen_radius_px: np.ndarray


def prepare_camera_meshlet_projection(
    cache: MeshletCache,
    mesh_origin_world: np.ndarray,
    camera: Camera,
    *,
    near_m: float = MESHLETS_DEFAULT_NEAR_M,
    far_m: float = MESHLETS_DEFAULT_FAR_M,
    distortion_safety: float = MESHLETS_DEFAULT_DISTORTION_SAFETY,
    pixel_margin: float = MESHLETS_DEFAULT_PIXEL_MARGIN,
    world_context: MeshletWorldContext | None = None,
) -> CameraMeshletProjection:
    """Project meshlet bounding spheres once for all tiles in a camera."""
    context = world_context or MeshletWorldContext.from_cache(
        cache, mesh_origin_world
    )
    camera_centers = world_to_camera(context.centers_world, camera)
    depth = camera_centers[:, 2]
    radius = context.radii_m
    depth_possible = (depth + radius >= near_m) & (depth - radius <= far_m)
    uncertain = depth <= radius + near_m
    pixels = np.full((len(depth), 2), np.nan, dtype=np.float64)
    screen_radius = np.zeros(len(depth), dtype=np.float64)
    safe = np.flatnonzero(depth_possible & ~uncertain)
    if len(safe):
        pixels[safe], _ = project_world_injective(
            context.centers_world[safe], camera
        )
        screen_radius[safe] = (
            max(abs(camera.fx), abs(camera.fy))
            * radius[safe]
            / np.maximum(depth[safe] - radius[safe], near_m)
            * distortion_safety
            + pixel_margin
        )
    return CameraMeshletProjection(
        centers_world=context.centers_world,
        depth=depth,
        radius_m=radius,
        depth_possible=depth_possible,
        uncertain=uncertain,
        pixels=pixels,
        screen_radius_px=screen_radius,
    )


def _split_by_3(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value, dtype=np.uint64) & np.uint64(0x3FF)
    result = (result | (result << np.uint64(16))) & np.uint64(0x30000FF)
    result = (result | (result << np.uint64(8))) & np.uint64(0x300F00F)
    result = (result | (result << np.uint64(4))) & np.uint64(0x30C30C3)
    result = (result | (result << np.uint64(2))) & np.uint64(0x9249249)
    return result


def _morton_codes(centroids: np.ndarray, minimum: np.ndarray, maximum: np.ndarray) -> np.ndarray:
    extent = np.maximum(maximum - minimum, MESHLETS_PARAM_MORTON_CODES_EXTENT)
    quantized = np.clip(np.rint((centroids - minimum) / extent * MESHLETS_MORTON_CODES_QUANTIZED_SETTING_2), 0, MESHLETS_MORTON_CODES_QUANTIZED_SETTING).astype(
        np.uint64
    )
    return _split_by_3(quantized[:, 0]) | (_split_by_3(quantized[:, 1]) << 1) | (
        _split_by_3(quantized[:, 2]) << 2
    )


def _morton_and_cell_codes(
    centroids: np.ndarray, minimum: np.ndarray, maximum: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    extent = np.maximum(maximum - minimum, MESHLETS_PARAM_MORTON_AND_CELL_CODES_EXTENT)
    quantized = np.clip(
        np.rint((centroids - minimum) / extent * MESHLETS_MORTON_AND_CELL_CODES_QUANTIZED_SETTING_2), 0, MESHLETS_MORTON_AND_CELL_CODES_QUANTIZED_SETTING
    ).astype(np.uint64)
    codes = _split_by_3(quantized[:, 0]) | (_split_by_3(quantized[:, 1]) << 1) | (
        _split_by_3(quantized[:, 2]) << 2
    )
    coarse = quantized >> np.uint64(5)
    cell_codes = _split_by_3(coarse[:, 0]) | (_split_by_3(coarse[:, 1]) << 1) | (
        _split_by_3(coarse[:, 2]) << 2
    )
    return codes, cell_codes


def ensure_meshlet_cache(
    mesh: MeshCache,
    *,
    meshlet_size: int = MESHLETS_DEFAULT_MESHLET_SIZE,
    progress: Callable[[str, int, int], None] | None = None,
) -> MeshletCache:
    if meshlet_size < MESHLETS_ENSURE_MESHLET_CACHE_MESHLET_SIZE_THRESHOLD or meshlet_size > MESHLETS_ENSURE_MESHLET_CACHE_MESHLET_SIZE_THRESHOLD_2:
        raise ValueError("meshlet_size must be between 32 and 4096")
    final_root = mesh.root / f"meshlets_{meshlet_size}"
    if final_root.exists():
        opened = MeshletCache.open(final_root)
        if opened.mesh_sha256 != mesh.mesh_sha256:
            raise MeshletCacheError("meshlet cache belongs to a different mesh")
        return opened

    face_count = len(mesh.faces)
    temporary = Path(tempfile.mkdtemp(prefix=f".{final_root.name}.", dir=mesh.root))
    try:
        centroid_path = temporary / "centroids.work.npy"
        centroids = np.lib.format.open_memmap(
            centroid_path, mode="w+", dtype=np.float32, shape=(face_count, 3)
        )
        minimum = np.full(3, np.inf, dtype=np.float64)
        maximum = np.full(3, -np.inf, dtype=np.float64)
        chunk_size = 500_000
        for start in range(0, face_count, chunk_size):
            end = min(face_count, start + chunk_size)
            triangles = np.asarray(mesh.positions[np.asarray(mesh.faces[start:end])], dtype=np.float32)
            values = triangles.mean(axis=1)
            centroids[start:end] = values
            minimum = np.minimum(minimum, values.min(axis=0))
            maximum = np.maximum(maximum, values.max(axis=0))
            if progress:
                progress("meshlet_centroids", end, face_count)
        codes, cell_codes = _morton_and_cell_codes(np.asarray(centroids), minimum, maximum)
        order = np.lexsort((codes, cell_codes)).astype(np.uint32, copy=False)
        ordered_cell_codes = cell_codes[order]
        del codes, cell_codes
        centroids.flush()
        del centroids

        ordered_faces = np.lib.format.open_memmap(
            temporary / "ordered_faces.npy", mode="w+", dtype=np.uint32, shape=(face_count, 3)
        )
        original_face_ids = np.lib.format.open_memmap(
            temporary / "original_face_ids.npy", mode="w+", dtype=np.uint32, shape=(face_count,)
        )
        normals = np.lib.format.open_memmap(
            temporary / "face_normals_local.npy", mode="w+", dtype=np.float32, shape=(face_count, 3)
        )
        for start in range(0, face_count, chunk_size):
            end = min(face_count, start + chunk_size)
            selected = order[start:end]
            face_values = np.asarray(mesh.faces[selected], dtype=np.uint32)
            ordered_faces[start:end] = face_values
            original_face_ids[start:end] = selected
            triangle = np.asarray(mesh.positions[face_values], dtype=np.float64)
            cross = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
            lengths = np.linalg.norm(cross, axis=1, keepdims=True)
            normals[selected] = np.divide(
                cross,
                lengths,
                out=np.zeros_like(cross),
                where=lengths > MESHLETS_DEFAULT_WHERE,
            ).astype(np.float32)
            if progress:
                progress("meshlet_reorder", end, face_count)

        cell_boundaries = np.concatenate(
            (
                np.asarray([0], dtype=np.int64),
                np.flatnonzero(ordered_cell_codes[1:] != ordered_cell_codes[:-1]) + 1,
                np.asarray([face_count], dtype=np.int64),
            )
        )
        offset_values: list[int] = []
        count_values: list[int] = []
        for cell_start, cell_end in zip(cell_boundaries[:-1], cell_boundaries[1:]):
            for start in range(int(cell_start), int(cell_end), meshlet_size):
                offset_values.append(start)
                count_values.append(min(meshlet_size, int(cell_end) - start))
        offsets = np.asarray(offset_values, dtype=np.uint64)
        counts = np.asarray(count_values, dtype=np.uint32)
        meshlet_count = len(offsets)
        bounds_min = np.empty((meshlet_count, 3), dtype=np.float32)
        bounds_max = np.empty((meshlet_count, 3), dtype=np.float32)
        centers = np.empty((meshlet_count, 3), dtype=np.float32)
        radii = np.empty(meshlet_count, dtype=np.float32)
        for index, (offset, count) in enumerate(zip(offsets, counts)):
            face_values = np.asarray(ordered_faces[int(offset) : int(offset) + int(count)])
            vertices = np.asarray(mesh.positions[face_values], dtype=np.float32).reshape(-1, 3)
            low = vertices.min(axis=0)
            high = vertices.max(axis=0)
            center = 0.5 * (low + high)
            bounds_min[index] = low
            bounds_max[index] = high
            centers[index] = center
            radii[index] = float(np.max(np.linalg.norm(vertices - center, axis=1), initial=0.0))
            if progress and (index + 1) % 1024 == 0:
                progress("meshlet_bounds", index + 1, meshlet_count)
        if progress:
            progress("meshlet_bounds", meshlet_count, meshlet_count)
        np.save(temporary / "offsets.npy", offsets, allow_pickle=False)
        np.save(temporary / "counts.npy", counts, allow_pickle=False)
        np.save(temporary / "bounds_min_local.npy", bounds_min, allow_pickle=False)
        np.save(temporary / "bounds_max_local.npy", bounds_max, allow_pickle=False)
        np.save(temporary / "centers_local.npy", centers, allow_pickle=False)
        np.save(temporary / "radii_m.npy", radii, allow_pickle=False)
        indirect_commands = np.column_stack(
            (
                counts.astype(np.uint64) * 3,
                np.ones(meshlet_count, dtype=np.uint64),
                offsets.astype(np.uint64) * 3,
                np.zeros(meshlet_count, dtype=np.uint64),
                np.arange(meshlet_count, dtype=np.uint64),
            )
        ).astype(np.uint32)
        np.save(temporary / "indirect_commands.npy", indirect_commands, allow_pickle=False)
        ordered_faces.flush()
        original_face_ids.flush()
        normals.flush()
        # The last NumPy slices retain Windows file mappings until their views
        # are explicitly released, which otherwise prevents the atomic rename.
        del face_values, vertices, triangle
        del ordered_faces, original_face_ids, normals
        centroid_path.unlink(missing_ok=True)
        atomic_write_json(
            temporary / "manifest.json",
            {
                "schema_version": "approach3_meshlet_cache_v1",
                "mesh_sha256": mesh.mesh_sha256,
                "meshlet_size": meshlet_size,
                "meshlet_count": meshlet_count,
                "face_count": face_count,
                "morton_bits_per_axis": 10,
                "arrays": {
                    "ordered_faces": "ordered_faces.npy",
                    "original_face_ids": "original_face_ids.npy",
                    "offsets": "offsets.npy",
                    "counts": "counts.npy",
                    "bounds_min_local": "bounds_min_local.npy",
                    "bounds_max_local": "bounds_max_local.npy",
                    "centers_local": "centers_local.npy",
                    "radii_m": "radii_m.npy",
                    "face_normals_local": "face_normals_local.npy",
                    "indirect_commands": "indirect_commands.npy",
                },
            },
        )
        os.replace(temporary, final_root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return MeshletCache.open(final_root)


def conservative_meshlet_selection(
    cache: MeshletCache,
    mesh_origin_world: np.ndarray,
    camera: Camera,
    *,
    roi_xyxy: tuple[int, int, int, int] | None = None,
    near_m: float = MESHLETS_DEFAULT_NEAR_M,
    far_m: float = MESHLETS_DEFAULT_FAR_M,
    distortion_safety: float = MESHLETS_DEFAULT_DISTORTION_SAFETY,
    pixel_margin: float = MESHLETS_DEFAULT_PIXEL_MARGIN,
    world_context: MeshletWorldContext | None = None,
    camera_projection: CameraMeshletProjection | None = None,
) -> np.ndarray:
    """Return a deliberately over-inclusive meshlet list for a camera tile."""
    projection = camera_projection or prepare_camera_meshlet_projection(
        cache,
        mesh_origin_world,
        camera,
        near_m=near_m,
        far_m=far_m,
        distortion_safety=distortion_safety,
        pixel_margin=pixel_margin,
        world_context=world_context,
    )
    depth_possible = projection.depth_possible
    if roi_xyxy is None:
        roi_xyxy = (0, 0, camera.width, camera.height)
    selected = np.flatnonzero(depth_possible)
    if not len(selected):
        return selected.astype(np.uint32)
    uncertain = projection.uncertain[selected]
    safe = selected[~uncertain]
    keep = np.zeros(len(selected), dtype=bool)
    keep[uncertain] = True
    if len(safe):
        pixels = projection.pixels[safe]
        screen_radius = projection.screen_radius_px[safe]
        x0, y0, x1, y1 = roi_xyxy
        intersects = (
            (pixels[:, 0] + screen_radius >= x0)
            & (pixels[:, 0] - screen_radius <= x1)
            & (pixels[:, 1] + screen_radius >= y0)
            & (pixels[:, 1] - screen_radius <= y1)
        )
        # A center outside the injective distortion domain is not evidence
        # that its bounding sphere misses the image. Keep that meshlet as a
        # conservative occluder; the fragment-stage domain guard removes any
        # folded projection without introducing a culling false negative.
        intersects |= ~np.all(np.isfinite(pixels), axis=1)
        keep[~uncertain] = intersects
    return selected[keep].astype(np.uint32)


def selected_face_arrays(
    cache: MeshletCache, meshlet_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    ordered_chunks: list[np.ndarray] = []
    face_id_chunks: list[np.ndarray] = []
    for meshlet_id in np.asarray(meshlet_ids, dtype=np.int64):
        offset = int(cache.offsets[meshlet_id])
        count = int(cache.counts[meshlet_id])
        ordered_chunks.append(np.asarray(cache.ordered_faces[offset : offset + count]))
        face_id_chunks.append(np.asarray(cache.original_face_ids[offset : offset + count]))
    if not ordered_chunks:
        return np.empty((0, 3), dtype=np.uint32), np.empty(0, dtype=np.uint32)
    return (
        np.ascontiguousarray(np.concatenate(ordered_chunks), dtype=np.uint32),
        np.ascontiguousarray(np.concatenate(face_id_chunks), dtype=np.uint32),
    )
