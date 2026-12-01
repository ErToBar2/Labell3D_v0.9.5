from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .camera import TrustedInputAlignment, project_world_physical
from .candidates import capture_regions
from .checkpoints import CheckpointStore
from .config import LoadedConfiguration
from .gpu_renderer import ModernGLGBufferRenderer
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .inputs import discover_polygon_label_files, load_cameras, load_polygon_labels
from .learned_verifier import DiskLightGlueBorderlineVerifier
from .mesh_cache import MeshCache, build_mesh_cache
from .metrics import (
    appearance_metrics,
    appearance_metrics_cached,
    connected_component_masks,
    geometry_metrics,
    prepare_appearance_cache,
    surface_gradient_retention,
)
from .models import Camera, PolygonLabel, SurfacePaintFragment
from .paint_renderer import ModernGLImageCentricRenderer, PaintBatch
from .progress import ProgressReporter, SingleRunLock
from .rle import encode_binary_mask_roi
from .serialization import fragment_from_dict, fragment_to_dict, label_to_dict
from .source_evidence import source_appearance_support, split_source_evidence
from .surface_paint import clip_face_to_label, fragment_world_vertices
from .surface_samples import (
    bilinear_sample,
    sample_fragment_appearance,
    sample_to_dict,
)
from .surface_union import exact_surface_overlap_aliases

# Sampling and execution defaults.
PIPELINE_PARAM_CONSERVATIVE_FRUSTUM_REGIONS_MARGIN_X_MARGIN_Y = 0.25
PIPELINE_PARAM_LOAD_INPUTS_UNCALIBRATED_SOURCE_POLICY = 'error'


# Module parameters. Explicit configuration overrides take precedence.
PIPELINE_DEFAULT_PADDING_PX = 16
PIPELINE_PROJECTED_CLIPPED_FRACTION_AREA_THRESHOLD = 1e-09
PIPELINE_PROJECTED_CLIPPED_FRACTION_DEPTH_THRESHOLD = 0.05
PIPELINE_CONSERVATIVE_FRUSTUM_REGIONS_DEPTH_THRESHOLD = 0.05
PIPELINE_PROJECT_SOURCES_LEN_ORDERED_SAMPLES_THRESHOLD = 2048
PIPELINE_DEFAULT_MAXIMUM_SAMPLES = 256
PIPELINE_DEFAULT_CONNECTIVITY = 8
PIPELINE_DEFAULT_GRADIENT_RETENTION = 0.0
PIPELINE_PROJECT_SOURCES_KEY_SETTING = 9
PIPELINE_PROJECT_SOURCES_SAMPLE_INDICES_SETTING = 2048
PIPELINE_RENDER_TARGETS_COMPONENT_UNCLIPPED_SETTING = 0.001
PIPELINE_DEFAULT_TRANSVERSE_WIDTH_P20_PX = 0.0
PIPELINE_DEFAULT_AREA_PX = 0.0
PIPELINE_DEFAULT_LONG_AXIS_PX = 0.0
PIPELINE_DEFAULT_SHORT_AXIS_PX = 0.0
PIPELINE_DEFAULT_SURFACE_AREA_M2 = 0.0



class PipelineError(RuntimeError):
    pass


def _camera_key(value: str) -> str:
    return Path(value).stem.casefold()


def _label_mask(label: PolygonLabel) -> np.ndarray:
    mask = np.zeros((label.image_height, label.image_width), dtype=np.uint8)
    vertices = np.rint(np.asarray(label.pixel_vertices)).astype(np.int32)
    cv2.fillPoly(mask, [vertices], 1)
    return mask.astype(bool)


def _input_manifest(configuration: LoadedConfiguration, cameras: tuple[Camera, ...], labels: tuple[PolygonLabel, ...]) -> dict[str, Any]:
    label_files = discover_polygon_label_files(configuration.paths.mapping_gt_root)
    calibrated_camera_ids = {camera.camera_id.casefold() for camera in cameras}
    uncalibrated_sources = [
        {
            "relative_path": path.relative_to(configuration.paths.mapping_gt_root).as_posix(),
            "sha256": sha256_file(path),
            "reason_code": "missing_calibrated_camera",
        }
        for path in label_files
        if path.stem.casefold() not in calibrated_camera_ids
    ]
    return {
        "schema_version": "approach3_input_manifest_v2",
        "project_id": configuration.pipeline["project_id"],
        "production_inputs_complete": configuration.paths.production_inputs_complete,
        "provisional_development_snapshot": not configuration.paths.production_inputs_complete,
        "class_ids": [0],
        "label_enlargement_factor": 1.0,
        "camera_count": len(cameras),
        "class0_polygon_count": len(labels),
        "source_label_file_count": len(label_files),
        "uncalibrated_source_label_count": len(uncalibrated_sources),
        "uncalibrated_source_labels": uncalibrated_sources,
        "camera_csv_sha256": sha256_file(configuration.paths.camera_csv),
        "label_files": [
            {
                "relative_path": path.relative_to(configuration.paths.mapping_gt_root).as_posix(),
                "sha256": sha256_file(path),
            }
            for path in label_files
        ],
        "labels": [label_to_dict(label) for label in labels],
    }


def _serialize_evidence(component: object) -> dict[str, Any]:
    return {
        "component_id": component.component_id,
        "status": component.status,
        "reason_codes": list(component.reason_codes),
        "pixel_count": component.pixel_count,
        "core_pixel_count": component.core_pixel_count,
        "median_depth_m": component.median_depth_m,
        "appearance_support_p75": component.appearance_support_p75,
        "boundary_fraction": component.boundary_fraction,
        "primitive_ids": list(component.primitive_ids),
    }


def _region_source_metrics(
    label: PolygonLabel, image: np.ndarray, appearance_cache: object | None = None
) -> dict[str, float]:
    mask = _label_mask(label)
    appearance = (
        appearance_metrics_cached(appearance_cache, mask, gradient_retention=1.0)
        if appearance_cache is not None
        else appearance_metrics(image, mask, gradient_retention=1.0)
    )
    geometry = geometry_metrics(mask)
    return {
        "area_px": float(mask.sum()),
        "long_axis_px": geometry["projected_long_axis_px"],
        "short_axis_px": geometry["projected_short_axis_px"],
        "transverse_width_p20_px": geometry["transverse_width_p20_px"],
        "gradient_mean": appearance["interior_gradient_mean"],
    }


def _region_world_bounds(
    fragments: tuple[SurfacePaintFragment, ...],
    mesh: MeshCache,
    aliases: dict[str, str],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    values: dict[str, list[np.ndarray]] = defaultdict(list)
    for fragment in fragments:
        triangle = np.asarray(mesh.positions[list(fragment.vertex_ids)], dtype=np.float64) + mesh.origin_world
        values[aliases[fragment.region_id]].append(fragment_world_vertices(fragment, triangle))
    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for region_id, arrays in values.items():
        vertices = np.concatenate(arrays, axis=0)
        result[region_id] = (vertices.min(axis=0), vertices.max(axis=0))
    return result


def _region_world_points(
    fragments: tuple[SurfacePaintFragment, ...],
    mesh: MeshCache,
    aliases: dict[str, str],
) -> dict[str, np.ndarray]:
    values: dict[str, list[np.ndarray]] = defaultdict(list)
    for fragment in fragments:
        triangle = np.asarray(mesh.positions[list(fragment.vertex_ids)], dtype=np.float64) + mesh.origin_world
        values[aliases[fragment.region_id]].append(fragment_world_vertices(fragment, triangle))
    return {region_id: np.concatenate(arrays, axis=0) for region_id, arrays in values.items()}


def _projected_clipped_fraction(points_world: np.ndarray, camera: Camera) -> float:
    projected, depth = project_world_physical(points_world, camera)
    front = (depth > PIPELINE_PROJECTED_CLIPPED_FRACTION_DEPTH_THRESHOLD) & np.isfinite(projected).all(axis=1)
    if not np.any(front):
        return 1.0
    points = projected[front]
    minimum_x, minimum_y = np.min(points, axis=0)
    maximum_x, maximum_y = np.max(points, axis=0)
    area = max(0.0, maximum_x-minimum_x) * max(0.0, maximum_y-minimum_y)
    if area <= PIPELINE_PROJECTED_CLIPPED_FRACTION_AREA_THRESHOLD:
        return 1.0
    clipped_width = max(0.0, min(maximum_x, camera.width)-max(minimum_x, 0.0))
    clipped_height = max(0.0, min(maximum_y, camera.height)-max(minimum_y, 0.0))
    return float(np.clip(1.0-(clipped_width*clipped_height)/area, 0.0, 1.0))


def _projected_roi(
    points_world: np.ndarray, camera: Camera, *, padding_px: int = PIPELINE_DEFAULT_PADDING_PX
) -> tuple[int, int, int, int] | None:
    projected, depth = project_world_physical(points_world, camera)
    points = projected[(depth > 0.05) & np.isfinite(projected).all(axis=1)]
    if not len(points):
        return None
    x0 = max(0, int(np.floor(points[:, 0].min()))-padding_px)
    y0 = max(0, int(np.floor(points[:, 1].min()))-padding_px)
    x1 = min(camera.width, int(np.ceil(points[:, 0].max()))+padding_px+1)
    y1 = min(camera.height, int(np.ceil(points[:, 1].max()))+padding_px+1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _conservative_frustum_regions(
    camera: Camera, bounds: dict[str, tuple[np.ndarray, np.ndarray]]
) -> set[str]:
    result: set[str] = set()
    margin_x, margin_y = camera.width * PIPELINE_PARAM_CONSERVATIVE_FRUSTUM_REGIONS_MARGIN_X_MARGIN_Y, camera.height * PIPELINE_PARAM_CONSERVATIVE_FRUSTUM_REGIONS_MARGIN_X_MARGIN_Y
    for region_id, (minimum, maximum) in bounds.items():
        corners = np.asarray(
            [
                (x, y, z)
                for x in (minimum[0], maximum[0])
                for y in (minimum[1], maximum[1])
                for z in (minimum[2], maximum[2])
            ],
            dtype=np.float64,
        )
        projected, depth = project_world_physical(corners, camera)
        front_depth = depth > PIPELINE_CONSERVATIVE_FRUSTUM_REGIONS_DEPTH_THRESHOLD
        front = front_depth & np.isfinite(projected).all(axis=1)
        if not np.any(front):
            # A large 3D bound can cross the physical view although all of its
            # corners lie outside the radial sensor domain.  Retain it for the
            # exact pass rather than accepting a folded Brown projection or
            # creating a coarse-stage false negative.
            if np.any(front_depth):
                result.add(region_id)
            continue
        visible = projected[front]
        if (
            float(visible[:, 0].max()) >= -margin_x
            and float(visible[:, 0].min()) <= camera.width + margin_x
            and float(visible[:, 1].max()) >= -margin_y
            and float(visible[:, 1].min()) <= camera.height + margin_y
        ):
            result.add(region_id)
    return result


def _region_surface_areas(
    fragments: tuple[SurfacePaintFragment, ...],
    mesh: MeshCache,
    aliases: dict[str, str],
) -> dict[str, float]:
    by_region_face: dict[tuple[str, int], list[Polygon]] = defaultdict(list)
    face_vertex_ids: dict[int, tuple[int, int, int]] = {}
    for fragment in fragments:
        canonical = aliases[fragment.region_id]
        by_region_face[(canonical, fragment.face_id)].append(
            Polygon([(vertex[0], vertex[1]) for vertex in fragment.barycentric_vertices])
        )
        face_vertex_ids[fragment.face_id] = fragment.vertex_ids
    areas: dict[str, float] = defaultdict(float)
    for (region_id, face_id), polygons in by_region_face.items():
        vertex_ids = face_vertex_ids[face_id]
        triangle = np.asarray(mesh.positions[list(vertex_ids)], dtype=np.float64)
        world_area = 0.5 * float(
            np.linalg.norm(np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0]))
        )
        barycentric_area = float(unary_union(polygons).area)
        areas[region_id] += 2.0 * world_area * barycentric_area
    return dict(areas)


class Approach3Pipeline:
    def __init__(self, configuration: LoadedConfiguration):
        self.configuration = configuration
        run_name = configuration.pipeline["checkpoints"]["run_name"]
        self.run_root = configuration.paths.validate_write_target(configuration.paths.run_root / run_name)
        self.cache_root = configuration.paths.validate_write_target(configuration.paths.cache_root)
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.progress = ProgressReporter(self.run_root / "pipeline_state.json")
        self.lock = SingleRunLock(self.run_root / "pipeline.lock")

    def load_inputs(self) -> tuple[tuple[Camera, ...], tuple[PolygonLabel, ...], dict[str, Any]]:
        cameras = load_cameras(self.configuration.paths.camera_csv, self.configuration.paths.image_root)
        dimensions = {camera.camera_id.casefold(): (camera.width, camera.height) for camera in cameras}
        labels = load_polygon_labels(
            self.configuration.paths.mapping_gt_root,
            dimensions,
            class_ids=(0,),
            label_enlargement_factor=1.0,
            skip_uncalibrated_camera_labels=(
                self.configuration.pipeline.get("uncalibrated_source_policy", PIPELINE_PARAM_LOAD_INPUTS_UNCALIBRATED_SOURCE_POLICY)
                == "record_and_skip"
            ),
        )
        manifest = _input_manifest(self.configuration, cameras, labels)
        manifest["input_identity"] = canonical_json_sha256(manifest)
        return cameras, labels, manifest

    def prepare_inputs(self) -> tuple[tuple[Camera, ...], tuple[PolygonLabel, ...], dict[str, Any]]:
        self.progress.update(stage="input_preparation", completed=0, total=1, current_id="inventory")
        cameras, labels, manifest = self.load_inputs()
        path = self.run_root / "input_manifest.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing != manifest:
                raise PipelineError("raw input snapshot changed; use a new run name")
        else:
            atomic_write_json(path, manifest)
        self.progress.update(
            stage="input_preparation", completed=1, total=1,
            current_id="inventory", status="stage_complete"
        )
        return cameras, labels, manifest

    def build_mesh(self) -> MeshCache:
        self.progress.update(stage="mesh_cache", completed=0, total=1, current_id="shifted_obj")
        mesh = build_mesh_cache(
            self.configuration.paths.mesh_obj,
            self.cache_root,
            progress=lambda phase, completed, total: self.progress.update(
                stage=f"mesh_cache_{phase}",
                completed=completed,
                total=total,
                current_id="shifted_obj",
            ),
        )
        self.progress.update(
            stage="mesh_cache", completed=1, total=1,
            current_id=mesh.mesh_sha256[:12], status="stage_complete"
        )
        return mesh

    def project_sources(
        self,
        cameras: tuple[Camera, ...],
        labels: tuple[PolygonLabel, ...],
        mesh: MeshCache,
        run_identity: str,
    ) -> tuple[SurfacePaintFragment, ...]:
        grouped: dict[str, list[PolygonLabel]] = defaultdict(list)
        for label in labels:
            grouped[label.source_camera_id.casefold()].append(label)
        camera_map = {camera.camera_id.casefold(): camera for camera in cameras}
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=run_identity)
        renderer = ModernGLGBufferRenderer(mesh.positions, mesh.faces, mesh.origin_world)
        source_config = self.configuration.pipeline["source_surface"]
        completed = 0
        total = len(grouped)
        try:
            for camera_key, camera_labels in sorted(grouped.items()):
                camera = camera_map[camera_key]
                existing = store.read_unit("surface_evidence", camera.camera_id)
                if existing is not None:
                    completed += 1
                    self.progress.update(stage="source_surface_evidence", completed=completed, total=total, current_id=camera.camera_id)
                    continue
                if camera.image_path is None:
                    raise PipelineError(f"source image is unavailable: {camera.camera_id}")
                aligned = TrustedInputAlignment().align(camera).camera
                gbuffer = renderer.render(aligned)
                image = np.asarray(Image.open(camera.image_path).convert("RGB"))
                support = source_appearance_support(image)
                source_appearance_cache = prepare_appearance_cache(image)
                source_gradient_image = source_appearance_cache.gradient
                source_luminance_image = source_appearance_cache.luminance
                label_records: list[dict[str, Any]] = []
                for label in sorted(camera_labels, key=lambda item: item.region_id):
                    mask = _label_mask(label)
                    components = split_source_evidence(
                        label_mask=mask,
                        primitive_id=gbuffer.primitive_id,
                        linear_depth=gbuffer.linear_depth,
                        world_normal=gbuffer.world_normal,
                        appearance_support=support,
                        depth_absolute_m=float(source_config["component_depth_absolute_m"]),
                        depth_relative=float(source_config["component_depth_relative"]),
                        normal_degrees=float(source_config["component_normal_degrees"]),
                        minimum_component_pixels=int(source_config["minimum_component_pixels"]),
                        minimum_core_pixels=int(source_config["minimum_core_pixels"]),
                        minimum_appearance_support=float(source_config["minimum_appearance_support"]),
                    )
                    face_ids = sorted(
                        {
                            face_id
                            for component in components
                            if component.status == "accepted"
                            for face_id in component.primitive_ids
                        }
                    )
                    fragments: list[SurfacePaintFragment] = []
                    for face_id in face_ids:
                        vertex_ids = tuple(int(value) for value in mesh.faces[face_id])
                        triangle_world = np.asarray(mesh.positions[list(vertex_ids)], dtype=np.float64) + mesh.origin_world
                        fragments.extend(
                            clip_face_to_label(
                                triangle_world=triangle_world,
                                vertex_ids=vertex_ids,
                                face_id=face_id,
                                camera=aligned,
                                label=label,
                                tolerance_px=float(source_config["maximum_roundtrip_error_px"]),
                                maximum_depth=int(source_config["maximum_distortion_subdivision_depth"]),
                                edge_precision=int(source_config["shared_edge_parameter_precision"]),
                            )
                        )
                    samples: dict[tuple[int, tuple[float, float, float]], dict[str, object]] = {}
                    for fragment in fragments:
                        triangle_world = (
                            np.asarray(mesh.positions[list(fragment.vertex_ids)], dtype=np.float64)
                            + mesh.origin_world
                        )
                        for sample in sample_fragment_appearance(
                            fragment,
                            triangle_world,
                            aligned,
                            source_gradient_image,
                            source_luminance_image,
                            maximum_samples=PIPELINE_DEFAULT_MAXIMUM_SAMPLES,
                        ):
                            key = (sample.face_id, tuple(round(value, PIPELINE_PROJECT_SOURCES_KEY_SETTING) for value in sample.barycentric))
                            samples[key] = sample_to_dict(sample)
                    ordered_samples = [samples[key] for key in sorted(samples)]
                    if len(ordered_samples) > PIPELINE_PROJECT_SOURCES_LEN_ORDERED_SAMPLES_THRESHOLD:
                        sample_indices = np.linspace(0, len(ordered_samples)-1, PIPELINE_PROJECT_SOURCES_SAMPLE_INDICES_SETTING).round().astype(int)
                        ordered_samples = [ordered_samples[index] for index in sample_indices]
                    label_records.append(
                        {
                            "label": label_to_dict(label),
                            "source_metrics": _region_source_metrics(
                                label, image, source_appearance_cache
                            ),
                            "evidence_components": [_serialize_evidence(component) for component in components],
                            "accepted_face_count": len(face_ids),
                            "fragments": [fragment_to_dict(fragment) for fragment in fragments],
                            "surface_appearance_samples": ordered_samples,
                            "status": "accepted" if fragments else "no_accepted_surface_evidence",
                        }
                    )
                store.write_unit(
                    "surface_evidence",
                    camera.camera_id,
                    {
                        "camera_id": camera.camera_id,
                        "alignment_provider": "trusted_input_alignment_v1",
                        "labels": label_records,
                    },
                )
                completed += 1
                self.progress.update(stage="source_surface_evidence", completed=completed, total=total, current_id=camera.camera_id)
        finally:
            renderer.release()
        store.freeze_stage("surface_evidence")
        fragments: list[SurfacePaintFragment] = []
        for camera_key in sorted(grouped):
            camera = camera_map[camera_key]
            payload = store.read_unit("surface_evidence", camera.camera_id)
            if payload:
                for label_record in payload["labels"]:
                    fragments.extend(fragment_from_dict(item) for item in label_record["fragments"])
        return tuple(fragments)

    def _source_metric_index(
        self, store: CheckpointStore, aliases: dict[str, str]
    ) -> dict[str, dict[str, float]]:
        collected: dict[str, list[dict[str, float]]] = defaultdict(list)
        surface_root = self.run_root / "checkpoints" / "surface_evidence"
        for path in sorted(surface_root.glob("*.json")):
            payload = store.read_unit("surface_evidence", path.stem)
            if payload:
                for record in payload["labels"]:
                    raw_id = record["label"]["region_id"]
                    collected[aliases.get(raw_id, raw_id)].append(record["source_metrics"])
        return {
            region_id: {
                "area_px": float(np.median([item["area_px"] for item in values])),
                "long_axis_px": float(np.median([item["long_axis_px"] for item in values])),
                "short_axis_px": float(np.median([item["short_axis_px"] for item in values])),
                "transverse_width_p20_px": float(np.median([item["transverse_width_p20_px"] for item in values])),
                "gradient_mean": float(np.median([item["gradient_mean"] for item in values])),
            }
            for region_id, values in collected.items()
        }

    def _surface_sample_index(
        self, store: CheckpointStore, mesh: MeshCache, aliases: dict[str, str]
    ) -> dict[str, dict[str, np.ndarray]]:
        result: dict[str, dict[str, np.ndarray]] = {}
        surface_root = self.run_root / "checkpoints" / "surface_evidence"
        for path in sorted(surface_root.glob("*.json")):
            payload = store.read_unit("surface_evidence", path.stem)
            if not payload:
                continue
            for record in payload["labels"]:
                world_points: list[np.ndarray] = []
                source_gradients: list[float] = []
                for sample in record.get("surface_appearance_samples", []):
                    face_id = int(sample["face_id"])
                    vertex_ids = np.asarray(mesh.faces[face_id], dtype=np.int64)
                    triangle = np.asarray(mesh.positions[vertex_ids], dtype=np.float64) + mesh.origin_world
                    barycentric = np.asarray(sample["barycentric"], dtype=np.float64)
                    world_points.append(barycentric @ triangle)
                    source_gradients.append(float(sample["source_gradient"]))
                raw_id = record["label"]["region_id"]
                canonical = aliases.get(raw_id, raw_id)
                existing = result.get(canonical)
                new_world = np.asarray(world_points, dtype=np.float64).reshape(-1, 3)
                new_gradients = np.asarray(source_gradients, dtype=np.float64)
                if existing is None:
                    result[canonical] = {"world_points": new_world, "source_gradients": new_gradients}
                else:
                    existing["world_points"] = np.concatenate((existing["world_points"], new_world), axis=0)
                    existing["source_gradients"] = np.concatenate((existing["source_gradients"], new_gradients))
        return result

    def render_targets(
        self,
        cameras: tuple[Camera, ...],
        mesh: MeshCache,
        fragments: tuple[SurfacePaintFragment, ...],
        run_identity: str,
    ) -> None:
        if not fragments:
            raise PipelineError("no accepted source surface paint is available")
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=run_identity)
        aliases = exact_surface_overlap_aliases(fragments)
        alias_document = {
            "schema_version": "approach3_exact_surface_overlap_groups_v1",
            "rule": "positive_triangle_local_intersection_area_only",
            "aliases": aliases,
            "groups": {
                canonical: sorted(raw for raw, target in aliases.items() if target == canonical)
                for canonical in sorted(set(aliases.values()))
            },
        }
        alias_path = self.run_root / "exact_surface_overlap_groups.json"
        if alias_path.exists() and json.loads(alias_path.read_text(encoding="utf-8")) != alias_document:
            raise PipelineError("exact surface-overlap groups changed; use a new run name")
        if not alias_path.exists():
            atomic_write_json(alias_path, alias_document)
        source_metrics = self._source_metric_index(store, aliases)
        surface_samples = self._surface_sample_index(store, mesh, aliases)
        paint = PaintBatch.from_fragments(
            fragments, mesh.positions, mesh.origin_world, region_aliases=aliases
        )
        region_bounds = _region_world_bounds(fragments, mesh, aliases)
        region_points = _region_world_points(fragments, mesh, aliases)
        region_surface_areas = _region_surface_areas(fragments, mesh, aliases)
        input_manifest = json.loads((self.run_root / "input_manifest.json").read_text(encoding="utf-8"))
        label_by_canonical: dict[str, dict[str, Any]] = {}
        for label in input_manifest["labels"]:
            canonical = aliases.get(label["region_id"], label["region_id"])
            label_by_canonical.setdefault(canonical, label)
        camera_by_id = {camera.camera_id: camera for camera in cameras}
        appearance_capture = self.configuration.pipeline["appearance_capture"]
        learned_verifier = (
            DiskLightGlueBorderlineVerifier(
                minimum_matches=int(appearance_capture["learned_minimum_matches"])
            )
            if bool(appearance_capture["learned_borderline_enabled"])
            else None
        )
        renderer = ModernGLImageCentricRenderer(mesh.positions, mesh.faces, mesh.origin_world, paint)
        capture = self.configuration.pipeline["candidate_capture"]
        rendering = self.configuration.pipeline["rendering"]
        completed = 0
        total = len(cameras)
        try:
            for camera in cameras:
                if store.read_unit("candidate_store", camera.camera_id) is not None:
                    completed += 1
                    self.progress.update(stage="target_camera_render", completed=completed, total=total, current_id=camera.camera_id)
                    continue
                low = renderer.render(
                    camera,
                    scale=1.0 / float(capture["low_resolution_divisor"]),
                    near=float(rendering["near_plane_m"]),
                    far=float(rendering["far_plane_m"]),
                    depth_tolerance_m=float(rendering["depth_tolerance_m"]),
                    shared_edge_depth_tolerance_m=float(rendering["shared_edge_depth_tolerance_m"]),
                )
                low_regions = capture_regions(
                    low.region_id,
                    low.numeric_region_ids,
                    minimum_coverage_pixels=1,
                    minimum_extent_px=1.0,
                )
                coarse_region_ids = {item.region_id for item in low_regions}
                coarse_region_ids.update(_conservative_frustum_regions(camera, region_bounds))
                if not coarse_region_ids:
                    payload = {"camera_id": camera.camera_id, "image_available": camera.image_path is not None, "candidates": [], "coarse_region_count": 0}
                else:
                    full = renderer.render(
                        camera,
                        near=float(rendering["near_plane_m"]),
                        far=float(rendering["far_plane_m"]),
                        depth_tolerance_m=float(rendering["depth_tolerance_m"]),
                        shared_edge_depth_tolerance_m=float(rendering["shared_edge_depth_tolerance_m"]),
                    )
                    image = np.asarray(Image.open(camera.image_path).convert("RGB")) if camera.image_path else None
                    target_appearance_cache = prepare_appearance_cache(image) if image is not None else None
                    target_gradient_image = (
                        target_appearance_cache.gradient if target_appearance_cache is not None else None
                    )
                    candidates: list[dict[str, Any]] = []
                    for coarse_region_id in sorted(coarse_region_ids):
                        numeric_id = full.numeric_region_ids[coarse_region_id]
                        roi = _projected_roi(region_points[coarse_region_id], camera)
                        if roi is None:
                            continue
                        x0, y0, x1, y1 = roi
                        visible_mask = full.region_id[y0:y1, x0:x1] == numeric_id
                        projected_mask = full.projected_region_id[y0:y1, x0:x1] == numeric_id
                        visible_count = int(visible_mask.sum())
                        if visible_count == 0:
                            continue
                        ys, xs = np.nonzero(visible_mask)
                        extent = float(max(xs.max()-xs.min()+1, ys.max()-ys.min()+1))
                        visible_fraction = visible_count / max(1, int(projected_mask.sum()))
                        if (
                            visible_count < int(capture["minimum_coverage_pixels"])
                            or extent < float(capture["minimum_extent_px"])
                            or visible_fraction < float(capture["minimum_visible_fraction"])
                        ):
                            candidates.append(
                                {
                                    "region_id": coarse_region_id,
                                    "capture_status": "below_permissive_floor",
                                    "coverage_pixels": visible_count,
                                    "extent_px": extent,
                                    "visible_fraction": visible_fraction,
                                }
                            )
                            continue
                        components: list[dict[str, Any]] = []
                        source = source_metrics.get(coarse_region_id, {})
                        clipped_fraction = _projected_clipped_fraction(
                            region_points[coarse_region_id], camera
                        )
                        projected_in_image = int(projected_mask.sum())
                        region_center = 0.5 * (
                            region_bounds[coarse_region_id][0] + region_bounds[coarse_region_id][1]
                        )
                        camera_distance = float(np.linalg.norm(camera.center_world-region_center))
                        _, projected_component_labels = cv2.connectedComponents(
                            projected_mask.astype(np.uint8), connectivity=PIPELINE_DEFAULT_CONNECTIVITY
                        )
                        for component_index, component in enumerate(connected_component_masks(visible_mask, minimum_pixels=1)):
                            incidence_roi = full.incidence[y0:y1, x0:x1]
                            normal_roi = full.world_normal[y0:y1, x0:x1]
                            incidence = incidence_roi[component]
                            normals = normal_roi[component]
                            supporting_labels = np.unique(projected_component_labels[component])
                            supporting_labels = supporting_labels[supporting_labels > 0]
                            component_unoccluded = int(
                                np.count_nonzero(np.isin(projected_component_labels, supporting_labels))
                            ) if len(supporting_labels) else projected_in_image
                            component_unclipped = int(
                                round(component_unoccluded / max(1.0-clipped_fraction, PIPELINE_RENDER_TARGETS_COMPONENT_UNCLIPPED_SETTING))
                            )
                            geometry = geometry_metrics(
                                component,
                                projected_unoccluded_pixels=component_unoccluded,
                                projected_unclipped_pixels=component_unclipped,
                                incidence_values=incidence,
                                normal_values=normals,
                                source_transverse_width_px=float(source.get("transverse_width_p20_px", PIPELINE_DEFAULT_TRANSVERSE_WIDTH_P20_PX)),
                                source_area_px=float(source.get("area_px", PIPELINE_DEFAULT_AREA_PX)),
                                source_long_axis_px=float(source.get("long_axis_px", PIPELINE_DEFAULT_LONG_AXIS_PX)),
                                source_short_axis_px=float(source.get("short_axis_px", PIPELINE_DEFAULT_SHORT_AXIS_PX)),
                                surface_area_m2=(
                                    float(region_surface_areas.get(coarse_region_id, PIPELINE_DEFAULT_SURFACE_AREA_M2))
                                    * component_unoccluded / max(projected_in_image, 1)
                                ),
                                image_shape=(camera.height, camera.width),
                                offset_xy=(x0, y0),
                            )
                            geometry["camera_distance_m"] = camera_distance
                            if image is None:
                                appearance = {"image_quality_unavailable": 1.0, "gradient_retention": 0.0}
                            else:
                                sample_set = surface_samples.get(coarse_region_id)
                                retained_source = np.asarray([], dtype=np.float64)
                                retained_target = np.asarray([], dtype=np.float64)
                                if sample_set is not None and len(sample_set["world_points"]):
                                    sample_pixels, sample_depth = project_world_physical(
                                        sample_set["world_points"], camera
                                    )
                                    finite_samples = np.isfinite(sample_pixels).all(axis=1)
                                    rounded = np.zeros_like(sample_pixels, dtype=np.int64)
                                    rounded[finite_samples] = np.rint(
                                        sample_pixels[finite_samples]
                                    ).astype(np.int64)
                                    inside = (
                                        finite_samples & (sample_depth > 0)
                                        & (rounded[:, 0] >= 0) & (rounded[:, 0] < camera.width)
                                        & (rounded[:, 1] >= 0) & (rounded[:, 1] < camera.height)
                                    )
                                    visible_samples = np.zeros(len(rounded), dtype=bool)
                                    valid_indices = np.flatnonzero(inside)
                                    if len(valid_indices):
                                        local_x = rounded[valid_indices, 0] - x0
                                        local_y = rounded[valid_indices, 1] - y0
                                        within_roi = (
                                            (local_x >= 0) & (local_x < x1-x0)
                                            & (local_y >= 0) & (local_y < y1-y0)
                                        )
                                        contained = valid_indices[within_roi]
                                        visible_samples[contained] = component[
                                            local_y[within_roi], local_x[within_roi]
                                        ]
                                    retained_source = sample_set["source_gradients"][visible_samples]
                                    retained_target = bilinear_sample(
                                        target_gradient_image, sample_pixels[visible_samples]
                                    )
                                retention = surface_gradient_retention(retained_source, retained_target)
                                target_appearance = appearance_metrics_cached(
                                    target_appearance_cache,
                                    component,
                                    gradient_retention=retention,
                                    offset_xy=(x0, y0),
                                )
                                target_appearance["surface_sample_count"] = float(len(retained_source))
                                appearance = target_appearance
                            learned_status = "not_evaluated"
                            retention_value = float(appearance.get("gradient_retention", PIPELINE_DEFAULT_GRADIENT_RETENTION))
                            if (
                                learned_verifier is not None
                                and float(appearance_capture["learned_gradient_retention_minimum"])
                                <= retention_value
                                <= float(appearance_capture["learned_gradient_retention_maximum"])
                                and image is not None
                            ):
                                source_label = label_by_canonical[coarse_region_id]
                                source_camera = camera_by_id.get(source_label["source_camera_id"])
                                learned_result = learned_verifier.verify(
                                    {
                                        "source_image_path": source_camera.image_path if source_camera else None,
                                        "target_image": image,
                                        "source_polygon": source_label["pixel_vertices"],
                                        "target_mask": component,
                                        "target_mask_offset_xy": (x0, y0),
                                    }
                                )
                                learned_status = (
                                    "pass" if learned_result is True
                                    else "reject" if learned_result is False
                                    else "unavailable"
                                )
                            components.append(
                                {
                                    "component_id": component_index,
                                    "mask_rle": encode_binary_mask_roi(
                                        component,
                                        image_shape=(camera.height, camera.width),
                                        offset_xy=(x0, y0),
                                    ),
                                    "geometry_metrics": geometry,
                                    "appearance_metrics": appearance,
                                    "learned_verification": learned_status,
                                }
                            )
                        candidates.append(
                            {
                                "region_id": coarse_region_id,
                                "capture_status": "captured",
                                "coverage_pixels": visible_count,
                                "extent_px": extent,
                                "visible_fraction": visible_fraction,
                                "components": components,
                            }
                        )
                    optical_axis = camera.world_to_camera_rotation.T @ np.asarray([0.0, 0.0, 1.0])
                    payload = {
                        "camera_id": camera.camera_id,
                        "image_available": camera.image_path is not None,
                        "image_name": camera.image_path.name if camera.image_path else None,
                        "camera_center_world": camera.center_world.tolist(),
                        "camera_optical_axis_world": optical_axis.tolist(),
                        "coarse_region_count": len(coarse_region_ids),
                        "candidates": candidates,
                    }
                store.write_unit("candidate_store", camera.camera_id, payload)
                completed += 1
                self.progress.update(stage="target_camera_render", completed=completed, total=total, current_id=camera.camera_id)
        finally:
            renderer.release()
        store.freeze_stage("candidate_store")

    def run(self) -> None:
        with self.lock:
            try:
                cameras, labels, manifest = self.prepare_inputs()
                run_identity = canonical_json_sha256(
                    {"configuration": self.configuration.identity, "inputs": manifest["input_identity"]}
                )
                mesh = self.build_mesh()
                fragments = self.project_sources(cameras, labels, mesh, run_identity)
                self.render_targets(cameras, mesh, fragments, run_identity)
                self.progress.update(stage="render_complete", completed=1, total=1, status="complete")
            except BaseException as exc:
                self.progress.update(stage="failed", completed=0, total=1, status="failed", error=f"{type(exc).__name__}: {exc}")
                raise
