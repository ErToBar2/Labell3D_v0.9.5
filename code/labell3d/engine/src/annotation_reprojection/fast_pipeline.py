from __future__ import annotations

import json
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import cv2

from .camera import (
    PROJECTION_DOMAIN_CONTRACT,
    TrustedInputAlignment,
    project_world_physical,
)
from .checkpoints import CheckpointError, CheckpointStore
from .config import LoadedConfiguration
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .gpu_telemetry import GpuTelemetry
from .implicit_evidence import (
    adopt_supersampled_face_associations,
    build_implicit_label_evidence,
)
from .implicit_renderer import ImplicitPaintBatch, ModernGLImplicitPaintRenderer
from .implicit_union import exact_implicit_overlap_aliases
from .inputs import load_cameras, load_polygon_labels
from .mesh_cache import MeshCache, build_mesh_cache
from .meshlet_renderer import MeshletGBufferRenderer
from .meshlets import MeshletCache, ensure_meshlet_cache
from .models import Camera, PolygonLabel
from .metrics import (
    appearance_metrics,
    geometry_metrics,
    surface_gradient_retention,
)
from .pipeline import PipelineError, _input_manifest, _projected_clipped_fraction
from .profiling import StageProfiler
from .progress import ProgressReporter, SingleRunLock
from .resource_governor import ResourceGovernor
from .projection_integrity import (
    ProjectionIntegrityError,
    validate_source_evidence_payload,
)
from .roi import camera_for_roi, polygon_roi, union_roi
from .rle import encode_binary_mask_roi
from .serialization import fragment_to_dict
from .surface_paint import clip_face_to_label
from .surface_samples import bilinear_sample, gradient_magnitude, luminance_image
from .spatial_quality import build_surface_cell_grid
from .target_tiles import (
    assemble_region_rasters,
    combined_world_bounds,
    plan_camera_tiles,
)

# Sampling and execution defaults.
FAST_PIPELINE_PARAM_RENDER_TARGETS_INTEGER_LIMIT = 4


# Sampling and execution defaults.
FAST_PIPELINE_PARAM_LOAD_INPUTS_UNCALIBRATED_SOURCE_POLICY = 'error'


# Module parameters. Explicit configuration overrides take precedence.
FAST_PIPELINE_COMPONENT_APPEARANCE_PADDING_SETTING = 16
FAST_PIPELINE_ADOPT_EXACT_FALLBACK_FACES_ABS_TOTAL_THRESHOLD = 1e-12
FAST_PIPELINE_DEFAULT_FACE_ID = 1
FAST_PIPELINE_DEFAULT_CONNECTIVITY = 8
FAST_PIPELINE_ADOPT_EXACT_FALLBACK_FACES_DEPTHS_THRESHOLD = 1e-09
FAST_PIPELINE_DEFAULT_SURFACE_CELL_GRID_ENABLED = False
FAST_PIPELINE_PROJECT_SOURCES_EXACT_ERROR_THRESHOLD = 1e-06
FAST_PIPELINE_DEFAULT_WHERE = 1e-12
FAST_PIPELINE_DEFAULT_STRIDE_PX = 8
FAST_PIPELINE_RENDER_TARGETS_UNCLIPPED_SETTING = 0.001
FAST_PIPELINE_DEFAULT_STATUS = 1e-06



# A 4x supersampled near-full-frame G-buffer can require tens of gigabytes once
# attachments and double-buffered readbacks are included. Exact face clipping is
# already the precision-preserving fallback, so exceptional ROIs use it instead
# of allowing the OpenGL driver to overcommit memory and terminate the process.
_DEFAULT_MAXIMUM_SOURCE_SUPERSAMPLE_PIXELS = 16_777_216


@dataclass(frozen=True)
class CandidateReusePlan:
    parent_candidate_root: Path
    reusable_camera_ids: frozenset[str]
    rerender_camera_ids: frozenset[str]
    affected_region_ids: frozenset[str]


def source_supersample_pixel_count(
    roi_xyxy: tuple[int, int, int, int], supersample_factor: int
) -> int:
    x0, y0, x1, y1 = roi_xyxy
    return max(0, x1 - x0) * max(0, y1 - y0) * int(supersample_factor) ** 2


def source_supersample_requires_exact_fallback(
    roi_xyxy: tuple[int, int, int, int],
    supersample_factor: int,
    maximum_pixels: int = _DEFAULT_MAXIMUM_SOURCE_SUPERSAMPLE_PIXELS,
) -> bool:
    return source_supersample_pixel_count(roi_xyxy, supersample_factor) > int(
        maximum_pixels
    )


def _exact_fallback_fragments_for_face(
    face_id: int,
    *,
    mesh: MeshCache,
    camera: Camera,
    label: PolygonLabel,
    tolerance_px: float,
    maximum_depth: int,
    edge_precision: int,
) -> list[Any]:
    vertex_ids = tuple(int(value) for value in mesh.faces[face_id])
    triangle = (
        np.asarray(mesh.positions[list(vertex_ids)], dtype=np.float64)
        + mesh.origin_world
    )
    return clip_face_to_label(
        triangle_world=triangle,
        vertex_ids=vertex_ids,
        face_id=face_id,
        camera=camera,
        label=label,
        tolerance_px=tolerance_px,
        maximum_depth=maximum_depth,
        edge_precision=edge_precision,
    )


def adopt_exact_fallback_faces(
    record: dict[str, Any],
    fragments: list[Any],
    *,
    mesh: MeshCache,
    camera: Camera,
    image_roi_rgb: np.ndarray,
    roi_xyxy: tuple[int, int, int, int],
) -> None:
    """Make samples and bounds consistent with exact fallback face ownership.

    Native implicit evidence can conservatively associate more faces than the exact
    clipper.  When exact clipping narrows that set, retaining native samples from a
    removed face is unsafe: target appearance checks would then use evidence that no
    longer belongs to the painted surface.  Existing samples on retained faces remain
    authoritative.  A deterministic fragment-centroid sample is added only when the
    narrowed set otherwise has no physical appearance sample.
    """

    exact_face_ids = sorted({int(fragment.face_id) for fragment in fragments})
    exact_faces = set(exact_face_ids)
    original_samples = list(record.get("surface_appearance_samples", []))
    retained_samples = [
        dict(sample)
        for sample in original_samples
        if int(sample.get("face_id", -FAST_PIPELINE_DEFAULT_FACE_ID)) in exact_faces
    ]
    record["accepted_face_ids"] = exact_face_ids
    record["accepted_face_count"] = len(exact_face_ids)
    record["surface_appearance_samples"] = retained_samples

    if exact_face_ids:
        face_vertices = np.asarray(mesh.faces[exact_face_ids], dtype=np.int64)
        world_vertices = (
            np.asarray(mesh.positions[face_vertices], dtype=np.float64).reshape(-1, 3)
            + mesh.origin_world
        )
        record["world_bounds"] = [
            world_vertices.min(axis=0).tolist(),
            world_vertices.max(axis=0).tolist(),
        ]
    else:
        record["world_bounds"] = [[], []]

    regenerated = 0
    if exact_face_ids and not retained_samples:
        # Exact fragments are already proven to lie inside the continuous source
        # polygon.  Their barycentric centroids therefore provide safe replacement
        # samples without another render or any expansion to the full triangle.
        representatives: dict[int, Any] = {}
        for fragment in sorted(
            fragments,
            key=lambda item: (
                int(item.face_id),
                tuple(tuple(float(value) for value in vertex) for vertex in item.barycentric_vertices),
            ),
        ):
            representatives.setdefault(int(fragment.face_id), fragment)
        barycentrics: list[np.ndarray] = []
        face_order: list[int] = []
        world_points: list[np.ndarray] = []
        for face_id, fragment in sorted(representatives.items()):
            barycentric = np.mean(
                np.asarray(fragment.barycentric_vertices, dtype=np.float64), axis=0
            )
            total = float(barycentric.sum())
            if not np.isfinite(total) or abs(total) < FAST_PIPELINE_ADOPT_EXACT_FALLBACK_FACES_ABS_TOTAL_THRESHOLD:
                continue
            barycentric /= total
            triangle = (
                np.asarray(mesh.positions[np.asarray(mesh.faces[face_id])], dtype=np.float64)
                + mesh.origin_world
            )
            barycentrics.append(barycentric)
            face_order.append(face_id)
            world_points.append(barycentric @ triangle)
        if world_points:
            pixels, depths = project_world_physical(np.asarray(world_points), camera)
            x0, y0, _, _ = roi_xyxy
            local_pixels = pixels - np.asarray((x0, y0), dtype=np.float64)
            height, width = image_roi_rgb.shape[:2]
            valid = (
                np.isfinite(local_pixels).all(axis=1)
                & (depths > FAST_PIPELINE_ADOPT_EXACT_FALLBACK_FACES_DEPTHS_THRESHOLD)
                & (local_pixels[:, 0] >= 0.0)
                & (local_pixels[:, 0] <= max(0, width - 1))
                & (local_pixels[:, 1] >= 0.0)
                & (local_pixels[:, 1] <= max(0, height - 1))
            )
            if np.any(valid):
                gradient = gradient_magnitude(image_roi_rgb)
                luminance = luminance_image(image_roi_rgb)
                gradients = bilinear_sample(gradient, local_pixels[valid])
                luminances = bilinear_sample(luminance, local_pixels[valid])
                valid_indices = np.flatnonzero(valid)
                for output_index, source_index in enumerate(valid_indices):
                    retained_samples.append(
                        {
                            "face_id": int(face_order[source_index]),
                            "barycentric": [
                                float(value) for value in barycentrics[source_index]
                            ],
                            "source_pixel": [
                                float(value) for value in pixels[source_index]
                            ],
                            "source_gradient": float(gradients[output_index]),
                            "source_luminance": float(luminances[output_index]),
                        }
                    )
                regenerated = len(valid_indices)
                record["surface_appearance_samples"] = retained_samples

    record["exact_fallback_sample_reconciliation"] = {
        "input_sample_count": len(original_samples),
        "removed_non_exact_sample_count": len(original_samples)
        - len(
            [
                sample
                for sample in original_samples
                if int(sample.get("face_id", -FAST_PIPELINE_DEFAULT_FACE_ID)) in exact_faces
            ]
        ),
        "retained_sample_count": len(record["surface_appearance_samples"]),
        "regenerated_fragment_centroid_sample_count": regenerated,
    }
    if exact_face_ids and not record["surface_appearance_samples"]:
        # Fail this label closed without invalidating other atomic source units.
        record["accepted_face_ids"] = []
        record["accepted_face_count"] = 0
        record["world_bounds"] = [[], []]
        record["status"] = "unresolved_source_appearance_sampling"
        record["legacy_fallback_required"] = True
        record.setdefault("boundary_association", {}).setdefault(
            "reason_codes", []
        ).append("exact_fallback_has_no_physical_sample")


class AnnotationReprojectionPipeline:
    engine_schema = "annotation_reprojection_implicit_pipeline_v1"

    def __init__(
        self,
        configuration: LoadedConfiguration,
        *,
        run_name: str = "annotation_reprojection_v1",
        resource_governor: ResourceGovernor | None = None,
    ):
        self.configuration = configuration
        self.fast_config = configuration.pipeline["fast_engine"]
        self.run_name = run_name
        self.run_root = configuration.paths.validate_write_target(
            configuration.paths.run_root / run_name
        )
        self.cache_root = configuration.paths.validate_write_target(configuration.paths.cache_root)
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.progress = ProgressReporter(self.run_root / "pipeline_state.json")
        self.lock = SingleRunLock(self.run_root / "pipeline.lock")
        self.gpu_telemetry = GpuTelemetry()
        self.resource_governor = resource_governor or ResourceGovernor()

    def load_inputs(self) -> tuple[tuple[Camera, ...], tuple[PolygonLabel, ...], dict[str, Any]]:
        cameras = load_cameras(self.configuration.paths.camera_csv, self.configuration.paths.image_root)
        dimensions = {camera.camera_id.casefold(): (camera.width, camera.height) for camera in cameras}
        labels = load_polygon_labels(
            self.configuration.paths.mapping_gt_root,
            dimensions,
            class_ids=(0,),
            label_enlargement_factor=1.0,
            skip_uncalibrated_camera_labels=(
                self.configuration.pipeline.get("uncalibrated_source_policy", FAST_PIPELINE_PARAM_LOAD_INPUTS_UNCALIBRATED_SOURCE_POLICY)
                == "record_and_skip"
            ),
        )
        manifest = _input_manifest(self.configuration, cameras, labels)
        manifest["input_identity"] = canonical_json_sha256(manifest)
        return cameras, labels, manifest

    def prepare_inputs(self) -> tuple[tuple[Camera, ...], tuple[PolygonLabel, ...], dict[str, Any]]:
        self.progress.update(stage="fast_input_preparation", completed=0, total=1, current_id="inventory")
        cameras, labels, manifest = self.load_inputs()
        path = self.run_root / "input_manifest.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise PipelineError("fast raw input snapshot changed; use a new run name")
        else:
            atomic_write_json(path, manifest)
        self.progress.update(
            stage="fast_input_preparation", completed=1, total=1,
            current_id="inventory", status="stage_complete",
        )
        return cameras, labels, manifest

    def build_mesh(self) -> tuple[MeshCache, MeshletCache]:
        self.progress.update(stage="fast_mesh_cache", completed=0, total=1, current_id="meshlets")
        mesh = build_mesh_cache(
            self.configuration.paths.mesh_obj,
            self.cache_root,
            progress=lambda phase, completed, total: self.progress.update(
                stage=f"fast_mesh_cache_{phase}", completed=completed, total=total,
                current_id="shifted_obj",
            ),
        )
        meshlets = ensure_meshlet_cache(
            mesh,
            meshlet_size=int(self.fast_config["meshlet_size"]),
            progress=lambda phase, completed, total: self.progress.update(
                stage=phase, completed=completed, total=total, current_id="meshlets"
            ),
        )
        self.progress.update(
            stage="fast_mesh_cache", completed=1, total=1,
            current_id=mesh.mesh_sha256[:12], status="stage_complete",
        )
        return mesh, meshlets

    def _run_identity(self, manifest: dict[str, Any], mesh: MeshCache) -> str:
        return canonical_json_sha256(
            {
                "engine": self.engine_schema,
                "projection_domain_contract": PROJECTION_DOMAIN_CONTRACT,
                "configuration": self.configuration.identity,
                "fast_engine": self.fast_config,
                "inputs": manifest["input_identity"],
                "mesh": mesh.mesh_sha256,
            }
        )

    def project_sources(
        self,
        cameras: tuple[Camera, ...],
        labels: tuple[PolygonLabel, ...],
        mesh: MeshCache,
        meshlets: MeshletCache,
        run_identity: str,
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        grouped: dict[str, list[PolygonLabel]] = defaultdict(list)
        for label in labels:
            grouped[label.source_camera_id.casefold()].append(label)
        camera_map = {camera.camera_id.casefold(): camera for camera in cameras}
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=run_identity)
        renderer = MeshletGBufferRenderer(mesh, meshlets)
        fallback_workers = ThreadPoolExecutor(
            max_workers=min(
                max(1, int(self.fast_config["cv_worker_count"])),
                self.resource_governor.limits.cv_workers,
            ),
            thread_name_prefix="annotation-exact-fallback",
        )
        completed = 0
        total = len(grouped)
        try:
            for camera_key, camera_labels in sorted(grouped.items()):
                camera = camera_map[camera_key]
                checkpoint_path = (
                    self.run_root / "checkpoints" / "implicit_surface_evidence"
                    / f"{camera.camera_id}.json"
                )
                if checkpoint_path.is_file():
                    try:
                        checkpoint_document = json.loads(
                            checkpoint_path.read_text(encoding="utf-8")
                        )
                        validate_source_evidence_payload(
                            checkpoint_document.get("payload", {}),
                            camera=camera,
                            mesh=mesh,
                            maximum_roundtrip_error_px=float(
                                self.configuration.pipeline["source_surface"][
                                    "maximum_roundtrip_error_px"
                                ]
                            ),
                        )
                    except ProjectionIntegrityError as exc:
                        raise PipelineError(
                            f"unsafe source checkpoint cannot be resumed: {checkpoint_path}. "
                            "Use a new run name or repair-distortion; the existing checkpoint "
                            f"will not be modified. Detail: {exc}"
                        ) from exc
                try:
                    existing = store.read_unit(
                        "implicit_surface_evidence", camera.camera_id
                    )
                except CheckpointError as exc:
                    raise PipelineError(
                        f"source checkpoint belongs to an older projection contract: "
                        f"{checkpoint_path}. Use a new run name; existing checkpoints "
                        "will not be modified."
                    ) from exc
                if existing is not None:
                    completed += 1
                    self.progress.update(
                        stage="fast_source_surface_evidence", completed=completed,
                        total=total, current_id=camera.camera_id,
                    )
                    continue
                if camera.image_path is None:
                    raise PipelineError(f"source image is unavailable: {camera.camera_id}")
                profile = StageProfiler()
                roi = union_roi(
                    camera_labels, padding_px=int(self.fast_config["source_roi_padding_px"])
                )
                aligned = TrustedInputAlignment().align(camera).camera
                gbuffer, render_diagnostics = renderer.render_roi(
                    aligned,
                    roi,
                    near=float(self.configuration.pipeline["rendering"]["near_plane_m"]),
                    far=float(self.configuration.pipeline["rendering"]["far_plane_m"]),
                    distortion_safety=float(self.fast_config["distortion_culling_safety"]),
                    profiler=profile,
                )
                with profile.measure("source_image_decode_crop"):
                    with Image.open(camera.image_path) as opened:
                        image_roi = np.asarray(opened.crop(roi).convert("RGB"))
                records: list[dict[str, Any]] = []
                for label in sorted(camera_labels, key=lambda item: item.region_id):
                    with profile.measure("source_evidence_and_samples"):
                        record = build_implicit_label_evidence(
                            label=label,
                            camera=aligned,
                            mesh=mesh,
                            roi_xyxy=roi,
                            gbuffer=gbuffer,
                            image_roi_rgb=image_roi,
                            source_config=self.configuration.pipeline["source_surface"],
                            maximum_samples=int(self.fast_config["maximum_source_samples"]),
                        )
                    if record["boundary_supersample_required"]:
                        guarded_roi = polygon_roi(
                            label,
                            padding_px=int(self.fast_config["source_roi_padding_px"]),
                        )
                        guarded_scale = int(self.fast_config["source_boundary_supersample"])
                        requested_pixels = source_supersample_pixel_count(
                            guarded_roi, guarded_scale
                        )
                        maximum_pixels = int(
                            self.fast_config.get(
                                "maximum_source_supersample_pixels",
                                _DEFAULT_MAXIMUM_SOURCE_SUPERSAMPLE_PIXELS,
                            )
                        )
                        if source_supersample_requires_exact_fallback(
                            guarded_roi, guarded_scale, maximum_pixels
                        ):
                            record["boundary_supersample_required"] = False
                            record["legacy_fallback_required"] = True
                            record["boundary_supersample"] = {
                                "status": "exact_fallback_gpu_memory_guard",
                                "roi_xyxy": list(guarded_roi),
                                "supersample_factor": guarded_scale,
                                "requested_pixels": requested_pixels,
                                "maximum_pixels": maximum_pixels,
                                "accuracy_behavior": (
                                    "exact_face_clipping_preserves_roundtrip_tolerance"
                                ),
                            }
                    if record["boundary_supersample_required"]:
                        boundary_roi = polygon_roi(
                            label,
                            padding_px=int(self.fast_config["source_roi_padding_px"]),
                        )
                        scale = int(self.fast_config["source_boundary_supersample"])
                        with profile.measure("source_boundary_supersample_render"):
                            refined_gbuffer, refined_diagnostics = renderer.render_roi(
                                aligned,
                                boundary_roi,
                                near=float(
                                    self.configuration.pipeline["rendering"]["near_plane_m"]
                                ),
                                far=float(
                                    self.configuration.pipeline["rendering"]["far_plane_m"]
                                ),
                                distortion_safety=float(
                                    self.fast_config["distortion_culling_safety"]
                                ),
                                supersample_factor=scale,
                                profiler=profile,
                            )
                        bx0, by0, bx1, by1 = boundary_roi
                        union_x0, union_y0, _, _ = roi
                        source_crop = image_roi[
                            by0 - union_y0 : by1 - union_y0,
                            bx0 - union_x0 : bx1 - union_x0,
                        ]
                        refined_image = cv2.resize(
                            source_crop,
                            ((bx1 - bx0) * scale, (by1 - by0) * scale),
                            interpolation=cv2.INTER_LINEAR,
                        )
                        local_vertices = tuple(
                            (
                                (float(vertex[0]) - bx0) * scale,
                                (float(vertex[1]) - by0) * scale,
                            )
                            for vertex in label.pixel_vertices
                        )
                        refined_label = replace(
                            label,
                            pixel_vertices=local_vertices,
                            normalized_vertices=tuple(
                                (
                                    vertex[0] / ((bx1 - bx0) * scale),
                                    vertex[1] / ((by1 - by0) * scale),
                                )
                                for vertex in local_vertices
                            ),
                            image_width=(bx1 - bx0) * scale,
                            image_height=(by1 - by0) * scale,
                        )
                        local_camera = camera_for_roi(aligned, boundary_roi)
                        refined_camera = replace(
                            local_camera,
                            width=local_camera.width * scale,
                            height=local_camera.height * scale,
                            fx=local_camera.fx * scale,
                            fy=local_camera.fy * scale,
                            cx=local_camera.cx * scale,
                            cy=local_camera.cy * scale,
                            skew=local_camera.skew * scale,
                        )
                        refined_config = dict(
                            self.configuration.pipeline["source_surface"]
                        )
                        refined_config["minimum_component_pixels"] = int(
                            refined_config["minimum_component_pixels"]
                        ) * scale * scale
                        refined_config["minimum_core_pixels"] = int(
                            refined_config["minimum_core_pixels"]
                        ) * scale * scale
                        with profile.measure("source_boundary_supersample_analysis"):
                            refined = build_implicit_label_evidence(
                                label=refined_label,
                                camera=refined_camera,
                                mesh=mesh,
                                roi_xyxy=(
                                    0,
                                    0,
                                    refined_label.image_width,
                                    refined_label.image_height,
                                ),
                                gbuffer=refined_gbuffer,
                                image_roi_rgb=refined_image,
                                source_config=refined_config,
                                maximum_samples=int(
                                    self.fast_config["maximum_source_samples"]
                                ),
                            )
                        record = adopt_supersampled_face_associations(
                            record,
                            refined,
                            scale=scale,
                            roi_xyxy=boundary_roi,
                            mesh=mesh,
                            tolerance_px=float(
                                self.configuration.pipeline["source_surface"][
                                    "maximum_roundtrip_error_px"
                                ]
                            ),
                        )
                        record["boundary_supersample"]["render_diagnostics"] = (
                            refined_diagnostics
                        )
                    if record["legacy_fallback_required"] and bool(
                        self.fast_config["legacy_uncertainty_fallback"]
                    ):
                        with profile.measure("legacy_source_fallback"):
                            fragments = []
                            face_ids = sorted(int(value) for value in record["accepted_face_ids"])
                            clipped_by_face = fallback_workers.map(
                                lambda face_id: _exact_fallback_fragments_for_face(
                                    face_id,
                                    mesh=mesh,
                                    camera=aligned,
                                    label=label,
                                    tolerance_px=float(
                                        self.configuration.pipeline["source_surface"][
                                            "maximum_roundtrip_error_px"
                                        ]
                                    ),
                                    maximum_depth=int(
                                        self.configuration.pipeline["source_surface"][
                                            "maximum_distortion_subdivision_depth"
                                        ]
                                    ),
                                    edge_precision=int(
                                        self.configuration.pipeline["source_surface"][
                                            "shared_edge_parameter_precision"
                                        ]
                                    ),
                                ),
                                face_ids,
                            )
                            for face_fragments in clipped_by_face:
                                fragments.extend(face_fragments)
                            record["legacy_fragments"] = [
                                fragment_to_dict(item) for item in fragments
                            ]
                            record["implicit_source_roundtrip_max_error_px"] = record[
                                "source_roundtrip_max_error_px"
                            ]
                            exact_face_ids = sorted(
                                {int(fragment.face_id) for fragment in fragments}
                            )
                            exact_error = max(
                                (
                                    float(fragment.roundtrip_max_error_px)
                                    for fragment in fragments
                                ),
                                default=float("inf"),
                            )
                            tolerance = float(
                                self.configuration.pipeline["source_surface"][
                                    "maximum_roundtrip_error_px"
                                ]
                            )
                            record["legacy_fallback"] = {
                                "status": (
                                    "resolved"
                                    if exact_face_ids and exact_error <= tolerance + FAST_PIPELINE_DEFAULT_STATUS
                                    else "unresolved"
                                ),
                                "candidate_face_count": len(
                                    record["accepted_face_ids"]
                                ),
                                "exact_face_count": len(exact_face_ids),
                                "fragment_count": len(fragments),
                                "roundtrip_max_error_px": (
                                    exact_error if np.isfinite(exact_error) else None
                                ),
                            }
                            if exact_face_ids and exact_error <= tolerance + FAST_PIPELINE_PROJECT_SOURCES_EXACT_ERROR_THRESHOLD:
                                adopt_exact_fallback_faces(
                                    record,
                                    fragments,
                                    mesh=mesh,
                                    camera=aligned,
                                    image_roi_rgb=image_roi,
                                    roi_xyxy=roi,
                                )
                                record["source_roundtrip_max_error_px"] = exact_error
                                if record["accepted_face_ids"]:
                                    record["legacy_fallback_required"] = False
                                    record["paint_membership_mode"] = (
                                        "analytic_polygon_on_exact_fallback_faces"
                                    )
                            else:
                                record["status"] = "unresolved_source_accuracy"
                    else:
                        record["paint_membership_mode"] = (
                            "analytic_polygon_on_refined_faces"
                        )
                    records.append(record)
                payload = {
                    "schema_version": "approach3_implicit_surface_evidence_v3",
                    "camera_id": camera.camera_id,
                    "alignment_provider": "trusted_input_alignment_v1",
                    "source_union_roi_xyxy": list(roi),
                    "render_diagnostics": render_diagnostics,
                    "labels": records,
                    "profiling": profile.document(),
                }
                validate_source_evidence_payload(
                    payload,
                    camera=camera,
                    mesh=mesh,
                    maximum_roundtrip_error_px=float(
                        self.configuration.pipeline["source_surface"][
                            "maximum_roundtrip_error_px"
                        ]
                    ),
                )
                with profile.measure("source_checkpoint_serialization"):
                    store.write_unit("implicit_surface_evidence", camera.camera_id, payload)
                atomic_write_json(
                    self.run_root / "profiles" / "implicit_surface_evidence" / f"{camera.camera_id}.json",
                    profile.document(),
                )
                completed += 1
                if completed == 1 or completed % 10 == 0:
                    self.gpu_telemetry.sample(f"fast_source_{completed}")
                self.progress.update(
                    stage="fast_source_surface_evidence", completed=completed,
                    total=total, current_id=camera.camera_id,
                )
        finally:
            fallback_workers.shutdown(wait=True, cancel_futures=True)
            renderer.release()
        source_stage_manifest = store.freeze_stage("implicit_surface_evidence")
        all_records: list[dict[str, Any]] = []
        for camera_key in sorted(grouped):
            camera = camera_map[camera_key]
            payload = store.read_unit("implicit_surface_evidence", camera.camera_id)
            if payload:
                all_records.extend(payload["labels"])
        alias_path = self.run_root / "exact_surface_overlap_groups.json"
        alias_cache_path = self.run_root / "exact_surface_overlap_groups.cache.json"
        source_manifest_hash = sha256_file(source_stage_manifest)
        expected_region_ids = sorted(
            record["label"]["region_id"] for record in all_records
        )

        def validate_alias_document(document: dict[str, Any]) -> dict[str, str]:
            if document.get("schema_version") != "approach3_exact_implicit_overlap_groups_v2":
                raise PipelineError("unsupported exact-overlap cache schema")
            if document.get("rule") != "positive_triangle_local_intersection_area_only":
                raise PipelineError("exact-overlap cache rule changed")
            cached_aliases = {
                str(raw): str(target)
                for raw, target in document.get("aliases", {}).items()
            }
            if sorted(cached_aliases) != expected_region_ids:
                raise PipelineError("exact-overlap cache region inventory changed")
            if any(
                target not in cached_aliases or cached_aliases[target] != target
                for target in cached_aliases.values()
            ):
                raise PipelineError("exact-overlap cache contains an invalid canonical ID")
            expected_groups = {
                canonical: sorted(
                    raw for raw, target in cached_aliases.items() if target == canonical
                )
                for canonical in sorted(set(cached_aliases.values()))
            }
            if document.get("groups") != expected_groups:
                raise PipelineError("exact-overlap cache group index is inconsistent")
            return cached_aliases

        aliases: dict[str, str] | None = None
        if alias_path.exists() and alias_cache_path.exists():
            alias_document = json.loads(alias_path.read_text(encoding="utf-8"))
            cache_identity = json.loads(alias_cache_path.read_text(encoding="utf-8"))
            expected_cache_identity = {
                "schema_version": "approach3_exact_overlap_cache_identity_v1",
                "run_identity": run_identity,
                "source_stage_manifest_sha256": source_manifest_hash,
                "alias_document_sha256": canonical_json_sha256(alias_document),
            }
            if cache_identity != expected_cache_identity:
                raise PipelineError("exact-overlap cache identity changed; refusing reuse")
            aliases = validate_alias_document(alias_document)
            self.progress.update(
                stage="fast_exact_overlap_aliases",
                completed=1,
                total=1,
                current_id="verified_cache",
                status="stage_complete",
            )

        if aliases is None:
            self.progress.update(
                stage="fast_exact_overlap_aliases",
                completed=0,
                total=1,
                current_id="triangle_local_intersections",
            )
            label_map = {label.region_id: label for label in labels}
            with StageProfiler().measure("exact_overlap_aliases"):
                aliases = exact_implicit_overlap_aliases(
                    all_records,
                    label_map,
                    camera_map,
                    mesh,
                    tolerance_px=float(
                        self.configuration.pipeline["source_surface"]["maximum_roundtrip_error_px"]
                    ),
                    maximum_depth=int(
                        self.configuration.pipeline["source_surface"][
                            "maximum_distortion_subdivision_depth"
                        ]
                    ),
                    edge_precision=int(
                        self.configuration.pipeline["source_surface"]["shared_edge_parameter_precision"]
                    ),
                )
            alias_document = {
                "schema_version": "approach3_exact_implicit_overlap_groups_v2",
                "rule": "positive_triangle_local_intersection_area_only",
                "aliases": aliases,
                "groups": {
                    canonical: sorted(
                        raw for raw, target in aliases.items() if target == canonical
                    )
                    for canonical in sorted(set(aliases.values()))
                },
            }
            validate_alias_document(alias_document)
            if alias_path.exists():
                if json.loads(alias_path.read_text(encoding="utf-8")) != alias_document:
                    raise PipelineError("fast exact-overlap groups changed; use a new run name")
            else:
                atomic_write_json(alias_path, alias_document)
            atomic_write_json(
                alias_cache_path,
                {
                    "schema_version": "approach3_exact_overlap_cache_identity_v1",
                    "run_identity": run_identity,
                    "source_stage_manifest_sha256": source_manifest_hash,
                    "alias_document_sha256": canonical_json_sha256(alias_document),
                },
            )
            self.progress.update(
                stage="fast_exact_overlap_aliases",
                completed=1,
                total=1,
                current_id="cached",
                status="stage_complete",
            )
        return all_records, aliases

    def run_source_only(self) -> None:
        with self.lock:
            try:
                cameras, labels, manifest = self.prepare_inputs()
                mesh, meshlets = self.build_mesh()
                run_identity = self._run_identity(manifest, mesh)
                self.project_sources(cameras, labels, mesh, meshlets, run_identity)
                self.progress.update(
                    stage="fast_source_complete", completed=1, total=1,
                    current_id="implicit_evidence", status="complete",
                )
            except Exception as error:
                self.progress.update(
                    stage="fast_failed", completed=0, total=1,
                    current_id=type(error).__name__, status="failed", error=str(error),
                )
                raise

    def _source_metric_index(
        self, records: list[dict[str, Any]], aliases: dict[str, str]
    ) -> dict[str, dict[str, float]]:
        collected: dict[str, list[dict[str, float]]] = defaultdict(list)
        for record in records:
            raw = record["label"]["region_id"]
            collected[aliases.get(raw, raw)].append(record["source_metrics"])
        return {
            region_id: {
                name: float(np.median([float(item[name]) for item in values]))
                for name in (
                    "area_px", "long_axis_px", "short_axis_px",
                    "transverse_width_p20_px", "gradient_mean",
                    "surface_area_m2_estimate",
                )
            }
            for region_id, values in collected.items()
        }

    def _surface_sample_index(
        self,
        records: list[dict[str, Any]],
        aliases: dict[str, str],
        mesh: MeshCache,
    ) -> dict[str, dict[str, np.ndarray]]:
        collected_world: dict[str, list[np.ndarray]] = defaultdict(list)
        collected_gradient: dict[str, list[float]] = defaultdict(list)
        for record in records:
            raw = record["label"]["region_id"]
            canonical = aliases.get(raw, raw)
            for sample in record.get("surface_appearance_samples", []):
                face_id = int(sample["face_id"])
                triangle = (
                    np.asarray(mesh.positions[np.asarray(mesh.faces[face_id])], dtype=np.float64)
                    + mesh.origin_world
                )
                barycentric = np.asarray(sample["barycentric"], dtype=np.float64)
                collected_world[canonical].append(barycentric @ triangle)
                collected_gradient[canonical].append(float(sample["source_gradient"]))
        return {
            region_id: {
                "world_points": np.asarray(values, dtype=np.float64).reshape(-1, 3),
                "source_gradients": np.asarray(collected_gradient[region_id], dtype=np.float64),
            }
            for region_id, values in collected_world.items()
        }

    @staticmethod
    def _decode_target_image(image_path: Path) -> np.ndarray:
        """Decode a target once even when it contains many damage components."""
        with Image.open(image_path) as image:
            return np.asarray(image.convert("RGB")).copy()

    @staticmethod
    def _component_appearance(
        image_future: Future[np.ndarray],
        component: np.ndarray,
        roi_xyxy: tuple[int, int, int, int],
        *,
        sample_set: dict[str, np.ndarray] | None,
        camera: Camera,
    ) -> dict[str, float]:
        image_rgb = image_future.result()
        region_x0, region_y0, _, _ = roi_xyxy
        ys, xs = np.nonzero(component)
        padding = FAST_PIPELINE_COMPONENT_APPEARANCE_PADDING_SETTING
        image_height, image_width = image_rgb.shape[:2]
        crop_x0 = max(0, int(xs.min()) + region_x0 - padding)
        crop_y0 = max(0, int(ys.min()) + region_y0 - padding)
        crop_x1 = min(image_width, int(xs.max()) + region_x0 + padding + 1)
        crop_y1 = min(image_height, int(ys.max()) + region_y0 + padding + 1)
        crop = image_rgb[crop_y0:crop_y1, crop_x0:crop_x1]
        crop_mask = np.zeros((crop_y1 - crop_y0, crop_x1 - crop_x0), dtype=bool)
        global_x = xs + region_x0
        global_y = ys + region_y0
        crop_mask[global_y - crop_y0, global_x - crop_x0] = True
        retained_source = np.empty(0, dtype=np.float64)
        retained_target = np.empty(0, dtype=np.float64)
        if sample_set is not None and len(sample_set["world_points"]):
            sample_pixels, depth = project_world_physical(sample_set["world_points"], camera)
            rounded = np.rint(sample_pixels).astype(np.int64)
            local_x = rounded[:, 0] - region_x0
            local_y = rounded[:, 1] - region_y0
            inside = (
                (depth > 0)
                & (local_x >= 0) & (local_x < component.shape[1])
                & (local_y >= 0) & (local_y < component.shape[0])
            )
            indices = np.flatnonzero(inside)
            if len(indices):
                indices = indices[component[local_y[indices], local_x[indices]]]
            if len(indices):
                gradient = gradient_magnitude(crop)
                retained_source = sample_set["source_gradients"][indices]
                retained_target = bilinear_sample(
                    gradient,
                    sample_pixels[indices] - np.asarray((crop_x0, crop_y0)),
                )
        retention = surface_gradient_retention(retained_source, retained_target)
        result = appearance_metrics(crop, crop_mask, gradient_retention=retention)
        result["surface_sample_count"] = float(len(retained_source))
        return result

    def render_targets(
        self,
        cameras: tuple[Camera, ...],
        mesh: MeshCache,
        meshlets: MeshletCache,
        records: list[dict[str, Any]],
        aliases: dict[str, str],
        run_identity: str,
        *,
        reuse_plan: CandidateReusePlan | None = None,
    ) -> None:
        accepted_records = [
            record
            for record in records
            if record.get("accepted_face_ids") and record.get("status") == "accepted"
        ]
        if not accepted_records:
            raise PipelineError("no accepted implicit source evidence is available")
        exact_camera_map = {camera.camera_id: camera for camera in cameras}
        paint = ImplicitPaintBatch.from_evidence(
            accepted_records, exact_camera_map, mesh, aliases=aliases
        )
        bounds = combined_world_bounds(accepted_records, aliases)
        source_metrics = self._source_metric_index(accepted_records, aliases)
        surface_samples = self._surface_sample_index(accepted_records, aliases, mesh)
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=run_identity)
        renderer = ModernGLImplicitPaintRenderer(mesh, meshlets, paint)
        cv_workers = ThreadPoolExecutor(
            max_workers=min(
                max(1, int(self.fast_config["cv_worker_count"])),
                self.resource_governor.limits.cv_workers,
            ),
            thread_name_prefix="annotation-cv",
        )
        capture = self.configuration.pipeline["candidate_capture"]
        rendering = self.configuration.pipeline["rendering"]
        tile_sizes = [int(value) for value in self.fast_config["target_tile_sizes"]]
        tile_size = max(tile_sizes)
        completed = 0
        total = len(cameras)
        candidate_root = self.run_root / "checkpoints" / "candidate_store"
        render_cameras = [
            camera
            for camera in cameras
            if not (candidate_root / f"{camera.camera_id}.json").is_file()
            and not (
                reuse_plan is not None
                and camera.camera_id in reuse_plan.reusable_camera_ids
            )
        ]
        planning_workers = max(
            1, min(self.resource_governor.limits.io_workers, FAST_PIPELINE_PARAM_RENDER_TARGETS_INTEGER_LIMIT)
        )
        planning_pool = ThreadPoolExecutor(
            max_workers=planning_workers,
            thread_name_prefix="annotation-camera-plan",
        )
        planning_futures: dict[
            str, Future[tuple[tuple[Any, ...], Any, dict[str, object]]]
        ] = {}
        render_camera_iterator = iter(render_cameras)
        estimated_projection_ram = max(1, len(meshlets.centers_local)) * 80

        def prepare_camera(camera: Camera) -> tuple[tuple[Any, ...], Any, dict[str, object]]:
            preparation_profile = StageProfiler()
            with self.resource_governor.reserve(
                ram_bytes=estimated_projection_ram
            ):
                with preparation_profile.measure("target_tile_planning"):
                    camera_plans = plan_camera_tiles(
                        camera,
                        bounds,
                        tile_size=tile_size,
                        padding_px=int(self.fast_config["target_tile_padding_px"]),
                        near_m=float(rendering["near_plane_m"]),
                        far_m=float(rendering["far_plane_m"]),
                        distortion_safety=float(
                            self.fast_config["distortion_culling_safety"]
                        ),
                    )
                with preparation_profile.measure(
                    "target_camera_meshlet_projection"
                ):
                    projected_meshlets = renderer.prepare_camera_projection(
                        camera,
                        near=float(rendering["near_plane_m"]),
                        far=float(rendering["far_plane_m"]),
                        distortion_safety=float(
                            self.fast_config["distortion_culling_safety"]
                        ),
                    )
            return camera_plans, projected_meshlets, preparation_profile.document()

        planning_window = self.resource_governor.limits.initial_camera_batch

        def fill_planning_queue() -> None:
            nonlocal planning_window
            # Feed the existing GPU renderer without allowing camera preparation
            # buffers to consume system headroom. Rendering stays on its GL thread.
            import psutil
            available = psutil.virtual_memory().available
            pressure = available < (self.resource_governor.limits.reserved_system_ram_bytes
                                    + estimated_projection_ram * (planning_window + 1))
            planning_window = self.resource_governor.recommend_camera_batch(planning_window, pressure=pressure)
            maximum_pending = planning_window
            while len(planning_futures) < maximum_pending:
                try:
                    pending_camera = next(render_camera_iterator)
                except StopIteration:
                    return
                planning_futures[pending_camera.camera_id] = planning_pool.submit(
                    prepare_camera, pending_camera
                )

        fill_planning_queue()
        try:
            for camera in cameras:
                if store.read_unit("candidate_store", camera.camera_id) is not None:
                    completed += 1
                    self.progress.update(
                        stage="fast_target_camera_render", completed=completed,
                        total=total, current_id=camera.camera_id,
                    )
                    continue
                if (
                    reuse_plan is not None
                    and camera.camera_id in reuse_plan.reusable_camera_ids
                ):
                    parent_path = (
                        reuse_plan.parent_candidate_root / f"{camera.camera_id}.json"
                    )
                    if not parent_path.is_file():
                        raise PipelineError(
                            f"repair reuse checkpoint is missing: {parent_path}"
                        )
                    parent_document = json.loads(parent_path.read_text(encoding="utf-8"))
                    parent_payload = parent_document.get("payload", {})
                    if (
                        parent_payload.get("schema_version")
                        != "approach3_candidate_store_v2"
                        or parent_payload.get("camera_id") != camera.camera_id
                    ):
                        raise PipelineError(
                            f"repair reuse checkpoint is incompatible: {parent_path}"
                        )
                    if any(
                        candidate.get("region_id") in reuse_plan.affected_region_ids
                        for candidate in parent_payload.get("candidates", [])
                    ):
                        raise PipelineError(
                            f"unsafe repair plan attempted to reuse affected candidates: {parent_path}"
                        )
                    store.write_unit("candidate_store", camera.camera_id, parent_payload)
                    completed += 1
                    self.progress.update(
                        stage="fast_target_camera_reuse",
                        completed=completed,
                        total=total,
                        current_id=camera.camera_id,
                    )
                    continue
                profile = StageProfiler()
                preparation_future = planning_futures.pop(camera.camera_id)
                plans, camera_meshlets, preparation_document = preparation_future.result()
                fill_planning_queue()
                for name, milliseconds in preparation_document["timings_ms"].items():
                    profile.add(name, float(milliseconds))
                rendered_tiles = []
                for plan in plans:
                    rendered_tiles.append(
                        (
                            plan,
                            renderer.render_tile(
                                camera,
                                plan.render_roi_xyxy,
                                near=float(rendering["near_plane_m"]),
                                far=float(rendering["far_plane_m"]),
                                distortion_safety=float(
                                    self.fast_config["distortion_culling_safety"]
                                ),
                                profiler=profile,
                                camera_projection=camera_meshlets,
                                crop_readback=True,
                            ),
                        )
                    )
                with profile.measure("target_tile_assembly"):
                    rasters = assemble_region_rasters(rendered_tiles, paint.region_ids)
                candidates: list[dict[str, Any]] = []
                pending_appearance: list[
                    tuple[dict[str, Any], Future[dict[str, float]]]
                ] = []
                image_decode_future: Future[np.ndarray] | None = None
                try:
                    for region_id, raster in sorted(rasters.items()):
                        visible_count = int(raster.visible_mask.sum())
                        if visible_count == 0:
                            continue
                        ys, xs = np.nonzero(raster.visible_mask)
                        extent = float(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
                        projected_count = int(raster.projected_mask.sum())
                        visible_fraction = visible_count / max(1, projected_count)
                        if (
                            visible_count < int(capture["minimum_coverage_pixels"])
                            or extent < float(capture["minimum_extent_px"])
                            or visible_fraction < float(capture["minimum_visible_fraction"])
                        ):
                            candidates.append(
                                {
                                    "region_id": region_id,
                                    "capture_status": "below_permissive_floor",
                                    "coverage_pixels": visible_count,
                                    "extent_px": extent,
                                    "visible_fraction": visible_fraction,
                                }
                            )
                            continue
                        x0, y0, _, _ = raster.roi_xyxy
                        _, projected_labels = cv2.connectedComponents(
                            raster.projected_mask.astype(np.uint8), connectivity=FAST_PIPELINE_DEFAULT_CONNECTIVITY
                        )
                        projected_label_counts = np.bincount(
                            projected_labels.reshape(-1)
                        )
                        (
                            visible_label_count,
                            visible_labels,
                            visible_stats,
                            _,
                        ) = cv2.connectedComponentsWithStats(
                            raster.visible_mask.astype(np.uint8), connectivity=FAST_PIPELINE_DEFAULT_CONNECTIVITY
                        )
                        visible_component_ids = sorted(
                            range(1, visible_label_count),
                            key=lambda value: (
                                -int(visible_stats[value, cv2.CC_STAT_AREA]),
                                value,
                            ),
                        )
                        components: list[dict[str, Any]] = []
                        for component_index, visible_label in enumerate(
                            visible_component_ids
                        ):
                            component_x = int(
                                visible_stats[visible_label, cv2.CC_STAT_LEFT]
                            )
                            component_y = int(
                                visible_stats[visible_label, cv2.CC_STAT_TOP]
                            )
                            component_width = int(
                                visible_stats[visible_label, cv2.CC_STAT_WIDTH]
                            )
                            component_height = int(
                                visible_stats[visible_label, cv2.CC_STAT_HEIGHT]
                            )
                            component_slice = np.s_[
                                component_y : component_y + component_height,
                                component_x : component_x + component_width,
                            ]
                            component = (
                                visible_labels[component_slice] == visible_label
                            )
                            primitive_ids = raster.visible_primitive_id[
                                component_slice
                            ][component].astype(np.int64) - 1
                            barycentric = raster.visible_barycentric[
                                component_slice
                            ][component].astype(np.float64)
                            triangles = (
                                np.asarray(mesh.positions[np.asarray(mesh.faces[primitive_ids])], dtype=np.float64)
                                + mesh.origin_world
                            )
                            world_points = np.einsum("ni,nij->nj", barycentric, triangles)
                            normals = np.asarray(meshlets.face_normals_local[primitive_ids], dtype=np.float64)
                            directions = camera.center_world - world_points
                            direction_length = np.linalg.norm(directions, axis=1, keepdims=True)
                            directions = np.divide(
                                directions,
                                direction_length,
                                out=np.zeros_like(directions),
                                where=direction_length > FAST_PIPELINE_DEFAULT_WHERE,
                            )
                            incidence = np.abs(np.einsum("ij,ij->i", normals, directions))
                            supporting = np.unique(
                                projected_labels[component_slice][component]
                            )
                            supporting = supporting[supporting > 0]
                            unoccluded = (
                                int(projected_label_counts[supporting].sum())
                                if len(supporting)
                                else projected_count
                            )
                            minimum, maximum = bounds[region_id]
                            corners = np.asarray(
                                [
                                    (x, y, z)
                                    for x in (minimum[0], maximum[0])
                                    for y in (minimum[1], maximum[1])
                                    for z in (minimum[2], maximum[2])
                                ],
                                dtype=np.float64,
                            )
                            clipped = _projected_clipped_fraction(corners, camera)
                            unclipped = int(round(unoccluded / max(1.0 - clipped, FAST_PIPELINE_RENDER_TARGETS_UNCLIPPED_SETTING)))
                            geometry = geometry_metrics(
                                component,
                                projected_unoccluded_pixels=unoccluded,
                                projected_unclipped_pixels=unclipped,
                                incidence_values=incidence,
                                normal_values=normals,
                                source_transverse_width_px=float(
                                    source_metrics[region_id]["transverse_width_p20_px"]
                                ),
                                source_area_px=float(source_metrics[region_id]["area_px"]),
                                source_long_axis_px=float(source_metrics[region_id]["long_axis_px"]),
                                source_short_axis_px=float(source_metrics[region_id]["short_axis_px"]),
                                surface_area_m2=float(
                                    source_metrics[region_id]["surface_area_m2_estimate"]
                                ),
                                image_shape=(camera.height, camera.width),
                                offset_xy=(x0 + component_x, y0 + component_y),
                            )
                            geometry["camera_distance_m"] = float(
                                np.linalg.norm(camera.center_world - 0.5 * (minimum + maximum))
                            )
                            if camera.image_path is None:
                                appearance = {
                                    "image_quality_unavailable": 1.0,
                                    "gradient_retention": 0.0,
                                }
                                appearance_future = None
                            else:
                                appearance = {}
                                if image_decode_future is None:
                                    image_decode_future = cv_workers.submit(
                                        self._decode_target_image, camera.image_path
                                    )
                                appearance_future = cv_workers.submit(
                                    self._component_appearance,
                                    image_decode_future,
                                    component,
                                    (
                                        x0 + component_x,
                                        y0 + component_y,
                                        x0 + component_x + component_width,
                                        y0 + component_y + component_height,
                                    ),
                                    sample_set=surface_samples.get(region_id),
                                    camera=camera,
                                )
                            component_record = {
                                    "component_id": component_index,
                                    "mask_rle": encode_binary_mask_roi(
                                        component,
                                        image_shape=(camera.height, camera.width),
                                        offset_xy=(
                                            x0 + component_x,
                                            y0 + component_y,
                                        ),
                                    ),
                                    "geometry_metrics": geometry,
                                    "appearance_metrics": appearance,
                                    "learned_verification": "deferred_policy_stage",
                                }
                            if bool(self.fast_config.get("surface_cell_grid_enabled", FAST_PIPELINE_DEFAULT_SURFACE_CELL_GRID_ENABLED)):
                                component_record["surface_cell_grid"] = build_surface_cell_grid(
                                    component,
                                    depth_m=direction_length.reshape(-1),
                                    incidence=incidence,
                                    primitive_ids=primitive_ids,
                                    offset_xy=(x0 + component_x, y0 + component_y),
                                    stride_px=FAST_PIPELINE_DEFAULT_STRIDE_PX,
                                )
                            components.append(component_record)
                            if appearance_future is not None:
                                pending_appearance.append((component_record, appearance_future))
                        candidates.append(
                            {
                                "region_id": region_id,
                                "capture_status": "captured",
                                "coverage_pixels": visible_count,
                                "extent_px": extent,
                                "visible_fraction": visible_fraction,
                                "components": components,
                            }
                        )
                    with profile.measure("target_roi_appearance"):
                        for component_record, future in pending_appearance:
                            component_record["appearance_metrics"] = future.result()
                finally:
                    for _, future in pending_appearance:
                        future.cancel()
                optical_axis = camera.world_to_camera_rotation.T @ np.asarray([0.0, 0.0, 1.0])
                payload = {
                    "schema_version": "approach3_candidate_store_v2",
                    "camera_id": camera.camera_id,
                    "image_available": camera.image_path is not None,
                    "image_name": camera.image_path.name if camera.image_path else None,
                    "camera_center_world": camera.center_world.tolist(),
                    "camera_optical_axis_world": optical_axis.tolist(),
                    "coarse_region_count": len(
                        {region for plan in plans for region in plan.region_ids}
                    ),
                    "tile_count": len(plans),
                    "legacy_full_frame_fallback": any(
                        plan.legacy_full_frame_fallback for plan in plans
                    ),
                    "candidates": candidates,
                    "profiling": profile.document(),
                }
                with profile.measure("target_checkpoint_serialization"):
                    store.write_unit("candidate_store", camera.camera_id, payload)
                atomic_write_json(
                    self.run_root / "profiles" / "candidate_store" / f"{camera.camera_id}.json",
                    profile.document(),
                )
                completed += 1
                if completed == 1 or completed % 100 == 0:
                    self.gpu_telemetry.sample(f"fast_target_{completed}")
                self.progress.update(
                    stage="fast_target_camera_render", completed=completed,
                    total=total, current_id=camera.camera_id,
                )
        finally:
            planning_pool.shutdown(wait=True, cancel_futures=True)
            cv_workers.shutdown(wait=True, cancel_futures=True)
            renderer.release()
        store.freeze_stage("candidate_store")

    def run(self) -> None:
        started = time.perf_counter()
        with self.lock:
            try:
                self.gpu_telemetry.sample("fast_run_start")
                cameras, labels, manifest = self.prepare_inputs()
                mesh, meshlets = self.build_mesh()
                run_identity = self._run_identity(manifest, mesh)
                records, aliases = self.project_sources(
                    cameras, labels, mesh, meshlets, run_identity
                )
                self.render_targets(
                    cameras, mesh, meshlets, records, aliases, run_identity
                )
                self.gpu_telemetry.sample("fast_run_complete")
                atomic_write_json(
                    self.run_root / "performance_summary.json",
                    {
                        "schema_version": "annotation_reprojection_performance_summary_v1",
                        "elapsed_seconds": time.perf_counter() - started,
                        "targets_seconds": self.fast_config["performance_targets_seconds"],
                        "gpu": self.gpu_telemetry.document(),
                    },
                )
                self.progress.update(
                    stage="fast_render_complete", completed=1, total=1,
                    current_id="implicit_candidate_store", status="complete",
                )
            except Exception as error:
                self.progress.update(
                    stage="fast_failed", completed=0, total=1,
                    current_id=type(error).__name__, status="failed", error=str(error),
                )
                raise


# Read-only compatibility for extensions and old test fixtures.  New code and
# launchers use the branded class above; the alias does not change run IDs or
# import any external Approach 3 repository.
FastApproach3Pipeline = AnnotationReprojectionPipeline
