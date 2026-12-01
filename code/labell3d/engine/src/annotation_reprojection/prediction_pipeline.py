from __future__ import annotations

import json
import hashlib
import threading
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .camera import TrustedInputAlignment
from .checkpoints import CheckpointError, CheckpointStore
from .config import LoadedConfiguration, is_within
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .inputs import load_cameras
from .mesh_cache import MeshCache, build_mesh_cache
from .meshlet_renderer import MeshletGBufferRenderer
from .meshlets import MeshletCache, ensure_meshlet_cache
from .models import Camera, SemanticMaskObservation
from .prediction_surface import (
    CELL_DTYPE,
    SURFACE_CELL_EDGE_M,
    SURFACE_CELL_SCHEMA,
    atomic_write_npz,
    concatenate_component_cells,
    ensure_surface_cell_face_resolutions,
    merge_component_rois,
    project_prediction_roi,
    surface_cell_area_m2,
    surface_cell_triangles,
)
from .progress import ProgressReporter, SingleRunLock
from .semantic_predictions import (
    SemanticPredictionInventory,
    decode_compressed_coco_rle,
    decode_positive_confidence_quantized,
    load_semantic_prediction_inventory,
    mask_packbits_sha256,
    observation_document,
    validate_confidence_regions,
)
from .visible_dataset import _camera_to_dict

# Sampling and execution defaults.
PREDICTION_PIPELINE_PARAM_PROJECT_SOURCES_INTEGER_LIMIT = 8


# Sampling and execution defaults.
PREDICTION_PIPELINE_PARAM_HEARTBEAT_NUMERICAL_CONTROL = 10.0
PREDICTION_PIPELINE_PARAM_COMPONENT_SHARED_REAL_EDGE_TOLERANCE = 1e-06


# Module parameters. Explicit configuration overrides take precedence.
PREDICTION_PIPELINE_DEFAULT_VERIFY_IMAGES = True
PREDICTION_PIPELINE_DEFAULT_CONNECTIVITY = 8
PREDICTION_PIPELINE_INIT_0_0005_THRESHOLD = 0.0005
PREDICTION_PIPELINE_INIT_0_0005_THRESHOLD_2 = 0.05
PREDICTION_PIPELINE_DEFAULT_CELL_COUNT = 0
PREDICTION_PIPELINE_PROJECT_SOURCES_UNIT_SECONDS_THRESHOLD = 5.0
PREDICTION_PIPELINE_FUSE_END_START_THRESHOLD = 2
PREDICTION_PIPELINE_DEFAULT_CHECKPOINT_AGE_SECONDS = 3
PREDICTION_PIPELINE_DEFAULT_CV_WORKER_COUNT = 4
PREDICTION_PIPELINE_DEFAULT_MAX_WORKERS = 4
PREDICTION_PIPELINE_DEFAULT_POSITIVE_PIXELS = 1
PREDICTION_PIPELINE_DEFAULT_PARENT_COMPONENT_ID = 1
PREDICTION_PIPELINE_DEFAULT_ELAPSED_SECONDS = 3
PREDICTION_PIPELINE_DEFAULT_HASH_WAIT_SECONDS = 3
PREDICTION_PIPELINE_DEFAULT_DECODE_WAIT_SECONDS = 3
PREDICTION_PIPELINE_DEFAULT_RENDER_SECONDS = 3
PREDICTION_PIPELINE_DEFAULT_PROJECTION_SECONDS = 3
PREDICTION_PIPELINE_DEFAULT_CHECKPOINT_SECONDS = 3
PREDICTION_PIPELINE_PROJECT_SOURCES_NEARBY_BRIDGE_SETTING = 7
PREDICTION_PIPELINE_DEFAULT_MESH_EDGE_PIXEL_FRACTION = 0.0
PREDICTION_PIPELINE_DEFAULT_MAPPED_PIXEL_COUNT = 0



class PredictionPipelineError(RuntimeError):
    pass


class _UnionFind:
    def __init__(self, count: int) -> None:
        self.parent = np.arange(count, dtype=np.int64)
        self.rank = np.zeros(count, dtype=np.uint8)

    def find(self, value: int) -> int:
        root = int(value)
        while int(self.parent[root]) != root:
            root = int(self.parent[root])
        while int(self.parent[value]) != value:
            following = int(self.parent[value])
            self.parent[value] = root
            value = following
        return root

    def union(self, first: int, second: int) -> None:
        a, b = self.find(first), self.find(second)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


@dataclass(frozen=True)
class PredictionRunContext:
    cameras: tuple[Camera, ...]
    inventory: SemanticPredictionInventory
    mesh: MeshCache
    meshlets: MeshletCache
    face_cell_resolutions: np.ndarray
    face_cell_resolutions_sha256: str
    run_identity: str


@dataclass(frozen=True)
class _DecodedPrediction:
    mask: np.ndarray | None
    component_labels: np.ndarray | None
    parent_rois: tuple[tuple[int, tuple[int, int, int, int]], ...]
    component_mean_confidence: dict[int, float]


def _empty_packbits_sha256(height: int, width: int) -> str:
    remaining = (int(height)*int(width)+7)//8
    digest = hashlib.sha256()
    block = bytes(1024*1024)
    while remaining:
        amount = min(remaining, len(block))
        digest.update(block[:amount])
        remaining -= amount
    return digest.hexdigest()


def _decode_prediction(
    observation: SemanticMaskObservation, padding_px: int
) -> _DecodedPrediction:
    if observation.positive_pixels == 0:
        if _empty_packbits_sha256(
            observation.image_height, observation.image_width
        ) != observation.mask_packbits_sha256:
            raise PredictionPipelineError(
                f"empty binary-mask hash mismatch: {observation.source_camera_id}"
            )
        return _DecodedPrediction(None, None, (), {})
    mask = decode_compressed_coco_rle(observation.segmentation)
    if int(mask.sum()) != observation.positive_pixels:
        raise PredictionPipelineError(
            f"mask pixel count mismatch: {observation.source_camera_id}"
        )
    if mask_packbits_sha256(mask) != observation.mask_packbits_sha256:
        raise PredictionPipelineError(
            f"mask hash mismatch: {observation.source_camera_id}"
        )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.asarray(mask, dtype=np.uint8), connectivity=PREDICTION_PIPELINE_DEFAULT_CONNECTIVITY
    )
    height, width = mask.shape
    parent_rois = []
    for component in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[component])
        if area <= 0:
            continue
        parent_rois.append((component, (
            max(0, x-padding_px), max(0, y-padding_px),
            min(width, x+w+padding_px), min(height, y+h+padding_px),
        )))
    component_mean_confidence: dict[int, float] = {}
    if observation.confidence is not None:
        confidence_quantized = decode_positive_confidence_quantized(
            observation.confidence, expected_count=observation.positive_pixels
        )
        component_mean_confidence = validate_confidence_regions(
            mask,
            confidence_quantized,
            observation.confidence_regions,
            component_labels=labels,
            component_stats=stats,
        )
    elif observation.confidence_kind == 'connected_region_mean_raw_model_score':
        if len(observation.confidence_regions) != count - 1:
            raise PredictionPipelineError('region mean inventory differs from the cleaned mask')
        for region in observation.confidence_regions:
            component = int(region['region_id'])
            if component <= 0 or component >= count or component in component_mean_confidence:
                raise PredictionPipelineError('invalid or duplicate prediction confidence component')
            x, y, w, h, area = map(int, stats[component])
            mean = float(region['mean_confidence'])
            if region['bbox_xywh'] != [x, y, w, h] or region['area_pixels'] != area or not np.isfinite(mean) or not 0 <= mean <= 1:
                raise PredictionPipelineError('region confidence geometry or score differs from the cleaned mask')
            component_mean_confidence[component] = mean
    return _DecodedPrediction(
        mask=mask,
        component_labels=labels,
        parent_rois=tuple(parent_rois),
        component_mean_confidence=component_mean_confidence,
    )


def _cell_equal(first: np.void, second: np.void) -> bool:
    return all(first[name] == second[name] for name in CELL_DTYPE.names or ())


def _cells_unique(values: np.ndarray) -> np.ndarray:
    return np.unique(np.asarray(values, dtype=CELL_DTYPE))


class SemanticPredictionProjectionPipeline:
    engine_schema = "annotation_reprojection_semantic_prediction_pipeline_v1"

    def __init__(
        self,
        configuration: LoadedConfiguration,
        *,
        predictions: Path,
        output_root: Path,
        surface_cell_edge_m: float = SURFACE_CELL_EDGE_M,
    ) -> None:
        self.configuration = configuration
        self.predictions = predictions.resolve(strict=True)
        self.output_root = output_root.resolve(strict=False)
        allowed = configuration.paths.allowed_output_root
        if not is_within(self.output_root, allowed):
            raise PredictionPipelineError(
                f"prediction output escapes configured output root: {self.output_root}"
            )
        for protected in (
            configuration.paths.mapping_gt_root,
            configuration.paths.camera_csv.parent,
            configuration.paths.image_root,
            configuration.paths.mesh_obj.parent,
        ):
            if is_within(self.output_root, protected) or is_within(protected, self.output_root):
                raise PredictionPipelineError("prediction output overlaps protected input")
        self.run_root = self.output_root / "run"
        self.cache_root = self.output_root / "cache"
        self.review_root = self.output_root / "review"
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.review_root.mkdir(parents=True, exist_ok=True)
        self.progress = ProgressReporter(self.output_root / "pipeline_state.json")
        self.lock = SingleRunLock(self.output_root / "pipeline.lock")
        self.surface_cell_edge_m = float(surface_cell_edge_m)
        if not PREDICTION_PIPELINE_INIT_0_0005_THRESHOLD <= self.surface_cell_edge_m <= PREDICTION_PIPELINE_INIT_0_0005_THRESHOLD_2:
            raise PredictionPipelineError("surface cell edge must be between 0.5 and 50 mm")
        self._telemetry_lock = threading.Lock()
        self._telemetry_updated = 0.0
        self._telemetry: dict[str, Any] = {}
        self._last_checkpoint_written: float | None = None

    def _prediction_progress(
        self,
        *,
        completed: int,
        total: int,
        current_id: str,
        inventory: SemanticPredictionInventory,
    ) -> None:
        now = time.monotonic()
        with self._telemetry_lock:
            # Driver-backed hardware discovery can block for minutes on WDDM.
            # Runtime resource telemetry is deliberately omitted from the
            # scientific critical path; resumable checkpoint age remains.
            if not self._telemetry:
                self._telemetry = {
                    "ram_used_gib": None,
                    "gpu_used_gib": None,
                }
                self._telemetry_updated = now
            extra = {
                **self._telemetry,
                "nonempty_prediction_count": inventory.nonempty_count,
                "empty_prediction_count": inventory.empty_count,
                "checkpoint_age_seconds": (
                    round(now-self._last_checkpoint_written, PREDICTION_PIPELINE_DEFAULT_CHECKPOINT_AGE_SECONDS)
                    if self._last_checkpoint_written is not None else None
                ),
            }
        self.progress.update(
            stage="prediction_source_projection", completed=completed, total=total,
            current_id=current_id, extra=extra,
        )

    def _load_inputs(self, *, verify_masks: bool, verify_images: bool) -> tuple[tuple[Camera, ...], SemanticPredictionInventory]:
        cameras = load_cameras(
            self.configuration.paths.camera_csv,
            self.configuration.paths.image_root,
        )
        inventory = load_semantic_prediction_inventory(
            self.predictions,
            cameras,
            category_mapping={1: 0},
            verify_masks=verify_masks,
            verify_images=verify_images,
        )
        return cameras, inventory

    def validate(self, *, verify_images: bool = PREDICTION_PIPELINE_DEFAULT_VERIFY_IMAGES) -> dict[str, Any]:
        self.progress.update(stage="validate_predictions", completed=0, total=1, current_id="inventory")
        cameras, inventory = self._load_inputs(verify_masks=True, verify_images=verify_images)
        result = {
            "schema_version": "annotation_reprojection_prediction_validation_v1",
            "status": "valid",
            "prediction_jsonl": str(inventory.path),
            "prediction_jsonl_sha256": inventory.file_sha256,
            "camera_count": len(cameras),
            "prediction_count": len(inventory.observations),
            "nonempty_prediction_count": inventory.nonempty_count,
            "empty_prediction_count": inventory.empty_count,
            "category_mapping": {"1": 0},
            "confidence_policy": (
                "raw_positive_pixel_quantized_with_region_mean"
                if inventory.has_positive_pixel_confidence
                else "connected_region_mean_raw_model_score" if inventory.has_region_mean_confidence
                else "unavailable_binary_semantic"
            ),
            "confidence_schema": (
                inventory.metadata.get("output", {}).get("confidence", {}).get(
                    "schema_version"
                )
                if inventory.has_positive_pixel_confidence else None
            ),
            "decision_threshold": float(inventory.metadata["inference"]["threshold"]),
        }
        atomic_write_json(self.output_root / "validation.json", result)
        self.progress.update(stage="validate_predictions", completed=1, total=1, current_id="inventory", status="stage_complete")
        return result

    def prepare(self) -> PredictionRunContext:
        self.progress.update(stage="prediction_input_preparation", completed=0, total=1, current_id="inventory")
        cameras, inventory = self._load_inputs(verify_masks=False, verify_images=False)
        manifest = {
            "schema_version": "annotation_reprojection_prediction_input_manifest_v1",
            "observation_role": "model_prediction",
            "is_ground_truth": False,
            "project_id": self.configuration.pipeline["project_id"],
            "prediction_jsonl": str(inventory.path),
            "prediction_jsonl_sha256": inventory.file_sha256,
            "prediction_schema": inventory.metadata["schema_version"],
            "prediction_spec_sha256": inventory.metadata["spec_sha256"],
            "model": inventory.metadata.get("model", {}),
            "inference": inventory.metadata.get("inference", {}),
            "camera_csv": str(self.configuration.paths.camera_csv),
            "camera_csv_sha256": sha256_file(self.configuration.paths.camera_csv),
            "mesh_obj": str(self.configuration.paths.mesh_obj),
            "camera_count": len(cameras),
            "prediction_count": len(inventory.observations),
            "nonempty_prediction_count": inventory.nonempty_count,
            "empty_prediction_count": inventory.empty_count,
            "input_category_to_class": {"1": 0},
            "confidence_policy": {
                "prediction_confidence": (
                    "connected_region_mean_raw_model_score"
                    if inventory.has_region_confidence else None
                ),
                "confidence_kind": (
                    "raw_positive_pixel_quantized_and_region_mean"
                    if inventory.has_positive_pixel_confidence
                    else "connected_region_mean_raw_model_score" if inventory.has_region_mean_confidence
                    else "unavailable_binary_semantic"
                ),
                "calibration": (
                    "raw_model_score_not_empirically_calibrated_probability_of_correctness"
                    if inventory.has_region_confidence else None
                ),
                "proposal_filter_aggregation": (
                    "maximum_active_contributing_region_mean"
                    if inventory.has_region_confidence else None
                ),
                "per_image_summary_used_for_decision": False,
                "evidence_support_is_confidence": False,
            },
            "observations": [
                {
                    "observation_id": item.observation_id,
                    "source_index": item.source_index,
                    "source_camera_id": item.source_camera_id,
                    "record_sha256": item.record_sha256,
                    "mask_packbits_sha256": item.mask_packbits_sha256,
                    "source_sha256": item.source_sha256,
                    "positive_pixels": item.positive_pixels,
                }
                for item in inventory.observations
            ],
        }
        manifest["input_identity"] = canonical_json_sha256(manifest)
        path = self.run_root / "input_manifest.json"
        if path.is_file():
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise PredictionPipelineError("prediction inputs changed; use another output folder")
        else:
            atomic_write_json(path, manifest)
        mesh = build_mesh_cache(
            self.configuration.paths.mesh_obj,
            self.cache_root,
            progress=lambda phase, complete, total: self.progress.update(
                stage=f"prediction_mesh_{phase}", completed=complete, total=total,
                current_id="PontDeOmbret_260630.obj",
            ),
        )
        meshlets = ensure_meshlet_cache(
            mesh,
            meshlet_size=int(self.configuration.pipeline["fast_engine"]["meshlet_size"]),
            progress=lambda phase, complete, total: self.progress.update(
                stage=phase, completed=complete, total=total, current_id="meshlets"
            ),
        )
        face_cell_resolutions, face_cell_resolutions_sha256 = (
            ensure_surface_cell_face_resolutions(
                mesh, self.cache_root, edge_m=self.surface_cell_edge_m
            )
        )
        # Prediction projection repeatedly performs sparse, effectively random
        # indexing into these arrays.  Keeping the small scientific working set
        # resident avoids Windows mapped-file page stalls without changing any
        # values or cache identities.
        mesh = MeshCache(
            root=mesh.root,
            positions=np.array(mesh.positions, copy=True),
            faces=np.array(mesh.faces, copy=True),
            texcoords=mesh.texcoords,
            face_texcoords=mesh.face_texcoords,
            face_material_ids=mesh.face_material_ids,
            material_names=mesh.material_names,
            origin_world=np.array(mesh.origin_world, copy=True),
            mesh_sha256=mesh.mesh_sha256,
        )
        face_cell_resolutions = np.array(face_cell_resolutions, copy=True)
        run_identity = canonical_json_sha256({
            "engine": self.engine_schema,
            "input_identity": manifest["input_identity"],
            "mesh_sha256": mesh.mesh_sha256,
            "camera_csv_sha256": manifest["camera_csv_sha256"],
            "surface_cell_schema": SURFACE_CELL_SCHEMA,
            "surface_cell_edge_m": self.surface_cell_edge_m,
            "face_cell_resolutions_sha256": face_cell_resolutions_sha256,
        })
        self.progress.update(stage="prediction_input_preparation", completed=1, total=1, current_id=run_identity[:12], status="stage_complete")
        return PredictionRunContext(
            cameras, inventory, mesh, meshlets,
            face_cell_resolutions, face_cell_resolutions_sha256, run_identity,
        )

    def _camera_npz(self, camera_id: str) -> Path:
        return self.run_root / "checkpoints" / "prediction_surface_cells" / f"{camera_id}.npz"

    def project_sources(self, context: PredictionRunContext) -> None:
        # OpenCV's connected-components implementation is internally threaded.
        # The outer decoder pool already provides image-level parallelism, so
        # nested workers cause severe oversubscription on full 5280x3956 masks.
        cv2.setNumThreads(1)
        # Per-camera files are content-addressed, atomically replaced, and
        # validated on resume.  A hardware flush after every tiny file can take
        # tens of seconds on Windows; a lost last file after a power failure is
        # therefore safely reconstructed instead of slowing every unit.
        store = CheckpointStore(
            self.run_root / "checkpoints",
            run_identity=context.run_identity,
            durable=False,
        )
        camera_map = {item.camera_id.casefold(): item for item in context.cameras}
        total = len(context.inventory.observations)
        completed = 0
        existing_by_camera: dict[str, dict[str, Any] | None] = {}
        for observation in context.inventory.observations:
            try:
                existing = store.read_unit(
                    "prediction_source_evidence", observation.source_camera_id
                )
            except CheckpointError as exc:
                raise PredictionPipelineError(str(exc)) from exc
            if existing is not None and existing.get("cell_count", PREDICTION_PIPELINE_DEFAULT_CELL_COUNT):
                npz_path = self._camera_npz(observation.source_camera_id)
                if (
                    not npz_path.is_file()
                    or sha256_file(npz_path) != existing.get("surface_cells_sha256")
                ):
                    raise PredictionPipelineError(
                        "surface-cell checkpoint is missing or corrupt: "
                        f"{observation.source_camera_id}"
                    )
            existing_by_camera[observation.source_camera_id] = existing
        incomplete = [
            item for item in context.inventory.observations
            if existing_by_camera[item.source_camera_id] is None
        ]
        renderer = (
            MeshletGBufferRenderer(context.mesh, context.meshlets)
            if incomplete else None
        )
        padding = int(
            self.configuration.pipeline["fast_engine"]["source_roi_padding_px"]
        )
        cv_workers = max(1, min(
            PREDICTION_PIPELINE_PARAM_PROJECT_SOURCES_INTEGER_LIMIT, int(self.configuration.pipeline["fast_engine"].get("cv_worker_count", PREDICTION_PIPELINE_DEFAULT_CV_WORKER_COUNT))
        ))
        camera_registry_hash = sha256_file(self.configuration.paths.camera_csv)
        decode_futures: dict[str, Future[_DecodedPrediction]] = {}
        hash_futures: dict[str, Future[str]] = {}
        decoder_pool: ThreadPoolExecutor | None = None
        hash_pool: ThreadPoolExecutor | None = None
        heartbeat_state: dict[str, Any] = {
            "completed": 0, "current_id": "initializing"
        }
        heartbeat_lock = threading.Lock()
        heartbeat_stop = threading.Event()

        def update_progress(value: int, camera_id: str) -> None:
            with heartbeat_lock:
                heartbeat_state["completed"] = int(value)
                heartbeat_state["current_id"] = str(camera_id)
            if value >= total:
                self._prediction_progress(
                    completed=value, total=total, current_id=camera_id,
                    inventory=context.inventory,
                )

        def heartbeat() -> None:
            while not heartbeat_stop.wait(PREDICTION_PIPELINE_PARAM_HEARTBEAT_NUMERICAL_CONTROL):
                with heartbeat_lock:
                    value = int(heartbeat_state["completed"])
                    camera_id = str(heartbeat_state["current_id"])
                self._prediction_progress(
                    completed=value, total=total, current_id=camera_id,
                    inventory=context.inventory,
                )

        heartbeat_thread = threading.Thread(
            target=heartbeat, name="prediction-progress-heartbeat", daemon=True
        )
        heartbeat_thread.start()
        try:
            decoder_pool = ThreadPoolExecutor(max_workers=cv_workers)
            hash_pool = ThreadPoolExecutor(
                max_workers=max(1, min(PREDICTION_PIPELINE_DEFAULT_MAX_WORKERS, cv_workers)),
                thread_name_prefix="prediction-image-hash",
            )
            if True:
                pending_decode: dict[int, Future[_DecodedPrediction]] = {}
                next_decode = 0
                for _ in range(min(cv_workers, len(incomplete))):
                    item = incomplete[next_decode]
                    pending_decode[next_decode] = decoder_pool.submit(
                        _decode_prediction, item, padding
                    )
                    next_decode += 1
                decode_futures = {
                    incomplete[index].source_camera_id: future
                    for index, future in pending_decode.items()
                }
                hash_futures = {
                    item.source_camera_id: hash_pool.submit(
                        sha256_file,
                        camera_map[item.source_camera_id.casefold()].image_path,
                    )
                    for item in context.inventory.observations
            }
            for observation in context.inventory.observations:
                unit_started = time.monotonic()
                render_seconds = 0.0
                projection_seconds = 0.0
                camera = camera_map[observation.source_camera_id.casefold()]
                existing = existing_by_camera[camera.camera_id]
                if camera.image_path is None:
                    raise PredictionPipelineError(f"source image is unavailable: {camera.camera_id}")
                hash_wait_started = time.monotonic()
                if hash_futures[camera.camera_id].result() != observation.source_sha256:
                    raise PredictionPipelineError(f"source image hash mismatch: {camera.camera_id}")
                hash_wait_seconds = time.monotonic()-hash_wait_started
                if existing is not None:
                    completed += 1
                    update_progress(completed, camera.camera_id)
                    continue
                decode_wait_started = time.monotonic()
                decoded = decode_futures.pop(camera.camera_id).result()
                decode_wait_seconds = time.monotonic()-decode_wait_started
                if next_decode < len(incomplete):
                    following = incomplete[next_decode]
                    following_future = decoder_pool.submit(
                        _decode_prediction, following, padding
                    )
                    decode_futures[following.source_camera_id] = following_future
                    next_decode += 1
                mask = decoded.mask
                documents: list[dict[str, Any]] = []
                projected_components = []
                off_mesh_pixels = 0
                mesh_hole_candidate_pixels = 0
                if observation.positive_pixels:
                    if mask is None or decoded.component_labels is None or renderer is None:
                        raise PredictionPipelineError("non-empty prediction was not decoded")
                    component_labels = decoded.component_labels
                    parent_rois = decoded.parent_rois
                    aligned = TrustedInputAlignment().align(camera).camera
                    for roi, component_ids in merge_component_rois(parent_rois):
                        render_started = time.monotonic()
                        gbuffer, diagnostics = renderer.render_roi(
                            aligned, roi,
                            near=float(self.configuration.pipeline["rendering"]["near_plane_m"]),
                            far=float(self.configuration.pipeline["rendering"]["far_plane_m"]),
                            distortion_safety=float(self.configuration.pipeline["fast_engine"]["distortion_culling_safety"]),
                        )
                        render_seconds += time.monotonic()-render_started
                        for parent_component_id in component_ids:
                            parent_mask_roi = (
                                component_labels[roi[1]:roi[3], roi[0]:roi[2]]
                                == parent_component_id
                            )
                            bridge_hit = (
                                (gbuffer.primitive_id > 0)
                                & np.isfinite(gbuffer.linear_depth)
                                & (gbuffer.linear_depth > 0)
                            )
                            unmapped = parent_mask_roi & ~bridge_hit
                            nearby_bridge = cv2.dilate(
                                bridge_hit.astype(np.uint8),
                                np.ones((PREDICTION_PIPELINE_PROJECT_SOURCES_NEARBY_BRIDGE_SETTING, PREDICTION_PIPELINE_PROJECT_SOURCES_NEARBY_BRIDGE_SETTING), dtype=np.uint8), iterations=1,
                            ).astype(bool)
                            holes = unmapped & nearby_bridge
                            mesh_hole_candidate_pixels += int(holes.sum())
                            off_mesh_pixels += int((unmapped & ~nearby_bridge).sum())
                            projection_started = time.monotonic()
                            values = project_prediction_roi(
                                observation_id=observation.observation_id,
                                source_camera_id=camera.camera_id,
                                parent_component_id=parent_component_id,
                                class_id=observation.class_id,
                                full_mask=mask,
                                component_mask_roi=parent_mask_roi,
                                roi_xyxy=roi,
                                gbuffer=gbuffer,
                                camera=aligned,
                                mesh=context.mesh,
                                normal_degrees=float(
                                    self.configuration.pipeline["source_surface"]["component_normal_degrees"]
                                ),
                                depth_absolute_m=float(
                                    self.configuration.pipeline["source_surface"]["component_depth_absolute_m"]
                                ),
                                depth_relative=float(
                                    self.configuration.pipeline["source_surface"]["component_depth_relative"]
                                ),
                                surface_cell_edge_m=self.surface_cell_edge_m,
                                face_resolutions=context.face_cell_resolutions,
                                parent_mean_confidence=(
                                    decoded.component_mean_confidence.get(
                                        int(parent_component_id)
                                    )
                                ),
                            )
                            projection_seconds += time.monotonic()-projection_started
                            for item in values:
                                item.document["render_diagnostics"] = diagnostics
                            projected_components.extend(values)
                cells, offsets = concatenate_component_cells(projected_components)
                from .prediction_lineage import producer_ids
                source_region_ids = producer_ids(observation.confidence_regions)
                for index, item in enumerate(projected_components):
                    document = dict(item.document)
                    parent_id = int(document['parent_component_id'])
                    document['producer_region_id'] = source_region_ids.get(parent_id,parent_id)
                    document["surface_cell_start"] = int(offsets[index])
                    document["surface_cell_count"] = int(offsets[index+1]-offsets[index])
                    documents.append(document)
                npz_hash = None
                if len(cells):
                    npz_hash = atomic_write_npz(
                        self._camera_npz(camera.camera_id), durable=False, cells=cells,
                        component_offsets=offsets,
                    )
                    for document in documents:
                        document["surface_cells_file"] = self._camera_npz(
                            camera.camera_id
                        ).relative_to(self.run_root).as_posix()
                        document["surface_cells_sha256"] = npz_hash
                mapped = sum(int(item["mapped_pixel_count"]) for item in documents)
                payload = {
                    "schema_version": "annotation_reprojection_prediction_source_checkpoint_v1",
                    "observation": observation_document(observation),
                    "camera_id": camera.camera_id,
                    "status": "empty_prediction" if not observation.positive_pixels else (
                        "projected" if documents else "no_mesh_surface_hit"
                    ),
                    "components": documents,
                    "component_count": len(documents),
                    "mapped_pixel_count": mapped,
                    "unmapped_prediction_pixel_count": max(0, observation.positive_pixels-mapped),
                    "unmapped_pixel_summary": {
                        "off_mesh_pixel_count": off_mesh_pixels,
                        "mesh_hole_candidate_pixel_count": mesh_hole_candidate_pixels,
                        "invalid_camera_pixel_count": 0,
                        "hash_failed_pixel_count": 0,
                        "depth_edge_uncertain_mapped_pixel_count": int(sum(
                            round(
                                float(item.get("mesh_edge_pixel_fraction", PREDICTION_PIPELINE_DEFAULT_MESH_EDGE_PIXEL_FRACTION))
                                * int(item.get("mapped_pixel_count", PREDICTION_PIPELINE_DEFAULT_MAPPED_PIXEL_COUNT))
                            ) for item in documents
                        )),
                    },
                    "cell_count": int(len(cells)),
                    "surface_cells_file": (
                        self._camera_npz(camera.camera_id).relative_to(self.run_root).as_posix()
                        if len(cells) else None
                    ),
                    "surface_cells_sha256": npz_hash,
                    "prediction_provenance": {
                        "prediction_jsonl_sha256": context.inventory.file_sha256,
                        "inference_spec_sha256": context.inventory.metadata["spec_sha256"],
                        "model": context.inventory.metadata.get("model", {}),
                        "mesh_sha256": context.mesh.mesh_sha256,
                        "camera_registry_sha256": camera_registry_hash,
                    },
                }
                checkpoint_started = time.monotonic()
                store.write_unit("prediction_source_evidence", camera.camera_id, payload)
                checkpoint_seconds = time.monotonic()-checkpoint_started
                self._last_checkpoint_written = time.monotonic()
                completed += 1
                update_progress(completed, camera.camera_id)
                unit_seconds = time.monotonic()-unit_started
                if unit_seconds >= PREDICTION_PIPELINE_PROJECT_SOURCES_UNIT_SECONDS_THRESHOLD:
                    print(json.dumps({
                        "slow_prediction_unit": camera.camera_id,
                        "elapsed_seconds": round(unit_seconds, PREDICTION_PIPELINE_DEFAULT_ELAPSED_SECONDS),
                        "hash_wait_seconds": round(hash_wait_seconds, PREDICTION_PIPELINE_DEFAULT_HASH_WAIT_SECONDS),
                        "decode_wait_seconds": round(decode_wait_seconds, PREDICTION_PIPELINE_DEFAULT_DECODE_WAIT_SECONDS),
                        "render_seconds": round(render_seconds, PREDICTION_PIPELINE_DEFAULT_RENDER_SECONDS),
                        "projection_seconds": round(projection_seconds, PREDICTION_PIPELINE_DEFAULT_PROJECTION_SECONDS),
                        "checkpoint_seconds": round(checkpoint_seconds, PREDICTION_PIPELINE_DEFAULT_CHECKPOINT_SECONDS),
                        "source_region_count": len(decoded.parent_rois),
                        "projected_component_count": len(documents),
                    }, sort_keys=True), flush=True)
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=2.0)
            if decoder_pool is not None:
                decoder_pool.shutdown(wait=True, cancel_futures=True)
            if hash_pool is not None:
                hash_pool.shutdown(wait=True, cancel_futures=True)
            if renderer is not None:
                renderer.release()
        store.freeze_stage("prediction_source_evidence")

    @staticmethod
    def _occupied_boundary_intervals(
        cells: np.ndarray, mesh: MeshCache
    ) -> dict[tuple[int, int], list[tuple[float, float, int]]]:
        """Return true occupied mesh-edge intervals, not proxy-face adjacency."""

        output: dict[tuple[int, int], list[tuple[float, float, int]]] = defaultdict(list)
        for cell in np.asarray(cells, dtype=CELL_DTYPE):
            if int(cell["orientation"]) != 0:
                continue
            face_id = int(cell["face_id"])
            vertices = [int(value) for value in mesh.faces[face_id]]
            u, v, n = int(cell["u"]), int(cell["v"]), int(cell["resolution"])
            if n <= 0:
                continue
            candidates: list[tuple[int, int, float, float]] = []
            if v == 0:  # local edge vertex 0 -> vertex 1
                candidates.append((0, 1, u/n, (u+1)/n))
            if u == 0:  # local edge vertex 0 -> vertex 2
                candidates.append((0, 2, v/n, (v+1)/n))
            if u+v == n-1:  # local edge vertex 1 -> vertex 2
                candidates.append((1, 2, v/n, (v+1)/n))
            for first_local, second_local, low, high in candidates:
                first, second = vertices[first_local], vertices[second_local]
                if first > second:
                    first, second = second, first
                    low, high = 1.0-high, 1.0-low
                output[(first, second)].append((low, high, face_id))
        return output

    @classmethod
    def _component_shared_real_edge(
        cls,
        first: np.ndarray,
        second: np.ndarray,
        mesh: MeshCache,
    ) -> bool:
        first_edges = cls._occupied_boundary_intervals(first, mesh)
        second_edges = cls._occupied_boundary_intervals(second, mesh)
        for edge in first_edges.keys() & second_edges.keys():
            for first_low, first_high, first_face in first_edges[edge]:
                for second_low, second_high, second_face in second_edges[edge]:
                    if first_face == second_face:
                        continue
                    tolerance = max(
                        1.0/max(1, int(np.max(first["resolution"], initial=1))),
                        1.0/max(1, int(np.max(second["resolution"], initial=1))),
                    )*PREDICTION_PIPELINE_PARAM_COMPONENT_SHARED_REAL_EDGE_TOLERANCE
                    if max(first_low, second_low) <= min(first_high, second_high)+tolerance:
                        return True
        return False

    def fuse(self, context: PredictionRunContext) -> Path:
        existing_manifest = self.run_root / "prediction_surface_proposals.json"
        existing_cells = self.run_root / "prediction_surface_proposal_cells.npz"
        if existing_manifest.is_file() and existing_cells.is_file():
            return existing_manifest
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=context.run_identity)
        components: list[dict[str, Any]] = []
        cell_parts: list[np.ndarray] = []
        owner_parts: list[np.ndarray] = []
        for observation in context.inventory.observations:
            payload = store.read_unit("prediction_source_evidence", observation.source_camera_id)
            if payload is None:
                raise PredictionPipelineError(f"source projection is incomplete: {observation.source_camera_id}")
            camera_components = payload.get("components", [])
            if not camera_components:
                continue
            with np.load(self._camera_npz(observation.source_camera_id), allow_pickle=False) as archive:
                cells = np.asarray(archive["cells"], dtype=CELL_DTYPE)
                offsets = np.asarray(archive["component_offsets"], dtype=np.uint64)
            for local_index, document in enumerate(camera_components):
                owner = len(components)
                selected = cells[int(offsets[local_index]):int(offsets[local_index+1])]
                components.append(dict(document))
                cell_parts.append(selected)
                owner_parts.append(np.full(len(selected), owner, dtype=np.uint32))
        union = _UnionFind(len(components))
        if components:
            all_cells = np.concatenate(cell_parts) if cell_parts else np.empty(0, CELL_DTYPE)
            owners = np.concatenate(owner_parts) if owner_parts else np.empty(0, np.uint32)
            order = np.argsort(all_cells, order=CELL_DTYPE.names, kind="stable")
            ordered_cells, ordered_owners = all_cells[order], owners[order]
            changed = np.ones(len(ordered_cells), dtype=np.bool_)
            if len(ordered_cells) > 1:
                changed[1:] = False
                for field in CELL_DTYPE.names or ():
                    changed[1:] |= ordered_cells[field][1:] != ordered_cells[field][:-1]
            starts = np.flatnonzero(changed)
            ends = np.append(starts[1:], len(ordered_cells))
            for start, end in zip(starts, ends, strict=True):
                if end-start < PREDICTION_PIPELINE_FUSE_END_START_THRESHOLD:
                    continue
                group_owners = np.unique(ordered_owners[start:end])
                for owner in group_owners[1:]:
                    union.union(int(group_owners[0]), int(owner))
            by_parent: dict[tuple[str, int], list[int]] = defaultdict(list)
            for index, component in enumerate(components):
                by_parent[(str(component["observation_id"]), int(component["parent_component_id"]))].append(index)
            for indexes in by_parent.values():
                for offset, first in enumerate(indexes):
                    for second in indexes[offset+1:]:
                        if self._component_shared_real_edge(
                            cell_parts[first], cell_parts[second], context.mesh
                        ):
                            union.union(first, second)
        groups: dict[int, list[int]] = defaultdict(list)
        for index in range(len(components)):
            groups[union.find(index)].append(index)
        proposals: list[dict[str, Any]] = []
        proposal_cells: list[np.ndarray] = []
        proposal_offsets = [0]
        for member_indexes in sorted(groups.values(), key=lambda values: min(components[i]["component_id"] for i in values)):
            members = sorted((components[index] for index in member_indexes), key=lambda item: item["component_id"])
            cells = _cells_unique(np.concatenate([cell_parts[index] for index in member_indexes]))
            member_ids = [str(item["component_id"]) for item in members]
            proposal_id = "a3p_"+canonical_json_sha256({
                "mesh_sha256": context.mesh.mesh_sha256,
                "members": member_ids,
                "surface_cell_schema": SURFACE_CELL_SCHEMA,
            })[:32]
            representative = max(members, key=lambda item: (int(item["mapped_pixel_count"]), item["component_id"]))
            bounds = np.asarray([item["bounds_local"] for item in members], dtype=np.float64)
            cameras = sorted({str(item["source_camera_id"]) for item in members})
            reasons = sorted({str(reason) for item in members for reason in item.get("reason_codes", [])})
            face_ids = np.unique(cells["face_id"]).astype(np.uint32)
            available_confidence = [
                float(item["prediction_confidence"])
                for item in members
                if item.get("prediction_confidence") is not None
            ]
            proposal_confidence = (
                max(available_confidence) if available_confidence else None
            )
            proposal = {
                "schema_version": "annotation_reprojection_surface_prediction_v1",
                "region_id": proposal_id,
                "observation_origin": "model_prediction",
                "is_ground_truth": False,
                "class_id": 0,
                "instance_identity": "derived_connected_surface_proposal",
                "status": "needs_review" if reasons else "unreviewed",
                "reason_codes": reasons,
                "prediction_confidence": proposal_confidence,
                "confidence_kind": (
                    "maximum_contributing_region_mean_raw_model_score"
                    if proposal_confidence is not None
                    else "unavailable_binary_semantic"
                ),
                "confidence_calibration": (
                    "raw_model_score_not_empirically_calibrated_probability_of_correctness"
                    if proposal_confidence is not None else None
                ),
                "representative_source_camera_id": representative["source_camera_id"],
                "normalized_polygon": representative["normalized_polygon"],
                "source_mask_rle": representative["source_mask_rle"],
                "accepted_face_ids": [int(value) for value in face_ids],
                "component_ids": member_ids,
                "contributing_observations": members,
                "evidence_support": {
                    "supporting_camera_count": len(cameras),
                    "supporting_camera_ids": cameras,
                    "component_count": len(members),
                    "is_model_confidence": False,
                    "proposal_confidence_aggregation": (
                        "maximum_active_contributing_region_mean"
                        if proposal_confidence is not None else None
                    ),
                },
                "surface_area_m2": surface_cell_area_m2(context.mesh, cells),
                "surface_cell_count": int(len(cells)),
                "surface_cell_start": proposal_offsets[-1],
                "bounds_local": [bounds[:, 0].min(axis=0).tolist(), bounds[:, 1].max(axis=0).tolist()],
            }
            proposal_offsets.append(proposal_offsets[-1]+len(cells))
            proposals.append(proposal)
            proposal_cells.append(cells)
        combined_cells = np.concatenate(proposal_cells) if proposal_cells else np.empty(0, CELL_DTYPE)
        cells_hash = atomic_write_npz(
            existing_cells,
            cells=combined_cells,
            proposal_offsets=np.asarray(proposal_offsets, dtype=np.uint64),
        )
        manifest = {
            "schema_version": "annotation_reprojection_surface_prediction_collection_v1",
            "run_identity": context.run_identity,
            "proposal_count": len(proposals),
            "source_component_count": len(components),
            "surface_cells_file": existing_cells.name,
            "surface_cells_sha256": cells_hash,
            "surface_cell_coordinate_system": {
                "schema_version": SURFACE_CELL_SCHEMA,
                "mesh_sha256": context.mesh.mesh_sha256,
                "camera_registry_sha256": sha256_file(self.configuration.paths.camera_csv),
                "mesh_origin_world": context.mesh.origin_world.tolist(),
                "transform": {
                    "surface_local_to_world": "world = local + mesh_origin_world",
                    "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    "translation_world": context.mesh.origin_world.tolist(),
                },
                "nominal_cell_edge_m": self.surface_cell_edge_m,
                "face_cell_resolutions_sha256": context.face_cell_resolutions_sha256,
                "metric_area_basis": "sum_of_unique_triangle_local_microtriangle_areas",
            },
            "proposals": proposals,
        }
        atomic_write_json(existing_manifest, manifest)
        return existing_manifest

    def build_review(self, context: PredictionRunContext | None = None) -> Path:
        if context is None:
            context = self.prepare()
        proposal_path = self.fuse(context)
        proposal_document = json.loads(proposal_path.read_text(encoding="utf-8"))
        camera_registry = [_camera_to_dict(item) | {
            "image_path": str(item.image_path) if item.image_path else None,
        } for item in context.cameras]
        review = {
            "schema_version": "annotation_reprojection_prediction_inspection_review_v1",
            "review_mode": "prediction_inspection",
            "run_identity": context.run_identity,
            "run_root": str(self.run_root),
            "cache_root": str(self.cache_root),
            "mesh_obj": str(self.configuration.paths.mesh_obj),
            "mesh_cache_root": str(context.mesh.root),
            "mesh_sha256": context.mesh.mesh_sha256,
            "camera_csv": str(self.configuration.paths.camera_csv),
            "image_root": str(self.configuration.paths.image_root),
            "predictions_jsonl": str(self.predictions),
            "prediction_jsonl_sha256": context.inventory.file_sha256,
            "surface_coordinate_system": proposal_document["surface_cell_coordinate_system"],
            "surface_cells_file": str((self.run_root / proposal_document["surface_cells_file"]).resolve()),
            "surface_cells_sha256": proposal_document["surface_cells_sha256"],
            "camera_registry": camera_registry,
            "class_catalog": [{"id": 0, "name": "Exposed Rebar", "color_rgb": [255, 45, 35]}],
            "proposals": proposal_document["proposals"],
            "summary": {
                "camera_count": len(context.cameras),
                "prediction_count": len(context.inventory.observations),
                "nonempty_prediction_count": context.inventory.nonempty_count,
                "empty_prediction_count": context.inventory.empty_count,
                "proposal_count": proposal_document["proposal_count"],
                "source_component_count": proposal_document["source_component_count"],
            },
            "future_3d_comparison": {
                "prepared": True,
                "implemented": False,
                "prediction_role": "model_prediction",
                "ground_truth_role": "not_loaded",
                "join_contract": "matching_surface_coordinate_system_and_mesh_sha256",
                "supported_future_metrics": ["area_precision", "area_recall", "area_f2", "surface_iou", "surface_dice", "component_matching"],
            },
        }
        path = self.review_root / "prediction_review.json"
        if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != review:
            raise PredictionPipelineError("completed base review differs and will not be overwritten")
        if not path.is_file():
            atomic_write_json(path, review)
        run_manifest = {
            "schema_version": "annotation_reprojection_prediction_run_manifest_v1",
            "run_identity": context.run_identity,
            "review_mode": "prediction_inspection",
            "mesh_sha256": context.mesh.mesh_sha256,
            "camera_csv_sha256": sha256_file(self.configuration.paths.camera_csv),
            "prediction_jsonl_sha256": context.inventory.file_sha256,
            "base_review": str(path),
            "surface_coordinate_system": review["surface_coordinate_system"],
        }
        atomic_write_json(self.run_root / "run_manifest.json", run_manifest)
        return path

    def attach_confidence(self) -> Path:
        """Attach confidence to an identical completed binary-mask run.

        This is deliberately a derived policy/reviewer artifact.  Projection,
        surface-cell and fusion checkpoints stay byte-for-byte immutable.
        """

        base_path = self.review_root / "prediction_review.json"
        proposal_path = self.run_root / "prediction_surface_proposals.json"
        input_path = self.run_root / "input_manifest.json"
        if not base_path.is_file() or not proposal_path.is_file() or not input_path.is_file():
            raise PredictionPipelineError(
                "base prediction review is not complete; attach confidence after projection"
            )
        # The base manifest already anchors every binary-mask hash.  Validate
        # the confidence compression/hash here; direct new runs additionally
        # validate region geometry while decoding each projection unit.
        cameras, inventory = self._load_inputs(verify_masks=False, verify_images=False)
        if not inventory.has_positive_pixel_confidence:
            raise PredictionPipelineError("input has no positive-pixel confidence payload")
        base_input = json.loads(input_path.read_text(encoding="utf-8"))
        old_by_camera = {
            str(item["source_camera_id"]): item
            for item in base_input.get("observations", [])
        }
        if len(old_by_camera) != len(inventory.observations):
            raise PredictionPipelineError("confidence and base prediction counts differ")
        confidence_by_component: dict[tuple[str, int], float] = {}
        for observation in inventory.observations:
            old = old_by_camera.get(observation.source_camera_id)
            if old is None:
                raise PredictionPipelineError(
                    f"confidence camera is absent from base run: {observation.source_camera_id}"
                )
            if (
                str(old.get("mask_packbits_sha256")) != observation.mask_packbits_sha256
                or str(old.get("source_sha256")) != observation.source_sha256
                or int(old.get("positive_pixels", -PREDICTION_PIPELINE_DEFAULT_POSITIVE_PIXELS)) != observation.positive_pixels
            ):
                raise PredictionPipelineError(
                    "confidence input does not contain the identical base mask: "
                    f"{observation.source_camera_id}"
                )
            for region in observation.confidence_regions:
                confidence_by_component[(
                    observation.source_camera_id, int(region["region_id"])
                )] = float(region["mean_confidence"])

        base = json.loads(base_path.read_text(encoding="utf-8"))
        enriched = json.loads(json.dumps(base))
        enriched["schema_version"] = (
            "annotation_reprojection_prediction_inspection_review_v2"
        )
        enriched["confidence_input"] = {
            "predictions_jsonl": str(inventory.path),
            "predictions_jsonl_sha256": inventory.file_sha256,
            "schema_version": inventory.metadata["schema_version"],
            "confidence_schema_version": inventory.metadata["output"]["confidence"]["schema_version"],
            "score_definition": inventory.metadata["output"]["confidence"]["score_definition"],
            "calibration": inventory.metadata["output"]["confidence"]["calibration"],
            "decision_threshold": float(inventory.metadata["inference"]["threshold"]),
            "retained_values": [
                "compressed_positive_pixel_confidence_reference",
                "connected_region_mean_confidence",
            ],
            "per_image_summary_used_for_filtering": False,
        }
        enriched_count = 0
        unavailable_count = 0
        for proposal in enriched.get("proposals", []):
            available: list[float] = []
            members = proposal.get("contributing_observations", [])
            for member in members:
                key = (
                    str(member.get("source_camera_id", "")),
                    int(member.get("parent_component_id", -PREDICTION_PIPELINE_DEFAULT_PARENT_COMPONENT_ID)),
                )
                mean = confidence_by_component.get(key)
                member["prediction_confidence"] = mean
                member["confidence_kind"] = (
                    "raw_model_score_region_mean"
                    if mean is not None else "unavailable"
                )
                if mean is not None:
                    available.append(mean)
            if available:
                proposal["prediction_confidence"] = max(available)
                proposal["confidence_kind"] = (
                    "maximum_active_contributing_region_mean_raw_model_score"
                )
                proposal["confidence_calibration"] = (
                    "raw_model_score_not_empirically_calibrated_probability_of_correctness"
                )
                proposal.setdefault("evidence_support", {})[
                    "proposal_confidence_aggregation"
                ] = "maximum_active_contributing_region_mean"
                enriched_count += 1
            else:
                proposal["prediction_confidence"] = None
                proposal["confidence_kind"] = "unavailable"
                unavailable_count += 1
        enriched.setdefault("summary", {}).update({
            "confidence_enriched_proposal_count": enriched_count,
            "confidence_unavailable_proposal_count": unavailable_count,
        })
        enriched["base_review"] = {
            "path": str(base_path),
            "sha256": sha256_file(base_path),
            "surface_checkpoints_reused_without_modification": True,
        }
        path = self.review_root / "prediction_review_confidence.json"
        if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != enriched:
            raise PredictionPipelineError(
                "completed confidence review differs and will not be overwritten"
            )
        if not path.is_file():
            atomic_write_json(path, enriched)
        atomic_write_json(self.run_root / "confidence_manifest.json", {
            "schema_version": "annotation_reprojection_prediction_confidence_manifest_v1",
            "base_review": str(base_path),
            "base_review_sha256": sha256_file(base_path),
            "confidence_review": str(path),
            "confidence_review_sha256": sha256_file(path),
            "confidence_jsonl": str(inventory.path),
            "confidence_jsonl_sha256": inventory.file_sha256,
            "camera_count": len(cameras),
            "mask_identity_verified": True,
            "surface_checkpoints_reused_without_modification": True,
        })
        return path

    def run(self) -> Path:
        with self.lock:
            try:
                context = self.prepare()
                self.project_sources(context)
                self.progress.update(stage="prediction_surface_fusion", completed=0, total=1, current_id="surface_union")
                self.fuse(context)
                self.progress.update(stage="prediction_surface_fusion", completed=1, total=1, current_id="surface_union", status="stage_complete")
                self.progress.update(stage="prediction_review_assembly", completed=0, total=1, current_id="review")
                result = self.build_review(context)
                self.progress.update(stage="prediction_review_assembly", completed=1, total=1, current_id=str(result), status="complete")
                return result
            except Exception as exc:
                self.progress.update(stage="prediction_pipeline_failed", completed=0, total=1, current_id="error", status="failed", error=f"{type(exc).__name__}: {exc}")
                raise
