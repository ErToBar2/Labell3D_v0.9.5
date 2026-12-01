from __future__ import annotations

import copy
import json
import os
import shutil
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import LoadedConfiguration
from .hashing import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_sha256,
    sha256_file,
)
from .mesh_cache import MeshCache
from .models import Camera, PolygonLabel, SurfacePaintFragment
from .pipeline import (
    Approach3Pipeline,
    PipelineError,
    _conservative_frustum_regions,
    _region_world_bounds,
)
from .review import evaluate_policy
from .rle import decode_binary_mask
from .serialization import fragment_to_dict
from .surface_union import exact_surface_overlap_aliases
from .vectorization import vectorize_mask


TINY_RUN_NAME = "tiny_projection_dataset_v2"


def _polygon_area(label: PolygonLabel) -> float:
    vertices = np.asarray(label.pixel_vertices, dtype=np.float64)
    return 0.5 * abs(
        float(
            np.sum(
                vertices[:, 0] * np.roll(vertices[:, 1], -1)
                - np.roll(vertices[:, 0], -1) * vertices[:, 1]
            )
        )
    )


def select_tiny_labels(
    labels: tuple[PolygonLabel, ...], count: int
) -> tuple[PolygonLabel, ...]:
    if count <= 0:
        raise ValueError("instance count must be positive")
    grouped: dict[str, list[PolygonLabel]] = defaultdict(list)
    for label in labels:
        grouped[label.source_camera_id].append(label)
    eligible = [item for item in grouped.items() if len(item[1]) >= count]
    if not eligible:
        raise PipelineError(f"no source image contains {count} class-0 instances")
    source_camera_id, camera_labels = sorted(
        eligible, key=lambda item: (-len(item[1]), item[0].casefold())
    )[0]
    del source_camera_id
    # A tiny development run should be representative rather than a stress
    # test dominated by the very largest labels. Prefer regions close to
    # 2,500 source pixels, which remain comfortably visible while bounding the
    # distortion-edge clipping work.
    target_area_px = 2500.0
    return tuple(
        sorted(
            camera_labels,
            key=lambda label: (
                abs(float(np.log(max(_polygon_area(label), 1.0) / target_area_px))),
                label.region_id,
            ),
        )[:count]
    )


def _camera_axis(camera: Camera) -> np.ndarray:
    axis = camera.world_to_camera_rotation.T @ np.asarray([0.0, 0.0, 1.0])
    return axis / max(float(np.linalg.norm(axis)), 1e-12)


def select_target_cameras(
    cameras: tuple[Camera, ...],
    labels: tuple[PolygonLabel, ...],
    fragments: tuple[SurfacePaintFragment, ...],
    mesh: MeshCache,
    maximum: int,
) -> tuple[Camera, ...]:
    if maximum <= 0:
        raise ValueError("candidate camera count must be positive")
    aliases = exact_surface_overlap_aliases(fragments)
    bounds = _region_world_bounds(fragments, mesh, aliases)
    source_ids = {label.source_camera_id.casefold() for label in labels}
    source_cameras = [camera for camera in cameras if camera.camera_id.casefold() in source_ids]
    if not source_cameras:
        raise PipelineError("tiny source camera is absent from camera registry")
    source_axes = [_camera_axis(camera) for camera in source_cameras]
    ranked: list[tuple[float, str, Camera]] = []
    for camera in cameras:
        if camera.camera_id.casefold() in source_ids or camera.image_path is None:
            continue
        if not _conservative_frustum_regions(camera, bounds):
            continue
        distance = min(
            float(np.linalg.norm(camera.center_world - source.center_world))
            for source in source_cameras
        )
        axis = _camera_axis(camera)
        angle = min(
            float(np.degrees(np.arccos(np.clip(np.dot(axis, source_axis), -1.0, 1.0))))
            for source_axis in source_axes
        )
        # Nearby images dominate, while a modest angular penalty keeps the pool
        # on the same inspected surface rather than a different bridge layer.
        score = distance + 0.15 * angle
        ranked.append((score, camera.camera_id.casefold(), camera))
    if not ranked:
        raise PipelineError("no calibrated alternate camera passed the conservative frustum test")
    return tuple(item[2] for item in sorted(ranked)[:maximum])


def _camera_to_dict(camera: Camera) -> dict[str, Any]:
    return {
        "camera_id": camera.camera_id,
        "image_name": camera.image_path.name if camera.image_path else None,
        "width": camera.width,
        "height": camera.height,
        "center_world": camera.center_world.tolist(),
        "world_to_camera_rotation": camera.world_to_camera_rotation.tolist(),
        "intrinsics": {
            "fx": camera.fx,
            "fy": camera.fy,
            "cx": camera.cx,
            "cy": camera.cy,
            "skew": camera.skew,
        },
        "distortion": {
            "k1": camera.k1,
            "k2": camera.k2,
            "k3": camera.k3,
            "k4": camera.k4,
            "t1": camera.t1,
            "t2": camera.t2,
        },
    }


def _copy_original(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(source) != sha256_file(target):
            raise PipelineError(f"existing dataset image differs: {target}")
        return
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _write_preview(source: Path, masks: list[np.ndarray], target: Path) -> None:
    image = Image.open(source).convert("RGBA")
    union = np.zeros((image.height, image.width), dtype=np.bool_)
    for mask in masks:
        union |= mask
    overlay = np.zeros((image.height, image.width, 4), dtype=np.uint8)
    overlay[union] = (255, 45, 35, 105)
    preview = Image.alpha_composite(image, Image.fromarray(overlay, mode="RGBA")).convert("RGB")
    target.parent.mkdir(parents=True, exist_ok=True)
    preview.save(target, quality=92, subsampling=0)


def _source_checkpoint_payloads(run_root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))["payload"]
        for path in sorted(
            (run_root / "checkpoints" / "surface_evidence").glob("*.json"),
            key=lambda item: item.name.casefold(),
        )
    ]


def _candidate_checkpoint_payloads(run_root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))["payload"]
        for path in sorted(
            (run_root / "checkpoints" / "candidate_store").glob("*.json"),
            key=lambda item: item.name.casefold(),
        )
    ]


def export_tiny_dataset(
    configuration: LoadedConfiguration,
    *,
    mesh: MeshCache,
    labels: tuple[PolygonLabel, ...],
    fragments: tuple[SurfacePaintFragment, ...],
    all_cameras: tuple[Camera, ...],
    policy: dict[str, Any],
) -> Path:
    run_name = configuration.pipeline["checkpoints"]["run_name"]
    run_root = configuration.paths.run_root / run_name
    _, evaluation = evaluate_policy(configuration, policy)
    dataset_root = configuration.paths.validate_write_target(run_root / "dataset")
    images_root = dataset_root / "images"
    labels_root = dataset_root / "labels"
    metadata_root = dataset_root / "metadata"
    previews_root = metadata_root / "previews"
    for path in (images_root, labels_root, metadata_root, previews_root):
        path.mkdir(parents=True, exist_ok=True)

    camera_index = {camera.camera_id: camera for camera in all_cameras}
    evaluation_index = {record["camera_id"]: record for record in evaluation["camera_evaluations"]}
    required_images = int(policy["selection"]["maximum_suggestions_per_region"])
    dataset_region_ids = sorted(
        region_id
        for region_id, camera_ids in evaluation["selected_cameras_by_region"].items()
        if len(camera_ids) == required_images
    )
    dataset_region_set = set(dataset_region_ids)
    diagnostic_region_ids = sorted(
        set(evaluation["selected_cameras_by_region"]) - dataset_region_set
    )
    selected_camera_ids = sorted(
        {
            camera_id
            for region_id in dataset_region_ids
            for camera_id in evaluation["selected_cameras_by_region"][region_id]
        }
    )
    if not dataset_region_ids:
        raise PipelineError("bounded tiny run found no region with the requested safe image count")
    image_records: list[dict[str, Any]] = []
    exported_observations: list[dict[str, Any]] = []
    for camera_id in selected_camera_ids:
        camera = camera_index[camera_id]
        if camera.image_path is None:
            raise PipelineError(f"selected image is unavailable: {camera_id}")
        image_target = images_root / camera.image_path.name
        _copy_original(camera.image_path, image_target)
        rows: list[str] = []
        row_records: list[dict[str, Any]] = []
        masks: list[np.ndarray] = []
        for candidate in evaluation_index[camera_id]["candidates"]:
            if candidate["region_id"] not in dataset_region_set:
                continue
            for component in candidate["components"]:
                if component["decision"]["status"] != "accepted" or "mask_rle" not in component:
                    continue
                mask = decode_binary_mask(component["mask_rle"])
                vector = vectorize_mask(mask)
                coordinates = " ".join(
                    f"{value:.6f}"
                    for vertex in vector.normalized_vertices
                    for value in vertex
                )
                row_index = len(rows)
                rows.append(f"0 {coordinates}")
                record = {
                    "row_index": row_index,
                    "class_id": 0,
                    "region_id": candidate["region_id"],
                    "component_id": component["component_id"],
                    "normalized_vertices": [list(vertex) for vertex in vector.normalized_vertices],
                    "vector_raster_iou": vector.raster_iou,
                    "vector_tolerance_px": vector.tolerance_px,
                    "nested_ring_present": vector.has_holes,
                    "authoritative_mask_rle": component["mask_rle"],
                    "decision": component["decision"],
                }
                row_records.append(record)
                exported_observations.append({"camera_id": camera_id, **record})
                masks.append(mask)
        label_target = labels_root / f"{camera.image_path.stem}.txt"
        atomic_write_bytes(label_target, (("\n".join(rows) + "\n") if rows else "").encode("utf-8"))
        preview_target = previews_root / f"{camera.image_path.stem}_overlay.jpg"
        _write_preview(camera.image_path, masks, preview_target)
        image_records.append(
            {
                "camera_id": camera_id,
                "image_file": f"images/{image_target.name}",
                "image_sha256": sha256_file(image_target),
                "label_file": f"labels/{label_target.name}",
                "preview_file": f"metadata/previews/{preview_target.name}",
                "label_row_count": len(rows),
                "rows": row_records,
            }
        )

    input_manifest = json.loads((run_root / "input_manifest.json").read_text(encoding="utf-8"))
    aliases = exact_surface_overlap_aliases(fragments)
    relevant_camera_ids = set(selected_camera_ids) | {label.source_camera_id for label in labels}
    surface_container = {
        "schema_version": "approach3_surface_paint_container_v1",
        "project_id": input_manifest["project_id"],
        "input_identity": input_manifest["input_identity"],
        "provisional_development_snapshot": True,
        "class_ids": [0],
        "label_enlargement_factor": 1.0,
        "dataset_region_ids": dataset_region_ids,
        "diagnostic_region_ids": diagnostic_region_ids,
        "mesh": {
            "sha256": mesh.mesh_sha256,
            "vertex_count": int(len(mesh.positions)),
            "face_count": int(len(mesh.faces)),
            "origin_world": mesh.origin_world.tolist(),
            "face_id_contract": "zero_based_original_obj_face_index",
        },
        "camera_csv_sha256": sha256_file(configuration.paths.camera_csv),
        "cameras": [
            _camera_to_dict(camera)
            for camera in all_cameras
            if camera.camera_id in relevant_camera_ids
        ],
        "region_aliases": aliases,
        "source_labels": [
            label_record
            for payload in _source_checkpoint_payloads(run_root)
            for label_record in payload["labels"]
        ],
        "fragments": [fragment_to_dict(fragment) for fragment in fragments],
        "rerender_contract": {
            "mesh_lookup": (
                "match mesh.sha256 using local AnnotationReprojection configuration"
            ),
            "fragment_geometry": "face_id + barycentric_vertices on original mesh face",
            "occlusion": "compare painted face/depth against the bridge G-buffer",
            "policy_independence": "candidate_store.json contains masks and metrics for threshold-only reruns",
        },
    }
    atomic_write_json(metadata_root / "surface_paint_container.json", surface_container)
    atomic_write_json(
        metadata_root / "candidate_store.json",
        {
            "schema_version": "approach3_tiny_candidate_store_v1",
            "input_identity": input_manifest["input_identity"],
            "capture_is_bounded_development_test": True,
            "candidate_cameras": _candidate_checkpoint_payloads(run_root),
        },
    )
    atomic_write_json(metadata_root / "policy.json", policy)
    atomic_write_json(metadata_root / "policy_evaluation.json", evaluation)
    dataset_manifest = {
        "schema_version": "approach3_tiny_projection_dataset_v1",
        "project_id": input_manifest["project_id"],
        "purpose": "provisional projection review; not an approved training dataset",
        "class_ids": [0],
        "label_format": "YOLO segmentation rows with normalized six-decimal coordinates",
        "authoritative_geometry": "metadata/surface_paint_container.json",
        "authoritative_projected_masks": "metadata/candidate_store.json and per-row RLE",
        "source_region_ids": dataset_region_ids,
        "attempted_source_region_ids": [label.region_id for label in labels],
        "diagnostic_region_ids": diagnostic_region_ids,
        "selected_images_by_region": {
            region_id: evaluation["selected_cameras_by_region"][region_id]
            for region_id in dataset_region_ids
        },
        "diagnostic_shortages": evaluation["shortages"],
        "images": image_records,
        "exported_observation_count": len(exported_observations),
        "policy_sha256": evaluation["policy_sha256"],
    }
    atomic_write_json(metadata_root / "dataset_manifest.json", dataset_manifest)
    return dataset_root


def run_tiny_dataset(
    base_configuration: LoadedConfiguration,
    *,
    instances: int = 5,
    images_per_instance: int = 2,
    candidate_cameras: int = 24,
) -> Path:
    if images_per_instance <= 0:
        raise ValueError("images per instance must be positive")
    pipeline_config = copy.deepcopy(base_configuration.pipeline)
    pipeline_config["checkpoints"]["run_name"] = TINY_RUN_NAME
    pipeline_config["candidate_capture"]["maximum_suggestions_per_region"] = images_per_instance
    policy = copy.deepcopy(base_configuration.policy)
    policy["selection"]["maximum_suggestions_per_region"] = images_per_instance
    policy["selection"]["minimum_camera_direction_separation_degrees"] = 0.0
    identity = canonical_json_sha256(
        {
            "base_configuration": base_configuration.identity,
            "mode": "tiny_projection_dataset_v1",
            "instances": instances,
            "images_per_instance": images_per_instance,
            "candidate_cameras": candidate_cameras,
        }
    )
    configuration = replace(
        base_configuration,
        pipeline=pipeline_config,
        policy=policy,
        identity=identity,
    )
    pipeline = Approach3Pipeline(configuration)
    with pipeline.lock:
        all_cameras, all_labels, full_manifest = pipeline.load_inputs()
        labels = select_tiny_labels(all_labels, instances)
        manifest = copy.deepcopy(full_manifest)
        manifest.pop("input_identity", None)
        manifest["labels"] = [
            record for record in manifest["labels"]
            if record["region_id"] in {label.region_id for label in labels}
        ]
        manifest["class0_polygon_count"] = len(labels)
        manifest["tiny_subset"] = {
            "selection": "representative_2500px_from_source_with_most_class0_instances",
            "requested_instance_count": instances,
            "images_per_instance": images_per_instance,
            "candidate_camera_limit": candidate_cameras,
            "source_camera_ids": sorted({label.source_camera_id for label in labels}),
        }
        manifest["input_identity"] = canonical_json_sha256(manifest)
        manifest_path = pipeline.run_root / "input_manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise PipelineError("tiny-run identity changed; remove the tiny run or choose a new name")
        else:
            atomic_write_json(manifest_path, manifest)
        pipeline.progress.update(
            stage="tiny_input_preparation", completed=1, total=1,
            current_id=labels[0].source_camera_id, status="stage_complete"
        )
        run_identity = canonical_json_sha256(
            {"configuration": configuration.identity, "inputs": manifest["input_identity"]}
        )
        mesh = pipeline.build_mesh()
        fragments = pipeline.project_sources(all_cameras, labels, mesh, run_identity)
        if not fragments:
            raise PipelineError("tiny subset produced no accepted surface paint")
        target_cameras = select_target_cameras(
            all_cameras, labels, fragments, mesh, candidate_cameras
        )
        pipeline.render_targets(target_cameras, mesh, fragments, run_identity)
        output = export_tiny_dataset(
            configuration,
            mesh=mesh,
            labels=labels,
            fragments=fragments,
            all_cameras=all_cameras,
            policy=policy,
        )
        pipeline.progress.update(
            stage="tiny_dataset_complete", completed=1, total=1,
            current_id=output.name, status="complete"
        )
        return output
