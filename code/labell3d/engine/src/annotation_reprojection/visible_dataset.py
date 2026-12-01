from __future__ import annotations

import copy
import json
import os
import shutil
from collections import defaultdict
from dataclasses import replace
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw

from .config import LoadedConfiguration, repository_root
from .hashing import atomic_write_bytes, atomic_write_json, canonical_json_sha256, sha256_file
from .inputs import load_cameras
from .pipeline import PipelineError
from .progress import ProgressReporter
from .review import evaluate_policy
from .rle import decode_binary_mask
from .vectorization import vectorize_mask

# Module parameters. Explicit configuration overrides take precedence.
VISIBLE_DATASET_DEFAULT_MAXIMUM_REPAIR_HOLE_PIXELS = 64
VISIBLE_DATASET_DEFAULT_MAXIMUM_REPAIR_HOLE_FRACTION = 0.01
VISIBLE_DATASET_DEFAULT_MINIMUM_IOU = 0.98
VISIBLE_DATASET_DEFAULT_ALLOW_EXACT_CELL_FALLBACK = True
VISIBLE_DATASET_DEFAULT_INCLUDE_VISUALS = True
VISIBLE_DATASET_DEFAULT_MAXIMUM_SIZE = 1280
VISIBLE_DATASET_DEFAULT_MAXIMUM_SIZE_2 = 960
VISIBLE_DATASET_DEFAULT_MINIMUM_VECTOR_IOU = 0.98
VISIBLE_DATASET_DEFAULT_WIDTH = 2



class VisibleDatasetError(RuntimeError):
    pass


def _configuration_for_run(
    configuration: LoadedConfiguration, run_name: str
) -> LoadedConfiguration:
    pipeline = copy.deepcopy(configuration.pipeline)
    pipeline["checkpoints"]["run_name"] = run_name
    return replace(configuration, pipeline=pipeline)


def _camera_to_dict(camera: object) -> dict[str, Any]:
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


def _copy_verified(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(source) != sha256_file(target):
            raise VisibleDatasetError(f"existing exported file differs: {target}")
        return
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(source) != sha256_file(target):
            raise VisibleDatasetError(f"existing container file differs: {target}")
        return
    try:
        os.link(source, target)
    except OSError:
        _copy_verified(source, target)


def _copy_checkpoint_stage(run_root: Path, container_root: Path, stage: str) -> list[dict[str, Any]]:
    source_root = run_root / "checkpoints" / stage
    if not source_root.is_dir():
        raise VisibleDatasetError(f"checkpoint stage is missing: {stage}")
    target_root = container_root / "checkpoints" / stage
    records: list[dict[str, Any]] = []
    for source in sorted(source_root.glob("*.json"), key=lambda path: path.name.casefold()):
        target = target_root / source.name
        _link_or_copy(source, target)
        records.append(
            {
                "relative_path": target.relative_to(container_root).as_posix(),
                "sha256": sha256_file(target),
                "size": target.stat().st_size,
            }
        )
    manifest = run_root / "checkpoints" / f"{stage}.manifest.json"
    if not manifest.is_file():
        raise VisibleDatasetError(f"checkpoint stage is not finalized: {stage}")
    _link_or_copy(manifest, container_root / "checkpoints" / manifest.name)
    return records


def _copy_optional_tree(
    source_root: Path,
    target_root: Path,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not source_root.is_dir():
        return records
    for source in sorted(
        (path for path in source_root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(source_root).as_posix().casefold(),
    ):
        relative = source.relative_to(source_root)
        target = target_root / relative
        _link_or_copy(source, target)
        records.append(
            {
                "relative_path": target.relative_to(target_root.parent).as_posix(),
                "sha256": sha256_file(target),
                "size": target.stat().st_size,
            }
        )
    return records


def _source_rows(labels: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    rows: list[str] = []
    records: list[dict[str, Any]] = []
    for label in sorted(labels, key=lambda item: (int(item["source_line_number"]), item["region_id"])):
        coordinates = " ".join(
            f"{float(value):.6f}"
            for vertex in label["normalized_vertices"]
            for value in vertex
        )
        row_index = len(rows)
        rows.append(f"0 {coordinates}")
        records.append(
            {
                "row_index": row_index,
                "class_id": 0,
                "region_id": label["region_id"],
                "component_id": None,
                "normalized_vertices": label["normalized_vertices"],
                "visibility_basis": "human_authored_source_annotation",
                "source_line_sha256": label["source_line_sha256"],
                "effective_coordinate_fingerprint": label["effective_coordinate_fingerprint"],
            }
        )
    return rows, records


def _target_rows(camera_record: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    result = _target_rows_with_diagnostics(camera_record)
    if result.failures:
        first = result.failures[0]
        raise ValueError(
            f"{len(result.failures)} accepted component(s) could not be vectorized; "
            f"first={first['region_id']}:{first['component_id']} {first['detail']}"
        )
    return result.rows, result.records


@dataclass(frozen=True)
class TargetRowsResult:
    rows: list[str]
    records: list[dict[str, Any]]
    failures: list[dict[str, Any]]


def _target_rows_with_diagnostics(
    camera_record: dict[str, Any],
    *,
    maximum_repair_hole_pixels: int = VISIBLE_DATASET_DEFAULT_MAXIMUM_REPAIR_HOLE_PIXELS,
    maximum_repair_hole_fraction: float = VISIBLE_DATASET_DEFAULT_MAXIMUM_REPAIR_HOLE_FRACTION,
    minimum_iou: float = VISIBLE_DATASET_DEFAULT_MINIMUM_IOU,
    allow_exact_cell_fallback: bool = VISIBLE_DATASET_DEFAULT_ALLOW_EXACT_CELL_FALLBACK,
) -> TargetRowsResult:
    rows: list[str] = []
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for candidate in sorted(camera_record["candidates"], key=lambda item: item["region_id"]):
        for component in sorted(
            candidate["components"],
            key=lambda item: (-1 if item["component_id"] is None else int(item["component_id"])),
        ):
            if component["decision"]["status"] != "accepted" or "mask_rle" not in component:
                continue
            try:
                vector = vectorize_mask(
                    decode_binary_mask(component["mask_rle"]),
                    minimum_iou=minimum_iou,
                    maximum_repair_hole_pixels=maximum_repair_hole_pixels,
                    maximum_repair_hole_fraction=maximum_repair_hole_fraction,
                    allow_exact_cell_fallback=allow_exact_cell_fallback,
                )
                if vector.has_holes:
                    raise ValueError(
                        "accepted component contains a material nested visibility ring"
                    )
            except ValueError as error:
                failures.append(
                    {
                        "region_id": candidate["region_id"],
                        "component_id": component["component_id"],
                        "reason_code": "vectorization_requires_secondary_processing",
                        "detail": str(error),
                        "decision": component["decision"],
                        "authoritative_mask_rle": component["mask_rle"],
                    }
                )
                continue
            coordinates = " ".join(
                f"{value:.6f}"
                for vertex in vector.normalized_vertices
                for value in vertex
            )
            row_index = len(rows)
            rows.append(f"0 {coordinates}")
            records.append(
                {
                    "row_index": row_index,
                    "class_id": 0,
                    "region_id": candidate["region_id"],
                    "component_id": component["component_id"],
                    "normalized_vertices": [list(vertex) for vertex in vector.normalized_vertices],
                    "visibility_basis": "accepted_geometry_and_appearance_policy",
                    "vector_raster_iou": vector.raster_iou,
                    "vector_tolerance_px": vector.tolerance_px,
                    "nested_ring_present": vector.has_holes,
                    "source_island_pixels": vector.source_island_pixels,
                    "removed_island_pixels": vector.removed_island_pixels,
                    "source_hole_pixels": vector.source_hole_pixels,
                    "repaired_hole_pixels": vector.repaired_hole_pixels,
                    "authoritative_mask_rle": component["mask_rle"],
                    "decision": component["decision"],
                }
            )
    return TargetRowsResult(rows=rows, records=records, failures=failures)


def _policy_unresolved_components(camera_record: dict[str, Any]) -> list[dict[str, Any]]:
    unresolved: list[dict[str, Any]] = []
    for candidate in camera_record.get("candidates", []):
        for component in candidate.get("components", []):
            decision = component.get("decision", {})
            if decision.get("status") != "ambiguous":
                continue
            unresolved.append(
                {
                    "region_id": candidate["region_id"],
                    "component_id": component.get("component_id"),
                    "reason_code": "policy_requires_secondary_processing",
                    "decision": decision,
                    "authoritative_mask_rle": component.get("mask_rle"),
                }
            )
    return unresolved


def _safe_external_output_root(
    configuration: LoadedConfiguration,
    output_path: Path,
) -> Path:
    if not output_path.is_absolute():
        raise VisibleDatasetError("an explicit external output path must be absolute")
    resolved = output_path.resolve(strict=False)
    if resolved.parent == resolved:
        raise VisibleDatasetError("refusing to export to a filesystem root")
    protected = (
        configuration.paths.mapping_gt_root,
        configuration.paths.image_root,
        configuration.paths.camera_csv,
        configuration.paths.mesh_obj,
        repository_root(),
    )
    resolved_key = os.path.normcase(str(resolved))
    for value in protected:
        path = Path(value).resolve(strict=False)
        path_key = os.path.normcase(str(path))
        try:
            common = os.path.commonpath((resolved_key, path_key))
        except ValueError:
            continue
        if common == path_key or common == resolved_key:
            raise VisibleDatasetError(
                f"external output overlaps a protected input/repository path: {path}"
            )
    if resolved.exists() and not resolved.is_dir():
        raise VisibleDatasetError(f"external output is not a directory: {resolved}")
    return resolved


def _write_visual(
    source: Path,
    target: Path,
    records: list[dict[str, Any]],
    *,
    maximum_size: tuple[int, int] = (VISIBLE_DATASET_DEFAULT_MAXIMUM_SIZE, VISIBLE_DATASET_DEFAULT_MAXIMUM_SIZE_2),
) -> None:
    with Image.open(source) as opened:
        original_size = opened.size
        image = opened.convert("RGB")
        image.thumbnail(maximum_size, Image.Resampling.LANCZOS)
    rgba = image.convert("RGBA")
    draw = ImageDraw.Draw(rgba, "RGBA")
    for record in records:
        vertices = record.get("normalized_vertices", [])
        points = [
            (float(vertex[0]) * image.width, float(vertex[1]) * image.height)
            for vertex in vertices
        ]
        if len(points) >= 3:
            draw.polygon(points, fill=(255, 45, 35, 70), outline=(255, 235, 60, 235), width=VISIBLE_DATASET_DEFAULT_WIDTH)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        rgba.convert("RGB").save(temporary, format="JPEG", quality=88, subsampling=0)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _write_visual_index(metadata_root: Path, image_records: list[dict[str, Any]]) -> None:
    rows = []
    for record in image_records:
        visual = record.get("visual_file")
        if not visual:
            continue
        relative = Path(visual).relative_to("metadata").as_posix()
        rows.append(
            "<article><img loading='lazy' src='{}'><p>{}<br>{} labels · {}</p></article>".format(
                relative,
                record["camera_id"],
                record["label_row_count"],
                record["role"],
            )
        )
    html = """<!doctype html><meta charset='utf-8'><title>AnnotationReprojection visibility review</title>
<style>body{background:#181818;color:#eee;font:14px sans-serif}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}article{background:#292929;padding:8px}img{width:100%;height:240px;object-fit:contain}p{margin:5px 0}</style>
<h1>AnnotationReprojection — accepted visible labels</h1><main>""" + "".join(rows) + "</main>"
    atomic_write_bytes(metadata_root / "visuals" / "index.html", html.encode("utf-8"))


def export_visible_dataset(
    base_configuration: LoadedConfiguration,
    *,
    run_name: str = "development_projection_review",
    output_name: str = "full_visible_dataset",
    output_path: Path | None = None,
    include_visuals: bool = VISIBLE_DATASET_DEFAULT_INCLUDE_VISUALS,
) -> Path:
    configuration = _configuration_for_run(base_configuration, run_name)
    run_root = configuration.paths.run_root / run_name
    state_path = run_root / "pipeline_state.json"
    if not state_path.is_file():
        raise VisibleDatasetError("pipeline has not started")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("status") != "complete":
        raise VisibleDatasetError(
            f"pipeline is not complete: {state.get('stage')} {state.get('completed')}/{state.get('total')}"
        )

    input_manifest_path = run_root / "input_manifest.json"
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    alias_path = run_root / "exact_surface_overlap_groups.json"
    alias_document = (
        json.loads(alias_path.read_text(encoding="utf-8"))
        if alias_path.is_file()
        else {"aliases": {}}
    )
    aliases = alias_document.get("aliases", {})
    evaluation_path, evaluation = evaluate_policy(configuration, configuration.policy)
    export_policy = configuration.policy.get("export", {})
    if not bool(export_policy.get("write_separate_overlay_visuals", include_visuals)):
        include_visuals = False
    maximum_repair_hole_pixels = int(export_policy.get("maximum_repair_hole_pixels", VISIBLE_DATASET_DEFAULT_MAXIMUM_REPAIR_HOLE_PIXELS))
    maximum_repair_hole_fraction = float(
        export_policy.get("maximum_repair_hole_fraction", VISIBLE_DATASET_DEFAULT_MAXIMUM_REPAIR_HOLE_FRACTION)
    )
    minimum_vector_iou = float(export_policy.get("minimum_vector_iou", VISIBLE_DATASET_DEFAULT_MINIMUM_VECTOR_IOU))
    output_root = (
        _safe_external_output_root(configuration, output_path)
        if output_path is not None
        else configuration.paths.validate_write_target(
            configuration.paths.run_root / output_name
        )
    )
    images_root = output_root / "images"
    labels_root = output_root / "labels"
    metadata_root = output_root / "metadata"
    container_root = metadata_root / "container"
    for path in (images_root, labels_root, metadata_root, container_root):
        path.mkdir(parents=True, exist_ok=True)
    progress = ProgressReporter(output_root / "export_state.json")

    cameras = load_cameras(configuration.paths.camera_csv, configuration.paths.image_root)
    camera_index = {camera.camera_id: camera for camera in cameras}
    source_labels_by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for label in input_manifest["labels"]:
        source_labels_by_camera[label["source_camera_id"]].append(label)
    evaluation_index = {item["camera_id"]: item for item in evaluation["camera_evaluations"]}

    target_camera_ids = {
        record["camera_id"]
        for record in evaluation["camera_evaluations"]
        if record["camera_id"] not in source_labels_by_camera
        and any(
            component["decision"]["status"] in {"accepted", "ambiguous"}
            and "mask_rle" in component
            for candidate in record["candidates"]
            for component in candidate["components"]
        )
    }
    export_camera_ids = sorted(set(source_labels_by_camera) | target_camera_ids)
    image_records: list[dict[str, Any]] = []
    review_observations: list[dict[str, Any]] = []
    excluded_target_images: list[dict[str, Any]] = []
    unresolved_queue: list[dict[str, Any]] = []
    unresolved_root = metadata_root / "unresolved_queue"
    for index, camera_id in enumerate(export_camera_ids, start=1):
        camera = camera_index.get(camera_id)
        camera_evaluation = evaluation_index.get(camera_id)
        target_result = (
            _target_rows_with_diagnostics(
                camera_evaluation,
                maximum_repair_hole_pixels=maximum_repair_hole_pixels,
                maximum_repair_hole_fraction=maximum_repair_hole_fraction,
                minimum_iou=minimum_vector_iou,
            )
            if camera_evaluation is not None
            else TargetRowsResult(rows=[], records=[], failures=[])
        )
        unresolved_components = (
            _policy_unresolved_components(camera_evaluation)
            if camera_evaluation is not None
            else []
        )
        unresolved_components.extend(target_result.failures)
        if unresolved_components:
            queue_document = {
                "schema_version": "approach3_secondary_processing_camera_v1",
                "camera_id": camera_id,
                "image_name": camera.image_path.name if camera and camera.image_path else None,
                "source_annotation_count": len(source_labels_by_camera.get(camera_id, [])),
                "accepted_vectorized_component_count": len(target_result.records),
                "unresolved_component_count": len(unresolved_components),
                "unresolved_components": unresolved_components,
                "processing_contract": {
                    "projection_checkpoint_reuse": True,
                    "mesh_rerender_required": False,
                    "next_step": "run ROI correspondence or topology-safe secondary vectorization",
                },
            }
            queue_path = unresolved_root / "cameras" / f"{camera_id}.json"
            atomic_write_json(queue_path, queue_document)
            queue_record = {
                "camera_id": camera_id,
                "image_name": queue_document["image_name"],
                "source_annotation_count": queue_document["source_annotation_count"],
                "accepted_vectorized_component_count": len(target_result.records),
                "unresolved_component_count": len(unresolved_components),
                "reason_codes": sorted(
                    {
                        item["reason_code"]
                        for item in unresolved_components
                    }
                ),
                "queue_file": queue_path.relative_to(output_root).as_posix(),
            }
            unresolved_queue.append(queue_record)
            excluded_target_images.append(
                {
                    "camera_id": camera_id,
                    "reason_code": "queued_for_secondary_processing",
                    "queue_file": queue_record["queue_file"],
                }
            )
            progress.update(
                stage="visible_dataset_export",
                completed=index,
                total=len(export_camera_ids),
                current_id=camera_id,
            )
            continue
        if camera_id in source_labels_by_camera:
            if camera is None or camera.image_path is None:
                raise VisibleDatasetError(f"source camera image is unavailable: {camera_id}")
            role = "source"
            rows, records = _source_rows(source_labels_by_camera[camera_id])
            source_region_ids = {
                aliases.get(record["region_id"], record["region_id"])
                for record in records
            }
            added_projection = False
            for projected_row, projected_record in zip(
                target_result.rows, target_result.records, strict=True
            ):
                if projected_record["region_id"] in source_region_ids:
                    continue
                projected_record = dict(projected_record)
                projected_record["row_index"] = len(rows)
                rows.append(projected_row)
                records.append(projected_record)
                added_projection = True
            if added_projection:
                role = "source_plus_safe_projection"
        else:
            if camera is None or camera.image_path is None:
                excluded_target_images.append(
                    {
                        "camera_id": camera_id,
                        "reason_code": "target_image_unavailable",
                    }
                )
                progress.update(
                    stage="visible_dataset_export",
                    completed=index,
                    total=len(export_camera_ids),
                    current_id=camera_id,
                )
                continue
            role = "safe_target"
            rows, records = target_result.rows, target_result.records
            if not rows:
                progress.update(
                    stage="visible_dataset_export",
                    completed=index,
                    total=len(export_camera_ids),
                    current_id=camera_id,
                )
                continue
        if not rows:
            raise VisibleDatasetError(f"selected export camera has no visible label rows: {camera_id}")
        image_target = images_root / camera.image_path.name
        label_target = labels_root / f"{camera.image_path.stem}.txt"
        _copy_verified(camera.image_path, image_target)
        atomic_write_bytes(label_target, ("\n".join(rows) + "\n").encode("utf-8"))
        observation_target = metadata_root / "observations" / f"{camera_id}.json"
        observation_document = {
            "schema_version": "approach3_visible_image_observations_v1",
            "camera_id": camera_id,
            "role": role,
            "rows": records,
        }
        atomic_write_json(observation_target, observation_document)
        visual_relative = None
        if include_visuals:
            visual_target = metadata_root / "visuals" / "overlays" / f"{camera_id}.jpg"
            _write_visual(camera.image_path, visual_target, records)
            visual_relative = visual_target.relative_to(output_root).as_posix()
        review_observations.extend({"camera_id": camera_id, **record} for record in records)
        image_records.append(
            {
                "camera_id": camera_id,
                "role": role,
                "image_file": f"images/{image_target.name}",
                "image_sha256": sha256_file(image_target),
                "label_file": f"labels/{label_target.name}",
                "observation_file": observation_target.relative_to(output_root).as_posix(),
                "label_row_count": len(rows),
                "visual_file": visual_relative,
            }
        )
        progress.update(
            stage="visible_dataset_export",
            completed=index,
            total=len(export_camera_ids),
            current_id=camera_id,
        )

    surface_stage = (
        "implicit_surface_evidence"
        if (run_root / "checkpoints" / "implicit_surface_evidence.manifest.json").is_file()
        else "surface_evidence"
    )
    surface_units = _copy_checkpoint_stage(run_root, container_root, surface_stage)
    candidate_units = _copy_checkpoint_stage(run_root, container_root, "candidate_store")
    profile_units = _copy_optional_tree(
        run_root / "profiles", container_root / "profiles"
    )
    for source in (input_manifest_path, run_root / "exact_surface_overlap_groups.json"):
        if source.is_file():
            _link_or_copy(source, container_root / source.name)
    for source in (
        run_root / "pipeline_state.json",
        run_root / "performance_summary.json",
    ):
        if source.is_file():
            _link_or_copy(source, container_root / source.name)
    atomic_write_json(container_root / "camera_registry.json", [_camera_to_dict(camera) for camera in cameras])
    atomic_write_json(container_root / "review_policy.json", configuration.policy)
    atomic_write_json(container_root / "pipeline_configuration.json", configuration.pipeline)
    _copy_verified(evaluation_path, container_root / "policy_evaluation.json")

    mesh_manifests = sorted(configuration.paths.cache_root.glob("mesh_*/manifest.json"))
    matching_mesh = None
    for path in mesh_manifests:
        candidate = json.loads(path.read_text(encoding="utf-8"))
        if candidate.get("mesh_path_provenance") == configuration.paths.mesh_obj.name:
            matching_mesh = candidate
            break
    if matching_mesh is None:
        raise VisibleDatasetError("mesh cache manifest is unavailable")
    class_catalog = yaml.safe_load(
        (repository_root() / "configs" / "classes.yaml").read_text(encoding="utf-8")
    )
    container_manifest = {
        "schema_version": "approach3_full_surface_projection_container_v1",
        "project_id": input_manifest["project_id"],
        "input_identity": input_manifest["input_identity"],
        "provisional_development_snapshot": input_manifest["provisional_development_snapshot"],
        "class_ids": [0],
        "label_enlargement_factor": 1.0,
        "mesh": matching_mesh,
        "camera_csv_sha256": sha256_file(configuration.paths.camera_csv),
        "surface_evidence_units": surface_units,
        "surface_evidence_stage": surface_stage,
        "surface_evidence_representation": (
            "implicit_source_projection_v2"
            if surface_stage == "implicit_surface_evidence"
            else "triangle_local_fragments_v1"
        ),
        "candidate_store_units": candidate_units,
        "profile_units": profile_units,
        "policy_sha256": evaluation["policy_sha256"],
        "reconstruction_contract": {
            "surface_paint": (
                "project target mesh points into continuous source polygons using accepted face associations"
                if surface_stage == "implicit_surface_evidence"
                else "read triangle-local fragments from surface_evidence checkpoints"
            ),
            "camera_projection": "use camera_registry.json with the matching mesh hash",
            "visibility_policy": "reevaluate stored candidate masks and metrics using review_policy.json",
            "review": "policy_evaluation.json retains all evaluated and rejected candidates",
        },
    }
    atomic_write_json(metadata_root / "surface_projection_container.json", container_manifest)

    review = {
        "schema_version": "approach3_full_visible_projection_review_v1",
        "project_id": input_manifest["project_id"],
        "class_ids": [0],
        "class_catalog": class_catalog["classes"],
        "label_enlargement_factor": 1.0,
        "input_identity": input_manifest["input_identity"],
        "policy_sha256": evaluation["policy_sha256"],
        "provisional_development_snapshot": input_manifest["provisional_development_snapshot"],
        "visibility_rule": {
            "sources": "human_authored_source_annotation",
            "targets": "camera eligible and component accepted by geometry and appearance policy",
            "ambiguous_or_rejected_targets_written": False,
        },
        "images": image_records,
        "observations": review_observations,
        "excluded_target_images": excluded_target_images,
        "unresolved_queue": "unresolved_queue/queue.json",
        "container_manifest": "surface_projection_container.json",
        "policy_evaluation": "container/policy_evaluation.json",
        "review_state": {"status": "unreviewed", "revision": 1, "edits": []},
    }
    review_path = metadata_root / "approach3_full_visible_projection_review.json"
    atomic_write_json(review_path, review)
    dataset_manifest = {
        "schema_version": "approach3_full_visible_dataset_v1",
        "project_id": input_manifest["project_id"],
        "purpose": "unreviewed visible-only class-0 projection dataset",
        "source_image_count": sum(
            item["role"].startswith("source") for item in image_records
        ),
        "safe_target_image_count": sum(item["role"] == "safe_target" for item in image_records),
        "image_count": len(image_records),
        "label_row_count": sum(item["label_row_count"] for item in image_records),
        "excluded_target_image_count": len(excluded_target_images),
        "excluded_target_images": excluded_target_images,
        "unresolved_camera_count": len(unresolved_queue),
        "unresolved_queue": "metadata/unresolved_queue/queue.json",
        "images": image_records,
        "review_json": review_path.relative_to(output_root).as_posix(),
        "surface_container": "metadata/surface_projection_container.json",
        "policy_sha256": evaluation["policy_sha256"],
    }
    atomic_write_json(
        unresolved_root / "queue.json",
        {
            "schema_version": "approach3_secondary_processing_queue_v1",
            "project_id": input_manifest["project_id"],
            "policy_sha256": evaluation["policy_sha256"],
            "camera_count": len(unresolved_queue),
            "cameras": unresolved_queue,
        },
    )
    atomic_write_json(metadata_root / "dataset_manifest.json", dataset_manifest)
    if include_visuals:
        _write_visual_index(metadata_root, image_records)
    progress.update(
        stage="visible_dataset_export",
        completed=len(export_camera_ids),
        total=len(export_camera_ids),
        current_id="complete",
        status="complete",
    )
    return output_root
