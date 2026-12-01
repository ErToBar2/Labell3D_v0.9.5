from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from PIL import Image

from .config import is_within, load_configuration, repository_root
from .dataset_constructor import (
    CameraComposition,
    ComposedInstance,
    ConstructorConfiguration,
    ConstructorPaths,
    DatasetConstructorError,
    PreparedMaskComponent,
    UniversalDatasetConstructor,
    VariantPolicy,
    _atomic_rgb_png,
    _bridge_output_id,
    _link_generated,
    _mask_fidelity,
    _payload,
    _physical_rle,
    _prepared_tile_fragment,
    _prepared_tile_fragment_is_learnable,
    _rle_pixels,
    _rasterize_rows,
    _rows_for_instances,
    _union_masks,
    _valid_polygon,
)
from .hashing import (
    atomic_write_json,
    canonical_json_sha256,
    sha256_bytes,
    sha256_file,
)
from .human_plus_4_nr import Bridge, _atomic_png, _atomic_text, _write_csv
from .semantic_experiment import HumanPolygon


CONFIG_SCHEMA = "annotation_reprojection_validation_dataset_config_v1"
MANIFEST_SCHEMA = "annotation_reprojection_validation_dataset_manifest_v1"
POLICY_NAME = "BR04-VALID-BEST4"


class ValidationDatasetError(RuntimeError):
    pass


@dataclass(frozen=True)
class ValidationConfiguration:
    settings: dict[str, Any]
    settings_sha256: str
    config_file: Path
    bridge: Bridge
    loaded: Any
    site_root: Path
    output_root: Path
    constructor: ConstructorConfiguration
    policy: VariantPolicy


@dataclass(frozen=True)
class TileDraft:
    tile_id: str
    camera_id: str
    x: int
    y: int
    image_path: Path
    semantic: np.ndarray | None
    rows: tuple[str, ...]
    foreground_pixels: int
    ignore_pixels: int
    physical_pixels: int
    component_decisions: tuple[dict[str, Any], ...]
    vectorization: tuple[dict[str, Any], ...]


def _yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValidationDatasetError(f"cannot read configuration {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValidationDatasetError(f"configuration root must be an object: {path}")
    return value


def _path_under_root(root: Path, raw: Any) -> Path:
    path = (root / str(raw)).resolve(strict=True)
    if not is_within(path, root):
        raise ValidationDatasetError(f"tracked path escapes repository: {raw}")
    return path


def load_validation_configuration(path: Path | None = None) -> ValidationConfiguration:
    root = repository_root()
    config_file = (path or root / "configs" / "br04_validation_dataset.yaml").resolve(
        strict=True
    )
    settings = _yaml(config_file)
    if settings.get("schema_version") != CONFIG_SCHEMA:
        raise ValidationDatasetError("unsupported validation-dataset configuration schema")
    if int(settings.get("class_id", -1)) != 0:
        raise ValidationDatasetError("Br-04 validation export is restricted to class 0")
    if float(settings.get("label_enlargement_factor", 0.0)) != 1.0:
        raise ValidationDatasetError("Br-04 validation export requires unchanged 1.0 labels")
    raw_bridge = settings.get("bridge")
    if not isinstance(raw_bridge, dict):
        raise ValidationDatasetError("bridge configuration is missing")
    paths_file = _path_under_root(root, raw_bridge.get("paths_config"))
    pipeline_file = _path_under_root(root, raw_bridge.get("pipeline_config"))
    bridge = Bridge(
        bridge_id=str(raw_bridge["bridge_id"]),
        site_folder=str(raw_bridge["site_folder"]),
        paths_config=paths_file,
        pipeline_config=pipeline_file,
        spatial_run=str(raw_bridge["spatial_run"]),
    )
    loaded = load_configuration(
        paths_file=paths_file,
        pipeline_file=pipeline_file,
        policy_file=root / "configs" / "review_policy.yaml",
    )
    site_root = loaded.paths.mapping_gt_root.parent.resolve(strict=True)
    output_name = str(settings.get("output_folder", ""))
    if not output_name or Path(output_name).is_absolute() or len(Path(output_name).parts) != 1:
        raise ValidationDatasetError("output_folder must be one relative directory name")
    output_root = (site_root / output_name).resolve(strict=False)
    if output_root.parent != site_root:
        raise ValidationDatasetError("validation output escapes the Br-04 project directory")
    protected = (
        loaded.paths.mapping_gt_root,
        loaded.paths.camera_csv.parent,
        loaded.paths.mesh_obj.parent,
        loaded.paths.output_root,
    )
    for item in protected:
        resolved = item.resolve(strict=True)
        if is_within(output_root, resolved) or is_within(resolved, output_root):
            raise ValidationDatasetError(
                f"validation output overlaps a protected input/checkpoint root: {resolved}"
            )
    visibility = settings.get("visibility", {})
    if visibility.get("failed_physical_pixels") != "ignore_255":
        raise ValidationDatasetError("filtered physical pixels must be encoded as ignore 255")
    if visibility.get("spatial_restrictions") != "safe_automatic":
        raise ValidationDatasetError("validation must use enforced safe spatial restrictions")
    tiling = settings.get("tiling", {})
    for key in (
        "width",
        "height",
        "stride_px",
        "minimum_fragment_pixels",
        "minimum_occupied_p3_cells",
    ):
        if int(tiling.get(key, 0)) <= 0:
            raise ValidationDatasetError(f"invalid tiling setting: {key}")
    policy = VariantPolicy(
        name=POLICY_NAME,
        output_folder=output_name,
        source_selection="competitive",
        source_quality="visibility_filtered",
        target_nominations=int(settings["selection"]["maximum_observations_per_region"]),
        selection_group="br04_validation_best4",
        projection_composition="visibility_filtered",
        failed_pixels="ignore_255",
        spatial_restrictions="safe_automatic",
        tile_fragment_policy="ignore_255",
    )
    constructor_settings = {
        "tiling": tiling,
        "vectorization": settings["vectorization"],
        "source_score": settings["source_score"],
        "selection": {"view_diversity": settings["selection"].get("view_diversity", "none")},
        "execution": settings["execution"],
    }
    constructor = ConstructorConfiguration(
        paths=ConstructorPaths(
            human_raw_root=loaded.paths.mapping_gt_root,
            projection_processing_root=site_root.parent,
            output_parent=site_root,
            shared_tile_cache=output_root / ".tile_cache",
        ),
        settings=constructor_settings,
        bridges=(bridge,),
        variants={POLICY_NAME: policy},
        settings_sha256=canonical_json_sha256(settings),
        config_file=config_file,
        paths_file=paths_file,
    )
    return ValidationConfiguration(
        settings=settings,
        settings_sha256=canonical_json_sha256(settings),
        config_file=config_file,
        bridge=bridge,
        loaded=loaded,
        site_root=site_root,
        output_root=output_root,
        constructor=constructor,
        policy=policy,
    )


def _inventory(
    configuration: ValidationConfiguration,
    context: dict[str, Any],
) -> tuple[tuple[HumanPolygon, ...], dict[str, str]]:
    polygons: list[HumanPolygon] = []
    region_by_observation: dict[str, str] = {}
    for item in context["labels"]:
        if int(item.get("class_id", -1)) != 0:
            continue
        region_id = str(item["region_id"])
        observation_id = f"{region_id}::source"
        source_path = configuration.loaded.paths.mapping_gt_root / str(
            item["source_relative_path"]
        )
        if not source_path.is_file():
            raise ValidationDatasetError(f"source label file is missing: {source_path}")
        raw_lines = source_path.read_bytes().splitlines(keepends=True)
        line_number = int(item["source_line_number"])
        if line_number <= 0 or line_number > len(raw_lines):
            raise ValidationDatasetError(
                f"source line number is unavailable: {source_path}:{line_number}"
            )
        if sha256_bytes(raw_lines[line_number - 1]) != str(item["source_line_sha256"]):
            raise ValidationDatasetError(
                f"source label line changed after projection: {source_path}:{line_number}"
            )
        polygon = HumanPolygon(
            observation_id=observation_id,
            bridge_id=configuration.bridge.bridge_id,
            camera_id=str(item["source_camera_id"]),
            class_id=0,
            source_path=source_path,
            source_line_number=line_number,
            source_line_sha256=str(item["source_line_sha256"]),
            normalized_vertices=tuple(
                (float(x), float(y)) for x, y in item["normalized_vertices"]
            ),
            pixel_vertices=tuple((float(x), float(y)) for x, y in item["pixel_vertices"]),
            image_width=int(item["image_width"]),
            image_height=int(item["image_height"]),
            geometry_status="valid",
        )
        if not _valid_polygon(polygon.normalized_vertices):
            raise ValidationDatasetError(f"invalid effective source polygon: {region_id}")
        polygons.append(polygon)
        region_by_observation[observation_id] = region_id
    polygons.sort(key=lambda item: (item.camera_id, item.source_line_number, item.observation_id))
    expected = int(configuration.settings["bridge"]["expected_source_polygons"])
    if len(polygons) != expected:
        raise ValidationDatasetError(
            f"class-0 inventory changed: expected {expected}, found {len(polygons)}"
        )
    return tuple(polygons), region_by_observation


def _camera_is_complete(context: dict[str, Any], camera_id: str) -> bool:
    path = context["candidate_paths"].get(camera_id)
    if path is None:
        return False
    record = _payload(path)
    return not bool(record.get("unresolved_meaningful_components"))


def _incomplete_observation_record(context, region_id, item):
    """Record a camera veto separately from the observation's quality verdict."""
    camera_id = str(item["camera_id"])
    path = context["candidate_paths"].get(camera_id)
    unresolved = [] if path is None else _payload(path).get("unresolved_meaningful_components", [])
    return {
        "region_id": region_id,
        "camera_id": camera_id,
        "observation_kind": item.get("observation_kind"),
        "observation_passed_ranking": True,
        "exclusion_stage": "camera_completeness",
        "reason_codes": ["missing_candidate_checkpoint"] if path is None else sorted({
            str(code) for record in unresolved for code in record.get("reason_codes", [])
        }),
        "blocking_region_ids": sorted({
            str(record["region_id"]) for record in unresolved if record.get("region_id")
        }),
        "manual_source_preserved_in_raw_inventory": item.get("observation_kind") == "source",
    }


def _best_observations(
    constructor: UniversalDatasetConstructor,
    configuration: ValidationConfiguration,
    context: dict[str, Any],
) -> dict[str, Any]:
    target = constructor._target_rankings(configuration.bridge)
    source = constructor._source_rankings(configuration.bridge)
    aliases: dict[str, str] = context["aliases"]
    region_ids = {
        aliases.get(str(item["region_id"]), str(item["region_id"]))
        for item in context["labels"]
    }
    selected: dict[str, list[dict[str, Any]]] = {}
    fallback: dict[str, dict[str, Any]] = {}
    incomplete_observations: list[dict[str, Any]] = []
    cap = int(configuration.settings["selection"]["maximum_observations_per_region"])
    labels_by_canonical: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for label in context["labels"]:
        canonical = aliases.get(str(label["region_id"]), str(label["region_id"]))
        labels_by_canonical[canonical].append(label)
    for region_id in sorted(region_ids):
        candidates = [*target.get(region_id, []), *source.get(region_id, [])]
        per_camera: dict[str, dict[str, Any]] = {}
        for item in candidates:
            camera_id = str(item["camera_id"])
            if not _camera_is_complete(context, camera_id):
                incomplete_observations.append(_incomplete_observation_record(context, region_id, item))
                continue
            previous = per_camera.get(camera_id)
            ordering = (
                int(bool(item.get("all_meaningful_components_accepted"))),
                float(item.get("accepted_physical_fraction", 0.0)),
                float(item.get("score", 0.0)),
                int(item.get("observation_kind") == "source"),
            )
            if previous is None:
                per_camera[camera_id] = item
            else:
                prior_ordering = (
                    int(bool(previous.get("all_meaningful_components_accepted"))),
                    float(previous.get("accepted_physical_fraction", 0.0)),
                    float(previous.get("score", 0.0)),
                    int(previous.get("observation_kind") == "source"),
                )
                if ordering > prior_ordering:
                    per_camera[camera_id] = item
        ordered = sorted(
            per_camera.values(),
            key=lambda item: (
                -int(bool(item.get("all_meaningful_components_accepted"))),
                -float(item.get("accepted_physical_fraction", 0.0)),
                -float(item.get("score", 0.0)),
                str(item["camera_id"]),
            ),
        )
        selected[region_id] = ordered[:cap]
        if not selected[region_id] and bool(
            configuration.settings["selection"].get("include_ignored_source_fallback", True)
        ):
            for label in sorted(
                labels_by_canonical.get(region_id, []),
                key=lambda item: (str(item["source_camera_id"]), int(item["source_line_number"])),
            ):
                camera_id = str(label["source_camera_id"])
                if _camera_is_complete(context, camera_id):
                    fallback[region_id] = {
                        "camera_id": camera_id,
                        "observation_kind": "ignored_source_fallback",
                        "score": None,
                        "reason_codes": ["no_hq_observation_source_retained_as_ignore_255"],
                    }
                    break
    still_missing = {region for region in region_ids if not selected[region] and region not in fallback}
    rejected_rankings: dict[str, list[tuple[float, int, str, list[str]]]] = defaultdict(list)
    if still_missing:
        for camera_id, path in sorted(context["candidate_paths"].items()):
            record = _payload(path)
            if record.get("unresolved_meaningful_components"):
                continue
            for candidate in record.get("candidates", []):
                source_region = str(candidate.get("region_id", ""))
                canonical = aliases.get(source_region, source_region)
                if canonical not in still_missing:
                    continue
                components = [
                    component
                    for component in candidate.get("components", [])
                    if _physical_rle(component) is not None
                ]
                if not components:
                    continue
                rejected_rankings[canonical].append(
                    (
                        max(float(item.get("decision", {}).get("score", 0.0)) for item in components),
                        sum(_rle_pixels(_physical_rle(item)) for item in components),
                        camera_id,
                        sorted(
                            {
                                code
                                for item in components
                                for code in map(
                                    str, item.get("decision", {}).get("reason_codes", [])
                                )
                            }
                        ),
                    )
                )
        for region_id, values in rejected_rankings.items():
            score, pixels, camera_id, reason_codes = max(
                values, key=lambda item: (item[0], item[1], item[2])
            )
            fallback[region_id] = {
                "camera_id": camera_id,
                "observation_kind": "ignored_projection_fallback",
                "score": score,
                "physical_pixels": pixels,
                "reason_codes": sorted(
                    set(reason_codes) | {"no_hq_observation_retained_as_ignore_255"}
                ),
            }
    return {
        "schema_version": "annotation_reprojection_validation_selections_v1",
        "maximum_observations_per_region": cap,
        "interpretation": "best observation plus up to three additional; source competes",
        "regions": selected,
        "ignored_observation_fallbacks": fallback,
        "excluded_incomplete_observations": incomplete_observations,
        "selected_camera_ids": sorted(
            {
                str(item["camera_id"])
                for values in selected.values()
                for item in values
            }
            | {str(item["camera_id"]) for item in fallback.values()}
        ),
    }


def _tile_draft(
    composition: CameraComposition,
    *,
    camera_id: str,
    image_path: Path,
    x: int,
    y: int,
    settings: dict[str, Any],
) -> TileDraft:
    width, height = int(settings["width"]), int(settings["height"])
    tile_ignore = composition.ignore[y : y + height, x : x + width].copy()
    tile_physical = composition.physical[y : y + height, x : x + width].copy()
    accepted: list[ComposedInstance] = []
    decisions: list[dict[str, Any]] = []
    for instance in composition.instances:
        components: Iterable[PreparedMaskComponent] = instance.prepared_components or ()
        for component_index, component in enumerate(components, 1):
            fragment = _prepared_tile_fragment(
                component, x=x, y=y, width=width, height=height
            )
            if fragment is None:
                continue
            fragment_values, global_x, global_y = fragment
            learnable, pixels = _prepared_tile_fragment_is_learnable(
                component,
                x=x,
                y=y,
                width=width,
                height=height,
                settings=settings,
            )
            local = np.zeros((height, width), dtype=np.bool_)
            target_x = global_x - x
            target_y = global_y - y
            local[
                target_y : target_y + fragment_values.shape[0],
                target_x : target_x + fragment_values.shape[1],
            ] = fragment_values
            if learnable:
                accepted.append(
                    ComposedInstance(
                        instance_id=f"{instance.instance_id}__c{component_index}",
                        region_id=instance.region_id,
                        source_region_id=instance.source_region_id,
                        mask=local,
                        source_kind=instance.source_kind,
                        score=instance.score,
                        reason_codes=instance.reason_codes,
                    )
                )
            else:
                tile_ignore |= local
            decisions.append(
                {
                    "instance_id": instance.instance_id,
                    "component_index": component_index,
                    "pixels": int(pixels),
                    "p3_learnable": bool(learnable),
                    "tile_verdict": "foreground" if learnable else "ignore_255",
                }
            )
    rows, valid_instances, failed, vectors, failures = _rows_for_instances(
        accepted,
        image_shape=(height, width),
        stride=int(settings["stride_px"]),
        preserve_human_polygon=False,
    )
    foreground = _union_masks((item.mask for item in valid_instances), (height, width))
    tile_ignore |= failed
    tile_ignore &= ~foreground
    semantic = np.zeros((height, width), dtype=np.uint8)
    semantic[tile_ignore] = 255
    semantic[foreground] = 1
    if foreground.any():
        rendered = _rasterize_rows(rows, (height, width))
        fidelity = _mask_fidelity(foreground, rendered)
        if not rows or min(fidelity) < 0.95:
            raise ValidationDatasetError(
                f"positive tile vector fidelity failed: {camera_id}/{x}/{y}/{fidelity}"
            )
    tile_id = f"Br-04__{camera_id}__x{x:04d}_y{y:04d}"
    return TileDraft(
        tile_id=tile_id,
        camera_id=camera_id,
        x=x,
        y=y,
        image_path=image_path,
        semantic=semantic if foreground.any() else None,
        rows=tuple(rows),
        foreground_pixels=int(np.count_nonzero(semantic == 1)),
        ignore_pixels=int(np.count_nonzero(semantic == 255)),
        physical_pixels=int(np.count_nonzero(tile_physical)),
        component_decisions=tuple(decisions),
        vectorization=tuple([*vectors, *failures]),
    )


def _write_tile(
    output_root: Path,
    draft: TileDraft,
    *,
    semantic: np.ndarray,
) -> dict[str, Any]:
    with Image.open(draft.image_path) as opened:
        image = np.asarray(opened.convert("RGB"))
    height, width = semantic.shape
    tile = image[draft.y : draft.y + height, draft.x : draft.x + width]
    if tile.shape[:2] != (height, width):
        raise ValidationDatasetError(f"fixed tile escapes image: {draft.tile_id}")
    image_target = output_root / "images" / "valid" / f"{draft.tile_id}.png"
    mask_target = output_root / "masks" / "valid" / f"{draft.tile_id}.png"
    label_target = output_root / "labels" / "valid" / f"{draft.tile_id}.txt"
    _atomic_rgb_png(image_target, tile)
    _atomic_png(mask_target, semantic)
    _atomic_text(label_target, "".join(f"{row}\n" for row in draft.rows))
    return {
        "tile_id": draft.tile_id,
        "camera_id": draft.camera_id,
        "x": draft.x,
        "y": draft.y,
        "foreground_pixels": int(np.count_nonzero(semantic == 1)),
        "ignore_pixels": int(np.count_nonzero(semantic == 255)),
        "physical_pixels": draft.physical_pixels,
        "kind": "positive" if np.any(semantic == 1) else "negative",
        "component_decisions": list(draft.component_decisions),
        "vectorization": list(draft.vectorization),
        "image": image_target.relative_to(output_root).as_posix(),
        "mask": mask_target.relative_to(output_root).as_posix(),
        "labels": label_target.relative_to(output_root).as_posix(),
    }


class Br04ValidationExporter:
    def __init__(self, configuration: ValidationConfiguration):
        self.configuration = configuration
        self.constructor = UniversalDatasetConstructor(configuration.constructor)
        self.context = self.constructor._context(configuration.bridge)
        self.polygons, self.region_by_observation = _inventory(configuration, self.context)
        self.constructor._inventory[configuration.bridge.bridge_id] = self.polygons
        self.human_by_camera: dict[str, list[HumanPolygon]] = defaultdict(list)
        for polygon in self.polygons:
            self.human_by_camera[polygon.camera_id].append(polygon)

    def selections(self) -> dict[str, Any]:
        return _best_observations(
            self.constructor, self.configuration, self.context
        )

    def identity(self, selections: dict[str, Any]) -> dict[str, Any]:
        value = {
            "schema_version": "annotation_reprojection_validation_dataset_identity_v1",
            "dataset_id": self.configuration.settings["dataset_id"],
            "settings_sha256": self.configuration.settings_sha256,
            "checkpoint_hashes": self.context["checkpoint_hashes"],
            "source_line_hashes": sorted(item.source_line_sha256 for item in self.polygons),
            "selection_sha256": canonical_json_sha256(selections),
        }
        value["run_identity"] = canonical_json_sha256(value)
        return value

    def plan(self) -> dict[str, Any]:
        selections = self.selections()
        regions = selections["regions"]
        return {
            "schema_version": "annotation_reprojection_validation_dataset_plan_v1",
            "output_root": str(self.configuration.output_root),
            "class0_source_regions": len(regions),
            "regions_with_hq_observation": sum(bool(value) for value in regions.values()),
            "regions_with_four_observations": sum(len(value) == 4 for value in regions.values()),
            "ignored_observation_fallbacks": len(
                selections["ignored_observation_fallbacks"]
            ),
            "regions_without_visible_or_ignore_fallback": sum(
                not values and region not in selections["ignored_observation_fallbacks"]
                for region, values in regions.items()
            ),
            "quality_ranked_sources_blocked_by_camera_completeness": sum(
                item.get("observation_kind") == "source"
                for item in selections["excluded_incomplete_observations"]
            ),
            "selected_full_frame_cameras": len(selections["selected_camera_ids"]),
            "selection_contract": selections["interpretation"],
            "semantic_values": {"background": 0, "foreground": 1, "ignore": 255},
        }

    def export(self) -> Path:
        output_root = self.configuration.output_root
        output_root.mkdir(parents=True, exist_ok=True)
        selections = self.selections()
        identity = self.identity(selections)
        identity_path = output_root / "manifests" / "dataset_identity.json"
        if identity_path.is_file():
            existing = json.loads(identity_path.read_text(encoding="utf-8"))
            if existing != identity:
                raise ValidationDatasetError(
                    f"validation identity changed; use a new output folder: {output_root}"
                )
        else:
            atomic_write_json(identity_path, identity)
        atomic_write_json(output_root / "manifests" / "camera_selections.json", selections)
        atomic_write_json(
            output_root / "manifests" / "excluded_incomplete_observations.json",
            selections["excluded_incomplete_observations"],
        )
        started = time.monotonic()
        full_rows: list[dict[str, Any]] = []
        positive_drafts: list[TileDraft] = []
        negative_drafts: list[TileDraft] = []
        excluded: list[dict[str, Any]] = []
        camera_ids = list(selections["selected_camera_ids"])
        nominated_camera_ids = {
            str(item["camera_id"])
            for values in selections["regions"].values()
            for item in values
        }
        tiling = self.configuration.settings["tiling"]
        for index, camera_id in enumerate(camera_ids, 1):
            composition = self.constructor._compose_camera(
                bridge=self.configuration.bridge,
                policy=self.configuration.policy,
                camera_id=camera_id,
                human=self.human_by_camera.get(camera_id, []),
                region_by_observation=self.region_by_observation,
            )
            if not composition.training_eligible:
                excluded.append(
                    {
                        "camera_id": camera_id,
                        "reason_codes": composition.eligibility_reasons,
                    }
                )
                print(
                    f"[full-frame] {index}/{len(camera_ids)} {camera_id} excluded "
                    f"({','.join(composition.eligibility_reasons)})",
                    flush=True,
                )
                continue
            semantic = np.zeros(composition.foreground.shape, dtype=np.uint8)
            semantic[composition.ignore] = 255
            semantic[composition.foreground] = 1
            full_root = output_root / "FullFrame"
            image_target = full_root / "images" / f"{camera_id}{composition.image_path.suffix.lower()}"
            mask_target = full_root / "masks" / f"{camera_id}.png"
            label_target = full_root / "labels" / f"{camera_id}.txt"
            metadata_target = full_root / "metadata" / f"{camera_id}.json"
            _link_generated(composition.image_path, image_target)
            _atomic_png(mask_target, semantic)
            _atomic_text(label_target, "".join(f"{row}\n" for row in composition.label_rows or []))
            record = {
                "schema_version": "annotation_reprojection_validation_full_frame_v1",
                "camera_id": camera_id,
                "source_image_sha256": sha256_file(composition.image_path),
                "image": image_target.relative_to(output_root).as_posix(),
                "mask": mask_target.relative_to(output_root).as_posix(),
                "labels": label_target.relative_to(output_root).as_posix(),
                "foreground_pixels": int(np.count_nonzero(semantic == 1)),
                "ignore_pixels": int(np.count_nonzero(semantic == 255)),
                "physical_pixels": int(composition.physical.sum()),
                "observations": composition.observations,
                "format_failures": composition.format_failures,
                "vectorization": composition.vectorization,
            }
            atomic_write_json(metadata_target, record)
            full_rows.append(record)
            for y in map(int, tiling["y_origins"]):
                for x in map(int, tiling["x_origins"]):
                    draft = _tile_draft(
                        composition,
                        camera_id=camera_id,
                        image_path=composition.image_path,
                        x=x,
                        y=y,
                        settings=tiling,
                    )
                    if draft.foreground_pixels:
                        positive_drafts.append(draft)
                    elif draft.ignore_pixels == 0 and draft.physical_pixels == 0:
                        negative_drafts.append(draft)
            elapsed = max(0.001, time.monotonic() - started)
            eta = elapsed / index * (len(camera_ids) - index)
            print(
                f"[full-frame] {index}/{len(camera_ids)} {camera_id} "
                f"fg={record['foreground_pixels']} ignore={record['ignore_pixels']} "
                f"ETA={eta/60.0:.1f}m",
                flush=True,
            )
        tile_rows: list[dict[str, Any]] = []
        for index, draft in enumerate(positive_drafts, 1):
            assert draft.semantic is not None
            tile_rows.append(_write_tile(output_root, draft, semantic=draft.semantic))
            if index % 25 == 0 or index == len(positive_drafts):
                print(f"[positive-tiles] {index}/{len(positive_drafts)}", flush=True)
        namespace = str(tiling["negative_hash_namespace"])
        negative_drafts.sort(
            key=lambda item: canonical_json_sha256(
                {"namespace": namespace, "tile_id": item.tile_id}
            )
        )
        negative_count = min(len(negative_drafts), len(positive_drafts))
        empty_mask = np.zeros(
            (int(tiling["height"]), int(tiling["width"])), dtype=np.uint8
        )
        for index, draft in enumerate(negative_drafts[:negative_count], 1):
            tile_rows.append(_write_tile(output_root, draft, semantic=empty_mask))
            if index % 25 == 0 or index == negative_count:
                print(f"[negative-tiles] {index}/{negative_count}", flush=True)
        tile_rows.sort(key=lambda item: item["tile_id"])
        full_rows.sort(key=lambda item: item["camera_id"])
        _write_csv(output_root / "manifests" / "full_frame_images.csv", full_rows)
        _write_csv(output_root / "manifests" / "valid_tiles.csv", tile_rows)
        atomic_write_json(output_root / "manifests" / "excluded_cameras.json", {
            "schema_version": "annotation_reprojection_validation_excluded_cameras_v1",
            "cameras": excluded,
        })
        valid_images = [f"./{item['image']}" for item in tile_rows]
        _atomic_text(output_root / "train.txt", "")
        _atomic_text(output_root / "valid.txt", "".join(f"{item}\n" for item in valid_images))
        _atomic_text(output_root / "test.txt", "")
        _atomic_text(
            output_root / "data.yaml",
            "path: .\ntrain: train.txt\nval: valid.txt\ntest: test.txt\n"
            "masks_dir: masks\n\nnames:\n  0: RebarSpallation\n",
        )
        current_hashes = self.constructor._context(self.configuration.bridge)["checkpoint_hashes"]
        if current_hashes != identity["checkpoint_hashes"]:
            raise ValidationDatasetError("protected analytical checkpoints changed during export")
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "dataset_id": self.configuration.settings["dataset_id"],
            "run_identity": identity["run_identity"],
            "class_ids": [0],
            "label_enlargement_factor": 1.0,
            "selection": {
                "maximum_observations_per_region": 4,
                "source_competes_with_projections": True,
                "interpretation": selections["interpretation"],
            },
            "visibility": {
                "accepted_visible_pixels": 1,
                "filtered_or_spatially_removed_physical_pixels": 255,
                "background": 0,
                "complete_camera_required": True,
                "spatial_restrictions": "safe_automatic_enforced_only",
            },
            "tiling": {
                "strategy": "fixed_exhaustive_grid_before_balancing",
                "width": int(tiling["width"]),
                "height": int(tiling["height"]),
                "x_origins": list(map(int, tiling["x_origins"])),
                "y_origins": list(map(int, tiling["y_origins"])),
                "positive_tiles": len(positive_drafts),
                "negative_tiles": negative_count,
                "negative_selection": "sha256_deterministic_equal_sample",
            },
            "counts": {
                "class0_source_regions": len(selections["regions"]),
                "regions_with_hq_observation": sum(
                    bool(value) for value in selections["regions"].values()
                ),
                "ignored_observation_fallbacks": len(
                    selections["ignored_observation_fallbacks"]
                ),
                "selected_full_frame_cameras": len(camera_ids),
                "exported_full_frame_cameras": len(full_rows),
                "excluded_incomplete_cameras": len(excluded),
                "valid_tiles": len(tile_rows),
                "positive_valid_tiles": len(positive_drafts),
                "negative_valid_tiles": negative_count,
            },
            "full_frame_root": "FullFrame",
            "split": "valid",
        }
        manifest_path = output_root / "manifests" / "dataset_manifest.json"
        atomic_write_json(manifest_path, manifest)
        self.validate()
        return manifest_path

    def validate(self) -> dict[str, Any]:
        root = self.configuration.output_root
        manifest_path = root / "manifests" / "dataset_manifest.json"
        if not manifest_path.is_file():
            raise ValidationDatasetError(f"validation dataset is incomplete: {root}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != MANIFEST_SCHEMA:
            raise ValidationDatasetError("unsupported validation dataset manifest")
        valid_sets = {
            kind: {path.stem for path in (root / kind / "valid").glob("*") if path.is_file()}
            for kind in ("images", "masks", "labels")
        }
        if len({frozenset(value) for value in valid_sets.values()}) != 1:
            raise ValidationDatasetError("valid images, masks and labels are not one-to-one")
        positive = negative = 0
        minimum = float(self.configuration.settings["vectorization"]["minimum_union_fidelity"])
        expected_shape = (
            int(self.configuration.settings["tiling"]["height"]),
            int(self.configuration.settings["tiling"]["width"]),
        )
        for stem in sorted(valid_sets["masks"]):
            mask = np.asarray(Image.open(root / "masks" / "valid" / f"{stem}.png"))
            if mask.dtype != np.uint8 or mask.shape != expected_shape:
                raise ValidationDatasetError(f"invalid validation mask: {stem}")
            if not set(map(int, np.unique(mask))).issubset({0, 1, 255}):
                raise ValidationDatasetError(f"invalid semantic values: {stem}")
            rows = [
                value
                for value in (root / "labels" / "valid" / f"{stem}.txt")
                .read_text(encoding="utf-8")
                .splitlines()
                if value.strip()
            ]
            has_foreground = bool(np.any(mask == 1))
            if has_foreground:
                positive += 1
                if not rows:
                    raise ValidationDatasetError(f"positive mask has no label polygons: {stem}")
            else:
                negative += 1
                if rows or np.any(mask == 255):
                    raise ValidationDatasetError(f"negative tile is not pure background: {stem}")
            for row in rows:
                fields = row.split()
                if fields[0] != "0" or len(fields) < 7 or len(fields) % 2 == 0:
                    raise ValidationDatasetError(f"invalid class-0 YOLO row: {stem}")
                vertices = np.asarray(list(map(float, fields[1:])), dtype=np.float64).reshape(-1, 2)
                if not _valid_polygon(vertices):
                    raise ValidationDatasetError(f"zero-area or invalid YOLO polygon: {stem}")
            if has_foreground:
                fidelity = _mask_fidelity(mask == 1, _rasterize_rows(rows, mask.shape))
                if min(fidelity) < minimum:
                    raise ValidationDatasetError(f"label/mask fidelity failed: {stem}/{fidelity}")
        full_sets = {
            kind: {path.stem for path in (root / "FullFrame" / kind).glob("*") if path.is_file()}
            for kind in ("images", "masks", "labels", "metadata")
        }
        if len({frozenset(value) for value in full_sets.values()}) != 1:
            raise ValidationDatasetError("full-frame artifacts are not one-to-one")
        for stem in sorted(full_sets["masks"]):
            mask = np.asarray(Image.open(root / "FullFrame" / "masks" / f"{stem}.png"))
            if mask.dtype != np.uint8 or not set(map(int, np.unique(mask))).issubset({0, 1, 255}):
                raise ValidationDatasetError(f"invalid full-frame mask: {stem}")
            label_path = root / "FullFrame" / "labels" / f"{stem}.txt"
            for row in label_path.read_text(encoding="utf-8").splitlines():
                if not row.strip():
                    continue
                fields = row.split()
                if fields[0] != "0" or len(fields) < 7 or len(fields) % 2 == 0:
                    raise ValidationDatasetError(f"invalid full-frame row: {stem}")
                vertices = np.asarray(list(map(float, fields[1:])), dtype=np.float64).reshape(-1, 2)
                if not _valid_polygon(vertices):
                    raise ValidationDatasetError(f"invalid full-frame polygon: {stem}")
        listed = {
            Path(value.removeprefix("./")).stem
            for value in (root / "valid.txt").read_text(encoding="utf-8").splitlines()
            if value.strip()
        }
        if listed != valid_sets["images"]:
            raise ValidationDatasetError("valid.txt differs from exported validation images")
        report = {
            "schema_version": "annotation_reprojection_validation_dataset_validation_v1",
            "valid": True,
            "full_frame_images": len(full_sets["images"]),
            "valid_tiles": len(valid_sets["images"]),
            "positive_tiles": positive,
            "negative_tiles": negative,
            "class_ids": [0],
            "semantic_values": [0, 1, 255],
            "invalid_polygon_rows": 0,
            "manifest_sha256": sha256_file(manifest_path),
        }
        atomic_write_json(root / "manifests" / "validation.json", report)
        return report

    def status(self) -> dict[str, Any]:
        manifest = self.configuration.output_root / "manifests" / "dataset_manifest.json"
        return {
            "output_root": str(self.configuration.output_root),
            "complete": manifest.is_file(),
            "manifest": str(manifest),
            "validation": (
                self.validate()
                if manifest.is_file()
                else None
            ),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Br-04 visibility-filtered validation exporter")
    parser.add_argument("command", choices=("plan", "export", "validate", "status"))
    parser.add_argument("--config", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        exporter = Br04ValidationExporter(
            load_validation_configuration(arguments.config)
        )
        if arguments.command == "plan":
            result: Any = exporter.plan()
        elif arguments.command == "export":
            result = {"manifest": str(exporter.export())}
        elif arguments.command == "validate":
            result = exporter.validate()
        else:
            result = exporter.status()
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return 0
    except (ValidationDatasetError, DatasetConstructorError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
