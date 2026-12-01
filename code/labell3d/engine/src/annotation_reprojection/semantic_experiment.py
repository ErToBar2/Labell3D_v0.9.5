from __future__ import annotations

import csv
import json
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import cv2
import numpy as np
import yaml
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

from .checkpoints import CheckpointStore
from .config import LoadedConfiguration, is_within, load_configuration, repository_root
from .effective_quality import EffectiveQualityPipeline
from .hashing import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_sha256,
    sha256_bytes,
    sha256_file,
)
from .inputs import load_cameras
from .learnability import (
    LearnabilityPipeline,
    _project_baseline,
    _source_decision,
    load_learnability_configuration,
    source_polygon_feature_metrics_rgb,
    target_mask_feature_metrics_rgb,
)
from .metrics import transverse_width_p20
from .rle import decode_binary_mask, encode_binary_mask_roi
from .spatial_quality import SpatialQualityPipeline

# Sampling and execution defaults.
SEMANTIC_EXPERIMENT_PARAM_BOUNDARY_F_SCORE_NUMERICAL_CONTROL = 1e-12
SEMANTIC_EXPERIMENT_PARAM_QUALITY_SCORE_RESOLUTION = 1e-06
SEMANTIC_EXPERIMENT_PARAM_QUALITY_SCORE_APPEARANCE = 1e-06
SEMANTIC_EXPERIMENT_PARAM_NORMALIZED_CONTOURS_EPSILON = 0.002
SEMANTIC_EXPERIMENT_PARAM_BUILD_REVIEW_SOURCE_VARIANT = 'I'
SEMANTIC_EXPERIMENT_PARAM_BUILD_SELECTIONS_NUMERICAL_CONTROL = 5.0


# Module parameters. Explicit configuration overrides take precedence.
SEMANTIC_EXPERIMENT_DEFAULT_DIRECT = False
SEMANTIC_EXPERIMENT_QUALITY_SCORE_ROUND_SETTING = 8
SEMANTIC_EXPERIMENT_BOUNDARY_F_SCORE_TARGET_DISTANCE_SETTING = 3
SEMANTIC_EXPERIMENT_BOUNDARY_F_SCORE_PRED_DISTANCE_SETTING = 3
SEMANTIC_EXPERIMENT_QUALITY_SCORE_ROUND_SETTING_2 = 0.3
SEMANTIC_EXPERIMENT_DEFAULT_CONNECTIVITY = 8
SEMANTIC_EXPERIMENT_NORMALIZED_CONTOURS_LEN_SIMPLIFIED_THRESHOLD = 3
SEMANTIC_EXPERIMENT_DEFAULT_SALIENT_HIGHLIGHT_FRACTION = 0.0
SEMANTIC_EXPERIMENT_DEFAULT_SALIENT_DARK_FRACTION = 0.0
SEMANTIC_EXPERIMENT_DEFAULT_REQUIRE_TERMINAL_REVIEW = True
SEMANTIC_EXPERIMENT_DEFAULT_BACKFILL = False
SEMANTIC_EXPERIMENT_HUMAN_POLYGONS_LEN_COORDINATES_THRESHOLD = 6
SEMANTIC_EXPERIMENT_DEFAULT_TRANSVERSE_WIDTH_P20_PX = 0.0
SEMANTIC_EXPERIMENT_DEFAULT_OCCUPIED_FEATURE_CELLS = 0.0
SEMANTIC_EXPERIMENT_DEFAULT_SALIENT_FEATURE_CELLS = 0.0
SEMANTIC_EXPERIMENT_DEFAULT_DAMAGE_SPECIFIC_CONTRAST = 0.0
SEMANTIC_EXPERIMENT_DEFAULT_SHARPNESS = 0.0
SEMANTIC_EXPERIMENT_QUALITY_SCORE_ROUND_SETTING_3 = 0.35
SEMANTIC_EXPERIMENT_DEFAULT_OCCUPIED_FEATURE_CELLS_2 = 0
SEMANTIC_EXPERIMENT_DEFAULT_SALIENT_FEATURE_CELLS_2 = 0
SEMANTIC_EXPERIMENT_DEFAULT_STRIDE_PX = 8
SEMANTIC_EXPERIMENT_DEFAULT_DAMAGE_SPECIFIC_CONTRAST_2 = 0.02
SEMANTIC_EXPERIMENT_DEFAULT_SHARPNESS_2 = 0.01
SEMANTIC_EXPERIMENT_NORMALIZED_CONTOURS_ROUND_SETTING = 8
SEMANTIC_EXPERIMENT_BUILD_REVIEW_LEN_COMPONENT_THRESHOLD = 3
SEMANTIC_EXPERIMENT_DEFAULT_SCORE = 0.0
SEMANTIC_EXPERIMENT_DEFAULT_DISTANCE_BIN = 10.0
SEMANTIC_EXPERIMENT_DEFAULT_INCIDENCE_P10 = 0.0
SEMANTIC_EXPERIMENT_DEFAULT_CAMERA_DISTANCE_M = 0.0



class SemanticExperimentError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExperimentPaths:
    human_raw_root: Path
    projection_processing_root: Path
    output_root: Path
    experiment_run_root: Path


@dataclass(frozen=True)
class BridgeSpec:
    bridge_id: str
    site_folder: str
    project_key: str
    split: str
    paths_config: Path | None
    pipeline_config: Path | None


@dataclass(frozen=True)
class ExperimentConfiguration:
    paths: ExperimentPaths
    settings: dict[str, Any]
    bridges: tuple[BridgeSpec, ...]
    quality_file: Path
    policy_file: Path
    settings_sha256: str


@dataclass(frozen=True)
class HumanPolygon:
    observation_id: str
    bridge_id: str
    camera_id: str
    class_id: int
    source_path: Path
    source_line_number: int
    source_line_sha256: str
    normalized_vertices: tuple[tuple[float, float], ...]
    pixel_vertices: tuple[tuple[float, float], ...]
    image_width: int
    image_height: int
    geometry_status: str


@dataclass(frozen=True)
class RankedObservation:
    bridge_id: str
    region_id: str
    camera_id: str
    score: float
    observation_kind: str
    flight_id: str
    incidence_bin: int
    distance_bin: int


def _exact_reviewed_nominations(
    base_nominations: dict[str, list[str]],
    review: dict[str, Any],
    *,
    require_terminal_review: bool,
    backfill: bool,
) -> tuple[dict[str, list[str]], list[dict[str, Any]]]:
    """Apply review decisions to one frozen nomination set without re-ranking it.

    A proposal is terminal when it is accepted, rejected with its logical damage,
    or explicitly suppressed in the target camera.  The function never consults
    lower-ranked candidates, which keeps the automatic and reviewed P4 regimes
    paired at the region--camera level.
    """
    if backfill:
        raise SemanticExperimentError(
            "reviewed nominations do not support backfilling rejected P4 proposals"
        )

    aliases = {
        str(key): str(value)
        for key, value in review.get("review_aliases", {}).items()
    }
    for merge in review.get("merges", {}).values():
        canonical = str(merge.get("canonical_id", ""))
        members = merge.get("member_ids", merge.get("member_region_ids", []))
        if canonical:
            for member in members:
                aliases[str(member)] = canonical

    rejected = set(map(str, review.get("rejected", {}).get("damages", {})))
    rejected.update(
        str(region_id)
        for region_id, status in review.get("damage_statuses", {}).items()
        if status == "rejected"
    )
    suppressed_raw = review.get("suppressed_observations", {})
    suppressed = set(map(str, suppressed_raw))
    for value in suppressed_raw.values():
        if isinstance(value, dict):
            region_id = str(value.get("region_id", value.get("logical_region_id", "")))
            camera_id = str(value.get("camera_id", ""))
            if region_id and camera_id:
                suppressed.add(f"{region_id}::{camera_id}")

    restrictions: dict[tuple[str, str], dict[str, Any]] = {}
    for value in review.get("observation_restrictions", {}).values():
        if not isinstance(value, dict):
            continue
        region_id = str(value.get("region_id", value.get("logical_region_id", "")))
        camera_id = str(value.get("camera_id", ""))
        if region_id and camera_id:
            restrictions[(region_id, camera_id)] = value

    effective_statuses = {
        str(item.get("logical_region_id", item.get("region_id", ""))): str(
            item.get("effective_status", item.get("review_status", "unreviewed"))
        )
        for item in review.get("effective_damage_queue", [])
        if isinstance(item, dict)
    }
    status_metadata = review.get("damage_status_metadata", {})
    nominations: dict[str, list[str]] = defaultdict(list)
    decisions: list[dict[str, Any]] = []
    unresolved: list[str] = []

    for source_region_id, cameras in sorted(base_nominations.items()):
        canonical_region_id = aliases.get(source_region_id, source_region_id)
        if source_region_id in rejected or canonical_region_id in rejected:
            region_status = "rejected"
        else:
            region_status = effective_statuses.get(
                canonical_region_id,
                effective_statuses.get(
                    source_region_id,
                    str(
                        review.get("damage_statuses", {}).get(
                            canonical_region_id,
                            review.get("damage_statuses", {}).get(
                                source_region_id, "unreviewed"
                            ),
                        )
                    ),
                ),
            )
        metadata = status_metadata.get(
            canonical_region_id, status_metadata.get(source_region_id, {})
        )
        reviewed_utc = metadata.get("reviewed_utc") if isinstance(metadata, dict) else None

        for source_rank, camera_id in enumerate(map(str, cameras), start=1):
            is_suppressed = (
                f"{source_region_id}::{camera_id}" in suppressed
                or f"{canonical_region_id}::{camera_id}" in suppressed
            )
            if region_status == "rejected":
                observation_status = "rejected"
            elif is_suppressed:
                observation_status = "suppressed"
            elif region_status == "accepted":
                observation_status = "accepted"
            else:
                observation_status = "unresolved"
                unresolved.append(f"{source_region_id}::{camera_id}:{region_status}")

            restriction = restrictions.get(
                (source_region_id, camera_id),
                restrictions.get((canonical_region_id, camera_id)),
            )
            decisions.append(
                {
                    "source_region_id": source_region_id,
                    "canonical_region_id": canonical_region_id,
                    "target_camera_id": camera_id,
                    "source_rank": source_rank,
                    "review_status": region_status,
                    "observation_status": observation_status,
                    "reviewed_utc": reviewed_utc,
                    "restriction_decision": (
                        restriction.get("decision")
                        if isinstance(restriction, dict)
                        else None
                    ),
                    "mask_origin": (
                        "reviewer_restricted_p4_projection"
                        if isinstance(restriction, dict)
                        and restriction.get("decision") == "apply"
                        else "automatic_p4_projection"
                    ),
                }
            )
            if observation_status == "accepted" and camera_id not in nominations[canonical_region_id]:
                nominations[canonical_region_id].append(camera_id)

    if require_terminal_review and unresolved:
        preview = ", ".join(unresolved[:10])
        raise SemanticExperimentError(
            f"P4 review is incomplete for {len(unresolved)} proposals: {preview}"
        )
    return dict(sorted(nominations.items())), decisions


def _yaml_object(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SemanticExperimentError(f"cannot read experiment configuration: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SemanticExperimentError(f"configuration must contain an object: {path}")
    return value


def load_experiment_configuration(
    *,
    paths_file: Path | None = None,
    experiment_file: Path | None = None,
) -> ExperimentConfiguration:
    root = repository_root()
    paths_path = (paths_file or root / "configs" / "semantic_experiment.paths.local.yaml").resolve()
    settings_path = (experiment_file or root / "configs" / "semantic_experiment.yaml").resolve()
    paths_value = _yaml_object(paths_path)
    settings = _yaml_object(settings_path)
    paths_schema = paths_value.get("schema_version")
    if paths_schema not in {
        "approach3_semantic_experiment_paths_v1",
        "approach3_semantic_experiment_paths_v2",
        "annotation_reprojection_semantic_experiment_paths_v1",
    }:
        raise SemanticExperimentError("unsupported semantic-experiment paths schema")
    if settings.get("schema_version") not in {
        "approach3_semantic_experiment_config_v1",
        "annotation_reprojection_semantic_experiment_config_v1",
    }:
        raise SemanticExperimentError("unsupported semantic-experiment configuration schema")
    separate_projection_inputs = paths_schema in {
        "approach3_semantic_experiment_paths_v2",
        "annotation_reprojection_semantic_experiment_paths_v1",
    }

    def resolved(key: str, *, exists: bool) -> Path:
        raw = paths_value.get(key)
        if not isinstance(raw, str) or not raw.strip():
            raise SemanticExperimentError(f"local path is missing: {key}")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = paths_path.parent / candidate
        try:
            return candidate.resolve(strict=exists)
        except FileNotFoundError as exc:
            raise SemanticExperimentError(f"local path does not exist: {key}: {raw}") from exc

    human_raw_root = resolved("human_raw_root", exists=True)
    projection_processing_root = (
        resolved("projection_processing_root", exists=True)
        if separate_projection_inputs
        else human_raw_root
    )
    paths = ExperimentPaths(
        human_raw_root=human_raw_root,
        projection_processing_root=projection_processing_root,
        output_root=resolved("output_root", exists=False),
        experiment_run_root=resolved("experiment_run_root", exists=False),
    )
    if is_within(paths.output_root, paths.human_raw_root) or is_within(
        paths.human_raw_root, paths.output_root
    ):
        raise SemanticExperimentError("experiment output must not overlap human raw inputs")
    if is_within(paths.output_root, paths.projection_processing_root) or is_within(
        paths.projection_processing_root, paths.output_root
    ):
        raise SemanticExperimentError(
            "experiment output must not overlap projection-processing inputs"
        )
    if not is_within(paths.experiment_run_root, root / "runs"):
        raise SemanticExperimentError(
            "experiment_run_root must remain under AnnotationReprojection runs"
        )
    if float(settings.get("label_enlargement_factor", 0.0)) != 1.0:
        raise SemanticExperimentError("semantic experiment requires label magnification 1.0")
    if int(settings.get("class_id", -1)) != 0:
        raise SemanticExperimentError("semantic experiment projection scope is class 0 only")

    bridges: list[BridgeSpec] = []
    for raw in settings.get("bridges", []):
        if not isinstance(raw, dict):
            raise SemanticExperimentError("bridge entries must be objects")
        split = str(raw.get("split"))
        if split not in {"train", "valid", "test"}:
            raise SemanticExperimentError(f"invalid bridge split: {split}")
        site = paths.human_raw_root / str(raw.get("site_folder", ""))
        if not site.is_dir():
            raise SemanticExperimentError(f"human bridge folder is missing: {site}")
        if separate_projection_inputs:
            mapping_images = (
                paths.projection_processing_root
                / str(raw.get("site_folder", ""))
                / "3_Mapping"
                / "images"
            )
            if not mapping_images.is_dir():
                raise SemanticExperimentError(
                    f"projection-processing images are missing: {mapping_images}"
                )

        def optional_repo_path(key: str) -> Path | None:
            value = raw.get(key)
            if value is None:
                return None
            path = (root / str(value)).resolve(strict=True)
            if not is_within(path, root):
                raise SemanticExperimentError(
                    f"{key} escapes AnnotationReprojection: {value}"
                )
            return path

        bridges.append(
            BridgeSpec(
                bridge_id=str(raw["bridge_id"]),
                site_folder=str(raw["site_folder"]),
                project_key=str(raw["project_key"]),
                split=split,
                paths_config=optional_repo_path("paths_config"),
                pipeline_config=optional_repo_path("pipeline_config"),
            )
        )
    if len({item.bridge_id for item in bridges}) != len(bridges):
        raise SemanticExperimentError("bridge IDs must be unique")
    if [item.split for item in bridges].count("valid") != 1 or [
        item.split for item in bridges
    ].count("test") != 1:
        raise SemanticExperimentError("experiment requires exactly one validation and test bridge")
    quality_file = (root / str(settings["quality_config"])).resolve(strict=True)
    policy_file = (root / str(settings["policy_config"])).resolve(strict=True)
    return ExperimentConfiguration(
        paths=paths,
        settings=settings,
        bridges=tuple(bridges),
        quality_file=quality_file,
        policy_file=policy_file,
        settings_sha256=canonical_json_sha256(settings),
    )


def _checkpoint_payload(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    payload = value.get("payload", value)
    if not isinstance(payload, dict):
        raise SemanticExperimentError(f"checkpoint payload is invalid: {path}")
    return payload


def _source_tree_manifest(root: Path) -> dict[str, Any]:
    included: list[dict[str, Any]] = []
    candidates = [root / "pyproject.toml"]
    candidates.extend((root / "src").rglob("*.py"))
    candidates.extend((root / "schemas").glob("*.schema.json"))
    candidates.extend(
        path
        for path in (root / "configs").glob("*.yaml")
        if ".local." not in path.name and path.name != "paths.local.yaml"
    )
    candidates.extend(root.glob("Start-AnnotationReprojection-*.ps1"))
    for path in sorted(set(candidates), key=lambda item: item.as_posix().casefold()):
        if path.is_file():
            included.append(
                {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}
            )
    return {
        "schema_version": "approach3_source_tree_manifest_v1",
        "files": included,
        "sha256": canonical_json_sha256(included),
    }


def _image_index(root: Path, *, direct: bool = SEMANTIC_EXPERIMENT_DEFAULT_DIRECT) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted((root if direct else root / "images").glob("*"), key=lambda value: value.name.casefold()):
        if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png"}:
            key = path.stem.casefold()
            if key in result:
                raise SemanticExperimentError(f"duplicate human image stem: {path.stem}")
            result[key] = path.resolve()
    return result


def _bridge_image_site(paths: ExperimentPaths, bridge: BridgeSpec) -> Path:
    processing_site = paths.projection_processing_root / bridge.site_folder / "3_Mapping"
    if (processing_site / "images").is_dir():
        return processing_site
    return paths.human_raw_root / bridge.site_folder


def _human_polygons(
    bridge: BridgeSpec,
    raw_root: Path,
    projection_processing_root: Path | None = None,
) -> tuple[HumanPolygon, ...]:
    site = raw_root / bridge.site_folder
    label_root = getattr(bridge, "human_labels", None) or site / "labels_orig"
    image_site = site
    if projection_processing_root is not None:
        processing_site = projection_processing_root / bridge.site_folder / "3_Mapping"
        if (processing_site / "images").is_dir():
            image_site = processing_site
    images = _image_index(getattr(bridge, "source_images", None) or image_site, direct=bool(getattr(bridge, "source_images", None)))
    if not label_root.is_dir() or not images:
        raise SemanticExperimentError(f"human labels/images are incomplete: {site}")
    values: list[HumanPolygon] = []
    for path in sorted(label_root.glob("*.txt"), key=lambda value: value.name.casefold()):
        image = images.get(path.stem.casefold())
        if image is None:
            raise SemanticExperimentError(f"human label has no image: {path}")
        with Image.open(image) as opened:
            width, height = opened.size
        for line_number, raw_line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
            stripped = raw_line.decode("utf-8-sig").strip()
            if not stripped:
                continue
            fields = stripped.split()
            try:
                class_id = int(fields[0])
                coordinates = [float(item) for item in fields[1:]]
            except (IndexError, ValueError) as exc:
                raise SemanticExperimentError(f"invalid human polygon: {path}:{line_number}") from exc
            if class_id not in {0, 1}:
                raise SemanticExperimentError(
                    f"unexpected human provenance class {class_id}: {path}:{line_number}"
                )
            if len(coordinates) < SEMANTIC_EXPERIMENT_HUMAN_POLYGONS_LEN_COORDINATES_THRESHOLD or len(coordinates) % 2:
                raise SemanticExperimentError(f"invalid polygon coordinate count: {path}:{line_number}")
            normalized = tuple(zip(coordinates[0::2], coordinates[1::2]))
            polygon = Polygon(normalized)
            if (
                any(x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0 for x, y in normalized)
                or polygon.is_empty
                or polygon.area <= 0.0
            ):
                raise SemanticExperimentError(f"invalid human polygon geometry: {path}:{line_number}")
            geometry_status = "simple_polygon" if polygon.is_valid else "raw_self_intersection_rasterized"
            line_sha = sha256_bytes(raw_line)
            observation_id = "a3h_" + canonical_json_sha256(
                {
                    "bridge_id": bridge.bridge_id,
                    "camera_id": path.stem,
                    "line_sha256": line_sha,
                    "class_id": class_id,
                }
            )[:32]
            values.append(
                HumanPolygon(
                    observation_id=observation_id,
                    bridge_id=bridge.bridge_id,
                    camera_id=path.stem,
                    class_id=class_id,
                    source_path=path.resolve(),
                    source_line_number=line_number,
                    source_line_sha256=line_sha,
                    normalized_vertices=normalized,
                    pixel_vertices=tuple((x * width, y * height) for x, y in normalized),
                    image_width=width,
                    image_height=height,
                    geometry_status=geometry_status,
                )
            )
    return tuple(values)


def _bridge_configuration(experiment: ExperimentConfiguration, bridge: BridgeSpec) -> LoadedConfiguration:
    if bridge.paths_config is None or bridge.pipeline_config is None:
        raise SemanticExperimentError(f"bridge has no projection configuration: {bridge.bridge_id}")
    return load_configuration(
        paths_file=bridge.paths_config,
        pipeline_file=bridge.pipeline_config,
        policy_file=experiment.policy_file,
    )


def _derived_roots(
    configuration: LoadedConfiguration, settings: dict[str, Any]
) -> dict[str, Path]:
    names = settings["derived_runs"]
    return {
        key: configuration.paths.run_root / str(names[key])
        for key in ("learnability", "effective_quality", "spatial_quality")
    }


def _quality_score(metrics: dict[str, Any], baseline: dict[str, Any], settings: dict[str, Any]) -> float:
    source = settings["source"]
    resolution = min(
        1.0,
        float(metrics.get("transverse_width_p20_px", SEMANTIC_EXPERIMENT_DEFAULT_TRANSVERSE_WIDTH_P20_PX))
        / max(float(source["minimum_transverse_width_px"]), SEMANTIC_EXPERIMENT_PARAM_QUALITY_SCORE_RESOLUTION),
        float(metrics.get("occupied_feature_cells", SEMANTIC_EXPERIMENT_DEFAULT_OCCUPIED_FEATURE_CELLS))
        / max(float(source["minimum_occupied_feature_cells"]), 1.0),
        float(metrics.get("salient_feature_cells", SEMANTIC_EXPERIMENT_DEFAULT_SALIENT_FEATURE_CELLS))
        / max(float(source["minimum_salient_feature_cells"]), 1.0),
    )
    appearance = min(
        1.0,
        float(metrics.get("damage_specific_contrast", SEMANTIC_EXPERIMENT_DEFAULT_DAMAGE_SPECIFIC_CONTRAST))
        / max(float(baseline.get("damage_specific_contrast", SEMANTIC_EXPERIMENT_DEFAULT_DAMAGE_SPECIFIC_CONTRAST_2)), SEMANTIC_EXPERIMENT_PARAM_QUALITY_SCORE_APPEARANCE),
        float(metrics.get("sharpness", SEMANTIC_EXPERIMENT_DEFAULT_SHARPNESS))
        / max(float(baseline.get("sharpness", SEMANTIC_EXPERIMENT_DEFAULT_SHARPNESS_2)), SEMANTIC_EXPERIMENT_PARAM_QUALITY_SCORE_APPEARANCE),
    )
    exposure = max(
        float(metrics.get("salient_highlight_fraction", SEMANTIC_EXPERIMENT_DEFAULT_SALIENT_HIGHLIGHT_FRACTION)),
        float(metrics.get("salient_dark_fraction", SEMANTIC_EXPERIMENT_DEFAULT_SALIENT_DARK_FRACTION)),
    )
    appearance *= max(0.0, 1.0 - exposure)
    return round(SEMANTIC_EXPERIMENT_QUALITY_SCORE_ROUND_SETTING_3 * resolution + SEMANTIC_EXPERIMENT_QUALITY_SCORE_ROUND_SETTING_3 * appearance + SEMANTIC_EXPERIMENT_QUALITY_SCORE_ROUND_SETTING_2, SEMANTIC_EXPERIMENT_QUALITY_SCORE_ROUND_SETTING)


def _write_human_source_quality(
    experiment: ExperimentConfiguration,
    bridge: BridgeSpec,
    polygons: tuple[HumanPolygon, ...],
    *,
    run_identity: str,
) -> None:
    settings = load_learnability_configuration(experiment.quality_file)
    images = _image_index(_bridge_image_site(experiment.paths, bridge))
    by_camera: dict[str, list[HumanPolygon]] = defaultdict(list)
    for polygon in polygons:
        by_camera[polygon.camera_id.casefold()].append(polygon)
    metrics: dict[str, dict[str, Any]] = {}
    for camera_key in sorted(by_camera):
        with Image.open(images[camera_key]) as opened:
            image_rgb = np.asarray(opened.convert("RGB"))
        for polygon in by_camera[camera_key]:
            metrics[polygon.observation_id] = source_polygon_feature_metrics_rgb(
                np.asarray(polygon.pixel_vertices, dtype=np.float64), image_rgb, settings
            )
    calibration = [metrics[item.observation_id] for item in polygons if item.class_id == 0]
    if not calibration:
        raise SemanticExperimentError(f"no class-0 calibration labels: {bridge.bridge_id}")
    baseline = _project_baseline(calibration, settings)
    store = CheckpointStore(
        experiment.paths.experiment_run_root / "checkpoints" / "human_source_quality",
        run_identity=run_identity,
    )
    for polygon in polygons:
        values = metrics[polygon.observation_id]
        status, reasons = _source_decision(values, baseline, settings)
        payload = {
            "schema_version": "approach3_human_source_quality_v1",
            "observation_id": polygon.observation_id,
            "bridge_id": bridge.bridge_id,
            "camera_id": polygon.camera_id,
            "provenance_class_id": polygon.class_id,
            "source_path_relative": polygon.source_path.relative_to(
                experiment.paths.human_raw_root
            ).as_posix(),
            "source_line_number": polygon.source_line_number,
            "source_line_sha256": polygon.source_line_sha256,
            "normalized_vertices": [list(item) for item in polygon.normalized_vertices],
            "pixel_vertices": [list(item) for item in polygon.pixel_vertices],
            "image_width": polygon.image_width,
            "image_height": polygon.image_height,
            "geometry_status": polygon.geometry_status,
            "effective_coordinate_fingerprint": canonical_json_sha256(
                {
                    "width": polygon.image_width,
                    "height": polygon.image_height,
                    "vertices": polygon.normalized_vertices,
                    "factor": 1.0,
                }
            ),
            "metrics": values,
            "project_baseline": baseline,
            "source_status": status,
            "reason_codes": reasons,
            "quality_score": _quality_score(values, baseline, settings),
            "geometry_metrics": "not_applicable",
            "correspondence_metrics": "not_applicable",
        }
        store.write_unit("observations", polygon.observation_id, payload)


def _atomic_png(path: Path, image: np.ndarray) -> None:
    values = np.asarray(image)
    success, encoded = cv2.imencode(".png", values)
    if not success:
        raise SemanticExperimentError(f"cannot encode PNG: {path}")
    data = encoded.tobytes()
    if path.is_file():
        if sha256_bytes(data) != sha256_file(path):
            raise SemanticExperimentError(f"completed PNG differs and will not be overwritten: {path}")
        return
    atomic_write_bytes(path, data)


def _read_png_mask(path: Path) -> np.ndarray:
    """Read a lossless mask through bytes so Unicode Windows paths are safe."""
    try:
        encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except OSError as exc:
        raise SemanticExperimentError(f"cannot read semantic mask: {path}: {exc}") from exc
    mask = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise SemanticExperimentError(f"cannot decode semantic mask: {path}")
    return mask


def _atomic_rgb_png(path: Path, image_rgb: np.ndarray) -> None:
    from io import BytesIO

    stream = BytesIO()
    Image.fromarray(np.asarray(image_rgb, dtype=np.uint8), mode="RGB").save(
        stream, format="PNG", compress_level=6
    )
    data = stream.getvalue()
    if path.is_file():
        if sha256_file(path) != sha256_bytes(data):
            raise SemanticExperimentError(f"completed image differs: {path}")
        return
    atomic_write_bytes(path, data)


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if sha256_file(source) != sha256_file(destination):
            raise SemanticExperimentError(
                f"completed artifact differs and will not be overwritten: {destination}"
            )
        return
    try:
        os.link(source, destination)
    except OSError:
        temporary = destination.with_name(f".{destination.name}.copying")
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)


def _polygon_mask(
    vertices: Iterable[Iterable[float]], width: int, height: int
) -> np.ndarray:
    normalized = np.asarray(list(vertices), dtype=np.float64)
    points = np.rint(normalized * np.asarray([width, height])).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _tile_filter(
    annotation: np.ndarray,
    image_rgb: np.ndarray,
    settings: dict[str, Any],
    quality_settings: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    source = np.asarray(annotation, dtype=bool)
    kept = np.zeros_like(source)
    count, labels = cv2.connectedComponents(source.astype(np.uint8), connectivity=SEMANTIC_EXPERIMENT_DEFAULT_CONNECTIVITY)
    records: list[dict[str, Any]] = []
    for component_id in range(1, count):
        component = labels == component_id
        pixels = int(component.sum())
        bbox = _mask_bbox(component)
        if bbox is None:
            continue
        x0, y0, x1, y1 = bbox
        local = component[y0:y1, x0:x1]
        document = encode_binary_mask_roi(
            local,
            image_shape=source.shape,
            offset_xy=(x0, y0),
        )
        features = target_mask_feature_metrics_rgb(document, image_rgb, quality_settings)
        width = float(transverse_width_p20(local))
        reasons: list[str] = []
        if pixels < int(settings["minimum_component_pixels"]):
            reasons.append("tile_component_below_minimum_pixels")
        if width < float(settings["minimum_transverse_width_px"]):
            reasons.append("tile_component_below_p3_transverse_width")
        if int(features.get("occupied_feature_cells", SEMANTIC_EXPERIMENT_DEFAULT_OCCUPIED_FEATURE_CELLS_2)) < int(
            settings["minimum_occupied_p3_cells"]
        ):
            reasons.append("tile_component_insufficient_p3_cells")
        if int(features.get("salient_feature_cells", SEMANTIC_EXPERIMENT_DEFAULT_SALIENT_FEATURE_CELLS_2)) < int(
            settings["minimum_salient_p3_cells"]
        ):
            reasons.append("tile_component_insufficient_salient_p3_cells")
        accepted = not reasons
        if accepted:
            kept |= component
        records.append(
            {
                "component_id": component_id - 1,
                "pixels": pixels,
                "transverse_width_p20_px": width,
                "occupied_feature_cells": int(features.get("occupied_feature_cells", SEMANTIC_EXPERIMENT_DEFAULT_OCCUPIED_FEATURE_CELLS_2)),
                "salient_feature_cells": int(features.get("salient_feature_cells", SEMANTIC_EXPERIMENT_DEFAULT_SALIENT_FEATURE_CELLS_2)),
                "accepted": accepted,
                "reason_codes": reasons,
            }
        )
    return kept, records


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get(key, "") for key in columns})
    atomic_write_bytes(path, stream.getvalue().encode("utf-8"))


def _write_text_verified(path: Path, text: str) -> None:
    data = text.encode("utf-8")
    if path.is_file() and sha256_file(path) != sha256_bytes(data):
        raise SemanticExperimentError(f"completed text artifact differs: {path}")
    if not path.is_file():
        atomic_write_bytes(path, data)


def _artifact_rows(root: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(root.rglob("*"), key=lambda value: value.as_posix().casefold())
        if path.is_file() and path.name != "artifact_manifest.csv"
    ]


def _binary_counts(prediction: np.ndarray, truth: np.ndarray) -> dict[str, int | float]:
    pred = np.asarray(prediction, dtype=bool)
    target = np.asarray(truth, dtype=bool)
    true_positive = int(np.count_nonzero(pred & target))
    false_positive = int(np.count_nonzero(pred & ~target))
    false_negative = int(np.count_nonzero(~pred & target))
    union = true_positive + false_positive + false_negative
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": true_positive / max(true_positive + false_positive, 1),
        "recall": true_positive / max(true_positive + false_negative, 1),
        "iou": true_positive / max(union, 1),
        "dice": 2 * true_positive / max(2 * true_positive + false_positive + false_negative, 1),
    }


def _boundary_f_score(
    prediction: np.ndarray, truth: np.ndarray, tolerance_px: int
) -> float:
    pred = np.asarray(prediction, dtype=np.uint8)
    target = np.asarray(truth, dtype=np.uint8)
    combined = (pred | target).astype(bool)
    bbox = _mask_bbox(combined)
    if bbox is None:
        return 1.0
    x0, y0, x1, y1 = bbox
    pad = int(tolerance_px) + 2
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(pred.shape[1], x1 + pad)
    y1 = min(pred.shape[0], y1 + pad)
    pred = pred[y0:y1, x0:x1]
    target = target[y0:y1, x0:x1]
    kernel = np.ones((3, 3), np.uint8)
    pred_boundary = cv2.morphologyEx(pred, cv2.MORPH_GRADIENT, kernel).astype(bool)
    target_boundary = cv2.morphologyEx(target, cv2.MORPH_GRADIENT, kernel).astype(bool)
    if not pred_boundary.any() and not target_boundary.any():
        return 1.0
    if not pred_boundary.any() or not target_boundary.any():
        return 0.0
    target_distance = cv2.distanceTransform((~target_boundary).astype(np.uint8), cv2.DIST_L2, SEMANTIC_EXPERIMENT_BOUNDARY_F_SCORE_TARGET_DISTANCE_SETTING)
    pred_distance = cv2.distanceTransform((~pred_boundary).astype(np.uint8), cv2.DIST_L2, SEMANTIC_EXPERIMENT_BOUNDARY_F_SCORE_PRED_DISTANCE_SETTING)
    precision = float(np.mean(target_distance[pred_boundary] <= tolerance_px))
    recall = float(np.mean(pred_distance[target_boundary] <= tolerance_px))
    return 2.0 * precision * recall / max(precision + recall, SEMANTIC_EXPERIMENT_PARAM_BOUNDARY_F_SCORE_NUMERICAL_CONTROL)


def _component_matches(
    predictions: list[tuple[str, np.ndarray]],
    truths: list[tuple[str, np.ndarray]],
) -> tuple[list[dict[str, Any]], int]:
    if not predictions or not truths:
        return [], len(truths)
    matrix = np.zeros((len(predictions), len(truths)), dtype=np.float64)
    for row, (_prediction_id, prediction) in enumerate(predictions):
        for column, (_truth_id, truth) in enumerate(truths):
            intersection = int(np.count_nonzero(prediction & truth))
            union = int(np.count_nonzero(prediction | truth))
            matrix[row, column] = intersection / max(union, 1)
    rows, columns = linear_sum_assignment(1.0 - matrix)
    matches = [
        {
            "prediction_id": predictions[row][0],
            "heldout_observation_id": truths[column][0],
            "iou": float(matrix[row, column]),
        }
        for row, column in zip(rows.tolist(), columns.tolist())
        if matrix[row, column] > 0.0
    ]
    matched_truths = {item["heldout_observation_id"] for item in matches}
    return matches, sum(item[0] not in matched_truths for item in truths)


def _normalized_contours(mask: np.ndarray) -> list[list[list[float]]]:
    values = np.asarray(mask, dtype=np.uint8)
    height, width = values.shape
    contours, _ = cv2.findContours(values, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result: list[list[list[float]]] = []
    for contour in sorted(contours, key=lambda item: -abs(cv2.contourArea(item))):
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        epsilon = max(0.5, SEMANTIC_EXPERIMENT_PARAM_NORMALIZED_CONTOURS_EPSILON * cv2.arcLength(contour, True))
        simplified = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(simplified) < SEMANTIC_EXPERIMENT_NORMALIZED_CONTOURS_LEN_SIMPLIFIED_THRESHOLD:
            simplified = points
        result.append(
            [
                [round(float(x) / width, SEMANTIC_EXPERIMENT_NORMALIZED_CONTOURS_ROUND_SETTING), round(float(y) / height, SEMANTIC_EXPERIMENT_NORMALIZED_CONTOURS_ROUND_SETTING)]
                for x, y in simplified
            ]
        )
    return result


class SemanticExperiment:
    def __init__(self, configuration: ExperimentConfiguration) -> None:
        self.configuration = configuration
        self.root = configuration.paths.experiment_run_root
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def evidence_path(self) -> Path:
        return self.root / "semantic_experiment_evidence.json"

    def prepare_evidence(self) -> Path:
        source_tree = _source_tree_manifest(repository_root())
        bridge_inputs: list[dict[str, Any]] = []
        train = [item for item in self.configuration.bridges if item.split == "train"]
        for bridge in train:
            configuration = _bridge_configuration(self.configuration, bridge)
            robust_root = configuration.paths.run_root / str(
                self.configuration.settings["parent_run"]
            )
            for name in ("run_manifest.json", "summary.json"):
                if not (robust_root / name).is_file():
                    raise SemanticExperimentError(
                        f"completed robust run is missing for {bridge.bridge_id}: {robust_root / name}"
                    )
            fast_root = configuration.paths.run_root / str(
                json.loads((robust_root / "run_manifest.json").read_text(encoding="utf-8"))[
                    "parent_run"
                ]
            )
            input_manifest = fast_root / "input_manifest.json"
            if not input_manifest.is_file():
                raise SemanticExperimentError(f"input manifest is missing: {input_manifest}")
            bridge_inputs.append(
                {
                    "bridge_id": bridge.bridge_id,
                    "project_key": bridge.project_key,
                    "robust_run": str(self.configuration.settings["parent_run"]),
                    "robust_run_manifest_sha256": sha256_file(robust_root / "run_manifest.json"),
                    "robust_summary_sha256": sha256_file(robust_root / "summary.json"),
                    "input_manifest_sha256": sha256_file(input_manifest),
                    "implicit_surface_evidence_manifest_sha256": sha256_file(
                        fast_root / "checkpoints" / "implicit_surface_evidence.manifest.json"
                    ),
                    "candidate_store_manifest_sha256": sha256_file(
                        fast_root / "checkpoints" / "candidate_store.manifest.json"
                    ),
                    "filtered_surface_evidence_manifest_sha256": sha256_file(
                        robust_root / "checkpoints" / "filtered_surface_evidence.manifest.json"
                    ),
                    "candidate_delta_manifest_sha256": sha256_file(
                        robust_root / "checkpoints" / "candidate_delta_v3.manifest.json"
                    ),
                    "camera_csv_sha256": sha256_file(configuration.paths.camera_csv),
                    "mesh_sha256": sha256_file(configuration.paths.mesh_obj),
                    "paths_config_sha256": sha256_file(bridge.paths_config),
                    "pipeline_config_sha256": sha256_file(bridge.pipeline_config),
                }
            )
        human_inventory = []
        all_polygons: dict[str, tuple[HumanPolygon, ...]] = {}
        for bridge in self.configuration.bridges:
            polygons = _human_polygons(
                bridge,
                self.configuration.paths.human_raw_root,
                self.configuration.paths.projection_processing_root,
            )
            image_site = _bridge_image_site(self.configuration.paths, bridge)
            all_polygons[bridge.bridge_id] = polygons
            human_inventory.append(
                {
                    "bridge_id": bridge.bridge_id,
                    "split": bridge.split,
                    "image_count": len(_image_index(image_site)),
                    "class0_polygon_count": sum(item.class_id == 0 for item in polygons),
                    "class1_polygon_count": sum(item.class_id == 1 for item in polygons),
                    "label_file_hashes": [
                        {
                            "path": path.relative_to(self.configuration.paths.human_raw_root).as_posix(),
                            "sha256": sha256_file(path),
                        }
                        for path in sorted(
                            (self.configuration.paths.human_raw_root / bridge.site_folder / "labels_orig").glob("*.txt"),
                            key=lambda value: value.name.casefold(),
                        )
                    ],
                    "image_file_hashes": [
                        {
                            "root": "projection_processing",
                            "path": path.relative_to(
                                self.configuration.paths.projection_processing_root
                            ).as_posix(),
                            "sha256": sha256_file(path),
                        }
                        for path in sorted(
                            _image_index(image_site).values(),
                            key=lambda value: value.as_posix().casefold(),
                        )
                    ],
                }
            )
        identity = canonical_json_sha256(
            {
                "schema_version": "approach3_semantic_experiment_identity_v1",
                "settings_sha256": self.configuration.settings_sha256,
                "quality_sha256": sha256_file(self.configuration.quality_file),
                "source_tree_sha256": source_tree["sha256"],
                "bridges": bridge_inputs,
                "human_inventory": human_inventory,
            }
        )

        derived: list[dict[str, Any]] = []
        for bridge in train:
            configuration = _bridge_configuration(self.configuration, bridge)
            names = self.configuration.settings["derived_runs"]
            learnability = LearnabilityPipeline(
                configuration,
                parent_run=str(self.configuration.settings["parent_run"]),
                run_name=str(names["learnability"]),
                learnability_file=self.configuration.quality_file,
            )
            learnability.audit()
            learnability.run()
            quality = EffectiveQualityPipeline(
                configuration,
                base_learnability_run=str(names["learnability"]),
                run_name=str(names["effective_quality"]),
                learnability_file=self.configuration.quality_file,
            )
            quality.audit()
            # Spatial quality writes the final complete diagnostics; defer the
            # identical intermediate materialization to avoid duplicate I/O.
            quality.run(build_diagnostics=False)
            spatial = SpatialQualityPipeline(
                configuration,
                parent_run=str(names["effective_quality"]),
                run_name=str(names["spatial_quality"]),
                learnability_file=self.configuration.quality_file,
                mode="enforce",
            )
            spatial.audit()
            spatial.run()
            roots = _derived_roots(configuration, self.configuration.settings)
            spatial_root = roots["spatial_quality"]
            derived.append(
                {
                    "bridge_id": bridge.bridge_id,
                    "learnability_run": roots["learnability"].name,
                    "effective_quality_run": roots["effective_quality"].name,
                    "spatial_quality_run": spatial_root.name,
                    "candidate_manifest_sha256": sha256_file(
                        spatial_root / "checkpoints" / "candidate_learnability.manifest.json"
                    ),
                    "source_manifest_sha256": sha256_file(
                        spatial_root / "checkpoints" / "source_learnability.manifest.json"
                    ),
                    "spatial_summary_sha256": sha256_file(spatial_root / "summary.json"),
                }
            )
            _write_human_source_quality(
                self.configuration,
                bridge,
                all_polygons[bridge.bridge_id],
                run_identity=identity,
            )

        CheckpointStore(
            self.root / "checkpoints" / "human_source_quality",
            run_identity=identity,
        ).freeze_stage("observations")

        source_quality_manifest = (
            self.root
            / "checkpoints"
            / "human_source_quality"
            / "observations.manifest.json"
        )
        document = {
            "schema_version": "approach3_semantic_experiment_evidence_v1",
            "experiment_id": self.configuration.settings["experiment_id"],
            "run_identity": identity,
            "settings_sha256": self.configuration.settings_sha256,
            "quality_config_sha256": sha256_file(self.configuration.quality_file),
            "source_tree": source_tree,
            "bridge_inputs": bridge_inputs,
            "human_inventory": human_inventory,
            "derived_runs": derived,
            "human_source_quality_manifest_sha256": sha256_file(source_quality_manifest),
            "class_ids_used_for_projection": [0],
            "class1_usage": "a2_foreground_and_b_heldout_only",
            "label_enlargement_factor": 1.0,
            "raw_inputs_modified": False,
        }
        if self.evidence_path.is_file():
            existing = json.loads(self.evidence_path.read_text(encoding="utf-8"))
            if existing != document:
                raise SemanticExperimentError(
                    "frozen experiment evidence differs; use a new experiment ID/run root"
                )
        else:
            atomic_write_json(self.evidence_path, document)
        return self.evidence_path

    def _evidence(self) -> dict[str, Any]:
        if not self.evidence_path.is_file():
            raise SemanticExperimentError("prepare-evidence must complete before this command")
        document = json.loads(self.evidence_path.read_text(encoding="utf-8"))
        if document.get("schema_version") != "approach3_semantic_experiment_evidence_v1":
            raise SemanticExperimentError("unsupported semantic experiment evidence")
        if document.get("settings_sha256") != self.configuration.settings_sha256:
            raise SemanticExperimentError("experiment configuration changed after evidence freeze")
        return document

    def _train_context(self, bridge: BridgeSpec) -> dict[str, Any]:
        configuration = _bridge_configuration(self.configuration, bridge)
        roots = _derived_roots(configuration, self.configuration.settings)
        spatial = roots["spatial_quality"]
        robust = configuration.paths.run_root / str(self.configuration.settings["parent_run"])
        robust_manifest = json.loads((robust / "run_manifest.json").read_text(encoding="utf-8"))
        fast = configuration.paths.run_root / str(robust_manifest["parent_run"])
        input_manifest = json.loads((fast / "input_manifest.json").read_text(encoding="utf-8"))
        aliases_path = spatial / "hardened_exact_surface_overlap_groups.json"
        aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
        cameras = {
            item.camera_id: item
            for item in load_cameras(configuration.paths.camera_csv, configuration.paths.image_root)
        }
        labels = list(input_manifest.get("labels", []))
        source_by_region = {
            path.stem: _checkpoint_payload(path)
            for path in sorted((spatial / "checkpoints" / "source_learnability").glob("*.json"))
        }
        return {
            "bridge": bridge,
            "configuration": configuration,
            "spatial_root": spatial,
            "robust_root": robust,
            "fast_root": fast,
            "input_manifest": input_manifest,
            "labels": labels,
            "aliases": {str(k): str(v) for k, v in aliases.get("aliases", {}).items()},
            "groups": {str(k): list(map(str, v)) for k, v in aliases.get("groups", {}).items()},
            "cameras": cameras,
            "source_by_region": source_by_region,
        }

    @property
    def selections_path(self) -> Path:
        return self.root / "semantic_camera_selections.json"

    @staticmethod
    def _diverse_order(values: Iterable[RankedObservation]) -> list[RankedObservation]:
        remaining = sorted(
            values,
            key=lambda item: (-item.score, item.camera_id, item.observation_kind),
        )
        selected: list[RankedObservation] = []
        while remaining:
            if not selected:
                choice = remaining.pop(0)
            else:
                flights = {item.flight_id for item in selected}
                incidence = {item.incidence_bin for item in selected}
                distance = {item.distance_bin for item in selected}
                index = min(
                    range(len(remaining)),
                    key=lambda value: (
                        -(remaining[value].flight_id not in flights),
                        -(remaining[value].incidence_bin not in incidence),
                        -(remaining[value].distance_bin not in distance),
                        -remaining[value].score,
                        remaining[value].camera_id,
                    ),
                )
                choice = remaining.pop(index)
            selected.append(choice)
        return selected

    def build_selections(self) -> Path:
        evidence = self._evidence()
        bridge_results: dict[str, Any] = {}
        for bridge in (item for item in self.configuration.bridges if item.split == "train"):
            context = self._train_context(bridge)
            spatial_root: Path = context["spatial_root"]
            aliases: dict[str, str] = context["aliases"]
            cameras = context["cameras"]
            source_by_region = context["source_by_region"]
            source_camera_weak: set[str] = {
                str(item.get("source_camera_id"))
                for item in source_by_region.values()
                if item.get("source_status") != "trainable_source"
            }
            complete: set[str] = set()
            target_rankings: dict[str, list[RankedObservation]] = defaultdict(list)
            candidate_root = spatial_root / "checkpoints" / "candidate_learnability"
            for path in sorted(candidate_root.glob("*.json"), key=lambda value: value.name.casefold()):
                record = _checkpoint_payload(path)
                camera_id = str(record["camera_id"])
                if (
                    record.get("camera_status") != "main_eligible"
                    or record.get("unresolved_meaningful_components")
                    or camera_id in source_camera_weak
                ):
                    continue
                complete.add(camera_id)
                camera = cameras.get(camera_id)
                flight = (
                    camera.image_path.parent.name
                    if camera is not None and camera.image_path is not None
                    else "unknown"
                )
                for candidate in record.get("candidates", []):
                    accepted = [
                        component
                        for component in candidate.get("components", [])
                        if component.get("decision", {}).get("status") == "accepted"
                        and isinstance(component.get("mask_rle"), dict)
                    ]
                    if not accepted:
                        continue
                    canonical = aliases.get(str(candidate["region_id"]), str(candidate["region_id"]))
                    score = max(float(item["decision"].get("score", SEMANTIC_EXPERIMENT_DEFAULT_SCORE)) for item in accepted)
                    best = max(accepted, key=lambda item: float(item["decision"].get("score", SEMANTIC_EXPERIMENT_DEFAULT_SCORE)))
                    geometry = best.get("decision", {}).get("geometry_metrics", {})
                    target_rankings[canonical].append(
                        RankedObservation(
                            bridge_id=bridge.bridge_id,
                            region_id=canonical,
                            camera_id=camera_id,
                            score=score,
                            observation_kind="projected",
                            flight_id=flight,
                            incidence_bin=int(float(geometry.get("incidence_p10", SEMANTIC_EXPERIMENT_DEFAULT_INCIDENCE_P10)) * SEMANTIC_EXPERIMENT_PARAM_BUILD_SELECTIONS_NUMERICAL_CONTROL),
                            distance_bin=int(float(geometry.get("camera_distance_m", SEMANTIC_EXPERIMENT_DEFAULT_CAMERA_DISTANCE_M)) // SEMANTIC_EXPERIMENT_DEFAULT_DISTANCE_BIN),
                        )
                    )
            for label in context["labels"]:
                region_id = str(label["region_id"])
                source = source_by_region.get(region_id)
                camera_id = str(label["source_camera_id"])
                if (
                    source is None
                    or source.get("source_status") != "trainable_source"
                    or camera_id not in complete
                ):
                    continue
                camera = cameras.get(camera_id)
                canonical = aliases.get(region_id, region_id)
                target_rankings[canonical].append(
                    RankedObservation(
                        bridge_id=bridge.bridge_id,
                        region_id=canonical,
                        camera_id=camera_id,
                        score=_quality_score(
                            source.get("metrics", {}),
                            source.get("project_baseline", {}),
                            load_learnability_configuration(self.configuration.quality_file),
                        ),
                        observation_kind="source",
                        flight_id=(
                            camera.image_path.parent.name
                            if camera is not None and camera.image_path is not None
                            else "unknown"
                        ),
                        incidence_bin=5,
                        distance_bin=0,
                    )
                )
            rankings: dict[str, list[dict[str, Any]]] = {}
            for region_id, values in sorted(target_rankings.items()):
                # One logical observation per camera. Prefer the human source
                # role when both source and projected evidence identify the
                # same exact semantic region in that camera.
                per_camera: dict[str, RankedObservation] = {}
                for value in values:
                    previous = per_camera.get(value.camera_id)
                    if previous is None or (value.score, value.observation_kind == "source") > (
                        previous.score,
                        previous.observation_kind == "source",
                    ):
                        per_camera[value.camera_id] = value
                rankings[region_id] = [
                    {
                        "camera_id": item.camera_id,
                        "score": item.score,
                        "observation_kind": item.observation_kind,
                        "flight_id": item.flight_id,
                        "incidence_bin": item.incidence_bin,
                        "distance_bin": item.distance_bin,
                    }
                    for item in self._diverse_order(per_camera.values())
                ]
            selected: dict[str, dict[str, list[str]]] = {}
            for variant, cap_value in self.configuration.settings["selection"].items():
                if variant not in {"C", "D", "E", "F"}:
                    continue
                selected[variant] = {}
                for region_id, values in rankings.items():
                    cap = len(values) if cap_value == "all" else int(cap_value)
                    selected[variant][region_id] = [
                        str(item["camera_id"]) for item in values[:cap]
                    ]
            bridge_results[bridge.bridge_id] = {
                "complete_camera_ids": sorted(complete),
                "rankings": rankings,
                "nominations": selected,
                "counts": {
                    "complete_cameras": len(complete),
                    "ranked_regions": len(rankings),
                    "regions_without_hq_observation": sum(not values for values in rankings.values()),
                },
            }
        document = {
            "schema_version": "approach3_semantic_camera_selections_v1",
            "evidence_sha256": sha256_file(self.evidence_path),
            "run_identity": evidence["run_identity"],
            "selection_policy": self.configuration.settings["selection"],
            "bridges": bridge_results,
            "complete_image_required": True,
            "class1_influenced_selection": False,
        }
        atomic_write_json(self.selections_path, document)
        return self.selections_path

    def _common_evaluation(self) -> dict[str, Any]:
        cache_root = self.configuration.paths.output_root / "_common_eval_v1"
        manifest_path = cache_root / "manifest.json"
        if manifest_path.is_file():
            document = json.loads(manifest_path.read_text(encoding="utf-8"))
            if document.get("settings_sha256") != self.configuration.settings_sha256:
                raise SemanticExperimentError("common evaluation cache uses another configuration")
            return document
        tiling = self.configuration.settings["tiling"]
        tile_width = int(tiling["width"])
        tile_height = int(tiling["height"])
        records: list[dict[str, Any]] = []
        split_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for bridge in (item for item in self.configuration.bridges if item.split in {"valid", "test"}):
            site = self.configuration.paths.human_raw_root / bridge.site_folder
            images = _image_index(_bridge_image_site(self.configuration.paths, bridge))
            masks_root = site / "masks"
            if not masks_root.is_dir():
                raise SemanticExperimentError(f"completed human masks are missing: {masks_root}")
            for camera_key, image_path in sorted(images.items()):
                mask_path = masks_root / f"{image_path.stem}.png"
                if not mask_path.is_file():
                    raise SemanticExperimentError(f"human evaluation mask is missing: {mask_path}")
                with Image.open(image_path) as opened:
                    image_rgb = np.asarray(opened.convert("RGB"))
                mask = _read_png_mask(mask_path)
                if mask is None or mask.ndim != 2 or mask.shape != image_rgb.shape[:2]:
                    raise SemanticExperimentError(f"invalid human evaluation mask: {mask_path}")
                if not set(map(int, np.unique(mask))).issubset({0, 1}):
                    raise SemanticExperimentError(f"evaluation mask must contain only 0/1: {mask_path}")
                for y in map(int, tiling["y_origins"]):
                    for x in map(int, tiling["x_origins"]):
                        image_tile = image_rgb[y : y + tile_height, x : x + tile_width]
                        mask_tile = mask[y : y + tile_height, x : x + tile_width]
                        if image_tile.shape[:2] != (tile_height, tile_width):
                            raise SemanticExperimentError(
                                f"fixed tile leaves image for {bridge.bridge_id}/{image_path.stem}"
                            )
                        tile_id = f"{bridge.bridge_id}__{image_path.stem}__x{x:04d}_y{y:04d}"
                        image_target = cache_root / "images" / bridge.split / f"{tile_id}.png"
                        mask_target = cache_root / "masks" / bridge.split / f"{tile_id}.png"
                        _atomic_rgb_png(image_target, image_tile)
                        _atomic_png(mask_target, mask_tile.astype(np.uint8))
                        row = {
                            "tile_id": tile_id,
                            "bridge_id": bridge.bridge_id,
                            "split": bridge.split,
                            "camera_id": image_path.stem,
                            "x": x,
                            "y": y,
                            "foreground_pixels": int(np.count_nonzero(mask_tile == 1)),
                            "image_file": image_target.relative_to(cache_root).as_posix(),
                            "mask_file": mask_target.relative_to(cache_root).as_posix(),
                            "source_image_sha256": sha256_file(image_path),
                            "source_mask_sha256": sha256_file(mask_path),
                        }
                        split_candidates[bridge.split].append(row)
        positives = sorted(
            (item for item in split_candidates["valid"] if item["foreground_pixels"] > 0),
            key=lambda item: item["tile_id"],
        )
        negatives = sorted(
            (item for item in split_candidates["valid"] if item["foreground_pixels"] == 0),
            key=lambda item: canonical_json_sha256(
                {
                    "namespace": self.configuration.settings["validation"][
                        "negative_hash_namespace"
                    ],
                    "tile_id": item["tile_id"],
                }
            ),
        )
        if len(negatives) < len(positives):
            raise SemanticExperimentError(
                f"Br-04-PO has only {len(negatives)} negative tiles for {len(positives)} positives"
            )
        selected_valid = {item["tile_id"] for item in positives + negatives[: len(positives)]}
        for item in split_candidates["valid"]:
            item["selected"] = item["tile_id"] in selected_valid
            if item["selected"]:
                records.append(item)
        for item in split_candidates["test"]:
            item["selected"] = True
            records.append(item)
        _write_csv(cache_root / "tiles.csv", records)
        document = {
            "schema_version": "approach3_common_semantic_evaluation_v1",
            "settings_sha256": self.configuration.settings_sha256,
            "validation": {
                "bridge_id": next(item.bridge_id for item in self.configuration.bridges if item.split == "valid"),
                "positive_tiles": len(positives),
                "negative_tiles": len(positives),
                "tile_ids": sorted(selected_valid),
            },
            "test": {
                "bridge_id": next(item.bridge_id for item in self.configuration.bridges if item.split == "test"),
                "tile_count": len(split_candidates["test"]),
                "tile_ids": sorted(item["tile_id"] for item in split_candidates["test"]),
            },
            "tiles": sorted(records, key=lambda item: (item["split"], item["tile_id"])),
        }
        atomic_write_json(manifest_path, document)
        return document

    def _install_common_evaluation(self, output_root: Path) -> tuple[list[str], list[str]]:
        common = self._common_evaluation()
        cache_root = self.configuration.paths.output_root / "_common_eval_v1"
        valid: list[str] = []
        test: list[str] = []
        for row in common["tiles"]:
            split = str(row["split"])
            source_image = cache_root / str(row["image_file"])
            source_mask = cache_root / str(row["mask_file"])
            destination_image = output_root / "images" / split / source_image.name
            destination_mask = output_root / "masks" / split / source_mask.name
            _link_or_copy(source_image, destination_image)
            _link_or_copy(source_mask, destination_mask)
            relative = destination_image.relative_to(output_root).as_posix()
            (valid if split == "valid" else test).append(relative)
        return sorted(valid), sorted(test)

    def _dataset_scaffold(
        self,
        output_root: Path,
        *,
        train_images: list[str],
        valid_images: list[str],
        test_images: list[str],
    ) -> None:
        _write_text_verified(
            output_root / "train.txt", "".join(f"./{item}\n" for item in sorted(train_images))
        )
        _write_text_verified(
            output_root / "valid_full.txt", "".join(f"./{item}\n" for item in sorted(valid_images))
        )
        _write_text_verified(
            output_root / "test_full.txt", "".join(f"./{item}\n" for item in sorted(test_images))
        )
        _write_text_verified(
            output_root / "data.yaml",
            "path: .\ntrain: train.txt\nval: valid_full.txt\ntest: test_full.txt\n"
            "masks_dir: masks\n\nnames:\n  0: RebarSpallation\n",
        )

    def _shared_training_image(
        self,
        *,
        bridge_id: str,
        camera_id: str,
        x: int,
        y: int,
        image_rgb: np.ndarray,
    ) -> Path:
        tiling = self.configuration.settings["tiling"]
        tile_id = f"{bridge_id}__{camera_id}__x{x:04d}_y{y:04d}"
        path = self.configuration.paths.output_root / "_shared_train_tiles_v1" / f"{tile_id}.png"
        _atomic_rgb_png(
            path,
            image_rgb[
                y : y + int(tiling["height"]), x : x + int(tiling["width"])
            ],
        )
        return path

    def _export_a2(self) -> Path:
        self._evidence()
        variant_name = str(self.configuration.settings["variants"]["A2"])
        output_root = self.configuration.paths.output_root / variant_name
        output_root.mkdir(parents=True, exist_ok=True)
        quality_settings = load_learnability_configuration(self.configuration.quality_file)
        tile_settings = self.configuration.settings["tiling"]
        quality_records = {
            path.stem: _checkpoint_payload(path)
            for path in sorted(
                (
                    self.root
                    / "checkpoints"
                    / "human_source_quality"
                    / "observations"
                ).glob("*.json")
            )
        }
        train_rows: list[dict[str, Any]] = []
        train_images: list[str] = []
        full_rows: list[dict[str, Any]] = []
        for bridge in (item for item in self.configuration.bridges if item.split == "train"):
            polygons = _human_polygons(
                bridge,
                self.configuration.paths.human_raw_root,
                self.configuration.paths.projection_processing_root,
            )
            by_camera: dict[str, list[HumanPolygon]] = defaultdict(list)
            for polygon in polygons:
                by_camera[polygon.camera_id].append(polygon)
            images = _image_index(_bridge_image_site(self.configuration.paths, bridge))
            for camera_id, observations in sorted(by_camera.items()):
                image_path = images[camera_id.casefold()]
                with Image.open(image_path) as opened:
                    image_rgb = np.asarray(opened.convert("RGB"))
                height, width = image_rgb.shape[:2]
                ignored = np.zeros((height, width), dtype=bool)
                foreground = np.zeros((height, width), dtype=bool)
                observation_rows: list[dict[str, Any]] = []
                for observation in observations:
                    quality = quality_records.get(observation.observation_id)
                    if quality is None:
                        raise SemanticExperimentError(
                            f"A2 source-quality checkpoint is missing: {observation.observation_id}"
                        )
                    polygon_mask = _polygon_mask(
                        observation.normalized_vertices, width, height
                    )
                    accepted = quality.get("source_status") == "trainable_source"
                    if accepted:
                        foreground |= polygon_mask
                    else:
                        ignored |= polygon_mask
                    observation_rows.append(
                        {
                            "observation_id": observation.observation_id,
                            "provenance_class_id": observation.class_id,
                            "verdict": "foreground" if accepted else "ignore",
                            "reason_codes": quality.get("reason_codes", []),
                            "quality_score": quality.get("quality_score"),
                            "source_line_sha256": observation.source_line_sha256,
                            "geometry_status": observation.geometry_status,
                        }
                    )
                ignored &= ~foreground
                full = np.zeros((height, width), dtype=np.uint8)
                full[ignored] = 255
                full[foreground] = 1
                full_path = (
                    output_root
                    / "metadata"
                    / "full_masks"
                    / bridge.bridge_id
                    / f"{camera_id}.png"
                )
                _atomic_png(full_path, full)
                full_rows.append(
                    {
                        "bridge_id": bridge.bridge_id,
                        "camera_id": camera_id,
                        "source_image_sha256": sha256_file(image_path),
                        "full_mask": full_path.relative_to(output_root).as_posix(),
                        "full_mask_sha256": sha256_file(full_path),
                        "foreground_pixels": int(foreground.sum()),
                        "ignore_pixels": int(ignored.sum()),
                        "observations": observation_rows,
                    }
                )
                for y in map(int, tile_settings["y_origins"]):
                    for x in map(int, tile_settings["x_origins"]):
                        tile_rgb = image_rgb[
                            y : y + int(tile_settings["height"]),
                            x : x + int(tile_settings["width"]),
                        ]
                        proposed = foreground[
                            y : y + int(tile_settings["height"]),
                            x : x + int(tile_settings["width"]),
                        ]
                        kept, component_rows = _tile_filter(
                            proposed, tile_rgb, tile_settings, quality_settings
                        )
                        if not kept.any():
                            continue
                        prior_ignore = ignored[
                            y : y + int(tile_settings["height"]),
                            x : x + int(tile_settings["width"]),
                        ]
                        removed = proposed & ~kept
                        tile_mask = np.zeros(kept.shape, dtype=np.uint8)
                        tile_mask[prior_ignore | removed] = 255
                        tile_mask[kept] = 1
                        tile_id = f"{bridge.bridge_id}__{camera_id}__x{x:04d}_y{y:04d}"
                        shared_image = self._shared_training_image(
                            bridge_id=bridge.bridge_id,
                            camera_id=camera_id,
                            x=x,
                            y=y,
                            image_rgb=image_rgb,
                        )
                        image_target = output_root / "images" / "train" / f"{tile_id}.png"
                        mask_target = output_root / "masks" / "train" / f"{tile_id}.png"
                        _link_or_copy(shared_image, image_target)
                        _atomic_png(mask_target, tile_mask)
                        relative_image = image_target.relative_to(output_root).as_posix()
                        train_images.append(relative_image)
                        train_rows.append(
                            {
                                "tile_id": tile_id,
                                "bridge_id": bridge.bridge_id,
                                "camera_id": camera_id,
                                "x": x,
                                "y": y,
                                "foreground_pixels": int(np.count_nonzero(tile_mask == 1)),
                                "ignore_pixels": int(np.count_nonzero(tile_mask == 255)),
                                "component_decisions": component_rows,
                                "image_file": relative_image,
                                "mask_file": mask_target.relative_to(output_root).as_posix(),
                            }
                        )
        valid, test = self._install_common_evaluation(output_root)
        self._dataset_scaffold(
            output_root,
            train_images=train_images,
            valid_images=valid,
            test_images=test,
        )
        _write_csv(output_root / "manifests" / "train_tiles.csv", train_rows)
        atomic_write_json(output_root / "manifests" / "full_images.json", {
            "schema_version": "approach3_a2_full_image_masks_v1",
            "images": full_rows,
        })
        manifest = {
            "schema_version": "approach3_semantic_dataset_manifest_v1",
            "variant": "A2",
            "dataset_id": variant_name,
            "regime_id": self.configuration.settings.get("regime_ids", {}).get(
                "A2", "H-filtered"
            ),
            "experiment_evidence_sha256": sha256_file(self.evidence_path),
            "semantic_values": {"background": 0, "foreground": 1, "ignore": 255},
            "projection_pipeline_used": False,
            "human_provenance_classes": [0, 1],
            "low_quality_policy": "polygon_and_tile_fragment_to_ignore_255",
            "counts": {
                "train_tiles": len(train_images),
                "valid_tiles": len(valid),
                "test_tiles": len(test),
                "source_images": len(full_rows),
                "source_observations": sum(len(item["observations"]) for item in full_rows),
            },
        }
        manifest_path = output_root / "manifests" / "dataset_manifest.json"
        atomic_write_json(manifest_path, manifest)
        _write_csv(output_root / "manifests" / "artifact_manifest.csv", _artifact_rows(output_root))
        return manifest_path

    def _compose_projection_camera(
        self,
        context: dict[str, Any],
        camera_id: str,
        review: dict[str, Any] | None = None,
        allowed_region_ids: set[str] | None = None,
        review_decisions: dict[tuple[str, str], dict[str, Any]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], Path]:
        cameras = context["cameras"]
        camera = cameras.get(camera_id)
        if camera is None or camera.image_path is None:
            raise SemanticExperimentError(f"selected camera image is unavailable: {camera_id}")
        height, width = int(camera.height), int(camera.width)
        annotation = np.zeros((height, width), dtype=bool)
        physical = np.zeros((height, width), dtype=bool)
        records: list[dict[str, Any]] = []
        aliases: dict[str, str] = context["aliases"]
        review = review or {}
        review_decisions = review_decisions or {}
        rejected = set(map(str, review.get("rejected", {}).get("damages", {})))
        rejected.update(
            str(region_id)
            for region_id, status in review.get("damage_statuses", {}).items()
            if status == "rejected"
        )
        suppressed_raw = review.get("suppressed_observations", {})
        suppressed: set[str] = set(map(str, suppressed_raw))
        for value in suppressed_raw.values():
            if isinstance(value, dict):
                region = str(value.get("region_id", value.get("logical_region_id", "")))
                camera_value = str(value.get("camera_id", ""))
                if region and camera_value:
                    suppressed.add(f"{region}::{camera_value}")
        review_aliases: dict[str, str] = {}
        for merge in review.get("merges", {}).values():
            canonical_id = str(merge.get("canonical_id", ""))
            members = merge.get("member_ids", merge.get("member_region_ids", []))
            for member in members:
                review_aliases[str(member)] = canonical_id
        restrictions: dict[tuple[str, str, Any], dict[str, Any]] = {}
        for value in review.get("observation_restrictions", {}).values():
            restrictions[
                (
                    str(value.get("region_id", value.get("logical_region_id", ""))),
                    str(value.get("camera_id", "")),
                    value.get("component_id"),
                )
            ] = value
        checkpoint = (
            context["spatial_root"]
            / "checkpoints"
            / "candidate_learnability"
            / f"{camera_id}.json"
        )
        if not checkpoint.is_file():
            raise SemanticExperimentError(f"selected camera checkpoint is missing: {checkpoint}")
        camera_record = _checkpoint_payload(checkpoint)
        if camera_record.get("unresolved_meaningful_components"):
            raise SemanticExperimentError(f"selected camera is incomplete: {camera_id}")
        for candidate in camera_record.get("candidates", []):
            source_candidate = str(candidate["region_id"])
            canonical = aliases.get(source_candidate, source_candidate)
            canonical = review_aliases.get(canonical, review_aliases.get(source_candidate, canonical))
            if allowed_region_ids is not None and not {
                source_candidate,
                canonical,
            }.intersection(allowed_region_ids):
                continue
            if canonical in rejected or source_candidate in rejected:
                continue
            if f"{canonical}::{camera_id}" in suppressed or f"{source_candidate}::{camera_id}" in suppressed:
                continue
            for component in candidate.get("components", []):
                if component.get("decision", {}).get("status") != "accepted":
                    continue
                annotation_rle = component.get(
                    "annotation_mask_rle", component.get("mask_rle")
                )
                physical_rle = component.get(
                    "physical_mask_rle", component.get("mask_rle")
                )
                if not isinstance(annotation_rle, dict) or not isinstance(physical_rle, dict):
                    raise SemanticExperimentError(
                        f"accepted component has no exact masks: {camera_id}/{canonical}"
                    )
                restriction = restrictions.get(
                    (source_candidate, camera_id, component.get("component_id"))
                ) or restrictions.get((canonical, camera_id, component.get("component_id")))
                if restriction is not None:
                    if restriction.get("decision") == "keep_physical":
                        annotation_rle = physical_rle
                    elif restriction.get("decision") == "apply" and isinstance(
                        restriction.get("annotation_mask_rle"), dict
                    ):
                        annotation_rle = restriction["annotation_mask_rle"]
                component_annotation = decode_binary_mask(annotation_rle)
                component_physical = decode_binary_mask(physical_rle)
                if component_annotation.shape != annotation.shape or component_physical.shape != physical.shape:
                    raise SemanticExperimentError(f"candidate mask dimensions differ: {camera_id}")
                if np.any(component_annotation & ~component_physical):
                    raise SemanticExperimentError(
                        f"annotation mask exceeds physical visibility: {camera_id}/{canonical}"
                    )
                annotation |= component_annotation
                physical |= component_physical
                records.append(
                    {
                        "region_id": canonical,
                        "source_region_id": str(candidate["region_id"]),
                        "component_id": component.get("component_id"),
                        "observation_kind": "projected",
                        "decision": component.get("decision", {}),
                        "spatial_quality": component.get("spatial_quality"),
                        "physical_mask_rle": physical_rle,
                        "annotation_mask_rle": annotation_rle,
                        "mask_origin": (
                            "reviewer_restricted_p4_projection"
                            if restriction is not None
                            and restriction.get("decision") == "apply"
                            else "automatic_geometry_projection"
                        ),
                        "review_provenance": review_decisions.get(
                            (source_candidate, camera_id),
                            review_decisions.get((canonical, camera_id)),
                        ),
                    }
                )
        source_by_region: dict[str, dict[str, Any]] = context["source_by_region"]
        for label in context["labels"]:
            if str(label["source_camera_id"]) != camera_id:
                continue
            source_region = str(label["region_id"])
            canonical = aliases.get(source_region, source_region)
            canonical = review_aliases.get(canonical, review_aliases.get(source_region, canonical))
            if allowed_region_ids is not None and not {
                source_region,
                canonical,
            }.intersection(allowed_region_ids):
                continue
            if canonical in rejected or source_region in rejected:
                continue
            if f"{canonical}::{camera_id}" in suppressed or f"{source_region}::{camera_id}" in suppressed:
                continue
            source = source_by_region.get(source_region)
            if source is None or source.get("source_status") != "trainable_source":
                raise SemanticExperimentError(
                    f"selected camera contains unresolved class-0 source: {camera_id}/{source_region}"
                )
            mask = _polygon_mask(label["normalized_vertices"], width, height)
            restriction = restrictions.get((source_region, camera_id, None)) or restrictions.get(
                (canonical, camera_id, None)
            )
            if restriction is not None and restriction.get("decision") == "apply" and isinstance(
                restriction.get("annotation_mask_rle"), dict
            ):
                mask = decode_binary_mask(restriction["annotation_mask_rle"])
            annotation |= mask
            physical |= _polygon_mask(label["normalized_vertices"], width, height)
            records.append(
                {
                    "region_id": canonical,
                    "source_region_id": source_region,
                    "component_id": None,
                    "observation_kind": "source",
                    "decision": {
                        "status": "accepted",
                        "score": _quality_score(
                            source.get("metrics", {}),
                            source.get("project_baseline", {}),
                            load_learnability_configuration(self.configuration.quality_file),
                        ),
                        "reason_codes": source.get("reason_codes", []),
                    },
                    "normalized_vertices": label["normalized_vertices"],
                    "source_line_sha256": label["source_line_sha256"],
                    "mask_origin": "manual_source",
                    "review_provenance": review_decisions.get(
                        (source_region, camera_id),
                        review_decisions.get((canonical, camera_id)),
                    ),
                }
            )
        return annotation, physical, records, camera.image_path

    def _selected_camera_ids(self, variant: str, bridge_id: str) -> list[str]:
        if variant == "H":
            if not self.reviewed_selections_path.is_file():
                self._build_reviewed_selections()
            document = json.loads(
                self.reviewed_selections_path.read_text(encoding="utf-8")
            )
            return list(document["bridges"][bridge_id]["selected_camera_ids"])
        if not self.selections_path.is_file():
            self.build_selections()
        document = json.loads(self.selections_path.read_text(encoding="utf-8"))
        key = "C" if variant == "G" else variant
        nominations = document["bridges"][bridge_id]["nominations"][key]
        return sorted(
            {
                camera_id
                for values in nominations.values()
                for camera_id in values
            }
        )

    def _export_projection_variant(self, variant: str) -> Path:
        if variant not in {"C", "D", "E", "F", "G", "H", "I"}:
            raise SemanticExperimentError(f"unsupported projection variant: {variant}")
        self._evidence()
        if not self.selections_path.is_file():
            self.build_selections()
        if variant == "H" and not self.reviewed_selections_path.is_file():
            self._build_reviewed_selections()
        if variant == "G":
            c_root = self.configuration.paths.output_root / str(
                self.configuration.settings["variants"]["C"]
            )
            if not (c_root / "manifests" / "dataset_manifest.json").is_file():
                self._export_projection_variant("C")
        variant_name = str(self.configuration.settings["variants"][variant])
        output_root = self.configuration.paths.output_root / variant_name
        output_root.mkdir(parents=True, exist_ok=True)
        tile_settings = self.configuration.settings["tiling"]
        quality_settings = load_learnability_configuration(self.configuration.quality_file)
        train_images: list[str] = []
        tile_rows: list[dict[str, Any]] = []
        full_rows: list[dict[str, Any]] = []
        c_tiles: dict[str, dict[str, str]] = {}
        c_root: Path | None = None
        if variant == "G":
            c_root = self.configuration.paths.output_root / str(
                self.configuration.settings["variants"]["C"]
            )
            with (c_root / "manifests" / "train_tiles.csv").open(
                "r", encoding="utf-8", newline=""
            ) as stream:
                c_tiles = {row["tile_id"]: row for row in csv.DictReader(stream)}
        exact_pairs_by_bridge: dict[str, dict[str, set[str]]] = {}
        reviewed_decisions_by_bridge: dict[
            str, dict[tuple[str, str], dict[str, Any]]
        ] = {}
        if variant in {"H", "I"}:
            if variant == "H":
                selection_document = json.loads(
                    self.reviewed_selections_path.read_text(encoding="utf-8")
                )
            else:
                selection_document = json.loads(
                    self.selections_path.read_text(encoding="utf-8")
                )
            selection_key = str(
                self.configuration.settings.get("reviewed_export", {}).get(
                    "nomination_key", "I"
                )
            )
            for bridge in (item for item in self.configuration.bridges if item.split == "train"):
                bridge_document = selection_document["bridges"][bridge.bridge_id]
                nominations = (
                    bridge_document["nominations"]
                    if variant == "H"
                    else bridge_document["nominations"][selection_key]
                )
                camera_regions: dict[str, set[str]] = defaultdict(set)
                for region_id, camera_ids in nominations.items():
                    for selected_camera_id in camera_ids:
                        camera_regions[str(selected_camera_id)].add(str(region_id))
                exact_pairs_by_bridge[bridge.bridge_id] = dict(camera_regions)
                if variant == "H":
                    reviewed_decisions_by_bridge[bridge.bridge_id] = {
                        (
                            str(item["source_region_id"]),
                            str(item["target_camera_id"]),
                        ): item
                        for item in bridge_document.get("proposal_decisions", [])
                    }

        for bridge in (item for item in self.configuration.bridges if item.split == "train"):
            context = self._train_context(bridge)
            review, _review_path = (
                self._review_document(context) if variant == "H" else ({}, Path())
            )
            nominated = self._selected_camera_ids(variant, bridge.bridge_id)
            for camera_id in nominated:
                annotation, physical, observations, image_path = self._compose_projection_camera(
                    context,
                    camera_id,
                    review,
                    exact_pairs_by_bridge.get(bridge.bridge_id, {}).get(camera_id),
                    reviewed_decisions_by_bridge.get(bridge.bridge_id),
                )
                with Image.open(image_path) as opened:
                    image_rgb = np.asarray(opened.convert("RGB"))
                if image_rgb.shape[:2] != annotation.shape:
                    raise SemanticExperimentError(f"camera/image dimensions differ: {camera_id}")
                projection_only = not any(
                    item.get("observation_kind") == "source" for item in observations
                )
                full = np.full(
                    annotation.shape,
                    255 if variant in {"H", "I"} and projection_only else 0,
                    dtype=np.uint8,
                )
                if variant in {"G", "H", "I"} and not projection_only:
                    full[physical & ~annotation] = 255
                full[annotation] = 1
                full_path = (
                    output_root
                    / "metadata"
                    / "full_masks"
                    / bridge.bridge_id
                    / f"{camera_id}.png"
                )
                physical_path = (
                    output_root
                    / "metadata"
                    / "physical_masks"
                    / bridge.bridge_id
                    / f"{camera_id}.png"
                )
                _atomic_png(full_path, full)
                _atomic_png(physical_path, physical.astype(np.uint8))
                full_rows.append(
                    {
                        "bridge_id": bridge.bridge_id,
                        "camera_id": camera_id,
                        "source_image_sha256": sha256_file(image_path),
                        "full_mask": full_path.relative_to(output_root).as_posix(),
                        "physical_mask": physical_path.relative_to(output_root).as_posix(),
                        "foreground_pixels": int(annotation.sum()),
                        "physical_pixels": int(physical.sum()),
                        "ignore_pixels": int(np.count_nonzero(full == 255)),
                        "observations": observations,
                    }
                )
                for y in map(int, tile_settings["y_origins"]):
                    for x in map(int, tile_settings["x_origins"]):
                        tile_id = f"{bridge.bridge_id}__{camera_id}__x{x:04d}_y{y:04d}"
                        tile_rgb = image_rgb[
                            y : y + int(tile_settings["height"]),
                            x : x + int(tile_settings["width"]),
                        ]
                        proposed = annotation[
                            y : y + int(tile_settings["height"]),
                            x : x + int(tile_settings["width"]),
                        ]
                        if variant == "G":
                            c_row = c_tiles.get(tile_id)
                            if c_row is None:
                                continue
                            assert c_root is not None
                            c_mask = _read_png_mask(c_root / c_row["mask_file"])
                            kept = c_mask == 1
                            component_rows = [{"source": "identical_C_foreground"}]
                            physical_tile = physical[
                                y : y + int(tile_settings["height"]),
                                x : x + int(tile_settings["width"]),
                            ]
                            tile_mask = np.zeros(kept.shape, dtype=np.uint8)
                            tile_mask[physical_tile & ~kept] = 255
                            tile_mask[kept] = 1
                        else:
                            kept, component_rows = _tile_filter(
                                proposed, tile_rgb, tile_settings, quality_settings
                            )
                            if not kept.any():
                                continue
                            if variant in {"H", "I"}:
                                tile_mask = full[
                                    y : y + int(tile_settings["height"]),
                                    x : x + int(tile_settings["width"]),
                                ].copy()
                                tile_mask[proposed & ~kept] = 255
                                tile_mask[kept] = 1
                            else:
                                tile_mask = kept.astype(np.uint8)
                        shared_image = self._shared_training_image(
                            bridge_id=bridge.bridge_id,
                            camera_id=camera_id,
                            x=x,
                            y=y,
                            image_rgb=image_rgb,
                        )
                        image_target = output_root / "images" / "train" / f"{tile_id}.png"
                        mask_target = output_root / "masks" / "train" / f"{tile_id}.png"
                        _link_or_copy(shared_image, image_target)
                        _atomic_png(mask_target, tile_mask)
                        relative_image = image_target.relative_to(output_root).as_posix()
                        train_images.append(relative_image)
                        tile_rows.append(
                            {
                                "tile_id": tile_id,
                                "bridge_id": bridge.bridge_id,
                                "camera_id": camera_id,
                                "x": x,
                                "y": y,
                                "foreground_pixels": int(np.count_nonzero(tile_mask == 1)),
                                "ignore_pixels": int(np.count_nonzero(tile_mask == 255)),
                                "component_decisions": component_rows,
                                "image_file": relative_image,
                                "mask_file": mask_target.relative_to(output_root).as_posix(),
                            }
                        )
        valid, test = self._install_common_evaluation(output_root)
        self._dataset_scaffold(
            output_root,
            train_images=train_images,
            valid_images=valid,
            test_images=test,
        )
        _write_csv(output_root / "manifests" / "train_tiles.csv", tile_rows)
        atomic_write_json(
            output_root / "manifests" / "full_images.json",
            {
                "schema_version": "approach3_projection_semantic_full_images_v1",
                "variant": variant,
                "images": full_rows,
            },
        )
        selection_key = "C" if variant == "G" else variant
        if variant == "H":
            selection_path = self.reviewed_selections_path
            selections = json.loads(selection_path.read_text(encoding="utf-8"))
            selected_by_bridge = {
                bridge.bridge_id: selections["bridges"][bridge.bridge_id]["nominations"]
                for bridge in self.configuration.bridges
                if bridge.split == "train"
            }
        else:
            selection_path = self.selections_path
            selections = json.loads(selection_path.read_text(encoding="utf-8"))
            selected_by_bridge = {
                bridge.bridge_id: selections["bridges"][bridge.bridge_id]["nominations"][selection_key]
                for bridge in self.configuration.bridges
                if bridge.split == "train"
            }
        manifest = {
            "schema_version": "approach3_semantic_dataset_manifest_v1",
            "variant": variant,
            "dataset_id": variant_name,
            "regime_id": self.configuration.settings.get("regime_ids", {}).get(
                variant, variant_name
            ),
            "experiment_evidence_sha256": sha256_file(self.evidence_path),
            "selection_manifest_sha256": sha256_file(selection_path),
            "semantic_values": {
                "background": 0,
                "foreground": 1,
                "ignore": 255 if variant in {"G", "H", "I"} else None,
            },
            "class_ids_used_for_projection": [0],
            "class1_influenced_policy_or_export": False,
            "complete_image_labelling": True,
            "nomination_cap": (
                self.configuration.settings["selection"][
                    str(
                        self.configuration.settings.get("reviewed_export", {}).get(
                            "nomination_key", "I"
                        )
                    )
                ]
                if variant == "H"
                else self.configuration.settings["selection"][selection_key]
            ),
            "nominations": selected_by_bridge,
            "review_contract": (
                {
                    "source_regime": self.configuration.settings.get(
                        "regime_ids", {}
                    ).get("I", "P4-auto"),
                    "require_terminal_review": bool(
                        self.configuration.settings.get("reviewed_export", {}).get(
                            "require_terminal_review", SEMANTIC_EXPERIMENT_DEFAULT_REQUIRE_TERMINAL_REVIEW
                        )
                    ),
                    "backfill": bool(
                        self.configuration.settings.get("reviewed_export", {}).get(
                            "backfill", SEMANTIC_EXPERIMENT_DEFAULT_BACKFILL
                        )
                    ),
                    "exact_region_camera_pairs": True,
                }
                if variant == "H"
                else None
            ),
            "counts": {
                "train_tiles": len(train_images),
                "valid_tiles": len(valid),
                "test_tiles": len(test),
                "selected_full_images": len(full_rows),
                "written_observations": sum(len(item["observations"]) for item in full_rows),
            },
            "g_contract": (
                {
                    "same_images_and_tiles_as": "C",
                    "foreground_byte_identical_to_C": True,
                    "only_allowed_difference": "documented_background_to_ignore_255",
                }
                if variant == "G"
                else None
            ),
        }
        manifest_path = output_root / "manifests" / "dataset_manifest.json"
        atomic_write_json(manifest_path, manifest)
        _write_csv(output_root / "manifests" / "artifact_manifest.csv", _artifact_rows(output_root))
        return manifest_path

    def export_variant(self, variant: str) -> Path:
        normalized = variant.upper()
        if normalized == "A2":
            return self._export_a2()
        if normalized in {"C", "D", "E", "F", "G", "H", "I"}:
            return self._export_projection_variant(normalized)
        raise SemanticExperimentError(f"variant is not directly exportable: {variant}")

    def evaluate_projection(self) -> Path:
        self._evidence()
        output_root = self.configuration.paths.output_root / str(
            self.configuration.settings["variants"]["B"]
        )
        output_root.mkdir(parents=True, exist_ok=True)
        image_rows: list[dict[str, Any]] = []
        match_rows: list[dict[str, Any]] = []
        totals = {
            "raw": {"true_positive": 0, "false_positive": 0, "false_negative": 0},
            "filtered": {"true_positive": 0, "false_positive": 0, "false_negative": 0},
        }
        unmatched = 0
        evaluated = 0
        heldout_hashes: list[dict[str, Any]] = []
        tolerances = list(map(int, self.configuration.settings["projection_evaluation"]["boundary_tolerances_px"]))
        iou_thresholds = list(
            map(float, self.configuration.settings["projection_evaluation"]["component_iou_thresholds"])
        )
        for bridge in (item for item in self.configuration.bridges if item.split == "train"):
            context = self._train_context(bridge)
            aliases: dict[str, str] = context["aliases"]
            polygons = _human_polygons(
                bridge,
                self.configuration.paths.human_raw_root,
                self.configuration.paths.projection_processing_root,
            )
            heldout_by_camera: dict[str, list[HumanPolygon]] = defaultdict(list)
            for polygon in polygons:
                if polygon.class_id == 1:
                    heldout_by_camera[polygon.camera_id].append(polygon)
                    heldout_hashes.append(
                        {
                            "bridge_id": bridge.bridge_id,
                            "observation_id": polygon.observation_id,
                            "source_line_sha256": polygon.source_line_sha256,
                        }
                    )
            for camera_id, truths in sorted(heldout_by_camera.items()):
                camera = context["cameras"].get(camera_id)
                if camera is None:
                    # Held-out image annotations remain reported even when the
                    # projection camera registry cannot evaluate them.
                    unmatched += len(truths)
                    image_rows.append(
                        {
                            "bridge_id": bridge.bridge_id,
                            "camera_id": camera_id,
                            "status": "heldout_camera_uncalibrated",
                            "heldout_polygon_count": len(truths),
                        }
                    )
                    continue
                height, width = int(camera.height), int(camera.width)
                truth_components = [
                    (
                        item.observation_id,
                        _polygon_mask(item.normalized_vertices, width, height),
                    )
                    for item in truths
                ]
                truth_union = np.zeros((height, width), dtype=bool)
                for _identity, mask in truth_components:
                    truth_union |= mask
                candidate_path = (
                    context["spatial_root"]
                    / "checkpoints"
                    / "candidate_learnability"
                    / f"{camera_id}.json"
                )
                raw_by_region: dict[str, np.ndarray] = {}
                filtered_by_region: dict[str, np.ndarray] = {}
                if candidate_path.is_file():
                    record = _checkpoint_payload(candidate_path)
                    for candidate in record.get("candidates", []):
                        canonical = aliases.get(
                            str(candidate["region_id"]), str(candidate["region_id"])
                        )
                        for component in candidate.get("components", []):
                            raw_rle = component.get(
                                "physical_mask_rle", component.get("mask_rle")
                            )
                            if not isinstance(raw_rle, dict):
                                continue
                            raw = decode_binary_mask(raw_rle)
                            raw_by_region.setdefault(canonical, np.zeros_like(raw))
                            raw_by_region[canonical] |= raw
                            if component.get("decision", {}).get("status") == "accepted":
                                filtered_rle = component.get(
                                    "annotation_mask_rle", component.get("mask_rle")
                                )
                                if isinstance(filtered_rle, dict):
                                    filtered = decode_binary_mask(filtered_rle)
                                    filtered_by_region.setdefault(
                                        canonical, np.zeros_like(filtered)
                                    )
                                    filtered_by_region[canonical] |= filtered
                raw_union = np.zeros((height, width), dtype=bool)
                for mask in raw_by_region.values():
                    raw_union |= mask
                filtered_union = np.zeros((height, width), dtype=bool)
                for mask in filtered_by_region.values():
                    filtered_union |= mask
                raw_counts = _binary_counts(raw_union, truth_union)
                filtered_counts = _binary_counts(filtered_union, truth_union)
                for mode, counts in (("raw", raw_counts), ("filtered", filtered_counts)):
                    for key in ("true_positive", "false_positive", "false_negative"):
                        totals[mode][key] += int(counts[key])
                raw_matches, _raw_unmatched = _component_matches(
                    sorted(raw_by_region.items()), truth_components
                )
                filtered_matches, filtered_unmatched = _component_matches(
                    sorted(filtered_by_region.items()), truth_components
                )
                unmatched += filtered_unmatched
                for mode, values in (("raw", raw_matches), ("filtered", filtered_matches)):
                    for item in values:
                        match_rows.append(
                            {
                                "bridge_id": bridge.bridge_id,
                                "camera_id": camera_id,
                                "mode": mode,
                                **item,
                                **{
                                    f"matched_at_iou_{threshold:.2f}": item["iou"] >= threshold
                                    for threshold in iou_thresholds
                                },
                            }
                        )
                row: dict[str, Any] = {
                    "bridge_id": bridge.bridge_id,
                    "camera_id": camera_id,
                    "status": "evaluated",
                    "heldout_polygon_count": len(truths),
                    "raw_prediction_count": len(raw_by_region),
                    "filtered_prediction_count": len(filtered_by_region),
                    "filtered_unmatched_heldout_count": filtered_unmatched,
                }
                for prefix, counts in (("raw", raw_counts), ("filtered", filtered_counts)):
                    for key, value in counts.items():
                        row[f"{prefix}_{key}"] = value
                    for tolerance in tolerances:
                        row[f"{prefix}_boundary_f_{tolerance}px"] = _boundary_f_score(
                            raw_union if prefix == "raw" else filtered_union,
                            truth_union,
                            tolerance,
                        )
                image_rows.append(row)
                evaluated += 1

        def aggregate(values: dict[str, int]) -> dict[str, Any]:
            tp = values["true_positive"]
            fp = values["false_positive"]
            fn = values["false_negative"]
            return {
                **values,
                "precision": tp / max(tp + fp, 1),
                "recall_lower_bound": tp / max(tp + fn, 1),
                "iou": tp / max(tp + fp + fn, 1),
                "dice": 2 * tp / max(2 * tp + fp + fn, 1),
            }

        _write_csv(output_root / "metrics_by_image.csv", image_rows)
        _write_csv(output_root / "component_matches.csv", match_rows)
        summary = {
            "schema_version": "approach3_projection_evaluation_v1",
            "experiment_evidence_sha256": sha256_file(self.evidence_path),
            "prediction_seed_class": 0,
            "heldout_human_class": 1,
            "input_class_ids": [0],
            "heldout_human_class_id": 1,
            "heldout_influenced_projection_or_filter": False,
            "evaluated_image_count": evaluated,
            "heldout_polygon_count": len(heldout_hashes),
            "unmatched_heldout_count": unmatched,
            "unmatched_interpretation": (
                "unmatched_heldout; may be an unseeded physical damage and is not automatically "
                "classified as a visibility-filter false negative"
            ),
            "raw_physical": aggregate(totals["raw"]),
            "filtered_annotation": aggregate(totals["filtered"]),
            "boundary_tolerances_px": tolerances,
            "component_iou_thresholds": iou_thresholds,
            "heldout_source_hashes": sorted(
                heldout_hashes, key=lambda item: (item["bridge_id"], item["observation_id"])
            ),
        }
        summary_path = output_root / "summary.json"
        atomic_write_json(summary_path, summary)
        _write_csv(output_root / "artifact_manifest.csv", _artifact_rows(output_root))
        return summary_path

    @staticmethod
    def _review_document(context: dict[str, Any]) -> tuple[dict[str, Any], Path]:
        robust_root: Path = context["robust_root"]
        path = robust_root.with_name(robust_root.name + ".a3review") / "review_manifest.json"
        if not path.is_file():
            return {}, path
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise SemanticExperimentError(f"review manifest is invalid: {path}")
        return value, path

    def build_review(self) -> Path:
        review_settings = self.configuration.settings.get("reviewed_export", {})
        source_variant = str(review_settings.get("source_variant", SEMANTIC_EXPERIMENT_PARAM_BUILD_REVIEW_SOURCE_VARIANT))
        source_root = self.configuration.paths.output_root / str(
            self.configuration.settings["variants"][source_variant]
        )
        if not (source_root / "manifests" / "dataset_manifest.json").is_file():
            self._export_projection_variant(source_variant)
        full_document = json.loads(
            (source_root / "manifests" / "full_images.json").read_text(encoding="utf-8")
        )
        rows_by_bridge: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in full_document["images"]:
            rows_by_bridge[str(row["bridge_id"])].append(row)
        h_root = self.configuration.paths.output_root / str(
            self.configuration.settings["variants"]["H"]
        )
        package_records: list[dict[str, Any]] = []
        for bridge in (item for item in self.configuration.bridges if item.split == "train"):
            context = self._train_context(bridge)
            package = h_root / "review" / bridge.bridge_id
            assignments: list[dict[str, Any]] = []
            candidate_destination = package / "metadata" / "container" / "checkpoints" / "candidate_learnability"
            source_destination = package / "metadata" / "container" / "checkpoints" / "source_learnability"
            candidate_destination.mkdir(parents=True, exist_ok=True)
            source_destination.mkdir(parents=True, exist_ok=True)
            spatial_root: Path = context["spatial_root"]
            for path in sorted((spatial_root / "checkpoints" / "source_learnability").glob("*.json")):
                _link_or_copy(path, source_destination / path.name)
            wanted_cameras: set[str] = set()
            for image in sorted(rows_by_bridge[bridge.bridge_id], key=lambda item: item["camera_id"]):
                camera_id = str(image["camera_id"])
                wanted_cameras.add(camera_id)
                label_lines: list[str] = []
                label_records: list[dict[str, Any]] = []
                for observation in image["observations"]:
                    if observation["observation_kind"] == "source":
                        components = [observation["normalized_vertices"]]
                    else:
                        components = _normalized_contours(
                            decode_binary_mask(observation["annotation_mask_rle"])
                        )
                    for component_index, component in enumerate(components):
                        if len(component) < SEMANTIC_EXPERIMENT_BUILD_REVIEW_LEN_COMPONENT_THRESHOLD:
                            continue
                        label_lines.append(
                            "0 " + " ".join(f"{float(value):.8f}" for point in component for value in point)
                        )
                        label_records.append(
                            {
                                "row_index": len(label_lines) - 1,
                                "region_id": observation["region_id"],
                                "component_id": observation.get("component_id", component_index),
                                "visibility_basis": (
                                    "human_authored_source_annotation"
                                    if observation["observation_kind"] == "source"
                                    else "verified_projected_annotation_mask"
                                ),
                                "decision": observation.get("decision", {"status": "accepted"}),
                            }
                        )
                label_path = package / "labels" / f"{camera_id}.txt"
                metadata_path = package / "metadata" / "images" / f"{camera_id}.json"
                _write_text_verified(label_path, "".join(f"{line}\n" for line in label_lines))
                atomic_write_json(
                    metadata_path,
                    {
                        "schema_version": "approach3_semantic_review_image_v1",
                        "camera_id": camera_id,
                        "assignment": "main",
                        "label_rows": label_records,
                    },
                )
                assignments.append(
                    {
                        "camera_id": camera_id,
                        "assignment": "main",
                        "training_eligible": False,
                        "image_file": "external_camera_registry",
                        "label_file": label_path.relative_to(package).as_posix(),
                        "metadata_file": metadata_path.relative_to(package).as_posix(),
                        "row_count": len(label_lines),
                        "unresolved_count": 0,
                    }
                )
                source_checkpoint = (
                    spatial_root / "checkpoints" / "candidate_learnability" / f"{camera_id}.json"
                )
                _link_or_copy(source_checkpoint, candidate_destination / source_checkpoint.name)
            for name in ("learnability_settings.json", "spatial_quality_changes.json"):
                source = spatial_root / name
                if source.is_file():
                    _link_or_copy(source, package / "metadata" / "container" / name)
            manifest = {
                "schema_version": "approach3_learnability_dataset_manifest_v2",
                "run_name": spatial_root.name,
                "parent_run": context["robust_root"].name,
                "model_head": {"name": "p3", "stride_px": SEMANTIC_EXPERIMENT_DEFAULT_STRIDE_PX},
                "class_ids": [0],
                "label_enlargement_factor": 1.0,
                "assignments": assignments,
                "counts": {"main": len(assignments)},
                "parent_references": {
                    "input_manifest": {
                        "path": str(context["fast_root"] / "input_manifest.json"),
                        "sha256": sha256_file(context["fast_root"] / "input_manifest.json"),
                    },
                    "robust_summary": {
                        "path": str(context["robust_root"] / "summary.json"),
                        "sha256": sha256_file(context["robust_root"] / "summary.json"),
                    },
                },
                "review_contract": {
                    "physical_outline": "solid",
                    "suggested_restriction": "dashed",
                    "actions": [
                        "apply_restriction",
                        "keep_physical",
                        "reject",
                        "suppress_observation_choose_alternate",
                        "merge_supersede",
                    ],
                    "append_only": True,
                },
            }
            manifest_path = package / "metadata" / "approach3_learnability_dataset_manifest.json"
            atomic_write_json(manifest_path, manifest)
            viewer_file = package / "viewer.local.yaml"
            _write_text_verified(viewer_file, f"final_dataset_root: {package.as_posix()}\n")
            launcher = package / "Open-Reviewer.cmd"
            command = (
                "@echo off\r\n"
                "powershell.exe -NoProfile -ExecutionPolicy Bypass -File "
                f'"{(repository_root() / "Start-AnnotationReprojection-Reviewer.ps1").as_posix()}" '
                f'-Project "{bridge.site_folder}" '
                f'-RunName "{context["robust_root"].name}" '
                f'-ViewerConfig "{viewer_file.as_posix()}"\r\n'
            )
            _write_text_verified(launcher, command)
            package_records.append(
                {
                    "bridge_id": bridge.bridge_id,
                    "manifest": manifest_path.relative_to(h_root).as_posix(),
                    "viewer_config": viewer_file.relative_to(h_root).as_posix(),
                    "launcher": launcher.relative_to(h_root).as_posix(),
                    "camera_count": len(assignments),
                }
            )
        index_path = h_root / "review_package.json"
        atomic_write_json(
            index_path,
            {
                "schema_version": "approach3_semantic_review_package_v1",
                "source_variant": source_variant,
                "source_regime_id": self.configuration.settings.get(
                    "regime_ids", {}
                ).get(source_variant, source_variant),
                "require_terminal_review": bool(
                    review_settings.get("require_terminal_review", SEMANTIC_EXPERIMENT_DEFAULT_REQUIRE_TERMINAL_REVIEW)
                ),
                "backfill": bool(review_settings.get("backfill", SEMANTIC_EXPERIMENT_DEFAULT_BACKFILL)),
                "experiment_evidence_sha256": sha256_file(self.evidence_path),
                "packages": package_records,
            },
        )
        return index_path

    @property
    def reviewed_selections_path(self) -> Path:
        return self.root / "semantic_reviewed_camera_selections.json"

    def _build_reviewed_selections(self) -> Path:
        if not self.selections_path.is_file():
            self.build_selections()
        base = json.loads(self.selections_path.read_text(encoding="utf-8"))
        review_settings = self.configuration.settings.get("reviewed_export", {})
        nomination_key = str(review_settings.get("nomination_key", "I"))
        require_terminal_review = bool(
            review_settings.get("require_terminal_review", SEMANTIC_EXPERIMENT_DEFAULT_REQUIRE_TERMINAL_REVIEW)
        )
        backfill = bool(review_settings.get("backfill", SEMANTIC_EXPERIMENT_DEFAULT_BACKFILL))
        bridges: dict[str, Any] = {}
        review_hashes: list[dict[str, Any]] = []
        for bridge in (item for item in self.configuration.bridges if item.split == "train"):
            context = self._train_context(bridge)
            review, review_path = self._review_document(context)
            if require_terminal_review and not review_path.is_file():
                raise SemanticExperimentError(
                    f"P4 review manifest is missing for {bridge.bridge_id}: {review_path}"
                )
            base_nominations = base["bridges"][bridge.bridge_id]["nominations"].get(
                nomination_key
            )
            if not isinstance(base_nominations, dict):
                raise SemanticExperimentError(
                    f"selection manifest has no {nomination_key} nominations for {bridge.bridge_id}"
                )
            nominations, proposal_decisions = _exact_reviewed_nominations(
                base_nominations,
                review,
                require_terminal_review=require_terminal_review,
                backfill=backfill,
            )
            projection_configuration_sha256 = self.configuration.settings_sha256
            for decision in proposal_decisions:
                decision["projection_configuration_sha256"] = (
                    projection_configuration_sha256
                )
                decision["review_manifest_sha256"] = (
                    sha256_file(review_path) if review_path.is_file() else None
                )
            bridges[bridge.bridge_id] = {
                "nominations": nominations,
                "proposal_decisions": proposal_decisions,
                "selected_camera_ids": sorted(
                    {camera for values in nominations.values() for camera in values}
                ),
                "review_manifest": str(review_path),
                "review_manifest_sha256": sha256_file(review_path) if review_path.is_file() else None,
            }
            review_hashes.append(
                {
                    "bridge_id": bridge.bridge_id,
                    "sha256": sha256_file(review_path) if review_path.is_file() else None,
                }
            )
        atomic_write_json(
            self.reviewed_selections_path,
            {
                "schema_version": "annotation_reprojection_reviewed_p4_selections_v1",
                "source_nomination_key": nomination_key,
                "source_regime_id": self.configuration.settings.get(
                    "regime_ids", {}
                ).get("I", "P4-auto"),
                "reviewed_regime_id": self.configuration.settings.get(
                    "regime_ids", {}
                ).get("H", "P4-reviewed"),
                "require_terminal_review": require_terminal_review,
                "backfill": backfill,
                "base_selection_sha256": sha256_file(self.selections_path),
                "projection_configuration_sha256": self.configuration.settings_sha256,
                "quality_configuration_sha256": sha256_file(
                    self.configuration.quality_file
                ),
                "policy_configuration_sha256": sha256_file(
                    self.configuration.policy_file
                ),
                "review_hashes": review_hashes,
                "bridges": bridges,
            },
        )
        return self.reviewed_selections_path

    def export_reviewed(self) -> Path:
        self._build_reviewed_selections()
        return self._export_projection_variant("H")

    @staticmethod
    def _dataset_mask_values(root: Path) -> set[int]:
        values: set[int] = set()
        for path in sorted((root / "masks").rglob("*.png")):
            mask = _read_png_mask(path)
            if mask.ndim != 2 or mask.dtype != np.uint8:
                raise SemanticExperimentError(f"semantic mask is not uint8 single-channel: {path}")
            values.update(map(int, np.unique(mask)))
        return values

    @staticmethod
    def _split_hashes(root: Path, split: str) -> list[tuple[str, str]]:
        result: list[tuple[str, str]] = []
        for path in sorted((root / "masks" / split).glob("*.png"), key=lambda item: item.name.casefold()):
            result.append((path.name, sha256_file(path)))
        return result

    def validate(self) -> Path:
        evidence = self._evidence()
        failures: list[str] = []
        checks: list[dict[str, Any]] = []

        def check(name: str, passed: bool, detail: Any) -> None:
            checks.append({"name": name, "passed": bool(passed), "detail": detail})
            if not passed:
                failures.append(name)

        current_tree = _source_tree_manifest(repository_root())
        check(
            "source_tree_matches_frozen_evidence",
            current_tree["sha256"] == evidence["source_tree"]["sha256"],
            current_tree["sha256"],
        )
        inventory_by_bridge = {item["bridge_id"]: item for item in evidence["human_inventory"]}
        frozen_inputs = {item["bridge_id"]: item for item in evidence["bridge_inputs"]}
        class0_total = 0
        reusable_total = 0
        explicit_failures = 0
        for bridge in self.configuration.bridges:
            frozen = inventory_by_bridge[bridge.bridge_id]
            current = _human_polygons(
                bridge,
                self.configuration.paths.human_raw_root,
                self.configuration.paths.projection_processing_root,
            )
            class0 = sum(item.class_id == 0 for item in current)
            class0_total += class0 if bridge.split == "train" else 0
            check(
                f"raw_inventory_{bridge.bridge_id}",
                class0 == int(frozen["class0_polygon_count"])
                and sum(item.class_id == 1 for item in current)
                == int(frozen["class1_polygon_count"]),
                {"class0": class0, "class1": sum(item.class_id == 1 for item in current)},
            )
            for raw in frozen["label_file_hashes"] + frozen["image_file_hashes"]:
                root = (
                    self.configuration.paths.projection_processing_root
                    if raw.get("root") == "projection_processing"
                    else self.configuration.paths.human_raw_root
                )
                path = root / raw["path"]
                if not path.is_file() or sha256_file(path) != raw["sha256"]:
                    failures.append(f"raw_hash:{raw['path']}")
            if bridge.split == "train":
                context = self._train_context(bridge)
                frozen_input = frozen_inputs[bridge.bridge_id]
                current_input_hashes = {
                    "robust_run_manifest_sha256": sha256_file(
                        context["robust_root"] / "run_manifest.json"
                    ),
                    "robust_summary_sha256": sha256_file(
                        context["robust_root"] / "summary.json"
                    ),
                    "input_manifest_sha256": sha256_file(
                        context["fast_root"] / "input_manifest.json"
                    ),
                    "implicit_surface_evidence_manifest_sha256": sha256_file(
                        context["fast_root"]
                        / "checkpoints"
                        / "implicit_surface_evidence.manifest.json"
                    ),
                    "candidate_store_manifest_sha256": sha256_file(
                        context["fast_root"] / "checkpoints" / "candidate_store.manifest.json"
                    ),
                    "filtered_surface_evidence_manifest_sha256": sha256_file(
                        context["robust_root"]
                        / "checkpoints"
                        / "filtered_surface_evidence.manifest.json"
                    ),
                    "candidate_delta_manifest_sha256": sha256_file(
                        context["robust_root"]
                        / "checkpoints"
                        / "candidate_delta_v3.manifest.json"
                    ),
                    "camera_csv_sha256": sha256_file(context["configuration"].paths.camera_csv),
                    "mesh_sha256": sha256_file(context["configuration"].paths.mesh_obj),
                    "paths_config_sha256": sha256_file(bridge.paths_config),
                    "pipeline_config_sha256": sha256_file(bridge.pipeline_config),
                }
                changed = sorted(
                    key
                    for key, value in current_input_hashes.items()
                    if frozen_input.get(key) != value
                )
                check(f"projection_checkpoint_hashes_{bridge.bridge_id}", not changed, changed)
                reusable = len(context["labels"])
                reusable_total += reusable
                explicit_failures += class0 - reusable
        expected_inventory = self.configuration.settings.get("inventory_expectations", {})
        expected_class0 = int(
            expected_inventory.get("training_class0_polygons", class0_total)
        )
        expected_reusable = int(
            expected_inventory.get("reusable_calibrated_projections", reusable_total)
        )
        expected_failures = int(
            expected_inventory.get("explicit_uncalibrated_polygons", explicit_failures)
        )
        check(
            "all_training_class0_represented",
            class0_total == expected_class0,
            {"actual": class0_total, "expected": expected_class0},
        )
        check(
            "reusable_surface_records",
            reusable_total == expected_reusable,
            {"actual": reusable_total, "expected": expected_reusable},
        )
        check(
            "explicit_uncalibrated_inputs",
            explicit_failures == expected_failures,
            {"actual": explicit_failures, "expected": expected_failures},
        )

        if self.selections_path.is_file():
            selections = json.loads(self.selections_path.read_text(encoding="utf-8"))
            nesting_failures: list[str] = []
            for bridge_id, bridge_values in selections.get("bridges", {}).items():
                nominations = bridge_values["nominations"]
                for region_id in bridge_values["rankings"]:
                    c = set(nominations["C"].get(region_id, []))
                    d = set(nominations["D"].get(region_id, []))
                    e = set(nominations["E"].get(region_id, []))
                    f = set(nominations["F"].get(region_id, []))
                    if not (c <= d <= e <= f):
                        nesting_failures.append(f"{bridge_id}:{region_id}")
            check("nested_camera_nominations", not nesting_failures, nesting_failures[:20])

        exported: dict[str, Path] = {}
        for variant in ("A2", "C", "D", "E", "F", "G", "H", "I"):
            root = self.configuration.paths.output_root / str(
                self.configuration.settings["variants"][variant]
            )
            if (root / "manifests" / "dataset_manifest.json").is_file():
                exported[variant] = root
                allowed = (
                    {0, 1, 255}
                    if variant in {"A2", "G", "H", "I"}
                    else {0, 1}
                )
                actual = self._dataset_mask_values(root)
                check(f"semantic_values_{variant}", actual <= allowed, sorted(actual))

        if exported:
            reference = next(iter(exported.values()))
            valid_reference = self._split_hashes(reference, "valid")
            test_reference = self._split_hashes(reference, "test")
            for variant, root in exported.items():
                check(
                    f"common_validation_{variant}",
                    self._split_hashes(root, "valid") == valid_reference,
                    len(valid_reference),
                )
                check(
                    f"common_test_{variant}",
                    self._split_hashes(root, "test") == test_reference,
                    len(test_reference),
                )
        if "C" in exported and "G" in exported:
            c_rows = {
                row["tile_id"]: row
                for row in csv.DictReader(
                    (exported["C"] / "manifests" / "train_tiles.csv").open(
                        "r", encoding="utf-8", newline=""
                    )
                )
            }
            g_rows = {
                row["tile_id"]: row
                for row in csv.DictReader(
                    (exported["G"] / "manifests" / "train_tiles.csv").open(
                        "r", encoding="utf-8", newline=""
                    )
                )
            }
            check("g_tile_list_equals_c", set(c_rows) == set(g_rows), [len(c_rows), len(g_rows)])
            invalid_g: list[str] = []
            for tile_id in sorted(set(c_rows) & set(g_rows)):
                c_mask = _read_png_mask(exported["C"] / c_rows[tile_id]["mask_file"])
                g_mask = _read_png_mask(exported["G"] / g_rows[tile_id]["mask_file"])
                if not np.array_equal(c_mask == 1, g_mask == 1):
                    invalid_g.append(tile_id)
                    continue
                difference = c_mask != g_mask
                if np.any(difference & ~((c_mask == 0) & (g_mask == 255))):
                    invalid_g.append(tile_id)
            check("g_only_changes_background_to_ignore", not invalid_g, invalid_g[:20])

        report = {
            "schema_version": (
                "annotation_reprojection_semantic_experiment_validation_v1"
            ),
            "experiment_evidence_sha256": sha256_file(self.evidence_path),
            "checks": checks,
            "failures": sorted(set(failures)),
            "valid": not failures,
            "validation_scope": "exported_dataset",
        }
        path = self.root / "validation_report.json"
        atomic_write_json(path, report)
        if failures:
            raise SemanticExperimentError(
                f"semantic experiment validation failed ({len(set(failures))} checks); see {path}"
            )
        return path

    def status(self) -> dict[str, Any]:
        variants: dict[str, Any] = {}
        for key, directory in self.configuration.settings["variants"].items():
            root = self.configuration.paths.output_root / str(directory)
            manifest = root / "manifests" / "dataset_manifest.json"
            variants[key] = {
                "complete": manifest.is_file(),
                "path": str(root),
                "manifest_sha256": sha256_file(manifest) if manifest.is_file() else None,
            }
        return {
            "schema_version": "annotation_reprojection_semantic_experiment_status_v1",
            "evidence_complete": self.evidence_path.is_file(),
            "evidence_path": str(self.evidence_path),
            "selections_complete": self.selections_path.is_file(),
            "projection_evaluation_complete": (
                self.configuration.paths.output_root
                / str(self.configuration.settings["variants"]["B"])
                / "summary.json"
            ).is_file(),
            "variants": variants,
        }
