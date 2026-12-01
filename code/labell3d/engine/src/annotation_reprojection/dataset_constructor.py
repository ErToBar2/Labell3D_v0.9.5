from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Iterator

import cv2
import numpy as np
import yaml
from PIL import Image
from shapely.geometry import Polygon

from .config import is_within, load_configuration, repository_root
from .hashing import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_sha256,
    sha256_bytes,
    sha256_file,
)
from .human_plus_4_nr import (
    Bridge,
    _atomic_png,
    _atomic_text,
    _bridge_spec,
    _canonical_groups,
    _axis_cover,
    _clamp_origin,
    _connected_masks,
    _human_polygons,
    _payload,
    _polygon_mask,
    _read_yaml,
    _resolved,
    _tile_component_is_learnable,
    _write_csv,
    adaptive_tile_origins,
)
from .inputs import load_cameras
from .rle import decode_binary_mask, decode_binary_mask_roi
from .semantic_experiment import HumanPolygon, _quality_score
from .vectorization import vectorize_mask_p3
from .metrics import transverse_width_p20

# Sampling and execution defaults.
DATASET_CONSTRUCTOR_PARAM_VALIDATE_OPTIMIZER_EQUIVALENCE_OPTIMIZED_RATE = 1e-09
DATASET_CONSTRUCTOR_PARAM_VARIANT_SOURCE_QUALITY = 'always_foreground'
DATASET_CONSTRUCTOR_PARAM_VARIANT_SPATIAL_RESTRICTIONS = 'physical'
DATASET_CONSTRUCTOR_PARAM_VARIANT_TILE_FRAGMENT_POLICY = 'ignore_255'


# Module parameters. Explicit configuration overrides take precedence.
DATASET_CONSTRUCTOR_VECTORIZE_PREPARED_COMPONENT_PADDING_SETTING = 3
DATASET_CONSTRUCTOR_DEFAULT_TARGET_NOMINATIONS = 0
DATASET_CONSTRUCTOR_VALID_POLYGON_LEN_UNIQUE_THRESHOLD = 3
DATASET_CONSTRUCTOR_DEFAULT_RESUME = False
DATASET_CONSTRUCTOR_DEFAULT_WORKERS = 10
DATASET_CONSTRUCTOR_DEFAULT_MAXIMUM_IN_FLIGHT = 20
DATASET_CONSTRUCTOR_DEFAULT_STARTS_WITH = 0
DATASET_CONSTRUCTOR_VALID_POLYGON_LEN_VALUES_THRESHOLD = 3
DATASET_CONSTRUCTOR_DEFAULT_CONNECTIVITY = 8
DATASET_CONSTRUCTOR_DEFAULT_MINIMUM_P3_IOU = 0.995
DATASET_CONSTRUCTOR_DEFAULT_MINIMUM_NATIVE_IOU = 0.95
DATASET_CONSTRUCTOR_DEFAULT_MAXIMUM_BOUNDARY_P95_PX = 8.0
DATASET_CONSTRUCTOR_DEFAULT_MAXIMUM_VERTICES = 64
DATASET_CONSTRUCTOR_FIXED_GRID_ORIGINS_WIDTH_HEIGHT_TW_TH_THRESHOLD = 5280
DATASET_CONSTRUCTOR_FIXED_GRID_ORIGINS_WIDTH_HEIGHT_TW_TH_THRESHOLD_2 = 3956
DATASET_CONSTRUCTOR_FIXED_GRID_ORIGINS_WIDTH_HEIGHT_TW_TH_THRESHOLD_3 = 1216
DATASET_CONSTRUCTOR_FIXED_GRID_ORIGINS_WIDTH_HEIGHT_TW_TH_THRESHOLD_4 = 1120
DATASET_CONSTRUCTOR_DEFAULT_DECIMALS = 9
DATASET_CONSTRUCTOR_VALID_POLYGON_POLYGON_AREA_THRESHOLD = 1e-12
DATASET_CONSTRUCTOR_DEFAULT_NATIVE_IOU = 8
DATASET_CONSTRUCTOR_DEFAULT_P3_IOU = 8
DATASET_CONSTRUCTOR_DEFAULT_BOUNDARY_P95_PX = 8
DATASET_CONSTRUCTOR_DEFAULT_ELAPSED_SECONDS = 6
DATASET_CONSTRUCTOR_DEFAULT_CAMERA_UNITS_PER_SECOND = 6
DATASET_CONSTRUCTOR_GEOMETRIC_TARGET_RANKINGS_LOGICAL_PIXELS_THRESHOLD = 4.0
DATASET_CONSTRUCTOR_DEFAULT_WORKERS_2 = 1
DATASET_CONSTRUCTOR_DEFAULT_TOTAL = 6
DATASET_CONSTRUCTOR_DEFAULT_OBSERVED_LEGACY_CAMERA_UNITS_PER_SECOND = 6
DATASET_CONSTRUCTOR_DEFAULT_OBSERVED_SPEEDUP = 3
DATASET_CONSTRUCTOR_DEFAULT_ACCEPTED_PHYSICAL_FRACTION = 8
DATASET_CONSTRUCTOR_DEFAULT_SCORE = 8
DATASET_CONSTRUCTOR_DEFAULT_FULL_FRAME_MASK_AND_VISUAL_RAW_UPPER_BOUND_GIB = 3
DATASET_CONSTRUCTOR_DEFAULT_MEAN = 6
DATASET_CONSTRUCTOR_DEFAULT_MEDIAN = 6
DATASET_CONSTRUCTOR_DEFAULT_P95 = 6
DATASET_CONSTRUCTOR_DEFAULT_MAXIMUM = 6
DATASET_CONSTRUCTOR_DEFAULT_SOURCE_MASK_PIXELS = 0
DATASET_CONSTRUCTOR_DEFAULT_LABEL_MASK_IOU = 8
DATASET_CONSTRUCTOR_VALIDATE_LEN_FIELDS_THRESHOLD = 7
DATASET_CONSTRUCTOR_DEFAULT_P95_2 = 0.95
DATASET_CONSTRUCTOR_DEFAULT_FULL_FRAME_MASK_AND_VISUAL_RAW_UPPER_BOUND_GIB_2 = 1024
DATASET_CONSTRUCTOR_DEFAULT_SCORE_2 = 0.0
DATASET_CONSTRUCTOR_DEFAULT_ALL_MEANINGFUL_COMPONENTS_ACCEPTED = False
DATASET_CONSTRUCTOR_DEFAULT_ACCEPTED_PHYSICAL_FRACTION_2 = 0.0



CONFIG_SCHEMA = "annotation_reprojection_dataset_constructor_config_v1"
PATHS_SCHEMA = "annotation_reprojection_dataset_constructor_paths_v1"
MANIFEST_SCHEMA = "annotation_reprojection_dataset_manifest_v1"
LEGACY_VARIANT_NAMES = ("B1-H+3P-NF", "B2-H+3P", "B3-4P")


class DatasetConstructorError(RuntimeError):
    pass


@dataclass(frozen=True)
class ConstructorPaths:
    human_raw_root: Path
    projection_processing_root: Path
    output_parent: Path
    shared_tile_cache: Path


@dataclass(frozen=True)
class VariantPolicy:
    name: str
    output_folder: str
    source_selection: str
    source_quality: str
    target_nominations: int | str
    selection_group: str
    quality_screening: bool
    failed_quality_pixels: str
    projection_composition: str
    failed_pixels: str
    spatial_restrictions: str
    tile_fragment_policy: str


@dataclass(frozen=True)
class ConstructorConfiguration:
    paths: ConstructorPaths
    settings: dict[str, Any]
    bridges: tuple[Bridge, ...]
    variants: dict[str, VariantPolicy]
    settings_sha256: str
    config_file: Path
    paths_file: Path


@dataclass
class ComposedInstance:
    instance_id: str
    region_id: str | None
    source_region_id: str | None
    mask: np.ndarray | "RoiMask"
    source_kind: str
    score: float
    reason_codes: tuple[str, ...]
    normalized_vertices: tuple[tuple[float, float], ...] | None = None
    prepared_components: tuple["PreparedMaskComponent", ...] | None = None


@dataclass(frozen=True)
class RoiMask:
    image_shape: tuple[int, int]
    x: int
    y: int
    values: np.ndarray

    @property
    def width(self) -> int:
        return int(self.values.shape[1])

    @property
    def height(self) -> int:
        return int(self.values.shape[0])


@dataclass(frozen=True)
class PreparedMaskComponent:
    image_shape: tuple[int, int]
    x: int
    y: int
    values: np.ndarray
    pixels: int

    @property
    def width(self) -> int:
        return int(self.values.shape[1])

    @property
    def height(self) -> int:
        return int(self.values.shape[0])


@dataclass(frozen=True)
class CameraImageReference:
    image_path: Path
    width: int
    height: int
    calibration_status: str


@dataclass
class CameraComposition:
    image_path: Path
    foreground: np.ndarray
    ignore: np.ndarray
    physical: np.ndarray
    instances: list[ComposedInstance]
    observations: list[dict[str, Any]]
    format_failures: list[dict[str, Any]]
    training_eligible: bool
    eligibility_reasons: list[str]
    label_rows: list[str] | None = None
    vectorization: list[dict[str, Any]] | None = None
    foreground_components: tuple[PreparedMaskComponent, ...] | None = None


def _load_settings(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DatasetConstructorError(f"cannot read configuration {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetConstructorError(f"configuration must be an object: {path}")
    return value


def _variant(raw_name: str, raw: Any) -> VariantPolicy:
    if not isinstance(raw, dict):
        raise DatasetConstructorError(f"variant configuration must be an object: {raw_name}")
    raw_target_nominations = raw.get("target_nominations", DATASET_CONSTRUCTOR_DEFAULT_TARGET_NOMINATIONS)
    if (
        isinstance(raw_target_nominations, str)
        and raw_target_nominations.casefold() == "all"
    ):
        target_nominations: int | str = "all"
    else:
        try:
            target_nominations = int(raw_target_nominations)
        except (TypeError, ValueError) as exc:
            raise DatasetConstructorError(
                f"target nominations must be a non-negative integer or 'all': {raw_name}"
            ) from exc
    legacy_composition = str(raw.get("projection_composition", "visibility_filtered"))
    raw_quality_screening = raw.get(
        "quality_screening", legacy_composition != "physical"
    )
    if not isinstance(raw_quality_screening, bool):
        raise DatasetConstructorError(
            f"quality_screening must be a boolean: {raw_name}"
        )
    failed_quality_pixels = str(
        raw.get("failed_quality_pixels", raw.get("failed_pixels", "ignore_255"))
    )
    policy = VariantPolicy(
        name=raw_name,
        output_folder=str(raw.get("output_folder", raw_name)),
        source_selection=str(raw.get("source_selection", "required")),
        source_quality=str(raw.get("source_quality", DATASET_CONSTRUCTOR_PARAM_VARIANT_SOURCE_QUALITY)),
        target_nominations=target_nominations,
        selection_group=str(raw.get("selection_group", raw_name)),
        quality_screening=raw_quality_screening,
        failed_quality_pixels=failed_quality_pixels,
        projection_composition=legacy_composition,
        failed_pixels=failed_quality_pixels,
        spatial_restrictions=str(raw.get("spatial_restrictions", DATASET_CONSTRUCTOR_PARAM_VARIANT_SPATIAL_RESTRICTIONS)),
        tile_fragment_policy=str(raw.get("tile_fragment_policy", DATASET_CONSTRUCTOR_PARAM_VARIANT_TILE_FRAGMENT_POLICY)),
    )
    if policy.source_selection not in {"required", "competitive", "excluded"}:
        raise DatasetConstructorError(f"unsupported source selection: {raw_name}")
    if policy.source_quality not in {"always_foreground", "visibility_filtered"}:
        raise DatasetConstructorError(f"unsupported source-quality policy: {raw_name}")
    if policy.projection_composition not in {
        "physical",
        "visibility_filtered",
        "source_only",
    }:
        raise DatasetConstructorError(f"unsupported projection composition: {raw_name}")
    if policy.failed_quality_pixels not in {
        "background",
        "ignore_255",
        "foreground",
        "omit",
        "exclude_image",
    }:
        raise DatasetConstructorError(f"unsupported failed-pixel policy: {raw_name}")
    if policy.spatial_restrictions not in {"physical", "safe_automatic", "reviewed"}:
        raise DatasetConstructorError(f"unsupported spatial policy: {raw_name}")
    if policy.tile_fragment_policy not in {"avoid_or_drop", "ignore_255", "keep_if_learnable"}:
        raise DatasetConstructorError(f"unsupported tile fragment policy: {raw_name}")
    if isinstance(policy.target_nominations, int) and policy.target_nominations < 0:
        raise DatasetConstructorError(f"target nominations must be non-negative: {raw_name}")
    if policy.projection_composition == "source_only" and policy.target_nominations != 0:
        raise DatasetConstructorError(
            f"source-only composition requires zero target nominations: {raw_name}"
        )
    return policy


def _select_nominations(
    ordered: list[dict[str, Any]], target_nominations: int | str
) -> list[dict[str, Any]]:
    """Apply a finite camera cap or retain every deterministically ranked candidate."""

    if target_nominations == "all":
        return ordered
    return ordered[:target_nominations]


def _below_nomination_cap(selected_count: int, target_nominations: int | str) -> bool:
    return target_nominations != "all" and selected_count < target_nominations


def load_constructor_configuration(
    *, config_file: Path | None = None, paths_file: Path | None = None
) -> ConstructorConfiguration:
    root = repository_root()
    config_path = (config_file or root / "configs" / "dataset_constructor.yaml").resolve(
        strict=True
    )
    paths_path = (
        paths_file or root / "configs" / "dataset_constructor.paths.local.yaml"
    ).resolve(strict=True)
    settings = _load_settings(config_path)
    paths_raw = _load_settings(paths_path)
    if settings.get("schema_version") != CONFIG_SCHEMA:
        raise DatasetConstructorError("unsupported dataset-constructor configuration schema")
    if paths_raw.get("schema_version") != PATHS_SCHEMA:
        raise DatasetConstructorError("unsupported dataset-constructor path schema")
    if int(settings.get("class_id", -1)) != 0:
        raise DatasetConstructorError("the initial dataset family is restricted to class 0")
    if settings.get("human_label_classes") != [0]:
        raise DatasetConstructorError("human input classes must be exactly [0]")
    if float(settings.get("label_enlargement_factor", 0.0)) != 1.0:
        raise DatasetConstructorError("dataset construction requires unchanged 1.0 labels")
    paths = ConstructorPaths(
        human_raw_root=_resolved(paths_path.parent, paths_raw.get("human_raw_root"), must_exist=True),
        projection_processing_root=_resolved(
            paths_path.parent, paths_raw.get("projection_processing_root"), must_exist=True
        ),
        output_parent=_resolved(paths_path.parent, paths_raw.get("output_parent"), must_exist=True),
        shared_tile_cache=_resolved(
            paths_path.parent, paths_raw.get("shared_tile_cache"), must_exist=False
        ),
    )
    bridge_values = settings.get("bridges")
    if not isinstance(bridge_values, list) or not bridge_values:
        raise DatasetConstructorError("at least one bridge is required")
    bridges: list[Bridge] = []
    for raw in bridge_values:
        if not isinstance(raw, dict):
            raise DatasetConstructorError("bridge configuration must be an object")
        site = str(raw.get("site_folder", ""))
        human = _resolved(config_path.parent, raw["human_labels"], must_exist=True) if raw.get("human_labels") else paths.human_raw_root / site / "labels_orig"
        mapping = _resolved(config_path.parent, raw["source_images"], must_exist=True) if raw.get("source_images") else paths.projection_processing_root / site / "3_Mapping" / "images"
        if not human.is_dir() or not mapping.is_dir():
            raise DatasetConstructorError(f"bridge source data is incomplete: {site}")
        paths_config = (root / str(raw["paths_config"])).resolve(strict=True)
        pipeline_config = (root / str(raw["pipeline_config"])).resolve(strict=True)
        if not raw.get("human_labels") and (not is_within(paths_config, root) or not is_within(pipeline_config, root)):
            raise DatasetConstructorError("bridge configuration escapes the repository")
        bridges.append(
            Bridge(
                bridge_id=str(raw["bridge_id"]),
                site_folder=site,
                paths_config=paths_config,
                pipeline_config=pipeline_config,
                spatial_run=str(raw["spatial_run"]),
                human_labels=human if raw.get("human_labels") else None,
                source_images=mapping if raw.get("source_images") else None,
            )
        )
    raw_variants = settings.get("variants")
    if not isinstance(raw_variants, dict):
        raise DatasetConstructorError("variants must be a mapping")
    variants = {name: _variant(name, value) for name, value in raw_variants.items()}
    if not variants:
        raise DatasetConstructorError("at least one dataset variant is required")
    group_contracts: dict[str, tuple[int | str, str, bool]] = {}
    for policy in variants.values():
        contract = (
            policy.target_nominations,
            policy.source_selection,
            policy.quality_screening,
        )
        previous = group_contracts.setdefault(policy.selection_group, contract)
        if previous != contract:
            raise DatasetConstructorError(
                "variants sharing a selection group must use the same nomination count, "
                "source-selection mode, and quality-screening state: "
                f"{policy.selection_group}"
            )
    diversity = str(settings.get("selection", {}).get("view_diversity", "none"))
    if diversity not in {"none", "flight"}:
        raise DatasetConstructorError(f"unsupported view-diversity policy: {diversity}")
    output_roots = [paths.output_parent / item.output_folder for item in variants.values()]
    if len({str(item).casefold() for item in output_roots}) != len(output_roots):
        raise DatasetConstructorError("variant output folders collide case-insensitively")
    for output_root in output_roots:
        for protected in (paths.human_raw_root, paths.projection_processing_root):
            if is_within(output_root, protected) or is_within(protected, output_root):
                raise DatasetConstructorError(
                    f"variant output overlaps a protected input: {output_root} / {protected}"
                )
    tiling = settings.get("tiling", {})
    for key in ("width", "height", "safe_margin_px", "stride_px"):
        if int(tiling.get(key, 0)) <= 0:
            raise DatasetConstructorError(f"invalid tiling value: {key}")
    return ConstructorConfiguration(
        paths=paths,
        settings=settings,
        bridges=tuple(bridges),
        variants=variants,
        settings_sha256=canonical_json_sha256(settings),
        config_file=config_path,
        paths_file=paths_path,
    )


def _rle_pixels(document: dict[str, Any] | None) -> int:
    if not isinstance(document, dict):
        return 0
    value = int(document.get("starts_with", DATASET_CONSTRUCTOR_DEFAULT_STARTS_WITH))
    total = 0
    for count in document.get("counts", []):
        if value:
            total += int(count)
        value = 1 - value
    return total


def _physical_rle(component: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("physical_mask_rle", "mask_rle"):
        value = component.get(key)
        if isinstance(value, dict):
            return value
    return None


def _physical_roi(
    component: dict[str, Any], image_shape: tuple[int, int]
) -> RoiMask | None:
    cached = component.get("_dataset_constructor_physical_roi")
    if isinstance(cached, RoiMask):
        return cached
    rle = _physical_rle(component)
    if rle is None:
        return None
    mask_values, encoded_shape, offset_xy = decode_binary_mask_roi(rle)
    if encoded_shape != image_shape:
        raise DatasetConstructorError(
            f"candidate mask dimensions differ: {encoded_shape} != {image_shape}"
        )
    value = RoiMask(
        image_shape=encoded_shape,
        x=int(offset_xy[0]),
        y=int(offset_xy[1]),
        values=mask_values,
    )
    component["_dataset_constructor_physical_roi"] = value
    return value


def _annotation_roi(
    component: dict[str, Any],
    image_shape: tuple[int, int],
    *,
    spatial_restrictions: str,
) -> RoiMask | None:
    """Return the exportable annotation subset for an accepted component.

    Physical visibility remains the audit truth. A safe automatic spatial
    restriction is used only when the enforced spatial stage explicitly says
    it was applied; audit-mode proposals must never silently alter a dataset.
    """

    physical = _physical_roi(component, image_shape)
    if physical is None or spatial_restrictions == "physical":
        return physical
    spatial = component.get("spatial_quality", {})
    use_restriction = bool(
        spatial_restrictions == "safe_automatic"
        and isinstance(spatial, dict)
        and spatial.get("applied") is True
    )
    if spatial_restrictions == "reviewed":
        use_restriction = bool(component.get("reviewed_restriction_applied"))
    if not use_restriction:
        return physical
    rle = component.get("annotation_mask_rle")
    if not isinstance(rle, dict):
        raise DatasetConstructorError(
            "an applied spatial restriction has no annotation_mask_rle"
        )
    cache_key = f"_dataset_constructor_annotation_roi_{spatial_restrictions}"
    cached = component.get(cache_key)
    if isinstance(cached, RoiMask):
        return cached
    values, encoded_shape, offset_xy = decode_binary_mask_roi(rle)
    if encoded_shape != image_shape:
        raise DatasetConstructorError(
            f"annotation mask dimensions differ: {encoded_shape} != {image_shape}"
        )
    value = RoiMask(
        image_shape=encoded_shape,
        x=int(offset_xy[0]),
        y=int(offset_xy[1]),
        values=values,
    )
    annotation_dense = np.zeros(image_shape, dtype=np.bool_)
    physical_dense = np.zeros(image_shape, dtype=np.bool_)
    _blit_or(annotation_dense, value)
    _blit_or(physical_dense, physical)
    if np.any(annotation_dense & ~physical_dense):
        raise DatasetConstructorError("annotation restriction exceeds physical visibility")
    component[cache_key] = value
    return value


def _annotation_rle(component: dict[str, Any], policy: VariantPolicy) -> dict[str, Any] | None:
    if policy.spatial_restrictions != "physical":
        spatial = component.get("spatial_quality")
        if isinstance(spatial, dict) and bool(spatial.get("applied")):
            value = component.get("annotation_mask_rle")
            if isinstance(value, dict):
                return value
    return _physical_rle(component)


def _bridge_output_id(bridge: Bridge) -> str:
    value = bridge.bridge_id.replace("BR-", "Br-")
    return value if value.startswith("Br-") else bridge.site_folder.split("-", 2)[0]


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetConstructorError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetConstructorError(f"JSON root is not an object: {path}")
    return value


def _bounded_ordered_map(
    function: Any,
    values: Iterable[Any],
    *,
    workers: int,
    maximum_in_flight: int,
) -> Iterator[Any]:
    iterator = iter(values)
    if workers <= 1:
        for value in iterator:
            yield function(value)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dataset-camera") as executor:
        pending: deque[Future[Any]] = deque()
        for _ in range(max(workers, maximum_in_flight)):
            try:
                pending.append(executor.submit(function, next(iterator)))
            except StopIteration:
                break
        while pending:
            yield pending.popleft().result()
            try:
                pending.append(executor.submit(function, next(iterator)))
            except StopIteration:
                pass


def _rgba_visual(mask: np.ndarray) -> bytes:
    values = np.asarray(mask, dtype=np.uint8)
    rgba = np.zeros((*values.shape, 4), dtype=np.uint8)
    rgba[values == 1] = (255, 45, 35, 255)
    rgba[values == 255] = (128, 128, 128, 128)
    stream = BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(stream, format="PNG", compress_level=6)
    return stream.getvalue()


def _atomic_visual(path: Path, mask: np.ndarray) -> None:
    data = _rgba_visual(mask)
    if path.is_file():
        if sha256_file(path) != sha256_bytes(data):
            raise DatasetConstructorError(f"completed visual differs: {path}")
        return
    atomic_write_bytes(path, data)


def _atomic_rgb_png(path: Path, image_rgb: np.ndarray) -> None:
    stream = BytesIO()
    Image.fromarray(np.asarray(image_rgb, dtype=np.uint8), mode="RGB").save(
        stream, format="PNG", compress_level=6
    )
    data = stream.getvalue()
    if path.is_file():
        if sha256_file(path) != sha256_bytes(data):
            raise DatasetConstructorError(f"completed RGB tile differs: {path}")
        return
    atomic_write_bytes(path, data)


def _link_generated(source: Path, destination: Path) -> None:
    source = source.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if destination.stat().st_size != source.stat().st_size or sha256_file(
            destination
        ) != sha256_file(source):
            raise DatasetConstructorError(f"completed generated image differs: {destination}")
        return
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        os.link(source, temporary)
    except OSError:
        temporary.write_bytes(source.read_bytes())
    os.replace(temporary, destination)


def _valid_polygon(vertices: Iterable[Iterable[float]]) -> bool:
    values = np.asarray(list(vertices), dtype=np.float64)
    if values.ndim != 2 or values.shape[1:] != (2,) or len(values) < DATASET_CONSTRUCTOR_VALID_POLYGON_LEN_VALUES_THRESHOLD:
        return False
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        return False
    unique = np.unique(np.round(values, decimals=DATASET_CONSTRUCTOR_DEFAULT_DECIMALS), axis=0)
    if len(unique) < DATASET_CONSTRUCTOR_VALID_POLYGON_LEN_UNIQUE_THRESHOLD:
        return False
    polygon = Polygon(values)
    return bool(polygon.is_valid and not polygon.is_empty and polygon.area > DATASET_CONSTRUCTOR_VALID_POLYGON_POLYGON_AREA_THRESHOLD)


def _row(vertices: Iterable[Iterable[float]]) -> str:
    values = np.asarray(list(vertices), dtype=np.float64)
    coordinates = " ".join(f"{value:.6f}" for value in values.reshape(-1))
    return f"0 {coordinates}"


def _roi_from_array(mask: np.ndarray) -> RoiMask | None:
    values = np.asarray(mask, dtype=np.bool_)
    if values.ndim != 2 or not values.any():
        return None
    points = cv2.findNonZero(values.view(np.uint8))
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    return RoiMask(
        image_shape=(int(values.shape[0]), int(values.shape[1])),
        x=int(x),
        y=int(y),
        values=values[y : y + height, x : x + width].copy(),
    )


def _as_roi(mask: np.ndarray | RoiMask) -> RoiMask | None:
    if isinstance(mask, RoiMask):
        return mask if mask.values.any() else None
    return _roi_from_array(mask)


def _blit_or(output: np.ndarray, mask: np.ndarray | RoiMask | PreparedMaskComponent) -> None:
    if isinstance(mask, PreparedMaskComponent):
        roi = RoiMask(mask.image_shape, mask.x, mask.y, mask.values)
    else:
        roi = _as_roi(mask)
    if roi is None:
        return
    output[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width] |= roi.values


def _prepare_components(mask: np.ndarray | RoiMask) -> tuple[PreparedMaskComponent, ...]:
    roi = _as_roi(mask)
    if roi is None:
        return ()
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        roi.values.view(np.uint8), connectivity=DATASET_CONSTRUCTOR_DEFAULT_CONNECTIVITY
    )
    # OpenCV assigns connected-component labels in first-seen raster order.
    # Cropping to the compact ROI (and using WithStats) may otherwise change
    # label IDs for pathological masks, so retain the legacy full-frame order
    # explicitly without allocating a full-frame component for each label.
    ordered_components: list[tuple[int, PreparedMaskComponent]] = []
    for label_id in range(1, count):
        left = int(stats[label_id, cv2.CC_STAT_LEFT])
        top = int(stats[label_id, cv2.CC_STAT_TOP])
        width = int(stats[label_id, cv2.CC_STAT_WIDTH])
        height = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        local = labels[top : top + height, left : left + width] == label_id
        first_local = int(np.flatnonzero(local)[0])
        first_y, first_x = divmod(first_local, width)
        first_global = (
            (roi.y + top + first_y) * int(roi.image_shape[1])
            + roi.x
            + left
            + first_x
        )
        ordered_components.append(
            (
                first_global,
                PreparedMaskComponent(
                image_shape=roi.image_shape,
                x=roi.x + left,
                y=roi.y + top,
                values=local,
                pixels=int(stats[label_id, cv2.CC_STAT_AREA]),
                ),
            )
        )
    return tuple(component for _first, component in sorted(ordered_components))


def _optimizer_metadata_semantic_view(document: dict[str, Any]) -> dict[str, Any]:
    """Remove only legacy scheduling-dependent CC numbering for comparison.

    The old 24-thread OpenCV path could assign different component indices to
    disconnected, unrepresentable fragments even though their masks, pixel
    counts, reasons, and every written artifact were identical.  Those indices
    are diagnostic list positions, not region/component identities.
    """

    normalized = json.loads(json.dumps(document))
    failures: list[dict[str, Any]] = []
    for value in normalized.get("format_failures", []):
        item = dict(value)
        item.pop("component_index", None)
        failures.append(item)
    normalized["format_failures"] = sorted(
        failures, key=lambda item: canonical_json_sha256(item)
    )
    for value in normalized.get("vectorization", []):
        instance_id = str(value.get("instance_id", ""))
        prefix, marker, suffix = instance_id.rpartition("__c")
        if marker and suffix.isdigit():
            # This suffix was the same scheduling-dependent label number. The
            # canonical region/camera prefix plus mask metrics remain stable.
            value["instance_id"] = prefix
    return normalized


def _resolve_camera_image(
    context: dict[str, Any],
    camera_id: str,
    human: list[HumanPolygon],
) -> CameraImageReference:
    """Resolve a calibrated target or an uncalibrated authored source image.

    Projection cameras must remain calibrated.  A human-authored source label,
    however, is still a valid 2D training observation when its camera was one
    of the explicitly inventoried calibration failures.  In that case only
    the immutable Mapping image is used; no camera geometry is fabricated.
    """

    camera = context["cameras"].get(camera_id)
    if camera is not None and camera.image_path is not None and camera.image_path.is_file():
        return CameraImageReference(
            image_path=camera.image_path,
            width=int(camera.width),
            height=int(camera.height),
            calibration_status="calibrated",
        )
    if not human:
        raise DatasetConstructorError(f"target camera is unavailable: {camera_id}")
    cache: dict[str, CameraImageReference] = context["source_image_references"]
    key = camera_id.casefold()
    cached = cache.get(key)
    if cached is not None:
        return cached
    image_path = context["mapping_images"].get(key)
    if image_path is None or not image_path.is_file():
        raise DatasetConstructorError(f"human source image is unavailable: {camera_id}")
    widths = {int(item.image_width) for item in human}
    heights = {int(item.image_height) for item in human}
    if len(widths) != 1 or len(heights) != 1:
        raise DatasetConstructorError(f"human source dimensions disagree: {camera_id}")
    width, height = next(iter(widths)), next(iter(heights))
    with Image.open(image_path) as opened:
        actual = tuple(map(int, opened.size))
    if actual != (width, height):
        raise DatasetConstructorError(
            f"human source dimensions differ from image: {camera_id}: "
            f"labels={(width, height)} image={actual}"
        )
    value = CameraImageReference(
        image_path=image_path,
        width=width,
        height=height,
        calibration_status="uncalibrated_source_only",
    )
    cache[key] = value
    return value


def _instance_components(instance: ComposedInstance) -> tuple[PreparedMaskComponent, ...]:
    if instance.prepared_components is None:
        instance.prepared_components = _prepare_components(instance.mask)
    return instance.prepared_components


def _union_roi_masks(
    masks: Iterable[np.ndarray | RoiMask], image_shape: tuple[int, int]
) -> RoiMask | None:
    rois = [roi for value in masks if (roi := _as_roi(value)) is not None]
    if not rois:
        return None
    x0 = min(item.x for item in rois)
    y0 = min(item.y for item in rois)
    x1 = max(item.x + item.width for item in rois)
    y1 = max(item.y + item.height for item in rois)
    union = np.zeros((y1 - y0, x1 - x0), dtype=np.bool_)
    for item in rois:
        ox, oy = item.x - x0, item.y - y0
        union[oy : oy + item.height, ox : ox + item.width] |= item.values
    return RoiMask(image_shape=image_shape, x=x0, y=y0, values=union)


def _vectorize_prepared_component(
    component: PreparedMaskComponent,
    *,
    image_shape: tuple[int, int],
    stride: int,
) -> tuple[tuple[tuple[float, float], ...], dict[str, Any]]:
    height, width = image_shape
    padding = DATASET_CONSTRUCTOR_VECTORIZE_PREPARED_COMPONENT_PADDING_SETTING
    left = min(padding, component.x)
    top = min(padding, component.y)
    right = min(padding, width - component.x - component.width)
    bottom = min(padding, height - component.y - component.height)
    local = np.pad(component.values, ((top, bottom), (left, right)), constant_values=False)
    x0 = component.x - left
    y0 = component.y - top
    vector = vectorize_mask_p3(
        local,
        stride_px=stride,
        minimum_p3_iou=DATASET_CONSTRUCTOR_DEFAULT_MINIMUM_P3_IOU,
        minimum_native_iou=DATASET_CONSTRUCTOR_DEFAULT_MINIMUM_NATIVE_IOU,
        maximum_boundary_p95_px=DATASET_CONSTRUCTOR_DEFAULT_MAXIMUM_BOUNDARY_P95_PX,
        maximum_vertices=DATASET_CONSTRUCTOR_DEFAULT_MAXIMUM_VERTICES,
        allow_hole_repair=False,
    )
    normalized = tuple(
        ((float(x) + x0) / float(width), (float(y) + y0) / float(height))
        for x, y in vector.pixel_vertices
    )
    if not _valid_polygon(normalized):
        raise ValueError("vectorizer returned an invalid normalized polygon")
    return normalized, {
        "pixels": int(component.pixels),
        "vertices": len(normalized),
        "method": vector.vectorization_method,
        "native_iou": round(float(vector.raster_iou), DATASET_CONSTRUCTOR_DEFAULT_NATIVE_IOU),
        "p3_iou": round(float(vector.p3_raster_iou), DATASET_CONSTRUCTOR_DEFAULT_P3_IOU),
        "boundary_p95_px": round(float(vector.boundary_p95_px), DATASET_CONSTRUCTOR_DEFAULT_BOUNDARY_P95_PX),
    }


def _vectorize_component(
    component: np.ndarray,
    *,
    image_shape: tuple[int, int],
    stride: int,
) -> tuple[tuple[tuple[float, float], ...], dict[str, Any]]:
    prepared = _prepare_components(component)
    if len(prepared) != 1:
        raise ValueError("empty component")
    return _vectorize_prepared_component(prepared[0], image_shape=image_shape, stride=stride)


def _rows_for_instances(
    instances: list[ComposedInstance],
    *,
    image_shape: tuple[int, int],
    stride: int,
    preserve_human_polygon: bool,
) -> tuple[list[str], list[ComposedInstance], np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[str] = []
    accepted: list[ComposedInstance] = []
    failed = np.zeros(image_shape, dtype=bool)
    diagnostics: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for instance in instances:
        if preserve_human_polygon and instance.source_kind == "human" and instance.normalized_vertices:
            if not _valid_polygon(instance.normalized_vertices):
                raise DatasetConstructorError(f"invalid human source polygon: {instance.instance_id}")
            rows.append(_row(instance.normalized_vertices))
            accepted.append(instance)
            diagnostics.append(
                {
                    "instance_id": instance.instance_id,
                    "method": "unchanged_human_source_polygon",
                    "vertices": len(instance.normalized_vertices),
                }
            )
            continue
        for component_index, component in enumerate(_instance_components(instance), 1):
            try:
                vertices, diagnostic = _vectorize_prepared_component(
                    component, image_shape=image_shape, stride=stride
                )
            except ValueError as exc:
                _blit_or(failed, component)
                failures.append(
                    {
                        "instance_id": instance.instance_id,
                        "component_index": component_index,
                        "pixels": int(component.pixels),
                        "reason_code": (
                            "nested_ring_not_yolo_representable"
                            if "nested ring" in str(exc).casefold()
                            else "absolute_format_unrepresentable"
                        ),
                        "detail": str(exc),
                    }
                )
                continue
            rows.append(_row(vertices))
            accepted.append(
                ComposedInstance(
                    instance_id=f"{instance.instance_id}__c{component_index}",
                    region_id=instance.region_id,
                    source_region_id=instance.source_region_id,
                    mask=RoiMask(component.image_shape, component.x, component.y, component.values),
                    source_kind=instance.source_kind,
                    score=instance.score,
                    reason_codes=instance.reason_codes,
                    prepared_components=(component,),
                )
            )
            diagnostics.append(
                {**diagnostic, "instance_id": instance.instance_id, "component_index": component_index}
            )
    return rows, accepted, failed, diagnostics, failures


def _rasterize_rows(rows: Iterable[str], shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    output = np.zeros(shape, dtype=bool)
    for row in rows:
        fields = row.split()
        coordinates = np.asarray(list(map(float, fields[1:])), dtype=np.float64).reshape(-1, 2)
        points = np.rint(coordinates * np.asarray([width, height])).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        cv2.fillPoly(output.view(np.uint8), [points], 1)
    return output


def _mask_fidelity(source: np.ndarray, candidate: np.ndarray) -> tuple[float, float, float]:
    intersection = int(np.count_nonzero(source & candidate))
    source_pixels = int(np.count_nonzero(source))
    candidate_pixels = int(np.count_nonzero(candidate))
    union = source_pixels + candidate_pixels - intersection
    return (
        intersection / max(1, union),
        intersection / max(1, candidate_pixels),
        intersection / max(1, source_pixels),
    )


def _union_masks(
    masks: Iterable[np.ndarray | RoiMask | PreparedMaskComponent], shape: tuple[int, int]
) -> np.ndarray:
    output = np.zeros(shape, dtype=bool)
    for mask in masks:
        _blit_or(output, mask)
    return output


def _prepared_seam_cost(
    component: PreparedMaskComponent,
    *,
    origin: int,
    tile: int,
    band: int,
    axis: int,
) -> int:
    length = component.image_shape[1] if axis == 1 else component.image_shape[0]
    total = 0
    for seam in (origin, origin + tile):
        if seam <= 0 or seam >= length:
            continue
        lo, hi = max(0, seam - band), min(length, seam + band + 1)
        if axis == 1:
            local_lo = max(0, lo - component.x)
            local_hi = min(component.width, hi - component.x)
            if local_lo < local_hi:
                total += int(np.count_nonzero(component.values[:, local_lo:local_hi]))
        else:
            local_lo = max(0, lo - component.y)
            local_hi = min(component.height, hi - component.y)
            if local_lo < local_hi:
                total += int(np.count_nonzero(component.values[local_lo:local_hi, :]))
    return total


def _refine_prepared_seam_origin(
    component: PreparedMaskComponent,
    preferred: int,
    *,
    tile: int,
    radius: int,
    band: int,
    axis: int,
) -> int:
    length = component.image_shape[1] if axis == 1 else component.image_shape[0]
    candidates = range(
        _clamp_origin(preferred - radius, length, tile),
        _clamp_origin(preferred + radius, length, tile) + 1,
        8,
    )
    return min(
        candidates,
        key=lambda value: (
            _prepared_seam_cost(
                component, origin=value, tile=tile, band=band, axis=axis
            ),
            abs(value - preferred),
            value,
        ),
    )


def fixed_grid_origins(image_shape: tuple[int, int], settings: dict[str, Any]) -> list[tuple[int, int]]:
    """Native-resolution, label-independent grid; exact submitted-paper origins at 5280x3956."""
    height, width = image_shape
    tw, th = int(settings["width"]), int(settings["height"])
    if width < tw or height < th:
        raise DatasetConstructorError("image is smaller than the configured native-resolution tile")
    if (width, height, tw, th) == (DATASET_CONSTRUCTOR_FIXED_GRID_ORIGINS_WIDTH_HEIGHT_TW_TH_THRESHOLD, DATASET_CONSTRUCTOR_FIXED_GRID_ORIGINS_WIDTH_HEIGHT_TW_TH_THRESHOLD_2, DATASET_CONSTRUCTOR_FIXED_GRID_ORIGINS_WIDTH_HEIGHT_TW_TH_THRESHOLD_3, DATASET_CONSTRUCTOR_FIXED_GRID_ORIGINS_WIDTH_HEIGHT_TW_TH_THRESHOLD_4):
        xs, ys = [0, 1016, 2032, 3048, 4064], [0, 945, 1891, 2836]
    else:
        # Generic calibrated inputs: same fixed, exhaustive, edge-anchored principle.
        def axis(length: int, tile: int) -> list[int]:
            n = max(1, math.ceil(length / tile))
            return [0] if n == 1 else [round(i * (length - tile) / (n - 1)) for i in range(n)]
        xs, ys = axis(width, tw), axis(height, th)
    return [(x, y) for y in ys for x in xs]


def _paper_export(settings: dict[str, Any]) -> bool:
    return settings.get("export_contract") == "paper_grid_manual_v1"


def _adaptive_tile_origins_prepared(
    components: Iterable[PreparedMaskComponent],
    image_shape: tuple[int, int],
    settings: dict[str, Any],
) -> list[tuple[int, int]]:
    height, width = image_shape
    tile_width = int(settings["width"])
    tile_height = int(settings["height"])
    if width < tile_width or height < tile_height:
        raise ValueError("image is smaller than the configured tile")
    margin = int(settings["safe_margin_px"])
    radius = int(settings["seam_search_radius_px"])
    band = int(settings["seam_band_px"])
    origins: set[tuple[int, int]] = set()
    for component in components:
        x_values = _axis_cover(
            component.x,
            component.x + component.width - 1,
            length=width,
            tile=tile_width,
            margin=margin,
        )
        y_values = _axis_cover(
            component.y,
            component.y + component.height - 1,
            length=height,
            tile=tile_height,
            margin=margin,
        )
        if len(x_values) > 1:
            x_values = [
                _refine_prepared_seam_origin(
                    component,
                    value,
                    tile=tile_width,
                    radius=radius,
                    band=band,
                    axis=1,
                )
                for value in x_values
            ]
        if len(y_values) > 1:
            y_values = [
                _refine_prepared_seam_origin(
                    component,
                    value,
                    tile=tile_height,
                    radius=radius,
                    band=band,
                    axis=0,
                )
                for value in y_values
            ]
        origins.update((x, y) for y in y_values for x in x_values)
    return sorted(origins, key=lambda item: (item[1], item[0]))


def _prepared_tile_fragment(
    component: PreparedMaskComponent,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
) -> tuple[np.ndarray, int, int] | None:
    ix0 = max(x, component.x)
    iy0 = max(y, component.y)
    ix1 = min(x + width, component.x + component.width)
    iy1 = min(y + height, component.y + component.height)
    if ix0 >= ix1 or iy0 >= iy1:
        return None
    values = component.values[
        iy0 - component.y : iy1 - component.y,
        ix0 - component.x : ix1 - component.x,
    ]
    return values, ix0, iy0


def _prepared_tile_fragment_is_learnable(
    component: PreparedMaskComponent,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    settings: dict[str, Any],
) -> tuple[bool, int]:
    fragment = _prepared_tile_fragment(component, x=x, y=y, width=width, height=height)
    if fragment is None:
        return False, 0
    values, global_x, global_y = fragment
    pixels = int(np.count_nonzero(values))
    if pixels < int(settings["minimum_fragment_pixels"]):
        return False, pixels
    stride = int(settings["stride_px"])
    # Reproduce the legacy full-tile INTER_AREA calculation exactly, including
    # uint8 rounding.  Merely counting cells with any foreground pixel is not
    # equivalent: a very sparse 8x8 cell rounds to zero in OpenCV.
    relative_x = global_x - x
    relative_y = global_y - y
    cell_x0 = relative_x // stride
    cell_y0 = relative_y // stride
    cell_x1 = (relative_x + values.shape[1] - 1) // stride
    cell_y1 = (relative_y + values.shape[0] - 1) // stride
    cell_columns = cell_x1 - cell_x0 + 1
    cell_rows = cell_y1 - cell_y0 + 1
    aligned = np.zeros((cell_rows * stride, cell_columns * stride), dtype=np.uint8)
    offset_x = relative_x - cell_x0 * stride
    offset_y = relative_y - cell_y0 * stride
    aligned[
        offset_y : offset_y + values.shape[0],
        offset_x : offset_x + values.shape[1],
    ] = values
    occupied = cv2.resize(
        aligned,
        (cell_columns, cell_rows),
        interpolation=cv2.INTER_AREA,
    )
    if int(np.count_nonzero(occupied)) < int(settings["minimum_occupied_p3_cells"]):
        return False, pixels
    return (
        transverse_width_p20(values) >= float(settings["minimum_transverse_width_px"]),
        pixels,
    )


class UniversalDatasetConstructor:
    def __init__(self, configuration: ConstructorConfiguration):
        self.configuration = configuration
        self._contexts: dict[str, dict[str, Any]] = {}
        self._inventory: dict[str, tuple[HumanPolygon, ...]] = {}
        self._selections: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] | None = None

    def _context(self, bridge: Bridge) -> dict[str, Any]:
        cached = self._contexts.get(bridge.bridge_id)
        if cached is not None:
            return cached
        loaded = load_configuration(
            paths_file=bridge.paths_config,
            pipeline_file=bridge.pipeline_config,
            policy_file=repository_root() / "configs" / "review_policy.yaml",
        )
        spatial_root = loaded.paths.run_root / bridge.spatial_run
        required = (
            spatial_root / "run_manifest.json",
            spatial_root / "summary.json",
            spatial_root / "hardened_exact_surface_overlap_groups.json",
            spatial_root / "checkpoints" / "candidate_learnability.manifest.json",
            spatial_root / "checkpoints" / "source_learnability.manifest.json",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise DatasetConstructorError(
                f"analytical checkpoints are incomplete for {bridge.site_folder}: {missing}"
            )
        spatial_manifest = _json(spatial_root / "run_manifest.json")
        quality_root = loaded.paths.run_root / str(spatial_manifest["base_effective_quality_run"])
        quality_manifest = _json(quality_root / "run_manifest.json")
        robust_root = loaded.paths.run_root / str(quality_manifest["parent_run"])
        robust_manifest = _json(robust_root / "run_manifest.json")
        fast_root = loaded.paths.run_root / str(robust_manifest["parent_run"])
        input_manifest_path = fast_root / "input_manifest.json"
        if not input_manifest_path.is_file():
            raise DatasetConstructorError(f"input manifest is missing: {input_manifest_path}")
        input_manifest = _json(input_manifest_path)
        labels = [item for item in input_manifest.get("labels", []) if int(item.get("class_id", -1)) == 0]
        aliases, groups = _canonical_groups(spatial_root)
        source_cameras: dict[str, set[str]] = defaultdict(set)
        for label in labels:
            region = str(label["region_id"])
            canonical = aliases.get(region, region)
            source_cameras[canonical].add(str(label["source_camera_id"]))
        for canonical, members in groups.items():
            for member in members:
                source_cameras[canonical].update(source_cameras.get(member, set()))
        cameras_list = load_cameras(loaded.paths.camera_csv, loaded.paths.image_root)
        camera_ids = [camera.camera_id.casefold() for camera in cameras_list]
        if len(camera_ids) != len(set(camera_ids)):
            raise DatasetConstructorError(
                f"camera identifiers collide case-insensitively: {bridge.site_folder}"
            )
        cameras = {camera.camera_id: camera for camera in cameras_list}
        mapping_images: dict[str, Path] = {}
        for path in sorted(
            (bridge.source_images or loaded.paths.mapping_gt_root / "images").glob("*"),
            key=lambda value: value.name.casefold(),
        ):
            if not path.is_file() or path.suffix.casefold() not in {".jpg", ".jpeg", ".png"}:
                continue
            key = path.stem.casefold()
            previous = mapping_images.setdefault(key, path)
            if previous != path:
                raise DatasetConstructorError(
                    f"Mapping images collide case-insensitively: {previous} / {path}"
                )
        candidate_root = spatial_root / "checkpoints" / "candidate_learnability"
        candidate_paths = {path.stem: path for path in candidate_root.glob("*.json")}
        source_records: dict[str, dict[str, Any]] = {}
        for path in (spatial_root / "checkpoints" / "source_learnability").glob("*.json"):
            record = _payload(path)
            source_records[str(record["region_id"])] = record
        checkpoint_hashes = {str(path.relative_to(spatial_root)): sha256_file(path) for path in required}
        checkpoint_hashes[str(input_manifest_path)] = sha256_file(input_manifest_path)
        context = {
            "loaded": loaded,
            "spatial_root": spatial_root,
            "aliases": aliases,
            "groups": groups,
            "labels": labels,
            "input_manifest": input_manifest,
            "source_cameras": source_cameras,
            "source_records": source_records,
            "cameras": cameras,
            "mapping_images": mapping_images,
            "source_image_references": {},
            "candidate_paths": candidate_paths,
            "checkpoint_hashes": checkpoint_hashes,
        }
        self._contexts[bridge.bridge_id] = context
        return context

    def _human_inventory(self, bridge: Bridge) -> tuple[HumanPolygon, ...]:
        cached = self._inventory.get(bridge.bridge_id)
        if cached is not None:
            return cached
        values = tuple(
            item
            for item in _human_polygons(
                _bridge_spec(bridge),
                self.configuration.paths.human_raw_root,
                self.configuration.paths.projection_processing_root,
            )
            if item.class_id == 0
        )
        if not values or any(item.class_id != 0 for item in values):
            raise DatasetConstructorError(f"class-0 inventory is invalid: {bridge.site_folder}")
        context = self._context(bridge)
        by_exact = {
            (
                str(item["source_camera_id"]),
                int(item["source_line_number"]),
                str(item["source_line_sha256"]),
            ): str(item["region_id"])
            for item in context["labels"]
        }
        by_hash: dict[tuple[str, str], list[str]] = defaultdict(list)
        for item in context["labels"]:
            by_hash[(str(item["source_camera_id"]), str(item["source_line_sha256"]))].append(
                str(item["region_id"])
            )
        region_by_observation: dict[str, str] = {}
        uncalibrated_cameras = {
            Path(str(item.get("relative_path", ""))).stem.casefold()
            for item in context["input_manifest"].get("uncalibrated_source_labels", [])
        }
        for polygon in values:
            key = (polygon.camera_id, polygon.source_line_number, polygon.source_line_sha256)
            region = by_exact.get(key)
            if region is None:
                fallback = by_hash.get((polygon.camera_id, polygon.source_line_sha256), [])
                if len(fallback) == 1:
                    region = fallback[0]
            if region is None and polygon.camera_id.casefold() in uncalibrated_cameras:
                region = f"a3_uncalibrated_{polygon.source_line_sha256[:32]}"
                context["source_records"][region] = {
                    "schema_version": "annotation_reprojection_uncalibrated_source_quality_v1",
                    "region_id": region,
                    "source_camera_id": polygon.camera_id,
                    "source_line_number": polygon.source_line_number,
                    "source_line_sha256": polygon.source_line_sha256,
                    "source_status": "source_quality_unavailable_uncalibrated_camera",
                    "reason_codes": ["missing_calibrated_camera", "source_quality_unavailable"],
                    "metrics": {},
                    "project_baseline": {},
                }
                context["source_cameras"][region].add(polygon.camera_id)
            if region is None:
                raise DatasetConstructorError(
                    "human source cannot be matched by camera, line number and hash: "
                    f"{bridge.site_folder}/{polygon.observation_id}"
                )
            region_by_observation[polygon.observation_id] = region
        context["region_by_observation"] = region_by_observation
        self._inventory[bridge.bridge_id] = values
        return values

    def _target_rankings(self, bridge: Bridge) -> dict[str, list[dict[str, Any]]]:
        context = self._context(bridge)
        aliases: dict[str, str] = context["aliases"]
        source_cameras: dict[str, set[str]] = context["source_cameras"]
        aggregated: dict[tuple[str, str], dict[str, Any]] = {}
        for camera_id, path in sorted(context["candidate_paths"].items()):
            target_camera = context["cameras"].get(camera_id)
            if (
                target_camera is None
                or target_camera.image_path is None
                or not target_camera.image_path.is_file()
            ):
                # An uncalibrated authored source may still be exported as 2D
                # ground truth, but it can never be a projected nomination.
                continue
            record = _payload(path)
            if not _paper_export(self.configuration.settings) and (
                record.get("camera_status") != "main_eligible"
                or record.get("unresolved_meaningful_components")
            ):
                continue
            for candidate in record.get("candidates", []):
                source_region = str(candidate.get("region_id", ""))
                canonical = aliases.get(source_region, source_region)
                if not canonical or camera_id in source_cameras.get(canonical, set()):
                    continue
                components = [
                    item for item in candidate.get("components", []) if _physical_rle(item) is not None
                ]
                accepted = [
                    item
                    for item in components
                    if item.get("decision", {}).get("status") == "accepted"
                ]
                if not accepted:
                    continue
                accepted_pixels = sum(_rle_pixels(_physical_rle(item)) for item in accepted)
                physical_pixels = sum(_rle_pixels(_physical_rle(item)) for item in components)
                weighted_score = sum(
                    _rle_pixels(_physical_rle(item))
                    * float(item.get("decision", {}).get("score", DATASET_CONSTRUCTOR_DEFAULT_SCORE_2))
                    for item in accepted
                ) / max(1, accepted_pixels)
                key = (canonical, camera_id)
                value = aggregated.setdefault(
                    key,
                    {
                        "camera_id": camera_id,
                        "score_numerator": 0.0,
                        "accepted_pixels": 0,
                        "physical_pixels": 0,
                        "all_accepted": True,
                        "source_region_ids": [],
                    },
                )
                value["score_numerator"] += weighted_score * accepted_pixels
                value["accepted_pixels"] += accepted_pixels
                value["physical_pixels"] += physical_pixels
                value["all_accepted"] = bool(value["all_accepted"] and len(accepted) == len(components))
                value["source_region_ids"].append(source_region)
        rankings: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for (canonical, _camera_id), value in aggregated.items():
            accepted_pixels = int(value["accepted_pixels"])
            physical_pixels = int(value["physical_pixels"])
            rankings[canonical].append(
                {
                    "camera_id": value["camera_id"],
                    "observation_kind": "projected",
                    "all_meaningful_components_accepted": bool(value["all_accepted"]),
                    "accepted_physical_fraction": round(
                        accepted_pixels / max(1, physical_pixels), DATASET_CONSTRUCTOR_DEFAULT_ACCEPTED_PHYSICAL_FRACTION
                    ),
                    "score": round(float(value["score_numerator"]) / max(1, accepted_pixels), DATASET_CONSTRUCTOR_DEFAULT_SCORE),
                    "accepted_pixels": accepted_pixels,
                    "physical_pixels": physical_pixels,
                    "source_region_ids": sorted(set(value["source_region_ids"])),
                }
            )
        for canonical in rankings:
            rankings[canonical].sort(
                key=lambda item: (
                    -int(item["all_meaningful_components_accepted"]),
                    -float(item["accepted_physical_fraction"]),
                    -float(item["score"]),
                    str(item["camera_id"]),
                )
            )
        return dict(rankings)

    def _geometric_target_rankings(
        self, bridge: Bridge
    ) -> dict[str, list[dict[str, Any]]]:
        """Rank every rasterizable target observation before quality screening.

        ``quality_metrics.csv`` contains one row per cached physical component.
        The logical visible-pixel value is repeated for sibling components, so
        it is first collapsed per source region/camera and only then summed for
        canonical regions.  These rows already passed the projection capture
        floors (at least 4 visible pixels and 1% visible surface); reading them
        avoids repeating geometry, occlusion, or image-quality computation.
        """

        context = self._context(bridge)
        aliases: dict[str, str] = context["aliases"]
        source_cameras: dict[str, set[str]] = context["source_cameras"]
        metrics_path = context["spatial_root"] / "quality_metrics.csv"
        if not metrics_path.is_file():
            raise DatasetConstructorError(
                f"quality metrics are missing: {metrics_path}"
            )

        per_source: dict[tuple[str, str, str], float] = {}
        with metrics_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {
                "scope",
                "camera_id",
                "region_id",
                "logical_visible_pixels__value",
            }
            if not required.issubset(reader.fieldnames or []):
                missing = sorted(required - set(reader.fieldnames or []))
                raise DatasetConstructorError(
                    f"quality metrics lack required columns {missing}: {metrics_path}"
                )
            for row in reader:
                if row.get("scope") != "target_component":
                    continue
                source_region = str(row.get("region_id", ""))
                camera_id = str(row.get("camera_id", ""))
                canonical = aliases.get(source_region, source_region)
                if (
                    not canonical
                    or not camera_id
                    or camera_id in source_cameras.get(canonical, set())
                ):
                    continue
                try:
                    logical_pixels = float(row["logical_visible_pixels__value"])
                except (TypeError, ValueError):
                    continue
                if logical_pixels < DATASET_CONSTRUCTOR_GEOMETRIC_TARGET_RANKINGS_LOGICAL_PIXELS_THRESHOLD:
                    # Defensive only: the cached target-component inventory is
                    # already thresholded by the fast projection stage.
                    continue
                key = (canonical, camera_id, source_region)
                per_source[key] = max(per_source.get(key, 0.0), logical_pixels)

        aggregated: dict[tuple[str, str], dict[str, Any]] = {}
        for (canonical, camera_id, source_region), logical_pixels in per_source.items():
            value = aggregated.setdefault(
                (canonical, camera_id),
                {"logical_pixels": 0.0, "source_region_ids": []},
            )
            value["logical_pixels"] += logical_pixels
            value["source_region_ids"].append(source_region)

        rankings: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for (canonical, camera_id), value in aggregated.items():
            pixels = int(round(float(value["logical_pixels"])))
            rankings[canonical].append(
                {
                    "camera_id": camera_id,
                    "observation_kind": "projected",
                    "all_meaningful_components_accepted": True,
                    "accepted_physical_fraction": 1.0,
                    "score": float(pixels),
                    "accepted_pixels": pixels,
                    "physical_pixels": pixels,
                    "source_region_ids": sorted(set(value["source_region_ids"])),
                    "selection_score_kind": "logical_visible_pixels_before_quality_screening",
                }
            )
        for canonical in rankings:
            rankings[canonical].sort(
                key=lambda item: (-float(item["score"]), str(item["camera_id"]))
            )
        return dict(rankings)

    def _source_rankings(self, bridge: Bridge) -> dict[str, list[dict[str, Any]]]:
        context = self._context(bridge)
        aliases: dict[str, str] = context["aliases"]
        values: dict[str, list[dict[str, Any]]] = defaultdict(list)
        quality_settings = self.configuration.settings.get("source_score", {})
        for label in context["labels"]:
            source_region = str(label["region_id"])
            record = context["source_records"].get(source_region)
            if record is None or record.get("source_status") != "trainable_source":
                continue
            score = _quality_score(
                record.get("metrics", {}), record.get("project_baseline", {}), quality_settings
            )
            canonical = aliases.get(source_region, source_region)
            values[canonical].append(
                {
                    "camera_id": str(label["source_camera_id"]),
                    "observation_kind": "source",
                    "all_meaningful_components_accepted": True,
                    "accepted_physical_fraction": 1.0,
                    "score": float(score),
                    "accepted_pixels": int(record.get("metrics", {}).get("source_mask_pixels", DATASET_CONSTRUCTOR_DEFAULT_SOURCE_MASK_PIXELS)),
                    "physical_pixels": int(record.get("metrics", {}).get("source_mask_pixels", DATASET_CONSTRUCTOR_DEFAULT_SOURCE_MASK_PIXELS)),
                    "source_region_ids": [source_region],
                }
            )
        return dict(values)

    def _selection_document(self) -> dict[str, Any]:
        if self._selections is not None:
            return self._selections
        bridges: dict[str, Any] = {}
        for bridge in self.configuration.bridges:
            target_quality_screened = self._target_rankings(bridge)
            target_geometric = self._geometric_target_rankings(bridge)
            source = self._source_rankings(bridge)
            selection_groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
            policies_by_group: dict[str, VariantPolicy] = {}
            for policy in self.configuration.variants.values():
                policies_by_group.setdefault(policy.selection_group, policy)
            for group_name, policy in sorted(policies_by_group.items()):
                target = (
                    target_quality_screened
                    if policy.quality_screening
                    else target_geometric
                )
                grouped: dict[str, list[dict[str, Any]]] = {}
                region_ids = set(target)
                if policy.source_selection == "competitive":
                    region_ids |= set(source)
                for region in sorted(region_ids):
                    candidates = list(target.get(region, []))
                    if policy.source_selection == "competitive":
                        candidates.extend(source.get(region, []))
                    per_camera: dict[str, dict[str, Any]] = {}
                    for item in candidates:
                        camera_id = str(item["camera_id"])
                        prior = per_camera.get(camera_id)
                        if prior is None or float(item["score"]) > float(prior["score"]):
                            per_camera[camera_id] = item
                    ordered = sorted(
                        per_camera.values(),
                        key=lambda item: (
                            -int(item.get("all_meaningful_components_accepted", DATASET_CONSTRUCTOR_DEFAULT_ALL_MEANINGFUL_COMPONENTS_ACCEPTED)),
                            -float(item.get("accepted_physical_fraction", DATASET_CONSTRUCTOR_DEFAULT_ACCEPTED_PHYSICAL_FRACTION_2)),
                            -float(item["score"]),
                            str(item["camera_id"]),
                        ),
                    )
                    if self.configuration.settings.get("selection", {}).get(
                        "view_diversity", "none"
                    ) == "flight":
                        cameras = context["cameras"]
                        first_by_flight: list[dict[str, Any]] = []
                        remaining: list[dict[str, Any]] = []
                        seen_flights: set[str] = set()
                        for item in ordered:
                            camera = cameras.get(str(item["camera_id"]))
                            flight = (
                                camera.image_path.parent.name.casefold()
                                if camera is not None and camera.image_path is not None
                                else "unknown"
                            )
                            if flight not in seen_flights:
                                seen_flights.add(flight)
                                first_by_flight.append(item)
                            else:
                                remaining.append(item)
                        ordered = [*first_by_flight, *remaining]
                    grouped[region] = _select_nominations(
                        ordered, policy.target_nominations
                    )
                selection_groups[group_name] = grouped
            bridges[bridge.bridge_id] = {
                "rankings": {
                    "target_quality_screened": target_quality_screened,
                    "target_geometric": target_geometric,
                    "source": source,
                },
                "selection_groups": selection_groups,
            }
        self._selections = {
            "schema_version": "annotation_reprojection_dataset_selections_v1",
            "settings_sha256": self.configuration.settings_sha256,
            "bridges": bridges,
        }
        return self._selections

    def plan(self) -> dict[str, Any]:
        selections = self._selection_document()
        bridge_rows: dict[str, Any] = {}
        total = 0
        for bridge in self.configuration.bridges:
            inventory = self._human_inventory(bridge)
            context = self._context(bridge)
            total += len(inventory)
            weak = sum(
                record.get("source_status") != "trainable_source"
                for record in context["source_records"].values()
            )
            groups = selections["bridges"][bridge.bridge_id]["selection_groups"]
            selected_cameras_by_variant: dict[str, set[str]] = {}
            shortages_by_variant: dict[str, int] = {}
            for name, policy in self.configuration.variants.items():
                selected = groups[policy.selection_group]
                cameras = {
                    str(item["camera_id"])
                    for values in selected.values()
                    for item in values
                }
                if policy.source_selection == "required":
                    cameras.update(item.camera_id for item in inventory)
                selected_cameras_by_variant[name] = cameras
                shortages_by_variant[name] = sum(
                    _below_nomination_cap(len(values), policy.target_nominations)
                    for values in selected.values()
                )
            weak_source_pixels = sum(
                int(record.get("metrics", {}).get("source_mask_pixels", DATASET_CONSTRUCTOR_DEFAULT_SOURCE_MASK_PIXELS))
                for record in context["source_records"].values()
                if record.get("source_status") != "trainable_source"
            )
            rejected_projection_pixels = 0
            quality_filtered_cameras = set().union(
                *(
                    selected_cameras_by_variant[name]
                    for name, policy in self.configuration.variants.items()
                    if policy.quality_screening
                ),
                set(),
            )
            for camera_id in sorted(quality_filtered_cameras):
                path = context["candidate_paths"].get(camera_id)
                if path is None:
                    continue
                record = _payload(path)
                for candidate in record.get("candidates", []):
                    for component in candidate.get("components", []):
                        if component.get("decision", {}).get("status") != "accepted":
                            rejected_projection_pixels += _rle_pixels(_physical_rle(component))
            full_frame_raw_bytes = 0
            all_selected_cameras = set().union(
                *selected_cameras_by_variant.values(), set()
            )
            for camera_id in all_selected_cameras:
                camera = context["cameras"].get(camera_id)
                if camera is not None:
                    # One byte for the semantic mask and four for RGBA visual.
                    full_frame_raw_bytes += int(camera.width) * int(camera.height) * 5
            bridge_rows[bridge.bridge_id] = {
                "site_folder": bridge.site_folder,
                "class0_source_polygons": len(inventory),
                "weak_source_polygons": weak,
                "canonical_regions": len(context["groups"]),
                "selected_images_by_variant": {
                    name: len(cameras)
                    for name, cameras in selected_cameras_by_variant.items()
                },
                "regions_below_nomination_cap_by_variant": shortages_by_variant,
                "expected_ignore_pixels_upper_bound": {
                    "weak_sources": weak_source_pixels,
                    "rejected_projected_components_in_b1_b2_images": rejected_projection_pixels,
                    "note": "overlap is not subtracted until image-centric composition",
                },
                "disk_estimate": {
                    "full_frame_mask_and_visual_raw_upper_bound_gib": round(
                        full_frame_raw_bytes / float(DATASET_CONSTRUCTOR_DEFAULT_FULL_FRAME_MASK_AND_VISUAL_RAW_UPPER_BOUND_GIB_2**DATASET_CONSTRUCTOR_DEFAULT_FULL_FRAME_MASK_AND_VISUAL_RAW_UPPER_BOUND_GIB), DATASET_CONSTRUCTOR_DEFAULT_FULL_FRAME_MASK_AND_VISUAL_RAW_UPPER_BOUND_GIB
                    ),
                    "compression_and_generated_tile_hardlinks_not_included": True,
                },
                "tile_estimate": {
                    "status": "upper_bound_from_selected_images",
                    "maximum_one_home_tile_per_selected_region_camera_by_variant": {
                        name: sum(len(values) for values in groups[policy.selection_group].values())
                        for name, policy in self.configuration.variants.items()
                    },
                },
            }
        expected = int(self.configuration.settings.get("inventory_expectations", {}).get("class0_polygons", total))
        if total != expected:
            raise DatasetConstructorError(
                f"class-0 inventory changed: expected {expected}, found {total}"
            )
        return {
            "schema_version": "annotation_reprojection_dataset_plan_v1",
            "read_only": True,
            "class0_source_polygons": total,
            "bridges": bridge_rows,
            "variants": list(self.configuration.variants),
            "full_frame_images_copied": False,
            "spatial_restrictions_applied": False,
        }

    def _human_by_camera(
        self, bridge: Bridge
    ) -> tuple[dict[str, list[HumanPolygon]], dict[str, str]]:
        context = self._context(bridge)
        inventory = self._human_inventory(bridge)
        by_camera: dict[str, list[HumanPolygon]] = defaultdict(list)
        for polygon in inventory:
            by_camera[polygon.camera_id].append(polygon)
        return dict(by_camera), context["region_by_observation"]

    def _selected_cameras(self, bridge: Bridge, policy: VariantPolicy) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
        selections = self._selection_document()["bridges"][bridge.bridge_id]["selection_groups"]
        human_by_camera, _ = self._human_by_camera(bridge)
        selected_values = selections[policy.selection_group]
        nominated = {str(item["camera_id"]) for values in selected_values.values() for item in values}
        if policy.source_selection == "required":
            nominated.update(human_by_camera)
        return sorted(nominated), selected_values

    def _compose_camera(
        self,
        *,
        bridge: Bridge,
        policy: VariantPolicy,
        camera_id: str,
        human: list[HumanPolygon],
        region_by_observation: dict[str, str],
        camera_record: dict[str, Any] | None = None,
    ) -> CameraComposition:
        context = self._context(bridge)
        image_reference = _resolve_camera_image(context, camera_id, human)
        height, width = image_reference.height, image_reference.width
        aliases: dict[str, str] = context["aliases"]
        source_cameras: dict[str, set[str]] = context["source_cameras"]
        selection_group = self._selection_document()["bridges"][bridge.bridge_id][
            "selection_groups"
        ][policy.selection_group]
        selected_projected = {
            canonical
            for canonical, values in selection_group.items()
            for item in values
            if str(item.get("camera_id")) == camera_id
            and item.get("observation_kind") == "projected"
        }
        foreground_by_region: dict[str, list[ComposedInstance]] = defaultdict(list)
        ignore = np.zeros((height, width), dtype=bool)
        physical = np.zeros((height, width), dtype=bool)
        observations: list[dict[str, Any]] = []
        human_canonical: set[str] = set()
        for polygon in human:
            source_region = region_by_observation[polygon.observation_id]
            canonical = aliases.get(source_region, source_region)
            human_canonical.add(canonical)
            record = context["source_records"].get(source_region)
            if record is None:
                raise DatasetConstructorError(f"source quality checkpoint is missing: {source_region}")
            mask = _polygon_mask(polygon.normalized_vertices, width, height)
            physical |= mask
            accepted = (
                policy.source_quality == "always_foreground"
                or record.get("source_status") == "trainable_source"
            )
            if accepted:
                foreground_by_region[canonical].append(
                    ComposedInstance(
                        instance_id=polygon.observation_id,
                        region_id=canonical,
                        source_region_id=source_region,
                        mask=mask,
                        source_kind="human",
                        score=1.0,
                        reason_codes=tuple(map(str, record.get("reason_codes", []))),
                        normalized_vertices=polygon.normalized_vertices,
                    )
                )
            else:
                ignore |= mask
            observations.append(
                {
                    "instance_id": polygon.observation_id,
                    "region_id": canonical,
                    "source_region_id": source_region,
                    "source_kind": "human",
                    "source_line_number": polygon.source_line_number,
                    "source_line_sha256": polygon.source_line_sha256,
                    "pipeline_status": record.get("source_status"),
                    "verdict": "foreground" if accepted else "ignore_255",
                    "reason_codes": record.get("reason_codes", []),
                }
            )
        candidate_path = context["candidate_paths"].get(camera_id)
        camera_complete = True
        eligibility_reasons: list[str] = []
        if candidate_path is not None and policy.projection_composition != "source_only":
            camera_record = camera_record if camera_record is not None else _payload(candidate_path)
            if camera_record.get("unresolved_meaningful_components"):
                if _paper_export(self.configuration.settings):
                    # A missing/alignment-uncertain projection may have no bounded
                    # footprint. Do not invent a negative region: ignore every
                    # nonforeground pixel, while retaining verified/manual labels.
                    ignore[:] = True
                    observations.append({"source_kind": "unresolved_frame_guard",
                        "verdict": "nonforeground_ignore_255",
                        "reason_codes": ["unresolved_projection_background_unverified"],
                        "unresolved": camera_record["unresolved_meaningful_components"]})
                else:
                    camera_complete = False
                    eligibility_reasons.append("unresolved_meaningful_projection")
            for candidate in camera_record.get("candidates", []):
                source_region = str(candidate.get("region_id", ""))
                canonical = aliases.get(source_region, source_region)
                if (
                    not canonical
                    or canonical in human_canonical
                    or camera_id in source_cameras.get(canonical, set())
                ):
                    continue
                for component in candidate.get("components", []):
                    physical_mask = _physical_roi(component, (height, width))
                    if physical_mask is None:
                        continue
                    _blit_or(physical, physical_mask)
                    decision = component.get("decision", {})
                    accepted = decision.get("status") == "accepted"
                    foreground = canonical in selected_projected and (
                        (not policy.quality_screening) or accepted
                    )
                    annotation_mask: RoiMask | None = None
                    if (
                        not foreground
                        and policy.failed_quality_pixels == "foreground"
                    ):
                        # Ex1-style ablation: promote exactly the footprint that
                        # the ordinary filtered policy would encode as unknown.
                        foreground = True
                        annotation_mask = physical_mask
                    if foreground:
                        annotation_mask = annotation_mask or _annotation_roi(
                            component,
                            (height, width),
                            spatial_restrictions=policy.spatial_restrictions,
                        )
                        if annotation_mask is None:
                            continue
                        if policy.failed_quality_pixels == "ignore_255":
                            physical_dense = np.zeros((height, width), dtype=np.bool_)
                            annotation_dense = np.zeros((height, width), dtype=np.bool_)
                            _blit_or(physical_dense, physical_mask)
                            _blit_or(annotation_dense, annotation_mask)
                            ignore |= physical_dense & ~annotation_dense
                        foreground_by_region[canonical].append(
                            ComposedInstance(
                                instance_id=f"{canonical}::{camera_id}::{component.get('component_id')}",
                                region_id=canonical,
                                source_region_id=source_region,
                                mask=annotation_mask,
                                source_kind="projected",
                                score=float(decision.get("score", DATASET_CONSTRUCTOR_DEFAULT_SCORE_2)),
                                reason_codes=tuple(map(str, decision.get("reason_codes", []))),
                            )
                        )
                    elif policy.failed_quality_pixels == "ignore_255":
                        _blit_or(ignore, physical_mask)
                    elif policy.failed_quality_pixels == "exclude_image":
                        camera_complete = False
                        eligibility_reasons.append("filtered_projection_requires_image_exclusion")
                    observations.append(
                        {
                            "instance_id": f"{canonical}::{camera_id}::{component.get('component_id')}",
                            "region_id": canonical,
                            "source_region_id": source_region,
                            "component_id": component.get("component_id"),
                            "source_kind": "projected",
                            "pipeline_status": decision.get("status"),
                            "verdict": "foreground" if foreground else (
                                "ignore_255"
                                if policy.failed_quality_pixels == "ignore_255"
                                else (
                                    "foreground"
                                    if policy.failed_quality_pixels == "foreground"
                                    else "background"
                                )
                            ),
                            "score": decision.get("score"),
                            "reason_codes": decision.get("reason_codes", []),
                            "physical_pixels": int(physical_mask.values.sum()),
                        }
                    )
        instances: list[ComposedInstance] = []
        occupied = np.zeros((height, width), dtype=bool)
        for canonical, values in sorted(
            foreground_by_region.items(),
            key=lambda item: (
                int(_paper_export(self.configuration.settings) and not any(v.source_kind == "human" for v in item[1])),
                -max(value.score for value in item[1]), item[0]),
        ):
            union = _union_roi_masks((item.mask for item in values), (height, width))
            if union is None:
                continue
            if _paper_export(self.configuration.settings) and all(v.source_kind == "human" for v in values):
                # Retain each authored polygon and its provenance. Human/human
                # overlap is allowed; projected pixels cannot steal their support.
                _blit_or(occupied, union)
                for source_index, value in enumerate(values):
                    instances.append(ComposedInstance(
                        instance_id=f"{canonical}::{camera_id}::human{source_index}",
                        region_id=canonical, source_region_id=value.source_region_id,
                        mask=value.mask, source_kind="human", score=value.score,
                        reason_codes=value.reason_codes, normalized_vertices=value.normalized_vertices,
                        prepared_components=_prepare_components(value.mask)))
                continue
            owned_values = union.values & ~occupied[
                union.y : union.y + union.height, union.x : union.x + union.width
            ]
            if not owned_values.any():
                continue
            occupied[
                union.y : union.y + union.height, union.x : union.x + union.width
            ] |= owned_values
            owned = RoiMask((height, width), union.x, union.y, owned_values)
            best = max(values, key=lambda item: (item.score, item.instance_id))
            direct = best.normalized_vertices if best.source_kind == "human" and len(values) == 1 else None
            instances.append(
                ComposedInstance(
                    instance_id=f"{canonical}::{camera_id}",
                    region_id=canonical,
                    source_region_id=best.source_region_id,
                    mask=owned,
                    source_kind=best.source_kind,
                    score=best.score,
                    reason_codes=best.reason_codes,
                    normalized_vertices=direct,
                    prepared_components=_prepare_components(owned),
                )
            )
        rows, valid_instances, format_mask, vectorization, failures = _rows_for_instances(
            instances,
            image_shape=(height, width),
            stride=int(self.configuration.settings["tiling"]["stride_px"]),
            preserve_human_polygon=True,
        )
        foreground = _union_masks(
            (item.mask for item in valid_instances), (height, width)
        )
        if format_mask.any():
            if policy.failed_quality_pixels == "ignore_255":
                ignore |= format_mask
            elif policy.failed_quality_pixels == "foreground":
                observations.append(
                    {
                        "source_kind": "format_guard",
                        "verdict": "omitted",
                        "reason_codes": ["absolute_format_unrepresentable"],
                        "pixels": int(format_mask.sum()),
                    }
                )
        ignore &= ~foreground
        rendered = _rasterize_rows(rows, (height, width))
        iou, precision, recall = _mask_fidelity(foreground, rendered)
        threshold = float(self.configuration.settings["vectorization"]["minimum_union_fidelity"])
        if foreground.any() and min(iou, precision, recall) < threshold:
            camera_complete = False
            eligibility_reasons.append("full_frame_label_mask_fidelity_failed")
        # Historically _camera_unit vectorized the already split valid
        # instances a second time.  Reuse the first result while preserving the
        # exact diagnostic identifiers emitted by that second pass.
        export_vectorization: list[dict[str, Any]] = []
        for item, valid_instance in zip(vectorization, valid_instances, strict=True):
            exported = dict(item)
            exported["instance_id"] = valid_instance.instance_id
            if exported.get("method") != "unchanged_human_source_polygon":
                exported["component_index"] = 1
            export_vectorization.append(exported)
        return CameraComposition(
            image_path=image_reference.image_path,
            foreground=foreground,
            ignore=(
                ignore
                if policy.failed_quality_pixels == "ignore_255" or any(
                    o.get("source_kind") == "unresolved_frame_guard" for o in observations)
                else np.zeros_like(ignore)
            ),
            physical=physical,
            instances=valid_instances,
            observations=observations,
            format_failures=failures,
            training_eligible=camera_complete,
            eligibility_reasons=eligibility_reasons,
            label_rows=rows,
            vectorization=export_vectorization,
            foreground_components=_prepare_components(foreground),
        )

    def _tile_instances(
        self,
        composition: CameraComposition,
        *,
        policy: VariantPolicy,
        x: int,
        y: int,
        learnability_cache: dict[tuple[str, int, int, int], bool] | None = None,
    ) -> tuple[np.ndarray, list[ComposedInstance], list[dict[str, Any]], bool]:
        settings = self.configuration.settings["tiling"]
        width, height = int(settings["width"]), int(settings["height"])
        foreground = np.zeros((height, width), dtype=bool)
        tile_ignore = composition.ignore[y : y + height, x : x + width].copy()
        accepted: list[ComposedInstance] = []
        decisions: list[dict[str, Any]] = []
        invalid_no_ignore = False
        for instance in composition.instances:
            for component_index, component in enumerate(_instance_components(instance), 1):
                fragment = _prepared_tile_fragment(
                    component, x=x, y=y, width=width, height=height
                )
                if fragment is None:
                    continue
                fragment_values, global_x, global_y = fragment
                fully_contained = bool(
                    component.x >= x
                    and component.x + component.width <= x + width
                    and component.y >= y
                    and component.y + component.height <= y + height
                )
                unavoidable = bool(
                    component.width > width or component.height > height
                )
                cache_key = (instance.instance_id, component_index, x, y)
                if learnability_cache is not None and cache_key in learnability_cache:
                    learnable = learnability_cache[cache_key]
                    pixels = int(np.count_nonzero(fragment_values))
                else:
                    learnable, pixels = _prepared_tile_fragment_is_learnable(
                        component,
                        x=x,
                        y=y,
                        width=width,
                        height=height,
                        settings=settings,
                    )
                    if learnability_cache is not None:
                        learnability_cache[cache_key] = learnable
                manual_retained = bool(_paper_export(self.configuration.settings)
                    and instance.source_kind == "human" and fully_contained)
                # The paper's fixed grid accepts learnable edge fragments; it
                # does not require moving the crop to contain an entire damage.
                fixed = settings.get("strategy") == "fixed_grid"
                keep = bool(manual_retained or (learnable and (fixed or fully_contained or unavoidable)))
                local = None
                if keep or policy.tile_fragment_policy == "ignore_255":
                    local = np.zeros((height, width), dtype=np.bool_)
                    target_x0 = global_x - x
                    target_y0 = global_y - y
                    local[
                        target_y0 : target_y0 + fragment_values.shape[0],
                        target_x0 : target_x0 + fragment_values.shape[1],
                    ] = fragment_values
                if keep:
                    assert local is not None
                    foreground |= local
                    accepted.append(
                        ComposedInstance(
                            instance_id=f"{instance.instance_id}__c{component_index}",
                            region_id=instance.region_id,
                            source_region_id=instance.source_region_id,
                            mask=local,
                            source_kind=instance.source_kind,
                            score=instance.score,
                            reason_codes=instance.reason_codes,
                            normalized_vertices=(tuple(
                                ((vx * composition.foreground.shape[1] - x) / width,
                                 (vy * composition.foreground.shape[0] - y) / height)
                                for vx, vy in instance.normalized_vertices)
                                if manual_retained and instance.normalized_vertices else None),
                            prepared_components=_prepare_components(local),
                        )
                    )
                elif policy.tile_fragment_policy == "ignore_255":
                    assert local is not None
                    tile_ignore |= local
                elif policy.tile_fragment_policy == "avoid_or_drop":
                    invalid_no_ignore = True
                decisions.append(
                    {
                        "instance_id": instance.instance_id,
                        "component_index": component_index,
                        "pixels": pixels,
                        "fully_contained": fully_contained,
                        "unavoidable_cut": unavoidable,
                        "p3_learnable": learnable,
                        "manual_retained": manual_retained,
                        "source_kind": instance.source_kind,
                        "tile_verdict": "foreground" if keep else (
                            "ignore_255"
                            if policy.tile_fragment_policy == "ignore_255"
                            else "tile_invalid_no_ignore"
                        ),
                    }
                )
        tile_ignore &= ~foreground
        semantic = np.zeros((height, width), dtype=np.uint8)
        semantic[tile_ignore] = 255
        semantic[foreground] = 1
        return semantic, accepted, decisions, invalid_no_ignore

    def _camera_unit(
        self,
        *,
        bridge: Bridge,
        policy: VariantPolicy,
        output_root: Path,
        camera_id: str,
        human: list[HumanPolygon],
        region_by_observation: dict[str, str],
        nominated_camera_ids: set[str],
        resume: bool,
        camera_record: dict[str, Any] | None = None,
        image_sha256: str | None = None,
        candidate_sha256: str | None = None,
        shared_camera_cache: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        bridge_out = _bridge_output_id(bridge)
        metadata_path = output_root / "FullFrame" / bridge_out / "metadata" / f"{camera_id}.json"
        context = self._context(bridge)
        candidate_path = context["candidate_paths"].get(camera_id)
        image_reference = _resolve_camera_image(context, camera_id, human)
        image_sha256 = image_sha256 or sha256_file(image_reference.image_path)
        candidate_sha256 = candidate_sha256 or (
            sha256_file(candidate_path) if candidate_path else None
        )
        unit_identity = canonical_json_sha256(
            {
                "variant": policy.__dict__,
                "settings_sha256": self.configuration.settings_sha256,
                "camera_id": camera_id,
                "candidate_sha256": candidate_sha256,
                "human_lines": sorted(item.source_line_sha256 for item in human),
                "image_sha256": image_sha256,
            }
        )
        if resume and metadata_path.is_file():
            previous = _json(metadata_path)
            if previous.get("unit_identity") != unit_identity:
                raise DatasetConstructorError(
                    f"completed camera identity differs: {bridge_out}/{camera_id}"
                )
            for raw_path in previous.get("required_artifacts", []):
                if not (output_root / raw_path).is_file():
                    raise DatasetConstructorError(
                        f"completed camera artifact is missing: {output_root / raw_path}"
                    )
            return previous
        composition = self._compose_camera(
            bridge=bridge,
            policy=policy,
            camera_id=camera_id,
            human=human,
            region_by_observation=region_by_observation,
            camera_record=camera_record,
        )
        full_mask = np.zeros(composition.foreground.shape, dtype=np.uint8)
        full_mask[composition.ignore] = 255
        full_mask[composition.foreground] = 1
        labels = list(composition.label_rows or [])
        vectors = list(composition.vectorization or [])
        full_root = output_root / "FullFrame" / bridge_out
        mask_target = full_root / "masks" / f"{camera_id}.png"
        label_target = full_root / "labels" / f"{camera_id}.txt"
        visual_target = full_root / "visuals" / f"{camera_id}.png"
        _atomic_png(mask_target, full_mask)
        _atomic_text(label_target, "".join(f"{row}\n" for row in labels))
        _atomic_visual(visual_target, full_mask)
        tile_rows: list[dict[str, Any]] = []
        tile_candidate_audit: list[dict[str, Any]] = []
        required_artifacts = [
            mask_target.relative_to(output_root).as_posix(),
            label_target.relative_to(output_root).as_posix(),
            visual_target.relative_to(output_root).as_posix(),
        ]
        if composition.training_eligible and composition.foreground.any():
            if shared_camera_cache is not None and "image_rgb" in shared_camera_cache:
                image_rgb = shared_camera_cache["image_rgb"]
            else:
                with Image.open(composition.image_path) as opened:
                    image_rgb = np.asarray(opened.convert("RGB"))
                if shared_camera_cache is not None:
                    shared_camera_cache["image_rgb"] = image_rgb
            settings = self.configuration.settings["tiling"]
            base_origins = (fixed_grid_origins(composition.foreground.shape, settings)
                if settings.get("strategy") == "fixed_grid" else _adaptive_tile_origins_prepared(
                    composition.foreground_components or (), composition.foreground.shape, settings))
            learnability_cache: dict[tuple[str, int, int, int], bool] = {}
            origins: list[tuple[int, int]] = []
            for base_x, base_y in base_origins:
                candidate_origins = [(base_x, base_y)]
                if policy.tile_fragment_policy == "avoid_or_drop":
                    radius = int(settings["seam_search_radius_px"])
                    offsets = (0, -radius, radius, -(radius // 2), radius // 2)
                    candidate_origins = sorted(
                        {
                            (
                                max(0, min(base_x + dx, image_rgb.shape[1] - int(settings["width"]))),
                                max(0, min(base_y + dy, image_rgb.shape[0] - int(settings["height"]))),
                            )
                            for dy in offsets
                            for dx in offsets
                        },
                        key=lambda item: (
                            abs(item[0] - base_x) + abs(item[1] - base_y), item[1], item[0]
                        ),
                    )
                chosen = None
                for candidate_x, candidate_y in candidate_origins:
                    candidate_mask, _candidate_instances, _candidate_rows, invalid = (
                        self._tile_instances(
                            composition,
                            policy=policy,
                            x=candidate_x,
                            y=candidate_y,
                            learnability_cache=learnability_cache,
                        )
                    )
                    if not invalid and np.any(candidate_mask == 1):
                        chosen = (candidate_x, candidate_y)
                        break
                if chosen is not None:
                    origins.append(chosen)
                elif _paper_export(self.configuration.settings):
                    tile_candidate_audit.append({"x":base_x,"y":base_y,"status":"omitted",
                        "reason":"no_retained_foreground_after_crop_rules",
                        "component_decisions":_candidate_rows})
            for x, y in sorted(set(origins), key=lambda item: (item[1], item[0])):
                tile_mask, tile_instances, component_rows, invalid = self._tile_instances(
                    composition,
                    policy=policy,
                    x=x,
                    y=y,
                    learnability_cache=learnability_cache,
                )
                if invalid or not np.any(tile_mask == 1):
                    continue
                tile_rows_text, valid_tile_instances, vector_failed, tile_vectors, failures = (
                    _rows_for_instances(
                        tile_instances,
                        image_shape=(int(settings["height"]), int(settings["width"])),
                        stride=int(settings["stride_px"]),
                        preserve_human_polygon=_paper_export(self.configuration.settings),
                    )
                )
                if vector_failed.any():
                    if policy.tile_fragment_policy == "ignore_255":
                        tile_mask[vector_failed] = 255
                        tile_mask[
                            _union_masks(
                                (item.mask for item in valid_tile_instances), tile_mask.shape
                            )
                        ] = 1
                    else:
                        continue
                if not tile_rows_text or not np.any(tile_mask == 1):
                    tile_candidate_audit.append({"x":x,"y":y,"status":"omitted",
                        "reason":"no_foreground_after_polygon_conversion","vector_failures":failures,
                        "component_decisions":component_rows})
                    continue
                rendered = _rasterize_rows(tile_rows_text, tile_mask.shape)
                expected = tile_mask == 1
                fidelity = _mask_fidelity(expected, rendered)
                minimum = float(self.configuration.settings["vectorization"]["minimum_union_fidelity"])
                if min(fidelity) < minimum:
                    tile_candidate_audit.append({"x":x,"y":y,"status":"omitted",
                        "reason":"tile_label_mask_fidelity_failed","fidelity":list(fidelity),
                        "component_decisions":component_rows})
                    continue
                tile_rgb = image_rgb[
                    y : y + int(settings["height"]), x : x + int(settings["width"])
                ]
                if tile_rgb.shape[:2] != (int(settings["height"]), int(settings["width"])):
                    raise DatasetConstructorError(f"tile escapes image bounds: {camera_id}/{x}/{y}")
                tile_id = f"{bridge_out}__{camera_id}__x{x:04d}_y{y:04d}"
                cache_key = canonical_json_sha256(
                    {
                        "source_image_sha256": image_sha256,
                        "x": x,
                        "y": y,
                        "width": int(settings["width"]),
                        "height": int(settings["height"]),
                        "encoding": "rgb_png_level6",
                    }
                )
                cache_target = self.configuration.paths.shared_tile_cache / f"{cache_key}.png"
                if not cache_target.is_file():
                    _atomic_rgb_png(cache_target, tile_rgb)
                image_target = output_root / "images" / "train" / f"{tile_id}.png"
                mask_tile_target = output_root / "masks" / "train" / f"{tile_id}.png"
                label_tile_target = output_root / "labels" / "train" / f"{tile_id}.txt"
                visual_tile_target = output_root / "visuals" / "train" / f"{tile_id}.png"
                _link_generated(cache_target, image_target)
                _atomic_png(mask_tile_target, tile_mask)
                _atomic_text(label_tile_target, "".join(f"{row}\n" for row in tile_rows_text))
                _atomic_visual(visual_tile_target, tile_mask)
                artifact_paths = [image_target, mask_tile_target, label_tile_target, visual_tile_target]
                required_artifacts.extend(
                    path.relative_to(output_root).as_posix() for path in artifact_paths
                )
                tile_candidate_audit.append({"x":x,"y":y,"status":"written","tile_id":tile_id})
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
                        "vectorization": tile_vectors,
                        "vector_failures": failures,
                        "label_mask_iou": round(fidelity[0], DATASET_CONSTRUCTOR_DEFAULT_LABEL_MASK_IOU),
                        "image": image_target.relative_to(output_root).as_posix(),
                        "mask": mask_tile_target.relative_to(output_root).as_posix(),
                        "labels": label_tile_target.relative_to(output_root).as_posix(),
                        "visual": visual_tile_target.relative_to(output_root).as_posix(),
                    }
                )
        try:
            relative_image = composition.image_path.relative_to(
                context["loaded"].paths.image_root
            ).as_posix()
        except ValueError:
            relative_image = composition.image_path.name
        if _paper_export(self.configuration.settings) and not tile_candidate_audit:
            tile_candidate_audit = [{"x":x,"y":y,"status":"omitted",
                "reason":"no_full_frame_foreground" if not composition.foreground.any() else "frame_ineligible"}
                for x,y in fixed_grid_origins(composition.foreground.shape, self.configuration.settings["tiling"])]
        record = {
            "schema_version": "annotation_reprojection_dataset_camera_unit_v1",
            "unit_identity": unit_identity,
            "variant": policy.name,
            "bridge_id": bridge.bridge_id,
            "camera_id": camera_id,
            "source_image_relative": relative_image,
            "source_image_sha256": image_sha256,
            "human_source_image": bool(human),
            "nominated_image": camera_id in nominated_camera_ids,
            "training_eligible": composition.training_eligible,
            "eligibility_reasons": composition.eligibility_reasons,
            "foreground_pixels": int(composition.foreground.sum()),
            "ignore_pixels": int(composition.ignore.sum()),
            "physical_pixels": int(composition.physical.sum()),
            "observations": composition.observations,
            "format_failures": composition.format_failures,
            "vectorization": vectors,
            "tile_rows": tile_rows,
            **({"tile_candidate_audit": tile_candidate_audit,
                "export_contract": self.configuration.settings["export_contract"],
                "tile_strategy": self.configuration.settings["tiling"].get("strategy")}
                if _paper_export(self.configuration.settings) else {}),
            "full_frame": {
                "labels": label_target.relative_to(output_root).as_posix(),
                "mask": mask_target.relative_to(output_root).as_posix(),
                "visual": visual_target.relative_to(output_root).as_posix(),
            },
            "required_artifacts": sorted(set(required_artifacts)),
        }
        if image_reference.calibration_status != "calibrated":
            record["source_image_calibration_status"] = image_reference.calibration_status
        atomic_write_json(metadata_path, record)
        return record

    def _prepare_variant_build(
        self, policy: VariantPolicy, selections: dict[str, Any]
    ) -> tuple[Path, Path, dict[str, Any]]:
        output_root = self.configuration.paths.output_parent / policy.output_folder
        output_root.mkdir(parents=True, exist_ok=True)
        identity = {
            "schema_version": "annotation_reprojection_dataset_identity_v1",
            "variant": policy.__dict__,
            "settings_sha256": self.configuration.settings_sha256,
            "selections_sha256": canonical_json_sha256(selections),
            "bridges": {},
        }
        for bridge in self.configuration.bridges:
            context = self._context(bridge)
            inventory = self._human_inventory(bridge)
            identity["bridges"][bridge.bridge_id] = {
                "checkpoint_hashes": context["checkpoint_hashes"],
                "source_line_hashes": sorted(item.source_line_sha256 for item in inventory),
            }
        identity["run_identity"] = canonical_json_sha256(identity)
        identity_path = output_root / "manifests" / "dataset_identity.json"
        if identity_path.is_file() and _json(identity_path) != identity:
            raise DatasetConstructorError(
                f"dataset identity changed; use a new output directory: {output_root}"
            )
        if not identity_path.is_file():
            atomic_write_json(identity_path, identity)
        return output_root, output_root / "manifests" / "dataset_manifest.json", identity

    def _finalize_variant(
        self,
        *,
        policy: VariantPolicy,
        selections: dict[str, Any],
        identity: dict[str, Any],
        records: Iterable[dict[str, Any]],
        validate: bool,
    ) -> Path:
        output_root = self.configuration.paths.output_parent / policy.output_folder
        manifest_path = output_root / "manifests" / "dataset_manifest.json"
        ordered_records = sorted(
            records,
            key=lambda item: (
                next(
                    index
                    for index, bridge in enumerate(self.configuration.bridges)
                    if bridge.bridge_id == item["bridge_id"]
                ),
                str(item["camera_id"]),
            ),
        )
        full_rows = [
            {
                "bridge_id": record["bridge_id"],
                "camera_id": record["camera_id"],
                "human_source_image": record["human_source_image"],
                "nominated_image": record["nominated_image"],
                "training_eligible": record["training_eligible"],
                "foreground_pixels": record["foreground_pixels"],
                "ignore_pixels": record["ignore_pixels"],
                **record["full_frame"],
            }
            for record in ordered_records
        ]
        tile_rows = [
            tile for record in ordered_records for tile in record.get("tile_rows", [])
        ]
        for kind in ("images", "labels", "masks", "visuals"):
            for split in ("train", "valid", "test"):
                (output_root / kind / split).mkdir(parents=True, exist_ok=True)
        train_images = sorted(f"./{row['image']}" for row in tile_rows)
        _atomic_text(output_root / "train.txt", "".join(f"{item}\n" for item in train_images))
        _atomic_text(output_root / "valid.txt", "")
        _atomic_text(output_root / "test.txt", "")
        _atomic_text(
            output_root / "data.yaml",
            "path: .\ntrain: train.txt\nval: valid.txt\ntest: test.txt\n"
            "masks_dir: masks\n\nnames:\n  0: " + json.dumps(str(self.configuration.settings.get("class_name", "RebarSpallation")), ensure_ascii=False) + "\n",
        )
        _write_csv(output_root / "manifests" / "full_frame_images.csv", full_rows)
        _write_csv(output_root / "manifests" / "train_tiles.csv", tile_rows)
        atomic_write_json(output_root / "manifests" / "camera_selections.json", selections)
        for bridge in self.configuration.bridges:
            current = self._context(bridge)["checkpoint_hashes"]
            if current != identity["bridges"][bridge.bridge_id]["checkpoint_hashes"]:
                raise DatasetConstructorError(
                    f"protected checkpoint changed during export: {bridge.site_folder}"
                )
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "dataset_id": policy.name,
            **({"export_contract": self.configuration.settings["export_contract"],
                "tiling": self.configuration.settings["tiling"],
                "candidate_tile_audit": {
                    "candidates": sum(len(r.get("tile_candidate_audit", [])) for r in records),
                    "written": len(tile_rows),
                    "omitted": sum(sum(t["status"] == "omitted" for t in r.get("tile_candidate_audit", [])) for r in records)}}
                if _paper_export(self.configuration.settings) else {}),
            "run_identity": identity["run_identity"],
            "class_ids": [0],
            "excluded_human_classes": [1],
            "label_enlargement_factor": 1.0,
            "policy": policy.__dict__,
            "semantic_values": {
                "background": 0,
                "foreground": 1,
                "ignore": 255
                if policy.failed_quality_pixels == "ignore_255" or policy.tile_fragment_policy == "ignore_255"
                else None,
            },
            "full_frame_images_copied": False,
            "spatial_restrictions_applied_without_review": False,
            "splits": {"train": len(tile_rows), "valid": 0, "test": 0},
            "counts": {
                "full_frame_images": len(full_rows),
                "train_tiles": len(tile_rows),
                "class0_source_polygons": sum(
                    len(self._human_inventory(bridge)) for bridge in self.configuration.bridges
                ),
                "nominated_region_camera_pairs": sum(
                    len(values)
                    for bridge in self.configuration.bridges
                    for values in selections["bridges"][bridge.bridge_id]["selection_groups"][
                        policy.selection_group
                    ].values()
                ),
            },
        }
        atomic_write_json(manifest_path, manifest)
        if validate:
            self.validate(policy.name)
        return manifest_path

    def build(
        self,
        variant_name: str,
        *,
        resume: bool = DATASET_CONSTRUCTOR_DEFAULT_RESUME,
        workers: int | None = None,
        maximum_in_flight: int | None = None,
    ) -> Path:
        if variant_name not in self.configuration.variants:
            raise DatasetConstructorError(f"unknown variant: {variant_name}")
        policy = self.configuration.variants[variant_name]
        selections = self._selection_document()
        output_root, manifest_path, identity = self._prepare_variant_build(policy, selections)
        if manifest_path.is_file():
            self.validate(variant_name)
            return manifest_path
        records: list[dict[str, Any]] = []
        workers = int(
            workers
            if workers is not None
            else self.configuration.settings.get("execution", {}).get("workers", DATASET_CONSTRUCTOR_DEFAULT_WORKERS_2)
        )
        in_flight = int(
            maximum_in_flight
            if maximum_in_flight is not None
            else self.configuration.settings.get("execution", {}).get(
                "maximum_in_flight", workers
            )
        )
        for bridge in self.configuration.bridges:
            human_by_camera, region_by_observation = self._human_by_camera(bridge)
            camera_ids, nominations = self._selected_cameras(bridge, policy)
            nominated_ids = {
                str(item["camera_id"]) for values in nominations.values() for item in values
            }

            def process(camera_id: str) -> dict[str, Any]:
                return self._camera_unit(
                    bridge=bridge,
                    policy=policy,
                    output_root=output_root,
                    camera_id=camera_id,
                    human=human_by_camera.get(camera_id, []),
                    region_by_observation=region_by_observation,
                    nominated_camera_ids=nominated_ids,
                    resume=resume,
                )

            for index, record in enumerate(
                _bounded_ordered_map(
                    process,
                    camera_ids,
                    workers=workers,
                    maximum_in_flight=in_flight,
                ),
                1,
            ):
                records.append(record)
                print(
                    f"[{variant_name}/{bridge.bridge_id}] {index}/{len(camera_ids)} "
                    f"{record['camera_id']} tiles={len(record.get('tile_rows', []))}",
                    flush=True,
                )
        return self._finalize_variant(
            policy=policy,
            selections=selections,
            identity=identity,
            records=records,
            validate=True,
        )

    def _write_optimizer_manifest(
        self,
        output_roots: Iterable[Path],
        *,
        workers: int,
        maximum_in_flight: int,
        camera_seconds: list[float],
        status: str,
    ) -> None:
        ordered = sorted(float(value) for value in camera_seconds)
        document = {
            "schema_version": "annotation_reprojection_export_optimizer_v1",
            "status": status,
            "semantic_identity_affected": False,
            "scheduler": "camera_major_multi_variant_thread_pool",
            "workers": workers,
            "maximum_in_flight": maximum_in_flight,
            "opencv_threads_per_worker": cv2.getNumThreads(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "pillow": getattr(sys.modules.get("PIL"), "__version__", None),
            "constructor_sha256": sha256_file(Path(__file__)),
            "completed_camera_batches": len(ordered),
            "camera_batch_seconds": {
                "total": round(sum(ordered), DATASET_CONSTRUCTOR_DEFAULT_TOTAL),
                "mean": round(statistics.fmean(ordered), DATASET_CONSTRUCTOR_DEFAULT_MEAN) if ordered else None,
                "median": round(statistics.median(ordered), DATASET_CONSTRUCTOR_DEFAULT_MEDIAN) if ordered else None,
                "p95": round(float(np.quantile(ordered, DATASET_CONSTRUCTOR_DEFAULT_P95_2)), DATASET_CONSTRUCTOR_DEFAULT_P95) if ordered else None,
                "maximum": round(max(ordered), DATASET_CONSTRUCTOR_DEFAULT_MAXIMUM) if ordered else None,
            },
        }
        for output_root in output_roots:
            atomic_write_json(output_root / "manifests" / "execution_optimizer.json", document)

    def build_all(
        self,
        *,
        resume: bool = DATASET_CONSTRUCTOR_DEFAULT_RESUME,
        workers: int | None = None,
        maximum_in_flight: int | None = None,
    ) -> list[Path]:
        selections = self._selection_document()
        worker_count = int(
            workers
            if workers is not None
            else self.configuration.settings.get("execution", {}).get("workers", DATASET_CONSTRUCTOR_DEFAULT_WORKERS_2)
        )
        in_flight = int(
            maximum_in_flight
            if maximum_in_flight is not None
            else self.configuration.settings.get("execution", {}).get(
                "maximum_in_flight", worker_count
            )
        )
        if worker_count <= 0 or in_flight < worker_count:
            raise DatasetConstructorError(
                "workers must be positive and maximum-in-flight must be at least workers"
            )
        active: list[str] = []
        output_roots: dict[str, Path] = {}
        manifests: dict[str, Path] = {}
        identities: dict[str, dict[str, Any]] = {}
        records: dict[str, list[dict[str, Any]]] = defaultdict(list)
        variant_names = list(self.configuration.variants)
        for name in variant_names:
            policy = self.configuration.variants[name]
            output_root, manifest_path, identity = self._prepare_variant_build(policy, selections)
            output_roots[name] = output_root
            manifests[name] = manifest_path
            identities[name] = identity
            if manifest_path.is_file():
                self.validate(name)
            else:
                active.append(name)
        if not active:
            self.validate()
            return [manifests[name] for name in variant_names]

        timing_samples: list[float] = []
        self._write_optimizer_manifest(
            (output_roots[name] for name in active),
            workers=worker_count,
            maximum_in_flight=in_flight,
            camera_seconds=timing_samples,
            status="running",
        )
        for bridge in self.configuration.bridges:
            context = self._context(bridge)
            human_by_camera, region_by_observation = self._human_by_camera(bridge)
            selected_by_variant: dict[str, set[str]] = {}
            nominated_by_variant: dict[str, set[str]] = {}
            for name in active:
                camera_ids, nominations = self._selected_cameras(
                    bridge, self.configuration.variants[name]
                )
                selected_by_variant[name] = set(camera_ids)
                nominated_by_variant[name] = {
                    str(item["camera_id"])
                    for values in nominations.values()
                    for item in values
                }
            camera_ids = sorted(
                set().union(*(selected_by_variant[name] for name in active))
            )

            def process(camera_id: str) -> tuple[dict[str, dict[str, Any]], float]:
                started = time.perf_counter()
                camera_human = human_by_camera.get(camera_id, [])
                image_reference = _resolve_camera_image(
                    context, camera_id, camera_human
                )
                candidate_path = context["candidate_paths"].get(camera_id)
                camera_record = _payload(candidate_path) if candidate_path is not None else None
                image_hash = sha256_file(image_reference.image_path)
                candidate_hash = sha256_file(candidate_path) if candidate_path is not None else None
                shared_camera_cache: dict[str, Any] = {}
                values: dict[str, dict[str, Any]] = {}
                for name in active:
                    if camera_id not in selected_by_variant[name]:
                        continue
                    values[name] = self._camera_unit(
                        bridge=bridge,
                        policy=self.configuration.variants[name],
                        output_root=output_roots[name],
                        camera_id=camera_id,
                        human=camera_human,
                        region_by_observation=region_by_observation,
                        nominated_camera_ids=nominated_by_variant[name],
                        resume=resume,
                        camera_record=camera_record,
                        image_sha256=image_hash,
                        candidate_sha256=candidate_hash,
                        shared_camera_cache=shared_camera_cache,
                    )
                return values, time.perf_counter() - started

            for index, (camera_records, elapsed) in enumerate(
                _bounded_ordered_map(
                    process,
                    camera_ids,
                    workers=worker_count,
                    maximum_in_flight=in_flight,
                ),
                1,
            ):
                timing_samples.append(elapsed)
                variants = []
                tiles = 0
                camera_id = ""
                for name in active:
                    record = camera_records.get(name)
                    if record is None:
                        continue
                    records[name].append(record)
                    variants.append(name)
                    camera_id = str(record["camera_id"])
                    tiles += len(record.get("tile_rows", []))
                print(
                    f"[ALL/{bridge.bridge_id}] {index}/{len(camera_ids)} {camera_id} "
                    f"variants={','.join(variants)} tiles={tiles} seconds={elapsed:.2f}",
                    flush=True,
                )
            self._write_optimizer_manifest(
                (output_roots[name] for name in active),
                workers=worker_count,
                maximum_in_flight=in_flight,
                camera_seconds=timing_samples,
                status=f"completed_{bridge.bridge_id}",
            )

        for name in active:
            self._finalize_variant(
                policy=self.configuration.variants[name],
                selections=selections,
                identity=identities[name],
                records=records[name],
                validate=False,
            )
        self.validate()
        self._write_optimizer_manifest(
            (output_roots[name] for name in active),
            workers=worker_count,
            maximum_in_flight=in_flight,
            camera_seconds=timing_samples,
            status="complete",
        )
        return [manifests[name] for name in variant_names]

    def validate(self, variant_name: str | None = None) -> dict[str, Any]:
        names = [variant_name] if variant_name else list(self.configuration.variants)
        reports: dict[str, Any] = {}
        selected_sets: dict[str, set[tuple[str, str]]] = {}
        for name in names:
            if name not in self.configuration.variants:
                raise DatasetConstructorError(f"unknown variant: {name}")
            root = self.configuration.paths.output_parent / self.configuration.variants[name].output_folder
            manifest_path = root / "manifests" / "dataset_manifest.json"
            if not manifest_path.is_file():
                raise DatasetConstructorError(f"dataset is incomplete: {name}")
            manifest = _json(manifest_path)
            if manifest.get("schema_version") != MANIFEST_SCHEMA:
                raise DatasetConstructorError(f"unsupported dataset manifest: {name}")
            train_sets: dict[str, set[str]] = {}
            for kind in ("images", "labels", "masks", "visuals"):
                train_sets[kind] = {
                    path.stem for path in (root / kind / "train").glob("*") if path.is_file()
                }
                for split in ("valid", "test"):
                    if any((root / kind / split).iterdir()):
                        raise DatasetConstructorError(f"{name}/{kind}/{split} must be empty")
            if len(set(map(frozenset, train_sets.values()))) != 1:
                raise DatasetConstructorError(f"training artifacts are not one-to-one: {name}")
            policy = self.configuration.variants[name]
            allowed = (
                {0, 1, 255}
                if policy.failed_quality_pixels == "ignore_255" or policy.tile_fragment_policy == "ignore_255"
                else {0, 1}
            )
            for stem in sorted(train_sets["masks"]):
                mask = np.asarray(Image.open(root / "masks" / "train" / f"{stem}.png"))
                if mask.dtype != np.uint8 or mask.shape != (
                    int(self.configuration.settings["tiling"]["height"]),
                    int(self.configuration.settings["tiling"]["width"]),
                ):
                    raise DatasetConstructorError(f"invalid mask shape/type: {name}/{stem}")
                if not set(map(int, np.unique(mask))).issubset(allowed) or not np.any(mask == 1):
                    raise DatasetConstructorError(f"invalid semantic values: {name}/{stem}")
                label_path = root / "labels" / "train" / f"{stem}.txt"
                rows = [item for item in label_path.read_text(encoding="utf-8").splitlines() if item]
                if not rows:
                    raise DatasetConstructorError(f"positive tile has no labels: {name}/{stem}")
                for row in rows:
                    fields = row.split()
                    if fields[0] != "0" or len(fields) < DATASET_CONSTRUCTOR_VALIDATE_LEN_FIELDS_THRESHOLD or len(fields) % 2 == 0:
                        raise DatasetConstructorError(f"invalid YOLO row: {label_path}")
                    vertices = np.asarray(list(map(float, fields[1:])), dtype=np.float64).reshape(-1, 2)
                    if not _valid_polygon(vertices):
                        raise DatasetConstructorError(f"invalid YOLO polygon: {label_path}")
                visual = np.asarray(Image.open(root / "visuals" / "train" / f"{stem}.png"))
                if visual.shape != (*mask.shape, 4):
                    raise DatasetConstructorError(f"visual is not RGBA: {name}/{stem}")
            full_csv = root / "manifests" / "full_frame_images.csv"
            with full_csv.open("r", encoding="utf-8", newline="") as stream:
                full_rows = list(csv.DictReader(stream))
            selected_sets[name] = {
                (str(row["bridge_id"]), str(row["camera_id"])) for row in full_rows
            }
            full_allowed = allowed
            for row in full_rows:
                mask_path = root / str(row["mask"])
                label_path = root / str(row["labels"])
                visual_path = root / str(row["visual"])
                if not mask_path.is_file() or not label_path.is_file() or not visual_path.is_file():
                    raise DatasetConstructorError(
                        f"full-frame artifacts are incomplete: {name}/{row['camera_id']}"
                    )
                full_mask = np.asarray(Image.open(mask_path))
                if full_mask.dtype != np.uint8 or not set(
                    map(int, np.unique(full_mask))
                ).issubset(full_allowed):
                    raise DatasetConstructorError(
                        f"invalid full-frame semantic mask: {name}/{row['camera_id']}"
                    )
                full_visual = np.asarray(Image.open(visual_path))
                if full_visual.shape != (*full_mask.shape, 4):
                    raise DatasetConstructorError(
                        f"full-frame visual is not RGBA: {name}/{row['camera_id']}"
                    )
                for label_row in label_path.read_text(encoding="utf-8").splitlines():
                    if not label_row.strip():
                        continue
                    fields = label_row.split()
                    if fields[0] != "0" or len(fields) < DATASET_CONSTRUCTOR_VALIDATE_LEN_FIELDS_THRESHOLD or len(fields) % 2 == 0:
                        raise DatasetConstructorError(f"invalid full-frame YOLO row: {label_path}")
                    vertices = np.asarray(
                        list(map(float, fields[1:])), dtype=np.float64
                    ).reshape(-1, 2)
                    if not _valid_polygon(vertices):
                        raise DatasetConstructorError(
                            f"invalid full-frame YOLO polygon: {label_path}"
                        )
            report = {
                "valid": True,
                "train_items": len(train_sets["images"]),
                "valid_items": 0,
                "test_items": 0,
                "manifest_sha256": sha256_file(manifest_path),
            }
            atomic_write_json(root / "manifests" / "validation.json", report)
            reports[name] = report
        # B1 and B2 intentionally use different nomination pools now, so no
        # cross-variant subset invariant is valid. Ex1, however, shares B2's
        # exact selection and differs only by promoting B2 unknown to class 1.
        if "B2-H+3P" in selected_sets and "B2-H+3P-Ex1" in selected_sets:
            if selected_sets["B2-H+3P"] != selected_sets["B2-H+3P-Ex1"]:
                raise DatasetConstructorError("B2 and B2-Ex1 full-frame image sets differ")
            b2_root = (
                self.configuration.paths.output_parent
                / self.configuration.variants["B2-H+3P"].output_folder
            )
            ex1_root = (
                self.configuration.paths.output_parent
                / self.configuration.variants["B2-H+3P-Ex1"].output_folder
            )
            rows_by_variant: list[dict[tuple[str, str], dict[str, str]]] = []
            for root in (b2_root, ex1_root):
                with (root / "manifests" / "full_frame_images.csv").open(
                    "r", encoding="utf-8", newline=""
                ) as stream:
                    rows_by_variant.append(
                        {
                            (str(row["bridge_id"]), str(row["camera_id"])): row
                            for row in csv.DictReader(stream)
                        }
                    )
            b2_rows, ex1_rows = rows_by_variant
            for key in sorted(b2_rows):
                b2 = np.asarray(Image.open(b2_root / b2_rows[key]["mask"]))
                ex1 = np.asarray(Image.open(ex1_root / ex1_rows[key]["mask"]))
                expected = b2.copy()
                expected[expected == 255] = 1
                if not np.array_equal(expected, ex1):
                    raise DatasetConstructorError(
                        f"B2-Ex1 is not the exact B2 255-to-1 transform: {key}"
                    )
        return {"schema_version": "annotation_reprojection_dataset_validation_v1", "variants": reports}

    def status(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for name, policy in self.configuration.variants.items():
            root = self.configuration.paths.output_parent / policy.output_folder
            manifest = root / "manifests" / "dataset_manifest.json"
            values[name] = {
                "output_root": str(root),
                "complete": manifest.is_file(),
                "camera_units": len(list((root / "FullFrame").glob("*/metadata/*.json")))
                if (root / "FullFrame").is_dir()
                else 0,
                "train_tiles": len(list((root / "images" / "train").glob("*.png")))
                if (root / "images" / "train").is_dir()
                else 0,
            }
        return {"schema_version": "annotation_reprojection_dataset_status_v1", "variants": values}

    def capture_optimizer_baseline(self, variant_name: str) -> Path:
        if variant_name not in self.configuration.variants:
            raise DatasetConstructorError(f"unknown variant: {variant_name}")
        policy = self.configuration.variants[variant_name]
        root = self.configuration.paths.output_parent / policy.output_folder
        entries: list[dict[str, Any]] = []
        for metadata_path in sorted((root / "FullFrame").glob("*/metadata/*.json")):
            record = _json(metadata_path)
            artifacts = {
                relative: {
                    "sha256": sha256_file(root / relative),
                    "size": (root / relative).stat().st_size,
                    "mtime_ns": (root / relative).stat().st_mtime_ns,
                }
                for relative in record.get("required_artifacts", [])
            }
            entries.append(
                {
                    "bridge_id": record["bridge_id"],
                    "camera_id": record["camera_id"],
                    "metadata_relative": metadata_path.relative_to(root).as_posix(),
                    "metadata_sha256": sha256_file(metadata_path),
                    "metadata_mtime_ns": metadata_path.stat().st_mtime_ns,
                    "artifacts": artifacts,
                }
            )
        if not entries:
            raise DatasetConstructorError(f"no completed camera units to baseline: {variant_name}")
        document = {
            "schema_version": "annotation_reprojection_export_optimizer_baseline_v1",
            "variant": variant_name,
            "camera_units": len(entries),
            "entries": entries,
        }
        target = root / "manifests" / "optimizer_baseline.json"
        if target.is_file() and _json(target) != document:
            raise DatasetConstructorError(f"optimizer baseline already differs: {target}")
        if not target.is_file():
            atomic_write_json(target, document)
        return target

    def validate_optimizer_equivalence(
        self,
        variant_name: str,
        *,
        workers: int = DATASET_CONSTRUCTOR_DEFAULT_WORKERS,
        maximum_in_flight: int = DATASET_CONSTRUCTOR_DEFAULT_MAXIMUM_IN_FLIGHT,
    ) -> dict[str, Any]:
        policy = self.configuration.variants.get(variant_name)
        if policy is None:
            raise DatasetConstructorError(f"unknown variant: {variant_name}")
        baseline_root = self.configuration.paths.output_parent / policy.output_folder
        baseline_path = baseline_root / "manifests" / "optimizer_baseline.json"
        baseline = _json(baseline_path)
        entries = list(baseline.get("entries", []))
        if not entries:
            raise DatasetConstructorError("optimizer baseline contains no camera units")
        temporary_root = Path(
            tempfile.mkdtemp(
                prefix=f".{variant_name}.optimizer-equivalence-",
                dir=self.configuration.paths.output_parent,
            )
        )
        selections = self._selection_document()
        by_bridge = {bridge.bridge_id: bridge for bridge in self.configuration.bridges}
        prepared: dict[str, tuple[dict[str, list[HumanPolygon]], dict[str, str], set[str]]] = {}
        for bridge in self.configuration.bridges:
            human_by_camera, region_by_observation = self._human_by_camera(bridge)
            _camera_ids, nominations = self._selected_cameras(bridge, policy)
            prepared[bridge.bridge_id] = (
                human_by_camera,
                region_by_observation,
                {
                    str(item["camera_id"])
                    for values in nominations.values()
                    for item in values
                },
            )

        def process(entry: dict[str, Any]) -> tuple[str, float, list[str], list[str]]:
            bridge = by_bridge[str(entry["bridge_id"])]
            context = self._context(bridge)
            camera_id = str(entry["camera_id"])
            camera = context["cameras"][camera_id]
            candidate_path = context["candidate_paths"].get(camera_id)
            camera_record = _payload(candidate_path) if candidate_path is not None else None
            human_by_camera, region_by_observation, nominated = prepared[bridge.bridge_id]
            started = time.perf_counter()
            record = self._camera_unit(
                bridge=bridge,
                policy=policy,
                output_root=temporary_root,
                camera_id=camera_id,
                human=human_by_camera.get(camera_id, []),
                region_by_observation=region_by_observation,
                nominated_camera_ids=nominated,
                resume=False,
                camera_record=camera_record,
                image_sha256=sha256_file(camera.image_path),
                candidate_sha256=sha256_file(candidate_path) if candidate_path else None,
                shared_camera_cache={},
            )
            mismatches: list[str] = []
            nonsemantic_differences: list[str] = []
            regenerated_metadata = (
                temporary_root
                / "FullFrame"
                / _bridge_output_id(bridge)
                / "metadata"
                / f"{camera_id}.json"
            )
            if sha256_file(regenerated_metadata) != str(entry["metadata_sha256"]):
                baseline_metadata = baseline_root / str(entry["metadata_relative"])
                if _optimizer_metadata_semantic_view(
                    _json(regenerated_metadata)
                ) == _optimizer_metadata_semantic_view(_json(baseline_metadata)):
                    nonsemantic_differences.append(
                        "legacy_format_failure_component_order"
                    )
                else:
                    mismatches.append("metadata")
            for relative, expected in entry.get("artifacts", {}).items():
                regenerated = temporary_root / relative
                if not regenerated.is_file() or sha256_file(regenerated) != str(expected["sha256"]):
                    mismatches.append(str(relative))
            return (
                camera_id,
                time.perf_counter() - started,
                mismatches,
                nonsemantic_differences,
            )

        started = time.perf_counter()
        results = list(
            _bounded_ordered_map(
                process,
                entries,
                workers=workers,
                maximum_in_flight=maximum_in_flight,
            )
        )
        elapsed = time.perf_counter() - started
        mismatches = {
            camera_id: values
            for camera_id, _seconds, values, _nonsemantic in results
            if values
        }
        nonsemantic_differences = {
            camera_id: values
            for camera_id, _seconds, _mismatches, values in results
            if values
        }
        baseline_times = sorted(int(item["metadata_mtime_ns"]) for item in entries)
        baseline_elapsed = (
            (baseline_times[-1] - baseline_times[0]) / 1_000_000_000.0
            if len(baseline_times) > 1
            else 0.0
        )
        baseline_rate = (
            (len(baseline_times) - 1) / baseline_elapsed
            if baseline_elapsed > 0.0
            else None
        )
        optimized_rate = len(results) / max(elapsed, DATASET_CONSTRUCTOR_PARAM_VALIDATE_OPTIMIZER_EQUIVALENCE_OPTIMIZED_RATE)
        report = {
            "schema_version": "annotation_reprojection_export_equivalence_v1",
            "variant": variant_name,
            "real_camera_units": len(results),
            "synthetic_policy_cases": 6,
            "total_equivalence_cases": len(results) + 6,
            "exact_match": not mismatches,
            "mismatches": mismatches,
            "nonsemantic_legacy_differences": nonsemantic_differences,
            "elapsed_seconds": round(elapsed, DATASET_CONSTRUCTOR_DEFAULT_ELAPSED_SECONDS),
            "camera_units_per_second": round(optimized_rate, DATASET_CONSTRUCTOR_DEFAULT_CAMERA_UNITS_PER_SECOND),
            "observed_legacy_camera_units_per_second": (
                round(baseline_rate, DATASET_CONSTRUCTOR_DEFAULT_OBSERVED_LEGACY_CAMERA_UNITS_PER_SECOND) if baseline_rate is not None else None
            ),
            "observed_speedup": (
                round(optimized_rate / baseline_rate, DATASET_CONSTRUCTOR_DEFAULT_OBSERVED_SPEEDUP)
                if baseline_rate is not None and baseline_rate > 0.0
                else None
            ),
            "workers": workers,
            "maximum_in_flight": maximum_in_flight,
            "temporary_output": str(temporary_root),
            "baseline_sha256": sha256_file(baseline_path),
            "selections_sha256": canonical_json_sha256(selections),
        }
        atomic_write_json(
            baseline_root / "manifests" / "optimizer_equivalence.json", report
        )
        if mismatches:
            raise DatasetConstructorError(
                f"optimizer equivalence failed for {len(mismatches)} cameras"
            )
        return report

    def explain_selection(self, bridge_value: str, region_id: str) -> dict[str, Any]:
        bridge = next(
            (
                item
                for item in self.configuration.bridges
                if bridge_value.casefold()
                in {item.bridge_id.casefold(), item.site_folder.casefold(), _bridge_output_id(item).casefold()}
            ),
            None,
        )
        if bridge is None:
            raise DatasetConstructorError(f"unknown bridge: {bridge_value}")
        context = self._context(bridge)
        canonical = context["aliases"].get(region_id, region_id)
        document = self._selection_document()["bridges"][bridge.bridge_id]
        selections_by_group = document["selection_groups"]
        return {
            "bridge_id": bridge.bridge_id,
            "requested_region_id": region_id,
            "canonical_region_id": canonical,
            "source_cameras": sorted(context["source_cameras"].get(canonical, set())),
            "target_quality_screened_ranking": document["rankings"][
                "target_quality_screened"
            ].get(canonical, []),
            "target_geometric_ranking": document["rankings"][
                "target_geometric"
            ].get(canonical, []),
            "source_ranking": document["rankings"]["source"].get(canonical, []),
            "selections": {
                name: values.get(canonical, [])
                for name, values in sorted(selections_by_group.items())
            },
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="annotation-reprojection-dataset")
    parser.add_argument(
        "command",
        choices=(
            "plan",
            "build",
            "build-all",
            "status",
            "validate",
            "explain-selection",
            "capture-baseline",
            "benchmark-exporter",
            "validate-equivalence",
        ),
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--bridge")
    parser.add_argument("--region-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--maximum-in-flight", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        configuration = load_constructor_configuration(
            config_file=arguments.config, paths_file=arguments.paths
        )
        if arguments.command in {
            "build",
            "build-all",
            "benchmark-exporter",
            "validate-equivalence",
        }:
            cv2.setNumThreads(1)
        constructor = UniversalDatasetConstructor(configuration)
        if arguments.command == "plan":
            result: Any = constructor.plan()
        elif arguments.command == "build":
            if not arguments.variant:
                raise DatasetConstructorError("build requires --variant")
            result = {
                "manifest": str(
                    constructor.build(
                        arguments.variant,
                        resume=arguments.resume,
                        workers=arguments.workers,
                        maximum_in_flight=arguments.maximum_in_flight,
                    )
                )
            }
        elif arguments.command == "build-all":
            result = {
                "manifests": [
                    str(path)
                    for path in constructor.build_all(
                        resume=arguments.resume,
                        workers=arguments.workers,
                        maximum_in_flight=arguments.maximum_in_flight,
                    )
                ]
            }
        elif arguments.command == "validate":
            result = constructor.validate(arguments.variant)
        elif arguments.command == "explain-selection":
            if not arguments.bridge or not arguments.region_id:
                raise DatasetConstructorError(
                    "explain-selection requires --bridge and --region-id"
                )
            result = constructor.explain_selection(arguments.bridge, arguments.region_id)
        elif arguments.command == "capture-baseline":
            if not arguments.variant:
                raise DatasetConstructorError("capture-baseline requires --variant")
            result = {
                "baseline": str(constructor.capture_optimizer_baseline(arguments.variant))
            }
        elif arguments.command in {"benchmark-exporter", "validate-equivalence"}:
            if not arguments.variant:
                raise DatasetConstructorError(
                    f"{arguments.command} requires --variant"
                )
            result = constructor.validate_optimizer_equivalence(
                arguments.variant,
                workers=arguments.workers or DATASET_CONSTRUCTOR_DEFAULT_WORKERS,
                maximum_in_flight=arguments.maximum_in_flight or DATASET_CONSTRUCTOR_DEFAULT_MAXIMUM_IN_FLIGHT,
            )
        else:
            result = constructor.status()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (DatasetConstructorError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
