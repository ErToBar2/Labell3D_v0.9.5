from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml
from PIL import Image

from .config import is_within, load_configuration, repository_root
from .hashing import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_sha256,
    sha256_file,
)
from .inputs import load_cameras
from .learnability import (
    _project_baseline,
    _source_decision,
    load_learnability_configuration,
    source_polygon_feature_metrics_rgb,
)
from .metrics import transverse_width_p20
from .rle import decode_binary_mask
from .semantic_experiment import HumanPolygon, _human_polygons, _polygon_mask
from .vectorization import vectorize_mask_p3

# Sampling and execution defaults.
HUMAN_PLUS_4_NR_PARAM_VECTOR_ROWS_EPSILON = 0.002


# Module parameters. Explicit configuration overrides take precedence.
HUMAN_PLUS_4_NR_LOAD_DATASET_CONFIGURATION_INT_SETTINGS_GET_SUGGESTIONS_PER_REGION_1_THRESHOLD = 3
HUMAN_PLUS_4_NR_LOAD_DATASET_CONFIGURATION_LEN_BRIDGE_VALUES_THRESHOLD = 3
HUMAN_PLUS_4_NR_DEFAULT_CONNECTIVITY = 8
HUMAN_PLUS_4_NR_VECTOR_ROWS_PIXELS_THRESHOLD = 3
HUMAN_PLUS_4_NR_AXIS_COVER_SPAN_THRESHOLD = 2
HUMAN_PLUS_4_NR_DEFAULT_SUGGESTIONS_PER_REGION = 1
HUMAN_PLUS_4_NR_DEFAULT_MINIMUM_P3_IOU = 0.98
HUMAN_PLUS_4_NR_DEFAULT_MINIMUM_NATIVE_IOU = 0.9
HUMAN_PLUS_4_NR_DEFAULT_MAXIMUM_VERTICES = 64
HUMAN_PLUS_4_NR_VALIDATE_MASK_SHAPE_THRESHOLD = 1120
HUMAN_PLUS_4_NR_VALIDATE_MASK_SHAPE_THRESHOLD_2 = 1216
HUMAN_PLUS_4_NR_VALIDATE_LEN_FIELDS_THRESHOLD = 7
HUMAN_PLUS_4_NR_DEFAULT_SCORE = 0.0



CONFIG_SCHEMA = "annotation_reprojection_human_plus_4_nr_config_v1"
PATHS_SCHEMA = "annotation_reprojection_human_plus_4_nr_paths_v1"
MANIFEST_SCHEMA = "annotation_reprojection_human_plus_4_nr_manifest_v1"


class HumanPlusFourError(RuntimeError):
    pass


@dataclass(frozen=True)
class DatasetPaths:
    human_raw_root: Path
    projection_processing_root: Path
    output_root: Path


@dataclass(frozen=True)
class Bridge:
    bridge_id: str
    site_folder: str
    paths_config: Path
    pipeline_config: Path
    spatial_run: str
    human_labels: Path | None = None
    source_images: Path | None = None


@dataclass(frozen=True)
class DatasetConfiguration:
    paths: DatasetPaths
    settings: dict[str, Any]
    bridges: tuple[Bridge, ...]
    source_quality_file: Path
    settings_sha256: str


@dataclass
class InstanceMask:
    instance_id: str
    mask: np.ndarray
    source_kind: str
    verdict: str
    score: float
    reason_codes: tuple[str, ...]
    source_region_id: str | None = None


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise HumanPlusFourError(f"cannot read configuration {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise HumanPlusFourError(f"configuration must contain an object: {path}")
    return value


def _resolved(base: Path, raw: Any, *, must_exist: bool) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise HumanPlusFourError("path configuration contains an empty value")
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    try:
        return candidate.resolve(strict=must_exist)
    except FileNotFoundError as exc:
        raise HumanPlusFourError(f"configured path is missing: {candidate}") from exc


def load_dataset_configuration(
    *, config_file: Path | None = None, paths_file: Path | None = None
) -> DatasetConfiguration:
    root = repository_root()
    config_path = (config_file or root / "configs" / "human_plus_4_nr.yaml").resolve()
    paths_path = (
        paths_file or root / "configs" / "human_plus_4_nr.paths.local.yaml"
    ).resolve()
    settings = _read_yaml(config_path)
    paths_raw = _read_yaml(paths_path)
    if settings.get("schema_version") != CONFIG_SCHEMA:
        raise HumanPlusFourError("unsupported Human+4 configuration schema")
    if paths_raw.get("schema_version") != PATHS_SCHEMA:
        raise HumanPlusFourError("unsupported Human+4 path schema")
    if float(settings.get("label_enlargement_factor", 0.0)) != 1.0:
        raise HumanPlusFourError("B-Human+4-NR requires unchanged 1.0 source labels")
    if int(settings.get("suggestions_per_region", -HUMAN_PLUS_4_NR_DEFAULT_SUGGESTIONS_PER_REGION)) != HUMAN_PLUS_4_NR_LOAD_DATASET_CONFIGURATION_INT_SETTINGS_GET_SUGGESTIONS_PER_REGION_1_THRESHOLD:
        raise HumanPlusFourError("B-Human+4-NR requires exactly three suggestions")
    if settings.get("human_label_classes") != [0] or int(settings.get("class_id", -1)) != 0:
        raise HumanPlusFourError("B-Human+4-NR is restricted to class-0 human and projected labels")
    paths = DatasetPaths(
        human_raw_root=_resolved(
            paths_path.parent, paths_raw.get("human_raw_root"), must_exist=True
        ),
        projection_processing_root=_resolved(
            paths_path.parent,
            paths_raw.get("projection_processing_root"),
            must_exist=True,
        ),
        output_root=_resolved(
            paths_path.parent, paths_raw.get("output_root"), must_exist=False
        ),
    )
    for protected in (paths.human_raw_root, paths.projection_processing_root):
        if is_within(paths.output_root, protected) or is_within(protected, paths.output_root):
            raise HumanPlusFourError(
                f"dataset output overlaps protected input tree: {protected}"
            )
    bridge_values = settings.get("bridges")
    if not isinstance(bridge_values, list) or len(bridge_values) != HUMAN_PLUS_4_NR_LOAD_DATASET_CONFIGURATION_LEN_BRIDGE_VALUES_THRESHOLD:
        raise HumanPlusFourError("B-Human+4-NR requires exactly bridges 01, 02 and 03")
    bridges: list[Bridge] = []
    for raw in bridge_values:
        if not isinstance(raw, dict):
            raise HumanPlusFourError("bridge configuration must be an object")
        site = str(raw.get("site_folder", ""))
        if site not in {"Br-01-LM", "Br-02-DA", "Br-03-DO"}:
            raise HumanPlusFourError(f"bridge is outside B-Human+4-NR scope: {site}")
        human = paths.human_raw_root / site / "labels_orig"
        mapping = paths.projection_processing_root / site / "3_Mapping" / "images"
        if not human.is_dir() or not mapping.is_dir():
            raise HumanPlusFourError(f"bridge inputs are incomplete: {site}")
        paths_config = (root / str(raw["paths_config"])).resolve(strict=True)
        pipeline_config = (root / str(raw["pipeline_config"])).resolve(strict=True)
        if not is_within(paths_config, root) or not is_within(pipeline_config, root):
            raise HumanPlusFourError("bridge configuration escapes the repository")
        bridges.append(
            Bridge(
                bridge_id=str(raw["bridge_id"]),
                site_folder=site,
                paths_config=paths_config,
                pipeline_config=pipeline_config,
                spatial_run=str(raw["spatial_run"]),
            )
        )
    source_quality_file = (
        root / str(settings["visibility"]["source_quality_config"])
    ).resolve(strict=True)
    return DatasetConfiguration(
        paths=paths,
        settings=settings,
        bridges=tuple(bridges),
        source_quality_file=source_quality_file,
        settings_sha256=canonical_json_sha256(settings),
    )


def _payload(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HumanPlusFourError(f"cannot read checkpoint {path}: {exc}") from exc
    payload = value.get("payload", value)
    if not isinstance(payload, dict):
        raise HumanPlusFourError(f"checkpoint payload is not an object: {path}")
    return payload


def _atomic_png(path: Path, image: np.ndarray) -> None:
    values = np.asarray(image)
    ok, encoded = cv2.imencode(".png", values)
    if not ok:
        raise HumanPlusFourError(f"cannot encode PNG: {path}")
    data = bytes(encoded)
    if path.is_file():
        if path.read_bytes() != data:
            raise HumanPlusFourError(f"completed PNG differs: {path}")
        return
    atomic_write_bytes(path, data)


def _atomic_text(path: Path, text: str) -> None:
    data = text.encode("utf-8")
    if path.is_file():
        if path.read_bytes() != data:
            raise HumanPlusFourError(f"completed text differs: {path}")
        return
    atomic_write_bytes(path, data)


def _link_or_copy(source: Path, target: Path) -> None:
    source = source.resolve(strict=True)
    if target.is_file():
        if target.stat().st_size != source.stat().st_size or sha256_file(target) != sha256_file(source):
            raise HumanPlusFourError(f"completed image differs: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        os.link(source, temporary)
    except OSError:
        shutil.copy2(source, temporary)
    os.replace(temporary, target)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )
    data = temporary.read_bytes()
    temporary.unlink()
    if path.is_file() and path.read_bytes() != data:
        raise HumanPlusFourError(f"completed CSV differs: {path}")
    if not path.is_file():
        atomic_write_bytes(path, data)


def _bridge_spec(bridge: Bridge) -> Any:
    # _human_polygons needs only these four attributes. Keeping the adapter
    # local avoids weakening the experiment configuration contract.
    return type(
        "HumanBridgeSpec",
        (),
        {
            "bridge_id": bridge.bridge_id,
            "site_folder": bridge.site_folder,
            "project_key": bridge.site_folder,
            "split": "train",
            "human_labels": bridge.human_labels,
            "source_images": bridge.source_images,
        },
    )()


def _source_quality(
    configuration: DatasetConfiguration,
    bridge: Bridge,
    polygons: tuple[HumanPolygon, ...],
) -> tuple[dict[str, dict[str, Any]], str]:
    settings = load_learnability_configuration(configuration.source_quality_file)
    image_root = configuration.paths.projection_processing_root / bridge.site_folder / "3_Mapping" / "images"
    image_index = {
        path.stem.casefold(): path
        for path in sorted(image_root.glob("*"), key=lambda value: value.name.casefold())
        if path.suffix.casefold() in {".jpg", ".jpeg", ".png"}
    }
    by_camera: dict[str, list[HumanPolygon]] = defaultdict(list)
    for polygon in polygons:
        by_camera[polygon.camera_id.casefold()].append(polygon)
    metrics: dict[str, dict[str, Any]] = {}
    for camera_key, values in sorted(by_camera.items()):
        image_path = image_index.get(camera_key)
        if image_path is None:
            raise HumanPlusFourError(f"human image is missing: {bridge.site_folder}/{camera_key}")
        with Image.open(image_path) as opened:
            image_rgb = np.asarray(opened.convert("RGB"))
        for polygon in values:
            metrics[polygon.observation_id] = source_polygon_feature_metrics_rgb(
                np.asarray(polygon.pixel_vertices, dtype=np.float64), image_rgb, settings
            )
    calibration = [metrics[item.observation_id] for item in polygons if item.class_id == 0]
    if not calibration:
        raise HumanPlusFourError(f"bridge has no class-0 source calibration: {bridge.bridge_id}")
    baseline = _project_baseline(calibration, settings)
    records: dict[str, dict[str, Any]] = {}
    for polygon in polygons:
        status, reasons = _source_decision(metrics[polygon.observation_id], baseline, settings)
        records[polygon.observation_id] = {
            "observation_id": polygon.observation_id,
            "camera_id": polygon.camera_id,
            "source_status": status,
            "reason_codes": list(reasons),
            "metrics": metrics[polygon.observation_id],
            "source_line_sha256": polygon.source_line_sha256,
            "provenance_class_id": polygon.class_id,
        }
    return records, canonical_json_sha256({"baseline": baseline, "records": records})


def _component_rle(component: dict[str, Any], *, accepted: bool) -> dict[str, Any] | None:
    if accepted:
        spatial = component.get("spatial_quality")
        if isinstance(spatial, dict) and bool(spatial.get("applied")):
            value = component.get("annotation_mask_rle")
            if isinstance(value, dict):
                return value
    for key in ("physical_mask_rle", "mask_rle"):
        value = component.get(key)
        if isinstance(value, dict):
            return value
    return None


def _canonical_groups(spatial_root: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    path = spatial_root / "hardened_exact_surface_overlap_groups.json"
    if not path.is_file():
        raise HumanPlusFourError(f"hardened alias checkpoint is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    aliases = {str(key): str(item) for key, item in value.get("aliases", {}).items()}
    groups = {str(key): list(map(str, item)) for key, item in value.get("groups", {}).items()}
    return aliases, groups


def _rank_suggestions(
    *,
    candidate_root: Path,
    aliases: dict[str, str],
    source_cameras: dict[str, set[str]],
    limit: int,
) -> tuple[dict[str, list[str]], dict[str, Path]]:
    rankings: dict[str, dict[str, float]] = defaultdict(dict)
    camera_paths: dict[str, Path] = {}
    for path in sorted(candidate_root.glob("*.json"), key=lambda value: value.name.casefold()):
        record = _payload(path)
        camera_id = str(record.get("camera_id", path.stem))
        camera_paths[camera_id] = path
        for candidate in record.get("candidates", []):
            source_region = str(candidate.get("region_id", ""))
            canonical = aliases.get(source_region, source_region)
            if not canonical or camera_id in source_cameras.get(canonical, set()):
                continue
            accepted = [
                component
                for component in candidate.get("components", [])
                if component.get("decision", {}).get("status") == "accepted"
                and _component_rle(component, accepted=True) is not None
            ]
            if not accepted:
                continue
            score = max(float(item.get("decision", {}).get("score", HUMAN_PLUS_4_NR_DEFAULT_SCORE)) for item in accepted)
            rankings[canonical][camera_id] = max(rankings[canonical].get(camera_id, -1.0), score)
    selected = {
        region_id: [
            camera_id
            for camera_id, _score in sorted(values.items(), key=lambda item: (-item[1], item[0]))[:limit]
        ]
        for region_id, values in sorted(rankings.items())
    }
    return selected, camera_paths


def _connected_masks(mask: np.ndarray) -> list[np.ndarray]:
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=HUMAN_PLUS_4_NR_DEFAULT_CONNECTIVITY)
    return [labels == index for index in range(1, count)]


def _vector_rows(mask: np.ndarray, *, stride: int) -> tuple[list[str], list[dict[str, Any]]]:
    height, width = mask.shape
    rows: list[str] = []
    diagnostics: list[dict[str, Any]] = []
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=HUMAN_PLUS_4_NR_DEFAULT_CONNECTIVITY
    )
    component_ids = sorted(
        range(1, count),
        key=lambda index: (-int(stats[index, cv2.CC_STAT_AREA]), index),
    )
    for component_index, label_id in enumerate(component_ids, 1):
        pixels = int(stats[label_id, cv2.CC_STAT_AREA])
        if pixels < HUMAN_PLUS_4_NR_VECTOR_ROWS_PIXELS_THRESHOLD:
            continue
        x0 = int(stats[label_id, cv2.CC_STAT_LEFT])
        y0 = int(stats[label_id, cv2.CC_STAT_TOP])
        component_width = int(stats[label_id, cv2.CC_STAT_WIDTH])
        component_height = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        # Vectorization cost is proportional to this tight ROI rather than the
        # 20.8-million-pixel source photograph.
        component = (
            labels[y0 : y0 + component_height, x0 : x0 + component_width] == label_id
        )
        try:
            vector = vectorize_mask_p3(
                component,
                stride_px=stride,
                minimum_p3_iou=HUMAN_PLUS_4_NR_DEFAULT_MINIMUM_P3_IOU,
                minimum_native_iou=HUMAN_PLUS_4_NR_DEFAULT_MINIMUM_NATIVE_IOU,
                maximum_boundary_p95_px=float(stride),
                maximum_vertices=HUMAN_PLUS_4_NR_DEFAULT_MAXIMUM_VERTICES,
            )
            vertices = np.asarray(vector.pixel_vertices, dtype=np.float64)
            method = vector.vectorization_method
            fidelity = float(vector.raster_iou)
        except ValueError:
            contours, _hierarchy = cv2.findContours(
                component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            epsilon = max(0.5, min(4.0, HUMAN_PLUS_4_NR_PARAM_VECTOR_ROWS_EPSILON * cv2.arcLength(contour, True)))
            vertices = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2).astype(np.float64)
            if len(vertices) < 3:
                continue
            method = "external_contour_fallback"
            fidelity = None
        vertices[:, 0] += x0
        vertices[:, 1] += y0
        vertices[:, 0] = np.clip(vertices[:, 0] / float(width), 0.0, 1.0)
        vertices[:, 1] = np.clip(vertices[:, 1] / float(height), 0.0, 1.0)
        coordinates = " ".join(f"{value:.6f}" for value in vertices.reshape(-1))
        rows.append(f"0 {coordinates}")
        diagnostics.append(
            {
                "component_index": component_index,
                "pixels": pixels,
                "vertices": int(len(vertices)),
                "method": method,
                "native_iou": fidelity,
            }
        )
    return rows, diagnostics


def _clamp_origin(value: int, length: int, tile: int) -> int:
    return max(0, min(int(value), max(0, int(length) - int(tile))))


def _axis_cover(
    minimum: int,
    maximum: int,
    *,
    length: int,
    tile: int,
    margin: int,
) -> list[int]:
    span = maximum - minimum + 1
    if span <= tile - HUMAN_PLUS_4_NR_AXIS_COVER_SPAN_THRESHOLD * margin:
        return [_clamp_origin((minimum + maximum - tile) // 2, length, tile)]
    step = max(1, tile - 2 * margin)
    first = _clamp_origin(minimum - margin, length, tile)
    last = _clamp_origin(maximum + margin - tile + 1, length, tile)
    values = [first]
    while values[-1] < last:
        values.append(min(last, values[-1] + step))
    return sorted(set(values))


def _seam_cost(
    foreground: np.ndarray,
    *,
    origin: int,
    tile: int,
    band: int,
    axis: int,
) -> int:
    length = foreground.shape[1] if axis == 1 else foreground.shape[0]
    total = 0
    for seam in (origin, origin + tile):
        if seam <= 0 or seam >= length:
            continue
        lo, hi = max(0, seam - band), min(length, seam + band + 1)
        stripe = foreground[:, lo:hi] if axis == 1 else foreground[lo:hi, :]
        total += int(np.count_nonzero(stripe))
    return total


def _refine_seam_origin(
    foreground: np.ndarray,
    preferred: int,
    *,
    tile: int,
    radius: int,
    band: int,
    axis: int,
) -> int:
    length = foreground.shape[1] if axis == 1 else foreground.shape[0]
    candidates = range(
        _clamp_origin(preferred - radius, length, tile),
        _clamp_origin(preferred + radius, length, tile) + 1,
        8,
    )
    return min(
        candidates,
        key=lambda value: (
            _seam_cost(foreground, origin=value, tile=tile, band=band, axis=axis),
            abs(value - preferred),
            value,
        ),
    )


def adaptive_tile_origins(mask: np.ndarray, settings: dict[str, Any]) -> list[tuple[int, int]]:
    """Return deterministic damage-centred tiles with low-damage seams.

    A component which fits in one tile receives a tile that contains it. Larger
    components receive overlapping coverage; internal seams are shifted within
    a bounded search to cross the fewest foreground pixels.
    """
    values = np.asarray(mask, dtype=bool)
    if values.ndim != 2:
        raise ValueError("adaptive tiling expects a two-dimensional mask")
    if not values.any():
        return []
    height, width = values.shape
    tile_width = int(settings["width"])
    tile_height = int(settings["height"])
    if width < tile_width or height < tile_height:
        raise ValueError("image is smaller than the configured tile")
    margin = int(settings["safe_margin_px"])
    radius = int(settings["seam_search_radius_px"])
    band = int(settings["seam_band_px"])
    origins: set[tuple[int, int]] = set()
    for component in _connected_masks(values):
        ys, xs = np.nonzero(component)
        x_values = _axis_cover(
            int(xs.min()), int(xs.max()), length=width, tile=tile_width, margin=margin
        )
        y_values = _axis_cover(
            int(ys.min()), int(ys.max()), length=height, tile=tile_height, margin=margin
        )
        if len(x_values) > 1:
            x_values = [
                _refine_seam_origin(
                    component,
                    item,
                    tile=tile_width,
                    radius=radius,
                    band=band,
                    axis=1,
                )
                for item in x_values
            ]
        if len(y_values) > 1:
            y_values = [
                _refine_seam_origin(
                    component,
                    item,
                    tile=tile_height,
                    radius=radius,
                    band=band,
                    axis=0,
                )
                for item in y_values
            ]
        origins.update((x, y) for y in y_values for x in x_values)
    return sorted(origins, key=lambda item: (item[1], item[0]))


def _tile_component_is_learnable(component: np.ndarray, settings: dict[str, Any]) -> bool:
    pixels = int(component.sum())
    if pixels < int(settings["minimum_fragment_pixels"]):
        return False
    stride = int(settings["stride_px"])
    occupied = cv2.resize(
        component.astype(np.uint8),
        (
            (component.shape[1] + stride - 1) // stride,
            (component.shape[0] + stride - 1) // stride,
        ),
        interpolation=cv2.INTER_AREA,
    )
    if int(np.count_nonzero(occupied)) < int(settings["minimum_occupied_p3_cells"]):
        return False
    return transverse_width_p20(component) >= float(settings["minimum_transverse_width_px"])


def _tile_instances(
    instances: list[InstanceMask],
    ignore: np.ndarray,
    *,
    x: int,
    y: int,
    settings: dict[str, Any],
) -> tuple[np.ndarray, list[InstanceMask], list[dict[str, Any]]]:
    width, height = int(settings["width"]), int(settings["height"])
    foreground = np.zeros((height, width), dtype=bool)
    tile_ignore = ignore[y : y + height, x : x + width].copy()
    accepted: list[InstanceMask] = []
    rows: list[dict[str, Any]] = []
    for instance in instances:
        for index, full_component in enumerate(_connected_masks(instance.mask), 1):
            ys, xs = np.nonzero(full_component)
            if not len(xs):
                continue
            local = full_component[y : y + height, x : x + width]
            if not local.any():
                continue
            fully_contained = bool(
                int(xs.min()) >= x
                and int(xs.max()) < x + width
                and int(ys.min()) >= y
                and int(ys.max()) < y + height
            )
            unavoidable = bool(
                int(xs.max()) - int(xs.min()) + 1 > width
                or int(ys.max()) - int(ys.min()) + 1 > height
            )
            learnable = _tile_component_is_learnable(local, settings)
            keep = learnable and (fully_contained or unavoidable)
            if keep:
                foreground |= local
                accepted.append(
                    InstanceMask(
                        instance_id=f"{instance.instance_id}__c{index}",
                        mask=local,
                        source_kind=instance.source_kind,
                        verdict=instance.verdict,
                        score=instance.score,
                        reason_codes=instance.reason_codes,
                        source_region_id=instance.source_region_id,
                    )
                )
            else:
                tile_ignore |= local
            rows.append(
                {
                    "instance_id": instance.instance_id,
                    "component_index": index,
                    "pixels": int(local.sum()),
                    "fully_contained": fully_contained,
                    "unavoidable_cut": unavoidable,
                    "p3_learnable": learnable,
                    "tile_verdict": "foreground" if keep else "ignore_255",
                }
            )
    tile_ignore &= ~foreground
    semantic = np.zeros((height, width), dtype=np.uint8)
    semantic[tile_ignore] = 255
    semantic[foreground] = 1
    return semantic, accepted, rows


class HumanPlusFourConstructor:
    def __init__(self, configuration: DatasetConfiguration):
        self.configuration = configuration
        self.root = configuration.paths.output_root
        self.metadata_root = self.root / "metadata"

    def _bridge_context(self, bridge: Bridge) -> dict[str, Any]:
        loaded = load_configuration(
            paths_file=bridge.paths_config,
            pipeline_file=bridge.pipeline_config,
            policy_file=repository_root() / "configs" / "review_policy.yaml",
        )
        spatial_root = loaded.paths.run_root / bridge.spatial_run
        required = (
            spatial_root / "run_manifest.json",
            spatial_root / "summary.json",
            spatial_root / "checkpoints" / "candidate_learnability.manifest.json",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise HumanPlusFourError(
                f"bridge analytical checkpoint is incomplete ({bridge.site_folder}): {missing}"
            )
        aliases, groups = _canonical_groups(spatial_root)
        fast_manifest = None
        manifest = json.loads((spatial_root / "run_manifest.json").read_text(encoding="utf-8"))
        quality_parent = loaded.paths.run_root / str(manifest["base_effective_quality_run"])
        quality_manifest = json.loads((quality_parent / "run_manifest.json").read_text(encoding="utf-8"))
        robust_root = loaded.paths.run_root / str(quality_manifest["parent_run"])
        robust_manifest = json.loads((robust_root / "run_manifest.json").read_text(encoding="utf-8"))
        fast_root = loaded.paths.run_root / str(robust_manifest["parent_run"])
        input_manifest_path = fast_root / "input_manifest.json"
        if not input_manifest_path.is_file():
            raise HumanPlusFourError(f"projection input manifest is missing: {input_manifest_path}")
        fast_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
        labels = list(fast_manifest.get("labels", []))
        source_cameras: dict[str, set[str]] = defaultdict(set)
        for label in labels:
            region = str(label["region_id"])
            canonical = aliases.get(region, region)
            source_cameras[canonical].add(str(label["source_camera_id"]))
        for canonical, members in groups.items():
            for member in members:
                source_cameras[canonical].update(source_cameras.get(member, set()))
        cameras = {
            camera.camera_id: camera
            for camera in load_cameras(loaded.paths.camera_csv, loaded.paths.image_root)
        }
        return {
            "loaded": loaded,
            "spatial_root": spatial_root,
            "aliases": aliases,
            "groups": groups,
            "labels": labels,
            "source_cameras": source_cameras,
            "cameras": cameras,
            "checkpoint_hashes": {
                path.name: sha256_file(path) for path in required
            },
        }

    def _compose_camera(
        self,
        *,
        bridge: Bridge,
        context: dict[str, Any],
        camera_id: str,
        human: list[HumanPolygon],
        human_quality: dict[str, dict[str, Any]],
        candidate_path: Path | None,
    ) -> tuple[Path, np.ndarray, np.ndarray, list[InstanceMask], list[dict[str, Any]]]:
        camera = context["cameras"].get(camera_id)
        if camera is None or camera.image_path is None:
            raise HumanPlusFourError(f"selected camera has no image: {bridge.site_folder}/{camera_id}")
        height, width = int(camera.height), int(camera.width)
        foreground_instances: list[InstanceMask] = []
        ignore = np.zeros((height, width), dtype=bool)
        records: list[dict[str, Any]] = []
        aliases: dict[str, str] = context["aliases"]
        source_lookup = {
            (str(item["source_camera_id"]), str(item.get("source_line_sha256", ""))): str(item["region_id"])
            for item in context["labels"]
        }
        human_region_ids: set[str] = set()
        for polygon in human:
            quality = human_quality[polygon.observation_id]
            mask = _polygon_mask(polygon.normalized_vertices, width, height)
            region = source_lookup.get((camera_id, polygon.source_line_sha256))
            canonical = aliases.get(region, region) if region else None
            if canonical:
                human_region_ids.add(canonical)
            accepted = quality["source_status"] == "trainable_source"
            if accepted:
                foreground_instances.append(
                    InstanceMask(
                        instance_id=polygon.observation_id,
                        mask=mask,
                        source_kind="human",
                        verdict="accepted",
                        score=1.0,
                        reason_codes=tuple(map(str, quality.get("reason_codes", []))),
                        source_region_id=canonical,
                    )
                )
            else:
                ignore |= mask
            records.append(
                {
                    "instance_id": polygon.observation_id,
                    "source_kind": "human",
                    "provenance_class_id": polygon.class_id,
                    "source_line_sha256": polygon.source_line_sha256,
                    "region_id": canonical,
                    "verdict": "foreground" if accepted else "ignore_255",
                    "reason_codes": quality.get("reason_codes", []),
                }
            )
        projected_by_region: dict[str, list[tuple[np.ndarray, float, tuple[str, ...], str]]] = defaultdict(list)
        if candidate_path is not None:
            candidate_record = _payload(candidate_path)
            for candidate in candidate_record.get("candidates", []):
                source_region = str(candidate.get("region_id", ""))
                canonical = aliases.get(source_region, source_region)
                for component in candidate.get("components", []):
                    decision = component.get("decision", {})
                    accepted = decision.get("status") == "accepted"
                    rle = _component_rle(component, accepted=accepted)
                    if rle is None:
                        continue
                    mask = decode_binary_mask(rle)
                    if mask.shape != (height, width):
                        raise HumanPlusFourError(
                            f"candidate mask shape mismatch: {bridge.site_folder}/{camera_id}/{canonical}"
                        )
                    reasons = tuple(map(str, decision.get("reason_codes", [])))
                    if accepted:
                        # The authored annotation is authoritative in its own
                        # camera. Do not duplicate it with a projected alias.
                        if canonical not in human_region_ids:
                            projected_by_region[canonical].append(
                                (mask, float(decision.get("score", HUMAN_PLUS_4_NR_DEFAULT_SCORE)), reasons, source_region)
                            )
                    else:
                        ignore |= mask
                    records.append(
                        {
                            "instance_id": f"{canonical}::{camera_id}::{component.get('component_id')}",
                            "source_kind": "projected",
                            "region_id": canonical,
                            "source_region_id": source_region,
                            "component_id": component.get("component_id"),
                            "verdict": "foreground" if accepted else "ignore_255",
                            "pipeline_status": decision.get("status"),
                            "score": decision.get("score"),
                            "reason_codes": list(reasons),
                        }
                    )
        # Canonical region union removes duplicate components; score-first
        # ownership prevents different aliases from writing the same pixels.
        occupied = np.zeros((height, width), dtype=bool)
        occupied |= np.logical_or.reduce(
            [item.mask for item in foreground_instances],
            initial=np.zeros((height, width), dtype=bool),
        )
        projected_regions: list[tuple[str, np.ndarray, float, tuple[str, ...], str]] = []
        for region, values in projected_by_region.items():
            union = np.logical_or.reduce([item[0] for item in values])
            best = max(values, key=lambda item: (item[1], item[3]))
            projected_regions.append((region, union, best[1], best[2], best[3]))
        for region, mask, score, reasons, source_region in sorted(
            projected_regions, key=lambda item: (-item[2], item[0])
        ):
            owned = mask & ~occupied
            if not owned.any():
                continue
            occupied |= owned
            foreground_instances.append(
                InstanceMask(
                    instance_id=f"{region}::{camera_id}",
                    mask=owned,
                    source_kind="projected",
                    verdict="accepted",
                    score=score,
                    reason_codes=reasons,
                    source_region_id=source_region,
                )
            )
        foreground = np.logical_or.reduce(
            [item.mask for item in foreground_instances],
            initial=np.zeros((height, width), dtype=bool),
        )
        ignore &= ~foreground
        return camera.image_path, foreground, ignore, foreground_instances, records

    def build(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        identity_inputs: dict[str, Any] = {
            "schema_version": "annotation_reprojection_human_plus_4_nr_identity_v1",
            "settings_sha256": self.configuration.settings_sha256,
            "bridges": {},
        }
        contexts: dict[str, dict[str, Any]] = {}
        polygons_by_bridge: dict[str, tuple[HumanPolygon, ...]] = {}
        quality_by_bridge: dict[str, dict[str, dict[str, Any]]] = {}
        selections_by_bridge: dict[str, dict[str, list[str]]] = {}
        camera_checkpoints_by_bridge: dict[str, dict[str, Path]] = {}
        human_by_bridge_camera: dict[str, dict[str, list[HumanPolygon]]] = {}
        for bridge in self.configuration.bridges:
            context = self._bridge_context(bridge)
            contexts[bridge.bridge_id] = context
            discovered_polygons = _human_polygons(
                _bridge_spec(bridge),
                self.configuration.paths.human_raw_root,
                self.configuration.paths.projection_processing_root,
            )
            # labels_orig also contains later class-1 annotations in these
            # projects. This dataset intentionally excludes them completely:
            # they do not enter masks, labels, quality calibration or metadata.
            polygons = tuple(item for item in discovered_polygons if item.class_id == 0)
            if not polygons or any(item.class_id != 0 for item in polygons):
                raise HumanPlusFourError(
                    f"class-0 human inventory is empty or contaminated: {bridge.site_folder}"
                )
            polygons_by_bridge[bridge.bridge_id] = polygons
            quality, quality_hash = _source_quality(self.configuration, bridge, polygons)
            quality_by_bridge[bridge.bridge_id] = quality
            by_camera: dict[str, list[HumanPolygon]] = defaultdict(list)
            for polygon in polygons:
                by_camera[polygon.camera_id].append(polygon)
            human_by_bridge_camera[bridge.bridge_id] = by_camera
            candidate_root = context["spatial_root"] / "checkpoints" / "candidate_learnability"
            selections, checkpoint_paths = _rank_suggestions(
                candidate_root=candidate_root,
                aliases=context["aliases"],
                source_cameras=context["source_cameras"],
                limit=int(self.configuration.settings["suggestions_per_region"]),
            )
            selections_by_bridge[bridge.bridge_id] = selections
            camera_checkpoints_by_bridge[bridge.bridge_id] = checkpoint_paths
            identity_inputs["bridges"][bridge.bridge_id] = {
                "checkpoint_hashes": context["checkpoint_hashes"],
                "human_source_quality_sha256": quality_hash,
                "human_line_hashes": sorted(item.source_line_sha256 for item in polygons),
                "selection_sha256": canonical_json_sha256(selections),
            }
        run_identity = canonical_json_sha256(identity_inputs)
        identity_path = self.metadata_root / "dataset_identity.json"
        identity_document = {**identity_inputs, "run_identity": run_identity}
        if identity_path.is_file():
            existing = json.loads(identity_path.read_text(encoding="utf-8"))
            if existing != identity_document:
                raise HumanPlusFourError(
                    "dataset inputs/configuration changed; use a new output directory"
                )
        else:
            atomic_write_json(identity_path, identity_document)

        full_rows: list[dict[str, Any]] = []
        tile_rows: list[dict[str, Any]] = []
        all_train_images: list[str] = []
        full_folder = str(self.configuration.settings["output"]["full_frame_folder"])
        tile_settings = self.configuration.settings["tiling"]
        for bridge in self.configuration.bridges:
            context = contexts[bridge.bridge_id]
            human_by_camera = human_by_bridge_camera[bridge.bridge_id]
            selections = selections_by_bridge[bridge.bridge_id]
            nominated_cameras = {
                camera_id for cameras in selections.values() for camera_id in cameras
            }
            selected_cameras = sorted(set(human_by_camera) | nominated_cameras)
            bridge_full = self.root / full_folder / bridge.site_folder
            for camera_index, camera_id in enumerate(selected_cameras, 1):
                image_path, foreground, ignore, instances, observations = self._compose_camera(
                    bridge=bridge,
                    context=context,
                    camera_id=camera_id,
                    human=human_by_camera.get(camera_id, []),
                    human_quality=quality_by_bridge[bridge.bridge_id],
                    candidate_path=camera_checkpoints_by_bridge[bridge.bridge_id].get(camera_id),
                )
                image_target = bridge_full / "images" / image_path.name
                mask_target = bridge_full / "masks" / f"{camera_id}.png"
                label_target = bridge_full / "labels" / f"{camera_id}.txt"
                _link_or_copy(image_path, image_target)
                full_mask = np.zeros(foreground.shape, dtype=np.uint8)
                full_mask[ignore] = 255
                full_mask[foreground] = 1
                _atomic_png(mask_target, full_mask)
                instance_rows: list[str] = []
                vector_diagnostics: list[dict[str, Any]] = []
                for instance in instances:
                    rows, diagnostics = _vector_rows(
                        instance.mask, stride=int(tile_settings["stride_px"])
                    )
                    instance_rows.extend(rows)
                    vector_diagnostics.extend(
                        {**item, "instance_id": instance.instance_id} for item in diagnostics
                    )
                _atomic_text(label_target, "".join(f"{row}\n" for row in instance_rows))
                image_metadata = {
                    "schema_version": "annotation_reprojection_human_plus_4_nr_image_v1",
                    "bridge_id": bridge.bridge_id,
                    "site_folder": bridge.site_folder,
                    "camera_id": camera_id,
                    "source_image_sha256": sha256_file(image_path),
                    "human_source_image": camera_id in human_by_camera,
                    "nominated_suggestion": camera_id in nominated_cameras,
                    "foreground_pixels": int(foreground.sum()),
                    "ignore_pixels": int(ignore.sum()),
                    "instance_label_rows": len(instance_rows),
                    "observations": observations,
                    "vectorization": vector_diagnostics,
                }
                image_metadata_path = bridge_full / "metadata" / f"{camera_id}.json"
                atomic_write_json(image_metadata_path, image_metadata)
                full_rows.append(
                    {
                        "bridge_id": bridge.bridge_id,
                        "camera_id": camera_id,
                        "image": image_target.relative_to(self.root).as_posix(),
                        "mask": mask_target.relative_to(self.root).as_posix(),
                        "labels": label_target.relative_to(self.root).as_posix(),
                        "metadata": image_metadata_path.relative_to(self.root).as_posix(),
                        "foreground_pixels": int(foreground.sum()),
                        "ignore_pixels": int(ignore.sum()),
                        "human_source_image": camera_id in human_by_camera,
                        "nominated_suggestion": camera_id in nominated_cameras,
                    }
                )
                # One decode feeds every overlapping tile from this camera.
                # The selected full-frame copy is lossless with respect to the
                # original file; PNG encoding is used only for training crops.
                with Image.open(image_path) as opened:
                    image_rgb = np.asarray(opened.convert("RGB"))
                for x, y in adaptive_tile_origins(foreground, tile_settings):
                    tile_mask, tile_instances, component_rows = _tile_instances(
                        instances, ignore, x=x, y=y, settings=tile_settings
                    )
                    if not np.any(tile_mask == 1):
                        continue
                    tile_rgb = image_rgb[
                        y : y + int(tile_settings["height"]),
                        x : x + int(tile_settings["width"]),
                    ]
                    if tile_rgb.shape[:2] != (
                        int(tile_settings["height"]), int(tile_settings["width"])
                    ):
                        raise HumanPlusFourError(f"tile escapes image: {camera_id}/{x}/{y}")
                    tile_id = f"{bridge.bridge_id}__{camera_id}__x{x:04d}_y{y:04d}"
                    tile_image_target = self.root / "images" / "train" / f"{tile_id}.png"
                    tile_mask_target = self.root / "masks" / "train" / f"{tile_id}.png"
                    tile_label_target = self.root / "labels" / "train" / f"{tile_id}.txt"
                    _atomic_png(tile_image_target, cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2BGR))
                    _atomic_png(tile_mask_target, tile_mask)
                    tile_label_rows: list[str] = []
                    tile_vectors: list[dict[str, Any]] = []
                    occupied = np.zeros(tile_mask.shape, dtype=bool)
                    for instance in sorted(tile_instances, key=lambda item: (-item.score, item.instance_id)):
                        owned = instance.mask & ~occupied
                        if not owned.any():
                            continue
                        occupied |= owned
                        rows, diagnostics = _vector_rows(
                            owned, stride=int(tile_settings["stride_px"])
                        )
                        tile_label_rows.extend(rows)
                        tile_vectors.extend(
                            {**item, "instance_id": instance.instance_id} for item in diagnostics
                        )
                    if not tile_label_rows:
                        raise HumanPlusFourError(
                            f"positive semantic tile has no instance labels: {tile_id}"
                        )
                    _atomic_text(
                        tile_label_target, "".join(f"{row}\n" for row in tile_label_rows)
                    )
                    relative_image = tile_image_target.relative_to(self.root).as_posix()
                    all_train_images.append(relative_image)
                    tile_rows.append(
                        {
                            "tile_id": tile_id,
                            "bridge_id": bridge.bridge_id,
                            "camera_id": camera_id,
                            "x": x,
                            "y": y,
                            "foreground_pixels": int(np.count_nonzero(tile_mask == 1)),
                            "ignore_pixels": int(np.count_nonzero(tile_mask == 255)),
                            "instance_rows": len(tile_label_rows),
                            "component_decisions": component_rows,
                            "vectorization": tile_vectors,
                            "image": relative_image,
                            "mask": tile_mask_target.relative_to(self.root).as_posix(),
                            "labels": tile_label_target.relative_to(self.root).as_posix(),
                        }
                    )
                print(
                    f"[{bridge.bridge_id}] {camera_index}/{len(selected_cameras)} "
                    f"{camera_id} foreground={int(foreground.sum())} ignore={int(ignore.sum())}",
                    flush=True,
                )
        for kind in ("images", "masks", "labels"):
            for split in ("train", "valid", "test"):
                (self.root / kind / split).mkdir(parents=True, exist_ok=True)
        _atomic_text(
            self.root / "train.txt",
            "".join(f"./{item}\n" for item in sorted(all_train_images)),
        )
        _atomic_text(self.root / "valid.txt", "")
        _atomic_text(self.root / "test.txt", "")
        _atomic_text(
            self.root / "data.yaml",
            "path: .\ntrain: train.txt\nval: valid.txt\ntest: test.txt\n"
            "masks_dir: masks\n\nnames:\n  0: RebarSpallation\n",
        )
        _write_csv(self.metadata_root / "full_frame_images.csv", full_rows)
        _write_csv(self.metadata_root / "train_tiles.csv", tile_rows)
        atomic_write_json(
            self.metadata_root / "camera_selections.json",
            {
                "schema_version": "annotation_reprojection_human_plus_4_nr_selections_v1",
                "suggestions_per_region": 3,
                "bridges": selections_by_bridge,
            },
        )
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "dataset_id": str(self.configuration.settings["dataset_id"]),
            "run_identity": run_identity,
            "bridges": [bridge.site_folder for bridge in self.configuration.bridges],
            "human_provenance_classes": [0],
            "excluded_human_provenance_classes": [1],
            "projection_seed_class": 0,
            "suggestions_per_region": 3,
            "visibility_failure_encoding": 255,
            "spatial_restrictions_applied_without_review": False,
            "semantic_values": {"background": 0, "foreground": 1, "ignore": 255},
            "tile_size": [int(tile_settings["width"]), int(tile_settings["height"])],
            "adaptive_overlap": True,
            "valid_and_test_empty": True,
            "counts": {
                "full_frame_images": len(full_rows),
                "train_tiles": len(tile_rows),
                "human_polygons": sum(len(value) for value in polygons_by_bridge.values()),
                "class0_projection_regions": sum(
                    len(value) for value in selections_by_bridge.values()
                ),
                "nominated_region_camera_pairs": sum(
                    len(cameras)
                    for bridge_values in selections_by_bridge.values()
                    for cameras in bridge_values.values()
                ),
            },
        }
        manifest_path = self.metadata_root / "dataset_manifest.json"
        atomic_write_json(manifest_path, manifest)
        self.validate()
        return manifest_path

    def validate(self) -> dict[str, Any]:
        manifest_path = self.metadata_root / "dataset_manifest.json"
        if not manifest_path.is_file():
            raise HumanPlusFourError("dataset is not complete")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != MANIFEST_SCHEMA:
            raise HumanPlusFourError("dataset manifest has an unsupported schema")
        train_sets: dict[str, set[str]] = {}
        for kind in ("images", "masks", "labels"):
            train_sets[kind] = {path.stem for path in (self.root / kind / "train").glob("*") if path.is_file()}
            for split in ("valid", "test"):
                if any((self.root / kind / split).iterdir()):
                    raise HumanPlusFourError(f"{kind}/{split} must remain empty")
        if not train_sets["images"] or len(set(map(frozenset, train_sets.values()))) != 1:
            raise HumanPlusFourError("train images, masks and labels are not a non-empty one-to-one set")
        for stem in sorted(train_sets["masks"]):
            mask = np.asarray(Image.open(self.root / "masks" / "train" / f"{stem}.png"))
            if mask.shape != (HUMAN_PLUS_4_NR_VALIDATE_MASK_SHAPE_THRESHOLD, HUMAN_PLUS_4_NR_VALIDATE_MASK_SHAPE_THRESHOLD_2) or mask.dtype != np.uint8:
                raise HumanPlusFourError(f"invalid train mask shape/type: {stem}")
            if not set(np.unique(mask)).issubset({0, 1, 255}) or not np.any(mask == 1):
                raise HumanPlusFourError(f"invalid or non-positive train mask: {stem}")
            label_path = self.root / "labels" / "train" / f"{stem}.txt"
            lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not lines:
                raise HumanPlusFourError(f"positive tile has empty instance labels: {stem}")
            for line in lines:
                fields = line.split()
                if fields[0] != "0" or len(fields) < HUMAN_PLUS_4_NR_VALIDATE_LEN_FIELDS_THRESHOLD or len(fields) % 2 == 0:
                    raise HumanPlusFourError(f"invalid instance row: {label_path}")
                coordinates = list(map(float, fields[1:]))
                if any(value < 0.0 or value > 1.0 for value in coordinates):
                    raise HumanPlusFourError(f"instance row escapes normalized bounds: {label_path}")
        report = {
            "schema_version": "annotation_reprojection_human_plus_4_nr_validation_v1",
            "valid": True,
            "train_items": len(train_sets["images"]),
            "valid_items": 0,
            "test_items": 0,
            "manifest_sha256": sha256_file(manifest_path),
        }
        atomic_write_json(self.metadata_root / "validation.json", report)
        return report

    def status(self) -> dict[str, Any]:
        manifest = self.metadata_root / "dataset_manifest.json"
        return {
            "output_root": str(self.root),
            "complete": manifest.is_file(),
            "manifest": str(manifest),
            "train_images": len(list((self.root / "images" / "train").glob("*")))
            if (self.root / "images" / "train").is_dir()
            else 0,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="annotation-reprojection-human-plus-4-nr")
    parser.add_argument("command", choices=("build", "validate", "status"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--paths", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        configuration = load_dataset_configuration(
            config_file=arguments.config, paths_file=arguments.paths
        )
        constructor = HumanPlusFourConstructor(configuration)
        if arguments.command == "build":
            result: Any = {"manifest": str(constructor.build())}
        elif arguments.command == "validate":
            result = constructor.validate()
        else:
            result = constructor.status()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (HumanPlusFourError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
