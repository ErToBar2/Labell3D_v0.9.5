"""Read original polygons and measure the quality of saved observations."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from .hashing import canonical_json_sha256, sha256_bytes

ANNOTATION_PARAM_QUALITY_SCORE_RESOLUTION = 1e-06
ANNOTATION_PARAM_QUALITY_SCORE_APPEARANCE = 1e-06
ANNOTATION_DEFAULT_DIRECT = False
ANNOTATION_QUALITY_SCORE_ROUND_SETTING = 8
ANNOTATION_QUALITY_SCORE_ROUND_SETTING_2 = 0.3
ANNOTATION_DEFAULT_SALIENT_HIGHLIGHT_FRACTION = 0.0
ANNOTATION_DEFAULT_SALIENT_DARK_FRACTION = 0.0
ANNOTATION_HUMAN_POLYGONS_LEN_COORDINATES_THRESHOLD = 6
ANNOTATION_DEFAULT_TRANSVERSE_WIDTH_P20_PX = 0.0
ANNOTATION_DEFAULT_OCCUPIED_FEATURE_CELLS = 0.0
ANNOTATION_DEFAULT_SALIENT_FEATURE_CELLS = 0.0
ANNOTATION_DEFAULT_DAMAGE_SPECIFIC_CONTRAST = 0.0
ANNOTATION_DEFAULT_SHARPNESS = 0.0
ANNOTATION_QUALITY_SCORE_ROUND_SETTING_3 = 0.35
ANNOTATION_DEFAULT_DAMAGE_SPECIFIC_CONTRAST_2 = 0.02
ANNOTATION_DEFAULT_SHARPNESS_2 = 0.01


class AnnotationInputError(RuntimeError):
    pass


@dataclass(frozen=True)
class BridgeSpec:
    bridge_id: str
    site_folder: str
    project_key: str
    split: str
    paths_config: Path | None
    pipeline_config: Path | None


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


def _image_index(root: Path, *, direct: bool = ANNOTATION_DEFAULT_DIRECT) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted((root if direct else root / "images").glob("*"), key=lambda value: value.name.casefold()):
        if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png"}:
            key = path.stem.casefold()
            if key in result:
                raise AnnotationInputError(f"duplicate human image stem: {path.stem}")
            result[key] = path.resolve()
    return result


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
        raise AnnotationInputError(f"human labels/images are incomplete: {site}")
    values: list[HumanPolygon] = []
    for path in sorted(label_root.glob("*.txt"), key=lambda value: value.name.casefold()):
        image = images.get(path.stem.casefold())
        if image is None:
            raise AnnotationInputError(f"human label has no image: {path}")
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
                raise AnnotationInputError(f"invalid human polygon: {path}:{line_number}") from exc
            if class_id not in {0, 1}:
                raise AnnotationInputError(
                    f"unexpected human provenance class {class_id}: {path}:{line_number}"
                )
            if len(coordinates) < ANNOTATION_HUMAN_POLYGONS_LEN_COORDINATES_THRESHOLD or len(coordinates) % 2:
                raise AnnotationInputError(f"invalid polygon coordinate count: {path}:{line_number}")
            normalized = tuple(zip(coordinates[0::2], coordinates[1::2]))
            polygon = Polygon(normalized)
            if (
                any(x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0 for x, y in normalized)
                or polygon.is_empty
                or polygon.area <= 0.0
            ):
                raise AnnotationInputError(f"invalid human polygon geometry: {path}:{line_number}")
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


def _quality_score(metrics: dict[str, Any], baseline: dict[str, Any], settings: dict[str, Any]) -> float:
    source = settings["source"]
    resolution = min(
        1.0,
        float(metrics.get("transverse_width_p20_px", ANNOTATION_DEFAULT_TRANSVERSE_WIDTH_P20_PX))
        / max(float(source["minimum_transverse_width_px"]), ANNOTATION_PARAM_QUALITY_SCORE_RESOLUTION),
        float(metrics.get("occupied_feature_cells", ANNOTATION_DEFAULT_OCCUPIED_FEATURE_CELLS))
        / max(float(source["minimum_occupied_feature_cells"]), 1.0),
        float(metrics.get("salient_feature_cells", ANNOTATION_DEFAULT_SALIENT_FEATURE_CELLS))
        / max(float(source["minimum_salient_feature_cells"]), 1.0),
    )
    appearance = min(
        1.0,
        float(metrics.get("damage_specific_contrast", ANNOTATION_DEFAULT_DAMAGE_SPECIFIC_CONTRAST))
        / max(float(baseline.get("damage_specific_contrast", ANNOTATION_DEFAULT_DAMAGE_SPECIFIC_CONTRAST_2)), ANNOTATION_PARAM_QUALITY_SCORE_APPEARANCE),
        float(metrics.get("sharpness", ANNOTATION_DEFAULT_SHARPNESS))
        / max(float(baseline.get("sharpness", ANNOTATION_DEFAULT_SHARPNESS_2)), ANNOTATION_PARAM_QUALITY_SCORE_APPEARANCE),
    )
    exposure = max(
        float(metrics.get("salient_highlight_fraction", ANNOTATION_DEFAULT_SALIENT_HIGHLIGHT_FRACTION)),
        float(metrics.get("salient_dark_fraction", ANNOTATION_DEFAULT_SALIENT_DARK_FRACTION)),
    )
    appearance *= max(0.0, 1.0 - exposure)
    return round(ANNOTATION_QUALITY_SCORE_ROUND_SETTING_3 * resolution + ANNOTATION_QUALITY_SCORE_ROUND_SETTING_3 * appearance + ANNOTATION_QUALITY_SCORE_ROUND_SETTING_2, ANNOTATION_QUALITY_SCORE_ROUND_SETTING)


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
