"""Bridge inputs, tile selection and output helpers for the dataset constructor."""
from __future__ import annotations
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import yaml
from .hashing import atomic_write_bytes
from .metrics import transverse_width_p20
from .human_annotations import _human_polygons, _polygon_mask

DATASET_DEFAULT_CONNECTIVITY = 8
DATASET_AXIS_COVER_SPAN_THRESHOLD = 2


class DatasetInputError(RuntimeError):
    pass


@dataclass(frozen=True)
class Bridge:
    bridge_id: str
    site_folder: str
    paths_config: Path
    pipeline_config: Path
    spatial_run: str
    human_labels: Path | None = None
    source_images: Path | None = None


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DatasetInputError(f"cannot read configuration {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetInputError(f"configuration must contain an object: {path}")
    return value


def _resolved(base: Path, raw: Any, *, must_exist: bool) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise DatasetInputError("path configuration contains an empty value")
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    try:
        return candidate.resolve(strict=must_exist)
    except FileNotFoundError as exc:
        raise DatasetInputError(f"configured path is missing: {candidate}") from exc


def _payload(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetInputError(f"cannot read checkpoint {path}: {exc}") from exc
    payload = value.get("payload", value)
    if not isinstance(payload, dict):
        raise DatasetInputError(f"checkpoint payload is not an object: {path}")
    return payload


def _atomic_png(path: Path, image: np.ndarray) -> None:
    values = np.asarray(image)
    ok, encoded = cv2.imencode(".png", values)
    if not ok:
        raise DatasetInputError(f"cannot encode PNG: {path}")
    data = bytes(encoded)
    if path.is_file():
        if path.read_bytes() != data:
            raise DatasetInputError(f"completed PNG differs: {path}")
        return
    atomic_write_bytes(path, data)


def _atomic_text(path: Path, text: str) -> None:
    data = text.encode("utf-8")
    if path.is_file():
        if path.read_bytes() != data:
            raise DatasetInputError(f"completed text differs: {path}")
        return
    atomic_write_bytes(path, data)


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
        raise DatasetInputError(f"completed CSV differs: {path}")
    if not path.is_file():
        atomic_write_bytes(path, data)


def _bridge_spec(bridge: Bridge) -> Any:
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


def _canonical_groups(spatial_root: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    path = spatial_root / "hardened_exact_surface_overlap_groups.json"
    if not path.is_file():
        raise DatasetInputError(f"hardened alias checkpoint is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    aliases = {str(key): str(item) for key, item in value.get("aliases", {}).items()}
    groups = {str(key): list(map(str, item)) for key, item in value.get("groups", {}).items()}
    return aliases, groups


def _connected_masks(mask: np.ndarray) -> list[np.ndarray]:
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=DATASET_DEFAULT_CONNECTIVITY)
    return [labels == index for index in range(1, count)]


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
    if span <= tile - DATASET_AXIS_COVER_SPAN_THRESHOLD * margin:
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
