from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .hashing import canonical_json_sha256, sha256_bytes, sha256_file
from .models import Camera, PolygonLabel
from .config import relocated_path

# Module parameters. Explicit configuration overrides take precedence.
INPUTS_DEFAULT_SKIP_UNCALIBRATED_CAMERA_LABELS = False
INPUTS_LOAD_POLYGON_LABELS_LEN_COORDINATES_THRESHOLD = 6
INPUTS_LOAD_CAMERAS_EYE_SETTING = 3
INPUTS_DEFAULT_ATOL = 2e-05



class InputValidationError(ValueError):
    pass


def discover_polygon_label_files(mapping_gt_root: Path) -> tuple[Path, ...]:
    """Return annotation TXT files, excluding colocated project auxiliaries."""
    label_roots = sorted(
        (
            path
            for path in mapping_gt_root.iterdir()
            if path.is_dir() and path.name.casefold().startswith("labels_")
        ),
        key=lambda path: path.as_posix().casefold(),
    )
    search_roots = label_roots or [mapping_gt_root]
    return tuple(
        sorted(
            (path for root in search_roots for path in root.rglob("*.txt")),
            key=lambda path: path.as_posix().casefold(),
        )
    )


def build_image_index(image_root: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(image_root.rglob("*"), key=lambda item: item.as_posix().casefold()):
        if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png"}:
            key = path.stem.casefold()
            previous = result.get(key)
            resolved = path.resolve()
            if previous is not None and previous.resolve() != resolved:
                # Some project trees retain an exact MappingGT copy beside the
                # original flight image.  Treat byte-identical copies as one
                # immutable input, but continue to reject genuinely ambiguous
                # camera images with the same stem.
                if (
                    previous.stat().st_size != resolved.stat().st_size
                    or sha256_file(previous) != sha256_file(resolved)
                ):
                    raise InputValidationError(
                        f"duplicate image stem with different content: {path.stem}"
                    )
                result[key] = min(
                    (previous, resolved),
                    key=lambda candidate: (
                        len(candidate.relative_to(image_root.resolve()).parts),
                        candidate.as_posix().casefold(),
                    ),
                )
                continue
            result[key] = resolved
    return result


def load_cameras(camera_csv: Path, image_root: Path) -> tuple[Camera, ...]:
    # Explicit Labell3d binding CSVs never fall back to a different photograph.
    with camera_csv.open("r", encoding="utf-8-sig", newline="") as preview:
        header = next(csv.reader(preview), [])
    explicit = "labell3d_image_binding" in header
    image_index = {} if explicit else build_image_index(image_root)
    result: list[Camera] = []
    seen: set[str] = set()
    with camera_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "#name", "width", "height", "x", "y", "z", "R00", "R01", "R02",
            "R10", "R11", "R12", "R20", "R21", "R22", "fx", "fy", "cx",
            "cy", "skew", "k1", "k2", "k3", "k4", "t1", "t2",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise InputValidationError(f"camera CSV is missing columns: {sorted(missing)}")
        for row in reader:
            camera_id = Path(row["#name"].strip()).stem
            key = camera_id.casefold()
            if key in seen:
                raise InputValidationError(f"duplicate camera: {camera_id}")
            seen.add(key)
            rotation = np.asarray(
                [[float(row[f"R{i}{j}"]) for j in range(3)] for i in range(3)],
                dtype=np.float64,
            )
            if not np.allclose(rotation @ rotation.T, np.eye(INPUTS_LOAD_CAMERAS_EYE_SETTING), atol=INPUTS_DEFAULT_ATOL):
                raise InputValidationError(f"camera rotation is not orthonormal: {camera_id}")
            result.append(
                Camera(
                    camera_id=camera_id,
                    image_path=(relocated_path(Path(row["labell3d_image_binding"])).resolve(strict=True) if explicit and row.get("labell3d_image_binding") else image_index.get(key)),
                    width=int(row["width"]),
                    height=int(row["height"]),
                    center_world=np.asarray([float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64),
                    world_to_camera_rotation=rotation,
                    fx=float(row["fx"]), fy=float(row["fy"]),
                    cx=float(row["cx"]), cy=float(row["cy"]), skew=float(row["skew"]),
                    k1=float(row["k1"]), k2=float(row["k2"]),
                    k3=float(row["k3"]), k4=float(row["k4"]),
                    t1=float(row["t1"]), t2=float(row["t2"]),
                )
            )
    return tuple(result)


def _validate_polygon(vertices: list[tuple[float, float]], context: str) -> None:
    if len(vertices) < 3:
        raise InputValidationError(f"polygon needs at least three vertices: {context}")
    if any(not (np.isfinite(x) and np.isfinite(y)) for x, y in vertices):
        raise InputValidationError(f"polygon contains non-finite coordinates: {context}")
    polygon = Polygon(vertices)
    if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
        raise InputValidationError(f"polygon is not simple with positive area: {context}")


def load_polygon_labels(
    mapping_gt_root: Path,
    camera_dimensions: dict[str, tuple[int, int]],
    *,
    class_ids: Iterable[int] = (0,),
    label_enlargement_factor: float = 1.0,
    skip_uncalibrated_camera_labels: bool = INPUTS_DEFAULT_SKIP_UNCALIBRATED_CAMERA_LABELS,
) -> tuple[PolygonLabel, ...]:
    if float(label_enlargement_factor) != 1.0:
        raise InputValidationError(
            "AnnotationReprojection source labels must not be enlarged"
        )
    accepted_classes = set(class_ids)
    labels: list[PolygonLabel] = []
    # Some projects keep images, labels and photogrammetry outputs under one
    # root.  In that layout auxiliary TXT files (for example mesh shifts) are
    # not annotations.  Prefer explicitly named YOLO label trees when they
    # exist; retain the former recursive behavior for dedicated MappingGT
    # directories and tests.
    files = discover_polygon_label_files(mapping_gt_root)
    for path in files:
        relative = path.relative_to(mapping_gt_root).as_posix()
        camera_id = path.stem
        dimensions = camera_dimensions.get(camera_id.casefold())
        if dimensions is None:
            if skip_uncalibrated_camera_labels:
                continue
            raise InputValidationError(f"label has no calibrated camera: {relative}")
        width, height = dimensions
        raw_lines = path.read_bytes().splitlines(keepends=True)
        for line_number, raw_line in enumerate(raw_lines, start=1):
            stripped = raw_line.decode("utf-8-sig").strip()
            if not stripped:
                continue
            fields = stripped.split()
            try:
                class_id = int(fields[0])
                coordinates = [float(value) for value in fields[1:]]
            except (ValueError, IndexError) as exc:
                raise InputValidationError(f"invalid YOLO polygon row: {relative}:{line_number}") from exc
            if class_id not in accepted_classes:
                continue
            if len(coordinates) < INPUTS_LOAD_POLYGON_LABELS_LEN_COORDINATES_THRESHOLD or len(coordinates) % 2:
                raise InputValidationError(f"invalid coordinate count: {relative}:{line_number}")
            normalized = list(zip(coordinates[0::2], coordinates[1::2]))
            if any(x < 0 or x > 1 or y < 0 or y > 1 for x, y in normalized):
                raise InputValidationError(f"normalized coordinate outside image: {relative}:{line_number}")
            _validate_polygon(normalized, f"{relative}:{line_number}")
            pixels = [(x * width, y * height) for x, y in normalized]
            line_hash = sha256_bytes(raw_line)
            identity_payload = {
                "relative_path": relative,
                "line": line_number,
                "line_sha256": line_hash,
                "class_id": class_id,
            }
            region_id = "a3r_" + canonical_json_sha256(identity_payload)[:32]
            fingerprint = canonical_json_sha256(
                {"width": width, "height": height, "vertices": normalized, "factor": 1.0}
            )
            labels.append(
                PolygonLabel(
                    region_id=region_id,
                    class_id=class_id,
                    source_file=path.resolve(),
                    source_relative_path=relative,
                    source_line_number=line_number,
                    source_line_sha256=line_hash,
                    source_camera_id=camera_id,
                    normalized_vertices=tuple(normalized),
                    pixel_vertices=tuple(pixels),
                    image_width=width,
                    image_height=height,
                    effective_coordinate_fingerprint=fingerprint,
                )
            )
    return tuple(labels)
