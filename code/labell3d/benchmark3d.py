"""Portable BR-05 submissions and CPU scoring under the paper protocol."""

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import shapely

from . import benchmark_runs
from .benchmark_submission import RUNS_COMMENT
from .runtime import bootstrap
from .prediction_viewer.geometry import cell_uv, read_shapes
from .prediction_viewer.scoring import instance_matches, metrics, packed


PROTOCOL = "ubid-er-3d.br05.paper.v1"
MESH_SHA256 = "0238c477f6ae2cf4beba14b2351c165673a116c032f38d2978842013b7a454a7"
GRID_SHA256 = "7a910ab76dbcb5608b3e4fe71ef48de29d672e1dd45e6745cd4ea7a59eddee71"
REFERENCE_SHA256 = "8fe86e8bd2ace04d48a07513a9ad65f68a352f61a1bc5a3d8a83b2b108b4c996"
FACE_AREAS_SHA256 = "d81ade01beb6288e2cfe83c816be8b1921ac68bd2cc25eca6764c0a49da79604"
THRESHOLDS = (0.01, 0.25, 0.50, 0.90)
REFERENCE_IDS = tuple(f"GT-{number:03d}" for number in range(1, 31) if number not in (19, 24))
MANIFEST = {
    "protocol": PROTOCOL,
    "bridge": "BR-05",
    "mesh_sha256": MESH_SHA256,
    "face_cell_resolutions_sha256": GRID_SHA256,
    "reference_sha256": REFERENCE_SHA256,
    "nominal_cell_edge_m": 0.005,
}
MAX_ARCHIVE_BYTES = 128 * 1024**2
MAX_UPLOAD_BYTES = 32 * 1024**2
MAX_CELL_ROWS = 24_000_000
MAX_GROUPS = 20_000
CELL_DTYPE = np.dtype([
    ("face_id", "<u4"), ("u", "<u4"), ("v", "<u4"),
    ("orientation", "u1"), ("resolution", "<u4"),
])


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _projection_filters(filters):
    """Validate metadata for later comparison. Scoring uses the submitted cells."""
    integer = lambda value: type(value) is int and 1 <= value <= 2**31 - 1
    ratio = lambda value: type(value) in (int, float) and 0 <= value <= 1
    settings = {
        "mask_cleanup": {
            "minimum_region_pixels": integer,
            "maximum_hole_pixels": lambda value: type(value) is int and 0 <= value <= 2**31 - 1,
            "maximum_region_growth_fraction": ratio,
            "minimum_region_mean_confidence": lambda value: value is None or ratio(value),
        },
        "surface_consensus": {
            "minimum_distinct_cameras": integer,
            "strong_single_view_score": ratio,
            "strong_single_view_pixels": integer,
        },
    }
    if not isinstance(filters, dict) or filters.keys() != settings.keys():
        raise ValueError("Invalid BR-05 projection filters.")
    for name, validators in settings.items():
        values = filters[name]
        if name == "mask_cleanup" and values is None:
            continue  # An older review may have no recorded input cleanup settings.
        if not isinstance(values, dict) or type(values.get("enabled")) is not bool:
            raise ValueError(f"Invalid BR-05 filter settings for {name}.")
        active = validators if values["enabled"] else {}
        if values.keys() != {"enabled", *active} or any(not check(values[key]) for key, check in active.items()):
            raise ValueError(f"Invalid BR-05 filter settings for {name}.")
    return filters


def _review_filters(refinement):
    policy = refinement["policy"]
    consensus = {"enabled": policy["enabled"]}
    if consensus["enabled"]:
        consensus.update({key: policy[key] for key in (
            "minimum_distinct_cameras", "strong_single_view_score", "strong_single_view_pixels",
        )})
    settings = refinement.get("mask_cleanup")
    cleanup = None if settings is None else {"enabled": bool(settings)}
    if settings:
        cleanup.update(minimum_region_pixels=settings["MIN_REGION_PIXELS"],
                       maximum_hole_pixels=settings["MAX_HOLE_PIXELS"],
                       maximum_region_growth_fraction=settings["MAX_REGION_GROWTH_FRACTION"],
                       minimum_region_mean_confidence=settings.get("MIN_REGION_MEAN_CONFIDENCE"))
    return _projection_filters({"mask_cleanup": cleanup, "surface_consensus": consensus})


def export_review(review_path, destination, *, cell_path=None, review_settings=None):
    """Package the saved final surface cells. An explicit path permits archive replay."""
    review_path = Path(review_path).resolve()
    review = json.loads(review_path.read_bytes())
    coordinates = review["surface_coordinate_system"]
    if any(coordinates.get(key) != MANIFEST[key] for key in (
        "mesh_sha256", "face_cell_resolutions_sha256", "nominal_cell_edge_m",
    )):
        raise ValueError("This run uses a different mesh or grid from the BR-05 paper.")
    if not review.get("refinement"):
        raise ValueError("Select the final refined prediction review.")
    if Path(destination).resolve() == review_path:
        raise ValueError("Choose a submission output separate from the prediction review.")
    if cell_path is None:
        # Resolve relocated runs locally, including reviews written on Windows.
        folder = review_path.parent
        output = folder.parent if folder.name == "review" else folder
        recorded = review["surface_cells_file"]
        name = PureWindowsPath(recorded).name
        stored = Path(recorded.replace("\\", "/"))
        for candidate in (folder / name, output / name, folder / stored):
            if candidate.is_relative_to(output):
                resolved = candidate.resolve()
                if resolved.is_relative_to(output) and resolved.is_file():
                    cell_path = resolved
                    break
        if cell_path is None:
            raise ValueError("Saved surface cells are missing beside the review. Supply their location with --cells.")
    selection = None
    if review_settings is not None:
        from .prediction_viewer.benchmark_selection import select_groups, group_cells
        kept, summary = select_groups(review_path, review, review_settings)
        if len(kept) > MAX_GROUPS:
            raise ValueError("Select at most 20,000 prediction groups.")
        def restrict(index, original):
            return group_cells(review_path, review, review_settings, index, original)
        partial = summary["filters"]["minPixels"] or summary["filters"]["minRegionConfidence"]
        selection = (_review_summary(summary), set(kept), restrict if partial else None)
    return write_submission(
        cell_path, destination, expected_sha256=review["surface_cells_sha256"],
        projection_filters=_review_filters(review["refinement"]), selection=selection,
    )


def write_submission(cells, destination, *, expected_sha256=None, projection_filters=None, selection=None):
    """Package a numeric cells/proposal_offsets NPZ from Labell3D or a custom harness."""
    cells, destination = Path(cells), Path(destination)
    if cells.resolve() == destination.resolve():
        raise ValueError("Choose a submission output separate from the input cell archive.")
    if expected_sha256 is not None and file_digest(cells) != expected_sha256:
        raise ValueError("Saved surface cells differ from the prediction review.")
    payload = _read_cells(cells, exporting=True, selection=selection)
    manifest = dict(MANIFEST)
    if selection is not None:
        manifest["review"] = selection[0]
    if projection_filters is not None:
        manifest["projection_filters"] = _projection_filters(projection_filters)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_STORED) as bundle:
            with ZipFile(io.BytesIO(payload)) as data_archive:
                if sorted(data_archive.namelist()) == benchmark_runs.RUN_MEMBERS:
                    bundle.comment = RUNS_COMMENT
            manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
            for name, data in (("manifest.json", manifest_bytes), ("surface_cells.npz", payload)):
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o600 << 16
                bundle.writestr(entry, data)
        if temporary.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError("Even lossless compression exceeds 32 MiB. The saved projection is intact. "
                             "Keep this job for local scoring or re-export.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def export_job(project_root, job, destination=None, *, review_settings=None):
    project_root, job = Path(project_root).resolve(), Path(job).resolve()
    if job.parent != project_root / "jobs":
        raise ValueError("Select a prediction job in this project.")
    status = json.loads((job / "status.json").read_bytes())
    result = json.loads((job / "result.json").read_bytes())
    prediction = result.get("prediction3d")
    if status.get("status") != "complete" or not prediction or result.get("is_ground_truth") is True:
        raise ValueError("Select a completed 3D prediction job.")
    review = (project_root / prediction["review"].replace("\\", "/")).resolve()
    if not review.is_relative_to(job):
        raise ValueError("The saved prediction review is outside the selected job.")
    name = "BR-05-reviewed-submission.zip" if review_settings is not None else "BR-05-benchmark-submission.zip"
    return export_review(review, destination or job / name, review_settings=review_settings)


def _face_areas(mesh) -> np.ndarray:
    output = np.empty(len(mesh.faces), dtype=np.float64)
    for start in range(0, len(mesh.faces), 250_000):
        end = min(len(mesh.faces), start + 250_000)
        triangles = np.asarray(mesh.positions[mesh.faces[start:end]], dtype=np.float64)
        output[start:end] = 0.5 * np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 0],
            ),
            axis=1,
        )
    return output


def prepare_reference(mesh_cache, reference_groups, destination):
    """Build a scorer's reference from the frozen paper polygons and mesh cache."""
    bootstrap()
    from annotation_reprojection.mesh_cache import MeshCache
    from annotation_reprojection.prediction_surface import ensure_surface_cell_face_resolutions

    mesh = MeshCache.open(Path(mesh_cache))
    if mesh.mesh_sha256 != MESH_SHA256:
        raise ValueError("The mesh cache must belong to the BR-05 paper mesh.")
    reference_data = [(Path(reference_groups) / f"{identifier}.npz").read_bytes()
                      for identifier in REFERENCE_IDS]
    _check_reference_groups(reference_data)
    destination = Path(destination)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        temporary = Path(temporary)
        resolution, digest = ensure_surface_cell_face_resolutions(
            mesh, temporary, edge_m=MANIFEST["nominal_cell_edge_m"],
        )
        del resolution
        if digest != GRID_SHA256:
            raise ValueError("The generated face grid does not match the BR-05 paper grid.")
        archive = temporary / "reference.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
            bundle.writestr("manifest.json", json.dumps(MANIFEST, sort_keys=True))
            bundle.write(temporary / "prediction_surface_cells/face_resolution_5000um.npy", "resolution.npy")
            area = io.BytesIO()
            np.save(area, _face_areas(mesh), allow_pickle=False)
            if hashlib.sha256(area.getbuffer()).hexdigest() != FACE_AREAS_SHA256:
                raise ValueError("Computed face areas differ from the BR-05 paper scoring reference.")
            bundle.writestr("face_areas.npy", area.getbuffer())
            for identifier, data in zip(REFERENCE_IDS, reference_data):
                bundle.writestr(f"{identifier}.npz", data)
        archive.replace(destination)
    return destination


def _review_summary(value):
    """Only numeric thresholds and counts can be shared from the local review."""
    limits = {"minPixels": 10000, "minRegionConfidence": 1, "minArea": 1, "minViews": 50,
              "minBestConfidence": 1, "minAngle": 120, "minMapped": 1}
    counts = ("original_groups", "exported_groups", "excluded_groups")
    if (not isinstance(value, dict) or set(value) != {"manual_edit", "filters", *counts}
            or type(value["manual_edit"]) is not bool
            or any(type(value[k]) is not int or not 0 <= value[k] <= 2**31 - 1 for k in counts)
            or value["manual_edit"] != bool(value["excluded_groups"])
            or value["exported_groups"] + value["excluded_groups"] > value["original_groups"]):
        raise ValueError("Invalid prediction review summary.")
    filters = value["filters"]
    if (not isinstance(filters, dict) or filters.keys() != limits.keys()
            or any(type(v) not in (int, float) or not 0 <= v <= limits[k] for k, v in filters.items())
            or filters["minViews"] < 1
            or any(filters[k] != int(filters[k]) for k in ("minPixels", "minViews", "minAngle"))):
        raise ValueError("Invalid prediction review thresholds.")
    return value


def _manifest(bundle, *, submission=False):
    info = bundle.getinfo("manifest.json")
    if info.file_size > 4096:
        raise ValueError("Expected the versioned BR-05 paper mesh and grid.")
    manifest = json.loads(bundle.read(info))
    if not isinstance(manifest, dict):
        raise ValueError("Expected the versioned BR-05 paper mesh and grid.")
    filters = _projection_filters(manifest.pop("projection_filters")) if submission and "projection_filters" in manifest else None
    review = _review_summary(manifest.pop("review")) if submission and "review" in manifest else None
    if manifest != MANIFEST:
        raise ValueError("Expected the versioned BR-05 paper mesh and grid.")
    return filters, review


def _check_reference_groups(reference_data):
    fingerprint = hashlib.sha256(b"".join(hashlib.sha256(data).digest() for data in reference_data))
    if fingerprint.hexdigest() != REFERENCE_SHA256:
        raise ValueError("Scoring polygons differ from the frozen BR-05 paper reference.")


def _array_header(stream, entry, dtype, limit):
    """Validate the numeric NPY header against the ZIP entry before allocating."""
    name = entry.filename
    if entry.file_size > limit * dtype.itemsize + 4096:
        raise ValueError(f"{name} exceeds its size limit.")
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError(f"{name} requires the NumPy 1.0 array format.")
    shape, fortran_order, actual_dtype = np.lib.format.read_array_header_1_0(
        stream, max_header_size=4096,
    )
    if (len(shape) != 1 or fortran_order or actual_dtype != dtype
            or not 0 <= shape[0] <= limit
            or entry.file_size - stream.tell() != shape[0] * dtype.itemsize):
        raise ValueError(f"Invalid array header for {name}.")
    return shape[0]


def _read_array(bundle, name, dtype, limit):
    entry = bundle.getinfo(name)
    dtype = np.dtype(dtype)
    with bundle.open(entry) as stream:
        count = _array_header(stream, entry, dtype, limit)
        return np.frombuffer(stream.read(), dtype=dtype, count=count)


def _load_submission(path, *, include_review=False):
    if Path(path).stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("Submission exceeds the upload limit.")
    with ZipFile(path) as bundle:
        if sorted(bundle.namelist()) != ["manifest.json", "surface_cells.npz"]:
            raise ValueError("Expected manifest.json and surface_cells.npz.")
        _check_zip_methods(bundle)
        filters, review = _manifest(bundle, submission=True)
        if bundle.getinfo("surface_cells.npz").file_size > MAX_ARCHIVE_BYTES:
            raise ValueError("Surface cell file exceeds the upload limit.")
        cells, offsets = _read_cells(io.BytesIO(bundle.read("surface_cells.npz")))
        if review is not None and review["exported_groups"] != len(offsets) - 1:
            raise ValueError("Reviewed group count differs from the submitted surface.")
        if include_review:
            return cells, offsets, filters, review
        return cells, offsets, filters


def _read_cells(payload, *, exporting=False, selection=None):
    with ZipFile(payload) as archive:
        members = sorted(archive.namelist())
        if members not in (["cells.npy", "proposal_offsets.npy"], benchmark_runs.RUN_MEMBERS):
            raise ValueError("Expected cell and proposal-offset arrays.")
        _check_zip_methods(archive)
        group_limit = 1_000_000 if selection is not None else MAX_GROUPS
        offsets = _read_array(archive, "proposal_offsets.npy", "<u8", group_limit + 1)
        if not len(offsets) or offsets[0] != 0 or np.any(offsets[1:] <= offsets[:-1]):
            raise ValueError("Invalid prediction group offsets.")
        if members == benchmark_runs.RUN_MEMBERS:
            if selection is not None:
                raise ValueError("Review requires the original saved cell arrays.")
            cells = benchmark_runs.read(archive, offsets, _read_array)
        elif exporting:
            count = int(offsets[-1])
            with archive.open("cells.npy") as stream:
                size = _array_header(stream, archive.getinfo("cells.npy"), CELL_DTYPE,
                                     benchmark_runs.MAX_SOURCE_ROWS)
                if size != count:
                    raise ValueError("Invalid prediction group offsets.")
                if selection is not None:
                    summary, selected, restrict = selection
                    if summary["original_groups"] != len(offsets) - 1:
                        raise ValueError("Review groups do not match the saved surface cells.")
                    return benchmark_runs.encode_selection(stream, CELL_DTYPE, offsets, selected, restrict)
                if count > MAX_CELL_ROWS or payload.stat().st_size > MAX_UPLOAD_BYTES - 4096:
                    print(f"Compressing {count:,} surface cells without changing predictions...", flush=True)
                    return benchmark_runs.encode(stream, count, CELL_DTYPE, offsets)
            return payload.read_bytes()
        else:
            cells = _read_array(archive, "cells.npy", CELL_DTYPE, MAX_CELL_ROWS)
        if offsets[-1] != len(cells):
            raise ValueError("Invalid prediction group offsets.")
    return (cells, offsets) if not exporting else payload.read_bytes()


def _check_zip_methods(bundle):
    if any(entry.flag_bits & 1 or entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
           for entry in bundle.infolist()):
        raise ValueError("Use an unencrypted ZIP with stored or DEFLATE-compressed entries.")


def _reference(path):
    with ZipFile(path) as bundle:
        _manifest(bundle)
        with bundle.open("resolution.npy") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != GRID_SHA256:
                raise ValueError("Scoring reference grid checksum differs.")
        resolution = _read_array(bundle, "resolution.npy", "<u4", 2**23)
        with bundle.open("face_areas.npy") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != FACE_AREAS_SHA256:
                raise ValueError("Scoring reference face areas differ from the BR-05 paper mesh.")
        areas = _read_array(bundle, "face_areas.npy", "<f8", len(resolution))
        reference_data = [bundle.read(f"{identifier}.npz") for identifier in REFERENCE_IDS]
        _check_reference_groups(reference_data)
        groups = [read_shapes(io.BytesIO(data)) for data in reference_data]
    if len(areas) != len(resolution):
        raise ValueError("Scoring reference is missing mesh face areas.")
    return resolution, areas, groups


def _prepare_cells(cells, offsets, resolution, face_areas):
    faces = cells["face_id"]
    if (np.any(faces >= len(resolution)) or np.any(cells["orientation"] > 1)
            or np.any(cells["resolution"] != resolution[faces])
            or np.any(cells["u"] >= cells["resolution"])
            or np.any(cells["v"] >= cells["resolution"])
            or np.any(cells["u"] + cells["v"] + cells["orientation"] >= cells["resolution"])):
        raise ValueError("One or more cells fall outside the benchmark mesh or grid.")
    owners = np.repeat(np.arange(len(offsets) - 1, dtype=np.int32), np.diff(offsets).astype(np.int64))
    order = np.argsort(packed(cells), kind="stable")
    sorted_cells = cells[order]
    del cells
    keys, owners = packed(sorted_cells), owners[order]
    unique = np.ones(len(keys), dtype=bool)
    unique[1:] = keys[1:] != keys[:-1]
    if np.any(~unique[1:] & (owners[1:] == owners[:-1])):
        raise ValueError("A prediction group contains duplicate cells.")
    del keys, order
    face_ids = sorted_cells["face_id"].copy()
    weights = face_areas[face_ids] / sorted_cells["resolution"].astype(float)**2
    prediction_areas = np.bincount(owners, weights=weights, minlength=len(offsets) - 1)
    prediction_area = float(weights[unique].sum())
    del weights
    def overlap_cells(face, polygon, scale, pairs):
        lo, hi = np.searchsorted(face_ids, np.array([face, face + 1], dtype=face_ids.dtype))
        total = 0.0
        for begin in range(lo, hi, 50_000):
            end = min(begin + 50_000, hi)
            polygons = shapely.polygons(cell_uv(sorted_cells[begin:end]))
            partial = shapely.area(shapely.intersection(polygon, polygons)) * scale
            total += float(partial[unique[begin:end]].sum())
            if pairs is not None:
                np.add.at(pairs, owners[begin:end], partial)
        return total

    return prediction_area, prediction_areas, overlap_cells


def score_submission(submission, reference, *, progress=None):
    """Use exact reference polygons and area-weighted predicted cells as in the paper."""
    cells, offsets, filters, review = _load_submission(submission, include_review=True)
    resolution, face_areas, groups = _reference(reference)
    if isinstance(cells, benchmark_runs.Runs):
        prediction_area, prediction_areas, overlap_cells = benchmark_runs.prepare(
            cells, offsets, resolution, face_areas, CELL_DTYPE, cell_uv)
    else:
        prediction_area, prediction_areas, overlap_cells = _prepare_cells(cells, offsets, resolution, face_areas)
    del cells
    union_faces = defaultdict(list)
    for group in groups:
        for face, polygon in group.items():
            union_faces[face].append(polygon)
    reference_union = {face: shapely.union_all(polygons) for face, polygons in union_faces.items()}
    completed = 0
    total_faces = len(reference_union) + sum(len(group) for group in groups)
    if progress:
        progress(0, total_faces)

    def overlap(shapes, by_prediction=False):
        nonlocal completed
        area, total = 0.0, 0.0
        pairs = np.zeros(len(prediction_areas)) if by_prediction else None
        for face, polygon in shapes.items():
            scale = 2 * face_areas[face]
            area += polygon.area * scale
            total += overlap_cells(face, polygon, scale, pairs)
            completed += 1
            if progress and 100 * completed // total_faces > 100 * (completed - 1) // total_faces:
                progress(completed, total_faces)
        return area, total, pairs

    gt_area, tp, _ = overlap(reference_union)
    rows = [overlap(group, True) for group in groups]
    coverage = [float(found / area) if area else 0.0 for area, found, _ in rows]
    intersections = np.stack([row[2] for row in rows])
    gt_areas = np.array([row[0] for row in rows])
    iou = intersections / np.maximum(1e-30, gt_areas[:, None] + prediction_areas - intersections)
    detection = {}
    for threshold in THRESHOLDS:
        matches = instance_matches(iou, threshold)
        found = int(np.count_nonzero(matches >= 0))
        detection[f"{threshold:.2f}"] = {
            "found": found, "recall": found / len(groups),
            "precision": found / len(prediction_areas) if len(prediction_areas) else 0.0,
            "matches": [
                {"instance": identifier, "prediction_group": int(match) + 1, "iou": float(iou[i, match])}
                for i, (identifier, match) in enumerate(zip(REFERENCE_IDS, matches)) if match >= 0
            ],
        }
    result = {
        "protocol": PROTOCOL, **metrics(tp, prediction_area, gt_area),
        "prediction_groups": len(prediction_areas), "reference_instances": len(groups),
        "instances_with_overlap": sum(value > 0 for value in coverage),
        "median_instance_coverage": float(np.median(coverage)),
        "instance_coverage": dict(zip(REFERENCE_IDS, coverage)),
        "instance_detection": detection,
    }
    if filters is not None:
        result["projection_filters"] = filters
    if review is not None:
        result["review"] = review
    return result
