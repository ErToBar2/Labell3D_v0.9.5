"""Select saved prediction cells using the same thresholds as the review sliders."""

import hashlib
import json
import math
from pathlib import Path, PureWindowsPath

import numpy as np

from .scoring import packed


PIXELS = [0, 50, 75, 100, 150, 250, 500, 750, 1000, 2000, 5000, 10000]
CONFIDENCE = [0, .5, .6, .65, .7, .75, .8, .825, .85, .875, .9, .925, .95, .975, .99]
AREA = [0, .000001, .0000025, .000005, .00001, .000025, .00005, .0001, .00025, .0005,
        .001, .0025, .005, .01, .025, .05, .1, .25, .5, 1]
DEFAULTS = dict(minPixels=0, minRegionConfidence=0, minArea=0, minViews=1,
                minBestConfidence=0, minAngle=0, minMapped=0)


def validate_settings(settings, count=None):
    if not isinstance(settings, dict) or settings.keys() - DEFAULTS.keys() - {"excludedGroups"}:
        raise ValueError("Unknown prediction review settings.")
    filters = {name: settings.get(name, default) for name, default in DEFAULTS.items()}
    for key, values in (("minPixels", PIXELS), ("minRegionConfidence", CONFIDENCE), ("minArea", AREA),
                        ("minViews", range(1, 51)), ("minAngle", range(121)),
                        ("minBestConfidence", None), ("minMapped", None)):
        value = filters[key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or (value not in values if values is not None else not 0 <= value <= 1)):
            raise ValueError(f"Invalid threshold for {key}.")
    excluded = settings.get("excludedGroups", [])
    if not isinstance(excluded, list) or any(type(i) is not int or i < 0 or count is not None and i >= count
                                             for i in excluded):
        raise ValueError("A manually excluded group does not belong to this prediction run.")
    return filters, set(excluded)


def _observations(proposal, settings):
    minimum = settings.get("minPixels", 0)
    confidence = settings.get("minRegionConfidence", 0)
    return [obs for obs in proposal["contributing_observations"]
            if obs["source_positive_pixels"] >= minimum and (obs.get("prediction_confidence") or 0) + 1e-7 >= confidence]


def _parts(review_path, observations):
    # Only use verified evidence in this saved job, including after relocation.
    root = Path(review_path).resolve().parent.parent
    for obs in observations:
        file = root / "observations" / PureWindowsPath(obs["surface_cells_file"]).name
        if not file.resolve().is_relative_to(root) or not file.is_file():
            raise ValueError("The saved observation cells are missing. Restore this job's observations folder.")
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != obs["surface_cells_sha256"]:
                raise ValueError("Saved observation cells differ from the prediction review.")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                cells = archive["cells"]
        start, size = obs["surface_cell_start"], obs["surface_cell_count"]
        if start < 0 or size <= 0 or start + size > len(cells):
            raise ValueError("Invalid observation cell range in the prediction review.")
        yield cells[start:start + size]


def _partial_area(review_path, review, observations):
    # This is needed only for a partially retained group with ambiguous bounds.
    # Deduplicate the shared cells before measuring their per-face area.
    root = Path(review_path).resolve().parent.parent.parent
    mesh = root / "cache" / PureWindowsPath(review["mesh_cache_root"]).name
    if not mesh.resolve().is_relative_to(root) or not (mesh / "manifest.json").is_file():
        raise ValueError("Restore the saved mesh cache to filter partially retained groups by area.")
    manifest = json.loads((mesh / "manifest.json").read_bytes())
    if manifest["mesh_sha256"] != review["mesh_sha256"]:
        raise ValueError("The saved mesh cache differs from the prediction review.")
    positions = np.load(mesh / "positions.npy", mmap_mode="r", allow_pickle=False)
    faces = np.load(mesh / "faces.npy", mmap_mode="r", allow_pickle=False)
    cells = np.concatenate(list(_parts(review_path, observations)))
    _, unique = np.unique(packed(cells), return_index=True)
    ids, first, counts = np.unique(cells["face_id"][unique], return_index=True, return_counts=True)
    triangles = positions[faces[ids]].astype(float)
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    return float(np.sum(areas * counts / cells["resolution"][unique[first]].astype(float)**2))


def _spans_angle(proposal, camera_ids, centres, origin, minimum):
    target = np.mean(proposal["bounds_local"], axis=0)
    directions = np.array([centres[cid] - origin - target for cid in camera_ids])
    directions /= np.maximum(1e-20, np.linalg.norm(directions, axis=1))[:, None]
    for start in range(0, len(directions), 128):
        dot = np.min(directions[start:start+128] @ directions.T)
        if float(np.float32(np.degrees(np.arccos(np.clip(dot, -1, 1))))) + 1e-5 >= minimum:
            return True
    return False


def select_groups(review_path, review, review_settings):
    """Apply the review controls directly to metadata, without building the 3D viewer."""
    proposals = review["proposals"]
    filters, excluded = validate_settings(review_settings, len(proposals))
    if filters["minAngle"]:
        centres = {c["camera_id"]: np.asarray(c["center_world"]) for c in review["camera_registry"]}
        origin = np.asarray(review["surface_coordinate_system"]["mesh_origin_world"])
    keep = []
    for index, proposal in enumerate(proposals):
        if index in excluded:
            continue
        observations = _observations(proposal, filters)
        cameras = {o["source_camera_id"] for o in observations}
        if len(cameras) < filters["minViews"]:
            continue
        if filters["minBestConfidence"]:
            best = max(o.get("prediction_confidence") or 0 for o in observations)
            if float(np.float32(best)) + 1e-7 < filters["minBestConfidence"]:
                continue
        if filters["minMapped"]:
            mapped = max(o.get("parent_mapped_pixel_count", o["mapped_pixel_count"]) /
                         max(1, o["source_positive_pixels"]) for o in observations)
            if float(np.float32(mapped)) + 1e-7 < filters["minMapped"]:
                continue
        if filters["minAngle"] and not _spans_angle(proposal, cameras, centres, origin, filters["minAngle"]):
            continue
        minimum = filters["minArea"]
        if minimum:
            if proposal["surface_area_m2"] + 1e-12 < minimum:
                continue
            if len(observations) < len(proposal["contributing_observations"]):
                areas = [o["surface_area_m2"] for o in observations]
                if max(areas) + 1e-12 < minimum and (sum(areas) + 1e-12 < minimum or
                        _partial_area(review_path, review, observations) + 1e-12 < minimum):
                    continue
        keep.append(index)
    return keep, dict(filters=filters, excluded_groups=len(excluded), manual_edit=bool(excluded),
                      original_groups=len(proposals), exported_groups=len(keep))


def group_cells(review_path, review, review_settings, group_index, original_cells):
    """Keep the original order, including cells supported by multiple surviving views exactly once."""
    proposal = review["proposals"][group_index]
    observations = _observations(proposal, review_settings)
    if len(observations) == len(proposal["contributing_observations"]):
        return original_cells
    keys = packed(original_cells)
    if np.any(keys[1:] <= keys[:-1]):
        raise ValueError("Expected sorted, unique cells in the saved group.")
    selected = np.zeros(len(keys), dtype=bool)
    for part in _parts(review_path, observations):
        wanted = packed(part)
        rows = np.searchsorted(keys, wanted)
        if (np.any(rows >= len(keys)) or not np.array_equal(keys[rows], wanted) or
                not np.array_equal(original_cells["resolution"][rows], part["resolution"])):
            raise ValueError("Saved observation cells do not belong to the selected group.")
        selected[rows] = True
    return original_cells[selected]
