from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from ..config import repository_root as application_repository_root


SCHEMA = "approach3_reviewer_reprojection_policy_v1"


# These are the only policy values used by the interactive visibility filter.
# Every value is already stored with a source/target label, so changing one
# must never decode an image, touch the mesh, or launch a reprojection job.
FAST_VISIBILITY_FIELDS = (
    ("minimum_visible_pixels", "visible_pixels", "minimum"),
    ("minimum_transverse_width_px", "transverse_width_p20_px", "minimum"),
    ("minimum_visible_fraction", "visible_fraction", "minimum"),
    ("minimum_incidence_p10", "incidence_p10", "minimum"),
    ("maximum_clipped_fraction", "clipped_fraction", "maximum"),
)


def fast_visibility_thresholds(policy: dict[str, Any]) -> dict[str, float]:
    """Return the small, metadata-only subset used by the live reviewer."""

    geometry = policy["review_policy"]["geometry"]
    return {
        policy_key: float(geometry[policy_key])
        for policy_key, _metric_key, _comparison in FAST_VISIBILITY_FIELDS
    }


def evaluate_fast_visibility(
    metrics: dict[str, Any] | None,
    policy: dict[str, Any],
    *,
    source_annotation: bool = False,
) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
    """Evaluate one label using only already-recorded scalar metrics.

    Human source labels have no meaningful target incidence, clipping, or
    geometric visible-fraction measurement.  Their recorded area and width
    are still useful for a dataset-size filter.  Missing values fail open to
    the immutable pipeline decision; they never cause hidden recomputation.
    """

    values = metrics if isinstance(metrics, dict) else {}
    thresholds = fast_visibility_thresholds(policy)
    failures: list[str] = []
    checked: list[str] = []
    for policy_key, metric_key, comparison in FAST_VISIBILITY_FIELDS:
        if source_annotation and metric_key not in {
            "visible_pixels", "transverse_width_p20_px"
        }:
            continue
        raw = values.get(metric_key)
        if raw is None:
            continue
        try:
            measured = float(raw)
        except (TypeError, ValueError):
            continue
        checked.append(metric_key)
        threshold = thresholds[policy_key]
        failed = (
            measured < threshold if comparison == "minimum"
            else measured > threshold
        )
        if failed:
            failures.append(f"fast_visibility_{metric_key}")
    return not failures, tuple(failures), tuple(checked)


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"configuration is not an object: {path}")
    return value


def _match_configuration(
    repository_root: Path, names: tuple[str, ...], expected_hash: str | None,
) -> tuple[dict[str, Any], str]:
    candidates = [repository_root / "configs" / name for name in names]
    loaded = [(path, _yaml(path)) for path in candidates if path.is_file()]
    if not loaded:
        raise ValueError(f"none of the reviewer policy files exist: {names}")
    if expected_hash:
        for path, value in loaded:
            if _canonical_hash(value) == expected_hash:
                return value, path.name
    path, value = loaded[0]
    return value, path.name


def project_reprojection_policy(dataset) -> dict[str, Any]:
    repository_root = Path(dataset.repository_root)
    if not (repository_root / "configs").is_dir():
        repository_root = application_repository_root()
    run_manifest: dict[str, Any] = {}
    manifest = dataset.run_root / "run_manifest.json"
    if manifest.is_file():
        try:
            run_manifest = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            run_manifest = {}
    review, review_name = _match_configuration(
        repository_root,
        ("review_policy_hardened_500px.yaml", "review_policy.yaml"),
        str(run_manifest.get("policy_sha256", "")) or None,
    )
    robustness, robustness_name = _match_configuration(
        repository_root, ("robustness.yaml",), None
    )
    learnability, learnability_name = _match_configuration(
        repository_root,
        ("learnability_p3_v2.yaml", "learnability_p3.yaml"),
        None,
    )
    value = {
        "schema_version": SCHEMA,
        "preset": "project_policy",
        "source": {
            "run_name": dataset.run_root.name,
            "run_policy_sha256": run_manifest.get("policy_sha256"),
            "review_policy_file": review_name,
            "robustness_file": robustness_name,
            "learnability_file": learnability_name,
        },
        "review_policy": review,
        "correspondence": copy.deepcopy(robustness["correspondence"]),
        "learnability": learnability,
        "selection": {
            "suggestions_per_damage": int(
                review.get("selection", {}).get("maximum_suggestions_per_region", 3)
            ),
            "preview_camera_limit": 96,
            "exhaustive_search": True,
        },
        "locked_correctness": {
            "distortion_domain": "physical_sensor_branch_with_injective_guard",
            "source_membership": "accepted_source_faces_only",
            "occlusion": "exact_bridge_depth",
            "input_identity": "mesh_camera_and_source_hashes",
            "maximum_source_roundtrip_error_px": 0.25,
        },
    }
    value["policy_hash"] = _canonical_hash(value)
    return validate_reprojection_policy(value)


def validate_reprojection_policy(value: dict[str, Any]) -> dict[str, Any]:
    policy = copy.deepcopy(value)
    if policy.get("schema_version") != SCHEMA:
        raise ValueError("unsupported reviewer reprojection policy")
    review = policy["review_policy"]
    geometry = review["geometry"]
    appearance = review["appearance"]
    correspondence = policy["correspondence"]
    learnability = policy["learnability"]
    selection = policy["selection"]

    nonnegative = (
        (geometry, "minimum_visible_pixels"),
        (geometry, "minimum_extent_px"),
        (geometry, "minimum_transverse_width_px"),
        (geometry, "minimum_border_clearance_px"),
        (appearance, "minimum_luminance_range"),
        (appearance, "minimum_multiscale_sharpness"),
        (correspondence, "minimum_samples"),
        (learnability["target"], "minimum_logical_pixels"),
    )
    for owner, key in nonnegative:
        if float(owner[key]) < 0:
            raise ValueError(f"reprojection setting must be non-negative: {key}")
    fractions = (
        (geometry, "minimum_source_relative_width"),
        (geometry, "minimum_visible_fraction"),
        (geometry, "maximum_clipped_fraction"),
        (appearance, "maximum_highlight_fraction"),
        (appearance, "maximum_dark_fraction"),
        (appearance, "minimum_gradient_retention"),
        (correspondence, "minimum_luminance_correlation"),
        (correspondence, "minimum_rank_agreement"),
        (correspondence, "minimum_gradient_orientation_agreement"),
    )
    for owner, key in fractions:
        if not 0.0 <= float(owner[key]) <= 1.0:
            raise ValueError(f"reprojection fraction leaves [0,1]: {key}")
    if float(geometry["minimum_visible_pixels"]) < float(
        review["meaningful_resolution"]["minimum_pixels"]
    ):
        raise ValueError("minimum visible pixels cannot be below the capture floor")
    target = learnability["target"]
    if float(target["main_minimum_transverse_width_px"]) < float(
        target["hard_minimum_transverse_width_px"]
    ):
        raise ValueError("main transverse width must not be below the hard minimum")
    if float(target["main_minimum_source_relative_width"]) < float(
        target["hard_minimum_source_relative_width"]
    ):
        raise ValueError("main relative width must not be below the hard minimum")
    suggestions = int(selection["suggestions_per_damage"])
    if not 0 <= suggestions <= 12:
        raise ValueError("suggestions per damage must be between 0 and 12")
    if int(selection["preview_camera_limit"]) < suggestions:
        raise ValueError("preview camera limit is smaller than the suggestion count")
    expected_locked = {
        "distortion_domain": "physical_sensor_branch_with_injective_guard",
        "source_membership": "accepted_source_faces_only",
        "occlusion": "exact_bridge_depth",
        "input_identity": "mesh_camera_and_source_hashes",
        "maximum_source_roundtrip_error_px": 0.25,
    }
    if policy.get("locked_correctness") != expected_locked:
        raise ValueError("locked reprojection correctness rules cannot be changed")
    unhashed = copy.deepcopy(policy)
    unhashed.pop("policy_hash", None)
    policy["policy_hash"] = _canonical_hash(unhashed)
    return policy
