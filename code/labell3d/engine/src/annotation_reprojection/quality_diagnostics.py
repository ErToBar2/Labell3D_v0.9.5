from __future__ import annotations

import csv
import copy
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .config import LoadedConfiguration
from .hashing import atomic_write_bytes, atomic_write_json, canonical_json_sha256, sha256_file

# Sampling and execution defaults.
QUALITY_DIAGNOSTICS_PARAM_DIMENSION_SCORES_SCORE = 1e-09


# Module parameters. Explicit configuration overrides take precedence.
QUALITY_DIAGNOSTICS_DEFAULT_HARD = False
QUALITY_DIAGNOSTICS_DIMENSION_SCORES_ROUND_SETTING = 2
QUALITY_DIAGNOSTICS_DEFAULT_LOGICAL_FRAGMENT_GROUP_PIXELS = 0
QUALITY_DIAGNOSTICS_DEFAULT_TRANSVERSE_WIDTH_P20_PX = 0.0
QUALITY_DIAGNOSTICS_DEFAULT_LOGICAL_VISIBLE_PIXELS = 0.0
QUALITY_DIAGNOSTICS_DEFAULT_DAMAGE_SPECIFIC_CONTRAST_RETENTION = 0.0
QUALITY_DIAGNOSTICS_DIMENSION_SCORES_ROUND_SETTING_2 = 100.0
QUALITY_DIAGNOSTICS_DEFAULT_OCCUPIED_FEATURE_CELLS = 0
QUALITY_DIAGNOSTICS_DEFAULT_INSTANCE_QUALITY_ELIGIBLE = True



SCHEMA_VERSION = "approach3_quality_diagnostics_v1"


class QualityDiagnosticsError(RuntimeError):
    pass


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise QualityDiagnosticsError(f"required quality input is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise QualityDiagnosticsError(f"quality input is not an object: {path}")
    return value


def _payload(path: Path) -> dict[str, Any]:
    value = _read(path)
    payload = value.get("payload", value)
    if not isinstance(payload, dict):
        raise QualityDiagnosticsError(f"checkpoint payload is not an object: {path}")
    return payload


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _check(
    name: str,
    dimension: str,
    value: Any,
    threshold: Any,
    comparison: str,
    *,
    origin: str = "cached",
    hard: bool = QUALITY_DIAGNOSTICS_DEFAULT_HARD,
) -> dict[str, Any]:
    numeric = _number(value)
    limit = _number(threshold)
    if numeric is None or limit is None:
        return {
            "metric": name,
            "dimension": dimension,
            "value": value,
            "threshold": threshold,
            "comparison": comparison,
            "result": "not_applicable",
            "margin": None,
            "origin": "unavailable" if value is None else origin,
            "hard": hard,
        }
    if comparison == "minimum":
        passed = numeric >= limit
        margin = numeric - limit
    elif comparison == "maximum":
        passed = numeric <= limit
        margin = limit - numeric
    else:
        raise QualityDiagnosticsError(f"unknown quality comparison: {comparison}")
    return {
        "metric": name,
        "dimension": dimension,
        "value": numeric,
        "threshold": limit,
        "comparison": comparison,
        "result": "pass" if passed else "fail",
        "margin": margin,
        "origin": origin,
        "hard": hard,
    }


_METRIC_LABELS = {
    "transverse_width_p20_px": "Transverse damage width",
    "source_relative_transverse_width": "Source-relative transverse width",
    "logical_visible_pixels": "Visible logical-region area",
    "occupied_feature_cells": "Occupied P3 cells",
    "salient_feature_cells": "Damage-salient P3 cells",
    "usable_salient_feature_cells": "Unclipped salient P3 cells",
    "damage_specific_contrast": "Damage-specific contrast",
    "damage_specific_gradient_retention": "Damage-detail retention",
    "damage_specific_contrast_retention": "Damage-contrast retention",
    "local_chromatic_contrast_retention": "Chromatic damage retention",
    "salient_highlight_fraction": "Highlight clipping",
    "salient_dark_fraction": "Dark clipping",
    "luminance_range": "Local luminance range",
    "sharpness": "Local sharpness",
    "incidence_p10": "Local-surface incidence p10",
    "clipped_fraction": "Image clipping fraction",
    "border_clearance_px": "Image-border clearance",
    "correspondence_sample_count": "Surface correspondence samples",
    "gradient_orientation_agreement": "Gradient-orientation agreement",
}


def _format_value(value: Any, metric: str) -> str:
    numeric = _number(value)
    if numeric is None:
        return "unavailable"
    if "fraction" in metric or "retention" in metric or "relative" in metric:
        return f"{100.0 * numeric:.1f}%"
    if metric.endswith("_px") or metric.endswith("pixels"):
        return f"{numeric:.1f} px"
    if metric.endswith("cells") or metric.endswith("count"):
        return str(int(round(numeric)))
    return f"{numeric:.3f}"


def _check_text(item: dict[str, Any]) -> str:
    label = _METRIC_LABELS.get(item["metric"], item["metric"].replace("_", " ").title())
    value = _format_value(item.get("value"), item["metric"])
    threshold = _format_value(item.get("threshold"), item["metric"])
    phrase = "at least" if item["comparison"] == "minimum" else "at most"
    return f"{label} is {value}; {item['result']} requires {phrase} {threshold}."


def _dimension_scores(checks: Iterable[dict[str, Any]]) -> dict[str, float | None]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for item in checks:
        value = _number(item.get("value"))
        threshold = _number(item.get("threshold"))
        if value is None or threshold is None:
            continue
        if item["comparison"] == "minimum":
            score = value / max(abs(threshold), QUALITY_DIAGNOSTICS_PARAM_DIMENSION_SCORES_SCORE)
        else:
            score = threshold / max(abs(value), QUALITY_DIAGNOSTICS_PARAM_DIMENSION_SCORES_SCORE) if value > threshold else 1.0
        grouped[item["dimension"]].append(max(0.0, min(1.0, score)))
    return {
        dimension: (round(QUALITY_DIAGNOSTICS_DIMENSION_SCORES_ROUND_SETTING_2 * min(grouped[dimension]), QUALITY_DIAGNOSTICS_DIMENSION_SCORES_ROUND_SETTING) if grouped[dimension] else None)
        for dimension in ("geometry", "resolution", "appearance", "correspondence")
    }


def _limiting(checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failed = [item for item in checks if item["result"] == "fail"]
    failed.sort(
        key=lambda item: (
            not bool(item.get("hard")),
            float(item.get("margin") or 0.0),
            item["metric"],
        )
    )
    return [
        {
            "metric": item["metric"],
            "dimension": item["dimension"],
            "text": _check_text(item),
        }
        for item in failed[:3]
    ]


def _diagnostic(
    *,
    scope: str,
    region_id: str,
    verdict: str,
    reason_codes: Iterable[str],
    checks: list[dict[str, Any]],
    metrics: dict[str, Any],
    policy_hash: str,
    camera_id: str | None = None,
    component_id: Any = None,
    positive_text: str | None = None,
    extra_text: Iterable[str] = (),
) -> dict[str, Any]:
    limiting = _limiting(checks)
    texts = [item["text"] for item in limiting]
    texts.extend(str(value) for value in extra_text if value)
    if not texts:
        texts.append(positive_text or "All applicable automatic quality gates passed.")
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": scope,
        "region_id": region_id,
        "camera_id": camera_id,
        "component_id": component_id,
        "verdict": verdict,
        "hard_failure": any(
            item["result"] == "fail" and bool(item.get("hard")) for item in checks
        ),
        "dimension_scores": _dimension_scores(checks),
        "reason_codes": sorted(set(map(str, reason_codes))),
        "reason_text": texts,
        "primary_limiting_factors": limiting,
        "checks": checks,
        "metrics": metrics,
        "metrics_origin": "cached_policy_metrics",
        "missing_metrics": sorted(
            item["metric"] for item in checks if item["result"] == "not_applicable"
        ),
        "policy_hash": policy_hash,
    }


def source_diagnostic(record: dict[str, Any], settings: dict[str, Any], policy_hash: str) -> dict[str, Any]:
    metrics = dict(record.get("metrics", {}))
    source = settings["source"]
    appearance = settings["appearance"]
    baseline = record.get("project_baseline", {})
    checks = [
        _check("transverse_width_p20_px", "resolution", metrics.get("transverse_width_p20_px"), source["minimum_transverse_width_px"], "minimum", hard=True),
        _check("occupied_feature_cells", "resolution", metrics.get("occupied_feature_cells"), source["minimum_occupied_feature_cells"], "minimum", hard=True),
        _check("salient_feature_cells", "resolution", metrics.get("salient_feature_cells"), source["minimum_salient_feature_cells"], "minimum", hard=True),
        _check("damage_specific_contrast", "appearance", metrics.get("damage_specific_contrast"), source["absolute_salient_contrast"], "minimum"),
        _check("sharpness", "appearance", metrics.get("sharpness"), baseline.get("sharpness"), "minimum"),
        _check("salient_highlight_fraction", "appearance", metrics.get("salient_highlight_fraction"), appearance["maximum_salient_highlight_fraction"], "maximum", hard=True),
        _check("salient_dark_fraction", "appearance", metrics.get("salient_dark_fraction"), appearance["maximum_salient_dark_fraction"], "maximum", hard=True),
    ]
    weak = record.get("source_status") == "ground_truth_feature_weak"
    verdict = "lqsource" if weak else "hq"
    positive = (
        f"HQ source: {int(metrics.get('occupied_feature_cells', QUALITY_DIAGNOSTICS_DEFAULT_OCCUPIED_FEATURE_CELLS))} occupied P3 cells, "
        f"{_format_value(metrics.get('transverse_width_p20_px'), 'transverse_width_p20_px')} "
        "transverse width, and all hard source gates pass."
    )
    reasons = list(record.get("reason_codes", []))
    contrast_check = next(item for item in checks if item["metric"] == "damage_specific_contrast")
    if contrast_check["result"] == "fail":
        reasons.append("source_low_contrast_advisory")
    return _diagnostic(
        scope="source_observation",
        region_id=str(record["region_id"]),
        camera_id=str(record.get("source_camera_id") or "") or None,
        verdict=verdict,
        reason_codes=reasons,
        checks=checks,
        metrics=metrics,
        policy_hash=policy_hash,
        positive_text=positive,
    )


def target_diagnostic(
    region_id: str,
    camera_id: str,
    component: dict[str, Any],
    settings: dict[str, Any],
    policy_hash: str,
) -> dict[str, Any]:
    decision = component.get("decision", {})
    analysis_evaluation = dict(decision.get("analysis_evaluation", {}))
    geometry = dict(decision.get("geometry_metrics", {}))
    appearance = dict(decision.get("appearance_metrics", {}))
    correspondence = component.get("spatial_correspondence", {}).get("metrics", {})
    target = settings["target"]
    appearance_settings = settings["appearance"]
    checks = [
        _check("logical_visible_pixels", "resolution", geometry.get("logical_visible_pixels", component.get("logical_fragment_group_pixels")), target["minimum_logical_pixels"], "minimum", hard=True),
        _check("transverse_width_p20_px", "resolution", geometry.get("transverse_width_p20_px"), target["hard_minimum_transverse_width_px"], "minimum", hard=True),
        _check("source_relative_transverse_width", "resolution", geometry.get("source_relative_transverse_width"), target["hard_minimum_source_relative_width"], "minimum", hard=True),
        _check("occupied_feature_cells", "resolution", geometry.get("occupied_feature_cells"), target["minimum_occupied_feature_cells"], "minimum", hard=True),
        _check("salient_feature_cells", "resolution", geometry.get("salient_feature_cells"), target["minimum_salient_feature_cells"], "minimum", hard=True),
        _check("usable_salient_feature_cells", "resolution", geometry.get("usable_salient_feature_cells"), target["minimum_salient_feature_cells"], "minimum", hard=True),
        _check("incidence_p10", "geometry", geometry.get("incidence_p10"), settings["projected_source"]["minimum_incidence_p10"], "minimum"),
        _check("clipped_fraction", "geometry", geometry.get("clipped_fraction"), target["maximum_automatic_clipped_fraction"], "maximum"),
        _check("damage_specific_gradient_retention", "appearance", appearance.get("damage_specific_gradient_retention"), target["minimum_damage_gradient_retention"], "minimum", hard=True),
        _check("damage_specific_contrast_retention", "appearance", appearance.get("damage_specific_contrast_retention"), target["minimum_damage_contrast_retention"], "minimum", hard=True),
        _check("local_chromatic_contrast_retention", "appearance", appearance.get("local_chromatic_contrast_retention"), target["minimum_chromatic_contrast_retention"], "minimum"),
        _check("salient_highlight_fraction", "appearance", geometry.get("salient_highlight_fraction"), appearance_settings["maximum_salient_highlight_fraction"], "maximum", hard=True),
        _check("salient_dark_fraction", "appearance", geometry.get("salient_dark_fraction"), appearance_settings["maximum_salient_dark_fraction"], "maximum", hard=True),
        _check("correspondence_sample_count", "correspondence", correspondence.get("sample_count"), appearance_settings["minimum_correspondence_samples"], "minimum", hard=True),
        _check("gradient_orientation_agreement", "correspondence", correspondence.get("gradient_orientation_agreement"), appearance_settings["minimum_gradient_orientation_agreement"], "minimum"),
    ]
    status = str(decision.get("status", "unresolved"))
    verdict = {
        "accepted": "hq",
        "ambiguous": "needs_review",
        "source_observation_not_duplicate_target": "source_only",
    }.get(status, "rejected")
    pixels = int(geometry.get("logical_visible_pixels", component.get("logical_fragment_group_pixels", QUALITY_DIAGNOSTICS_DEFAULT_LOGICAL_FRAGMENT_GROUP_PIXELS)))
    width = geometry.get("transverse_width_p20_px")
    retention = appearance.get("damage_specific_contrast_retention")
    positive = (
        f"HQ projection: {pixels} visible pixels, {_format_value(width, 'transverse_width_p20_px')} "
        f"transverse width, and {_format_value(retention, 'damage_specific_contrast_retention')} "
        "damage-contrast retention."
    )
    extra_text: list[str] = []
    decision_reasons = set(map(str, decision.get("reason_codes", [])))
    if status == "ambiguous":
        if "hardened_alias_split_requires_selective_rerender" in decision_reasons:
            extra_text.append(
                "Cached quality gates pass, but the old alias-union mask cannot be assigned to one physical instance without an exact selective rerender."
            )
        else:
            extra_text.append("Projection remains in an automatic review band.")
    elif verdict == "rejected" and not any(item["result"] == "fail" for item in checks):
        extra_text.append(
            "Projection was rejected by a non-numeric integrity or availability gate: "
            + ", ".join(sorted(decision_reasons or {"decision_unavailable"}))
            + "."
        )
    if analysis_evaluation.get("status") == "not_evaluated_after_hard_failure":
        extra_text.append(
            "Image appearance and correspondence were not evaluated because an earlier "
            "geometry/resolution hard failure already fixed the rejection decision."
        )
    return _diagnostic(
        scope="target_component",
        region_id=region_id,
        camera_id=camera_id,
        component_id=component.get("component_id"),
        verdict=verdict,
        reason_codes=decision.get("reason_codes", []),
        checks=checks,
        metrics={
            "geometry": geometry,
            "appearance": appearance,
            "correspondence": correspondence,
            "analysis_evaluation": analysis_evaluation,
        },
        policy_hash=policy_hash,
        positive_text=positive,
        extra_text=extra_text,
    )


def _target_rank(item: dict[str, Any]) -> tuple[Any, ...]:
    geometry = item["metrics"].get("geometry", {})
    appearance = item["metrics"].get("appearance", {})
    return (
        item["verdict"] == "hq",
        float(geometry.get("transverse_width_p20_px", QUALITY_DIAGNOSTICS_DEFAULT_TRANSVERSE_WIDTH_P20_PX)),
        float(geometry.get("logical_visible_pixels", QUALITY_DIAGNOSTICS_DEFAULT_LOGICAL_VISIBLE_PIXELS)),
        float(appearance.get("damage_specific_contrast_retention", QUALITY_DIAGNOSTICS_DEFAULT_DAMAGE_SPECIFIC_CONTRAST_RETENTION)),
        str(item.get("camera_id") or ""),
    )


def _review_state(review: dict[str, Any], region_id: str) -> tuple[str, list[str]]:
    rejected = review.get("rejected", {}).get("damages", {}).get(region_id)
    if rejected is not None:
        return "rejected", [str(rejected.get("reason", "reviewer_rejected"))]
    override = review.get("damage_statuses", {}).get(region_id)
    if override == "low_quality_source":
        return "unreviewed", ["legacy_low_quality_status_migrated_to_source_quality"]
    if override in {"accepted", "needs_review", "rejected"}:
        return str(override), ["reviewer_override"]
    return "unreviewed", []


def _compact_reference(value: dict[str, Any]) -> dict[str, Any]:
    """Keep reviewer/source selection data without masks or surface samples."""
    allowed = {
        "schema_version", "region_id", "member_region_ids", "reference_type",
        "camera_id", "component_id", "source_status", "reason_codes",
        "projected_source_search",
    }
    compact = {key: value[key] for key in allowed if key in value}
    original = value.get("original_source_reference")
    if isinstance(original, dict):
        compact["original_source_reference"] = {
            key: original[key]
            for key in ("region_id", "camera_id", "reference_type", "source_status", "reason_codes")
            if key in original
        }
    return compact


def build_quality_diagnostics(
    configuration: LoadedConfiguration,
    *,
    run_name: str,
) -> Path:
    run_root = configuration.paths.validate_write_target(configuration.paths.run_root / run_name)
    settings = _read(run_root / "learnability_settings.json")
    policy_hash = canonical_json_sha256({"schema": SCHEMA_VERSION, "settings": settings})
    manifest = _read(run_root / "run_manifest.json")
    robust_root = configuration.paths.run_root / str(manifest["parent_run"])
    source_paths = sorted((run_root / "checkpoints" / "source_learnability").glob("*.json"))
    candidate_paths = sorted((run_root / "checkpoints" / "candidate_learnability").glob("*.json"))
    references = {
        path.stem: _payload(path)
        for path in sorted((run_root / "checkpoints" / "source_reference").glob("*.json"))
    }
    source_records = {path.stem: _payload(path) for path in source_paths}
    alias_document = _read(run_root / "hardened_exact_surface_overlap_groups.json")
    aliases = {
        str(key): str(value) for key, value in alias_document.get("aliases", {}).items()
    }
    superseded_damages = {
        str(key): value
        for key, value in alias_document.get("superseded_damages", {}).items()
    }
    sources = {region_id: source_diagnostic(record, settings, policy_hash) for region_id, record in source_records.items()}
    targets: list[dict[str, Any]] = []
    target_by_region: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in candidate_paths:
        camera = _payload(path)
        camera_id = str(camera["camera_id"])
        for candidate in camera.get("candidates", []):
            region_id = str(candidate["region_id"])
            for component in candidate.get("components", []):
                item = target_diagnostic(region_id, camera_id, component, settings, policy_hash)
                item["surface_ownership"] = candidate.get(
                    "surface_ownership", "hardened_physical_instance"
                )
                item["semantic_owner_region_ids"] = list(
                    map(str, candidate.get("semantic_owner_region_ids", [region_id]))
                )
                item["instance_quality_eligible"] = bool(
                    candidate.get("instance_quality_eligible", QUALITY_DIAGNOSTICS_DEFAULT_INSTANCE_QUALITY_ELIGIBLE)
                )
                targets.append(item)
                if item["instance_quality_eligible"]:
                    target_by_region[region_id].append(item)

    legacy_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    base_name = manifest.get("base_learnability_run")
    if base_name:
        base_root = configuration.paths.run_root / str(base_name)
        for path in sorted((base_root / "checkpoints" / "candidate_learnability").glob("*.json")):
            camera = _payload(path)
            for candidate in camera.get("candidates", []):
                region_id = str(candidate["region_id"])
                for component in candidate.get("components", []):
                    status = str(component.get("decision", {}).get("status", "unavailable"))
                    legacy_counts[region_id][status] += 1

    review_path = robust_root.with_name(robust_root.name + ".a3review") / "review_manifest.json"
    review = _read(review_path) if review_path.is_file() else {}
    filtered_status: dict[str, str] = {}
    for path in sorted((robust_root / "checkpoints" / "filtered_surface_evidence").glob("*.json")):
        for item in _payload(path).get("labels", []):
            filtered_status[str(item["label"]["region_id"])] = str(
                item.get("filtered_status", item.get("status", "unresolved"))
            )

    effective_references: dict[str, dict[str, Any]] = {}
    instances: dict[str, dict[str, Any]] = {}
    for region_id in sorted(source_records):
        source = sources[region_id]
        target_items = target_by_region.get(region_id, [])
        hq_targets = sorted(
            (item for item in target_items if item["verdict"] == "hq"),
            key=_target_rank,
            reverse=True,
        )
        existing_reference = _compact_reference(dict(references.get(region_id, {})))
        if source["verdict"] == "lqsource" and hq_targets:
            best = hq_targets[0]
            reference = {
                "schema_version": "approach3_effective_source_reference_v1",
                "region_id": region_id,
                "reference_type": "projected_source",
                "camera_id": best["camera_id"],
                "component_id": best["component_id"],
                "reason_codes": ["hq_projected_reference_available"],
                "original_source_reference": existing_reference,
            }
        else:
            reference = {
                **existing_reference,
                "schema_version": "approach3_effective_source_reference_v1",
                "region_id": region_id,
            }
        reference = _compact_reference(reference)
        effective_references[region_id] = reference
        geometry_state = filtered_status.get(region_id, "unavailable")
        review_state, review_reasons = _review_state(review, region_id)
        supersession = superseded_damages.get(region_id)
        if supersession is not None:
            canonical = str(
                supersession.get("superseded_by_region_id", aliases.get(region_id, region_id))
            )
            review_state = "superseded"
            review_reasons = sorted(
                set(review_reasons) | {"superseded_by_reviewer_confirmed_merge"}
            )
            quality = "rejected"
            reference = {
                "schema_version": "approach3_effective_source_reference_v1",
                "region_id": region_id,
                "reference_type": "superseded_by_merge",
                "canonical_region_id": canonical,
                "reason_codes": ["superseded_by_reviewer_confirmed_merge"],
                "original_source_reference": existing_reference,
            }
            effective_references[region_id] = reference
        elif review_state == "rejected":
            quality = "rejected"
        elif "ambiguous" in geometry_state or geometry_state == "unavailable":
            quality = "needs_review"
        elif source["verdict"] == "hq" or hq_targets:
            quality = "hq"
        else:
            quality = "lqsource"
        accepted = sum(item["verdict"] == "hq" for item in target_items)
        ambiguous = sum(item["verdict"] == "needs_review" for item in target_items)
        rejected = sum(item["verdict"] == "rejected" for item in target_items)
        alias_withheld = sum(
            "hardened_alias_split_requires_selective_rerender" in item.get("reason_codes", [])
            for item in target_items
        )
        legacy_region_counts = dict(sorted(legacy_counts.get(region_id, {}).items()))
        if quality == "hq":
            if reference.get("reference_type") == "projected_source":
                explanation = (
                    f"Original source is LQ, but projected view {reference.get('camera_id')} "
                    "passes all HQ gates and is the active reviewer reference."
                )
            else:
                explanation = (
                    f"HQ-ready instance: original source passes hard P3 gates; {accepted} verified "
                    "HQ target component(s) are available."
                )
                if alias_withheld:
                    explanation += (
                        f" {alias_withheld} legacy alias-union target component(s) are withheld "
                        "until exact selective rerendering."
                    )
                    if legacy_region_counts.get("accepted"):
                        explanation += (
                            f" {legacy_region_counts['accepted']} had passed the pre-split quality "
                            "policy but are not counted as independently owned projections."
                        )
        elif quality == "lqsource":
            explanation = "Original source is LQ and no independently verified HQ replacement is available."
        elif quality == "needs_review":
            explanation = f"Geometry or projection evidence remains unresolved ({geometry_state})."
        elif supersession is not None:
            explanation = (
                f"Superseded by reviewer-confirmed merged parent "
                f"{supersession.get('superseded_by_region_id')}; original source and "
                "surface provenance remain available for restoration."
            )
        else:
            explanation = "The reviewer rejected this physical damage instance."
        baseline_status = {
            "hq": "unreviewed",
            "needs_review": "needs_review",
            "lqsource": "low_quality_source",
            "rejected": "rejected",
        }[quality]
        instances[region_id] = {
            "schema_version": SCHEMA_VERSION,
            "scope": "effective_instance",
            "region_id": region_id,
            "source_observation_quality": source["verdict"],
            "effective_instance_quality": quality,
            "verdict": quality,
            "hard_failure": quality == "rejected",
            "baseline_review_status": baseline_status,
            "review_state": review_state,
            "superseded_by_region_id": (
                supersession.get("superseded_by_region_id")
                if supersession is not None else None
            ),
            "supersession": copy.deepcopy(supersession),
            "active_source_reference": reference,
            "geometry_confidence": geometry_state,
            "target_observation_counts": {
                "hq": accepted,
                "needs_review": ambiguous,
                "rejected": rejected,
                "total": len(target_items),
            },
            "best_target_observations": hq_targets[:3],
            "reason_codes": sorted(set(
                review_reasons
                + (["hq_projected_reference_available"] if reference.get("reference_type") == "projected_source" else [])
                + (["hardened_alias_split_requires_selective_rerender"] if alias_withheld else [])
            )),
            "reason_text": [explanation],
            "primary_limiting_factors": (
                source.get("primary_limiting_factors", [])[:3]
                if quality == "lqsource" else []
            ),
            "dimension_scores": source["dimension_scores"],
            "metrics": {
                "target_observation_counts": {
                    "hq": accepted,
                    "needs_review": ambiguous,
                    "rejected": rejected,
                    "total": len(target_items),
                },
                "alias_union_components_withheld": alias_withheld,
                "legacy_pre_split_target_counts": legacy_region_counts,
            },
            "checks": [],
            "metrics_origin": "cached_policy_metrics",
            "missing_metrics": [],
            "policy_hash": policy_hash,
        }

    for region_id, added in sorted(review.get("added_damages", {}).items()):
        previews = list(added.get("preview_views", []))
        review_state, review_reasons = _review_state(review, region_id)
        instances[region_id] = {
            "schema_version": SCHEMA_VERSION,
            "scope": "effective_instance",
            "region_id": region_id,
            "source_observation_quality": "needs_review",
            "effective_instance_quality": "rejected" if review_state == "rejected" else "needs_review",
            "verdict": "rejected" if review_state == "rejected" else "needs_review",
            "hard_failure": review_state == "rejected",
            "baseline_review_status": "rejected" if review_state == "rejected" else "needs_review",
            "review_state": review_state,
            "active_source_reference": {
                "schema_version": "approach3_effective_source_reference_v1",
                "region_id": region_id,
                "reference_type": "original_source",
                "camera_id": added.get("source_camera_id"),
            },
            "geometry_confidence": added.get("status", "unresolved"),
            "target_observation_counts": {
                "hq": 0,
                "needs_review": len(previews),
                "rejected": 0,
                "total": len(previews),
            },
            "best_target_observations": [],
            "reason_codes": sorted(set(review_reasons + ["reviewer_added_partial_projection_coverage"])),
            "reason_text": [
                "Reviewer-added surface has only preview coverage; complete P3 and correspondence metrics are unavailable."
            ],
            "primary_limiting_factors": [{
                "metric": "projection_coverage",
                "dimension": "geometry",
                "text": "Only reviewer preview coverage is available; exhaustive target metrics are missing.",
            }],
            "dimension_scores": {
                "geometry": 100.0 if added.get("status") == "accepted" else None,
                "resolution": None,
                "appearance": None,
                "correspondence": None,
            },
            "metrics": {"preview_view_count": len(previews)},
            "checks": [],
            "metrics_origin": "reviewer_preview_checkpoint",
            "missing_metrics": [
                "complete_target_geometry", "p3_feature_cells", "spatial_correspondence"
            ],
            "policy_hash": policy_hash,
        }
        effective_references[region_id] = instances[region_id]["active_source_reference"]

    document = {
        "schema_version": SCHEMA_VERSION,
        "run_name": run_name,
        "policy_hash": policy_hash,
        "metric_computation_policy": "cached_first_no_mesh_no_gpu_no_learned_matching",
        "source_observations": [sources[key] for key in sorted(sources)],
        "target_components": sorted(
            targets,
            key=lambda item: (item["region_id"], str(item.get("camera_id")), str(item.get("component_id"))),
        ),
        "effective_instances": [instances[key] for key in sorted(instances)],
        "counts": {
            "source_observations": len(sources),
            "target_components": len(targets),
            "effective_instances": len(instances),
            "hq_instances": sum(item["effective_instance_quality"] == "hq" for item in instances.values()),
            "needs_review_instances": sum(item["effective_instance_quality"] == "needs_review" for item in instances.values()),
            "lqsource_instances": sum(item["effective_instance_quality"] == "lqsource" for item in instances.values()),
            "rejected_instances": sum(item["effective_instance_quality"] == "rejected" for item in instances.values()),
            "superseded_instances": sum(
                item.get("review_state") == "superseded" for item in instances.values()
            ),
        },
        "checkpoint_references": {
            "source_learnability_manifest_sha256": sha256_file(run_root / "checkpoints" / "source_learnability.manifest.json"),
            "candidate_learnability_manifest_sha256": sha256_file(run_root / "checkpoints" / "candidate_learnability.manifest.json"),
        },
    }
    path = run_root / "quality_diagnostics.json"
    atomic_write_json(path, document)
    atomic_write_json(
        run_root / "instance_quality.json",
        {
            "schema_version": "approach3_instance_quality_v1",
            "run_name": run_name,
            "policy_hash": policy_hash,
            "instances": [instances[key] for key in sorted(instances)],
        },
    )
    atomic_write_json(
        run_root / "effective_source_references.json",
        {
            "schema_version": "approach3_effective_source_references_v1",
            "run_name": run_name,
            "policy_hash": policy_hash,
            "references": effective_references,
        },
    )
    _write_quality_csv(run_root / "quality_metrics.csv", sources.values(), targets)
    _write_instance_csv(run_root / "instance_quality.csv", instances.values())
    return path


def _write_quality_csv(path: Path, sources: Iterable[dict[str, Any]], targets: Iterable[dict[str, Any]]) -> None:
    rows = []
    for item in list(sources) + list(targets):
        row = {
            "scope": item["scope"],
            "region_id": item["region_id"],
            "camera_id": item.get("camera_id"),
            "component_id": item.get("component_id"),
            "verdict": item["verdict"],
            "hard_failure": item["hard_failure"],
            "reason_codes": "|".join(item["reason_codes"]),
            "reason_text": " ".join(item["reason_text"]),
            "policy_hash": item["policy_hash"],
        }
        for dimension, value in item["dimension_scores"].items():
            row[f"{dimension}_score"] = value
        for check in item["checks"]:
            prefix = check["metric"]
            row[f"{prefix}__value"] = check.get("value")
            row[f"{prefix}__threshold"] = check.get("threshold")
            row[f"{prefix}__margin"] = check.get("margin")
            row[f"{prefix}__result"] = check.get("result")
        rows.append(row)
    fields = sorted({key for row in rows for key in row})
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_bytes(path, stream.getvalue().encode("utf-8"))


def _write_instance_csv(path: Path, instances: Iterable[dict[str, Any]]) -> None:
    rows = []
    for item in instances:
        counts = item["target_observation_counts"]
        reference = item["active_source_reference"]
        rows.append({
            "region_id": item["region_id"],
            "source_observation_quality": item["source_observation_quality"],
            "effective_instance_quality": item["effective_instance_quality"],
            "baseline_review_status": item["baseline_review_status"],
            "review_state": item["review_state"],
            "geometry_confidence": item["geometry_confidence"],
            "active_reference_type": reference.get("reference_type"),
            "active_reference_camera_id": reference.get("camera_id"),
            "hq_target_count": counts["hq"],
            "needs_review_target_count": counts["needs_review"],
            "rejected_target_count": counts["rejected"],
            "reason_codes": "|".join(item["reason_codes"]),
            "reason_text": " ".join(item["reason_text"]),
            "policy_hash": item["policy_hash"],
        })
    fields = list(rows[0]) if rows else ["region_id"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_bytes(path, stream.getvalue().encode("utf-8"))


def explain_quality(
    configuration: LoadedConfiguration,
    *,
    run_name: str,
    region_id: str,
    camera_id: str | None = None,
) -> dict[str, Any]:
    document = _read(configuration.paths.run_root / run_name / "quality_diagnostics.json")
    instances = {
        item["region_id"]: item for item in document.get("effective_instances", [])
    }
    if region_id not in instances:
        raise QualityDiagnosticsError(f"unknown quality region: {region_id}")
    result: dict[str, Any] = {"instance": instances[region_id]}
    result["source_observations"] = [
        item for item in document.get("source_observations", []) if item["region_id"] == region_id
    ]
    result["target_components"] = [
        item
        for item in document.get("target_components", [])
        if item["region_id"] == region_id
        and (camera_id is None or item.get("camera_id") == camera_id)
    ]
    return result
