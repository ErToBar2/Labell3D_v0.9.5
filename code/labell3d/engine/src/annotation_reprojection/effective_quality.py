from __future__ import annotations

import copy
import json
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .checkpoints import CheckpointStore
from .config import LoadedConfiguration
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .learnability import _decision, _source_decision, load_learnability_configuration
from .quality_diagnostics import build_quality_diagnostics
from .progress import ProgressReporter
from .resource_governor import automatic_limits, detect_hardware
from .scheduler import DeterministicProcessScheduler, ScheduledItem

# Sampling and execution defaults.
EFFECTIVE_QUALITY_PARAM_RUN_INTEGER_LIMIT = 10


# Sampling and execution defaults.
EFFECTIVE_QUALITY_PARAM_RUN_OLD_ALIAS_TARGET_POLICY = 'withhold'
EFFECTIVE_QUALITY_PARAM_RUN_REVIEW_BAND_POLICY = 'review'


# Module parameters. Explicit configuration overrides take precedence.
EFFECTIVE_QUALITY_DEFAULT_BUILD_DIAGNOSTICS = True
EFFECTIVE_QUALITY_DEFAULT_UNSAFE_ALIAS_COMPONENTS_WITHHELD = 0
EFFECTIVE_QUALITY_DEFAULT_SAME_CLASS_SEMANTIC_UNION_COMPONENTS = 0
EFFECTIVE_QUALITY_DEFAULT_REVIEWER_CONFIRMED_MERGE_COMPONENTS_RECLASSIFIED = 0
EFFECTIVE_QUALITY_DEFAULT_REVIEW_BAND_COMPONENTS_PROMOTED_BY_COMPOUND_EVIDENCE = 0
EFFECTIVE_QUALITY_DEFAULT_MAXIMUM_PENDING = 2
EFFECTIVE_QUALITY_DEFAULT_MAX_WORKERS = 2
EFFECTIVE_QUALITY_RUN_LEN_PENDING_WRITES_THRESHOLD = 2
EFFECTIVE_QUALITY_DEFAULT_VISIBLE_FRACTION = 0.0



class EffectiveQualityError(RuntimeError):
    pass


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise EffectiveQualityError(f"required effective-quality input is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise EffectiveQualityError(f"effective-quality input is not an object: {path}")
    return value


def _payload(path: Path) -> dict[str, Any]:
    value = _read(path)
    payload = value.get("payload", value)
    if not isinstance(payload, dict):
        raise EffectiveQualityError(f"checkpoint payload is invalid: {path}")
    return payload


_CACHED_TARGET_FEATURE_KEYS = (
    "occupied_feature_cells",
    "salient_feature_cells",
    "usable_salient_feature_cells",
    "damage_specific_contrast",
    "local_chromatic_contrast_magnitude",
    "local_lab_contrast_magnitude",
    "local_lab_contrast_vector",
    "luminance_range",
    "sharpness",
    "salient_highlight_fraction",
    "salient_dark_fraction",
)


def _cached_target_features(component: dict[str, Any]) -> dict[str, Any] | None:
    """Recover image-derived features without decoding the target image again."""
    geometry = component.get("decision", {}).get("geometry_metrics", {})
    required = {
        "occupied_feature_cells",
        "salient_feature_cells",
        "usable_salient_feature_cells",
        "damage_specific_contrast",
        "luminance_range",
        "sharpness",
        "salient_highlight_fraction",
        "salient_dark_fraction",
    }
    if not required.issubset(geometry):
        return None
    return {
        key: copy.deepcopy(geometry.get(key, 0.0))
        for key in _CACHED_TARGET_FEATURE_KEYS
    }


def _overlay_reviewer_confirmed_merges(
    hardened: dict[str, Any], review: dict[str, Any]
) -> dict[str, Any]:
    """Apply only explicit, reversible reviewer supersession decisions.

    Automatic hardened aliases remain conservative. A manual merge is a
    separate authority layer and therefore never changes the parent run.
    """
    result = copy.deepcopy(hardened)
    aliases = {
        str(key): str(value) for key, value in result.get("aliases", {}).items()
    }
    merges: dict[str, dict[str, Any]] = {}
    for merge_id, raw in sorted(review.get("merges", {}).items()):
        superseded = sorted(set(map(str, raw.get("supersede_member_ids", []))))
        if not superseded:
            continue
        canonical = str(raw.get("canonical_id", ""))
        members = sorted(set(map(str, raw.get("member_ids", []))))
        if not canonical or canonical not in members:
            raise EffectiveQualityError(
                f"reviewer merge {merge_id} has no valid canonical member"
            )
        if canonical in superseded or not set(superseded).issubset(members):
            raise EffectiveQualityError(
                f"reviewer merge {merge_id} has invalid superseded members"
            )
        missing = sorted(set(members) - set(aliases))
        if missing:
            raise EffectiveQualityError(
                f"reviewer merge {merge_id} references unknown regions: {missing}"
            )
        expanded: set[str] = set()
        groups = result.get("groups", {})
        for member in members:
            previous = aliases.get(member, member)
            expanded.update(map(str, groups.get(previous, [member])))
        expanded.update(members)
        for member in expanded:
            aliases[member] = canonical
        aliases[canonical] = canonical
        merges[canonical] = {
            "merge_id": str(merge_id),
            "canonical_id": canonical,
            "member_region_ids": sorted(expanded),
            "superseded_region_ids": superseded,
            "relation": copy.deepcopy(raw.get("relation", {})),
            "merged_utc": raw.get("merged_utc"),
        }

    # Resolve any pre-existing aliases through the reviewer-selected parent.
    for region_id in sorted(aliases):
        target = aliases[region_id]
        visited = {region_id}
        while target in aliases and aliases[target] != target:
            if target in visited:
                raise EffectiveQualityError("reviewer aliases contain a cycle")
            visited.add(target)
            target = aliases[target]
        aliases[region_id] = target
    groups: dict[str, list[str]] = defaultdict(list)
    for region_id, canonical in sorted(aliases.items()):
        groups[canonical].append(region_id)
    result["aliases"] = aliases
    result["groups"] = {
        canonical: sorted(members) for canonical, members in sorted(groups.items())
    }
    result["reviewer_confirmed_merge_groups"] = merges
    result["superseded_damages"] = copy.deepcopy(
        review.get("superseded_damages", {})
    )
    result["authority_layers"] = [
        "automatic_hardened_exact_overlap",
        "reviewer_confirmed_reversible_supersession",
    ]
    return result


_EFFECTIVE_WORKER_CONTEXT: dict[str, Any] | None = None


def _initialize_effective_worker(context: dict[str, Any]) -> None:
    global _EFFECTIVE_WORKER_CONTEXT
    _EFFECTIVE_WORKER_CONTEXT = context


def _process_effective_camera(path_text: str) -> dict[str, Any]:
    context = _EFFECTIVE_WORKER_CONTEXT
    if context is None:
        raise RuntimeError("effective-quality worker was not initialized")
    path = Path(path_text)
    camera = copy.deepcopy(_payload(path))
    accepted = 0
    counters = {
        "unsafe_alias_components_withheld": 0,
        "same_class_semantic_union_components": 0,
        "reviewer_confirmed_merge_components_reclassified": 0,
        "review_band_components_promoted_by_compound_evidence": 0,
    }
    unresolved: list[dict[str, Any]] = []
    review_band_reasons = set(context["review_band_reasons"])
    for item in camera.get("unresolved_meaningful_components", []):
        reasons = set(map(str, item.get("reason_codes", [])))
        if (
            context["review_band_policy"] == "accept_hard_gate_pass"
            and reasons
            and reasons <= review_band_reasons
        ):
            continue
        unresolved.append(copy.deepcopy(item))
    for candidate in camera.get("candidates", []):
        region_id = str(candidate["region_id"])
        old_members = list(map(str, context["old_groups"].get(region_id, [region_id])))
        is_old_union = region_id in context["affected_canonicals"]
        confirmed_merge = context["confirmed_merges"].get(region_id)
        confirmed_members = set(
            map(str, confirmed_merge.get("member_region_ids", []))
        ) if confirmed_merge else set()
        is_confirmed_union = bool(
            confirmed_merge and set(old_members) == confirmed_members
        )
        if is_confirmed_union:
            candidate.update(
                {
                    "surface_ownership": "reviewer_confirmed_surface_union",
                    "semantic_owner_region_ids": sorted(old_members),
                    "instance_quality_eligible": True,
                    "instance_quality_region_id": region_id,
                    "alias_resolution_reason": (
                        "reviewer_confirmed_merge_restores_parent_candidate_ownership"
                    ),
                    "reviewer_merge_id": confirmed_merge["merge_id"],
                }
            )
        elif is_old_union and context["alias_policy"] == "same_class_semantic_union":
            candidate.update(
                {
                    "surface_ownership": "same_class_semantic_union",
                    "semantic_owner_region_ids": sorted(old_members),
                    "instance_quality_eligible": False,
                    "alias_resolution_reason": (
                        "hardened_instances_remain_separate_semantic_pixels_emitted_once"
                    ),
                }
            )
        for component in candidate.get("components", []):
            decision = component.setdefault("decision", {})
            hard_skipped = (
                decision.get("analysis_evaluation", {}).get("status")
                == "not_evaluated_after_hard_failure"
            )
            if (
                is_confirmed_union
                and decision.get("status") != "source_observation_not_duplicate_target"
                and not hard_skipped
            ):
                features = _cached_target_features(component)
                if features is None:
                    decision["status"] = "ambiguous"
                    decision["quality_tier"] = "needs_review"
                    decision["reason_codes"] = sorted(
                        set(map(str, decision.get("reason_codes", [])))
                        | {"confirmed_merge_cached_features_incomplete"}
                    )
                else:
                    component["decision"] = _decision(
                        component,
                        features,
                        context["references"][region_id],
                        context["settings"],
                    )
                    decision = component["decision"]
                    merged_area = confirmed_merge.get("relation", {}).get(
                        "merged_union_area_m2"
                    )
                    if isinstance(merged_area, (int, float)):
                        geometry = decision.setdefault("geometry_metrics", {})
                        geometry["surface_area_m2"] = float(merged_area)
                        geometry["visible_surface_area_m2"] = float(merged_area) * float(
                            geometry.get("visible_fraction", EFFECTIVE_QUALITY_DEFAULT_VISIBLE_FRACTION)
                        )
                        geometry["surface_area_origin"] = (
                            "reviewer_confirmed_exact_surface_union"
                        )
                    counters["reviewer_confirmed_merge_components_reclassified"] += 1
            decision_reasons = set(map(str, decision.get("reason_codes", [])))
            if (
                decision.get("status") == "ambiguous"
                and context["review_band_policy"] == "accept_hard_gate_pass"
                and decision_reasons
                and decision_reasons <= review_band_reasons
            ):
                decision["status"] = "accepted"
                decision["quality_tier"] = "main"
                decision["advisory_reason_codes"] = sorted(decision_reasons)
                decision["reason_codes"] = ["compound_p3_hard_gates_passed"]
                decision["review_band_resolution"] = (
                    "accepted_after_all_hard_resolution_appearance_and_correspondence_gates"
                )
                counters["review_band_components_promoted_by_compound_evidence"] += 1
            if (
                is_old_union
                and context["alias_policy"] == "withhold"
                and decision.get("status") not in {
                    "source_observation_not_duplicate_target",
                    "reject_p3_learnability",
                }
            ):
                decision["status"] = "ambiguous"
                decision["quality_tier"] = "needs_review"
                decision["reason_codes"] = sorted(
                    set(map(str, decision.get("reason_codes", [])))
                    | {"hardened_alias_split_requires_selective_rerender"}
                )
                unresolved.append(
                    {
                        "region_id": region_id,
                        "component_id": component.get("component_id"),
                        "reason_codes": ["hardened_alias_split_requires_selective_rerender"],
                    }
                )
                counters["unsafe_alias_components_withheld"] += 1
            elif decision.get("status") == "accepted":
                decision["quality_tier"] = "main"
                if (
                    is_old_union
                    and context["alias_policy"] == "same_class_semantic_union"
                    and not is_confirmed_union
                ):
                    decision["semantic_owner_region_ids"] = sorted(old_members)
                    decision["instance_quality_eligible"] = False
                    counters["same_class_semantic_union_components"] += 1
                accepted += 1
    camera_key = str(camera.get("camera_id", "")).casefold()
    weak_active_sources = list(
        context["weak_active_sources_by_camera"].get(camera_key, [])
    )
    if unresolved:
        camera_status = "needs_review"
    elif accepted or camera_key in context["source_camera_keys"]:
        camera_status = "lqsource" if weak_active_sources else "main_eligible"
    else:
        camera_status = "excluded_no_verified_label"
    camera.update(
        {
            "schema_version": "approach3_candidate_effective_quality_v1",
            "base_candidate_learnability_sha256": sha256_file(path),
            "camera_status": camera_status,
            "accepted_component_count": accepted,
            "contains_lqsource": bool(weak_active_sources),
            "weak_source_region_ids": sorted(weak_active_sources),
            "unresolved_meaningful_components": unresolved,
            "metrics_origin": "adopted_cached_metrics_policy_reclassified",
            "effective_quality_execution_counts": counters,
        }
    )
    return camera


class EffectiveQualityPipeline:
    """Cheap quality derivation over immutable learnability/component metrics.

    The stage intentionally does not load images, the mesh, or the GPU. Old
    alias-union target masks cannot be assigned back to one physical instance
    from metrics alone.  They can, however, remain useful class-semantic masks:
    every painted member is class 0 and the union emits each pixel once.  This
    distinction is controlled by the effective-quality policy and is explicit
    in every derived candidate.
    """

    def __init__(
        self,
        configuration: LoadedConfiguration,
        *,
        base_learnability_run: str,
        run_name: str,
        learnability_file: Path | None = None,
    ) -> None:
        if base_learnability_run == run_name:
            raise EffectiveQualityError("effective-quality run requires a new run name")
        self.configuration = configuration
        self.base_name = base_learnability_run
        self.base_root = configuration.paths.run_root / base_learnability_run
        self.run_name = run_name
        self.run_root = configuration.paths.validate_write_target(
            configuration.paths.run_root / run_name
        )
        self.settings = load_learnability_configuration(learnability_file)
        self.progress = ProgressReporter(self.run_root / "pipeline_state.json")

    def _identity(self) -> str:
        base_manifest = _read(self.base_root / "run_manifest.json")
        robust_root = self.configuration.paths.run_root / str(base_manifest["parent_run"])
        review_path = robust_root.with_name(robust_root.name + ".a3review") / "review_manifest.json"
        return canonical_json_sha256(
            {
                "schema_version": "approach3_effective_quality_run_identity_v3",
                "base_learnability_run": self.base_name,
                "base_summary_sha256": sha256_file(self.base_root / "summary.json"),
                "base_candidate_manifest_sha256": sha256_file(
                    self.base_root / "checkpoints" / "candidate_learnability.manifest.json"
                ),
                "settings": self.settings,
                "status_model": "source_instance_target_review_separated_v1",
                "review_manifest_sha256": (
                    sha256_file(review_path) if review_path.is_file() else None
                ),
            }
        )

    def audit(self) -> Path:
        identity = self._identity()
        self.run_root.mkdir(parents=True, exist_ok=True)
        audit_path = self.run_root / "effective_quality_audit.json"
        source_manifest_path = (
            self.run_root / "checkpoints" / "source_learnability.manifest.json"
        )
        if audit_path.is_file() and source_manifest_path.is_file():
            existing_audit = _read(audit_path)
            if existing_audit.get("run_identity") != identity:
                raise EffectiveQualityError(
                    "completed effective-quality audit identity differs from current inputs"
                )
            self.progress.update(
                stage="effective_quality_source_audit_adopted",
                completed=1,
                total=1,
                status="stage_complete",
            )
            return audit_path
        base_manifest = _read(self.base_root / "run_manifest.json")
        robust_name = str(base_manifest["parent_run"])
        robust_root = self.configuration.paths.run_root / robust_name
        hardened = _read(self.base_root / "hardened_exact_surface_overlap_groups.json")
        parent_aliases = _read(robust_root / "exact_surface_overlap_groups.json")
        review_path = robust_root.with_name(robust_root.name + ".a3review") / "review_manifest.json"
        review = _read(review_path) if review_path.is_file() else {}
        hardened = _overlay_reviewer_confirmed_merges(hardened, review)
        source_paths = sorted(
            (self.base_root / "checkpoints" / "source_learnability").glob("*.json")
        )
        if not source_paths:
            raise EffectiveQualityError("base learnability run contains no source metrics")
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=identity)
        weak: list[str] = []
        for index, path in enumerate(source_paths, start=1):
            record = copy.deepcopy(_payload(path))
            status, reasons = _source_decision(
                record["metrics"], record["project_baseline"], self.settings
            )
            feedback = record.get("review_feedback")
            if feedback is not None and feedback.get("verdict") == "low_quality_original_source":
                status = "ground_truth_feature_weak"
                reasons = sorted(
                    set(reasons)
                    | set(map(str, feedback.get("reason_codes", [])))
                    | {"reviewer_confirmed_low_quality_original_source"}
                )
            record.update(
                {
                    "schema_version": "approach3_source_learnability_v3",
                    "source_status": status,
                    "reason_codes": reasons,
                    "base_checkpoint_sha256": sha256_file(path),
                    "metrics_origin": "adopted_cached_metrics_policy_reclassified",
                }
            )
            store.write_unit("source_learnability", record["region_id"], record)
            if status == "ground_truth_feature_weak":
                weak.append(record["region_id"])
            self.progress.update(
                stage="effective_quality_source_audit",
                completed=index,
                total=len(source_paths),
                current_id=record["region_id"],
            )
        source_manifest = store.freeze_stage("source_learnability")
        atomic_write_json(self.run_root / "hardened_exact_surface_overlap_groups.json", hardened)
        atomic_write_json(self.run_root / "learnability_settings.json", self.settings)
        audit = {
            "schema_version": "approach3_effective_quality_audit_v1",
            "run_identity": identity,
            "run_name": self.run_name,
            "base_learnability_run": self.base_name,
            "parent_run": robust_name,
            "source_region_count": len(source_paths),
            "weak_source_region_ids": sorted(weak),
            "source_learnability_manifest_sha256": sha256_file(source_manifest),
            "hardened_aliases_sha256": canonical_json_sha256(hardened.get("aliases", {})),
            "review_manifest_sha256": (
                sha256_file(review_path) if review_path.is_file() else None
            ),
            "reviewer_confirmed_merge_count": len(
                hardened.get("reviewer_confirmed_merge_groups", {})
            ),
            "superseded_damage_count": len(hardened.get("superseded_damages", {})),
            "rejected_parent_alias_group_count": sum(
                len(members) > 1 for members in parent_aliases.get("groups", {}).values()
            ),
            "rejected_parent_alias_member_count": sum(
                len(members) for members in parent_aliases.get("groups", {}).values() if len(members) > 1
            ),
            "computation_policy": "cached_metrics_only_no_image_mesh_gpu_or_learned_matching",
            "protected_base_files": {
                "summary.json": sha256_file(self.base_root / "summary.json"),
                "candidate_learnability.manifest.json": sha256_file(
                    self.base_root / "checkpoints" / "candidate_learnability.manifest.json"
                ),
                "robust_summary.json": sha256_file(robust_root / "summary.json"),
            },
        }
        atomic_write_json(audit_path, audit)
        atomic_write_json(
            self.run_root / "run_manifest.json",
            {
                "schema_version": "approach3_effective_quality_run_manifest_v1",
                "run_identity": identity,
                "run_name": self.run_name,
                "base_learnability_run": self.base_name,
                "parent_run": robust_name,
                "settings_sha256": canonical_json_sha256(self.settings),
                "review_manifest_sha256": audit["review_manifest_sha256"],
            },
        )
        self.progress.update(
            stage="effective_quality_source_audit",
            completed=len(source_paths),
            total=len(source_paths),
            status="stage_complete",
        )
        return audit_path

    def run(self, *, build_diagnostics: bool = EFFECTIVE_QUALITY_DEFAULT_BUILD_DIAGNOSTICS) -> Path:
        audit_path = self.run_root / "effective_quality_audit.json"
        if not audit_path.is_file():
            raise EffectiveQualityError("run audit-effective-quality first")
        identity = self._identity()
        audit = _read(audit_path)
        if audit.get("run_identity") != identity:
            raise EffectiveQualityError("effective-quality audit identity changed")
        source_records = {
            path.stem: _payload(path)
            for path in sorted((self.run_root / "checkpoints" / "source_learnability").glob("*.json"))
        }
        hardened = _read(self.run_root / "hardened_exact_surface_overlap_groups.json")
        aliases = {str(key): str(value) for key, value in hardened.get("aliases", {}).items()}
        groups = {str(key): list(value) for key, value in hardened.get("groups", {}).items()}
        robust_root = self.configuration.paths.run_root / str(audit["parent_run"])
        old_alias_document = _read(robust_root / "exact_surface_overlap_groups.json")
        confirmed_merges = {
            str(key): value
            for key, value in hardened.get("reviewer_confirmed_merge_groups", {}).items()
        }
        affected_canonicals = {
            str(canonical)
            for canonical, members in old_alias_document.get("groups", {}).items()
            if len(members) > 1
        }
        old_member_ids = {
            str(member)
            for members in old_alias_document.get("groups", {}).values()
            if len(members) > 1
            for member in members
        }
        effective_policy = self.settings.get("effective_quality", {})
        alias_policy = str(effective_policy.get("old_alias_target_policy", EFFECTIVE_QUALITY_PARAM_RUN_OLD_ALIAS_TARGET_POLICY))
        review_band_policy = str(effective_policy.get("review_band_policy", EFFECTIVE_QUALITY_PARAM_RUN_REVIEW_BAND_POLICY))
        if alias_policy not in {"withhold", "same_class_semantic_union"}:
            raise EffectiveQualityError(f"unsupported old alias target policy: {alias_policy}")
        if review_band_policy not in {"review", "accept_hard_gate_pass"}:
            raise EffectiveQualityError(f"unsupported review-band policy: {review_band_policy}")
        review_band_reasons = {
            "p3_width_review_band",
            "source_relative_width_review_band",
        }
        base_references = {
            path.stem: _payload(path)
            for path in sorted((self.base_root / "checkpoints" / "source_reference").glob("*.json"))
        }
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=identity)
        references: dict[str, dict[str, Any]] = {}
        for region_id, source in sorted(source_records.items()):
            existing = copy.deepcopy(base_references.get(region_id, {}))
            unsafe_members = set(map(str, existing.get("member_region_ids", []))) & old_member_ids
            if unsafe_members and len(existing.get("member_region_ids", [])) > 1:
                existing = {}
            if not existing:
                existing = {
                    "reference_type": "original_source",
                    "camera_id": source.get("source_camera_id"),
                    "source_status": source["source_status"],
                    "reason_codes": source.get("reason_codes", []),
                    **source.get("metrics", {}),
                }
            existing.update(
                {
                    "schema_version": "approach3_active_source_reference_v2",
                    "region_id": region_id,
                    "member_region_ids": groups.get(region_id, [region_id]),
                    "source_status": (
                        "projected_source"
                        if existing.get("reference_type") == "projected_source"
                        else source["source_status"]
                    ),
                }
            )
            references[region_id] = existing
            store.write_unit("source_reference", region_id, existing)
        source_reference_manifest = store.freeze_stage("source_reference")

        base_candidates = sorted(
            (self.base_root / "checkpoints" / "candidate_learnability").glob("*.json")
        )
        counts: dict[str, int] = defaultdict(int)
        withheld = 0
        semantic_union_components = 0
        confirmed_merge_components_reclassified = 0
        promoted_review_band_components = 0
        weak_active_sources_by_camera: dict[str, list[str]] = defaultdict(list)
        source_camera_keys: set[str] = set()
        for region_id, source in source_records.items():
            camera_key = str(source.get("source_camera_id", "")).casefold()
            source_camera_keys.add(camera_key)
            if (
                source["source_status"] == "ground_truth_feature_weak"
                and references[region_id].get("reference_type") != "projected_source"
            ):
                weak_active_sources_by_camera[camera_key].append(region_id)
        context = {
            "old_groups": old_alias_document.get("groups", {}),
            "affected_canonicals": affected_canonicals,
            "confirmed_merges": confirmed_merges,
            "references": references,
            "settings": self.settings,
            "alias_policy": alias_policy,
            "review_band_policy": review_band_policy,
            "review_band_reasons": review_band_reasons,
            "weak_active_sources_by_camera": dict(weak_active_sources_by_camera),
            "source_camera_keys": source_camera_keys,
        }
        pending: list[Path] = []
        completed = 0
        for path in base_candidates:
            existing = store.read_unit("candidate_learnability", path.stem)
            if existing is None:
                pending.append(path)
                continue
            counts[str(existing.get("camera_status", "unknown"))] += 1
            execution_counts = existing.get("effective_quality_execution_counts", {})
            withheld += int(execution_counts.get("unsafe_alias_components_withheld", EFFECTIVE_QUALITY_DEFAULT_UNSAFE_ALIAS_COMPONENTS_WITHHELD))
            semantic_union_components += int(
                execution_counts.get("same_class_semantic_union_components", EFFECTIVE_QUALITY_DEFAULT_SAME_CLASS_SEMANTIC_UNION_COMPONENTS)
            )
            confirmed_merge_components_reclassified += int(
                execution_counts.get("reviewer_confirmed_merge_components_reclassified", EFFECTIVE_QUALITY_DEFAULT_REVIEWER_CONFIRMED_MERGE_COMPONENTS_RECLASSIFIED)
            )
            promoted_review_band_components += int(
                execution_counts.get("review_band_components_promoted_by_compound_evidence", EFFECTIVE_QUALITY_DEFAULT_REVIEW_BAND_COMPONENTS_PROMOTED_BY_COMPOUND_EVIDENCE)
            )
            completed += 1
        limits = automatic_limits(detect_hardware())
        workers = min(EFFECTIVE_QUALITY_PARAM_RUN_INTEGER_LIMIT, limits.cv_workers)
        scheduler = DeterministicProcessScheduler(
            workers=workers,
            maximum_pending=workers * EFFECTIVE_QUALITY_DEFAULT_MAXIMUM_PENDING,
            initializer=_initialize_effective_worker,
            initargs=(context,),
        )
        scheduled = [
            ScheduledItem(unit_id=path.stem, value=str(path)) for path in pending
        ]
        pending_writes: deque[tuple[str, dict[str, Any], Future[Any]]] = deque()

        def finish_write(unit_id: str, camera: dict[str, Any], future: Future[Any]) -> None:
            nonlocal completed, withheld, semantic_union_components
            nonlocal confirmed_merge_components_reclassified
            nonlocal promoted_review_band_components
            future.result()
            counts[str(camera["camera_status"])] += 1
            values = camera["effective_quality_execution_counts"]
            withheld += int(values["unsafe_alias_components_withheld"])
            semantic_union_components += int(values["same_class_semantic_union_components"])
            confirmed_merge_components_reclassified += int(
                values["reviewer_confirmed_merge_components_reclassified"]
            )
            promoted_review_band_components += int(
                values["review_band_components_promoted_by_compound_evidence"]
            )
            completed += 1
            if completed % 100 == 0 or completed == len(base_candidates):
                self.progress.update(
                    stage="effective_quality_cached_policy",
                    completed=completed,
                    total=len(base_candidates),
                    current_id=unit_id,
                )

        try:
            with ThreadPoolExecutor(
                max_workers=EFFECTIVE_QUALITY_DEFAULT_MAX_WORKERS, thread_name_prefix="annotation-checkpoint"
            ) as writers:
                for unit_id, camera in scheduler.map_ordered(
                    scheduled, _process_effective_camera
                ):
                    pending_writes.append(
                        (
                            unit_id,
                            camera,
                            writers.submit(
                                store.write_unit,
                                "candidate_learnability",
                                unit_id,
                                camera,
                            ),
                        )
                    )
                    if len(pending_writes) >= EFFECTIVE_QUALITY_RUN_LEN_PENDING_WRITES_THRESHOLD:
                        finish_write(*pending_writes.popleft())
                while pending_writes:
                    finish_write(*pending_writes.popleft())
        except Exception as error:
            self.progress.update(
                stage="effective_quality_cached_policy",
                completed=completed,
                total=len(base_candidates),
                status="failed",
                error=str(error),
            )
            raise
        candidate_manifest = store.freeze_stage("candidate_learnability")
        summary = {
            "schema_version": "approach3_effective_quality_summary_v1",
            "run_identity": identity,
            "run_name": self.run_name,
            "base_learnability_run": self.base_name,
            "parent_run": audit["parent_run"],
            "camera_counts": dict(sorted(counts.items())),
            "source_learnability_manifest_sha256": sha256_file(
                self.run_root / "checkpoints" / "source_learnability.manifest.json"
            ),
            "source_reference_manifest_sha256": sha256_file(source_reference_manifest),
            "candidate_learnability_manifest_sha256": sha256_file(candidate_manifest),
            "unsafe_alias_components_withheld": withheld,
            "same_class_semantic_union_components": semantic_union_components,
            "reviewer_confirmed_merge_components_reclassified": (
                confirmed_merge_components_reclassified
            ),
            "review_band_components_promoted_by_compound_evidence": (
                promoted_review_band_components
            ),
            "effective_quality_policy": {
                "old_alias_target_policy": alias_policy,
                "review_band_policy": review_band_policy,
            },
            "expensive_recomputation": {
                "image_decodes": 0,
                "mesh_loads": 0,
                "gpu_renders": 0,
                "learned_matches": 0,
            },
            "diagnostics": (
                "materialized"
                if build_diagnostics
                else "deferred_to_downstream_spatial_quality"
            ),
        }
        atomic_write_json(self.run_root / "summary.json", summary)
        if build_diagnostics:
            build_quality_diagnostics(self.configuration, run_name=self.run_name)
        self.progress.update(
            stage="effective_quality_complete",
            completed=len(base_candidates),
            total=len(base_candidates),
            status="complete",
        )
        return self.run_root / "summary.json"
