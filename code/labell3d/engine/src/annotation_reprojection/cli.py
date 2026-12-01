from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from .config import load_configuration, repository_root
from .benchmarking import benchmark_runs
from .equivalence import validate_equivalence
from .fast_pipeline import FastApproach3Pipeline
from .pipeline import Approach3Pipeline
from .progress import read_progress
from .review import evaluate_policy, export_review
from .run_config import configuration_for_run
from .tiny_dataset import run_tiny_dataset
from .validation import validate_run
from .visible_dataset import export_visible_dataset
from .robust_export import export_robust_dataset
from .robust_pipeline import RobustApproach3Pipeline
from .debug_visuals import export_unfiltered_debug_visuals
from .distortion_repair import DistortionRepairPipeline
from .learnability import LearnabilityPipeline
from .learnability_export import export_learnability_dataset
from .effective_quality import EffectiveQualityPipeline
from .quality_diagnostics import explain_quality
from .spatial_quality import SpatialQualityPipeline


def _policy(path: str | None) -> dict:
    policy_path = Path(path) if path else repository_root() / "configs" / "review_policy.yaml"
    value = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"policy must be an object: {policy_path}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="annotation-reprojection-tools")
    parser.add_argument("--paths-config", type=Path)
    parser.add_argument("--pipeline-config", type=Path)
    parser.add_argument("--policy-config", type=Path)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "run",
        help="resume or start the materialized diagnostic projection pipeline",
    )
    fast = subparsers.add_parser("run-fast", help="resume or start the implicit-paint pipeline")
    fast.add_argument("--run-name", default="development_projection_review_fast")
    repair = subparsers.add_parser(
        "repair-distortion",
        help="rebuild distortion-safe source evidence and selectively rerender targets",
    )
    repair.add_argument("--parent-fast-run", required=True)
    repair.add_argument("--fast-run-name", required=True)
    repair.add_argument("--robust-run-name", required=True)
    repair.add_argument("--output-path", type=Path, required=True)
    status = subparsers.add_parser("status", help="show the latest atomic pipeline state")
    status.add_argument("--run-name")
    subparsers.add_parser("validate", help="validate inputs and completed checkpoints")
    evaluate = subparsers.add_parser("evaluate-policy", help="reevaluate thresholds without rendering")
    evaluate.add_argument("--policy", type=str)
    evaluate.add_argument("--run-name")
    export = subparsers.add_parser("export-review", help="write overlays and reviewer JSON")
    export.add_argument("--policy", type=str)
    export.add_argument("--run-name")
    tiny = subparsers.add_parser(
        "tiny-dataset", help="build a bounded Hermalle projection dataset for development review"
    )
    tiny.add_argument("--instances", type=int, default=5)
    tiny.add_argument("--images-per-instance", type=int, default=2)
    tiny.add_argument("--candidate-cameras", type=int, default=24)
    visible = subparsers.add_parser(
        "export-visible-dataset",
        help="export every safe visible image and a reconstructable metadata container",
    )
    visible.add_argument("--run-name", default="development_projection_review")
    visible.add_argument("--output-name", default="full_visible_dataset")
    visible.add_argument("--output-path", type=Path)
    visible.add_argument("--policy", type=str)
    visible.add_argument("--no-visuals", action="store_true")
    benchmark = subparsers.add_parser(
        "benchmark-fast", help="summarize legacy and fast unit timings"
    )
    benchmark.add_argument("--baseline", default="development_projection_review")
    benchmark.add_argument("--candidate", default="development_projection_review_fast")
    equivalence = subparsers.add_parser(
        "validate-equivalence", help="validate strict source, mask, and policy equivalence"
    )
    equivalence.add_argument("--baseline", default="development_projection_review")
    equivalence.add_argument("--candidate", default="development_projection_review_fast")
    audit_robust = subparsers.add_parser(
        "audit-robustness", help="derive and audit filtered V3 surface evidence"
    )
    audit_robust.add_argument("--parent-run", default="development_projection_review_fast")
    audit_robust.add_argument("--run-name", default="development_projection_review_robust")
    run_robust = subparsers.add_parser(
        "run-robust", help="resume deterministic alignment/correspondence corrections"
    )
    run_robust.add_argument("--parent-run", default="development_projection_review_fast")
    run_robust.add_argument("--run-name", default="development_projection_review_robust")
    export_robust = subparsers.add_parser(
        "export-robust", help="export exclusive main and NeedsReview robust datasets"
    )
    export_robust.add_argument("--run-name", default="development_projection_review_robust")
    export_robust.add_argument("--output-path", type=Path, required=True)
    audit_learnability = subparsers.add_parser(
        "audit-learnability", help="derive immutable source P3 learnability and hardened aliases"
    )
    audit_learnability.add_argument("--parent-run", required=True)
    audit_learnability.add_argument("--run-name", required=True)
    audit_learnability.add_argument("--learnability-config", type=Path)
    run_learnability = subparsers.add_parser(
        "run-learnability", help="apply P3 feature-support policy to robust candidate checkpoints"
    )
    run_learnability.add_argument("--parent-run", required=True)
    run_learnability.add_argument("--run-name", required=True)
    run_learnability.add_argument("--learnability-config", type=Path)
    export_learnability = subparsers.add_parser(
        "export-learnability", help="export exclusive main, NeedsReview and LQsource splits"
    )
    export_learnability.add_argument("--run-name", required=True)
    export_learnability.add_argument("--output-path", type=Path, required=True)
    export_learnability.add_argument("--debug-originals-path", type=Path)
    audit_quality = subparsers.add_parser(
        "audit-effective-quality",
        help="adopt cached Kennedy metrics and separate source/instance/target quality",
    )
    audit_quality.add_argument("--base-learnability-run", required=True)
    audit_quality.add_argument("--run-name", required=True)
    audit_quality.add_argument("--learnability-config", type=Path)
    run_quality = subparsers.add_parser(
        "run-effective-quality",
        help="derive deterministic quality explanations without rendering",
    )
    run_quality.add_argument("--base-learnability-run", required=True)
    run_quality.add_argument("--run-name", required=True)
    run_quality.add_argument("--learnability-config", type=Path)
    export_quality = subparsers.add_parser(
        "export-effective-quality",
        help="export the effective-quality dataset and reviewer diagnostics",
    )
    export_quality.add_argument("--run-name", required=True)
    export_quality.add_argument("--output-path", type=Path, required=True)
    explain = subparsers.add_parser(
        "explain-quality", help="print exact quality reasons and threshold margins"
    )
    explain.add_argument("--run-name", required=True)
    explain.add_argument("--region-id", required=True)
    explain.add_argument("--camera-id")
    spatial = subparsers.add_parser(
        "run-spatial-quality",
        help="derive local P3 learnability masks from a frozen effective-quality run",
    )
    spatial.add_argument("--parent-run", required=True)
    spatial.add_argument("--run-name", required=True)
    spatial.add_argument("--learnability-config", type=Path)
    spatial.add_argument("--mode", choices=("enforce", "audit", "off"), default="enforce")
    export_spatial = subparsers.add_parser(
        "export-spatial-quality",
        help="export physical or spatially filtered masks without rerendering",
    )
    export_spatial.add_argument("--run-name", required=True)
    export_spatial.add_argument("--output-path", type=Path, required=True)
    export_spatial.add_argument("--debug-originals-path", type=Path)
    export_spatial.add_argument(
        "--mode", choices=("enforce", "audit", "off"), default=None
    )
    debug_visuals = subparsers.add_parser(
        "export-debug-visuals",
        help="export an inclusive camera interval from unfiltered capture masks",
    )
    debug_visuals.add_argument("--parent-run", default="development_projection_review_fast")
    debug_visuals.add_argument("--output-path", type=Path, required=True)
    debug_visuals.add_argument("--start-camera", required=True)
    debug_visuals.add_argument("--end-camera", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        configuration = load_configuration(
            paths_file=args.paths_config,
            pipeline_file=args.pipeline_config,
            policy_file=args.policy_config,
        )
        run_name = configuration.pipeline["checkpoints"]["run_name"]
        state_path = configuration.paths.run_root / run_name / "pipeline_state.json"
        if args.command == "run":
            if not configuration.paths.production_inputs_complete:
                print(
                    f"NOTICE: original {configuration.pipeline['project_id']} labels are not "
                    "frozen as complete; "
                    "this run is a provisional development checkpoint.",
                    flush=True,
                )
            Approach3Pipeline(configuration).run()
            return 0
        if args.command == "run-fast":
            if not configuration.paths.production_inputs_complete:
                print(
                    f"NOTICE: original {configuration.pipeline['project_id']} labels are not "
                    "frozen as complete; "
                    "this fast run is a provisional development checkpoint.",
                    flush=True,
                )
            FastApproach3Pipeline(configuration, run_name=args.run_name).run()
            return 0
        if args.command == "repair-distortion":
            DistortionRepairPipeline(
                configuration,
                parent_fast_run=args.parent_fast_run,
                fast_run_name=args.fast_run_name,
            ).run()
            robust = RobustApproach3Pipeline(
                configuration,
                parent_run=args.fast_run_name,
                run_name=args.robust_run_name,
            )
            robust.audit()
            robust.run()
            path = export_robust_dataset(
                configuration,
                run_name=args.robust_run_name,
                output_path=args.output_path,
            )
            print(path)
            return 0
        if args.command == "status":
            selected_name = args.run_name or run_name
            state = read_progress(
                configuration.paths.run_root / selected_name / "pipeline_state.json"
            )
            print(json.dumps(state or {"status": "not_started"}, indent=2))
            return 0
        if args.command == "validate":
            result = validate_run(configuration)
            print(json.dumps(result, indent=2))
            return 0 if result["status"] == "valid" else 1
        if args.command == "evaluate-policy":
            selected = configuration_for_run(configuration, args.run_name) if args.run_name else configuration
            path, _ = evaluate_policy(selected, _policy(args.policy))
            print(path)
            return 0
        if args.command == "export-review":
            selected = configuration_for_run(configuration, args.run_name) if args.run_name else configuration
            path = export_review(selected, _policy(args.policy))
            print(path)
            return 0
        if args.command == "tiny-dataset":
            path = run_tiny_dataset(
                configuration,
                instances=args.instances,
                images_per_instance=args.images_per_instance,
                candidate_cameras=args.candidate_cameras,
            )
            print(path)
            return 0
        if args.command == "export-visible-dataset":
            selected = load_configuration(
                paths_file=args.paths_config,
                pipeline_file=args.pipeline_config,
                policy_file=(Path(args.policy) if args.policy else args.policy_config),
            )
            path = export_visible_dataset(
                selected,
                run_name=args.run_name,
                output_name=args.output_name,
                output_path=args.output_path,
                include_visuals=not args.no_visuals,
            )
            print(path)
            return 0
        if args.command == "benchmark-fast":
            path = benchmark_runs(
                configuration, baseline_name=args.baseline, candidate_name=args.candidate
            )
            print(path)
            return 0
        if args.command == "validate-equivalence":
            path, document = validate_equivalence(
                configuration, baseline_name=args.baseline, candidate_name=args.candidate
            )
            print(path)
            return 0 if document["status"] == "valid" else 1
        if args.command == "audit-robustness":
            path = RobustApproach3Pipeline(
                configuration, parent_run=args.parent_run, run_name=args.run_name
            ).audit()
            print(path)
            return 0
        if args.command == "run-robust":
            path = RobustApproach3Pipeline(
                configuration, parent_run=args.parent_run, run_name=args.run_name
            ).run()
            print(path)
            return 0
        if args.command == "export-robust":
            path = export_robust_dataset(
                configuration, run_name=args.run_name, output_path=args.output_path
            )
            print(path)
            return 0
        if args.command == "audit-learnability":
            path = LearnabilityPipeline(
                configuration,
                parent_run=args.parent_run,
                run_name=args.run_name,
                learnability_file=args.learnability_config,
            ).audit()
            print(path)
            return 0
        if args.command == "run-learnability":
            path = LearnabilityPipeline(
                configuration,
                parent_run=args.parent_run,
                run_name=args.run_name,
                learnability_file=args.learnability_config,
            ).run()
            print(path)
            return 0
        if args.command == "export-learnability":
            path = export_learnability_dataset(
                configuration,
                run_name=args.run_name,
                output_path=args.output_path,
                debug_originals_path=args.debug_originals_path,
            )
            print(path)
            return 0
        if args.command == "audit-effective-quality":
            path = EffectiveQualityPipeline(
                configuration,
                base_learnability_run=args.base_learnability_run,
                run_name=args.run_name,
                learnability_file=args.learnability_config,
            ).audit()
            print(path)
            return 0
        if args.command == "run-effective-quality":
            path = EffectiveQualityPipeline(
                configuration,
                base_learnability_run=args.base_learnability_run,
                run_name=args.run_name,
                learnability_file=args.learnability_config,
            ).run()
            print(path)
            return 0
        if args.command == "export-effective-quality":
            path = export_learnability_dataset(
                configuration,
                run_name=args.run_name,
                output_path=args.output_path,
            )
            print(path)
            return 0
        if args.command == "explain-quality":
            print(
                json.dumps(
                    explain_quality(
                        configuration,
                        run_name=args.run_name,
                        region_id=args.region_id,
                        camera_id=args.camera_id,
                    ),
                    indent=2,
                )
            )
            return 0
        if args.command == "run-spatial-quality":
            pipeline = SpatialQualityPipeline(
                configuration,
                parent_run=args.parent_run,
                run_name=args.run_name,
                learnability_file=args.learnability_config,
                mode=args.mode,
            )
            pipeline.audit()
            print(pipeline.run())
            return 0
        if args.command == "export-spatial-quality":
            path = export_learnability_dataset(
                configuration,
                run_name=args.run_name,
                output_path=args.output_path,
                debug_originals_path=args.debug_originals_path,
                spatial_quality_mode_override=args.mode,
            )
            print(path)
            return 0
        if args.command == "export-debug-visuals":
            path = export_unfiltered_debug_visuals(
                configuration,
                parent_run=args.parent_run,
                output_path=args.output_path,
                start_camera_id=args.start_camera,
                end_camera_id=args.end_camera,
            )
            print(path)
            return 0
        raise AssertionError(args.command)
    except KeyboardInterrupt:
        print(
            "\nAnnotationReprojection interrupted; completed atomic units remain resumable.",
            file=sys.stderr,
        )
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
