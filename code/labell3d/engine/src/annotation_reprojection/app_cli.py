from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmarking import benchmark_runs
from .config import load_configuration
from .equivalence import validate_equivalence
from .fast_pipeline import AnnotationReprojectionPipeline
from .legacy_adapter import LegacyApproach3CheckpointAdapter
from .learnability import LearnabilityPipeline
from .effective_quality import EffectiveQualityPipeline
from .progress import read_progress
from .resource_governor import ResourceGovernor, load_resource_limits
from .robust_pipeline import RobustProjectionPipeline
from .spatial_quality import SpatialQualityPipeline
from .validation import validate_run


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--paths-config", type=Path, required=True)
    parser.add_argument("--pipeline-config", type=Path, required=True)
    parser.add_argument("--policy-config", type=Path, default=Path("configs/review_policy.yaml"))
    parser.add_argument(
        "--resources-config", type=Path, default=Path("configs/resources.yaml")
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="annotation-reprojection")
    subparsers = parser.add_subparsers(dest="command", required=True)
    resources = subparsers.add_parser("resources")
    resources.add_argument("--resources-config", type=Path, default=Path("configs/resources.yaml"))
    adopt = subparsers.add_parser("adopt-approach3")
    adopt.add_argument("--source-run", type=Path, required=True)
    adopt.add_argument("--target-run", type=Path, required=True)
    adopt.add_argument("--stage", action="append", dest="stages")
    for name in (
        "validate",
        "run",
        "run-robust",
        "run-latest",
        "status",
        "benchmark",
        "validate-equivalence",
    ):
        command = subparsers.add_parser(name)
        _common(command)
        if name in {"run", "run-robust", "run-latest", "status"}:
            command.add_argument("--run-name", required=True)
        if name in {"run-robust", "run-latest"}:
            command.add_argument("--parent-run")
            command.add_argument("--robust-run-name", required=True)
        if name in {"benchmark", "validate-equivalence"}:
            command.add_argument("--baseline", required=True)
            command.add_argument("--candidate", required=True)
    analytics = subparsers.add_parser(
        "run-analytics",
        help=(
            "derive learnability, effective-quality, and spatial-quality "
            "checkpoints without exporting image datasets"
        ),
    )
    _common(analytics)
    analytics.add_argument("--robust-run-name", required=True)
    analytics.add_argument(
        "--learnability-run-name",
        default="annotation_reprojection_learnability_v1",
    )
    analytics.add_argument(
        "--quality-run-name",
        default="annotation_reprojection_quality_v1",
    )
    analytics.add_argument(
        "--spatial-run-name",
        default="annotation_reprojection_spatial_v1",
    )
    analytics.add_argument("--learnability-config", type=Path, required=True)
    analytics.add_argument(
        "--spatial-quality-mode",
        choices=("enforce", "audit", "off"),
        default="audit",
    )
    return parser


def _configuration(args: argparse.Namespace):
    return load_configuration(
        paths_file=args.paths_config,
        pipeline_file=args.pipeline_config,
        policy_file=args.policy_config,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "resources":
        governor = ResourceGovernor(load_resource_limits(args.resources_config))
        print(json.dumps(governor.diagnostic(), indent=2))
        return 0
    if args.command == "adopt-approach3":
        output = LegacyApproach3CheckpointAdapter(args.source_run).adopt(
            args.target_run, stages=args.stages
        )
        print(output)
        return 0
    configuration = _configuration(args)
    if args.command == "validate":
        document = validate_run(configuration)
        print(json.dumps(document, indent=2))
        return 0 if document["status"] == "valid" else 1
    if args.command == "run":
        governor = ResourceGovernor(load_resource_limits(args.resources_config))
        AnnotationReprojectionPipeline(
            configuration,
            run_name=args.run_name,
            resource_governor=governor,
        ).run()
        return 0
    if args.command in {"run-robust", "run-latest"}:
        parent_run = args.parent_run or args.run_name
        if args.command == "run-latest":
            governor = ResourceGovernor(load_resource_limits(args.resources_config))
            AnnotationReprojectionPipeline(
                configuration,
                run_name=args.run_name,
                resource_governor=governor,
            ).run()
        robust = RobustProjectionPipeline(
            configuration,
            parent_run=parent_run,
            run_name=args.robust_run_name,
        )
        robust.audit()
        print(robust.run())
        return 0
    if args.command == "status":
        state = read_progress(
            configuration.paths.run_root / args.run_name / "pipeline_state.json"
        )
        print(json.dumps(state or {"status": "not_started"}, indent=2))
        return 0
    if args.command == "run-analytics":
        robust_root = configuration.paths.run_root / args.robust_run_name
        required = (
            robust_root / "run_manifest.json",
            robust_root / "summary.json",
            robust_root / "checkpoints" / "candidate_delta_v3.manifest.json",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "completed robust parent is required before analytics: "
                + ", ".join(missing)
            )

        learnability = LearnabilityPipeline(
            configuration,
            parent_run=args.robust_run_name,
            run_name=args.learnability_run_name,
            learnability_file=args.learnability_config,
        )
        learnability_audit = learnability.audit()
        learnability_summary = learnability.run()

        quality = EffectiveQualityPipeline(
            configuration,
            base_learnability_run=args.learnability_run_name,
            run_name=args.quality_run_name,
            learnability_file=args.learnability_config,
        )
        quality_audit = quality.audit()
        # The final spatial stage materializes the complete quality diagnostics.
        # Avoid building the same multi-gigabyte document twice in this chain.
        quality_summary = quality.run(build_diagnostics=False)

        spatial = SpatialQualityPipeline(
            configuration,
            parent_run=args.quality_run_name,
            run_name=args.spatial_run_name,
            learnability_file=args.learnability_config,
            mode=args.spatial_quality_mode,
        )
        spatial_audit = spatial.audit()
        spatial_summary = spatial.run()
        print(
            json.dumps(
                {
                    "status": "complete",
                    "dataset_exported": False,
                    "robust_parent": str(robust_root),
                    "learnability": {
                        "audit": str(learnability_audit),
                        "summary": str(learnability_summary),
                    },
                    "effective_quality": {
                        "audit": str(quality_audit),
                        "summary": str(quality_summary),
                    },
                    "spatial_quality": {
                        "mode": args.spatial_quality_mode,
                        "audit": str(spatial_audit),
                        "summary": str(spatial_summary),
                    },
                },
                indent=2,
            )
        )
        return 0
    if args.command == "benchmark":
        print(
            benchmark_runs(
                configuration, baseline_name=args.baseline, candidate_name=args.candidate
            )
        )
        return 0
    if args.command == "validate-equivalence":
        path, document = validate_equivalence(
            configuration, baseline_name=args.baseline, candidate_name=args.candidate
        )
        print(path)
        return 0 if document["status"] == "valid" else 1
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
