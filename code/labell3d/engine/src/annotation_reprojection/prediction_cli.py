from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_configuration, repository_root
from .prediction_pipeline import SemanticPredictionProjectionPipeline
from .progress import read_progress


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annotation-reprojection-predictions",
        description="Source-only semantic-prediction 2D-to-3D inspection pipeline",
    )
    parser.add_argument("command", choices=(
        "validate", "run", "status", "build-review", "attach-confidence", "open-review"
    ))
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--paths-config", type=Path, required=True)
    parser.add_argument("--pipeline-config", type=Path, required=True)
    parser.add_argument("--policy-config", type=Path, default=Path("configs/review_policy.yaml"))
    parser.add_argument("--skip-image-hashes", action="store_true")
    return parser


def _pipeline(args: argparse.Namespace) -> SemanticPredictionProjectionPipeline:
    if args.predictions is None:
        raise ValueError("--predictions is required for this command")
    configuration = load_configuration(
        paths_file=args.paths_config,
        pipeline_file=args.pipeline_config,
        policy_file=args.policy_config,
    )
    return SemanticPredictionProjectionPipeline(
        configuration,
        predictions=args.predictions,
        output_root=args.output_root,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "status":
        state = read_progress(args.output_root / "pipeline_state.json")
        print(json.dumps(state or {"status": "not_started"}, indent=2))
        return 0
    if args.command == "open-review":
        from .reviewer.qt_app import main as reviewer_main

        confidence_manifest = (
            args.output_root / "review" / "prediction_review_confidence.json"
        )
        manifest = (
            confidence_manifest if confidence_manifest.is_file()
            else args.output_root / "review" / "prediction_review.json"
        )
        if not manifest.is_file():
            state = read_progress(args.output_root / "pipeline_state.json")
            print(json.dumps({
                "status": "review_not_ready",
                "message": (
                    "The immutable base review has not been assembled yet. "
                    "Resume or monitor the source-only prediction run."
                ),
                "pipeline_state": state or {"status": "not_started"},
                "expected_review": str(manifest),
            }, indent=2))
            return 2
        return reviewer_main(["--prediction-review", str(manifest)])
    pipeline = _pipeline(args)
    if args.command == "validate":
        print(json.dumps(
            pipeline.validate(verify_images=not args.skip_image_hashes), indent=2
        ))
        return 0
    if args.command == "run":
        print(pipeline.run())
        return 0
    if args.command == "build-review":
        print(pipeline.build_review())
        return 0
    if args.command == "attach-confidence":
        print(pipeline.attach_confidence())
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
