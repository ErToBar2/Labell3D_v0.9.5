from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from .semantic_experiment import (
    SemanticExperiment,
    SemanticExperimentError,
    load_experiment_configuration,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AnnotationReprojection multi-bridge semantic-segmentation experiment"
    )
    parser.add_argument("--paths-config", type=Path)
    parser.add_argument("--experiment-config", type=Path)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare-evidence")
    export = subparsers.add_parser("export")
    export.add_argument(
        "--variant", required=True, choices=("A2", "C", "D", "E", "F", "G", "I")
    )
    subparsers.add_parser("evaluate-projection")
    subparsers.add_parser("build-review")
    subparsers.add_parser("export-reviewed")
    subparsers.add_parser("validate")
    subparsers.add_parser("status")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        configuration = load_experiment_configuration(
            paths_file=arguments.paths_config,
            experiment_file=arguments.experiment_config,
        )
        experiment = SemanticExperiment(configuration)
        if arguments.command == "prepare-evidence":
            result: object = {"evidence": str(experiment.prepare_evidence())}
        elif arguments.command == "export":
            result = {
                "variant": arguments.variant,
                "manifest": str(experiment.export_variant(arguments.variant)),
            }
        elif arguments.command == "evaluate-projection":
            result = {"summary": str(experiment.evaluate_projection())}
        elif arguments.command == "build-review":
            result = {"review_package": str(experiment.build_review())}
        elif arguments.command == "export-reviewed":
            result = {"manifest": str(experiment.export_reviewed())}
        elif arguments.command == "validate":
            result = {"validation": str(experiment.validate())}
        else:
            result = experiment.status()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (SemanticExperimentError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if "--debug" in sys.argv:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
