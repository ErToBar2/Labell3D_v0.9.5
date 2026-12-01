from __future__ import annotations

import argparse
import json
from pathlib import Path

from .completion_audit import CompletionAudit, load_completion_audit_configuration


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annotation-reprojection-completion-audit",
        description=(
            "Independent BR01-BR03 human-completion audit of class-0-only "
            "2D-3D-2D label reprojection"
        ),
    )
    parser.add_argument("command", choices=("validate", "evaluate", "report"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-root", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configuration = load_completion_audit_configuration(
        args.config, output_root=args.output_root
    )
    audit = CompletionAudit(configuration)
    if args.command == "validate":
        print(json.dumps(audit.validate(), indent=2, sort_keys=True))
        return 0
    if args.command == "evaluate":
        manifest = audit.evaluate()
        summary = json.loads(
            (configuration.output_root / "summary.json").read_text(encoding="utf-8")
        )
        print(
            json.dumps(
                {
                    "status": "complete",
                    "audit_manifest": str(manifest),
                    "counts": summary["counts"],
                    "annotation_effort": summary["annotation_effort"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    report = audit.report()
    print(json.dumps({"status": "complete", "report": str(report)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
