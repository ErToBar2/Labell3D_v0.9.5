from __future__ import annotations

import argparse
import json
from pathlib import Path

from .surface_evaluation import InspectorMatchingPolicy, SurfaceEvaluationRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annotation-reprojection-3d-evaluation",
        description=(
            "Independent metric-surface comparison of projected ground truth "
            "and semantic prediction evidence"
        ),
    )
    parser.add_argument("command", choices=("validate", "evaluate", "open-review"))
    parser.add_argument("--gt-run", type=Path)
    parser.add_argument("--prediction-review", type=Path)
    parser.add_argument("--mesh-cache-root", type=Path)
    parser.add_argument("--camera-csv", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--minimum-overlap-coefficient", type=float, default=0.10)
    parser.add_argument("--minimum-shared-cells", type=int, default=3)
    parser.add_argument("--minimum-surface-precision-guard", type=float, default=0.10)
    parser.add_argument("--maximum-prediction-to-gt-area-ratio-guard", type=float, default=10.0)
    return parser


def _runner(args: argparse.Namespace) -> SurfaceEvaluationRunner:
    missing = [
        name
        for name in (
            "gt_run", "prediction_review", "mesh_cache_root", "camera_csv", "image_root"
        )
        if getattr(args, name) is None
    ]
    if missing:
        raise ValueError("missing required evaluator arguments: " + ", ".join(missing))
    return SurfaceEvaluationRunner(
        gt_run_root=args.gt_run,
        prediction_review=args.prediction_review,
        mesh_cache_root=args.mesh_cache_root,
        camera_csv=args.camera_csv,
        image_root=args.image_root,
        output_root=args.output_root,
        policy=InspectorMatchingPolicy(
            minimum_overlap_coefficient=args.minimum_overlap_coefficient,
            minimum_shared_cells=args.minimum_shared_cells,
            minimum_surface_precision_guard=args.minimum_surface_precision_guard,
            maximum_prediction_to_gt_area_ratio_guard=(
                args.maximum_prediction_to_gt_area_ratio_guard
            ),
        ),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "open-review":
        from .reviewer.qt_app import main as reviewer_main

        review = args.output_root.resolve(strict=True) / "analysis_visual_review.json"
        if not review.is_file():
            raise FileNotFoundError(f"analysis visual review is missing: {review}")
        return reviewer_main(["--prediction-review", str(review)])
    runner = _runner(args)
    if args.command == "validate":
        prediction, mesh, face_resolutions, resolution_hash = runner._load_and_validate()
        print(json.dumps({
            "status": "valid",
            "mesh_sha256": mesh.mesh_sha256,
            "camera_registry_sha256": prediction["surface_coordinate_system"][
                "camera_registry_sha256"
            ],
            "face_cell_resolutions_sha256": resolution_hash,
            "face_count": len(face_resolutions),
        }, indent=2))
        return 0
    review = runner.run()
    summary = json.loads((args.output_root / "metrics_summary.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "status": "complete",
        "analysis_visual_review": str(review),
        "surface_area_metrics": summary["surface_area_metrics"],
        "inspector_many_to_many_metrics": summary["inspector_many_to_many_metrics"],
        "one_to_one_metrics": summary["one_to_one_metrics"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
