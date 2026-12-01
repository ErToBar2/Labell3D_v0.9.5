from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .group_correspondence import (
    GROUP_MATCHING_SCHEMA,
    GroupCorrespondencePolicy,
    GroupSurfaceMeasure,
    group_correspondence_metrics,
)
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .mesh_cache import MeshCache
from .prediction_surface import CELL_DTYPE
from .surface_evaluation import _face_areas, _membership, cell_areas


EVALUATION_SCHEMA = "annotation_reprojection_group_correspondence_evaluation_v1"
DIAGNOSTICS_SCHEMA = "annotation_reprojection_group_correspondence_diagnostics_v1"


class GroupCorrespondenceEvaluationError(RuntimeError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GroupCorrespondenceEvaluationError(
            f"cannot read JSON object {path}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise GroupCorrespondenceEvaluationError(f"JSON root is not an object: {path}")
    return value


def _resolve_recorded_path(recorded: str, *, relative_to: Path) -> Path:
    path = Path(recorded)
    if not path.is_absolute():
        path = relative_to / path
    try:
        return path.resolve(strict=True)
    except OSError as exc:
        raise GroupCorrespondenceEvaluationError(
            f"recorded surface-cell file is unavailable: {path}"
        ) from exc


def _load_cells(
    path: Path, *, cells_key: str, offsets_key: str
) -> tuple[np.ndarray, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            cells = np.asarray(archive[cells_key], dtype=CELL_DTYPE)
            offsets = np.asarray(archive[offsets_key], dtype=np.uint64)
    except (OSError, KeyError, ValueError) as exc:
        raise GroupCorrespondenceEvaluationError(
            f"cannot load mapped surface cells {path}: {exc}"
        ) from exc
    if offsets.ndim != 1 or not len(offsets) or int(offsets[0]) != 0:
        raise GroupCorrespondenceEvaluationError(f"invalid offsets in {path}")
    if np.any(offsets[1:] < offsets[:-1]) or int(offsets[-1]) != len(cells):
        raise GroupCorrespondenceEvaluationError(
            f"offsets do not cover the surface-cell array in {path}"
        )
    return cells, offsets


def _split_cells(cells: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    return [
        np.asarray(cells[int(offsets[index]) : int(offsets[index + 1])], dtype=CELL_DTYPE)
        for index in range(len(offsets) - 1)
    ]


def _areas_for_members(face_areas: np.ndarray, members: Sequence[np.ndarray]) -> np.ndarray:
    result = np.empty(len(members), dtype=np.float64)
    for index, cells in enumerate(members):
        unique = np.unique(cells) if len(cells) else np.empty(0, dtype=CELL_DTYPE)
        result[index] = float(np.sum(cell_areas(face_areas, unique)))
    return result


def _sparse_pair_data_from_baseline(
    *,
    baseline: dict[str, Any],
    prediction_records: Sequence[dict[str, Any]],
    gt_ids: Sequence[str],
    prediction_ids: Sequence[str],
    policy: GroupCorrespondencePolicy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Reuse a proven superset of sparse overlaps when its policy permits it.

    The mapped-GT input is itself an evaluation summary. Its legacy graph can
    safely serve as a sparse overlap index when its overlap-coefficient and
    shared-cell gates are no stricter than this matcher's possible seed edges.
    Exact group unions are still recomputed from the NPZ cells.
    """

    identity_policy = baseline.get("identity", {}).get("policy", {})
    legacy_coefficient = identity_policy.get("minimum_overlap_coefficient")
    legacy_shared_cells = identity_policy.get("minimum_shared_cells")
    duplicate_occurrences = baseline.get("surface_area_metrics", {}).get(
        "duplicate_prediction_surface_cell_count"
    )
    if not isinstance(legacy_coefficient, (int, float)) or not isinstance(
        legacy_shared_cells, int
    ):
        return None
    # IoU never exceeds containment, so any seed accepted through IoU has a
    # containment value of at least the IoU threshold.
    minimum_possible_seed_coefficient = min(
        policy.pairwise_iou_threshold, policy.pairwise_containment_threshold
    )
    if float(legacy_coefficient) > minimum_possible_seed_coefficient:
        return None
    if int(legacy_shared_cells) > policy.minimum_shared_cells:
        return None
    if int(duplicate_occurrences or 0) != 0:
        # The legacy summary used single-owner arbitration for shared proposal
        # cells. Fall back to the duplicate-preserving scan in that case.
        return None

    gt_records = baseline.get("ground_truth", {}).get("groups")
    edges = baseline.get("many_to_many_edges")
    if not isinstance(gt_records, list) or not isinstance(edges, list):
        return None
    gt_area_by_id = {
        str(record["ground_truth_id"]): float(record["grid_surface_area_m2"])
        for record in gt_records
    }
    if set(gt_area_by_id) != set(gt_ids):
        return None
    gt_areas = np.asarray([gt_area_by_id[value] for value in gt_ids], dtype=np.float64)
    prediction_areas = np.asarray(
        [float(record.get("surface_area_m2", 0.0)) for record in prediction_records],
        dtype=np.float64,
    )
    gt_index = {value: index for index, value in enumerate(gt_ids)}
    prediction_index = {value: index for index, value in enumerate(prediction_ids)}
    intersection_areas = np.zeros(
        (len(gt_ids), len(prediction_ids)), dtype=np.float64
    )
    intersection_cells = np.zeros(
        (len(gt_ids), len(prediction_ids)), dtype=np.uint64
    )
    for edge in edges:
        gt_id = str(edge.get("ground_truth_id"))
        prediction_id = str(edge.get("prediction_id"))
        if gt_id not in gt_index or prediction_id not in prediction_index:
            return None
        row = gt_index[gt_id]
        column = prediction_index[prediction_id]
        intersection = float(edge["intersection_area_m2"])
        intersection_areas[row, column] = intersection
        intersection_cells[row, column] = int(edge["shared_cell_count"])
        purity = float(edge.get("prediction_purity", 0.0))
        if purity > 0.0:
            # Use the exact cell-derived proposal area represented by the
            # baseline edge rather than a rounded producer-side area field.
            prediction_areas[column] = intersection / purity
    return (
        gt_areas,
        prediction_areas,
        intersection_areas,
        intersection_cells,
        int(duplicate_occurrences or 0),
    )


def _pair_intersections(
    *,
    gt_members: Sequence[np.ndarray],
    prediction_cells: np.ndarray,
    prediction_offsets: np.ndarray,
    face_areas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute GT/prediction overlaps while preserving duplicate proposals.

    A surface cell may occur in several prediction proposals.  Every proposal
    receives its pairwise overlap here; union de-duplication happens only in the
    group-measure callback.  This is necessary for auditable duplicate
    suppression rather than arbitrary first-owner assignment.
    """

    prediction_count = len(prediction_offsets) - 1
    counts = np.diff(prediction_offsets.astype(np.int64))
    owners = np.repeat(np.arange(prediction_count, dtype=np.int32), counts)
    if len(owners) != len(prediction_cells):
        raise GroupCorrespondenceEvaluationError(
            "prediction offsets do not cover the prediction cell array"
        )
    if len(prediction_cells):
        order = np.argsort(prediction_cells, order=CELL_DTYPE.names, kind="stable")
        ordered_cells = np.asarray(prediction_cells[order], dtype=CELL_DTYPE)
        ordered_owners = owners[order]
    else:
        ordered_cells = np.empty(0, dtype=CELL_DTYPE)
        ordered_owners = np.empty(0, dtype=np.int32)

    duplicate_occurrences = 0
    if len(ordered_cells) > 1:
        changed = np.ones(len(ordered_cells), dtype=np.bool_)
        changed[1:] = np.asarray(ordered_cells[1:] != ordered_cells[:-1])
        duplicate_occurrences = int(len(ordered_cells) - int(np.count_nonzero(changed)))

    areas = np.zeros((len(gt_members), prediction_count), dtype=np.float64)
    cell_counts = np.zeros((len(gt_members), prediction_count), dtype=np.uint64)
    if not len(ordered_cells):
        return areas, cell_counts, duplicate_occurrences

    for gt_index, raw_cells in enumerate(gt_members):
        cells = np.unique(raw_cells)
        if not len(cells):
            continue
        weights = cell_areas(face_areas, cells)
        left = np.searchsorted(ordered_cells, cells, side="left")
        right = np.searchsorted(ordered_cells, cells, side="right")
        occurrence_counts = right - left
        present = occurrence_counts > 0
        if not np.any(present):
            continue

        # Account for the first owner of every intersecting cell in one vectorized pass.
        first_owners = ordered_owners[left[present]].astype(np.int64)
        areas[gt_index] += np.bincount(
            first_owners, weights=weights[present], minlength=prediction_count
        )
        cell_counts[gt_index] += np.bincount(
            first_owners, minlength=prediction_count
        ).astype(np.uint64)

        # Repeated occurrences are uncommon and handled explicitly so a duplicate
        # proposal receives the same geometric evidence before redundancy pruning.
        repeated = np.flatnonzero(occurrence_counts > 1)
        for cell_index in repeated:
            extra_owners = ordered_owners[
                int(left[cell_index]) + 1 : int(right[cell_index])
            ].astype(np.int64)
            areas[gt_index] += np.bincount(
                extra_owners,
                weights=np.full(len(extra_owners), weights[cell_index]),
                minlength=prediction_count,
            )
            cell_counts[gt_index] += np.bincount(
                extra_owners, minlength=prediction_count
            ).astype(np.uint64)
    return areas, cell_counts, duplicate_occurrences


class _ExactSurfaceGroupMeasurer:
    def __init__(
        self,
        *,
        gt_members: Sequence[np.ndarray],
        prediction_members: Sequence[np.ndarray],
        face_areas: np.ndarray,
    ) -> None:
        self.gt_members = tuple(gt_members)
        self.prediction_members = tuple(prediction_members)
        self.face_areas = face_areas
        self._union_cache: dict[tuple[str, tuple[int, ...]], np.ndarray] = {}
        self._measure_cache: dict[
            tuple[tuple[int, ...], tuple[int, ...]], GroupSurfaceMeasure
        ] = {}

    def _union(self, kind: str, indexes: tuple[int, ...]) -> np.ndarray:
        indexes = tuple(sorted(set(map(int, indexes))))
        key = (kind, indexes)
        cached = self._union_cache.get(key)
        if cached is not None:
            return cached
        collection = self.gt_members if kind == "gt" else self.prediction_members
        selected = [collection[index] for index in indexes if len(collection[index])]
        if not selected:
            value = np.empty(0, dtype=CELL_DTYPE)
        elif len(selected) == 1:
            value = np.unique(selected[0])
        else:
            value = np.unique(np.concatenate(selected))
        self._union_cache[key] = value
        return value

    def __call__(
        self, gt_indexes: tuple[int, ...], prediction_indexes: tuple[int, ...]
    ) -> GroupSurfaceMeasure:
        gt_indexes = tuple(sorted(set(map(int, gt_indexes))))
        prediction_indexes = tuple(sorted(set(map(int, prediction_indexes))))
        key = (gt_indexes, prediction_indexes)
        cached = self._measure_cache.get(key)
        if cached is not None:
            return cached
        gt_cells = self._union("gt", gt_indexes)
        prediction_cells = self._union("prediction", prediction_indexes)
        gt_area = float(np.sum(cell_areas(self.face_areas, gt_cells)))
        prediction_area = float(
            np.sum(cell_areas(self.face_areas, prediction_cells))
        )
        if len(gt_cells) and len(prediction_cells):
            present, _ = _membership(prediction_cells, gt_cells)
            intersection_cells = gt_cells[present]
            intersection_area = float(
                np.sum(cell_areas(self.face_areas, intersection_cells))
            )
        else:
            intersection_cells = np.empty(0, dtype=CELL_DTYPE)
            intersection_area = 0.0
        value = GroupSurfaceMeasure.from_areas(
            ground_truth_area_m2=gt_area,
            prediction_area_m2=prediction_area,
            intersection_area_m2=intersection_area,
            ground_truth_cell_count=len(gt_cells),
            prediction_cell_count=len(prediction_cells),
            intersection_cell_count=len(intersection_cells),
        )
        self._measure_cache[key] = value
        return value


def evaluate_group_correspondence(
    *,
    mapped_gt_summary: Path,
    prediction_review: Path,
    mesh_cache_root: Path,
    output_root: Path,
    policy: GroupCorrespondencePolicy | None = None,
) -> Path:
    """Run the isolated group matcher over already-mapped GT and predictions."""

    mapped_gt_summary = mapped_gt_summary.resolve(strict=True)
    prediction_review = prediction_review.resolve(strict=True)
    mesh_cache_root = mesh_cache_root.resolve(strict=True)
    output_root = output_root.resolve(strict=False)
    output_root.mkdir(parents=True, exist_ok=True)
    selected_policy = policy or GroupCorrespondencePolicy()

    baseline = _read_json(mapped_gt_summary)
    prediction = _read_json(prediction_review)
    mesh = MeshCache.open(mesh_cache_root)
    baseline_mesh_hash = baseline.get("identity", {}).get("mesh_sha256")
    if baseline_mesh_hash != mesh.mesh_sha256:
        raise GroupCorrespondenceEvaluationError(
            "mapped GT summary and mesh cache hashes differ"
        )
    if prediction.get("mesh_sha256") != mesh.mesh_sha256:
        raise GroupCorrespondenceEvaluationError(
            "mapped predictions and mesh cache hashes differ"
        )

    ground_truth = baseline.get("ground_truth")
    if not isinstance(ground_truth, dict):
        raise GroupCorrespondenceEvaluationError(
            "mapped GT summary does not contain ground_truth metadata"
        )
    gt_ids = [str(value) for value in ground_truth.get("group_ids", [])]
    prediction_records = prediction.get("proposals")
    if not isinstance(prediction_records, list):
        raise GroupCorrespondenceEvaluationError(
            "prediction review does not contain mapped proposals"
        )
    prediction_ids = [str(record["region_id"]) for record in prediction_records]
    prediction_scores = [record.get("prediction_confidence") for record in prediction_records]

    gt_cells_path = _resolve_recorded_path(
        str(ground_truth["surface_cells_file"]), relative_to=mapped_gt_summary.parent
    )
    expected_gt_hash = str(ground_truth["surface_cells_sha256"])
    if sha256_file(gt_cells_path) != expected_gt_hash:
        raise GroupCorrespondenceEvaluationError("mapped GT surface-cell hash differs")
    prediction_cells_path = _resolve_recorded_path(
        str(prediction["surface_cells_file"]), relative_to=prediction_review.parent
    )
    expected_prediction_hash = str(prediction["surface_cells_sha256"])
    if sha256_file(prediction_cells_path) != expected_prediction_hash:
        raise GroupCorrespondenceEvaluationError(
            "mapped prediction surface-cell hash differs"
        )

    gt_cells, gt_offsets = _load_cells(
        gt_cells_path, cells_key="cells", offsets_key="group_offsets"
    )
    prediction_cells, prediction_offsets = _load_cells(
        prediction_cells_path, cells_key="cells", offsets_key="proposal_offsets"
    )
    if len(gt_offsets) != len(gt_ids) + 1:
        raise GroupCorrespondenceEvaluationError(
            "mapped GT offsets do not match ground-truth identifiers"
        )
    if len(prediction_offsets) != len(prediction_ids) + 1:
        raise GroupCorrespondenceEvaluationError(
            "mapped prediction offsets do not match prediction identifiers"
        )

    gt_members = _split_cells(gt_cells, gt_offsets)
    prediction_members = _split_cells(prediction_cells, prediction_offsets)
    face_areas = _face_areas(mesh)
    sparse_pair_data = _sparse_pair_data_from_baseline(
        baseline=baseline,
        prediction_records=prediction_records,
        gt_ids=gt_ids,
        prediction_ids=prediction_ids,
        policy=selected_policy,
    )
    if sparse_pair_data is None:
        pairwise_overlap_source = "duplicate_preserving_full_surface_cell_scan"
        gt_areas = _areas_for_members(face_areas, gt_members)
        prediction_areas = _areas_for_members(face_areas, prediction_members)
        intersection_areas, intersection_cells, duplicate_prediction_occurrences = (
            _pair_intersections(
                gt_members=gt_members,
                prediction_cells=prediction_cells,
                prediction_offsets=prediction_offsets,
                face_areas=face_areas,
            )
        )
    else:
        pairwise_overlap_source = "validated_sparse_superset_from_mapped_gt_summary"
        (
            gt_areas,
            prediction_areas,
            intersection_areas,
            intersection_cells,
            duplicate_prediction_occurrences,
        ) = sparse_pair_data
    measure_group = _ExactSurfaceGroupMeasurer(
        gt_members=gt_members,
        prediction_members=prediction_members,
        face_areas=face_areas,
    )
    match_summary, diagnostics = group_correspondence_metrics(
        gt_ids=gt_ids,
        prediction_ids=prediction_ids,
        gt_areas=gt_areas,
        prediction_areas=prediction_areas,
        intersection_areas=intersection_areas,
        intersection_cells=intersection_cells,
        measure_group=measure_group,
        policy=selected_policy,
        prediction_scores=prediction_scores,
    )

    identity = {
        "schema_version": EVALUATION_SCHEMA,
        "mapped_gt_summary_sha256": sha256_file(mapped_gt_summary),
        "mapped_gt_surface_cells_sha256": expected_gt_hash,
        "prediction_review_sha256": sha256_file(prediction_review),
        "prediction_surface_cells_sha256": expected_prediction_hash,
        "mesh_sha256": mesh.mesh_sha256,
        "policy": asdict(selected_policy),
    }
    evaluation_id = canonical_json_sha256(identity)
    diagnostics_document = {
        **diagnostics,
        "schema_version": DIAGNOSTICS_SCHEMA,
        "matching_schema_version": GROUP_MATCHING_SCHEMA,
        "evaluation_id": evaluation_id,
    }
    diagnostics_path = output_root / "group_correspondence_diagnostics.json"
    atomic_write_json(diagnostics_path, diagnostics_document)

    surface_metrics = baseline.get("surface_area_metrics")
    result = {
        "schema_version": EVALUATION_SCHEMA,
        "evaluation_id": evaluation_id,
        "identity": identity,
        "group_correspondence": match_summary,
        "surface_area_metrics": surface_metrics,
        "input_diagnostics": {
            "pairwise_overlap_source": pairwise_overlap_source,
            "duplicate_prediction_surface_cell_occurrences": (
                duplicate_prediction_occurrences
            ),
            "mapped_ground_truth_surface_cell_count": int(len(gt_cells)),
            "mapped_prediction_surface_cell_occurrence_count": int(
                len(prediction_cells)
            ),
        },
        "diagnostics": {
            # Keep the artifact portable and avoid encoding-sensitive absolute
            # workspace paths. Resolve this filename beside metrics_summary.json.
            "file": diagnostics_path.name,
            "sha256": sha256_file(diagnostics_path),
        },
        "interpretation": {
            "N_GT": "number of canonical mapped physical GT regions",
            "n_pred": "number of mapped fused prediction proposals in the evaluated input",
            "P": "valid prediction proposals divided by n_pred",
            "R": "recovered canonical GT regions divided by N_GT",
            "Dice": (
                "harmonic mean of correspondence P and R; this is not the "
                "conventional surface-area Dice"
            ),
            "surface_area_metrics": (
                "conventional union-area delineation metrics over the same mapped inputs"
            ),
            "isolation": (
                "read-only side evaluation; no prediction-review or GT-review state is modified"
            ),
        },
    }
    output_path = output_root / "metrics_summary.json"
    atomic_write_json(output_path, result)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annotation-reprojection-group-evaluation",
        description=(
            "Evaluate granularity-tolerant, loophole-resistant groups from mapped "
            "prediction and GT surface cells without modifying either reviewer"
        ),
    )
    parser.add_argument("--mapped-gt-summary", type=Path, required=True)
    parser.add_argument("--prediction-review", type=Path, required=True)
    parser.add_argument("--mesh-cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pairwise-iou-threshold", type=float, default=0.50)
    parser.add_argument("--pairwise-containment-threshold", type=float, default=0.90)
    parser.add_argument("--group-iou-threshold", type=float, default=0.50)
    parser.add_argument("--group-containment-threshold", type=float, default=0.90)
    parser.add_argument("--group-area-ratio-threshold", type=float, default=0.50)
    parser.add_argument("--minimum-gt-coverage", type=float, default=0.50)
    parser.add_argument("--minimum-prediction-purity", type=float, default=0.50)
    parser.add_argument("--minimum-shared-cells", type=int, default=3)
    parser.add_argument("--minimum-intersection-area-m2", type=float, default=0.0)
    parser.add_argument("--minimum-prediction-unique-fraction", type=float, default=0.01)
    parser.add_argument(
        "--duplicate-prediction-containment-threshold", type=float, default=0.90
    )
    parser.add_argument(
        "--duplicate-prediction-area-ratio-threshold", type=float, default=0.80
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = evaluate_group_correspondence(
        mapped_gt_summary=args.mapped_gt_summary,
        prediction_review=args.prediction_review,
        mesh_cache_root=args.mesh_cache_root,
        output_root=args.output_root,
        policy=GroupCorrespondencePolicy(
            pairwise_iou_threshold=args.pairwise_iou_threshold,
            pairwise_containment_threshold=args.pairwise_containment_threshold,
            group_iou_threshold=args.group_iou_threshold,
            group_containment_threshold=args.group_containment_threshold,
            group_area_ratio_threshold=args.group_area_ratio_threshold,
            minimum_gt_coverage=args.minimum_gt_coverage,
            minimum_prediction_purity=args.minimum_prediction_purity,
            minimum_shared_cells=args.minimum_shared_cells,
            minimum_intersection_area_m2=args.minimum_intersection_area_m2,
            minimum_prediction_unique_fraction=(
                args.minimum_prediction_unique_fraction
            ),
            duplicate_prediction_containment_threshold=(
                args.duplicate_prediction_containment_threshold
            ),
            duplicate_prediction_area_ratio_threshold=(
                args.duplicate_prediction_area_ratio_threshold
            ),
        ),
    )
    summary = _read_json(output)
    print(
        json.dumps(
            {
                "metrics_summary": str(output),
                "group_correspondence": summary["group_correspondence"],
                "surface_area_metrics": summary["surface_area_metrics"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
