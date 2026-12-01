from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np


GROUP_MATCHING_SCHEMA = "annotation_reprojection_group_correspondence_v1"


@dataclass(frozen=True)
class GroupCorrespondencePolicy:
    """Conservative many-to-many correspondence policy.

    Pairwise containment is deliberately allowed without a pairwise area-ratio
    gate.  Otherwise a valid small fragment can never seed a split match to a
    much larger annotation.  Area compatibility is enforced after the full
    prediction and GT unions have been formed.
    """

    pairwise_iou_threshold: float = 0.50
    pairwise_containment_threshold: float = 0.90
    group_iou_threshold: float = 0.50
    group_containment_threshold: float = 0.90
    group_area_ratio_threshold: float = 0.50
    minimum_gt_coverage: float = 0.50
    minimum_prediction_purity: float = 0.50
    minimum_shared_cells: int = 3
    minimum_intersection_area_m2: float = 0.0
    minimum_prediction_unique_fraction: float = 0.01
    duplicate_prediction_containment_threshold: float = 0.90
    duplicate_prediction_area_ratio_threshold: float = 0.80

    def __post_init__(self) -> None:
        probability_fields = (
            "pairwise_iou_threshold",
            "pairwise_containment_threshold",
            "group_iou_threshold",
            "group_containment_threshold",
            "group_area_ratio_threshold",
            "minimum_gt_coverage",
            "minimum_prediction_purity",
            "minimum_prediction_unique_fraction",
            "duplicate_prediction_containment_threshold",
            "duplicate_prediction_area_ratio_threshold",
        )
        for field in probability_fields:
            value = float(getattr(self, field))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field} must be in [0, 1]")
        if self.minimum_shared_cells < 1:
            raise ValueError("minimum_shared_cells must be positive")
        if self.minimum_intersection_area_m2 < 0.0:
            raise ValueError("minimum_intersection_area_m2 cannot be negative")


@dataclass(frozen=True)
class GroupSurfaceMeasure:
    ground_truth_area_m2: float
    prediction_area_m2: float
    intersection_area_m2: float
    union_area_m2: float
    iou: float
    containment: float
    area_ratio: float
    ground_truth_coverage: float
    prediction_purity: float
    ground_truth_cell_count: int = 0
    prediction_cell_count: int = 0
    intersection_cell_count: int = 0

    @classmethod
    def from_areas(
        cls,
        *,
        ground_truth_area_m2: float,
        prediction_area_m2: float,
        intersection_area_m2: float,
        ground_truth_cell_count: int = 0,
        prediction_cell_count: int = 0,
        intersection_cell_count: int = 0,
    ) -> GroupSurfaceMeasure:
        gt_area = max(0.0, float(ground_truth_area_m2))
        prediction_area = max(0.0, float(prediction_area_m2))
        intersection = min(
            max(0.0, float(intersection_area_m2)), gt_area, prediction_area
        )
        union = max(0.0, gt_area + prediction_area - intersection)
        smaller = min(gt_area, prediction_area)
        larger = max(gt_area, prediction_area)
        return cls(
            ground_truth_area_m2=gt_area,
            prediction_area_m2=prediction_area,
            intersection_area_m2=intersection,
            union_area_m2=union,
            iou=intersection / union if union > 0.0 else 0.0,
            containment=intersection / smaller if smaller > 0.0 else 0.0,
            area_ratio=smaller / larger if larger > 0.0 else 0.0,
            ground_truth_coverage=intersection / gt_area if gt_area > 0.0 else 0.0,
            prediction_purity=(
                intersection / prediction_area if prediction_area > 0.0 else 0.0
            ),
            ground_truth_cell_count=int(ground_truth_cell_count),
            prediction_cell_count=int(prediction_cell_count),
            intersection_cell_count=int(intersection_cell_count),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


GroupMeasure = Callable[[tuple[int, ...], tuple[int, ...]], GroupSurfaceMeasure]


@dataclass(frozen=True)
class _Edge:
    index: int
    gt_index: int
    prediction_index: int
    metrics: dict[str, Any]


def _harmonic_mean(first: float | None, second: float | None) -> float | None:
    if first is None or second is None:
        return None
    denominator = first + second
    return 0.0 if denominator <= 0.0 else float(2.0 * first * second / denominator)


def _validate_inputs(
    *,
    gt_ids: Sequence[str],
    prediction_ids: Sequence[str],
    gt_areas: np.ndarray,
    prediction_areas: np.ndarray,
    intersection_areas: np.ndarray,
    intersection_cells: np.ndarray,
    prediction_scores: Sequence[float | None] | None,
) -> None:
    if len(set(gt_ids)) != len(gt_ids):
        raise ValueError("ground-truth identifiers must be unique")
    if len(set(prediction_ids)) != len(prediction_ids):
        raise ValueError("prediction identifiers must be unique")
    if np.asarray(gt_areas).shape != (len(gt_ids),):
        raise ValueError("ground-truth area shape differs from identifiers")
    if np.asarray(prediction_areas).shape != (len(prediction_ids),):
        raise ValueError("prediction area shape differs from identifiers")
    expected = (len(gt_ids), len(prediction_ids))
    if np.asarray(intersection_areas).shape != expected:
        raise ValueError("intersection-area shape differs from identifiers")
    if np.asarray(intersection_cells).shape != expected:
        raise ValueError("intersection-cell shape differs from identifiers")
    if prediction_scores is not None and len(prediction_scores) != len(prediction_ids):
        raise ValueError("prediction score count differs from identifiers")
    if np.any(np.asarray(gt_areas) < 0.0) or np.any(np.asarray(prediction_areas) < 0.0):
        raise ValueError("surface areas cannot be negative")
    if np.any(np.asarray(intersection_areas) < 0.0):
        raise ValueError("intersection areas cannot be negative")


def _pairwise_edges(
    *,
    gt_ids: Sequence[str],
    prediction_ids: Sequence[str],
    gt_areas: np.ndarray,
    prediction_areas: np.ndarray,
    intersection_areas: np.ndarray,
    intersection_cells: np.ndarray,
    policy: GroupCorrespondencePolicy,
) -> list[_Edge]:
    union = gt_areas[:, None] + prediction_areas[None, :] - intersection_areas
    smaller = np.minimum(gt_areas[:, None], prediction_areas[None, :])
    larger = np.maximum(gt_areas[:, None], prediction_areas[None, :])
    iou = np.divide(
        intersection_areas,
        union,
        out=np.zeros_like(intersection_areas, dtype=np.float64),
        where=union > 0.0,
    )
    containment = np.divide(
        intersection_areas,
        smaller,
        out=np.zeros_like(intersection_areas, dtype=np.float64),
        where=smaller > 0.0,
    )
    area_ratio = np.divide(
        smaller,
        larger,
        out=np.zeros_like(intersection_areas, dtype=np.float64),
        where=larger > 0.0,
    )
    gt_coverage = np.divide(
        intersection_areas,
        gt_areas[:, None],
        out=np.zeros_like(intersection_areas, dtype=np.float64),
        where=gt_areas[:, None] > 0.0,
    )
    prediction_purity = np.divide(
        intersection_areas,
        prediction_areas[None, :],
        out=np.zeros_like(intersection_areas, dtype=np.float64),
        where=prediction_areas[None, :] > 0.0,
    )
    seed = (
        (intersection_cells >= policy.minimum_shared_cells)
        & (intersection_areas >= policy.minimum_intersection_area_m2)
        & (
            (iou >= policy.pairwise_iou_threshold)
            | (containment >= policy.pairwise_containment_threshold)
        )
    )
    result: list[_Edge] = []
    for edge_index, (gt_index, prediction_index) in enumerate(
        zip(*np.nonzero(seed), strict=True)
    ):
        via_iou = bool(iou[gt_index, prediction_index] >= policy.pairwise_iou_threshold)
        via_containment = bool(
            containment[gt_index, prediction_index]
            >= policy.pairwise_containment_threshold
        )
        result.append(
            _Edge(
                index=edge_index,
                gt_index=int(gt_index),
                prediction_index=int(prediction_index),
                metrics={
                    "ground_truth_id": gt_ids[int(gt_index)],
                    "prediction_id": prediction_ids[int(prediction_index)],
                    "intersection_area_m2": float(
                        intersection_areas[gt_index, prediction_index]
                    ),
                    "shared_cell_count": int(
                        intersection_cells[gt_index, prediction_index]
                    ),
                    "iou": float(iou[gt_index, prediction_index]),
                    "containment": float(containment[gt_index, prediction_index]),
                    "area_ratio": float(area_ratio[gt_index, prediction_index]),
                    "ground_truth_coverage": float(
                        gt_coverage[gt_index, prediction_index]
                    ),
                    "prediction_purity": float(
                        prediction_purity[gt_index, prediction_index]
                    ),
                    "seed_reason": (
                        "iou_and_containment"
                        if via_iou and via_containment
                        else "iou"
                        if via_iou
                        else "containment"
                    ),
                },
            )
        )
    return result


def _components(edges: Iterable[_Edge]) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[_Edge, ...]]]:
    edge_list = tuple(edges)
    gt_to_edges: dict[int, list[_Edge]] = defaultdict(list)
    prediction_to_edges: dict[int, list[_Edge]] = defaultdict(list)
    for edge in edge_list:
        gt_to_edges[edge.gt_index].append(edge)
        prediction_to_edges[edge.prediction_index].append(edge)
    unseen_gt = set(gt_to_edges)
    result: list[tuple[tuple[int, ...], tuple[int, ...], tuple[_Edge, ...]]] = []
    while unseen_gt:
        first_gt = min(unseen_gt)
        queue: deque[tuple[str, int]] = deque([("gt", first_gt)])
        component_gt: set[int] = set()
        component_predictions: set[int] = set()
        component_edge_indexes: set[int] = set()
        while queue:
            kind, index = queue.popleft()
            if kind == "gt":
                if index in component_gt:
                    continue
                component_gt.add(index)
                unseen_gt.discard(index)
                linked = gt_to_edges.get(index, ())
                for edge in linked:
                    component_edge_indexes.add(edge.index)
                    queue.append(("prediction", edge.prediction_index))
            else:
                if index in component_predictions:
                    continue
                component_predictions.add(index)
                linked = prediction_to_edges.get(index, ())
                for edge in linked:
                    component_edge_indexes.add(edge.index)
                    queue.append(("gt", edge.gt_index))
        component_edges = tuple(
            edge for edge in edge_list if edge.index in component_edge_indexes
        )
        result.append(
            (
                tuple(sorted(component_gt)),
                tuple(sorted(component_predictions)),
                component_edges,
            )
        )
    return sorted(result, key=lambda item: (item[0], item[1]))


def _induced_edges(
    edges: Iterable[_Edge], gt_indexes: set[int], prediction_indexes: set[int]
) -> tuple[_Edge, ...]:
    return tuple(
        edge
        for edge in edges
        if edge.gt_index in gt_indexes and edge.prediction_index in prediction_indexes
    )


def _group_passes(
    measure: GroupSurfaceMeasure, policy: GroupCorrespondencePolicy
) -> tuple[bool, str]:
    if measure.iou >= policy.group_iou_threshold:
        return True, "group_iou"
    if (
        measure.containment >= policy.group_containment_threshold
        and measure.area_ratio >= policy.group_area_ratio_threshold
    ):
        return True, "group_containment_and_area_ratio"
    return False, "group_criterion_failed"


def _group_kind(gt_count: int, prediction_count: int) -> str:
    if gt_count == 1 and prediction_count == 1:
        return "one_to_one"
    if gt_count == 1 and prediction_count > 1:
        return "split"
    if gt_count > 1 and prediction_count == 1:
        return "merge"
    return "complex"


def _weakness(edge: _Edge, policy: GroupCorrespondencePolicy) -> tuple[float, float, float, str, str]:
    metrics = edge.metrics
    normalized_iou = (
        float(metrics["iou"]) / policy.pairwise_iou_threshold
        if policy.pairwise_iou_threshold > 0.0
        else float("inf")
    )
    normalized_containment = (
        float(metrics["containment"]) / policy.pairwise_containment_threshold
        if policy.pairwise_containment_threshold > 0.0
        else float("inf")
    )
    return (
        max(normalized_iou, normalized_containment),
        float(metrics["area_ratio"]),
        float(metrics["intersection_area_m2"]),
        str(metrics["ground_truth_id"]),
        str(metrics["prediction_id"]),
    )


def _record_group(
    *,
    group_id: str,
    status: str,
    reason: str,
    gt_indexes: tuple[int, ...],
    prediction_indexes: tuple[int, ...],
    edges: tuple[_Edge, ...],
    gt_ids: Sequence[str],
    prediction_ids: Sequence[str],
    measure: GroupSurfaceMeasure,
) -> dict[str, Any]:
    return {
        "group_id": group_id,
        "status": status,
        "reason": reason,
        "correspondence_type": _group_kind(len(gt_indexes), len(prediction_indexes)),
        "ground_truth_ids": [gt_ids[index] for index in gt_indexes],
        "prediction_ids": [prediction_ids[index] for index in prediction_indexes],
        "ground_truth_count": len(gt_indexes),
        "prediction_count": len(prediction_indexes),
        "edge_count": len(edges),
        "edge_ids": [edge.index for edge in edges],
        "surface": measure.as_dict(),
    }


def group_correspondence_metrics(
    *,
    gt_ids: Sequence[str],
    prediction_ids: Sequence[str],
    gt_areas: np.ndarray,
    prediction_areas: np.ndarray,
    intersection_areas: np.ndarray,
    intersection_cells: np.ndarray,
    measure_group: GroupMeasure,
    policy: GroupCorrespondencePolicy | None = None,
    prediction_scores: Sequence[float | None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve auditable, disjoint many-to-many surface correspondences.

    The metric has two true-positive counts by design: recovered GT regions and
    valid prediction proposals.  Precision and recall therefore retain their
    natural denominators under splits and merges; ``Dice`` is their harmonic
    mean and is explicitly a correspondence score, not the conventional area
    Dice (which must be reported separately).
    """

    selected_policy = policy or GroupCorrespondencePolicy()
    gt_ids = tuple(map(str, gt_ids))
    prediction_ids = tuple(map(str, prediction_ids))
    gt_areas = np.asarray(gt_areas, dtype=np.float64)
    prediction_areas = np.asarray(prediction_areas, dtype=np.float64)
    intersection_areas = np.asarray(intersection_areas, dtype=np.float64)
    intersection_cells = np.asarray(intersection_cells, dtype=np.uint64)
    scores = (
        tuple(prediction_scores)
        if prediction_scores is not None
        else (None,) * len(prediction_ids)
    )
    _validate_inputs(
        gt_ids=gt_ids,
        prediction_ids=prediction_ids,
        gt_areas=gt_areas,
        prediction_areas=prediction_areas,
        intersection_areas=intersection_areas,
        intersection_cells=intersection_cells,
        prediction_scores=scores,
    )

    edges = _pairwise_edges(
        gt_ids=gt_ids,
        prediction_ids=prediction_ids,
        gt_areas=gt_areas,
        prediction_areas=prediction_areas,
        intersection_areas=intersection_areas,
        intersection_cells=intersection_cells,
        policy=selected_policy,
    )
    initial_components = _components(edges)
    pending: deque[tuple[tuple[int, ...], tuple[int, ...], tuple[_Edge, ...]]] = deque(
        initial_components
    )
    accepted_groups: list[dict[str, Any]] = []
    rejected_candidates: list[dict[str, Any]] = []
    member_rejections: list[dict[str, Any]] = []
    cut_edges: list[dict[str, Any]] = []
    accepted_gt: set[int] = set()
    accepted_predictions: set[int] = set()
    candidate_serial = 0

    while pending:
        gt_indexes, prediction_indexes, component_edges = pending.popleft()
        gt_set = set(gt_indexes)
        prediction_set = set(prediction_indexes)
        component_edges = _induced_edges(component_edges, gt_set, prediction_set)
        if not component_edges:
            continue

        # A member must be substantially supported by the opposite-side union.
        # This removes a whole-bridge prediction without sacrificing valid
        # local groups connected to it.
        rejected_gt: list[tuple[int, float]] = []
        for gt_index in gt_indexes:
            member = measure_group((gt_index,), prediction_indexes)
            if member.ground_truth_coverage < selected_policy.minimum_gt_coverage:
                rejected_gt.append((gt_index, member.ground_truth_coverage))
        rejected_predictions: list[tuple[int, float]] = []
        for prediction_index in prediction_indexes:
            member = measure_group(gt_indexes, (prediction_index,))
            if member.prediction_purity < selected_policy.minimum_prediction_purity:
                rejected_predictions.append((prediction_index, member.prediction_purity))
        if rejected_gt or rejected_predictions:
            for gt_index, coverage in rejected_gt:
                gt_set.remove(gt_index)
                member_rejections.append(
                    {
                        "member_type": "ground_truth",
                        "member_id": gt_ids[gt_index],
                        "reason": "insufficient_coverage_by_prediction_union",
                        "value": float(coverage),
                        "threshold": selected_policy.minimum_gt_coverage,
                    }
                )
            for prediction_index, purity in rejected_predictions:
                prediction_set.remove(prediction_index)
                member_rejections.append(
                    {
                        "member_type": "prediction",
                        "member_id": prediction_ids[prediction_index],
                        "reason": "insufficient_purity_against_ground_truth_union",
                        "value": float(purity),
                        "threshold": selected_policy.minimum_prediction_purity,
                    }
                )
            for part in _components(
                _induced_edges(component_edges, gt_set, prediction_set)
            ):
                pending.append(part)
            continue

        # Exact/near-duplicate proposals do not all earn precision credit.
        # Containment alone is insufficient: a correct local proposal may be
        # contained in a much larger bridge proposal.  Require comparable area
        # as well, then remove one redundant proposal at a time.
        if len(prediction_indexes) > 1:
            duplicate_pairs: list[dict[str, Any]] = []
            for position, first in enumerate(prediction_indexes):
                for second in prediction_indexes[position + 1 :]:
                    first_area = float(prediction_areas[first])
                    second_area = float(prediction_areas[second])
                    pair_area = measure_group((), (first, second)).prediction_area_m2
                    overlap = max(0.0, first_area + second_area - pair_area)
                    smaller = min(first_area, second_area)
                    larger = max(first_area, second_area)
                    containment = overlap / smaller if smaller > 0.0 else 0.0
                    area_ratio = smaller / larger if larger > 0.0 else 0.0
                    first_unique = (
                        max(0.0, first_area - overlap) / first_area
                        if first_area > 0.0
                        else 0.0
                    )
                    second_unique = (
                        max(0.0, second_area - overlap) / second_area
                        if second_area > 0.0
                        else 0.0
                    )
                    if (
                        containment
                        >= selected_policy.duplicate_prediction_containment_threshold
                        and area_ratio
                        >= selected_policy.duplicate_prediction_area_ratio_threshold
                        and min(first_unique, second_unique)
                        < selected_policy.minimum_prediction_unique_fraction
                    ):
                        duplicate_pairs.append(
                            {
                                "first": first,
                                "second": second,
                                "containment": containment,
                                "area_ratio": area_ratio,
                                "first_unique_fraction": first_unique,
                                "second_unique_fraction": second_unique,
                            }
                        )
            if duplicate_pairs:
                pair = min(
                    duplicate_pairs,
                    key=lambda item: (
                        min(
                            item["first_unique_fraction"],
                            item["second_unique_fraction"],
                        ),
                        prediction_ids[item["first"]],
                        prediction_ids[item["second"]],
                    ),
                )

                def rank(prediction_index: int) -> tuple[float, float, float, str]:
                    raw_score = scores[prediction_index]
                    score = float(raw_score) if raw_score is not None else float("-inf")
                    purity = measure_group(
                        gt_indexes, (prediction_index,)
                    ).prediction_purity
                    return (
                        score,
                        purity,
                        float(prediction_areas[prediction_index]),
                        prediction_ids[prediction_index],
                    )

                first, second = int(pair["first"]), int(pair["second"])
                prediction_index = first if rank(first) < rank(second) else second
                fraction = (
                    pair["first_unique_fraction"]
                    if prediction_index == first
                    else pair["second_unique_fraction"]
                )
                prediction_set.remove(prediction_index)
                member_rejections.append(
                    {
                        "member_type": "prediction",
                        "member_id": prediction_ids[prediction_index],
                        "reason": "redundant_prediction_without_unique_surface_support",
                        "value": float(fraction),
                        "threshold": selected_policy.minimum_prediction_unique_fraction,
                        "duplicate_containment": float(pair["containment"]),
                        "duplicate_area_ratio": float(pair["area_ratio"]),
                    }
                )
                for part in _components(
                    _induced_edges(component_edges, gt_set, prediction_set)
                ):
                    pending.append(part)
                continue

        measure = measure_group(gt_indexes, prediction_indexes)
        passed, reason = _group_passes(measure, selected_policy)
        candidate_serial += 1
        candidate_id = f"CANDIDATE-{candidate_serial:04d}"
        if passed:
            if accepted_gt.intersection(gt_indexes) or accepted_predictions.intersection(
                prediction_indexes
            ):
                raise RuntimeError("resolved correspondence groups are not disjoint")
            accepted_gt.update(gt_indexes)
            accepted_predictions.update(prediction_indexes)
            accepted_groups.append(
                _record_group(
                    group_id=f"GROUP-{len(accepted_groups) + 1:04d}",
                    status="accepted",
                    reason=reason,
                    gt_indexes=gt_indexes,
                    prediction_indexes=prediction_indexes,
                    edges=component_edges,
                    gt_ids=gt_ids,
                    prediction_ids=prediction_ids,
                    measure=measure,
                )
            )
            continue

        rejected_candidates.append(
            _record_group(
                group_id=candidate_id,
                status="rejected",
                reason=reason,
                gt_indexes=gt_indexes,
                prediction_indexes=prediction_indexes,
                edges=component_edges,
                gt_ids=gt_ids,
                prediction_ids=prediction_ids,
                measure=measure,
            )
        )
        weakest = min(component_edges, key=lambda edge: _weakness(edge, selected_policy))
        remaining_edges = tuple(edge for edge in component_edges if edge.index != weakest.index)
        cut_edges.append(
            {
                **weakest.metrics,
                "reason": "weakest_seed_cut_after_group_validation_failed",
                "candidate_id": candidate_id,
            }
        )
        for part in _components(remaining_edges):
            pending.append(part)

    recovered_gt_count = len(accepted_gt)
    valid_prediction_count = len(accepted_predictions)
    total_gt = len(gt_ids)
    total_predictions = len(prediction_ids)
    precision = (
        float(valid_prediction_count / total_predictions)
        if total_predictions > 0
        else None
    )
    recall = float(recovered_gt_count / total_gt) if total_gt > 0 else None
    dice = _harmonic_mean(precision, recall)
    type_counts = Counter(group["correspondence_type"] for group in accepted_groups)
    summary = {
        "schema_version": GROUP_MATCHING_SCHEMA,
        "matching_strategy": "validated_disjoint_bipartite_surface_groups",
        "policy": asdict(selected_policy),
        "counts": {
            "N_GT": total_gt,
            "n_pred": total_predictions,
            "recovered_GT": recovered_gt_count,
            "valid_predictions": valid_prediction_count,
            "missed_GT": total_gt - recovered_gt_count,
            "invalid_predictions": total_predictions - valid_prediction_count,
            "accepted_group_count": len(accepted_groups),
            "candidate_edge_count": len(edges),
            "initial_component_count": len(initial_components),
        },
        "metrics": {
            "P": precision,
            "R": recall,
            "Dice": dice,
            "precision_candidate": precision,
            "recall_damage": recall,
            "correspondence_f1_dice": dice,
        },
        "accepted_group_type_counts": {
            key: int(type_counts.get(key, 0))
            for key in ("one_to_one", "split", "merge", "complex")
        },
    }
    diagnostics = {
        "schema_version": GROUP_MATCHING_SCHEMA,
        "candidate_edges": [edge.metrics for edge in edges],
        "accepted_groups": accepted_groups,
        "rejected_candidates": rejected_candidates,
        "member_rejections": member_rejections,
        "cut_edges": cut_edges,
        "recovered_ground_truth_ids": [gt_ids[index] for index in sorted(accepted_gt)],
        "valid_prediction_ids": [
            prediction_ids[index] for index in sorted(accepted_predictions)
        ],
        "missed_ground_truth_ids": [
            gt_ids[index] for index in range(total_gt) if index not in accepted_gt
        ],
        "invalid_prediction_ids": [
            prediction_ids[index]
            for index in range(total_predictions)
            if index not in accepted_predictions
        ],
    }
    return summary, diagnostics
