from __future__ import annotations

from typing import Any, Protocol

from .models import CandidateDecision

# Sampling and execution defaults.
POLICY_PARAM_EVALUATE_CANDIDATE_NUMERICAL_CONTROL = 1e-09
POLICY_PARAM_EVALUATE_CANDIDATE_SCORE = 0.1


# Module parameters. Explicit configuration overrides take precedence.
POLICY_DEFAULT_SOURCE_RELATIVE_LONG_AXIS = 0.0
POLICY_DEFAULT_SOURCE_RELATIVE_SHORT_AXIS = 0.0
POLICY_EFFECTIVE_GEOMETRY_METRICS_RELATIVE_LONG_THRESHOLD = 1e-09
POLICY_EFFECTIVE_GEOMETRY_METRICS_RELATIVE_SHORT_THRESHOLD = 1e-09
POLICY_DEFAULT_VISIBLE_PIXELS = 0.0
POLICY_EVALUATE_CANDIDATE_FLOAT_GEOMETRY_GET_TRANSVERSE_WIDTH_P20_PX_0_0_THRESHOLD = 6.0
POLICY_DEFAULT_GRADIENT_RETENTION = 0.0
POLICY_DEFAULT_CLIPPED_FRACTION = 0.0
POLICY_DEFAULT_PROJECTED_EXTENT_PX = 0.0
POLICY_DEFAULT_TRANSVERSE_WIDTH_P20_PX = 0.0
POLICY_DEFAULT_GSD_M_PER_PX = 0.0
POLICY_EVALUATE_CANDIDATE_SHORT_AXIS_LONG_AXIS_THRESHOLD = 0.25
POLICY_DEFAULT_AMBIGUOUS_COMPONENT_VETOES_CAMERA = True
POLICY_DEFAULT_BORDER_CLEARANCE_PX = 0.0
POLICY_DEFAULT_MINIMUM_ASPECT_RATIO = 4.0
POLICY_DEFAULT_SOURCE_RELATIVE_TRANSVERSE_WIDTH = 0.0
POLICY_DEFAULT_MINIMUM_PASSED_CHECKS = 2
POLICY_DEFAULT_VISIBLE_FRACTION = 0.0
POLICY_DEFAULT_SOURCE_RELATIVE_PROJECTED_AREA = 0.0



class BorderlineVerifier(Protocol):
    verifier_id: str

    def verify(self, context: dict[str, Any]) -> bool | None: ...


class UnavailableBorderlineVerifier:
    verifier_id = "unavailable_fail_closed"

    def verify(self, context: dict[str, Any]) -> bool | None:
        return None


class PrecomputedBorderlineVerifier:
    verifier_id = "precomputed_borderline_v1"

    def __init__(self, result: bool | None):
        self.result = result

    def verify(self, context: dict[str, Any]) -> bool | None:
        return self.result


def _below(metrics: dict[str, float], name: str, threshold: float, reasons: list[str], code: str) -> None:
    if float(metrics.get(name, 0.0)) < float(threshold):
        reasons.append(code)


def _above(metrics: dict[str, float], name: str, threshold: float, reasons: list[str], code: str) -> None:
    if float(metrics.get(name, 1.0)) > float(threshold):
        reasons.append(code)


def effective_geometry_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """Derive policy metrics from a completed candidate checkpoint.

    Older fast checkpoints estimated clipping from the complete region's 3D
    bounding box.  That estimate is not meaningful for disconnected or
    multi-surface paint.  A rendered component whose own raster has positive
    border clearance cannot be clipped, irrespective of the parent bounds.
    """
    effective = dict(metrics)
    relative_long = float(effective.get("source_relative_long_axis", POLICY_DEFAULT_SOURCE_RELATIVE_LONG_AXIS))
    relative_short = float(effective.get("source_relative_short_axis", POLICY_DEFAULT_SOURCE_RELATIVE_SHORT_AXIS))
    if relative_long > POLICY_EFFECTIVE_GEOMETRY_METRICS_RELATIVE_LONG_THRESHOLD and relative_short > POLICY_EFFECTIVE_GEOMETRY_METRICS_RELATIVE_SHORT_THRESHOLD:
        effective["projection_directional_anisotropy"] = max(
            relative_long / relative_short,
            relative_short / relative_long,
        )
    else:
        effective["projection_directional_anisotropy"] = 1.0

    has_component_bounds = all(
        name in effective
        for name in ("bbox_min_x", "bbox_min_y", "bbox_max_x", "bbox_max_y")
    )
    if has_component_bounds and float(effective.get("border_clearance_px", POLICY_DEFAULT_BORDER_CLEARANCE_PX)) > 0.0:
        checkpoint_value = float(effective.get("clipped_fraction", POLICY_DEFAULT_CLIPPED_FRACTION))
        effective["checkpoint_clipped_fraction"] = checkpoint_value
        effective["clipped_fraction"] = 0.0
        effective["clipping_component_interior_override"] = 1.0
    else:
        effective["clipping_component_interior_override"] = 0.0
    return effective


def evaluate_candidate(
    geometry: dict[str, float],
    appearance: dict[str, float],
    policy: dict[str, Any],
    *,
    borderline_verifier: BorderlineVerifier | None = None,
    verifier_context: dict[str, Any] | None = None,
) -> CandidateDecision:
    geometry = effective_geometry_metrics(geometry)
    meaningful = policy["meaningful_resolution"]
    if geometry.get("visible_pixels", POLICY_DEFAULT_VISIBLE_PIXELS) <= 0:
        return CandidateDecision("not_visible", ("no_visible_pixels",), geometry, appearance, 0.0)
    if (
        geometry.get("visible_pixels", POLICY_DEFAULT_VISIBLE_PIXELS) < float(meaningful["minimum_pixels"])
        or geometry.get("projected_extent_px", POLICY_DEFAULT_PROJECTED_EXTENT_PX) < float(meaningful["minimum_extent_px"])
    ):
        return CandidateDecision("subresolution", ("below_meaningful_resolution",), geometry, appearance, 0.0)

    geometry_policy = policy["geometry"]
    geometry_reasons: list[str] = []
    _below(geometry, "visible_pixels", geometry_policy["minimum_visible_pixels"], geometry_reasons, "visible_pixels_below_minimum")
    _below(geometry, "projected_extent_px", geometry_policy["minimum_extent_px"], geometry_reasons, "extent_below_minimum")
    _below(geometry, "transverse_width_p20_px", geometry_policy["minimum_transverse_width_px"], geometry_reasons, "slender_width_below_minimum")
    _below(geometry, "source_relative_transverse_width", geometry_policy["minimum_source_relative_width"], geometry_reasons, "slender_width_lost_relative_to_source")
    _below(geometry, "visible_fraction", geometry_policy["minimum_visible_fraction"], geometry_reasons, "visibility_below_minimum")
    _below(geometry, "incidence_p10", geometry_policy["minimum_incidence_p10"], geometry_reasons, "oblique_local_surface")
    _below(geometry, "border_clearance_px", geometry_policy["minimum_border_clearance_px"], geometry_reasons, "border_risk")
    _above(geometry, "clipped_fraction", geometry_policy["maximum_clipped_fraction"], geometry_reasons, "projected_clipping")
    if "maximum_projection_directional_anisotropy" in geometry_policy:
        _above(
            geometry,
            "projection_directional_anisotropy",
            geometry_policy["maximum_projection_directional_anisotropy"],
            geometry_reasons,
            "pathological_projection_stretch",
        )

    long_axis = float(geometry.get("projected_long_axis_px", geometry.get("projected_extent_px", POLICY_DEFAULT_PROJECTED_EXTENT_PX)))
    short_axis = float(geometry.get("projected_short_axis_px", geometry.get("transverse_width_p20_px", POLICY_DEFAULT_TRANSVERSE_WIDTH_P20_PX)))
    slender_policy = geometry_policy.get("slender_resolution")
    if slender_policy and long_axis / max(short_axis, POLICY_PARAM_EVALUATE_CANDIDATE_NUMERICAL_CONTROL) >= float(
        slender_policy.get("minimum_aspect_ratio", POLICY_DEFAULT_MINIMUM_ASPECT_RATIO)
    ):
        passed = 0
        passed += float(geometry.get("transverse_width_p20_px", POLICY_DEFAULT_TRANSVERSE_WIDTH_P20_PX)) >= float(
            slender_policy["minimum_transverse_width_px"]
        )
        passed += float(geometry.get("source_relative_transverse_width", POLICY_DEFAULT_SOURCE_RELATIVE_TRANSVERSE_WIDTH)) >= float(
            slender_policy["minimum_source_relative_width"]
        )
        gsd = float(geometry.get("gsd_m_per_px", POLICY_DEFAULT_GSD_M_PER_PX))
        passed += gsd > 0.0 and gsd <= float(slender_policy["maximum_gsd_m_per_px"])
        if passed < int(slender_policy.get("minimum_passed_checks", POLICY_DEFAULT_MINIMUM_PASSED_CHECKS)):
            geometry_reasons.append("insufficient_slender_detail_resolution")
    thin_policy = geometry_policy.get("thin_component_resolution")
    if thin_policy and (
        float(geometry.get("transverse_width_p20_px", POLICY_DEFAULT_TRANSVERSE_WIDTH_P20_PX))
        < float(thin_policy["maximum_thin_width_px"])
        and float(geometry.get("source_relative_transverse_width", POLICY_DEFAULT_SOURCE_RELATIVE_TRANSVERSE_WIDTH))
        < float(thin_policy["maximum_lost_source_width"])
        and float(geometry.get("source_relative_projected_area", POLICY_DEFAULT_SOURCE_RELATIVE_PROJECTED_AREA))
        < float(thin_policy["minimum_compensating_area_ratio"])
    ):
        geometry_reasons.append("thin_component_detail_lost")
    if geometry_reasons:
        return CandidateDecision("reject_geometry", tuple(geometry_reasons), geometry, appearance, 0.0)

    automatic_visibility = geometry_policy.get("minimum_automatic_visible_fraction")
    if automatic_visibility is not None and float(geometry.get("visible_fraction", POLICY_DEFAULT_VISIBLE_FRACTION)) < float(
        automatic_visibility
    ):
        return CandidateDecision(
            "ambiguous",
            ("partial_visibility_requires_secondary_processing",),
            geometry,
            appearance,
            0.0,
        )

    appearance_policy = policy["appearance"]
    hard_reasons: list[str] = []
    _above(appearance, "highlight_fraction", appearance_policy["maximum_highlight_fraction"], hard_reasons, "overexposure")
    _above(appearance, "dark_fraction", appearance_policy["maximum_dark_fraction"], hard_reasons, "underexposure")
    _below(appearance, "luminance_range", appearance_policy["minimum_luminance_range"], hard_reasons, "insufficient_luminance_detail")
    _below(appearance, "multiscale_sharpness", appearance_policy["minimum_multiscale_sharpness"], hard_reasons, "blur")
    _below(appearance, "annulus_contrast", appearance_policy["minimum_annulus_contrast"], hard_reasons, "damage_contrast_lost")
    is_slender = (
        float(geometry.get("transverse_width_p20_px", POLICY_DEFAULT_TRANSVERSE_WIDTH_P20_PX)) < POLICY_EVALUATE_CANDIDATE_FLOAT_GEOMETRY_GET_TRANSVERSE_WIDTH_P20_PX_0_0_THRESHOLD
        or (long_axis > 0 and short_axis / long_axis < POLICY_EVALUATE_CANDIDATE_SHORT_AXIS_LONG_AXIS_THRESHOLD)
    )
    if is_slender:
        _below(
            appearance,
            "profile_contrast_support",
            appearance_policy["minimum_profile_contrast_support"],
            hard_reasons,
            "slender_profile_not_retained",
        )
    retention = float(appearance.get("gradient_retention", POLICY_DEFAULT_GRADIENT_RETENTION))
    accepted_retention = float(appearance_policy["minimum_gradient_retention"])
    borderline_retention = float(appearance_policy["borderline_gradient_retention"])
    if retention < borderline_retention:
        hard_reasons.append("surface_gradient_not_retained")
    if hard_reasons:
        return CandidateDecision("ambiguous", tuple(hard_reasons), geometry, appearance, 0.0)
    if retention < accepted_retention:
        verifier = borderline_verifier or UnavailableBorderlineVerifier()
        result = verifier.verify(verifier_context or {})
        if result is not True:
            reason = "borderline_verifier_rejected" if result is False else "borderline_verifier_unavailable"
            return CandidateDecision("ambiguous", ("borderline_gradient_retention", reason), geometry, appearance, 0.0)

    score = (
        min(1.0, geometry["visible_fraction"])
        + min(1.0, geometry["transverse_width_p20_px"] / 8.0)
        + min(1.0, retention)
        + min(1.0, appearance["multiscale_sharpness"] / POLICY_PARAM_EVALUATE_CANDIDATE_SCORE)
    ) / 4.0
    return CandidateDecision("accepted", (), geometry, appearance, float(score))


def camera_is_eligible(decisions: list[CandidateDecision], policy: dict[str, Any]) -> bool:
    if not any(item.status == "accepted" for item in decisions):
        return False
    if not bool(policy["selection"].get("ambiguous_component_vetoes_camera", POLICY_DEFAULT_AMBIGUOUS_COMPONENT_VETOES_CAMERA)):
        return True
    veto = set(
        policy["selection"].get(
            "camera_veto_statuses",
            ("ambiguous", "reject_geometry"),
        )
    )
    return not any(item.status in veto for item in decisions)
