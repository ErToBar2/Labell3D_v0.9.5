from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import LoadedConfiguration
from .hashing import atomic_write_json


def _units(run_root: Path, stage: str) -> list[Path]:
    return sorted((run_root / "checkpoints" / stage).glob("*.json"), key=lambda path: path.name)


def _profile_totals(paths: list[Path], profile_root: Path | None = None) -> dict[str, float]:
    totals: dict[str, float] = {}
    for path in paths:
        sidecar = profile_root / path.name if profile_root is not None else None
        if sidecar is not None and sidecar.is_file():
            timings = json.loads(sidecar.read_text(encoding="utf-8")).get("timings_ms", {})
        else:
            payload = json.loads(path.read_text(encoding="utf-8")).get("payload", {})
            timings = payload.get("profiling", {}).get("timings_ms", {})
        for name, value in timings.items():
            totals[name] = totals.get(name, 0.0) + float(value)
    return {name: round(value, 3) for name, value in sorted(totals.items())}


def _observed_span(paths: list[Path]) -> float | None:
    if len(paths) < 2:
        return None
    ordered = sorted(paths, key=lambda path: path.stat().st_mtime)
    return float(ordered[-1].stat().st_mtime - ordered[0].stat().st_mtime)


def benchmark_runs(
    configuration: LoadedConfiguration,
    *,
    baseline_name: str,
    candidate_name: str,
) -> Path:
    baseline = configuration.paths.run_root / baseline_name
    candidate = configuration.paths.run_root / candidate_name
    if not baseline.is_dir() or not candidate.is_dir():
        raise FileNotFoundError("baseline and candidate run roots must both exist")
    legacy_source = _units(baseline, "surface_evidence")
    fast_source = _units(candidate, "implicit_surface_evidence")
    legacy_target = _units(baseline, "candidate_store")
    fast_target = _units(candidate, "candidate_store")
    state = (
        json.loads((candidate / "pipeline_state.json").read_text(encoding="utf-8"))
        if (candidate / "pipeline_state.json").is_file()
        else {"status": "not_started"}
    )
    targets = configuration.pipeline["fast_engine"]["performance_targets_seconds"]
    source_span = _observed_span(fast_source)
    target_span = _observed_span(fast_target)
    document: dict[str, Any] = {
        "schema_version": "approach3_fast_benchmark_v1",
        "baseline_run": baseline_name,
        "candidate_run": candidate_name,
        "candidate_state": state,
        "unit_counts": {
            "legacy_source": len(legacy_source),
            "fast_source": len(fast_source),
            "legacy_target": len(legacy_target),
            "fast_target": len(fast_target),
        },
        "observed_span_seconds": {
            "legacy_source": _observed_span(legacy_source),
            "fast_source": source_span,
            "legacy_target": _observed_span(legacy_target),
            "fast_target": target_span,
        },
        "fast_profile_totals_ms": {
            "source": _profile_totals(
                fast_source, candidate / "profiles" / "implicit_surface_evidence"
            ),
            "target": _profile_totals(fast_target, candidate / "profiles" / "candidate_store"),
        },
        "performance_targets_seconds": targets,
        "performance_gate": {
            "source_stage": None if source_span is None else source_span <= float(targets["source_stage"]),
            "target_stage": None if target_span is None else target_span <= float(targets["target_stage"]),
            "complete": state.get("status") == "complete",
        },
        "performance_summary": (
            json.loads((candidate / "performance_summary.json").read_text(encoding="utf-8"))
            if (candidate / "performance_summary.json").is_file()
            else None
        ),
    }
    output = candidate / "benchmark" / "benchmark.json"
    atomic_write_json(output, document)
    return output
