from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

# Module parameters. Explicit configuration overrides take precedence.
PROFILING_DEFAULT_TIMINGS_MS = 6



@dataclass
class StageProfiler:
    """Small deterministic accumulator for per-unit wall-clock diagnostics."""

    values_ms: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        started = time.perf_counter_ns()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter_ns() - started) / 1_000_000.0)

    def add(self, name: str, milliseconds: float) -> None:
        self.values_ms[name] += float(milliseconds)
        self.counts[name] += 1

    def document(self) -> dict[str, object]:
        return {
            "schema_version": "approach3_unit_profile_v1",
            "timings_ms": {
                name: round(value, PROFILING_DEFAULT_TIMINGS_MS) for name, value in sorted(self.values_ms.items())
            },
            "counts": {name: value for name, value in sorted(self.counts.items())},
        }

