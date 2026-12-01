from __future__ import annotations

import csv
import io
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class GpuTelemetry:
    samples: list[dict[str, object]] = field(default_factory=list)

    def sample(self, stage: str) -> dict[str, object] | None:
        executable = shutil.which("nvidia-smi")
        if executable is None:
            return None
        try:
            completed = subprocess.run(
                [
                    executable,
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            row = next(csv.reader(io.StringIO(completed.stdout)))
            value = {
                "stage": stage,
                "sampled_utc": datetime.now(timezone.utc).isoformat(),
                "gpu_name": row[0].strip(),
                "memory_used_mb": int(row[1]),
                "memory_total_mb": int(row[2]),
                "utilization_percent": int(row[3]),
            }
            self.samples.append(value)
            return value
        except Exception:
            return None

    def document(self) -> dict[str, object]:
        memory = [int(item["memory_used_mb"]) for item in self.samples]
        utilization = [int(item["utilization_percent"]) for item in self.samples]
        return {
            "schema_version": "approach3_gpu_telemetry_v1",
            "peak_memory_used_mb": max(memory, default=None),
            "mean_utilization_percent": (
                sum(utilization) / len(utilization) if utilization else None
            ),
            "samples": self.samples,
        }

