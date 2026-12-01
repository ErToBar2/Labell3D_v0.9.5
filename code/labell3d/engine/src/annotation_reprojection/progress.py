from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .hashing import atomic_write_json

# Module parameters. Explicit configuration overrides take precedence.
PROGRESS_UPDATE_WIDTH_SETTING = 34
PROGRESS_DEFAULT_ELAPSED_SECONDS = 3
PROGRESS_DEFAULT_PID = 1
PROGRESS_DEFAULT_ETA_SECONDS = 3



class LiveRunError(RuntimeError):
    pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (OSError, SystemError, ValueError):
        return False


class SingleRunLock:
    def __init__(self, path: Path):
        self.path = path
        self.owned = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                existing = json.loads(self.path.read_text(encoding="utf-8"))
                pid = int(existing.get("pid", -PROGRESS_DEFAULT_PID))
            except Exception:
                pid = -1
            if _pid_alive(pid):
                raise LiveRunError(
                    f"AnnotationReprojection is already running with PID {pid}"
                )
            self.path.unlink(missing_ok=True)
        descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat()}, stream)
        self.owned = True

    def release(self) -> None:
        if self.owned:
            self.path.unlink(missing_ok=True)
            self.owned = False

    def __enter__(self) -> "SingleRunLock":
        self.acquire()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


@dataclass
class ProgressReporter:
    path: Path
    started_monotonic: float = 0.0
    last_completed: int = 0
    last_time: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.started_monotonic = time.monotonic()
        self.last_time = self.started_monotonic

    def update(
        self,
        *,
        stage: str,
        completed: int,
        total: int,
        current_id: str = "",
        status: str = "running",
        error: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.started_monotonic
            rate = completed / elapsed if elapsed > 0 and completed else 0.0
            eta = (total - completed) / rate if rate > 0 else None
            document = {
            "schema_version": "annotation_reprojection_pipeline_state_v1",
            "pid": os.getpid(),
            "stage": stage,
            "status": status,
            "completed": completed,
            "total": total,
            "current_id": current_id,
            "elapsed_seconds": round(elapsed, PROGRESS_DEFAULT_ELAPSED_SECONDS),
            "eta_seconds": round(eta, PROGRESS_DEFAULT_ETA_SECONDS) if eta is not None else None,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "error": error,
            }
            if extra:
                document.update(extra)
            atomic_write_json(self.path, document)
            width = PROGRESS_UPDATE_WIDTH_SETTING
            fraction = min(1.0, completed / total) if total else 1.0
            filled = int(width * fraction)
            bar = "#" * filled + "-" * (width - filled)
            eta_text = f" ETA {eta/60:.1f}m" if eta is not None else ""
            resources = ""
            if extra:
                if extra.get("ram_used_gib") is not None:
                    resources += f" RAM {float(extra['ram_used_gib']):.1f}GiB"
                if extra.get("gpu_used_gib") is not None:
                    resources += f" GPU {float(extra['gpu_used_gib']):.1f}GiB"
            print(
                f"\r[{bar}] {completed}/{total} {stage} {current_id}{eta_text}{resources}   ",
                end="\n" if status != "running" or completed == total else "",
                flush=True,
            )
            self.last_completed = completed
            self.last_time = now
            return document


def read_progress(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    alive = _pid_alive(int(document.get("pid", -PROGRESS_DEFAULT_PID)))
    document["owner_alive"] = alive
    if document.get("status") == "running" and not alive:
        document["status"] = "interrupted_resumable"
    return document
