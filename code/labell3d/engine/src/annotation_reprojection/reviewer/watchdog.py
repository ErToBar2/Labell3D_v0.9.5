from __future__ import annotations

import faulthandler
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


def viewer_log_directory() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    path = base / "Infraspect" / "AnnotationReprojectionViewer" / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


class GuiWatchdog:
    def __init__(self, *, timeout_seconds: float = 5.0) -> None:
        self.timeout_seconds = timeout_seconds
        self._last_heartbeat = time.monotonic()
        self._stop = threading.Event()
        self._reported_generation = -1
        self._generation = 0
        self._thread = threading.Thread(
            target=self._run,
            name="AnnotationReprojectionGuiWatchdog",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def heartbeat(self) -> None:
        self._last_heartbeat = time.monotonic()
        self._generation += 1

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(0.5):
            age = time.monotonic()-self._last_heartbeat
            if age < self.timeout_seconds or self._reported_generation == self._generation:
                continue
            self._reported_generation = self._generation
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            path = viewer_log_directory() / f"gui_hang_{stamp}.log"
            with path.open("w", encoding="utf-8") as stream:
                stream.write(f"GUI heartbeat stalled for {age:.3f} seconds\n")
                faulthandler.dump_traceback(file=stream, all_threads=True)
