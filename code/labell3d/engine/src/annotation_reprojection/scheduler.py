from __future__ import annotations

import queue
import os
import time
import threading
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Generic, Iterable, Iterator, TypeVar

from .resource_governor import ResourceGovernor, ResourceLimits, ResourceLimitError

# Sampling and execution defaults.
SCHEDULER_PARAM_MAP_ORDERED_INTEGER_LIMIT = 64
SCHEDULER_PARAM_MAP_ORDERED_INTEGER_LIMIT_2 = 1024


# Module parameters. Explicit configuration overrides take precedence.
SCHEDULER_DEFAULT_MAXIMUM_PENDING = 3
SCHEDULER_MAP_ORDERED_TIME_MONOTONIC_WAITING_SINCE_THRESHOLD = 120
SCHEDULER_DEFAULT_RAM_AVAILABLE_GIB = 2
SCHEDULER_DEFAULT_RAM_USED_GIB = 2
SCHEDULER_DEFAULT_RAM_AVAILABLE_GIB_2 = 1024
SCHEDULER_DEFAULT_RAM_AVAILABLE_GIB_3 = 3
SCHEDULER_DEFAULT_RAM_USED_GIB_2 = 1024
SCHEDULER_DEFAULT_RAM_USED_GIB_3 = 3


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class StageExecutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ScheduledItem(Generic[InputT]):
    unit_id: str
    value: InputT
    estimated_ram_bytes: int = 0
    estimated_vram_bytes: int = 0


class DeterministicStageScheduler:
    """Bounded CPU scheduler that always yields results in input order."""

    def __init__(
        self,
        governor: ResourceGovernor,
        *,
        workers: int,
        maximum_pending: int | None = None,
    ) -> None:
        self.governor = governor
        self.workers = max(1, int(workers))
        self.maximum_pending = max(self.workers, maximum_pending or self.workers * 2)

    def map_ordered(
        self,
        items: Iterable[ScheduledItem[InputT]],
        function: Callable[[InputT], OutputT],
    ) -> Iterator[tuple[str, OutputT]]:
        def invoke(item: ScheduledItem[InputT]) -> OutputT:
            with self.governor.reserve(
                ram_bytes=item.estimated_ram_bytes,
                vram_bytes=item.estimated_vram_bytes,
            ):
                return function(item.value)

        source = iter(items)
        pending: list[tuple[ScheduledItem[InputT], Future[OutputT]]] = []
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="annotation-cpu") as pool:
            exhausted = False
            while pending or not exhausted:
                while not exhausted and len(pending) < self.maximum_pending:
                    try:
                        item = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                    pending.append((item, pool.submit(invoke, item)))
                if not pending:
                    break
                item, future = pending.pop(0)
                try:
                    yield item.unit_id, future.result()
                except Exception as exc:
                    for _, remaining in pending:
                        remaining.cancel()
                    raise StageExecutionError(f"unit failed: {item.unit_id}: {exc}") from exc


class AdaptiveAdmission:
    """Bounded prefetch window; back off when RAM headroom becomes scarce."""
    def __init__(self, limits: ResourceLimits, maximum: int):
        self.limits = limits
        self.maximum = max(1, min(maximum, limits.maximum_camera_batch))
        self.window = max(1, min(limits.initial_camera_batch, self.maximum))

    def adjust(self, available: int, resident: int, task_bytes: int) -> int:
        room = min(available - self.limits.reserved_system_ram_bytes,
                   self.limits.maximum_ram_bytes - resident)
        capacity = max(0, room // max(1, task_bytes))
        if capacity < self.window:
            self.window = max(1, self.window // 2)
        else:
            self.window = min(self.maximum, self.window + max(1, self.window // 4))
        return min(self.window, capacity)


def _process_memory() -> tuple[int, int]:
    import psutil
    process = psutil.Process()
    resident = process.memory_info().rss
    for child in process.children(recursive=True):
        try: resident += child.memory_info().rss
        except psutil.Error: pass
    return psutil.virtual_memory().available, resident


class DeterministicProcessScheduler:
    """Process pool with stable output order and optional adaptive admission."""
    def __init__(self, *, workers: int, maximum_pending: int | None = None,
                 initializer: Callable[..., None] | None = None,
                 initargs: tuple[object, ...] = (), limits: ResourceLimits | None = None) -> None:
        self.workers = max(1, int(workers))
        self.maximum_pending = max(1, maximum_pending or self.workers * 2)
        self.initializer, self.initargs = initializer, initargs
        self.admission = AdaptiveAdmission(limits, self.maximum_pending) if limits else None
        self.diagnostics = {"pending_window": self.maximum_pending, "peak_pending_cameras": 0}

    def map_ordered(self, items: Iterable[ScheduledItem[InputT]],
                    function: Callable[[InputT], OutputT]) -> Iterator[tuple[str, OutputT]]:
        source = iter(items)
        pending: list[tuple[ScheduledItem[InputT], Future[OutputT]]] = []
        # Each camera already occupies a process; prevent nested BLAS/OpenMP teams.
        keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        previous = {key: os.environ.get(key) for key in keys}
        for key in keys: os.environ[key] = "1"
        try:
            with ProcessPoolExecutor(max_workers=self.workers, initializer=self.initializer,
                                     initargs=self.initargs) as pool:
                exhausted = False
                next_item = None
                waiting_since = None
                while pending or not exhausted or next_item is not None:
                    if next_item is None and not exhausted:
                        try: next_item = next(source)
                        except StopIteration: exhausted = True
                    capacity = self.maximum_pending
                    admission_room = None
                    if self.admission and next_item is not None:
                        available, resident = _process_memory()
                        estimate = max([next_item.estimated_ram_bytes] + [item.estimated_ram_bytes for item, _ in pending])
                        capacity = self.admission.adjust(available, resident, max(estimate, SCHEDULER_PARAM_MAP_ORDERED_INTEGER_LIMIT * SCHEDULER_PARAM_MAP_ORDERED_INTEGER_LIMIT_2**2))
                        admission_room = min(available-self.admission.limits.reserved_system_ram_bytes, self.admission.limits.maximum_ram_bytes-resident)
                        self.diagnostics.update(pending_window=capacity, ram_available_gib=round(available/SCHEDULER_DEFAULT_RAM_AVAILABLE_GIB_2**SCHEDULER_DEFAULT_RAM_AVAILABLE_GIB_3, SCHEDULER_DEFAULT_RAM_AVAILABLE_GIB), ram_used_gib=round(resident/SCHEDULER_DEFAULT_RAM_USED_GIB_2**SCHEDULER_DEFAULT_RAM_USED_GIB_3, SCHEDULER_DEFAULT_RAM_USED_GIB))
                    while next_item is not None and len(pending) < capacity:
                        if admission_room is not None and sum(max(item.estimated_ram_bytes, SCHEDULER_PARAM_MAP_ORDERED_INTEGER_LIMIT*SCHEDULER_PARAM_MAP_ORDERED_INTEGER_LIMIT_2**2) for item, _ in pending)+max(next_item.estimated_ram_bytes, SCHEDULER_PARAM_MAP_ORDERED_INTEGER_LIMIT*SCHEDULER_PARAM_MAP_ORDERED_INTEGER_LIMIT_2**2) > admission_room:
                            break
                        pending.append((next_item, pool.submit(function, next_item.value)))
                        self.diagnostics["peak_pending_cameras"] = max(self.diagnostics["peak_pending_cameras"], len(pending))
                        try: next_item = next(source)
                        except StopIteration: exhausted = True; next_item = None
                    if not pending:
                        if exhausted and next_item is None: break
                        waiting_since = waiting_since or time.monotonic()
                        if time.monotonic() - waiting_since > SCHEDULER_MAP_ORDERED_TIME_MONOTONIC_WAITING_SINCE_THRESHOLD:
                            raise ResourceLimitError("Insufficient RAM headroom for one camera; checkpoints preserved")
                        time.sleep(.5)
                        continue
                    waiting_since = None
                    item, future = pending.pop(0)
                    try: yield item.unit_id, future.result()
                    except Exception as exc:
                        for _, remaining in pending: remaining.cancel()
                        raise StageExecutionError(f"unit failed: {item.unit_id}: {exc}") from exc
        finally:
            for key, value in previous.items():
                if value is None: os.environ.pop(key, None)
                else: os.environ[key] = value


class GpuWorkQueue(Generic[InputT, OutputT]):
    """Owns a GPU runtime on one thread and applies bounded submission pressure."""

    def __init__(
        self,
        runtime_factory: Callable[[], object],
        handler: Callable[[object, InputT], OutputT],
        *,
        maximum_pending: int = SCHEDULER_DEFAULT_MAXIMUM_PENDING,
    ) -> None:
        self.runtime_factory = runtime_factory
        self.handler = handler
        self.requests: queue.Queue[tuple[InputT, Future[OutputT]] | None] = queue.Queue(
            maxsize=max(1, int(maximum_pending))
        )
        self.thread = threading.Thread(target=self._run, name="annotation-gpu", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        runtime = None
        try:
            runtime = self.runtime_factory()
            while True:
                request = self.requests.get()
                if request is None:
                    return
                value, future = request
                if future.set_running_or_notify_cancel():
                    try:
                        future.set_result(self.handler(runtime, value))
                    except BaseException as exc:
                        future.set_exception(exc)
        finally:
            if runtime is not None and hasattr(runtime, "release"):
                runtime.release()

    def submit(self, value: InputT) -> Future[OutputT]:
        future: Future[OutputT] = Future()
        self.requests.put((value, future))
        return future

    def close(self) -> None:
        self.requests.put(None)
        self.thread.join()

    def __enter__(self) -> "GpuWorkQueue[InputT, OutputT]":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
