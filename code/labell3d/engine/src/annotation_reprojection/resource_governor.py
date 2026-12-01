from __future__ import annotations

import contextlib
from dataclasses import replace
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Iterator

import yaml

# Sampling and execution defaults.
RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_INTEGER_LIMIT = 16
RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_INTEGER_LIMIT_2 = 70
RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_INTEGER_LIMIT_3 = 24
RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_INTEGER_LIMIT_4 = 512
RESOURCE_GOVERNOR_PARAM_LOAD_RESOURCE_LIMITS_INTEGER_LIMIT = 512
RESOURCE_GOVERNOR_PARAM_LOAD_RESOURCE_LIMITS_INTEGER_LIMIT_2 = 8
RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_INTEGER_LIMIT_5 = 1024
RESOURCE_GOVERNOR_PARAM_LOAD_RESOURCE_LIMITS_INTEGER_LIMIT_3 = 1024
RESOURCE_GOVERNOR_PARAM_CAN_RESERVE_INTEGER_LIMIT = 10
RESOURCE_GOVERNOR_PARAM_CAN_RESERVE_INTEGER_LIMIT_2 = 512
RESOURCE_GOVERNOR_PARAM_CAN_RESERVE_INTEGER_LIMIT_3 = 1024


# Sampling and execution defaults.
RESOURCE_GOVERNOR_PARAM_LOAD_RESOURCE_LIMITS_MODE = 'auto'
RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_MAXIMUM_VRAM = 0.78


# Module parameters. Explicit configuration overrides take precedence.
RESOURCE_GOVERNOR_MODULE_INITIAL_CAMERA_BATCH_SETTING = 8
RESOURCE_GOVERNOR_MODULE_MAXIMUM_CAMERA_BATCH_SETTING = 32
RESOURCE_GOVERNOR_DEFAULT_RAM_BYTES = 0
RESOURCE_GOVERNOR_DEFAULT_VRAM_BYTES = 0
RESOURCE_GOVERNOR_DEFAULT_TIMEOUT_SECONDS = 120.0
RESOURCE_GOVERNOR_DEFAULT_MAXIMUM_CAMERA_BATCH = 2
RESOURCE_GOVERNOR_DEFAULT_MAXIMUM_FRACTION = 0.78
RESOURCE_GOVERNOR_DEFAULT_CV_WORKERS = 10
RESOURCE_GOVERNOR_DEFAULT_IO_WORKERS = 4
RESOURCE_GOVERNOR_DEFAULT_RESERVED_SYSTEM_RAM_BYTES = 2
RESOURCE_GOVERNOR_DEFAULT_IMAGE_CACHE_BYTES = 512
RESOURCE_GOVERNOR_DEFAULT_IO_WORKERS_2 = 8
RESOURCE_GOVERNOR_DEFAULT_CV_WORKERS_2 = 2
RESOURCE_GOVERNOR_DEFAULT_IO_WORKERS_3 = 2
RESOURCE_GOVERNOR_DEFAULT_MAXIMUM_RAM_BYTES = 12
RESOURCE_GOVERNOR_DEFAULT_IMAGE_CACHE_BYTES_2 = 1024
RESOURCE_GOVERNOR_DEFAULT_IMAGE_CACHE_BYTES_3 = 2
RESOURCE_GOVERNOR_DEFAULT_RESERVE_GIB = 2.0
RESOURCE_GOVERNOR_DEFAULT_INITIAL_CAMERA_BATCH = 8
RESOURCE_GOVERNOR_DEFAULT_MINIMUM_CAMERA_BATCH = 1
RESOURCE_GOVERNOR_DEFAULT_MAXIMUM_CAMERA_BATCH_2 = 32
RESOURCE_GOVERNOR_DEFAULT_GPU_READBACK_SLOTS = 3
RESOURCE_GOVERNOR_DEFAULT_LEAVE_PHYSICAL_CORES = 2


GIB = 1024**3


class ResourceLimitError(RuntimeError):
    """Raised when bounded work cannot obtain a safe resource reservation."""


@dataclass(frozen=True)
class HardwareSnapshot:
    logical_cpus: int
    physical_cpus: int
    total_ram_bytes: int
    available_ram_bytes: int
    total_vram_bytes: int | None
    used_vram_bytes: int | None


@dataclass(frozen=True)
class ResourceLimits:
    maximum_ram_bytes: int
    reserved_system_ram_bytes: int
    image_cache_bytes: int
    maximum_vram_bytes: int | None
    cv_workers: int
    io_workers: int
    initial_camera_batch: int = RESOURCE_GOVERNOR_MODULE_INITIAL_CAMERA_BATCH_SETTING
    minimum_camera_batch: int = 1
    maximum_camera_batch: int = RESOURCE_GOVERNOR_MODULE_MAXIMUM_CAMERA_BATCH_SETTING
    gpu_readback_slots: int = 3


def _system_memory() -> tuple[int, int]:
    try:
        import psutil

        value = psutil.virtual_memory()
        return int(value.total), int(value.available)
    except Exception:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_physical", ctypes.c_ulonglong),
                    ("available_physical", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("available_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended_virtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.total_physical), int(status.available_physical)
        raise ResourceLimitError("physical memory could not be detected")


def _physical_cpu_count() -> int:
    try:
        import psutil

        return max(1, int(psutil.cpu_count(logical=False) or 1))
    except Exception:
        return max(1, (os.cpu_count() or 2) // 2)


def _nvidia_memory() -> tuple[int | None, int | None]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
        )
        first = result.stdout.strip().splitlines()[0]
        total_mib, used_mib = (int(value.strip()) for value in first.split(",")[:2])
        return total_mib * 1024**2, used_mib * 1024**2
    except Exception:
        return None, None


def detect_hardware() -> HardwareSnapshot:
    total_ram, available_ram = _system_memory()
    total_vram, used_vram = _nvidia_memory()
    return HardwareSnapshot(
        logical_cpus=max(1, int(os.cpu_count() or 1)),
        physical_cpus=_physical_cpu_count(),
        total_ram_bytes=total_ram,
        available_ram_bytes=available_ram,
        total_vram_bytes=total_vram,
        used_vram_bytes=used_vram,
    )


def automatic_limits(snapshot: HardwareSnapshot) -> ResourceLimits:
    reserved_ram = min(RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_INTEGER_LIMIT * GIB, max(4 * GIB, snapshot.total_ram_bytes // 4))
    safe_ram = max(2 * GIB, snapshot.total_ram_bytes - reserved_ram)
    maximum_ram = min(RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_INTEGER_LIMIT_2 * GIB, safe_ram)
    image_cache = min(RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_INTEGER_LIMIT_3 * GIB, max(2 * GIB, maximum_ram // 3))
    maximum_vram = None
    if snapshot.total_vram_bytes is not None:
        maximum_vram = min(
            int(snapshot.total_vram_bytes * RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_MAXIMUM_VRAM),
            max(RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_INTEGER_LIMIT_4 * RESOURCE_GOVERNOR_PARAM_AUTOMATIC_LIMITS_INTEGER_LIMIT_5**2, snapshot.total_vram_bytes - 2 * GIB),
        )
    limits = ResourceLimits(
        maximum_ram_bytes=maximum_ram,
        reserved_system_ram_bytes=reserved_ram,
        image_cache_bytes=image_cache,
        maximum_vram_bytes=maximum_vram,
        cv_workers=max(1, min(RESOURCE_GOVERNOR_DEFAULT_CV_WORKERS, snapshot.physical_cpus - RESOURCE_GOVERNOR_DEFAULT_CV_WORKERS_2)),
        io_workers=max(1, min(RESOURCE_GOVERNOR_DEFAULT_IO_WORKERS, snapshot.physical_cpus // RESOURCE_GOVERNOR_DEFAULT_IO_WORKERS_3)),
    )

    if os.environ.get("LABELL3D_BACKGROUND") == "1":
        limits = replace(limits, maximum_ram_bytes=min(limits.maximum_ram_bytes, RESOURCE_GOVERNOR_DEFAULT_MAXIMUM_RAM_BYTES*GIB),
                         reserved_system_ram_bytes=RESOURCE_GOVERNOR_DEFAULT_RESERVED_SYSTEM_RAM_BYTES*GIB, image_cache_bytes=RESOURCE_GOVERNOR_DEFAULT_IMAGE_CACHE_BYTES*RESOURCE_GOVERNOR_DEFAULT_IMAGE_CACHE_BYTES_2**RESOURCE_GOVERNOR_DEFAULT_IMAGE_CACHE_BYTES_3,
                         cv_workers=1, io_workers=1, initial_camera_batch=1,
                         maximum_camera_batch=RESOURCE_GOVERNOR_DEFAULT_MAXIMUM_CAMERA_BATCH, gpu_readback_slots=1)
    return limits


def load_resource_limits(
    path: str | os.PathLike[str] | None,
    *,
    snapshot: HardwareSnapshot | None = None,
) -> ResourceLimits:
    hardware = snapshot or detect_hardware()
    limits = automatic_limits(hardware)
    if path is None:
        return limits
    with open(path, "r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}
    if document.get("mode", RESOURCE_GOVERNOR_PARAM_LOAD_RESOURCE_LIMITS_MODE) != "auto":
        raise ResourceLimitError("only auto resource mode is supported")
    ram = document.get("ram", {})
    cpu = document.get("cpu", {})
    gpu = document.get("gpu", {})
    scheduling = document.get("scheduling", {})
    requested_ram = int(float(ram.get("maximum_gib", limits.maximum_ram_bytes / GIB)) * GIB)
    reserve = int(float(ram.get("reserve_system_gib", limits.reserved_system_ram_bytes / GIB)) * GIB)
    safe_ram = max(2 * GIB, hardware.total_ram_bytes - reserve)
    requested_vram: int | None = limits.maximum_vram_bytes
    if hardware.total_vram_bytes is not None:
        fraction = float(gpu.get("maximum_fraction", RESOURCE_GOVERNOR_DEFAULT_MAXIMUM_FRACTION))
        reserve_vram = int(float(gpu.get("reserve_gib", RESOURCE_GOVERNOR_DEFAULT_RESERVE_GIB)) * GIB)
        requested_vram = min(
            int(hardware.total_vram_bytes * fraction),
            max(RESOURCE_GOVERNOR_PARAM_LOAD_RESOURCE_LIMITS_INTEGER_LIMIT * RESOURCE_GOVERNOR_PARAM_LOAD_RESOURCE_LIMITS_INTEGER_LIMIT_3**2, hardware.total_vram_bytes - reserve_vram),
        )
    return replace(
        limits,
        maximum_ram_bytes=min(requested_ram, safe_ram),
        reserved_system_ram_bytes=reserve,
        image_cache_bytes=min(
            int(float(ram.get("image_cache_gib", limits.image_cache_bytes / GIB)) * GIB),
            min(requested_ram, safe_ram),
        ),
        maximum_vram_bytes=requested_vram,
        cv_workers=max(
            1,
            min(
                int(cpu.get("maximum_cv_workers", limits.cv_workers)),
                max(1, hardware.physical_cpus - int(cpu.get("leave_physical_cores", RESOURCE_GOVERNOR_DEFAULT_LEAVE_PHYSICAL_CORES))),
            ),
        ),
        io_workers=max(1, min(int(cpu.get("io_workers", limits.io_workers)), RESOURCE_GOVERNOR_DEFAULT_IO_WORKERS_2)),
        initial_camera_batch=max(1, int(scheduling.get("initial_camera_batch", RESOURCE_GOVERNOR_DEFAULT_INITIAL_CAMERA_BATCH))),
        minimum_camera_batch=max(1, int(scheduling.get("minimum_camera_batch", RESOURCE_GOVERNOR_DEFAULT_MINIMUM_CAMERA_BATCH))),
        maximum_camera_batch=max(1, int(scheduling.get("maximum_camera_batch", RESOURCE_GOVERNOR_DEFAULT_MAXIMUM_CAMERA_BATCH_2))),
        gpu_readback_slots=max(1, min(RESOURCE_GOVERNOR_PARAM_LOAD_RESOURCE_LIMITS_INTEGER_LIMIT_2, int(scheduling.get("gpu_readback_slots", RESOURCE_GOVERNOR_DEFAULT_GPU_READBACK_SLOTS)))),
    )


class ResourceGovernor:
    """Tracks estimated in-flight allocations and applies bounded backpressure."""

    def __init__(
        self,
        limits: ResourceLimits | None = None,
        *,
        snapshot: HardwareSnapshot | None = None,
    ) -> None:
        self.snapshot = snapshot or detect_hardware()
        self.limits = limits or automatic_limits(self.snapshot)
        self._condition = threading.Condition()
        self._reserved_ram = 0
        self._reserved_vram = 0

    @property
    def reserved_ram_bytes(self) -> int:
        with self._condition:
            return self._reserved_ram

    @property
    def reserved_vram_bytes(self) -> int:
        with self._condition:
            return self._reserved_vram

    def _can_reserve(self, ram_bytes: int, vram_bytes: int) -> bool:
        ram_ok = self._reserved_ram + ram_bytes <= self.limits.maximum_ram_bytes
        try:
            _total_ram, available_ram = _system_memory()
            live_headroom = min(
                self.limits.reserved_system_ram_bytes,
                max(2 * GIB, self.snapshot.total_ram_bytes // RESOURCE_GOVERNOR_PARAM_CAN_RESERVE_INTEGER_LIMIT),
            )
            ram_ok = ram_ok and available_ram >= ram_bytes + live_headroom
        except ResourceLimitError:
            # The configured accounting remains safe when live telemetry is
            # temporarily unavailable; diagnostics expose that condition.
            pass
        vram_ok = (
            self.limits.maximum_vram_bytes is None
            or self._reserved_vram + vram_bytes <= self.limits.maximum_vram_bytes
        )
        if vram_ok and vram_bytes and self.snapshot.total_vram_bytes is not None:
            total_vram, used_vram = _nvidia_memory()
            if total_vram is not None and used_vram is not None:
                free_vram = max(0, total_vram - used_vram)
                vram_headroom = max(
                    RESOURCE_GOVERNOR_PARAM_CAN_RESERVE_INTEGER_LIMIT_2 * RESOURCE_GOVERNOR_PARAM_CAN_RESERVE_INTEGER_LIMIT_3**2,
                    total_vram - (self.limits.maximum_vram_bytes or total_vram),
                )
                vram_ok = free_vram >= vram_bytes + vram_headroom
        return ram_ok and vram_ok

    @contextlib.contextmanager
    def reserve(
        self,
        *,
        ram_bytes: int = RESOURCE_GOVERNOR_DEFAULT_RAM_BYTES,
        vram_bytes: int = RESOURCE_GOVERNOR_DEFAULT_VRAM_BYTES,
        timeout_seconds: float = RESOURCE_GOVERNOR_DEFAULT_TIMEOUT_SECONDS,
    ) -> Iterator[None]:
        if ram_bytes < 0 or vram_bytes < 0:
            raise ValueError("resource reservations cannot be negative")
        if ram_bytes > self.limits.maximum_ram_bytes:
            raise ResourceLimitError("one task exceeds the configured RAM limit")
        if (
            self.limits.maximum_vram_bytes is not None
            and vram_bytes > self.limits.maximum_vram_bytes
        ):
            raise ResourceLimitError("one task exceeds the configured VRAM limit")
        deadline = time.monotonic() + timeout_seconds
        with self._condition:
            while not self._can_reserve(ram_bytes, vram_bytes):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ResourceLimitError("timed out waiting for safe resource capacity")
                self._condition.wait(min(remaining, 0.5))
            self._reserved_ram += ram_bytes
            self._reserved_vram += vram_bytes
        try:
            yield
        finally:
            with self._condition:
                self._reserved_ram -= ram_bytes
                self._reserved_vram -= vram_bytes
                self._condition.notify_all()

    def recommend_camera_batch(self, current: int, *, pressure: bool) -> int:
        current = max(self.limits.minimum_camera_batch, min(current, self.limits.maximum_camera_batch))
        if pressure:
            return max(self.limits.minimum_camera_batch, current // 2)
        return min(self.limits.maximum_camera_batch, current + max(1, current // 4))

    def diagnostic(self) -> dict[str, int | None]:
        total_ram, available_ram = _system_memory()
        total_vram, used_vram = _nvidia_memory()
        return {
            "total_ram_bytes": total_ram,
            "available_ram_bytes": available_ram,
            "reserved_ram_bytes": self.reserved_ram_bytes,
            "maximum_ram_bytes": self.limits.maximum_ram_bytes,
            "total_vram_bytes": total_vram,
            "used_vram_bytes": used_vram,
            "reserved_vram_bytes": self.reserved_vram_bytes,
            "maximum_vram_bytes": self.limits.maximum_vram_bytes,
        }
