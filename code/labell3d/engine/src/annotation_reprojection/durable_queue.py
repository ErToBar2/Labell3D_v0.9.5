from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import psutil
import yaml

from .config import repository_root


QUEUE_SCHEMA = "annotation_reprojection_durable_queue_v1"
TASK_ACTIONS = (
    "run-latest",
    "run-analytics",
    "construct-dataset",
    "construct-universal-dataset",
    "construct-human-visibility-dataset",
)
DATASET_ACTIONS = {
    "construct-dataset",
    "construct-universal-dataset",
    "construct-human-visibility-dataset",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _task_key(task: dict[str, Any]) -> str:
    identity = {
        "project": task["project"],
        "action": task["action"],
        "run_name": task.get("run_name"),
        "robust_run_name": task.get("robust_run_name"),
        "learnability_run_name": task.get("learnability_run_name"),
        "quality_run_name": task.get("quality_run_name"),
        "spatial_run_name": task.get("spatial_run_name"),
        "spatial_quality_mode": task.get("spatial_quality_mode"),
        "dataset_config": task.get("dataset_config"),
        "dataset_paths": task.get("dataset_paths"),
        "output_root": task.get("output_root"),
        "completion_paths": task.get("completion_paths", []),
        "workers": task.get("workers"),
        "maximum_in_flight": task.get("maximum_in_flight"),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return "queue_" + hashlib.sha256(encoded).hexdigest()[:20]


@contextmanager
def _exclusive_lock(path: Path, timeout_seconds: float = 30.0) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    if handle.tell() == 0:
        handle.write(b"\0")
        handle.flush()
    deadline = time.monotonic() + timeout_seconds
    try:
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out locking queue: {path}")
                    time.sleep(0.05)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


class DurableQueue:
    def __init__(self, path: Path):
        self.path = path.resolve()
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {
            "schema_version": QUEUE_SCHEMA,
            "revision": 0,
            "dataset_export_enabled": False,
            "runner": {
                "pid": None,
                "status": "not_started",
                "heartbeat_utc": None,
                "stop_requested": False,
            },
            "tasks": [],
        }

    def _read_unlocked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return self._empty()
        value = json.loads(self.path.read_text(encoding="utf-8"))
        if value.get("schema_version") != QUEUE_SCHEMA:
            raise ValueError(f"invalid durable queue schema: {self.path}")
        if not isinstance(value.get("dataset_export_enabled"), bool):
            raise ValueError("durable queue dataset-export flag must be boolean")
        return value

    def _write_unlocked(self, value: dict[str, Any]) -> None:
        value["revision"] = int(value.get("revision", 0)) + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def mutate(self, callback: Callable[[dict[str, Any]], Any]) -> Any:
        with _exclusive_lock(self.lock_path):
            value = self._read_unlocked()
            result = callback(value)
            self._write_unlocked(value)
            return result

    def read(self) -> dict[str, Any]:
        with _exclusive_lock(self.lock_path):
            return self._read_unlocked()

    def add_task(self, task: dict[str, Any]) -> tuple[str, bool]:
        if task.get("action") not in TASK_ACTIONS:
            raise ValueError(f"unsupported queue action: {task.get('action')}")
        task_id = _task_key(task)

        def update(value: dict[str, Any]) -> tuple[str, bool]:
            if task.get("action") in DATASET_ACTIONS:
                # Dataset mutation is enabled only by an explicit queued task.
                value["dataset_export_enabled"] = True
            for item in value["tasks"]:
                if item["id"] == task_id:
                    item["depends_on"] = sorted(
                        set(map(str, item.get("depends_on", [])))
                        | set(map(str, task.get("depends_on", [])))
                    )
                    item["updated_utc"] = _utc_now()
                    return task_id, False
            now = _utc_now()
            value["tasks"].append(
                {
                    **task,
                    "id": task_id,
                    "status": "pending",
                    "attempts": 0,
                    "max_attempts": int(task.get("max_attempts", 3)),
                    "owner_pid": None,
                    "created_utc": now,
                    "updated_utc": now,
                    "last_error": None,
                    "log_path": None,
                }
            )
            return task_id, True

        return self.mutate(update)

    def retry_failed(self) -> int:
        def update(value: dict[str, Any]) -> int:
            count = 0
            for task in value["tasks"]:
                if task["status"] == "failed":
                    task.update(
                        status="pending",
                        owner_pid=None,
                        attempts=0,
                        last_error=None,
                        updated_utc=_utc_now(),
                    )
                    count += 1
            value["runner"]["stop_requested"] = False
            return count

        return int(self.mutate(update))


def _paths_configuration(root: Path, project: str) -> tuple[Path, Path, Path]:
    paths_file = root / "configs" / "bridges" / f"{project}.paths.local.yaml"
    pipeline_file = root / "configs" / "bridges" / f"{project}.pipeline.yaml"
    if not paths_file.is_file() or not pipeline_file.is_file():
        raise FileNotFoundError(f"project configuration is missing: {project}")
    values = yaml.safe_load(paths_file.read_text(encoding="utf-8"))
    raw = Path(str(values["run_root"]))
    run_root = raw if raw.is_absolute() else paths_file.parent / raw
    return paths_file, pipeline_file, run_root.resolve()


def task_is_complete(root: Path, task: dict[str, Any]) -> bool:
    if task["action"] in {
        "construct-universal-dataset",
        "construct-human-visibility-dataset",
    }:
        required = tuple(Path(str(path)).resolve() for path in task.get("completion_paths", []))
        return bool(required) and all(path.is_file() for path in required)
    if task["action"] == "construct-dataset":
        output_root = Path(str(task["output_root"])).resolve()
        required = (
            output_root / "metadata" / "dataset_manifest.json",
            output_root / "metadata" / "validation.json",
            output_root / "metadata" / "camera_selections.json",
        )
        return all(path.is_file() for path in required)
    _, _, run_root = _paths_configuration(root, str(task["project"]))
    if task["action"] == "run-latest":
        run = run_root / str(task["robust_run_name"])
        required = (
            run / "run_manifest.json",
            run / "summary.json",
            run / "checkpoints" / "candidate_delta_v3.manifest.json",
        )
    else:
        run = run_root / str(task["spatial_run_name"])
        required = (
            run / "run_manifest.json",
            run / "summary.json",
            run / "checkpoints" / "candidate_learnability.manifest.json",
        )
    return all(path.is_file() for path in required)


def task_command(root: Path, task: dict[str, Any]) -> list[str]:
    if task["action"] == "construct-universal-dataset":
        command = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(root / "Start-AnnotationReprojection-Dataset.ps1"),
            "build-all",
            "-Config",
            str(task["dataset_config"]),
            "-Paths",
            str(task["dataset_paths"]),
            "-Resume",
        ]
        if task.get("workers"):
            command.extend(["-Workers", str(task["workers"])])
        if task.get("maximum_in_flight"):
            command.extend(["-MaximumInFlight", str(task["maximum_in_flight"])])
        return command
    if task["action"] == "construct-human-visibility-dataset":
        command = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(root / "Start-HumanVisibility-Dataset.ps1"),
            "build",
            "-Config",
            str(task["dataset_config"]),
            "-Paths",
            str(task["dataset_paths"]),
            "-Resume",
        ]
        if task.get("workers"):
            command.extend(["-Workers", str(task["workers"])])
        return command
    if task["action"] == "construct-dataset":
        return [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(root / "Start-HumanPlus4NR-Dataset.ps1"),
            "build",
            "-Config",
            str(task["dataset_config"]),
            "-Paths",
            str(task["dataset_paths"]),
        ]
    launcher = root / "Start-AnnotationReprojection.ps1"
    command = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(launcher),
        str(task["action"]),
        "-Project",
        str(task["project"]),
        "-RobustRunName",
        str(task["robust_run_name"]),
    ]
    if task["action"] == "run-latest":
        command.extend(["-RunName", str(task["run_name"])])
    else:
        command.extend(
            [
                "-LearnabilityRunName",
                str(task["learnability_run_name"]),
                "-QualityRunName",
                str(task["quality_run_name"]),
                "-SpatialRunName",
                str(task["spatial_run_name"]),
                "-SpatialQualityMode",
                str(task["spatial_quality_mode"]),
            ]
        )
    return command


def _mark_completed_if_present(queue: DurableQueue, root: Path) -> list[str]:
    def update(value: dict[str, Any]) -> list[str]:
        completed_ids: list[str] = []
        for task in value["tasks"]:
            if task["status"] in {"pending", "running", "failed"}:
                try:
                    complete = task_is_complete(root, task)
                except (OSError, KeyError, ValueError):
                    complete = False
                if complete:
                    task.update(
                        status="complete",
                        owner_pid=None,
                        last_error=None,
                        updated_utc=_utc_now(),
                    )
                    completed_ids.append(str(task["id"]))
        return completed_ids

    return queue.mutate(update)


def reconcile_completed_tasks(queue: DurableQueue, root: Path) -> list[str]:
    """Recover dead ownership and adopt tasks with complete terminal artifacts."""
    _recover_dead_tasks(queue)
    return list(_mark_completed_if_present(queue, root))


def remove_pending_export_tasks(queue: DurableQueue) -> list[str]:
    """Remove non-complete dataset exports and revoke export authorization."""

    def update(value: dict[str, Any]) -> list[str]:
        running = [
            task
            for task in value["tasks"]
            if task.get("action") in DATASET_ACTIONS
            and task.get("status") == "running"
            and task.get("owner_pid")
            and psutil.pid_exists(int(task["owner_pid"]))
        ]
        if running:
            raise RuntimeError(
                "cannot remove a live dataset export task: "
                + ", ".join(str(task["id"]) for task in running)
            )
        removed = [
            str(task["id"])
            for task in value["tasks"]
            if task.get("action") in DATASET_ACTIONS
            and task.get("status") != "complete"
        ]
        removed_set = set(removed)
        value["tasks"] = [
            task for task in value["tasks"] if str(task["id"]) not in removed_set
        ]
        for task in value["tasks"]:
            task["depends_on"] = [
                dependency
                for dependency in task.get("depends_on", [])
                if str(dependency) not in removed_set
            ]
        value["dataset_export_enabled"] = False
        return removed

    return list(queue.mutate(update))


def _recover_dead_tasks(queue: DurableQueue) -> None:
    def update(value: dict[str, Any]) -> None:
        for task in value["tasks"]:
            owner = task.get("owner_pid")
            if task["status"] == "running" and (
                not owner or not psutil.pid_exists(int(owner))
            ):
                task.update(
                    status="pending",
                    owner_pid=None,
                    last_error="recovered_after_dead_runner",
                    updated_utc=_utc_now(),
                )

    queue.mutate(update)


def run_queue(
    queue: DurableQueue,
    *,
    root: Path,
    wait_for_pid: int | None = None,
    poll_seconds: float = 2.0,
) -> int:
    def register(value: dict[str, Any]) -> None:
        runner = value["runner"]
        existing = runner.get("pid")
        if existing and int(existing) != os.getpid() and psutil.pid_exists(int(existing)):
            raise RuntimeError(f"durable queue already has live runner {existing}")
        runner.update(
            pid=os.getpid(),
            status="waiting_for_external_process" if wait_for_pid else "running",
            heartbeat_utc=_utc_now(),
            stop_requested=False,
            last_error=None,
        )

    queue.mutate(register)
    try:
        if wait_for_pid and psutil.pid_exists(wait_for_pid):
            while psutil.pid_exists(wait_for_pid):
                def waiting_heartbeat(value: dict[str, Any]) -> bool:
                    if value["runner"].get("stop_requested"):
                        value["runner"]["status"] = "stopped"
                        return True
                    value["runner"].update(
                        heartbeat_utc=_utc_now(),
                        status="waiting_for_external_process",
                        waiting_for_pid=wait_for_pid,
                    )
                    return False

                if queue.mutate(waiting_heartbeat):
                    return 0
                time.sleep(poll_seconds)
        _recover_dead_tasks(queue)
        _mark_completed_if_present(queue, root)
        while True:
            _mark_completed_if_present(queue, root)

            def claim(value: dict[str, Any]) -> dict[str, Any] | None:
                runner = value["runner"]
                runner["heartbeat_utc"] = _utc_now()
                if runner.get("stop_requested"):
                    runner["status"] = "stopped"
                    return None
                task_status = {task["id"]: task["status"] for task in value["tasks"]}
                for task in value["tasks"]:
                    dependencies = task.get("depends_on", [])
                    if task["status"] != "pending" or any(
                        task_status.get(item) != "complete" for item in dependencies
                    ):
                        continue
                    task.update(
                        status="running",
                        owner_pid=os.getpid(),
                        attempts=int(task.get("attempts", 0)) + 1,
                        updated_utc=_utc_now(),
                    )
                    runner.update(status="running", current_task_id=task["id"])
                    return dict(task)
                runner.update(status="idle", current_task_id=None)
                return None

            task = queue.mutate(claim)
            state = queue.read()
            if state["runner"].get("stop_requested"):
                return 0
            if task is None:
                time.sleep(poll_seconds)
                continue

            log_root = queue.path.parent / "durable_queue_tasks"
            log_root.mkdir(parents=True, exist_ok=True)
            log_path = log_root / f"{task['id']}_attempt{task['attempts']}.log"

            def set_log(value: dict[str, Any]) -> None:
                for item in value["tasks"]:
                    if item["id"] == task["id"]:
                        item["log_path"] = str(log_path)

            queue.mutate(set_log)
            command = task_command(root, task)
            with log_path.open("a", encoding="utf-8", errors="replace") as output:
                output.write("COMMAND: " + subprocess.list2cmdline(command) + "\n")
                output.flush()
                process = subprocess.Popen(
                    command,
                    cwd=root,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                while process.poll() is None:
                    def heartbeat(value: dict[str, Any]) -> None:
                        value["runner"]["heartbeat_utc"] = _utc_now()

                    queue.mutate(heartbeat)
                    time.sleep(poll_seconds)
                exit_code = int(process.returncode or 0)

            def finish(value: dict[str, Any]) -> None:
                for item in value["tasks"]:
                    if item["id"] != task["id"]:
                        continue
                    if exit_code == 0 and task_is_complete(root, item):
                        item.update(
                            status="complete",
                            owner_pid=None,
                            last_error=None,
                            updated_utc=_utc_now(),
                        )
                    elif int(item["attempts"]) < int(item["max_attempts"]):
                        item.update(
                            status="pending",
                            owner_pid=None,
                            last_error=f"exit_code_{exit_code}",
                            updated_utc=_utc_now(),
                        )
                    else:
                        item.update(
                            status="failed",
                            owner_pid=None,
                            last_error=f"exit_code_{exit_code}",
                            updated_utc=_utc_now(),
                        )

            queue.mutate(finish)
    except BaseException as exc:
        message = f"{type(exc).__name__}: {exc}"

        def record_runner_failure(value: dict[str, Any]) -> None:
            if value["runner"].get("pid") == os.getpid():
                value["runner"].update(
                    status="failed",
                    last_error=message,
                    heartbeat_utc=_utc_now(),
                )

        queue.mutate(record_runner_failure)
        error_log = queue.path.parent / "durable_queue_runner_errors.log"
        with error_log.open("a", encoding="utf-8", errors="replace") as stream:
            stream.write(f"{_utc_now()} pid={os.getpid()} {message}\n")
        raise
    finally:
        def unregister(value: dict[str, Any]) -> None:
            if value["runner"].get("pid") == os.getpid():
                failed = value["runner"].get("status") == "failed"
                value["runner"].update(
                    pid=None,
                    status="failed" if failed else "stopped",
                    current_task_id=None,
                    heartbeat_utc=_utc_now(),
                )

        queue.mutate(unregister)


def _base_task(arguments: argparse.Namespace) -> dict[str, Any]:
    return {
        "project": arguments.project,
        "action": arguments.action,
        "run_name": arguments.run_name,
        "robust_run_name": arguments.robust_run_name,
        "learnability_run_name": arguments.learnability_run_name,
        "quality_run_name": arguments.quality_run_name,
        "spatial_run_name": arguments.spatial_run_name,
        "spatial_quality_mode": arguments.spatial_quality_mode,
        "dataset_config": str(arguments.dataset_config.resolve())
        if arguments.dataset_config
        else None,
        "dataset_paths": str(arguments.dataset_paths.resolve())
        if arguments.dataset_paths
        else None,
        "output_root": str(arguments.output_root.resolve())
        if arguments.output_root
        else None,
        "completion_paths": [str(path.resolve()) for path in arguments.completion_path or []],
        "workers": arguments.workers,
        "maximum_in_flight": arguments.maximum_in_flight,
        "depends_on": list(arguments.depends_on or []),
        "max_attempts": arguments.max_attempts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="annotation-reprojection-queue")
    parser.add_argument("--queue-file", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add")
    add.add_argument("--project", required=True)
    add.add_argument("--action", choices=TASK_ACTIONS, required=True)
    add.add_argument("--run-name", default="annotation_reprojection_v1")
    add.add_argument("--robust-run-name", default="annotation_reprojection_robust_v1")
    add.add_argument("--learnability-run-name", default="annotation_reprojection_learnability_v1")
    add.add_argument("--quality-run-name", default="annotation_reprojection_quality_v1")
    add.add_argument("--spatial-run-name", default="annotation_reprojection_spatial_v1")
    add.add_argument("--spatial-quality-mode", choices=("enforce", "audit", "off"), default="audit")
    add.add_argument("--depends-on", action="append")
    add.add_argument("--max-attempts", type=int, default=3)
    add.add_argument("--dataset-config", type=Path)
    add.add_argument("--dataset-paths", type=Path)
    add.add_argument("--output-root", type=Path)
    add.add_argument("--completion-path", type=Path, action="append")
    add.add_argument("--workers", type=int)
    add.add_argument("--maximum-in-flight", type=int)
    run = commands.add_parser("run")
    run.add_argument("--wait-for-pid", type=int)
    run.add_argument("--poll-seconds", type=float, default=2.0)
    commands.add_parser("status")
    commands.add_parser("retry-failed")
    commands.add_parser("reconcile")
    commands.add_parser("remove-exports")
    commands.add_parser("stop")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    root = repository_root()
    queue_path = arguments.queue_file or root / "logs" / "durable_queue.json"
    queue = DurableQueue(queue_path)
    if arguments.command == "add":
        if arguments.action in DATASET_ACTIONS:
            for name, path in (
                ("dataset-config", arguments.dataset_config),
                ("dataset-paths", arguments.dataset_paths),
            ):
                if path is None or not path.resolve().is_file():
                    raise FileNotFoundError(f"{name} is missing: {path}")
            if arguments.action == "construct-dataset" and arguments.output_root is None:
                raise ValueError("construct-dataset requires --output-root")
            if arguments.action != "construct-dataset" and not arguments.completion_path:
                raise ValueError(f"{arguments.action} requires --completion-path")
        else:
            _paths_configuration(root, arguments.project)
        task_id, added = queue.add_task(_base_task(arguments))
        print(json.dumps({"task_id": task_id, "added": added}, indent=2))
        return 0
    if arguments.command == "status":
        print(json.dumps(queue.read(), indent=2, sort_keys=True))
        return 0
    if arguments.command == "retry-failed":
        print(json.dumps({"retried": queue.retry_failed()}, indent=2))
        return 0
    if arguments.command == "reconcile":
        print(
            json.dumps(
                {"reconciled_task_ids": reconcile_completed_tasks(queue, root)},
                indent=2,
            )
        )
        return 0
    if arguments.command == "remove-exports":
        print(
            json.dumps(
                {"removed_task_ids": remove_pending_export_tasks(queue)},
                indent=2,
            )
        )
        return 0
    if arguments.command == "stop":
        queue.mutate(lambda value: value["runner"].update(stop_requested=True))
        print(json.dumps({"stop_requested": True}, indent=2))
        return 0
    return run_queue(
        queue,
        root=root,
        wait_for_pid=arguments.wait_for_pid,
        poll_seconds=arguments.poll_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
