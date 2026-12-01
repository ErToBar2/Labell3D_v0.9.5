from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Any

import yaml

from .hashing import canonical_json_sha256

# Module parameters. Explicit configuration overrides take precedence.
CONFIG_DEFAULT_MUST_EXIST = True
CONFIG_DEFAULT_PRODUCTION_INPUTS_COMPLETE = False
CONFIG_DEFAULT_EXPLICIT_INPUT_FILES = False



class ConfigurationError(ValueError):
    pass


def repository_root() -> Path:
    override = os.environ.get("ANNOTATION_REPROJECTION_ROOT")
    candidates = [
        Path(override) if override else None,
        Path(__file__).resolve().parents[2],
        Path(sys.executable).resolve().parents[2],
        Path.cwd(),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        resolved = candidate.resolve(strict=False)
        if (resolved / "configs").is_dir() and (
            resolved / "pyproject.toml"
        ).is_file():
            return resolved
    raise ConfigurationError(
        "AnnotationReprojection repository root could not be located; set "
        "ANNOTATION_REPROJECTION_ROOT"
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigurationError(f"configuration file is missing: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"configuration file is invalid: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigurationError(f"configuration root must be an object: {path}")
    return value


def relocated_path(candidate: Path) -> Path:
    manifest = os.environ.get("LABELL3D_RELOCATIONS")
    if not manifest:
        return candidate
    import json
    path = Path(manifest)
    rules = json.loads(path.read_text(encoding="utf-8"))["rules"]
    source = str(candidate).replace("\\", "/")
    for rule in sorted(rules, key=lambda item: len(item["from"]), reverse=True):
        old = rule["from"].replace("\\", "/").rstrip("/")
        if source.casefold() == old.casefold() or source.casefold().startswith(old.casefold() + "/"):
            return (path.parent / rule["to"] / source[len(old):].lstrip("/")).resolve()
    return candidate


def _resolved_path(
    value: Any,
    key: str,
    *,
    base_dir: Path,
    must_exist: bool = CONFIG_DEFAULT_MUST_EXIST,
) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{key} must be a non-empty path")
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    try:
        return relocated_path(candidate).resolve(strict=must_exist)
    except FileNotFoundError as exc:
        raise ConfigurationError(f"{key} does not exist: {candidate}") from exc


def _casefold_parts(path: Path) -> tuple[str, ...]:
    return tuple(part.casefold() for part in path.resolve(strict=False).parts)


def is_within(path: Path, root: Path) -> bool:
    child = _casefold_parts(path)
    parent = _casefold_parts(root)
    return len(child) >= len(parent) and child[: len(parent)] == parent


@dataclass(frozen=True)
class LocalPaths:
    mapping_gt_root: Path
    camera_csv: Path
    image_root: Path
    mesh_obj: Path
    run_root: Path
    cache_root: Path
    production_inputs_complete: bool
    output_root: Path | None = None
    explicit_input_files: bool = False

    @property
    def allowed_output_root(self) -> Path:
        """Return the only tree in which generated data may be written."""

        return (self.output_root or repository_root()).resolve(strict=False)

    def validate_write_target(self, target: Path) -> Path:
        resolved = target.resolve(strict=False)
        allowed_root = self.allowed_output_root
        if not is_within(resolved, allowed_root):
            raise ConfigurationError(
                "write escapes configured AnnotationReprojection output root: "
                f"{resolved}"
            )
        if not (is_within(resolved, self.run_root) or is_within(resolved, self.cache_root)):
            raise ConfigurationError(f"write is outside run/cache roots: {resolved}")
        for protected in (
            self.mapping_gt_root,
            self.camera_csv if self.explicit_input_files else self.camera_csv.parent,
            self.image_root,
            self.mesh_obj if self.explicit_input_files else self.mesh_obj.parent,
        ):
            if is_within(resolved, protected) or is_within(protected, resolved):
                raise ConfigurationError(f"write overlaps protected input: {resolved}")
        return resolved


@dataclass(frozen=True)
class LoadedConfiguration:
    paths: LocalPaths
    pipeline: dict[str, Any]
    policy: dict[str, Any]
    identity: str


def load_configuration(
    paths_file: Path | None = None,
    pipeline_file: Path | None = None,
    policy_file: Path | None = None,
) -> LoadedConfiguration:
    root = repository_root()
    paths_file = paths_file or root / "configs" / "paths.local.yaml"
    pipeline_file = pipeline_file or root / "configs" / "pipeline.yaml"
    policy_file = policy_file or root / "configs" / "review_policy.yaml"
    paths_data = _load_yaml(paths_file)
    pipeline = _load_yaml(pipeline_file)
    policy = _load_yaml(policy_file)

    configured_output_root = paths_data.get("output_root")
    output_root = (
        _resolved_path(
            configured_output_root,
            "output_root",
            base_dir=paths_file.parent,
            must_exist=False,
        )
        if configured_output_root is not None
        else root
    )
    paths = LocalPaths(
        mapping_gt_root=_resolved_path(
            paths_data.get("mapping_gt_root"), "mapping_gt_root", base_dir=paths_file.parent
        ),
        camera_csv=_resolved_path(
            paths_data.get("camera_csv"), "camera_csv", base_dir=paths_file.parent
        ),
        image_root=_resolved_path(
            paths_data.get("image_root"), "image_root", base_dir=paths_file.parent
        ),
        mesh_obj=_resolved_path(
            paths_data.get("mesh_obj"), "mesh_obj", base_dir=paths_file.parent
        ),
        run_root=_resolved_path(
            paths_data.get("run_root"), "run_root", base_dir=paths_file.parent,
            must_exist=False,
        ),
        cache_root=_resolved_path(
            paths_data.get("cache_root"), "cache_root", base_dir=paths_file.parent,
            must_exist=False,
        ),
        production_inputs_complete=bool(paths_data.get("production_inputs_complete", CONFIG_DEFAULT_PRODUCTION_INPUTS_COMPLETE)),
        output_root=output_root,
        explicit_input_files=bool(paths_data.get("explicit_input_files", CONFIG_DEFAULT_EXPLICIT_INPUT_FILES)),
    )
    if not is_within(paths.run_root, output_root) or not is_within(
        paths.cache_root, output_root
    ):
        raise ConfigurationError(
            "run_root and cache_root must remain inside the configured "
            "AnnotationReprojection output_root"
        )
    for protected in (
        paths.mapping_gt_root,
        paths.camera_csv if paths.explicit_input_files else paths.camera_csv.parent,
        paths.image_root,
        paths.mesh_obj if paths.explicit_input_files else paths.mesh_obj.parent,
    ):
        if not paths.explicit_input_files and (is_within(output_root, protected) or is_within(protected, output_root)):
            raise ConfigurationError(
                "output_root overlaps protected input tree: "
                f"{output_root} <-> {protected}"
            )
    paths.validate_write_target(paths.run_root)
    paths.validate_write_target(paths.cache_root)
    factor = float(pipeline.get("label_enlargement_factor", 1.0))
    if factor != 1.0:
        raise ConfigurationError("AnnotationReprojection labels must use factor 1.0")
    if pipeline.get("class_ids") != [0]:
        raise ConfigurationError(
            "initial AnnotationReprojection scope must contain class 0 only"
        )
    # Fast-engine settings are intentionally excluded from the legacy identity.
    # This keeps an active/resumable V1 run valid while V2 is developed beside it.
    legacy_pipeline = {key: value for key, value in pipeline.items() if key != "fast_engine"}
    identity = canonical_json_sha256(
        {
            "paths": {
                "mapping_gt_root": str(paths.mapping_gt_root),
                "camera_csv": str(paths.camera_csv),
                "image_root": str(paths.image_root),
                "mesh_obj": str(paths.mesh_obj),
            },
            "pipeline": legacy_pipeline,
        }
    )
    return LoadedConfiguration(paths=paths, pipeline=pipeline, policy=policy, identity=identity)
