from __future__ import annotations

import os
import re
import shutil
import tempfile
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .hashing import atomic_write_json

# Sampling and execution defaults.
MESH_CACHE_PARAM_HEADER_COUNTS_ITERATIONS = 32


# Sampling and execution defaults.
MESH_CACHE_PARAM_OPEN_MMAP_MODE = 'r'


# Module parameters. Explicit configuration overrides take precedence.
MESH_CACHE_BUILD_MESH_CACHE_LEN_TOKENS_THRESHOLD = 3



class MeshCacheError(RuntimeError):
    pass


@dataclass(frozen=True)
class MeshCache:
    root: Path
    positions: np.ndarray
    faces: np.ndarray
    texcoords: np.ndarray
    face_texcoords: np.ndarray
    face_material_ids: np.ndarray
    material_names: tuple[str, ...]
    origin_world: np.ndarray
    mesh_sha256: str

    @classmethod
    def open(cls, root: Path, *, mmap_mode: str = MESH_CACHE_PARAM_OPEN_MMAP_MODE) -> "MeshCache":
        import json

        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise MeshCacheError(f"mesh cache manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        arrays = {
            name: np.load(root / file_name, mmap_mode=mmap_mode)
            for name, file_name in manifest["arrays"].items()
        }
        if arrays["faces"].shape[0] != manifest["face_count"]:
            raise MeshCacheError("mesh cache face count does not match manifest")
        return cls(
            root=root,
            positions=arrays["positions"],
            faces=arrays["faces"],
            texcoords=arrays["texcoords"],
            face_texcoords=arrays["face_texcoords"],
            face_material_ids=arrays["face_material_ids"],
            material_names=tuple(manifest["material_names"]),
            origin_world=np.asarray(manifest["origin_world"], dtype=np.float64),
            mesh_sha256=manifest["mesh_sha256"],
        )


_COUNTS = re.compile(r"#\s*(\d+)\s+vertices,\s*(\d+)\s+faces")


def _header_counts(path: Path) -> tuple[int | None, int | None]:
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for _ in range(MESH_CACHE_PARAM_HEADER_COUNTS_ITERATIONS):
            line = stream.readline()
            if not line:
                break
            match = _COUNTS.search(line)
            if match:
                return int(match.group(1)), int(match.group(2))
    return None, None


def _parse_face_token(token: str) -> tuple[int, int]:
    fields = token.split("/")
    vertex = int(fields[0])
    texcoord = int(fields[1]) if len(fields) > 1 and fields[1] else 0
    if vertex <= 0 or texcoord < 0:
        raise MeshCacheError("negative/relative OBJ indices are not supported")
    return vertex - 1, texcoord - 1 if texcoord else np.iinfo(np.uint32).max


def _hash_with_progress(
    path: Path, progress: Callable[[str, int, int], None] | None
) -> str:
    import hashlib

    total = path.stat().st_size
    completed = 0
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(16 * 1024 * 1024):
            digest.update(block)
            completed += len(block)
            if progress:
                progress("hash", completed, total)
    return digest.hexdigest()


def build_mesh_cache(
    mesh_obj: Path,
    target_root: Path,
    *,
    progress: Callable[[str, int, int], None] | None = None,
) -> MeshCache:
    mesh_obj = mesh_obj.resolve(strict=True)
    mesh_hash = _hash_with_progress(mesh_obj, progress)
    final_root = target_root / f"mesh_{mesh_hash[:20]}"
    if final_root.exists():
        opened = MeshCache.open(final_root)
        if opened.mesh_sha256 != mesh_hash:
            raise MeshCacheError("existing mesh cache has a conflicting identity")
        return opened

    expected_vertices, expected_faces = _header_counts(mesh_obj)
    positions = array("d")
    texcoords = array("d")
    faces = array("I")
    face_texcoords = array("I")
    face_materials = array("I")
    material_names: list[str] = []
    material_ids: dict[str, int] = {}
    current_material = 0
    parsed_faces = 0

    with mesh_obj.open("r", encoding="utf-8", errors="strict", buffering=16 * 1024 * 1024) as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.startswith("v "):
                fields = line.split()
                positions.extend((float(fields[1]), float(fields[2]), float(fields[3])))
            elif line.startswith("vt "):
                fields = line.split()
                texcoords.extend((float(fields[1]), float(fields[2])))
            elif line.startswith("usemtl "):
                name = line[7:].strip()
                if name not in material_ids:
                    material_ids[name] = len(material_names)
                    material_names.append(name)
                current_material = material_ids[name]
            elif line.startswith("f "):
                tokens = line.split()[1:]
                if len(tokens) != MESH_CACHE_BUILD_MESH_CACHE_LEN_TOKENS_THRESHOLD:
                    raise MeshCacheError(f"non-triangular OBJ face at line {line_number}")
                parsed = [_parse_face_token(token) for token in tokens]
                faces.extend(item[0] for item in parsed)
                face_texcoords.extend(item[1] for item in parsed)
                face_materials.append(current_material)
                parsed_faces += 1
                if progress and parsed_faces % 100_000 == 0:
                    progress("parse", parsed_faces, expected_faces or parsed_faces)

    vertex_count = len(positions) // 3
    face_count = len(faces) // 3
    if progress:
        progress("parse", face_count, expected_faces or face_count)
    if expected_vertices is not None and vertex_count != expected_vertices:
        raise MeshCacheError(f"OBJ vertex count changed: expected {expected_vertices}, got {vertex_count}")
    if expected_faces is not None and face_count != expected_faces:
        raise MeshCacheError(f"OBJ face count changed: expected {expected_faces}, got {face_count}")

    position_values = np.frombuffer(positions, dtype=np.float64).reshape(-1, 3)
    origin = (position_values.min(axis=0) + position_values.max(axis=0)) * 0.5
    centered = (position_values - origin).astype(np.float32)
    face_values = np.frombuffer(faces, dtype=np.uint32).reshape(-1, 3)
    uv_values = np.frombuffer(texcoords, dtype=np.float64).reshape(-1, 2).astype(np.float32)
    face_uv_values = np.frombuffer(face_texcoords, dtype=np.uint32).reshape(-1, 3)
    material_values = np.frombuffer(face_materials, dtype=np.uint32)

    target_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{final_root.name}.", dir=target_root))
    try:
        np.save(temporary / "positions.npy", centered, allow_pickle=False)
        np.save(temporary / "faces.npy", face_values, allow_pickle=False)
        np.save(temporary / "texcoords.npy", uv_values, allow_pickle=False)
        np.save(temporary / "face_texcoords.npy", face_uv_values, allow_pickle=False)
        np.save(temporary / "face_material_ids.npy", material_values, allow_pickle=False)
        atomic_write_json(
            temporary / "manifest.json",
            {
                "schema_version": "approach3_mesh_cache_v1",
                "mesh_path_provenance": mesh_obj.name,
                "mesh_sha256": mesh_hash,
                "vertex_count": vertex_count,
                "face_count": face_count,
                "texcoord_count": len(uv_values),
                "origin_world": origin.tolist(),
                "material_names": material_names,
                "arrays": {
                    "positions": "positions.npy",
                    "faces": "faces.npy",
                    "texcoords": "texcoords.npy",
                    "face_texcoords": "face_texcoords.npy",
                    "face_material_ids": "face_material_ids.npy",
                },
            },
        )
        os.replace(temporary, final_root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return MeshCache.open(final_root)
