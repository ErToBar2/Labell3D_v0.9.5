from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

# Sampling and execution defaults.
HASHING_PARAM_ATOMIC_WRITE_BYTES_ATTEMPT_ITERATIONS = 12


# Sampling and execution defaults.
HASHING_PARAM_ATOMIC_WRITE_BYTES_NUMERICAL_CONTROL = 0.25
HASHING_PARAM_ATOMIC_WRITE_BYTES_NUMERICAL_CONTROL_2 = 0.005


# Module parameters. Explicit configuration overrides take precedence.
HASHING_DEFAULT_DURABLE = True
HASHING_DEFAULT_CHUNK_SIZE = 1024
HASHING_DEFAULT_CHUNK_SIZE_2 = 8
HASHING_ATOMIC_WRITE_BYTES_ATTEMPT_THRESHOLD = 11



def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = HASHING_DEFAULT_CHUNK_SIZE_2 * HASHING_DEFAULT_CHUNK_SIZE * HASHING_DEFAULT_CHUNK_SIZE) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def atomic_write_bytes(path: Path, data: bytes, *, durable: bool = HASHING_DEFAULT_DURABLE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
        # Windows readers can briefly hold the destination without delete
        # sharing.  Live progress monitors and asynchronous exporters should
        # not be able to abort a healthy run because they happened to open the
        # old state file during this atomic replacement.
        for attempt in range(HASHING_PARAM_ATOMIC_WRITE_BYTES_ATTEMPT_ITERATIONS):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == HASHING_ATOMIC_WRITE_BYTES_ATTEMPT_THRESHOLD:
                    raise
                time.sleep(min(HASHING_PARAM_ATOMIC_WRITE_BYTES_NUMERICAL_CONTROL_2 * (2**attempt), HASHING_PARAM_ATOMIC_WRITE_BYTES_NUMERICAL_CONTROL))
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, canonical_json_bytes(value))
