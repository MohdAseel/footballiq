"""File helpers: gzip JSON, atomic writes, report files and content hashes."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import orjson


def read_json_gz(path: Path) -> Any:
    """Read a gzip-compressed JSON file."""
    with gzip.open(path, "rb") as handle:
        return orjson.loads(handle.read())


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    """Write ``payload`` to ``path`` atomically (temporary file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def write_json_gz(path: Path, payload: bytes) -> int:
    """Compress raw JSON bytes into ``path`` atomically and return the compressed size."""
    compressed = gzip.compress(payload, compresslevel=6, mtime=0)
    write_bytes_atomic(path, compressed)
    return len(compressed)


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    """Write ``data`` as pretty, key-sorted JSON (stable diffs for git-tracked reports)."""
    text = json.dumps(data, indent=2, sort_keys=True, default=_json_default) + "\n"
    write_bytes_atomic(path, text.encode("utf-8"))


def _json_default(value: Any) -> Any:
    """Convert numpy scalars and paths into JSON-serialisable values."""
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable")


def file_digest(path: Path, algorithm: str = "md5", chunk_size: int = 1 << 20) -> str:
    """Return the hex digest of a file's content."""
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
