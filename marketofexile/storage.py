"""Layout of the raw archive: data/raw/YYYY/MM/DD/<change_id>.json.gz"""
from __future__ import annotations

import gzip
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


def raw_path(raw_dir: Path, change_id: int) -> Path:
    dt = datetime.fromtimestamp(change_id, tz=timezone.utc)
    return raw_dir / f"{dt:%Y}" / f"{dt:%m}" / f"{dt:%d}" / f"{change_id}.json.gz"


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_raw(raw_dir: Path, change_id: int, body: bytes) -> Path:
    """Store the response body exactly as received, gzipped."""
    path = raw_path(raw_dir, change_id)
    atomic_write_bytes(path, gzip.compress(body, compresslevel=6))
    return path


def read_raw(path: Path) -> dict:
    with gzip.open(path, "rb") as f:
        return json.loads(f.read())


def iter_raw_files(raw_dir: Path) -> Iterator[tuple[int, Path]]:
    """Yield (change_id, path) in time order."""
    files = []
    for p in raw_dir.glob("*/*/*/*.json.gz"):
        try:
            files.append((int(p.name.split(".")[0]), p))
        except ValueError:
            continue
    files.sort()
    yield from files
