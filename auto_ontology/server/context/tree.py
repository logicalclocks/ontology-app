# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The files the chat agent reads beside the graph, as it reads them: the
``context/`` and ``views/`` trees of the newest project copy
(:mod:`auto_ontology.store.outline`), which it sees as ``/context/`` and
``/views/``. A copy holds only what every member may read, and is never
written again."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar

from auto_ontology.store import outline, project_copy
from auto_ontology.store.files import CHECKPOINT_PREFIX

TREES = (outline.CONTEXT, outline.VIEWS)
#: Bytes of a file shown; the views of a large ontology stay well under it.
MAX_BYTES = 2_000_000
#: Times the newest copy is read, each time a newer one replaced it meanwhile.
READS = 5

T = TypeVar("T")


class Refused(ValueError):
    """A path outside the two trees."""


def _copies() -> Path:
    from auto_ontology.hopsworks import config, ontology_store

    return ontology_store.project_copy_root(config.load())


def _newest(root: Path | None) -> Path | None:
    found = project_copy.latest(_copies() if root is None else root)
    if found is None or not any((found / tree).is_dir() for tree in TREES):
        return None
    return found


def _of_newest(root: Path | None, take: Callable[[Path | None], T]) -> T:
    """What ``take`` reads of the newest copy, read again when a newer copy
    replaced it meanwhile: the older one is deleted then, and a file already
    gone reads as one that never was."""
    for attempt in range(1, READS + 1):
        copy = _newest(root)
        try:
            found = take(copy)
        except OSError:
            if attempt == READS:
                raise
            continue
        if attempt == READS or _newest(root) == copy:
            return found
    raise AssertionError("unreachable")


def _generation(copy: Path) -> int | None:
    head = copy.name.removeprefix(CHECKPOINT_PREFIX).split("-", 1)[0]
    return int(head) if head.isdigit() else None


def listing(root: Path | None = None) -> dict[str, Any]:
    """``generation``, that of the newest copy holding the trees, and
    ``files``, each with its ``path`` (``context/...`` or ``views/...``) and
    ``size`` in bytes, sorted by path. No generation and no files before such
    a copy is built."""
    return _of_newest(root, _listed)


def _listed(copy: Path | None) -> dict[str, Any]:
    if copy is None:
        return {"generation": None, "files": []}
    files = [
        {"path": found.relative_to(copy).as_posix(), "size": found.stat().st_size}
        for tree in TREES
        if (copy / tree).is_dir()
        for found in (copy / tree).rglob("*")
        if found.is_file()
    ]
    return {
        "generation": _generation(copy),
        "files": sorted(files, key=lambda file: file["path"]),
    }


def read(path: str, root: Path | None = None) -> dict[str, Any] | None:
    """The file at ``path`` in the newest copy: its text as ``body``, cut at
    :data:`MAX_BYTES`, and the copy's ``generation``; ``None`` when there is
    none. Raises :class:`Refused` for a path outside ``context/`` and
    ``views/``."""
    parts = PurePosixPath(path).parts
    if len(parts) < 2 or parts[0] not in TREES or ".." in parts:
        raise Refused(f"{path} is not a file under context/ or views/")

    def taken(copy: Path | None) -> dict[str, Any] | None:
        if copy is None or not (found := copy.joinpath(*parts)).is_file():
            return None
        with found.open("rb") as file:
            body = file.read(MAX_BYTES).decode("utf-8", errors="replace")
        return {"generation": _generation(copy), "body": body}

    return _of_newest(root, taken)
