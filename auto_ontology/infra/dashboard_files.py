# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The results of the dashboard's tiles, as files, one set per member.

A tile's row is in RonDB (``dashboard_tiles``: its title, its query, how it
is charted, where it came from) and is shared by the members who may chat.
What its query returned is each member's own: a member's refresh runs the
query as that member, and its rows are shown to that member alone. They are
files beside the chat files::

    dashboard/<tile id>/<member key>/<UTC microseconds>-<uuid>.json
    dashboard/<tile id>/<member key>/<UTC microseconds>-<uuid>.error.json

the first a result, the second why a refresh kept the result before it. The
member key is the sha256 of the member's username, so that a name never
reads as a path. A member's current result is their newest result; their
newest error counts only when it is newer.

**A file is written once.** A refresh writes a new file, under a temporary
name in the member's directory and renamed; the files it replaces are
removed after that. A path is never written again: a HopsFS mount keeps the
size of a path it has read (:mod:`auto_ontology.store.files`). A tile is
removed with its directory, every member's results with it.

**The files hold data.** Their directory is the one the chat files are in
(:func:`auto_ontology.hopsworks.ontology_store.chat_files`), in the owner's
home and never the project's copy. Nothing here logs what a file holds.

The app installs its store at start (:func:`install`); the dashboard reaches
it through :func:`files`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

_DASHBOARD = "dashboard"
_TEMPORARY = ".tmp-"
_ERROR = ".error"

_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_TILE_ID = re.compile(_UUID)
#: A file's name without ``.json``: sixteen digits of UTC microseconds, which
#: last until the year 2286, a uuid, and ``.error`` for an error.
_NAME = re.compile(rf"\d{{16}}-{_UUID}(?:{re.escape(_ERROR)})?")

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class DashboardFilesNotInstalledError(RuntimeError):
    """Nothing told this process where the dashboard's results are."""


@dataclass(frozen=True)
class Kept:
    """What a member keeps of a tile: their newest ``result``, and ``error``,
    ``{message, at}`` of their newest refresh that kept it, when that is
    newer. ``names`` are the files they come from, which tell one state of
    the member's results from another."""

    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    names: tuple[str, ...] = ()


def member_key(member: str) -> str:
    """The directory of ``member``'s results under a tile."""
    return hashlib.sha256(member.encode("utf-8")).hexdigest()[:32]


class DashboardFiles:
    """The tiles' results under ``root``, a directory of this machine or of
    a mount, created when the first result is written. Every method may be
    called from any thread.

    ``now`` is the clock a file's name is read from.
    """

    def __init__(
        self, root: Path, now: Callable[[], datetime] = lambda: datetime.now(UTC)
    ) -> None:
        self.root = root
        self._now = now

    def _tile(self, tile_id: str) -> Path:
        # The id is a directory name, and comes from a request.
        if not _TILE_ID.fullmatch(tile_id):
            raise ValueError("a tile id is a uuid")
        return self.root / _DASHBOARD / tile_id

    def _member(self, tile_id: str, member: str) -> Path:
        return self._tile(tile_id) / member_key(member)

    def _write(self, directory: Path, value: dict[str, Any], suffix: str) -> str:
        microseconds = (self._now() - _EPOCH) // timedelta(microseconds=1)
        name = f"{microseconds:016d}-{uuid.uuid4()}{suffix}"
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f"{_TEMPORARY}{uuid.uuid4().hex}"
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        os.rename(temporary, directory / f"{name}.json")
        return name

    def write_result(self, tile_id: str, member: str, result: dict[str, Any]) -> str:
        """Keep ``result``, JSON-ready values, as ``member``'s newest result
        of the tile and return its name. It is kept once this returns.

        Raises ``ValueError`` for an id that is not a uuid, and what the
        file system raises; a temporary file may then be left in the
        member's directory, which nothing takes for a result.
        """
        return self._write(self._member(tile_id, member), result, "")

    def write_error(self, tile_id: str, member: str, message: str) -> str:
        """Keep that ``member``'s refresh of the tile, now, kept their result
        because ``message``; return its name. Raises as :meth:`write_result`."""
        at = self._now().isoformat()
        error = {"message": message, "at": at}
        return self._write(self._member(tile_id, member), error, _ERROR)

    def kept(self, tile_id: str, member: str) -> Kept:
        """What ``member`` keeps of the tile; nothing when the tile was
        removed or the member never ran it.

        Raises ``ValueError`` for an id that is not a uuid, and what reading
        a file raises.
        """
        directory = self._member(tile_id, member)
        try:
            found = sorted(
                stem
                for entry in os.listdir(directory)
                if entry.endswith(".json")
                and _NAME.fullmatch(stem := entry.removesuffix(".json"))
            )
        except FileNotFoundError:
            return Kept()
        results = [name for name in found if not name.endswith(_ERROR)]
        errors = [name for name in found if name.endswith(_ERROR)]
        result_name = results[-1] if results else None
        error_name = errors[-1] if errors else None
        if error_name is not None and result_name is not None:
            if error_name.removesuffix(_ERROR) < result_name:
                error_name = None
        return Kept(
            result=self._read(directory, result_name),
            error=self._read(directory, error_name),
            names=tuple(name for name in (result_name, error_name) if name),
        )

    @staticmethod
    def _read(directory: Path, name: str | None) -> dict[str, Any] | None:
        if name is None:
            return None
        try:
            text = (directory / f"{name}.json").read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        return json.loads(text)

    def keep_only(self, tile_id: str, member: str, names: Collection[str]) -> None:
        """Delete ``member``'s results and errors of the tile other than
        ``names``: those a refresh replaced. A temporary file is left alone,
        since a write may be under way.

        Raises ``ValueError`` for an id that is not a uuid.
        """
        directory = self._member(tile_id, member)
        try:
            found = os.listdir(directory)
        except FileNotFoundError:
            return
        for entry in found:
            stem = entry.removesuffix(".json")
            if entry.endswith(".json") and _NAME.fullmatch(stem) and stem not in names:
                try:
                    os.unlink(directory / entry)
                except FileNotFoundError:
                    pass

    def remove_tile(self, tile_id: str) -> None:
        """Delete every member's results of the tile; nothing when it has
        none.

        Raises ``ValueError`` for an id that is not a uuid.
        """
        try:
            shutil.rmtree(self._tile(tile_id))
        except FileNotFoundError:
            pass


_installed: DashboardFiles | None = None


def install(files: DashboardFiles | None) -> None:
    """Make ``files`` this process's dashboard results; ``None`` removes
    them."""
    global _installed
    _installed = files


def files() -> DashboardFiles:
    """This process's dashboard results.

    Raises :class:`DashboardFilesNotInstalledError` before :func:`install`,
    as in a job, which keeps no dashboard.
    """
    if _installed is None:
        raise DashboardFilesNotInstalledError(
            "no dashboard files are installed: the app installs them at start, "
            "and a test asks for the dashboard_directory fixture"
        )
    return _installed
