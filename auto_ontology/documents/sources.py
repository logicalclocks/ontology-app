# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Which files the documents job reads, and which of them changed
(HWORKS-3942 plan D2, D7, D11).

The files of each ``documents`` entry are listed through the dataset API as
the member who runs the job (:class:`DatasetFiles`), a directory with its
subdirectories unless the entry says ``recursive: false``, and each file
belongs to the most specific entry that covers it (:func:`covered`). A file
whose format the reader does not take is left out. A path where the dataset API finds nothing lists no file; any
other error it answers is raised, so that the entry's documents are kept
until it can be listed. A listing keeps only the files and directories
below the entry's path its caller's ``keep`` takes, as the path guard
decides them (:meth:`~auto_ontology.documents.guard.Guard.refusal`), and
does not list a directory it leaves out.

Whether a file changed is decided without reading it where that is safe
(:func:`decide`): when the directory's sync keeps an index feature group
(the DLT files mode or the SharePoint sync, :class:`IndexHashes`), by the
index's content hash; otherwise by its size and modification time against
the documents row, and when those differ, by the SHA-256 of its bytes. A row
made by an older splitter (:data:`SPLIT_VERSION`), or with another language
or other role addresses than its entry gives now (:func:`split_version`), is
read again. A file larger than the largest read is refused from its listing
before it is downloaded, and while it is downloaded when the listing's size
is missing or stale (:meth:`Files.read`).
"""

from __future__ import annotations

import hashlib
import logging
import posixpath
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from typing import Any, Protocol

from auto_ontology.documents.guard import Guard, PathRefused
from auto_ontology.documents.model import key, rejected_at, too_large
from auto_ontology.documents.reader import MAX_BYTES, format_of
from auto_ontology.documents.store import DocumentRow, same_modified
from auto_ontology.hopsworks.config import DocumentsEntry

logger = logging.getLogger(__name__)

#: The version of the reader, splitter and redaction a documents row's
#: passages were made with; a row of another version is read again. 2 keeps
#: role e-mail addresses.
SPLIT_VERSION = 2

#: Listing page size of the dataset API.
_PAGE = 1000
#: Bytes a download reads at a time, and so by how much it may pass the
#: largest file read before it stops.
DOWNLOAD_CHUNK = 1024 * 1024
#: The dataset API's error codes for a path that holds nothing, answered with
#: 400 or 404 (``RESTCodes.DatasetErrorCode``): no such dataset, no such
#: path in it, no such file.
_NOT_THERE = {"110011", "110018", "110008"}
#: The columns both sync indexes have (the DLT files mode and the SharePoint
#: sync), by which an index feature group is told from the others.
_INDEX_COLUMNS = {"file_id", "hopsfs_path", "content_hash"}


@dataclass(frozen=True)
class FileInfo:
    """A file of the project: its project-relative path, size in bytes and
    modification time; ``directory`` for a directory of a one-level listing
    (:meth:`DatasetFiles.children`)."""

    path: str
    size: int
    modified: datetime | None
    directory: bool = False


#: Whether a listing keeps a file or directory it found below its path.
Keep = Callable[[FileInfo], bool]


class Files(Protocol):
    def list(
        self,
        path: str,
        recursive: bool = True,
        limit: int | None = None,
        keep: Keep | None = None,
    ) -> list[FileInfo]:
        """The files at ``path``, a file or a directory read with its
        subdirectories unless not ``recursive``; none when nothing is
        there. With ``limit``, at most one file more than it, which says the
        listing was cut. With ``keep``, only the files and directories below
        ``path`` it takes, asked before a file is counted against ``limit``
        and before a directory is listed. Raises when it cannot be
        listed."""
        ...

    def read(self, path: str, max_bytes: int = MAX_BYTES) -> bytes:
        """The bytes of the file at ``path``. Raises :class:`DocumentError`
        for one of more than ``max_bytes`` bytes, before holding much more
        than that."""
        ...


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def relative(path: str, project: str) -> str:
    """``path`` as the dataset API names it, absolute, with a scheme, or
    already project-relative, made project-relative."""
    path = re.sub(r"^[a-z]+://[^/]*", "", str(path))
    prefix = f"/Projects/{project}/"
    if path.startswith(prefix):
        path = path[len(prefix) :]
    return path.strip("/")


def _under(path: str, directory: str) -> str | None:
    """``path`` relative to ``directory``, or ``None`` when it is not in it.
    A file entry covers itself, relative as its own name."""
    if path == directory:
        return posixpath.basename(path)
    if path.startswith(directory + "/"):
        return path[len(directory) + 1 :]
    return None


def _inside(entry: DocumentsEntry, path: str) -> str | None:
    """``path`` relative to ``entry``'s directory, or ``None`` when the entry
    does not reach it: outside it, or in a subdirectory of one that is not
    recursive."""
    inside = _under(path, entry.path)
    if inside is None or (not entry.recursive and "/" in inside):
        return None
    return inside


def _matches(entry: DocumentsEntry, inside: str) -> bool:
    if entry.include and not any(fnmatchcase(inside, p) for p in entry.include):
        return False
    return not any(fnmatchcase(inside, p) for p in entry.exclude)


def selects(entry: DocumentsEntry, path: str) -> bool:
    """Whether ``entry`` reaches the file at ``path`` and its ``include`` and
    ``exclude`` let it in, whatever its format."""
    inside = _inside(entry, path)
    return inside is not None and _matches(entry, inside)


def covered(
    listings: Sequence[tuple[DocumentsEntry, Sequence[FileInfo]]],
) -> dict[str, tuple[FileInfo, DocumentsEntry]]:
    """Each readable file of the entries' listings, by path, with the entry
    it belongs to: of the entries whose path holds it and whose ``include``
    and ``exclude`` let it in, the one with the longest path."""
    found: dict[str, tuple[FileInfo, DocumentsEntry]] = {}
    for entry, files in listings:
        for info in files:
            if format_of(info.path) is None or not selects(entry, info.path):
                continue
            before = found.get(info.path)
            if before is None or len(entry.path) > len(before[1].path):
                found[info.path] = (info, entry)
    return found


def entry_of(path: str, entries: Iterable[DocumentsEntry]) -> DocumentsEntry | None:
    """The entry the file at ``path`` belongs to, as :func:`covered` decides
    it; ``None`` when no entry covers it."""
    found = None
    for entry in entries:
        if not selects(entry, path):
            continue
        if found is None or len(entry.path) > len(found.path):
            found = entry
    return found


def guarded(path: str, entries: Iterable[DocumentsEntry], guard: Guard) -> str | None:
    """Why a stored document at ``path`` may not be read or shown now: the
    guard refuses the entry it belongs to (:func:`entry_of`), or the path
    itself; ``None`` when it may. One no entry covers is judged by its path
    alone. A row outlives a listing that failed, so the listing's own
    checks may never have seen it under the guard as it is now."""
    owner = entry_of(path, entries)
    if owner is not None:
        try:
            guard.entry(owner.path, owner.recursive)
        except PathRefused as refused:
            return f"its entry {owner.path} is refused: {refused}"
    return guard.refusal(path)


def owned(path: str, entries: Iterable[DocumentsEntry]) -> bool:
    """Whether one of ``entries`` reaches ``path``."""
    return any(_inside(entry, path) is not None for entry in entries)


def split_version(entry: DocumentsEntry) -> int:
    """What a documents row records its passages were made with, so that a
    row made otherwise is read again: :data:`SPLIT_VERSION`, and, when
    ``entry`` sets them, its language and role addresses, which the
    passages' language and redaction follow."""
    if not entry.language and not entry.role_addresses:
        return SPLIT_VERSION
    made = key(
        str(SPLIT_VERSION), entry.language or "", *sorted(set(entry.role_addresses))
    )
    # 28 bits of the key with the 29th set: an int column, above every
    # SPLIT_VERSION.
    return (1 << 28) | int(made[:7], 16)


@dataclass(frozen=True)
class Decision:
    """Whether a file is read: ``read`` when it is new or changed,
    ``unchanged`` otherwise. ``data`` and ``content_hash`` are set when the
    file was downloaded to tell."""

    action: str
    data: bytes | None = None
    content_hash: str = ""


def decide(
    info: FileInfo,
    row: DocumentRow | None,
    files: Files,
    *,
    index_hash: str | None = None,
    version: int = SPLIT_VERSION,
    max_bytes: int = MAX_BYTES,
) -> Decision:
    """Whether the file ``info`` changed since ``row`` was written, was
    made with another ``version`` (:func:`split_version`), or was refused
    for its size under a smaller ``max_bytes``. Raises
    :class:`DocumentError` for a file larger than ``max_bytes`` as its
    listing tells, without downloading it, and what ``files.read`` raises."""
    refused_at = rejected_at(row.error) if row is not None else None
    current = (
        row is not None
        and row.split_version == version
        and (refused_at is None or refused_at >= max_bytes)
    )
    if current and index_hash:
        if row.source_hash == index_hash:
            return Decision("unchanged")
    elif (
        current
        and row.size_bytes == info.size
        and same_modified(row.modified_at, info.modified)
    ):
        return Decision("unchanged")
    if info.size > max_bytes:
        raise too_large(max_bytes, info.size)
    data = files.read(info.path, max_bytes)
    digest = sha256(data)
    if current and row.content_hash == digest:
        return Decision("unchanged", data, digest)
    return Decision("read", data, digest)


# region Hopsworks


def _time(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, int | float):
        return datetime.fromtimestamp(value / 1000, UTC)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class DatasetFiles:
    """The project's files through its dataset API, as the member the
    process is logged in as.

    It sends the requests ``DatasetApi.list`` and ``DatasetApi.download``
    send, through the client they use, for what those calls leave out: a
    listing's sizes and times, and a download without a progress bar that
    stops once it passes the largest file read.
    """

    def __init__(self, project: Any = None) -> None:
        if project is None:
            from auto_ontology.hopsworks.client import login

            project = login()
        self._project = project

    def _client(self) -> Any:
        from hopsworks_common import client

        return client._get_instance()

    def _info(self, attributes: dict[str, Any]) -> FileInfo:
        return FileInfo(
            relative(attributes["path"], self._project.name),
            int(attributes.get("size") or 0),
            _time(attributes.get("modificationTime")),
            bool(attributes.get("dir")),
        )

    def _get(
        self, path: str, query: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """The dataset API's answer for ``path``; ``None`` when it says
        nothing is there, the one answer that removes documents."""
        client = self._client()
        try:
            answer = client._send_request(
                "GET", ["project", client._project_id, "dataset", path], query
            )
        except Exception as error:
            if _not_there(error):
                return None
            raise
        if not isinstance(answer, dict):
            raise ValueError(f"the dataset API answered {answer!r} for {path}")
        return answer

    def children(
        self, path: str, offset: int = 0, limit: int = _PAGE
    ) -> tuple[list[FileInfo], int] | None:
        """One page of the files and directories in the directory ``path``,
        each with ``directory`` set for a directory, and how many it holds;
        ``None`` when nothing is there."""
        page = self._get(
            path,
            {
                "action": "listing",
                "offset": offset,
                "limit": limit,
                "sort_by": "ID:asc",
                "expand": "inodes",
            },
        )
        if page is None:
            return None
        items = [
            self._info(item.get("attributes") or {}) for item in page.get("items") or ()
        ]
        return items, int(page.get("count") or 0)

    def stat(self, path: str) -> FileInfo | None:
        """The file or directory at ``path``, with ``directory`` set for a
        directory; ``None`` when nothing is there."""
        own = self._get(path)
        if own is None:
            return None
        return self._info({**(own.get("attributes") or {}), "path": path})

    def list(
        self,
        path: str,
        recursive: bool = True,
        limit: int | None = None,
        keep: Keep | None = None,
    ) -> list[FileInfo]:
        """As :meth:`Files.list` says; with ``limit``, no page is asked for
        once a file past it was listed."""
        own = self.stat(path)
        if own is None:
            return []
        if not own.directory:
            return [own]
        found: list[FileInfo] = []
        directories = [path]
        while directories and not _cut(found, limit):
            directory = directories.pop()
            offset = 0
            while not _cut(found, limit):
                page = self.children(directory, offset, _PAGE)
                if page is None:
                    break
                items, count = page
                for info in items:
                    if info.directory and not recursive:
                        continue
                    if keep is not None and not keep(info):
                        continue
                    if info.directory:
                        directories.append(info.path)
                    else:
                        found.append(info)
                offset += len(items)
                if not items or offset >= count:
                    break
        found.sort(key=lambda info: info.path)
        return found if limit is None else found[: limit + 1]

    def read(self, path: str, max_bytes: int = MAX_BYTES) -> bytes:
        client = self._client()
        data = bytearray()
        with client._send_request(
            "GET",
            ["project", client._project_id, "dataset", "download", "with_auth", path],
            query_params={"type": "DATASET"},
            stream=True,
        ) as response:
            for chunk in response.iter_content(DOWNLOAD_CHUNK):
                data += chunk
                if len(data) > max_bytes:
                    raise too_large(max_bytes)
        return bytes(data)


def _cut(found: Sequence[FileInfo], limit: int | None) -> bool:
    return limit is not None and len(found) > limit


def _not_there(error: Exception) -> bool:
    """Whether the client's ``error`` is the dataset API saying nothing is
    at the path asked."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    return status in (400, 404) and str(getattr(error, "error_code", "")) in _NOT_THERE


class IndexHashes:
    """The content hashes the sync index feature groups of the feature
    store hold, by project-relative path: every group with the index
    columns, its newest version, read offline. A group that cannot be read
    is logged and left out, and its files are hashed by the job."""

    def __init__(self, feature_store: Any, project: str) -> None:
        self._feature_store = feature_store
        self._project = project

    def hashes(self, directories: Sequence[str]) -> dict[str, str]:
        newest: dict[str, Any] = {}
        for group in self._feature_store.get_feature_groups() or ():
            names = {feature.name for feature in getattr(group, "features", ())}
            if not _INDEX_COLUMNS <= names:
                continue
            if group.name not in newest or group.version > newest[group.name].version:
                newest[group.name] = group
        found: dict[str, str] = {}
        for group in newest.values():
            try:
                frame = group.select(["hopsfs_path", "content_hash"]).read(
                    dataframe_type="pandas"
                )
            except Exception:
                logger.exception("Could not read the index %s", group.name)
                continue
            for record in frame.to_dict("records"):
                path = relative(record.get("hopsfs_path") or "", self._project)
                value = record.get("content_hash")
                if (
                    path
                    and value
                    and any(
                        _under(path, directory) is not None for directory in directories
                    )
                ):
                    found[path] = str(value)
        return found


# endregion
