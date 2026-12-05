# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Adding documents from the app: the project's files, what a selection of
them makes, what the system's fast model says they are, and ``ontology.yaml``'s
``documents`` entries, with the documents job that reads them.

Every file is listed and read as the app's login, the system's owner, and
every path goes through the path guard
(:mod:`auto_ontology.documents.guard`) first: 403 with the reason for a path
written otherwise than as the project's datasets name it, in another
member's home, or in the system's own directory or the directories in it
that hold what it serves. A file or directory a directory's listing finds
that the guard refuses is left out of what the listing counts, samples
and offers, and a directory left out is not listed. A directory's listing
stops at :data:`~auto_ontology.documents.estimate.MAX_FILES` files and says
so. An ``include`` or ``exclude`` pattern is refused 422, as written, by
the rules of :func:`~auto_ontology.hopsworks.config.pattern_problem`, one
that starts or ends with whitespace among them.

The entries are read by every member who reads the catalog, each with the
documents it owns and, for an entry that can be listed, the files it
selects that the documents job has not read yet (``new``) or that changed
since (``changed``, by size or modification time, as the job first tells).
Changing them, and starting the job, is a Data owner's (``document:manage``):
the owner's job reads what is added, with the system's models. An entry is
written into ``ontology.yaml`` under its lock
(:mod:`~auto_ontology.hopsworks.ontology_yaml`), 409 while the file keeps
changing, 422 for one its contract refuses; the documents job is then
created from the ingest job when the system has none
(:func:`~auto_ontology.hopsworks.jobs.documents_job`) and started. A job
under the documents job's name that is not this system's is refused 409,
before anything is written, and never started. One whose default
arguments, or the ingest job's it is made of, do not name one
``ontology.yaml`` with ``--config`` is neither made, set up nor started,
and the answer's ``job.error`` says why.

Each route is plain ``def``: FastAPI runs it on a worker thread, away from
the event loop, as the dataset and jobs API calls block.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from auto_ontology.documents.classify import (
    MAX_PATHS,
    Parser,
    PatternsRefused,
    classify,
    default_ask,
    patterns,
    samples,
)
from auto_ontology.documents.estimate import MAX_FILES, count
from auto_ontology.documents.guard import USERS, Guard, PathRefused, configured
from auto_ontology.documents.reader import format_of
from auto_ontology.documents.sources import DatasetFiles, FileInfo, entry_of, selects
from auto_ontology.documents.store import same_modified
from auto_ontology.hopsworks.config import (
    ConfigError,
    DocumentsEntry,
    kinds_problem,
    pattern_problem,
)

logger = logging.getLogger(__name__)

router = APIRouter()

#: Items of a directory listed in one page.
PAGE = 1000

_ask = default_ask
_parser = Parser


def _files() -> Any:
    return DatasetFiles()


def _guard() -> Guard:
    return configured()


def _rows() -> dict[str, Any] | None:
    """The documents job's rows by document id; ``None`` when the documents
    feature group cannot be read."""
    from auto_ontology.server.documents import router as documents

    store = documents._store()
    if store is None:
        return None
    try:
        return store.documents()
    except Exception:
        logger.warning("Cannot read the documents feature group", exc_info=True)
        return None


def _config() -> Any:
    from auto_ontology.hopsworks.config import current

    return current()


# region Models


class ProjectFile(BaseModel):
    path: str
    name: str
    dir: bool
    size: int
    modified: datetime | None = None


class ProjectFileList(BaseModel):
    data: list[ProjectFile]
    #: How many items the guard shows; ``None`` when the listing was not
    #: read to its end.
    count: int | None
    #: Whether the guard shows items after this page.
    has_more: bool


class Selection(BaseModel):
    """A file, or a directory with its subdirectories unless not
    ``recursive``, and the shell patterns matched against a file's path
    below it, where ``*`` also matches ``/``."""

    path: str
    recursive: bool = True
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)


class FileCount(BaseModel):
    """What a selection takes, as
    :class:`~auto_ontology.documents.estimate.Count` says."""

    path: str
    files: int
    matched: int
    readable: int
    bytes: int
    passages_estimate: int
    by_extension: dict[str, int]
    matched_sample: list[str]
    left_out_sample: list[str]
    truncated: bool


class FileCountResponse(BaseModel):
    data: FileCount


class ClassifyBody(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=MAX_PATHS)
    #: False sends the model each file's name and path only.
    read_text: bool = True


class FileClass(BaseModel):
    path: str
    kinds: list[str]
    reason: str


class FileClassList(BaseModel):
    data: list[FileClass]


class PatternsBody(BaseModel):
    path: str
    recursive: bool = True
    request: str = Field(min_length=1, max_length=500)


class FilePatterns(BaseModel):
    include: list[str]
    exclude: list[str]
    explanation: str
    count: FileCount


class FilePatternsResponse(BaseModel):
    data: FilePatterns


class EntryBody(BaseModel):
    """A ``documents`` entry of ``ontology.yaml``."""

    path: str
    kinds: list[str]
    recursive: bool = True
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    scan: bool = False
    language: str | None = None
    role_addresses: list[str] = Field(default_factory=list)


class EntriesBody(BaseModel):
    """Entries to add, each in place of one of its path; ``run`` starts the
    documents job once they are written."""

    entries: list[EntryBody] = Field(min_length=1, max_length=MAX_PATHS)
    run: bool = True


class AvailableFile(BaseModel):
    path: str
    size: int
    modified: datetime | None = None
    #: ``new`` or ``changed``.
    change: str


class EntryView(EntryBody):
    """An entry, the ids of the documents it owns that the path guard
    lets the app read, and, for one that could be listed, the files it
    selects that the documents job reads on its next run; ``files`` counts
    what was listed, null when it could not be (``error`` says why). An
    entry the guard refuses has no document."""

    document_ids: list[str] = Field(default_factory=list)
    available: list[AvailableFile] = Field(default_factory=list)
    files: int | None = None
    truncated: bool = False
    error: str | None = None


class DocumentsJobView(BaseModel):
    """The system's documents job: whether it exists, whether the request
    created and started it, its quartz schedule and next run (null when it
    is not scheduled), and why it could not be made or started."""

    name: str
    exists: bool
    created: bool = False
    started: bool = False
    schedule: str | None = None
    next_run: datetime | None = None
    error: str | None = None


class EntryList(BaseModel):
    data: list[EntryView]
    job: DocumentsJobView


class EntriesWritten(BaseModel):
    data: list[EntryBody]
    job: DocumentsJobView | None = None


class DocumentsJobStarted(BaseModel):
    job: DocumentsJobView


# endregion


def _refused(error: PathRefused) -> HTTPException:
    return HTTPException(status_code=403, detail=str(error))


def _checked(include: list[str], exclude: list[str], entry: str | None = None) -> None:
    """422 for a pattern of ``include`` or ``exclude`` that
    :func:`~auto_ontology.hopsworks.config.pattern_problem` refuses as
    written; the answer names ``entry``, a path, when given."""
    for key, listed in (("include", include), ("exclude", exclude)):
        for pattern in listed:
            problem = pattern_problem(pattern)
            if problem is not None:
                raise HTTPException(
                    status_code=422,
                    detail=problem
                    if entry is None
                    else f"documents entry {entry!r}: {key}: {problem}",
                )


def _selection(guard: Guard, selected: Selection) -> DocumentsEntry:
    try:
        path = guard.entry(selected.path, selected.recursive)
    except PathRefused as error:
        raise _refused(error) from error
    _checked(selected.include, selected.exclude)
    return DocumentsEntry(
        path,
        ("other",),
        include=tuple(selected.include),
        exclude=tuple(selected.exclude),
        recursive=selected.recursive,
    )


def _listed(guard: Guard, entry: DocumentsEntry) -> list[FileInfo]:
    """``entry``'s listing with at most one file more than
    :data:`~auto_ontology.documents.estimate.MAX_FILES`, of the files and
    directories below its path the guard lets the app read."""
    return _files().list(
        entry.path,
        entry.recursive,
        limit=MAX_FILES,
        keep=lambda info: guard.refusal(info.path) is None,
    )


def _counted(guard: Guard, entry: DocumentsEntry) -> dict[str, Any]:
    return asdict(count(entry, _listed(guard, entry), MAX_FILES))


def _job(**asked: bool) -> dict[str, Any]:
    """The documents job as :func:`~auto_ontology.hopsworks.jobs.documents_job`
    leaves it; 409 for a job under its name that is not this system's."""
    from auto_ontology.hopsworks.jobs import documents_job

    found = documents_job(**asked)
    if found.conflict:
        raise HTTPException(status_code=409, detail=found.error)
    return asdict(found)


def _project_file(info: FileInfo) -> dict[str, Any]:
    return {
        "path": info.path,
        "name": info.path.rsplit("/", 1)[-1],
        "dir": info.directory,
        "size": info.size,
        "modified": info.modified,
    }


def _shown(
    files: Any, guard: Guard, directory: str, offset: int, limit: int
) -> tuple[list[FileInfo], int | None, bool]:
    """Items ``offset`` to ``offset + limit`` of what the guard shows of
    ``directory``, how many it shows, and whether it shows items after
    them. The listing is read only until an item after them is shown, and
    then how many it shows is ``None``: the pages not read may hold items
    the guard hides. 404 for nothing there."""
    shown: list[FileInfo] = []
    read = 0
    while True:
        page = files.children(directory, read, PAGE)
        if page is None:
            if read == 0:
                raise HTTPException(
                    status_code=404, detail=f"Nothing is at {directory}"
                )
            ended = True
            break
        items, total = page
        shown += [info for info in items if guard.listed(directory, info.path)]
        read += len(items)
        ended = not items or read >= total
        if ended or len(shown) > offset + limit:
            break
    more = len(shown) > offset + limit
    return shown[offset : offset + limit], len(shown) if ended else None, more


@router.get("/project-files", response_model=ProjectFileList)
def list_project_files(
    path: str = Query(default="", description="A directory of the project."),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=PAGE),
) -> dict:
    """One page of a directory of the project, as the app's login lists it,
    to choose documents from: files and directories, the project's root
    for an empty path; ``has_more``, whether items follow the page, and
    ``count``, how many it shows, null when the listing stopped before its
    end once it found an item after the page. A path the guard refuses is
    left out of a listing, and ``Users`` lists the owner's home alone. 403
    for such a path, 404 for nothing there."""
    guard = _guard()
    try:
        directory = guard.browsable(path)
    except PathRefused as error:
        raise _refused(error) from error
    files = _files()
    if directory == USERS:
        home = files.stat(guard.owner_home) if guard.owner_home else None
        homes = [] if home is None else [home]
        return {
            "data": [_project_file(info) for info in homes[offset : offset + limit]],
            "count": len(homes),
            "has_more": offset + limit < len(homes),
        }
    shown, total, more = _shown(files, guard, directory, offset, limit)
    return {
        "data": [_project_file(info) for info in shown],
        "count": total,
        "has_more": more,
    }


@router.post("/documents/files/count", response_model=FileCountResponse)
def count_files(body: Selection) -> dict:
    """What the file or directory ``path`` holds of the files a documents
    entry with these ``recursive``, ``include`` and ``exclude`` reads: the
    files listed, those the patterns select, the readable ones among them
    with their bytes and extensions, the passages a first run makes of
    them, estimated from their sizes, and up to 20 paths of what is read
    and of what is left out. A file or directory below ``path`` the path
    guard refuses is left out of all of it. 403 for a guarded path."""
    guard = _guard()
    return {"data": _counted(guard, _selection(guard, body))}


@router.post("/documents/classify", response_model=FileClassList)
def classify_files(body: ClassifyBody) -> dict:
    """What the system's fast model says each file is: ``glossary``,
    ``guide``, both or ``other``, with a short reason. It is sent each
    file's path and, unless ``read_text`` is false, the first 2,000
    characters of its text as the documents job reads it, before personal
    identifiers are removed. A file it did not answer for is left out. 403
    for a guarded path; 409 when the model does not answer."""
    guard = _guard()
    try:
        paths = list(dict.fromkeys(guard.readable(path) for path in body.paths))
    except PathRefused as error:
        raise _refused(error) from error
    found = samples(paths, _files().read, read_text=body.read_text, parser=_parser)
    answer = classify(found, _ask)
    if answer is None:
        raise HTTPException(
            status_code=409,
            detail="The system's fast model did not answer; choose what each "
            "file is yourself",
        )
    return {"data": answer}


@router.post("/documents/patterns", response_model=FilePatternsResponse)
def files_patterns(body: PatternsBody) -> dict:
    """The ``include`` and ``exclude`` patterns the system's fast model
    makes of ``request``, a description in words of which files of the
    directory to read, with what they select. The model is sent the
    description and the paths of up to 500 files below the directory, not
    their content. 403 for a guarded path; 409 when the model does not
    answer, or answers a pattern an entry cannot take, or more than 20 in
    a list, which refuses the whole answer."""
    guard = _guard()
    entry = _selection(guard, Selection(path=body.path, recursive=body.recursive))
    listed = _listed(guard, entry)
    names = [info.path[len(entry.path) + 1 :] for info in listed[:MAX_FILES]]
    try:
        answer = patterns(entry.path, body.request, names, _ask)
    except PatternsRefused as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if answer is None:
        raise HTTPException(
            status_code=409,
            detail="The system's fast model did not answer; write the patterns "
            "yourself",
        )
    chosen = DocumentsEntry(
        entry.path,
        entry.kinds,
        include=tuple(answer.include),
        exclude=tuple(answer.exclude),
        recursive=entry.recursive,
    )
    return {
        "data": {
            **answer.model_dump(),
            "count": asdict(count(chosen, listed, MAX_FILES)),
        }
    }


def _available(
    entry: DocumentsEntry,
    entries: tuple[DocumentsEntry, ...],
    listed: list[FileInfo],
    rows: dict[str, Any],
) -> list[dict[str, Any]]:
    by_path = {row.path: row for row in rows.values()}
    found = []
    for info in listed:
        if format_of(info.path) is None or not selects(entry, info.path):
            continue
        if entry_of(info.path, entries) is not entry:
            continue
        row = by_path.get(info.path)
        if row is None:
            change = "new"
        elif row.size_bytes != info.size or (
            info.modified is not None
            and not same_modified(row.modified_at, info.modified)
        ):
            change = "changed"
        else:
            continue
        found.append(
            {
                "path": info.path,
                "size": info.size,
                "modified": info.modified,
                "change": change,
            }
        )
    return found


def _view(
    entry: DocumentsEntry,
    entries: tuple[DocumentsEntry, ...],
    rows: dict[str, Any] | None,
    guard: Guard,
) -> dict[str, Any]:
    from auto_ontology.hopsworks.ontology_yaml import entry_document

    view: dict[str, Any] = EntryBody.model_validate(entry_document(entry)).model_dump()
    try:
        guard.entry(entry.path, entry.recursive)
    except PathRefused as error:
        return {**view, "error": str(error)}
    view["document_ids"] = sorted(
        row.document_id
        for row in (rows or {}).values()
        if entry_of(row.path, entries) is entry and guard.refusal(row.path) is None
    )
    try:
        listed = _listed(guard, entry)
    except Exception as error:
        logger.warning("Cannot list %s", entry.path, exc_info=True)
        return {**view, "error": f"not listed: {error}"}
    view["files"] = min(len(listed), MAX_FILES)
    view["truncated"] = len(listed) > MAX_FILES
    if rows is not None:
        view["available"] = _available(entry, entries, listed[:MAX_FILES], rows)
    return view


@router.get("/documents/entries", response_model=EntryList)
def list_entries() -> dict:
    """``ontology.yaml``'s ``documents`` entries, each with the documents it
    owns that the path guard lets the app read (``GET /api/documents``
    describes them), none for an entry it refuses, whose ``error`` says
    why, and, listed now, the files it selects that the documents job
    reads on its next run: ``new`` ones and ``changed`` ones. ``job`` is
    the documents job, with its schedule and next run, or with ``error``,
    a job under its name that is not this system's. No file is available
    when the documents feature group cannot be read."""
    from auto_ontology.hopsworks.jobs import documents_job

    config = _config()
    rows = _rows()
    guard = _guard()
    entries = config.documents
    return {
        "data": [_view(entry, entries, rows, guard) for entry in entries],
        "job": asdict(documents_job()),
    }


def _written(written: Any) -> list[dict[str, Any]]:
    from auto_ontology.hopsworks.ontology_yaml import entry_document

    return [entry_document(entry) for entry in written.documents]


def _update(change: Any) -> Any:
    from auto_ontology.hopsworks.ontology_yaml import KeptChanging, update

    try:
        return update(change)
    except ConfigError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except KeptChanging as error:
        raise HTTPException(
            status_code=409,
            detail=f"ontology.yaml kept changing; try again ({error})",
        ) from error


@router.post("/documents/entries", response_model=EntriesWritten)
def add_entries(body: EntriesBody) -> dict:
    """Add the entries to ``ontology.yaml``'s ``documents``, each in place of
    one of its path, and, with ``run``, start the documents job, created
    first from the ingest job's configuration when the system has none;
    otherwise the job reads them on its next scheduled run. Every file
    they select is indexed for search, and a glossary's or guide's
    statements are extracted into the ontology. Answers the entries
    written and the job. 403 for a guarded path, 409 while ``ontology.yaml``
    keeps changing or for a job under the documents job's name that is not
    this system's, 422 for an entry its contract refuses."""
    from auto_ontology.hopsworks.ontology_yaml import entry_document

    guard = _guard()
    added: list[dict[str, Any]] = []
    for item in body.entries:
        refused = kinds_problem(item.kinds)
        if refused is not None:
            raise HTTPException(status_code=422, detail=refused)
        try:
            path = guard.entry(item.path, item.recursive)
        except PathRefused as error:
            raise _refused(error) from error
        _checked(item.include, item.exclude, path)
        added.append(
            entry_document(
                DocumentsEntry(
                    path,
                    tuple(item.kinds),
                    include=tuple(item.include),
                    exclude=tuple(item.exclude),
                    language=item.language or None,
                    scan=item.scan,
                    role_addresses=tuple(item.role_addresses),
                    recursive=item.recursive,
                )
            )
        )
    paths = {entry["path"] for entry in added}
    _job()

    def change(document: dict[str, Any]) -> None:
        kept = [
            entry
            for entry in document.get("documents") or ()
            if str((entry or {}).get("path", "")).strip().strip("/") not in paths
        ]
        document["documents"] = [*kept, *added]

    written = _update(change)
    return {"data": _written(written), "job": _job(create=True, start=body.run)}


@router.delete("/documents/entries", response_model=EntriesWritten)
def remove_entry(
    path: str = Query(description="The path of the entry to remove."),
) -> dict:
    """Remove the entry of ``path`` from ``ontology.yaml``'s ``documents``:
    the documents job's next run takes the passages and statements of its
    files out, unless another entry covers them. Answers the entries left.
    404 for no such entry, 409 while ``ontology.yaml`` keeps changing."""
    wanted = path.strip().strip("/")
    if not any(entry.path == wanted for entry in _config().documents):
        raise HTTPException(status_code=404, detail=f"No documents entry is {wanted}")

    def change(document: dict[str, Any]) -> None:
        entries = document.get("documents") or []
        kept = [
            entry
            for entry in entries
            if str((entry or {}).get("path", "")).strip().strip("/") != wanted
        ]
        if len(kept) == len(entries):
            raise HTTPException(
                status_code=404, detail=f"No documents entry is {wanted}"
            )
        document["documents"] = kept

    return {"data": _written(_update(change))}


@router.post("/documents/run", response_model=DocumentsJobStarted)
def run_documents() -> dict:
    """Start the documents job now, created first from the ingest job's
    configuration when the system has none, so that the files the entries
    select are read without waiting for its next scheduled run. Nothing
    is started while a run of it is queued or running. 409 for a job under
    its name that is not this system's."""
    return {"job": _job(create=True, start=True)}
