# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Read the system's documents into passages, and what they state into the
graph (HWORKS-3942 plan D7).

The files of ``ontology.yaml``'s ``documents`` entries are listed as the
member who runs the job (:mod:`auto_ontology.documents.sources`), each
entry once the app's path guard takes it
(:mod:`auto_ontology.documents.guard`): an entry it refuses is a failure of
the run, its files are neither listed nor read, and they keep their
documents as an entry's that cannot be listed do. So is each file and
directory a listing finds below an entry: one the guard refuses is not
read, nor listed when it is a directory, and is named in the report's
``skipped``, without failing the run. A document the job read before is
checked again before it is queued for extraction and before its file is
downloaded for it: one the guard refuses now, or whose entry it refuses
or no entry selects, is named in ``skipped`` and neither read nor sent to
a model, while its passages and statements stay. Each new or changed
file, and one whose entry's language or role addresses changed, is read,
split, cleared of personal identifiers
(:mod:`auto_ontology.pii_detection.text`), embedded in the system's
embedding mode and upserted into the passages feature group, and its
passages from before that it no longer has are deleted
(:mod:`auto_ontology.documents.store`), at most ``--passage-batch`` rows
before it waits for the vector database to count them. A passage whose
embedded text did not change keeps its vector; a scanned page's passages
kept from before are cleared again with the entry's role addresses. A file
that left every entry, or that no listing names any more, loses its
passages, ledger rows and row; one under an entry that could not be listed,
or that its own entry does not list while a broader one does, keeps them,
and is not read under the broader entry.

Pages without a text layer are scanned where the file's entry says
``scan: true``, ``--scan`` names the file (its path or document id) or an
owner asked for a scan of it (:mod:`auto_ontology.dal.document_requests`),
up to ``--scan-pages`` pages a run, the rest on the next run; a page
scanned once is not sent again while it is unchanged
(:mod:`auto_ontology.documents.scan`). An owner's request is done once the
run leaves the document with no page due. A document whose kinds an owner
changed is read as those kinds instead of its entry's, and so extracted
again.
A scanned page's passages are placed by its hash and kept across versions of
the file that leave the page alone.

One file that cannot be read is that document's error, recorded on its row,
and its earlier passages are deleted: a file larger than ``--max-bytes`` is
one, told from its listing before a download, or while downloading it when
the listed size is missing or stale, and is considered again once
``--max-bytes`` is larger than when it was refused. A file that cannot be
downloaded, or whose passages cannot be embedded or written, is left as it
was for the next run. The run's report, :class:`Report`, is logged and written to
``documents/runs/`` in the system directory. The exit code is non-zero when
a document failed, an entry was refused or could not be listed, the vision
model was refused or a model call of a document's extraction failed.

Runs under its own lease, ``documents``, so two runs never scan the same
page. Then, under the pipeline lease, the second half
(:func:`extract_and_write`): each readable document whose statements in the
graph are not of its passages as they are now (:func:`extraction_key`) and
of :data:`~auto_ontology.documents.extract.EXTRACTION_VERSION` is extracted
(:mod:`auto_ontology.documents.extraction`), at most ``--extract-calls``
model calls a run, the rest on the next run, and written
(:mod:`auto_ontology.dal.documents`); a document of kind ``other`` is
never extracted, and leaves the graph as a gone one does; one a model call
failed on keeps what the graph holds of it, and stays to extract, until a
run extracts it whole; one held for a definition the run did not have yet is written and
stays to extract once more; a document gone, or that failed to read, is
taken out of the graph. The documents to extract go in the order the last
:data:`HISTORY_RUNS` run reports give: first those none of them left
incomplete or held, by path; then those left incomplete, the one whose
last failure is oldest first, so that documents that keep failing do not
spend every run's budget before the others; then the held ones.
The graph is published once, as ``documents``, when the run changed it.
The run report's ``extraction`` says what was extracted, dropped and why,
refused as no Term and why, matched, unmatched, written and kept, what a
failed model call left to extract (``incomplete``) and the Terms kept for
it (``awaited``), the documents held (``held``), the calls and tokens
spent, and the system's language, recorded from the passages the first
time none is configured or recorded.

Every changed document is split before any is embedded, and the run logs
and reports how many passages it will embed and how long that takes at
the rate of the system's embedding mode
(:data:`~auto_ontology.documents.estimate.EMBED_RATES`), beside how long it
took.

When the extraction changed what compile reads (a Term, a description or
a synonym) and semantic compilation is on, the compile job is started once
the pipeline lease is released, as ingest starts it, so a schedule that
runs this job after ingest leaves the semantic project in step
(:func:`start_compile`). A compile that was running held the pipeline lease,
which this job waited for, so it has ended and a new run starts; one
queued or waiting for the lease while this job held it is not started again
and compiles the generation this job published.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from auto_ontology.documents.estimate import embed_rate
from auto_ontology.documents.guard import Guard, PathRefused
from auto_ontology.documents.model import (
    SCAN,
    DocumentError,
    Passage,
    ReadDocument,
    document_id,
    key,
    passage_id,
)
from auto_ontology.documents.reader import MAX_BYTES, read
from auto_ontology.documents.scan import (
    FAILED,
    SCANNED,
    SKIPPED,
    Budget,
    PageRecord,
    VisionReader,
    VisionRefused,
    due,
    reconcile,
    scan_pages,
)
from auto_ontology.documents.sources import (
    FileInfo,
    Files,
    covered,
    decide,
    entry_of,
    guarded,
    owned,
    split_version,
)
from auto_ontology.documents.splitter import split, split_scan
from auto_ontology.documents.store import (
    PASSAGE_BATCH,
    VERSION,
    DocumentRow,
    DocumentStore,
    PassageRow,
    same_modified,
)
from auto_ontology.documents.extract import EXTRACTION_VERSION, Model
from auto_ontology.documents.extraction import (
    EXTRACT_CALLS,
    Embed as MatchEmbed,
    Pending,
    extract_documents,
    nearest_by,
)
from auto_ontology.documents.extract import reading_order
from auto_ontology.documents.items import GLOSSARY, GUIDE, term_id
from auto_ontology.documents.writes import DocumentInfo
from auto_ontology.hopsworks.config import DocumentsEntry, OntologyConfig
from auto_ontology.pii_detection.text import redact

logger = logging.getLogger(__name__)

#: Run reports the order of the documents to extract is read from.
HISTORY_RUNS = 20

DOCUMENTS_LEASE = "documents"
#: Pages a run sends to the vision model unless ``--scan-pages`` says.
SCAN_PAGES = 200
#: ``texts -> vectors``, each text embedded as a passage.
Embed = Callable[[list[str]], list[Sequence[float] | None]]


@dataclass
class Report:
    """What one run did. The page counts are over every document's ledger
    after the run; ``scanned`` and ``scan_failed`` count this run's sends."""

    documents: int = 0
    read: int = 0
    unchanged: int = 0
    failed: int = 0
    removed: int = 0
    passages_written: int = 0
    passages_embedded: int = 0
    passages_deleted: int = 0
    #: Seconds spent waiting for the vector database to count the passages.
    passages_waited: float = 0.0
    pages_skipped: int = 0
    pages_scanned: int = 0
    pages_failed: int = 0
    scanned: int = 0
    scan_failed: int = 0
    scan_budget_left: int = 0
    #: Documents an owner asked a scan of that have no page due now.
    scans_done: list[str] = field(default_factory=list)
    #: What the run expected to embed once every changed document was split,
    #: and how long that took (:meth:`DocumentsRun.estimate`).
    embed_estimate: dict[str, Any] = field(default_factory=dict)
    #: Whether the compile job was started after the run (:func:`start_compile`).
    compile: str | None = None
    refused: str | None = None
    failures: list[dict[str, str]] = field(default_factory=list)
    #: The files and directories below an entry that the path guard
    #: refuses, and the stored documents extraction does not read
    #: (:meth:`DocumentsRun.stored_refusal`), each with why.
    skipped: list[dict[str, str]] = field(default_factory=list)
    #: Document ids read in this run.
    changed: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)
    #: What the second half did (:func:`extract_and_write`).
    extraction: dict[str, Any] = field(default_factory=dict)

    def time(self, step: str, started: float) -> None:
        self.seconds[step] = round(
            self.seconds.get(step, 0.0) + time.perf_counter() - started, 3
        )

    def fail(self, path: str, error: str) -> None:
        self.failures.append({"path": path, "error": error})


class _Vision:
    """The vision reader, made on the first page a run scans; a refusal is
    kept so the run asks once."""

    def __init__(self, make: Callable[[], VisionReader]) -> None:
        self._make = make
        self._reader: VisionReader | None = None
        self.refused: VisionRefused | None = None

    def reader(self) -> VisionReader | None:
        if self._reader is None and self.refused is None:
            try:
                self._reader = self._make()
            except VisionRefused as refused:
                self.refused = refused
        return None if self.refused is not None else self._reader


class DocumentsRun:
    """One run over ``config``'s ``documents`` entries; :meth:`run` does it.

    ``files`` lists and reads the project's files, ``store`` holds the rows,
    ``embed`` embeds passages, ``vision`` makes the vision reader,
    ``index_hashes`` (directories to path to hash) reads the sync indexes,
    ``requests`` are an owner's requests by document id
    (:func:`auto_ontology.dal.document_requests.requests`), and ``guard``
    the path guard each entry passes before it is listed, by default one
    that opens no member's home.
    """

    def __init__(
        self,
        config: OntologyConfig,
        files: Files,
        store: DocumentStore,
        *,
        embed: Embed,
        vision: Callable[[], VisionReader],
        index_hashes: Callable[[list[str]], dict[str, str]] = lambda _: {},
        scan: Sequence[str] = (),
        requests: Mapping[str, Mapping[str, Any]] | None = None,
        scan_pages: int = SCAN_PAGES,
        max_bytes: int = MAX_BYTES,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        guard: Guard = Guard(None, None),
    ) -> None:
        self.config = config
        self._guard = guard
        self.files = files
        self.store = store
        self._embed = embed
        self._vision = _Vision(vision)
        self._index_hashes = index_hashes
        self._scan = set(scan)
        self._requests = dict(requests or {})
        self._budget = Budget(scan_pages)
        self._max_bytes = max_bytes
        self._now = now
        self.report = Report()
        #: Each processed document's ledger as the run leaves it.
        self._final_ledgers: dict[str, list[PageRecord]] = {}
        #: Each listed file's entry, by path.
        self.entries: dict[str, DocumentsEntry] = {}
        #: The documents read in this run, as read and as stored, by id.
        self.read_documents: dict[str, tuple[ReadDocument, list[PassageRow]]] = {}

    # region The run

    def run(self) -> Report:
        report = self.report
        started = time.perf_counter()
        listings: list[tuple[DocumentsEntry, list[FileInfo]]] = []
        unlisted: list[DocumentsEntry] = []
        for entry in self.config.documents:
            try:
                self._guard.entry(entry.path, entry.recursive)
            except PathRefused as refused:
                logger.error("Not reading %s: %s", entry.path, refused)
                unlisted.append(entry)
                report.fail(entry.path, f"refused: {refused}")
                continue
            try:
                listed = self.files.list(entry.path, entry.recursive, keep=self._kept)
            except Exception as error:
                logger.exception("Could not list %s", entry.path)
                unlisted.append(entry)
                report.fail(entry.path, f"not listed: {error}")
                continue
            if not listed:
                logger.warning("No file at %s", entry.path)
            listings.append((entry, listed))
        chosen: dict[str, tuple[FileInfo, DocumentsEntry]] = {}
        deferred: set[str] = set()
        for path, (info, entry) in covered(listings).items():
            owner = entry_of(path, self.config.documents)
            if owner is not None and owner is not entry:
                # Read under a broader entry, the file would take its
                # language and role addresses and be rewritten with them.
                logger.warning(
                    "%s is left as it is until %s, the entry it belongs to, lists it",
                    path,
                    owner.path,
                )
                deferred.add(path)
                continue
            chosen[path] = (info, self._as_asked(path, entry))
        self.entries = {path: entry for path, (_, entry) in chosen.items()}
        stored = self.store.documents()
        ledgers: dict[str, list[PageRecord]] = {}
        for record in self.store.pages():
            ledgers.setdefault(record.document_id, []).append(record)
        hashes = self._index_hashes([entry.path for entry in self.config.documents])
        report.time("list", started)

        # Every changed document is split before any is embedded, so the
        # run says how long embedding takes before it starts.
        pending: list[tuple[str, Callable[[], None]]] = []
        to_embed = 0
        for path, (info, entry) in sorted(chosen.items()):
            report.documents += 1
            identifier = document_id(path)
            try:
                found = self._document(
                    info,
                    entry,
                    stored.get(identifier),
                    ledgers.get(identifier, []),
                    hashes.get(path),
                )
            except Exception as error:
                logger.exception("Could not process %s", path)
                report.fail(path, f"{type(error).__name__}: {error}")
                continue
            if found is not None:
                to_embed += found[0]
                pending.append((path, found[1]))
        self.estimate(to_embed)
        for path, finish in pending:
            try:
                finish()
            except Exception as error:
                logger.exception("Could not process %s", path)
                report.fail(path, f"{type(error).__name__}: {error}")
        if "embed" in report.seconds and report.passages_embedded:
            report.embed_estimate["measured_seconds"] = report.seconds["embed"]

        started = time.perf_counter()
        for identifier, row in stored.items():
            if row.path in chosen or row.path in deferred or owned(row.path, unlisted):
                continue
            report.passages_deleted += self.store.delete_document(identifier)
            report.removed += 1
            ledgers.pop(identifier, None)
        report.time("remove", started)

        report.scan_budget_left = self._budget.pages
        report.passages_waited = round(self.store.waited, 1)
        if self._vision.refused is not None:
            report.refused = str(self._vision.refused)
        final = {**ledgers, **self._final_ledgers}
        report.scans_done = sorted(
            identifier
            for identifier, request in self._requests.items()
            if request.get("scan")
            and identifier in self._final_ledgers
            and not due(self._final_ledgers[identifier])
        )
        for records in final.values():
            for record in records:
                if record.state == SKIPPED:
                    report.pages_skipped += 1
                elif record.state == SCANNED:
                    report.pages_scanned += 1
                elif record.state == FAILED:
                    report.pages_failed += 1
        report.failed = len(
            {failure["path"] for failure in report.failures} & set(chosen)
        )
        return report

    def _kept(self, info: FileInfo) -> bool:
        """Whether the guard lets the run read ``info``, a file or directory
        a listing found below an entry; one it refuses is named once in the
        report's ``skipped``."""
        reason = self._guard.refusal(info.path)
        if reason is None:
            return True
        self.skip(info.path, reason)
        return False

    def skip(self, path: str, reason: str) -> None:
        """Name ``path`` in the report's ``skipped`` once, with ``reason``."""
        if all(skipped["path"] != path for skipped in self.report.skipped):
            logger.warning("Not reading %s: %s", path, reason)
            self.report.skipped.append({"path": path, "reason": reason})

    def stored_refusal(self, path: str) -> str | None:
        """Why the file of a stored document at ``path`` may not be read
        now: no entry selects it, or
        :func:`~auto_ontology.documents.sources.guarded` refuses it; ``None``
        when it may."""
        if entry_of(path, self.config.documents) is None:
            return "no documents entry selects it"
        return guarded(path, self.config.documents, self._guard)

    def _document(
        self,
        info: FileInfo,
        entry: DocumentsEntry,
        row: DocumentRow | None,
        ledger: list[PageRecord],
        index_hash: str | None,
    ) -> tuple[int, Callable[[], None]] | None:
        """Decide whether the file changed and split it when it did; returns
        how many of its passages are to be embedded and what does the rest
        of it, or ``None`` when nothing is left."""
        report = self.report
        identifier = document_id(info.path)
        started = time.perf_counter()
        try:
            decision = decide(
                info,
                row,
                self.files,
                index_hash=index_hash,
                version=split_version(entry),
                max_bytes=self._max_bytes,
            )
        except DocumentError as error:
            report.time("download", started)
            self._unreadable(info, entry, "", index_hash, ledger, error)
            return None
        report.time("download", started)
        asked = bool((self._requests.get(identifier) or {}).get("scan"))
        scanning = entry.scan or asked or bool({info.path, identifier} & self._scan)
        if decision.action == "unchanged" and row is not None:
            report.unchanged += 1
            row = self._refreshed(row, info, entry, index_hash, decision.content_hash)
            if scanning and due(ledger):
                unchanged = row
                return 0, lambda: self._scan_unchanged(
                    info, entry, unchanged, ledger, decision.data
                )
            self._final_ledgers[identifier] = ledger
            return None
        return self._read(
            info,
            entry,
            decision.data,
            decision.content_hash,
            index_hash,
            ledger,
            scanning,
        )

    def estimate(self, passages: int) -> None:
        """Log and report how long embedding ``passages`` takes at the rate
        of the system's embedding mode
        (:func:`~auto_ontology.documents.estimate.embed_rate`)."""
        mode = self.config.embedding.mode
        if mode == "cpu":
            from auto_ontology.hopsworks.embedding_cpu import cores

            rate = embed_rate(mode, cores())
        else:
            rate = embed_rate(mode)
        seconds = passages / rate
        self.report.embed_estimate = {
            "passages": passages,
            "mode": mode,
            "rate": rate,
            "seconds": round(seconds),
        }
        logger.info(
            "%d passages to embed in embedding mode %s: about %d minutes at %.1f "
            "passages a second",
            passages,
            mode,
            round(seconds / 60),
            rate,
        )

    def _as_asked(self, path: str, entry: DocumentsEntry) -> DocumentsEntry:
        """``entry`` with the kinds an owner gave the document at ``path``."""
        kinds = (self._requests.get(document_id(path)) or {}).get("kinds")
        return replace(entry, kinds=tuple(kinds)) if kinds else entry

    # endregion
    # region One document

    def _row(
        self,
        info: FileInfo,
        entry: DocumentsEntry,
        *,
        content_hash: str,
        source_hash: str | None,
        document: ReadDocument | None,
        ledger: Sequence[PageRecord],
        passages: int,
        error: str = "",
    ) -> DocumentRow:
        return DocumentRow(
            document_id=document_id(info.path),
            path=info.path,
            name=Path(info.path).name,
            kinds=",".join(entry.kinds),
            format=document.format if document else "",
            language=entry.language or "",
            content_hash=content_hash,
            source_hash=source_hash or "",
            size_bytes=info.size,
            modified_at=info.modified,
            pages=document.pages if document else 0,
            pages_without_text=len(ledger),
            pages_scanned=sum(r.state == SCANNED for r in ledger),
            pages_failed=sum(r.state == FAILED for r in ledger),
            passages=passages,
            status="failed" if error else "read",
            error=error[:1000],
            split_version=split_version(entry),
            read_at=self._now(),
        )

    def _refreshed(
        self,
        row: DocumentRow,
        info: FileInfo,
        entry: DocumentsEntry,
        index_hash: str | None,
        content_hash: str,
    ) -> DocumentRow:
        """``row`` with what an unchanged file's listing and entry say now,
        written when that differs. Its language stays its passages': an
        entry's other language has the file read again
        (:func:`~auto_ontology.documents.sources.split_version`)."""
        now = replace(
            row,
            size_bytes=info.size,
            modified_at=row.modified_at
            if same_modified(row.modified_at, info.modified)
            else info.modified,
            source_hash=index_hash or row.source_hash,
            content_hash=content_hash or row.content_hash,
            kinds=",".join(entry.kinds),
        )
        if now != row:
            self.store.write_documents([now])
        return now

    def _read(
        self,
        info: FileInfo,
        entry: DocumentsEntry,
        data: bytes | None,
        content_hash: str,
        index_hash: str | None,
        ledger: list[PageRecord],
        scanning: bool,
    ) -> tuple[int, Callable[[], None]] | None:
        report = self.report
        identifier = document_id(info.path)
        started = time.perf_counter()
        try:
            document = read(info.path, data or b"", max_bytes=self._max_bytes)
        except DocumentError as error:
            report.time("read", started)
            self._unreadable(info, entry, content_hash, index_hash, ledger, error)
            return None
        passages = split(document)
        report.time("read", started)
        records = reconcile(identifier, document.unread, ledger)
        old = {row.passage_id: row for row in self.store.passages(identifier)}
        split_rows = self._rows(identifier, info, entry, passages, old)
        # Only a file whose pages are to be scanned keeps its bytes until its
        # turn: every changed file's would be held at once.
        kept_data = data if scanning and due(records) else None

        def finish() -> None:
            self._written(
                info,
                entry,
                kept_data,
                content_hash,
                index_hash,
                ledger,
                document,
                records,
                old,
                split_rows,
            )

        return sum(not row.embedding for row in split_rows), finish

    def _unreadable(
        self,
        info: FileInfo,
        entry: DocumentsEntry,
        content_hash: str,
        index_hash: str | None,
        ledger: list[PageRecord],
        error: DocumentError,
    ) -> None:
        """Record ``error`` on the document's row in place of its passages
        and ledger, which are deleted."""
        identifier = document_id(info.path)
        old = self.store.passages(identifier)
        self.report.passages_deleted += self.store.delete_passages(
            [p.passage_id for p in old]
        )
        self.store.delete_pages(identifier, [r.page for r in ledger])
        self.store.write_documents(
            [
                self._row(
                    info,
                    entry,
                    content_hash=content_hash,
                    source_hash=index_hash,
                    document=None,
                    ledger=(),
                    passages=0,
                    error=str(error),
                )
            ]
        )
        self.report.fail(info.path, str(error))
        self._final_ledgers[identifier] = []

    def _written(
        self,
        info: FileInfo,
        entry: DocumentsEntry,
        data: bytes | None,
        content_hash: str,
        index_hash: str | None,
        ledger: list[PageRecord],
        document: ReadDocument,
        records: list[PageRecord],
        old: dict[str, PassageRow],
        rows: list[PassageRow],
    ) -> None:
        """Scan the document's due pages when ``data`` is given, embed and
        write its passages, and record its ledger and row."""
        report = self.report
        identifier = document_id(info.path)
        texts: dict[int, str] = {}
        if data is not None:
            records, texts = self._scanned(data, records)
        headings = {page.number: page.headings for page in document.unread}
        scanned: list[Passage] = []
        for page, text in sorted(texts.items()):
            page_hash = next(r.page_hash for r in records if r.page == page)
            scanned += split_scan(
                text, page=page, page_hash=page_hash, headings=headings.get(page, ())
            )
        rows = rows + self._rows(identifier, info, entry, scanned, old)
        kept = self._carried(entry, old, records, {row.passage_id for row in rows})
        self._write(rows + kept, existing=old)
        stale = set(old) - {row.passage_id for row in rows + kept}
        started = time.perf_counter()
        report.passages_deleted += self.store.delete_passages(stale)
        gone = {r.page for r in ledger} - {r.page for r in records}
        self.store.delete_pages(identifier, gone)
        self.store.write_pages(records)
        self.store.write_documents(
            [
                self._row(
                    info,
                    entry,
                    content_hash=content_hash,
                    source_hash=index_hash,
                    document=document,
                    ledger=records,
                    passages=len(rows) + len(kept),
                )
            ]
        )
        report.time("write", started)
        report.read += 1
        report.changed.append(identifier)
        self.read_documents[identifier] = (document, rows + kept)
        self._final_ledgers[identifier] = records

    def _scan_unchanged(
        self,
        info: FileInfo,
        entry: DocumentsEntry,
        row: DocumentRow,
        ledger: list[PageRecord],
        data: bytes | None,
    ) -> None:
        identifier = row.document_id
        self._final_ledgers[identifier] = ledger
        if self._vision.reader() is None or self._budget.pages <= 0:
            return
        if data is None:
            started = time.perf_counter()
            data = self.files.read(info.path, self._max_bytes)
            self.report.time("download", started)
        records, texts = self._scanned(data, ledger)
        passages = [
            passage
            for page, text in sorted(texts.items())
            for passage in split_scan(
                text,
                page=page,
                page_hash=next(r.page_hash for r in records if r.page == page),
            )
        ]
        rows = self._rows(identifier, info, entry, passages, {})
        self._write(
            rows, existing={p.passage_id for p in self.store.passages(identifier)}
        )
        self.store.write_pages(records)
        self.store.write_documents(
            [
                replace(
                    row,
                    pages_scanned=sum(r.state == SCANNED for r in records),
                    pages_failed=sum(r.state == FAILED for r in records),
                    passages=row.passages + len(rows),
                )
            ]
        )
        self._final_ledgers[identifier] = records

    # endregion
    # region Steps

    def _scanned(
        self, data: bytes, records: list[PageRecord]
    ) -> tuple[list[PageRecord], dict[int, str]]:
        """``records`` after scanning their due pages within the budget, and
        the text read per page."""
        reader = self._vision.reader()
        if reader is None:
            return records, {}
        started = time.perf_counter()
        outcome = scan_pages(data, records, reader, self._budget, now=self._now)
        self.report.time("scan", started)
        if outcome.refused is not None:
            self._vision.refused = outcome.refused
        before = {r.page: r for r in records}
        for record in outcome.records:
            if record != before.get(record.page):
                self.report.scanned += record.state == SCANNED
                self.report.scan_failed += record.state == FAILED
        return outcome.records, outcome.texts

    def _rows(
        self,
        identifier: str,
        info: FileInfo,
        entry: DocumentsEntry,
        passages: Sequence[Passage],
        old: dict[str, PassageRow],
    ) -> list[PassageRow]:
        """The rows of ``passages``, cleared of personal identifiers, each
        with the vector of its old row when what is embedded is unchanged."""
        rows = []
        for passage in passages:
            pid = passage_id(identifier, passage.location)
            row = PassageRow(
                passage_id=pid,
                document_id=identifier,
                path=info.path,
                name=Path(info.path).name,
                page=passage.page or 0,
                heading=passage.heading,
                sheet=passage.sheet or "",
                cell_range=passage.cell_range or "",
                paragraph=passage.offset,
                text=passage.text,
                language="",
                content_hash="",
                origin=passage.origin,
                page_hash=passage.page_hash or "",
                pii=False,
                embedding=None,
            )
            rows.append(_cleared(row, entry, old.get(pid)))
        return rows

    def _carried(
        self,
        entry: DocumentsEntry,
        old: dict[str, PassageRow],
        records: Sequence[PageRecord],
        new: set[str],
    ) -> list[PassageRow]:
        """The old scan passages of pages still scanned and not read again,
        on their page in this version and cleared again as ``entry`` says.
        A role address ``entry`` allows now that their scan replaced stays
        replaced until the page is scanned again."""
        page_of = {r.page_hash: r.page for r in records if r.state == SCANNED}
        return [
            _cleared(replace(row, page=page_of[row.page_hash]), entry, row)
            for row in old.values()
            if row.origin == SCAN
            and row.page_hash in page_of
            and row.passage_id not in new
        ]

    def _write(self, rows: list[PassageRow], *, existing: Collection[str]) -> None:
        missing = [i for i, row in enumerate(rows) if not row.embedding]
        if missing:
            started = time.perf_counter()
            texts = [
                f"{rows[i].heading}\n\n{rows[i].text}"
                if rows[i].heading
                else rows[i].text
                for i in missing
            ]
            vectors = self._embed(texts)
            for i, vector in zip(missing, vectors, strict=True):
                if not vector:
                    raise RuntimeError(f"passage {rows[i].passage_id} was not embedded")
                rows[i] = replace(rows[i], embedding=tuple(float(x) for x in vector))
            self.report.passages_embedded += len(missing)
            self.report.time("embed", started)
        started = time.perf_counter()
        self.report.passages_written += self.store.write_passages(
            rows, existing=existing
        )
        self.report.time("write", started)

    # endregion
    # region The second half

    def pending(self, row: DocumentRow) -> Pending:
        """What extraction reads of the document of ``row``: as this run
        read it, or else its file read again and its passages as stored.
        Raises :class:`PathRefused` before a download
        :meth:`stored_refusal` refuses."""
        found = self.read_documents.get(row.document_id)
        if found is None:
            refusal = self.stored_refusal(row.path)
            if refusal is not None:
                raise PathRefused(refusal)
            document = read(
                row.path,
                self.files.read(row.path, self._max_bytes),
                max_bytes=self._max_bytes,
            )
            found = (document, self.store.passages(row.document_id))
        entry = self.entries.get(row.path)
        return Pending(
            DocumentInfo(
                row.document_id,
                row.path,
                row.name,
                _kinds(row),
                row.content_hash,
                extraction_key(row),
            ),
            found[0],
            tuple(reading_order(found[1])),
            entry.role_addresses if entry is not None else (),
        )

    # endregion


def _cleared(
    row: PassageRow, entry: DocumentsEntry, before: PassageRow | None
) -> PassageRow:
    """``row`` with its text and heading cleared of personal identifiers
    but ``entry``'s role addresses, in ``entry``'s language, and with the
    vector of ``before`` when what is embedded is unchanged."""
    text, found = redact(row.text, entry.role_addresses)
    heading, in_heading = redact(row.heading, entry.role_addresses)
    content_hash = key(f"{heading}\n\n{text}" if heading else text)
    return replace(
        row,
        text=text,
        heading=heading,
        language=entry.language or "",
        content_hash=content_hash,
        pii=row.pii or bool(found + in_heading),
        embedding=(
            before.embedding
            if before is not None and before.content_hash == content_hash
            else None
        ),
    )


def _kinds(row: DocumentRow) -> tuple[str, ...]:
    return tuple(kind for kind in row.kinds.split(",") if kind)


def extraction_key(row: DocumentRow) -> str:
    """The key of the document's passages as its row records them: its
    file's content, what they were made with (the splitter's version and its
    entry's language and role addresses,
    :func:`~auto_ontology.documents.sources.split_version`), its pages
    scanned and its passages. It changes whenever its passages do, a page
    scanned after its first read included, which leaves the file's content
    hash as it was."""
    return key(
        row.content_hash,
        str(row.split_version),
        str(row.pages_scanned),
        str(row.passages),
    )


def extract_and_write(
    run: DocumentsRun,
    model: Model,
    *,
    budget: int = EXTRACT_CALLS,
    match_embed: MatchEmbed | None = None,
    history: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """The second half of ``run``, on the bound graph: take the documents
    that are gone or failed out of it, extract the readable ones whose
    statements are not of their current version, within ``budget`` model
    calls, in the order ``history`` (the ``extraction`` of recent run
    reports, oldest first) gives, and write them. One
    :meth:`DocumentsRun.stored_refusal` refuses is named in the run
    report's ``skipped`` instead and keeps its statements. Returns the run
    report's ``extraction``, whose ``compile_inputs_changed`` says whether
    what compile reads changed: a Term, a description or a synonym."""
    from auto_ontology.dal import documents as graph

    started = time.perf_counter()
    before = graph.compile_inputs()
    rows = run.store.documents()
    readable = {
        i: row
        for i, row in rows.items()
        if row.status == "read" and {GLOSSARY, GUIDE} & set(_kinds(row))
    }
    done = graph.extracted()
    removed = graph.remove_documents([i for i in done if i not in readable])
    last_failed, was_held = _history(history)
    waiting = sorted(
        (
            row
            for i, row in readable.items()
            if done.get(i) != (extraction_key(row), EXTRACTION_VERSION, _kinds(row))
        ),
        key=lambda row: (
            (1, last_failed[row.path], row.path)
            if row.path in last_failed
            else (2 if row.path in was_held else 0, 0, row.path)
        ),
    )
    pending: list[Pending] = []
    failed: list[dict[str, str]] = []
    for row in waiting:
        refusal = run.stored_refusal(row.path)
        if refusal is not None:
            run.skip(row.path, refusal)
            continue
        try:
            pending.append(
                replace(
                    run.pending(row),
                    written=row.document_id in done,
                    held=row.path in was_held,
                )
            )
        except Exception as error:
            logger.exception("Could not read %s for extraction", row.path)
            failed.append(
                {"path": row.path, "error": f"{type(error).__name__}: {error}"}
            )
    snapshot = graph.snapshot(document.info.id for document in pending)
    language = system_language(run.config.language, pending)
    nearest = nearest_by(match_embed, snapshot.terms) if match_embed else None
    writes, report = extract_documents(
        pending, snapshot, model, budget=budget, nearest=nearest
    )
    run.report.time("extract", started)
    started = time.perf_counter()
    counts = graph.WriteCounts()
    held = set(report.held)
    for write in writes:
        counts.add(
            graph.write_document(
                write, EXTRACTION_VERSION, held=write.document.path in held
            )
        )
    counts.removed += graph.drop_undefined(term_id(name) for name in report.awaited)
    changed = graph.compile_inputs() != before
    run.report.time("graph", started)
    # Not asdict: it rebuilds a Counter from its (key, count) pairs, which
    # counts the pairs and leaves tuple keys that JSON refuses.
    summary = {f.name: getattr(report, f.name) for f in fields(report)}
    return {
        **{k: dict(v) if isinstance(v, dict) else v for k, v in summary.items()},
        "failed": failed,
        "written": dict(counts.written),
        "kept_certified": counts.certified,
        "kept_rejected": counts.rejected,
        "removed": counts.removed + removed.removed,
        "documents_removed": len([i for i in done if i not in readable]),
        "cycles": counts.cycles,
        "skipped": dict(counts.skipped),
        "compile_inputs_changed": changed,
        "language": language,
    }


def system_language(
    configured: str | None, pending: Sequence[Pending]
) -> dict[str, Any]:
    """The system's language, for the run report: ``configured``
    (``ontology.yaml``'s) when given, else the recorded one, else the one
    most characters of ``pending``'s passages are in, recorded now
    (:mod:`auto_ontology.documents.language`); ``system`` is null while
    none is known."""
    from auto_ontology.documents import language

    if configured:
        return {"system": configured, "from": "ontology.yaml"}
    recorded = language.recorded()
    if recorded:
        return {"system": recorded, "from": "recorded"}
    found, characters = language.majority(
        passage.text for document in pending for passage in document.passages
    )
    if found is None:
        return {"system": None, "from": None}
    return {
        "system": language.record(found),
        "from": "documents",
        "characters": dict(characters),
    }


def _compilation_enabled() -> bool:
    from auto_ontology.ingestion_service.config import is_semantic_compilation_enabled

    return is_semantic_compilation_enabled()


def _start_job(step: str) -> bool:
    from auto_ontology.hopsworks.jobs import start_pipeline_job

    return start_pipeline_job(step)


def start_compile(
    changed: bool,
    *,
    enabled: Callable[[], bool] | None = None,
    start: Callable[[str], bool] | None = None,
) -> str:
    """Start the compile job when the extraction ``changed`` what compile
    reads and semantic compilation is on; returns what happened:
    ``not needed``, ``switched off``, ``started``, ``already active`` (a
    run queued or waiting compiles what this one published) or ``not
    started: <why>``."""
    if not changed:
        return "not needed"
    if not (enabled or _compilation_enabled)():
        return "switched off"
    try:
        return "started" if (start or _start_job)("compile") else "already active"
    except Exception as error:
        logger.exception("Could not start the compile job")
        return f"not started: {type(error).__name__}: {error}"


def recent_extractions(
    directory: Path, runs: int = HISTORY_RUNS
) -> list[dict[str, Any]]:
    """The ``incomplete`` and ``held`` paths of the ``extraction`` of each of
    the newest ``runs`` run reports under ``directory``/documents/runs,
    oldest first; a report that cannot be read is left out, and a field that
    is not a list of paths is read as empty."""
    found: list[dict[str, Any]] = []
    for path in sorted((directory / "documents" / "runs").glob("*.json"))[-runs:]:
        try:
            extraction = json.loads(path.read_text(encoding="utf-8")).get("extraction")
        except (OSError, ValueError, AttributeError):
            logger.exception("Could not read the run report %s", path)
            continue
        if not isinstance(extraction, dict):
            extraction = {}
        found.append(
            {field: _paths(extraction.get(field)) for field in ("incomplete", "held")}
        )
    return found


def _paths(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [path for path in value if isinstance(path, str)]


def _history(
    history: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, int], set[str]]:
    """Of ``history``, oldest first: the index of the last run that left
    each document incomplete, by path, and the paths of those a run held."""
    last_failed: dict[str, int] = {}
    held: set[str] = set()
    for at, extraction in enumerate(history):
        for path in extraction.get("incomplete") or ():
            last_failed[path] = at
        held.update(extraction.get("held") or ())
    return last_failed, held


def write_report(report: Report, directory: Path, now: datetime) -> Path | None:
    """Write ``report`` as JSON under ``directory``/documents/runs, once,
    under a temporary name renamed into place; ``None`` when it cannot."""
    target = directory / "documents" / "runs"
    try:
        target.mkdir(parents=True, exist_ok=True)
        execution = os.environ.get("HOPSWORKS_JOB_EXECUTION_ID", "local")
        path = target / f"{now.strftime('%Y%m%dT%H%M%SZ')}-{execution}.json"
        handle, temporary = tempfile.mkstemp(dir=target, suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump(asdict(report), out, indent=2, default=str)
        os.replace(temporary, path)
        return path
    except OSError:
        logger.exception("Could not write the run report under %s", target)
        return None


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="documents")
    parser.add_argument(
        "--scan",
        action="append",
        default=[],
        help="scan this document's pages without text: its path or document id",
    )
    parser.add_argument(
        "--scan-pages",
        type=int,
        default=SCAN_PAGES,
        help="most pages sent to the vision model in this run",
    )
    parser.add_argument(
        "--max-bytes", type=int, default=MAX_BYTES, help="largest file read"
    )
    parser.add_argument(
        "--passage-batch",
        type=int,
        default=PASSAGE_BATCH,
        help="most passages written before waiting for the vector database",
    )
    parser.add_argument(
        "--extract-calls",
        type=int,
        default=EXTRACT_CALLS,
        help="most model calls the extraction makes in this run",
    )
    args = parser.parse_args(argv)

    from auto_ontology.dal import document_requests
    from auto_ontology.documents.extract import LangchainModel
    from auto_ontology.documents.guard import configured
    from auto_ontology.documents.sources import DatasetFiles, IndexHashes
    from auto_ontology.hopsworks.client import feature_store, login
    from auto_ontology.hopsworks.config import load, system_directory
    from auto_ontology.hopsworks.system_record import configured_record
    from auto_ontology.jobs.runtime import (
        JOB_LEASE_WAIT_SECONDS,
        pipeline,
        publish_changes,
    )
    from auto_ontology.store import changes
    from auto_ontology.store.lease import held
    from auto_ontology.utils.embedding import embed_texts, get_embed_params
    from auto_ontology.utils.llm_invoke import get_llm_client

    config = load()
    if not config.documents:
        logger.info("ontology.yaml names no documents")
        return 0
    features = feature_store(config.feature_store)
    project = login()
    store = DocumentStore(
        features,
        system=config.name,
        prefix=config.feature_group_stem,
        dimension=config.embedding.dimension,
        passage_batch=args.passage_batch,
    )
    params = get_embed_params()
    with held(DOCUMENTS_LEASE):
        asked = document_requests.requests()
        run = DocumentsRun(
            config,
            DatasetFiles(project),
            store,
            embed=lambda texts: embed_texts(texts, params, "passage"),
            vision=lambda: VisionReader.configured(config),
            index_hashes=IndexHashes(features, project.name).hashes,
            scan=args.scan,
            requests=asked,
            scan_pages=args.scan_pages,
            max_bytes=args.max_bytes,
            guard=configured(),
        )
        report = run.run()
        document_requests.scans_done(report.scans_done)
        configured_record().documents_groups(list(store.names.values()), VERSION)
        with pipeline("documents", JOB_LEASE_WAIT_SECONDS) as published:
            start = changes.mark()
            report.extraction = extract_and_write(
                run,
                LangchainModel(get_llm_client),
                budget=args.extract_calls,
                match_embed=lambda texts: embed_texts(texts, params, "query"),
                history=recent_extractions(system_directory()),
            )
            publish_changes(published, "documents", start)
    # After the leases are released, which the compile job takes in its own
    # pod, and after the publication was accepted.
    report.compile = start_compile(
        bool(report.extraction.get("compile_inputs_changed"))
    )
    logger.info("Documents run: %s", json.dumps(asdict(report), default=str))
    written = write_report(report, system_directory(), datetime.now(UTC))
    if written is not None:
        logger.info("Run report: %s", written)
    if report.refused:
        logger.error("%s", report.refused)
    failed = (
        report.failures
        or report.refused
        or report.extraction.get("failed")
        or report.extraction.get("incomplete")
        or report.extraction.get("failed_calls")
    )
    return 1 if failed else 0
