# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The system's fast model on documents a member is about to add: what each
file is, and which files of a directory a sentence of theirs means.

:func:`samples` takes the beginning of each file's text, the first
:data:`SAMPLE_CHARS` characters, as the reader reads it, so a PDF is judged
by its text layer: a file of at most :data:`PARSE_BYTES`, or the first
:data:`HEAD_BYTES` of Markdown or text, is read in a worker process that is
killed past :data:`PARSE_SECONDS` and cannot map more than
:data:`WORKER_MEMORY` beyond what it started with, so that a malformed file
cannot stall the app or take its memory (:class:`Parser`). A file that
cannot be read, or a member's choice to send names only, leaves the file's
name alone to judge it by.
The text goes to the system's own fast model, which reads the same
documents for extraction, before personal identifiers are removed.

:func:`classify` answers one of the kinds a documents entry takes for each
path asked, and nothing for a path not asked; :func:`classify_entry` says
what an entry whose kinds say ``auto`` is, for the documents run that
first lists a file under it, from its file or the first
:data:`ENTRY_SAMPLE` files of its directory, by majority as Add documents
decides a directory; :func:`patterns` answers the
include and exclude patterns of a directory entry from the sentence and up
to :data:`MAX_NAMES` paths below the directory, without their content,
and refuses the whole answer when one pattern cannot be an entry's or a
list holds more than :data:`MAX_PATTERNS`, as hopsworks-ee's factory does:
dropping an ``include`` pattern would read more files than were asked for.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from multiprocessing.connection import Connection
from types import TracebackType
from typing import Any, Literal, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from auto_ontology.documents.model import EntryKinds, ReadDocument
from auto_ontology.documents.reader import format_of
from auto_ontology.hopsworks.config import pattern_problem
from auto_ontology.utils.llm_invoke import StrictLLMOutputModel

logger = logging.getLogger(__name__)

SAMPLE_CHARS = 2_000
#: Bytes of Markdown or text read for a sample, cut at a line: 2,000
#: characters in any encoding the reader takes.
HEAD_BYTES = 16 * 1024
#: The largest file read for a sample.
PARSE_BYTES = 16 * 1024 * 1024
PARSE_SECONDS = 20.0
#: Seconds a new worker may take to start, which the time a file is read in
#: does not count.
START_SECONDS = 60.0
#: What a worker sends once it can read.
READY = "ready"
#: Address space a worker may map beyond what it holds once started: twice
#: the most the reader's archive bounds let a file's parts expand to
#: (:data:`~auto_ontology.documents.reader.MAX_EXPANDED_BYTES`), so that a
#: file that parses to more fails in the worker, not in the app pod.
WORKER_MEMORY = 1024 * 1024 * 1024
#: Files classified in one request.
MAX_PATHS = 50
#: Paths below a directory the model is shown to write its patterns.
MAX_NAMES = 500
#: Patterns of each list an answer may hold, once each.
MAX_PATTERNS = 20
_REASON_CHARS = 200

#: What each kind the model answers is as a documents entry's ``kinds``.
KINDS = {
    "glossary": ["glossary"],
    "guide": ["guide"],
    "both": ["glossary", "guide"],
    "policy": ["policy"],
    "other": ["other"],
}

T = TypeVar("T", bound=BaseModel)
#: ``(messages, schema) -> answer``, ``None`` when the model did not answer.
Ask = Callable[[list[BaseMessage], type[T]], T | None]


def default_ask(messages: list[BaseMessage], schema: type[T]) -> T | None:
    from auto_ontology.utils.llm_invoke import safe_invoke_structured_nr

    return safe_invoke_structured_nr(messages, schema)


# region Samples


def text_of(document: ReadDocument) -> str:
    """The text of ``document``'s blocks in order, each under its heading
    where the heading changes, a table's header and rows one line each."""
    lines: list[str] = []
    heading: tuple[str, ...] = ()
    for block in document.blocks:
        if block.headings and block.headings != heading:
            lines.append(block.headings[-1])
        heading = block.headings
        if block.text:
            lines.append(block.text)
        for row in (block.header, *block.rows) if block.header else block.rows:
            lines.append(" | ".join(row))
    return "\n".join(lines)


def limit_memory(budget: int) -> None:
    """Cap the calling process's address space at what it maps now plus
    ``budget`` bytes, so that an allocation past it raises ``MemoryError``.
    For a worker process only: the cap cannot be raised again. Caps nothing
    where the platform has no ``/proc`` or no ``RLIMIT_AS``."""
    try:
        import resource

        with open("/proc/self/statm") as statm:
            mapped = int(statm.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = mapped + budget
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    except (ImportError, OSError, ValueError) as error:
        logger.warning("The worker that reads documents has no memory cap: %s", error)


def _serve(connection: Connection) -> None:
    """A worker's loop, within :data:`WORKER_MEMORY` of what it holds once
    started: :data:`READY` out once it can read, then a file's ``(name,
    bytes)`` in, the beginning of its text out, ``None`` for one that cannot
    be read or does not fit; ``None`` in ends it."""
    from auto_ontology.documents.reader import read

    limit_memory(WORKER_MEMORY)
    connection.send(READY)
    while True:
        item = connection.recv()
        if item is None:
            return
        name, data = item
        try:
            connection.send(text_of(read(name, data))[:SAMPLE_CHARS])
        except Exception:
            connection.send(None)


class Parser:
    """PDF, DOCX, XLSX and PPTX files read into text in a worker process,
    one at a time, each within ``seconds`` and the worker's
    :data:`WORKER_MEMORY`; a worker that overruns is killed, the file counts
    as unreadable and the next file gets a new worker. Use it in a ``with``
    block, which ends the worker."""

    def __init__(
        self,
        seconds: float = PARSE_SECONDS,
        serve: Callable[[Connection], None] = _serve,
    ) -> None:
        self._seconds = seconds
        self._serve = serve
        self._context = multiprocessing.get_context("spawn")
        self._worker: Any = None
        self._connection: Connection | None = None

    def __enter__(self) -> Parser:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop(gently=True)

    def _start(self) -> Connection | None:
        """The connection to a worker ready to read, started when there is
        none; ``None`` when one did not start in :data:`START_SECONDS`."""
        if self._connection is None:
            ours, theirs = self._context.Pipe()
            self._worker = self._context.Process(
                target=self._serve, args=(theirs,), daemon=True
            )
            self._worker.start()
            theirs.close()
            self._connection = ours
            try:
                ready = ours.poll(START_SECONDS) and ours.recv() == READY
            except (OSError, EOFError):
                ready = False
            if not ready:
                logger.warning("The worker that reads documents did not start")
                self._stop()
        return self._connection

    def _stop(self, *, gently: bool = False) -> None:
        if self._worker is None:
            return
        if gently and self._connection is not None:
            try:
                self._connection.send(None)
                self._worker.join(1.0)
            except (OSError, EOFError):
                pass
        if self._worker.is_alive():
            self._worker.kill()
            self._worker.join()
        if self._connection is not None:
            self._connection.close()
        self._worker = self._connection = None

    def text(self, name: str, data: bytes) -> str | None:
        """The beginning of the text of the file ``name`` holding ``data``;
        ``None`` when it cannot be read within the time allowed."""
        connection = self._start()
        if connection is None:
            return None
        try:
            connection.send((name, data))
            if connection.poll(self._seconds):
                return connection.recv()
        except (OSError, EOFError):
            logger.warning("The worker reading %s ended", name)
        else:
            logger.warning("Reading %s took over %.0f s; stopped", name, self._seconds)
        self._stop()
        return None


def samples(
    paths: Sequence[str],
    read: Callable[[str, int], bytes],
    *,
    read_text: bool = True,
    parser: Callable[[], Parser] = Parser,
) -> dict[str, str | None]:
    """The beginning of each file's text by path, ``None`` for one judged
    by its name: every file unless ``read_text``, and one that ``read``
    (``(path, max_bytes) -> bytes``) or its parser cannot read."""
    found: dict[str, str | None] = dict.fromkeys(paths)
    if not read_text:
        return found
    with parser() as parsing:
        for path in paths:
            kind = format_of(path)
            if kind is None:
                continue
            try:
                data = read(path, PARSE_BYTES)
            except Exception as error:
                logger.warning("Cannot read %s for a sample: %s", path, error)
                continue
            if kind in ("markdown", "text") and len(data) > HEAD_BYTES:
                head = data[:HEAD_BYTES]
                data = head[: head.rfind(b"\n") + 1] or head
            found[path] = parsing.text(path, data)
    return found


# endregion
# region Kinds


class FileKind(StrictLLMOutputModel):
    path: str
    kind: Literal["glossary", "guide", "both", "policy", "other"]
    reason: str


class FileKinds(StrictLLMOutputModel):
    files: list[FileKind]


_CLASSIFY = """\
You sort an organisation's documents before they are read into an ontology \
of its data. Say what each file is:
- glossary: it defines the organisation's terms, codes or abbreviations, as \
a glossary, a list of codes or a data dictionary does.
- guide: it describes how work is done or should be done: processes and \
procedures with their steps, the roles that perform them and the systems \
they use, guidelines or business rules, as a handbook, a how-to, a process \
description or a set of guidelines does.
- both: it does both, as a handbook with a glossary in it does.
- policy: it states rules the organisation's work must follow, as a policy, \
a regulation, a code of conduct or terms and conditions do.
- other: it is none of these but is worth searching, as a notice, a report, \
minutes or a letter is.
Answer each file once, by its path exactly as given, with a reason of at \
most twelve words. Judge a file by its text when the text is given, else by \
its name and path."""


def classify_message(found: Mapping[str, str | None]) -> str:
    parts = []
    for path, text in found.items():
        if text:
            parts.append(f"File: {path}\nText:\n{text}")
        else:
            parts.append(f"File: {path}\n(name only)")
    return "\n\n".join(parts)


def classify(
    found: Mapping[str, str | None], ask: Ask = default_ask
) -> list[dict[str, Any]] | None:
    """Each path of ``found`` the model answered, once, in the order asked,
    with ``kinds`` as an entry takes them, the model's ``reason`` and
    whether it was judged by its text (``read``) rather than its name alone;
    ``None`` when the model did not answer."""
    answer = ask(
        [SystemMessage(_CLASSIFY), HumanMessage(classify_message(found))], FileKinds
    )
    if answer is None:
        return None
    kinds = {}
    for item in answer.files:
        if item.path in found and item.path not in kinds:
            kinds[item.path] = item
    return [
        {
            "path": path,
            "kinds": KINDS[kinds[path].kind],
            "reason": kinds[path].reason.strip()[:_REASON_CHARS],
            "read": bool(found[path]),
        }
        for path in found
        if path in kinds
    ]


#: Files a directory entry whose kinds say ``auto`` is classified by, as
#: Add documents classifies a directory.
ENTRY_SAMPLE = 5
#: Why an entry whose kinds say ``auto`` has no kinds.
UNREADABLE = "none of its files could be read"
NO_ANSWER = "the fast model did not answer"
_COUNTED = re.compile(r"\d+ of \d+ of its files read as [a-z ]+")


def by_majority(answers: Sequence[Mapping[str, Any]]) -> EntryKinds | None:
    """The kinds most of :func:`classify`'s ``answers`` give, the earliest
    answered among as many, with the model's reason for one answer and how
    many of the files read so for several; ``None`` for no answer."""
    if not answers:
        return None
    votes = Counter(tuple(answer["kinds"]) for answer in answers)
    kinds, count = votes.most_common(1)[0]
    if len(answers) == 1:
        return EntryKinds(kinds, answers[0]["reason"])
    return EntryKinds(
        kinds, f"{count} of {len(answers)} of its files read as {' and '.join(kinds)}"
    )


def classify_entry(
    paths: Sequence[str],
    read: Callable[[str, int], bytes],
    *,
    ask: Ask = default_ask,
    parser: Callable[[], Parser] = Parser,
) -> EntryKinds:
    """What an entry whose kinds say ``auto`` is, from ``paths``, its file
    or the first :data:`ENTRY_SAMPLE` files its directory selects, as
    :func:`samples` reads them and :func:`classify` answers for the ones
    read, by :func:`by_majority`. ``kinds`` is ``None``, with why, when no
    sample could be read or the model gave no answer. The system's models
    already read these documents for extraction, so the samples expose
    nothing new."""
    found = {
        path: text for path, text in samples(paths, read, parser=parser).items() if text
    }
    if not found:
        return EntryKinds(None, UNREADABLE)
    answered = by_majority(classify(found, ask) or [])
    if answered is None:
        return EntryKinds(None, NO_ANSWER)
    return answered


def content_free_reason(found: EntryKinds) -> str | None:
    """``found``'s reason as a member who may not read the entry's
    passages sees it: how many of its files read as which kinds, or why it
    has none, neither of which holds a file's text; ``None`` for the
    model's own reason, which may quote it."""
    if found.reason in (UNREADABLE, NO_ANSWER) or _COUNTED.fullmatch(found.reason):
        return found.reason
    return None


# endregion
# region Patterns


class Patterns(StrictLLMOutputModel):
    include: list[str]
    exclude: list[str]
    explanation: str


_PATTERNS = """\
You turn a member's description of which files of a directory to read into \
shell patterns. A pattern is matched against a file's path below the \
directory, such as orders/2026/notes.pdf: * matches any characters, / \
included, ? one character, and [abc] one of those; matching is \
case-sensitive, so cover each case the names show.
include: patterns a file must match one of to be read; empty for every \
file. exclude: patterns no file that is read matches.
Write only what the description asks for, as short as the names allow. \
explanation: in one short sentence, which files the patterns read."""


def patterns_message(directory: str, request: str, names: Sequence[str]) -> str:
    extensions = Counter(
        name.rsplit(".", 1)[1].lower() if "." in name.rsplit("/", 1)[-1] else "none"
        for name in names
    )
    shown = names[:MAX_NAMES]
    lines = [
        f"Directory: {directory}",
        f"Description: {request}",
        "Extensions: " + ", ".join(f"{ext} {n}" for ext, n in extensions.most_common()),
        f"Files below it ({len(shown)} of {len(names)}):",
        *shown,
    ]
    return "\n".join(lines)


class PatternsRefused(ValueError):
    """The model answered a pattern that cannot be an entry's, or too many."""


def _checked(found: Sequence[str]) -> list[str]:
    """The model's patterns without the spaces around them, each once, as
    a member would save them; checked as saved."""
    kept: list[str] = []
    for answered in found:
        pattern = answered.strip()
        problem = pattern_problem(pattern)
        if problem is not None:
            raise PatternsRefused(
                f"The model answered a pattern that cannot be used: {problem} "
                "Try other words."
            )
        if pattern not in kept:
            kept.append(pattern)
    if len(kept) > MAX_PATTERNS:
        raise PatternsRefused(
            f"The model answered more than {MAX_PATTERNS} patterns. Try other words."
        )
    return kept


def patterns(
    directory: str, request: str, names: Sequence[str], ask: Ask = default_ask
) -> Patterns | None:
    """The patterns of ``request`` over ``names``, the paths below
    ``directory``, each once; ``None`` when the model did not answer.
    Raises :class:`PatternsRefused` for an answer with a pattern that cannot
    be an entry's (:func:`~auto_ontology.hopsworks.config.pattern_problem`)
    or more than :data:`MAX_PATTERNS` in a list."""
    answer = ask(
        [
            SystemMessage(_PATTERNS),
            HumanMessage(patterns_message(directory, request, names)),
        ],
        Patterns,
    )
    if answer is None:
        return None
    return Patterns(
        include=_checked(answer.include),
        exclude=_checked(answer.exclude),
        explanation=answer.explanation.strip()[:_REASON_CHARS],
    )


# endregion
