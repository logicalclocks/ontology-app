# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A member's Cypher statement, run read-only on the ontology graph
(HWORKS-3744).

The system's owner reads the generation the app serves, on the reader
threads of the app's :class:`~auto_ontology.store.serving.GraphService`;
a Data owner who is not reads the project's copy of the newest generation
that has one, which leaves out what an Observer may not see
(:mod:`auto_ontology.store.allowlist`). Both are opened read-only, so relate
refuses a statement that writes. Earlier generations and the vectors store
are not offered.

relate 1.7.0 materialises every row of a statement before the first is
fetched, and a statement wrapped as ``CALL () { ... } RETURN * LIMIT n`` too,
inside the subquery. So a statement runs with ``LIMIT <limit + 1>``
appended, which stops the work at the rows asked for when the plan
streams, or as written when it ends with a ``LIMIT`` of its own of at most
``limit`` rows; either only once relate's plan of it (``EXPLAIN``) shows
that ``LIMIT`` capping its top operator, so a ``UNION`` of the statement's
own branches, the last of which alone it caps, is refused before it runs,
and so is any other statement (:func:`_execute`). One deadline bounds the
statement and the conversion of its rows.

relate 1.7.0 refuses ``LOAD CSV`` of a local file unless
``RELATE_LOAD_CSV_DIR`` names a directory, and of a remote source, which
its Python API cannot enable; that API has no option that turns off file
import or procedures. So ``LOAD CSV`` and a call of any procedure but those
that read the graph (:data:`READ_PROCEDURES`) are refused where the plan
shows them (:func:`_judged`), and, since it does not show every subquery's
clauses, wherever the statement holds them, read as relate reads it,
without its comments and string literals (:func:`check`).
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, time as clock_time
from pathlib import Path
from typing import Any

import relate

from auto_ontology.graph import reader
from auto_ontology.store.serving import Snapshot

GRAPH = "graph"
COPY = "copy"
TIMEOUT_SECONDS = 10.0
DEFAULT_LIMIT = 200
MAX_LIMIT = 1000
#: A cell's compact JSON is cut to this many characters, and an answer's
#: columns and rows stop before their JSON passes this many bytes.
CELL_CHARACTERS = 4096
ANSWER_BYTES = 2 * 1024 * 1024
#: Each reader holds the whole copy in memory: one, and statements queue.
COPY_READERS = 1

#: The procedures of relate 1.7.0 a statement may call: those that read the
#: graph, its schema and its indexes, and the engine's version.
READ_PROCEDURES = frozenset(
    {
        "db.index.fulltext.listAvailableAnalyzers",
        "db.index.fulltext.queryNodes",
        "db.index.fulltext.queryRelationships",
        "db.index.vector.queryNodes",
        "db.index.vector.queryRelationships",
        "db.info",
        "db.labels",
        "db.ping",
        "db.propertyKeys",
        "db.relationshipTypes",
        "db.schema.nodeTypeProperties",
        "db.schema.relTypeProperties",
        "db.schema.visualization",
        "dbms.components",
        "dbms.info",
    }
)
_WORD = re.compile(r"[^\W\d]\w*")
_TIMED_OUT = "StatementTimeout"


#: Statements a pod runs at once; one on the graph store, so that a long one
#: leaves a reader of the served generation to the app's other requests.
SLOTS = 2
GRAPH_SLOTS = 1
_slots = threading.BoundedSemaphore(SLOTS)
_graph_slots = threading.BoundedSemaphore(GRAPH_SLOTS)


class Refused(ValueError):
    """The statement is not run here."""


class TimedOut(Exception):
    """The statement ran past :data:`TIMEOUT_SECONDS` and was stopped."""


class Busy(Exception):
    """As many statements as the pod runs at once are running."""


@contextmanager
def slot(store: str) -> Iterator[None]:
    """Hold one of the pod's slots for a statement on ``store`` for the
    block. Raises :class:`Busy` at once when none is free."""
    held = [_slots] if store == COPY else [_slots, _graph_slots]
    taken = []
    try:
        for semaphore in held:
            if not semaphore.acquire(blocking=False):
                raise Busy(
                    f"{SLOTS} Cypher statements run at once, {GRAPH_SLOTS} on the "
                    "graph store: try again when one has finished"
                )
            taken.append(semaphore)
        yield
    finally:
        for semaphore in taken:
            semaphore.release()


@dataclass(frozen=True)
class Answer:
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool
    ms: int


def check(statement: str) -> str:
    """The statement as it is run: without a trailing ``;``. Raises
    :class:`Refused` for ``LOAD CSV``, and for a ``CALL`` that may call a
    procedure not in :data:`READ_PROCEDURES`, wherever they are and
    whatever comes before them: a ``CALL`` followed by a name whose parts
    are joined by dots, or by one name and ``(`` unless that name is a
    word of Cypher's (:data:`_CYPHER_WORDS`), as after a variable named
    ``call``. What a comment or a string literal holds is not read.
    Inside an ``EXISTS``, ``COUNT`` or ``COLLECT`` subquery this is the
    only check: relate's plan does not show its clauses
    (:func:`_judged`)."""
    tokens = list(_tokens(statement))
    for at, token in enumerate(tokens):
        if _is(token, "LOAD") and at + 1 < len(tokens) and _is(tokens[at + 1], "CSV"):
            raise Refused(_LOAD_CSV_REFUSED)
        if _is(token, "CALL"):
            name = _procedure(tokens, at + 1)
            if name is not None and name not in READ_PROCEDURES:
                raise Refused(_procedure_refused(name))
    return statement.strip().rstrip(";").rstrip()


_LOAD_CSV_REFUSED = (
    "LOAD CSV is not run here: the Cypher tab only reads the ontology graph"
)
_UNION_REFUSED = (
    "UNION is not run here: the Cypher tab bounds a statement by the LIMIT it "
    "appends, which caps only the last branch of a union, and relate builds "
    "every row of the others; run each branch on its own, or the union in a "
    "CALL subquery"
)


def _procedure_refused(name: str) -> str:
    return (
        f"CALL {name} is not run here: the Cypher tab calls only the "
        f"procedures that read the graph: {', '.join(sorted(READ_PROCEDURES))}"
    )


_KEYWORD = "word"
_NAME = "name"
_SYMBOL = "symbol"
_LITERAL = "literal"
#: The operators and clause keywords of Cypher 5 and 25: after a variable
#: named ``call``, one of them followed by ``(`` is not a procedure.
_CYPHER_WORDS = frozenset(
    """
    ALL AND ANY AS ASC ASCENDING BY CALL CASE COLLECT CONTAINS COUNT CREATE
    DELETE DESC DESCENDING DETACH DISTINCT ELSE END ENDS EXISTS FALSE FILTER
    FINISH FOREACH IN IS LET LIMIT LOAD MATCH MERGE NEXT NONE NOT NULL OFFSET
    ON OPTIONAL OR ORDER REMOVE RETURN SET SHORTEST SINGLE SKIP STARTS THEN
    TRUE UNION UNWIND USE WHEN WHERE WITH XOR YIELD
    """.split()
)


def _tokens(statement: str) -> Iterator[tuple[str, str]]:
    """The words, quoted names, string literals and symbols of
    ``statement`` as relate 1.7.0 splits it, without comments, and each
    string literal as an empty one: a ``//`` comment ends at a newline
    only, a ``/* */`` one does not nest, a backslash escapes the next
    character of a string, and a doubled backtick is one backtick of a
    quoted name."""
    at, end = 0, len(statement)
    while at < end:
        char = statement[at]
        if char.isspace():
            at += 1
        elif statement.startswith("//", at):
            newline = statement.find("\n", at)
            at = end if newline < 0 else newline + 1
        elif statement.startswith("/*", at):
            close = statement.find("*/", at + 2)
            at = end if close < 0 else close + 2
        elif char in "'\"":
            at += 1
            while at < end and statement[at] != char:
                at += 2 if statement[at] == "\\" else 1
            at += 1
            yield _LITERAL, ""
        elif char == "`":
            name: list[str] = []
            at += 1
            while at < end:
                if statement.startswith("``", at):
                    name.append("`")
                    at += 2
                elif statement[at] == "`":
                    break
                else:
                    name.append(statement[at])
                    at += 1
            at += 1
            yield _NAME, "".join(name)
        elif found := _WORD.match(statement, at):
            at = found.end()
            yield _KEYWORD, found.group()
        else:
            at += 1
            yield _SYMBOL, char


def _is(token: tuple[str, str], word: str) -> bool:
    return token[0] == _KEYWORD and token[1].upper() == word


def _procedure(tokens: list[tuple[str, str]], at: int) -> str | None:
    """The procedure the ``CALL`` before ``tokens[at]`` may call: the names
    from ``at`` joined by dots, when there are several, or the one when
    ``(`` follows it and it is not a word of :data:`_CYPHER_WORDS`;
    ``None`` otherwise, as for a ``CALL { }`` or ``CALL ( ) { }`` subquery
    and a variable named ``call`` in an expression. relate 1.7.0 names
    every procedure with a dot, and calls one without ``(`` only as the
    whole statement, which takes no appended ``LIMIT``."""
    start = at
    parts: list[str] = []
    while at < len(tokens) and tokens[at][0] in (_KEYWORD, _NAME):
        parts.append(tokens[at][1])
        at += 1
        if at + 1 < len(tokens) and tokens[at] == (_SYMBOL, "."):
            at += 1
        else:
            break
    if len(parts) > 1:
        return ".".join(parts)
    if not parts or at >= len(tokens) or tokens[at] != (_SYMBOL, "("):
        return None
    if tokens[start][0] == _KEYWORD and parts[0].upper() in _CYPHER_WORDS:
        return None
    return parts[0]


_DIGITS = frozenset("0123456789")


def _own_limit(statement: str) -> int | None:
    """The rows of the ``LIMIT`` that ends ``statement``, written as a
    number; ``None`` when it ends otherwise."""
    tokens = list(_tokens(statement))
    digits: list[str] = []
    while tokens and tokens[-1][0] == _SYMBOL and tokens[-1][1] in _DIGITS:
        digits.append(tokens.pop()[1])
    if digits and tokens and _is(tokens[-1], "LIMIT"):
        return int("".join(reversed(digits)))
    return None


def _plan(
    db: relate.Connection, statement: str, parameters: dict[str, Any]
) -> Mapping[str, Any]:
    """The top operator of relate's plan of ``statement``, compiled and not
    run. Raises relate's error for a statement it cannot compile."""
    return db.execute(f"EXPLAIN\n{statement}", parameters).consume().plan["root"]


def _judged(top: Mapping[str, Any]) -> Mapping[str, Any]:
    """``top`` once no operator of the plan under it is a ``UNION`` of the
    statement's own branches, a ``LOAD CSV`` or a call of a procedure not
    in :data:`READ_PROCEDURES`. Raises :class:`Refused`. relate 1.7.0 shows
    the clauses of a ``CALL { }`` subquery under its operator, where a
    ``UNION`` is the subquery's and the ``LIMIT`` after it caps its rows;
    an ``EXISTS``, ``COUNT`` or ``COLLECT`` subquery not at all, and a
    call of ``db.create.*`` as a subquery without its name: :func:`check`
    reads those. A stage after ``NEXT`` is shown under the one before it,
    whose own ``LIMIT`` does not cap a ``UNION`` there."""
    found = [(top, False)]
    while found:
        operator, in_subquery = found.pop()
        name = str(operator.get("operator") or "")
        if name.startswith("Union") and not in_subquery:
            raise Refused(_UNION_REFUSED)
        if "LoadCSV" in name:
            raise Refused(_LOAD_CSV_REFUSED)
        if "Procedure" in name:
            called = str(operator.get("details") or "").split("(", 1)[0].strip()
            if called not in READ_PROCEDURES:
                raise Refused(_procedure_refused(called))
        in_subquery = in_subquery or name == "CallSubquery"
        found.extend((under, in_subquery) for under in operator.get("children") or [])
    return top


def _limited(top: Mapping[str, Any]) -> bool:
    """Whether a ``LIMIT`` caps what the plan's top operator answers, all
    the rows of the statement. relate 1.7.0 writes it as the last of the
    operator's details, ``limit``, without its rows; a grouping key named
    ``limit`` is listed before ``aggregation``."""
    details = str(top.get("details") or "")
    return details.rsplit(",", 1)[-1].strip() == "limit"


def _execute(
    db: relate.Connection,
    statement: str,
    parameters: dict[str, Any],
    limit: int,
    deadline: float,
) -> relate.Cursor:
    """``statement`` run with ``LIMIT <limit + 1>`` appended, once relate's
    plan of it shows that ``LIMIT`` capping its top operator; or as written
    when relate cannot take that after it, it ends with a ``LIMIT`` of its
    own of at most ``limit`` rows, and the plan shows that one capping its
    top operator. Raises :class:`Refused` before anything runs for a plan
    :func:`_judged` refuses and for any other statement relate compiles;
    relate's error for one it does not."""
    db.statement_timeout = TIMEOUT_SECONDS
    appended = f"{statement}\nLIMIT {limit + 1}"
    try:
        top = _judged(_plan(db, appended, parameters))
    except relate.ProgrammingError as error:
        if error.stage != "compile":
            raise
    else:
        if not _limited(top):
            raise Refused(
                f"relate's plan of the statement does not cap all of its rows by "
                f"the LIMIT {limit + 1} the Cypher tab appends, and relate would "
                "build every one of them: write a statement that reads and ends "
                "with RETURN"
            )
        # The LIMIT bounds the rows the statement answers; nothing bounds
        # what relate holds at once on the way. Each value it builds, a
        # subquery's rows, the input of a sort or DISTINCT, an
        # aggregation's list or the answer's rows, stops at its own
        # 256 MiB, and the statement at the deadline, 10 s; several values
        # under 256 MiB each may be held together, as by a subquery run per
        # row: five of 240 MB peaked at 750 MiB on relate 1.5.0, under a
        # RELATE_CONCURRENT_LOGICAL_WORKSPACE_LIMIT of 512 MiB too.
        db.statement_timeout = _left(deadline)
        return db.execute(appended, parameters)
    db.statement_timeout = _left(deadline)
    top = _judged(_plan(db, statement, parameters))
    own = _own_limit(statement)
    if own is not None and own <= limit and _limited(top):
        db.statement_timeout = _left(deadline)
        return db.execute(statement, parameters)
    if own is not None and own > limit:
        raise Refused(
            f"The statement's LIMIT {own} is above the {limit} rows asked for, "
            "and relate would build every one of them: lower it to at most "
            f"{limit}, or leave it out and the Cypher tab appends LIMIT {limit + 1}"
        )
    raise Refused(
        f"The Cypher tab runs a statement with LIMIT {limit + 1} appended, which "
        "stops relate at the rows asked for, and relate cannot take it after "
        "this one: write a statement that reads and ends with RETURN, without "
        "a LIMIT of its own, and give a procedure call YIELD and RETURN, as in "
        "CALL db.labels() YIELD label RETURN label"
    )


def _left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimedOut("the time limit passed")
    return left


def run(
    db: relate.Connection,
    statement: str,
    parameters: dict[str, Any] | None,
    limit: int,
) -> Answer:
    """Run the checked ``statement`` on the read-only connection ``db``, on
    its own thread, and return at most ``limit`` rows, each value as JSON:
    a node as its ``labels`` and ``properties``, a relationship as its
    ``type`` and ``properties``, a path as its ``nodes`` and
    ``relationships``, a temporal value in ISO 8601, anything else JSON
    cannot hold as its text. A value whose compact JSON passes
    :data:`CELL_CHARACTERS` is that JSON cut, and the rows stop before the
    JSON of the columns and rows passes :data:`ANSWER_BYTES`.

    Raises :class:`TimedOut` when the statement and the conversion of its
    rows run past :data:`TIMEOUT_SECONDS` together, and ``relate.Error``
    for a statement relate refuses or fails. The connection's own time
    limit is restored."""
    previous = db.statement_timeout
    started = time.monotonic()
    deadline = started + TIMEOUT_SECONDS
    try:
        cursor = _execute(db, statement, parameters or {}, limit, deadline)
        records = cursor.fetchmany(limit + 1)
    except relate.OperationalError as error:
        if error.kind == _TIMED_OUT:
            raise TimedOut(str(error)) from error
        raise
    finally:
        db.statement_timeout = previous
    ms = round((time.monotonic() - started) * 1000)
    columns = list(cursor.columns)
    rows, truncated = _rows(columns, records[:limit], deadline)
    _check_deadline(deadline)
    return Answer(columns, rows, truncated or len(records) > limit, ms)


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise TimedOut("the time limit passed while its rows were read")


def _size(found: Any) -> int:
    return len(json.dumps(found, ensure_ascii=False, separators=(",", ":")).encode())


def _rows(
    columns: list[str], records: list[Any], deadline: float
) -> tuple[list[list[Any]], bool]:
    """The cells of ``records`` converted one at a time, and whether any was
    cut or the rows stopped at :data:`ANSWER_BYTES`: the bytes of
    ``[columns, rows]`` as compact JSON."""
    size = _size(columns) + len("[,[]]")
    rows: list[list[Any]] = []
    truncated = False
    for record in records:
        row: list[Any] = []
        grown = len("[]") + (1 if rows else 0)
        for column in columns:
            cell, cut = _cell(record[column], deadline)
            truncated |= cut
            row.append(cell)
            grown += _size(cell) + (1 if len(row) > 1 else 0)
            if size + grown > ANSWER_BYTES:
                return rows, True
        rows.append(row)
        size += grown
    return rows, truncated


def _cell(found: Any, deadline: float) -> tuple[Any, bool]:
    _check_deadline(deadline)
    if isinstance(found, str):
        if len(found) <= CELL_CHARACTERS:
            return found, False
        return found[:CELL_CHARACTERS] + "...", True
    text = _Json(CELL_CHARACTERS, deadline)
    try:
        text.value(found)
    except _Full:
        return "".join(text.pieces)[:CELL_CHARACTERS] + "...", True
    return json.loads("".join(text.pieces)), False


class _Full(Exception):
    pass


class _Json:
    """A value's compact JSON, written a piece at a time; raises
    :class:`_Full` once it passes ``room`` characters, and
    :class:`TimedOut` once ``deadline`` passes, so a large value costs no
    more than its first ``room`` characters."""

    def __init__(self, room: int, deadline: float) -> None:
        self.pieces: list[str] = []
        self.size = 0
        self.room = room
        self.deadline = deadline

    def put(self, piece: str) -> None:
        self.pieces.append(piece)
        self.size += len(piece)
        if self.size > self.room:
            raise _Full
        _check_deadline(self.deadline)

    def text(self, found: str) -> None:
        self.put(json.dumps(found[: self.room - self.size + 1], ensure_ascii=False))

    def value(self, found: Any) -> None:
        if found is None or isinstance(found, (bool, int)):
            self.put(json.dumps(found))
        elif isinstance(found, float):
            self.put(json.dumps(found) if math.isfinite(found) else f'"{found}"')
        elif isinstance(found, str):
            self.text(found)
        elif isinstance(found, relate.Node):
            self.put('{"labels":')
            self.value(list(found.labels))
            self.put(',"properties":')
            self.entries(found.items())
            self.put("}")
        elif isinstance(found, relate.Relationship):
            self.put('{"type":')
            self.text(found.type)
            self.put(',"properties":')
            self.entries(found.items())
            self.put("}")
        elif isinstance(found, relate.Path):
            self.put('{"nodes":')
            self.value(found.nodes)
            self.put(',"relationships":')
            self.value(found.relationships)
            self.put("}")
        elif isinstance(found, Mapping):
            self.entries(found.items())
        elif isinstance(found, (list, tuple, set, frozenset)):
            self.put("[")
            for n, inner in enumerate(found):
                if n:
                    self.put(",")
                self.value(inner)
            self.put("]")
        elif isinstance(found, (date, clock_time)):
            self.text(found.isoformat())
        elif isinstance(found, bytes):
            self.text(f"<{len(found)} bytes>")
        else:
            self.text(str(found))

    def entries(self, items: Iterable[tuple[Any, Any]]) -> None:
        self.put("{")
        for n, (key, inner) in enumerate(items):
            self.put(
                ("," if n else "") + json.dumps(str(key), ensure_ascii=False) + ":"
            )
            self.value(inner)
        self.put("}")


# ---------------------------------------------------------------------------
# The project's copy
# ---------------------------------------------------------------------------


@dataclass
class _Open:
    copy: reader.Checkpoint
    snapshot: Snapshot
    users: int = 0


@dataclass
class CopyReaders:
    """The project's copy, open read-only on reader threads of its own, for
    every member's statements; a newer copy found by the next statement
    replaces it, and the one it replaced closes once its last statement
    ends. ``find`` is :func:`auto_ontology.graph.reader.project_copy`."""

    find: Callable[[], reader.Checkpoint] = reader.project_copy
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _open: _Open | None = None

    @contextmanager
    def reading(self) -> Iterator[tuple[reader.Checkpoint, Snapshot]]:
        """The newest copy and its snapshot, kept open for the block.
        Raises what ``find`` raises: :class:`reader.GraphNotPublishedError`
        before a job built a copy."""
        found = self.find()
        with self._lock:
            current = self._open
            if current is None or current.copy.path != found.path:
                current = _Open(found, _snapshot(found.path))
                self._retire(self._open)
                self._open = current
            current.users += 1
        try:
            yield current.copy, current.snapshot
        finally:
            with self._lock:
                current.users -= 1
                if current is not self._open:
                    self._retire(current)

    def close(self) -> None:
        """Close the copy open now; for a stopping app."""
        with self._lock:
            current, self._open = self._open, None
            self._retire(current)

    @staticmethod
    def _retire(found: _Open | None) -> None:
        if found is not None and not found.users:
            found.snapshot.close()


def _snapshot(path: Path) -> Snapshot:
    return Snapshot(path, readers=COPY_READERS, name="cypher-copy")
