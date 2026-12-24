# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A semantic project of the ``hopsworks`` client, as publication, the
mirror and chat use it (HWORKS-4265).

The semantic layer is MetricFlow v2. A semantic project's definitions are
datasets over feature groups, each with calculations and relationships, and
its served build answers MetricFlow SQL: ``SELECT`` statements over those
tables, a metric read with ``AGG(<metric>)`` and a field across a
relationship as ``<relationship>.<field>``.

:class:`Project` wraps the client's ``SemanticProject``. Its definition
files and builds are read and written as the process's Hopsworks login. Its
gateway calls (:meth:`Project.catalog`, :meth:`Project.plan`,
:meth:`Project.execute`) are sent as the process's login too, unless the
project was bound to a member with :meth:`Project.as_member`: then each
carries that member's token, which the client sends in place of the login
and stores nowhere. A bound project lives for one request.

:class:`Catalog` is what the gateway says a served build holds, and
:class:`QueryRequest` a query as chat plans it and the UI shows it, which
:mod:`auto_ontology.hopsworks.semantic_sql` renders as MetricFlow SQL.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import sqlglot
import sqlglot.expressions as exp

#: The states of a build that is over (``SemanticBuild.status``).
FINAL = frozenset({"VALID", "INVALID", "FAILED"})
_PRECONDITION_FAILED = 412
_NOT_FOUND = 404
_BAD_REQUEST = 400
_ENGINE_FAILED = 502
#: The gateway's codes of a query it refuses as written and of one Trino
#: failed (``hopsworks-semantic-gateway`` ``Api``, ``Executor``).
_INVALID_QUERY = "SEMANTIC_LAYER_INVALID_QUERY"
_EXECUTION_FAILED = "SEMANTIC_LAYER_EXECUTION_FAILED"
#: Trino's analysis errors that a metric's own SQL causes, and the same
#: statement meets every time, placed in the statement (``line 1:8: ...``)
#: right after the JDBC driver's ``Query failed (#id): ``. Any other placed
#: error is not one: a missing catalog, schema or table, a denied column or
#: a view Trino could not analyze say what the login reaches or how a source
#: is defined, and a view's own error comes wrapped
#: (``Failed analyzing stored view '...': line 3:8: ...``).
_DEFINITION_ERROR = re.compile(
    r"(?:Query failed \(#[^)]*\): )?line \d+:\d+: (?:"
    r"Column '[^']*' (?:cannot be resolved|is ambiguous)"
    r"|Function '[^']*' not registered"
    r"|Unexpected parameters \("
    r"|Cannot apply operator"
    r"|Cannot cast "
    r"|Cannot nest aggregations"
    r"|'.*' must be an aggregate expression or appear in GROUP BY clause"
    r"|(?:WHERE|HAVING) clause must evaluate to a boolean"
    r"|All \w+ (?:results|operands) must be the same type"
    r"|Unknown type"
    r"|mismatched input"
    r"|extraneous input"
    r")"
)
_PLACED = re.compile(r"\bline \d+:\d+: ")
#: Trino's message for a statement its analysis refuses, placed in the
#: statement itself; a view's own error comes wrapped, after the place of
#: the view.
_ANALYSIS = re.compile(r"(?:Query failed \(#[^)]*\): )?line \d+:\d+: ")
#: How Trino's message for what the login may not read begins.
_ACCESS_DENIED = "Access Denied: "

#: The kinds of a catalog field a query can select, group and filter by.
VALUE_KINDS = frozenset({"column", "calculation", "attribute", "key", "role"})
#: The kinds of a table a query's group-bys can be read from.
ROW_TABLES = frozenset({"dataset", "entity"})
METRIC = "metric"
#: Relationships a group-by follows from its table, at most.
MAX_HOPS = 2
#: What joins the relationships and the field of a group-by's name, as the
#: catalog and MetricFlow SQL join them: ``customer.city.name``.
PATH = "."
#: What a time group-by's name has before its grain: ``order_date:month``.
GRAIN = ":"
TIME = "TIME"
CATEGORICAL = "CATEGORICAL"
_DATE_GRAINS = ("day", "week", "month", "quarter", "year")
_TIMESTAMP_GRAINS = ("hour", *_DATE_GRAINS)
#: Types whose values the gateway does not return as a cell.
_UNREADABLE = frozenset({"json", "array", "map", "row", "struct"})


def base_type(data_type: str | None) -> str:
    """The type name without its parameters: ``timestamp`` of
    ``timestamp(0) with time zone``, ``decimal`` of ``decimal(10,2)``."""
    return re.split(r"[(<\s]", (data_type or "").strip().lower(), maxsplit=1)[0]


def split_grain(name: str) -> tuple[str, str | None]:
    """A group-by's name apart from its grain: ``("order_date", "month")``
    of ``order_date:month``."""
    path, _, grain = name.partition(GRAIN)
    return path, grain or None


def own_name(name: str, table: str | None) -> str:
    """``name``, which may name a field or a metric of ``table`` with the
    table as SQL does, by its name in the table."""
    return name.removeprefix(f"{table}{PATH}") if table else name


def own_order(name: str, table: str | None) -> str:
    """An ``order_by`` entry, its leading ``-`` kept, as :func:`own_name`."""
    descending = "-" if name.startswith("-") else ""
    return descending + own_name(name.lstrip("- "), table)


def _plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "column"


#: Field names that say nothing without what they are of.
_GENERIC = frozenset(
    "code count date description id key kind label name number status time title "
    "type value".split()
)


def column_names(group_by: Sequence[str], metrics: Sequence[str]) -> tuple[str, ...]:
    """What the columns of a query are called, in order: each group-by by
    its field, after the last relationship it is read over where the field
    alone says nothing (:data:`_GENERIC`), and its grain: ``order_date_month``
    for ``sales_orders.order_date:month``, ``state_province_name`` for
    ``city.state_province.name``; each metric by its name. Two that would be
    alike take in the relationships before, then a number."""
    steps = []
    for name in group_by:
        path, grain = split_grain(name)
        own = [_plain(step) for step in path.split(PATH)]
        steps.append((own, f"_{_plain(grain)}" if grain else ""))

    def named(position: int, kept: int) -> str:
        own, grain = steps[position]
        return "_".join(own[-kept:]) + grain

    kept = [2 if len(own) > 1 and own[-1] in _GENERIC else 1 for own, _ in steps]
    taken = set(metrics)
    while True:
        made = [named(position, kept[position]) for position in range(len(steps))]
        longer = [
            position
            for position, name in enumerate(made)
            if (made.count(name) > 1 or name in taken)
            and kept[position] < len(steps[position][0])
        ]
        if not longer:
            break
        for position in longer:
            kept[position] += 1
    found: list[str] = []
    for name in made:
        candidate, number = name, 2
        while candidate in taken or candidate in found:
            candidate, number = f"{name}_{number}", number + 1
        found.append(candidate)
    return (*found, *metrics)


class ProbeFailed(Exception):
    """A query of one metric that did not run to an answer about the metric:
    it timed out, the login was refused or may not read a table or view, or
    the gateway or Trino failed. It says nothing of the metric's
    definition."""


@dataclass(frozen=True)
class Refusal:
    """Why the served build cannot answer a statement of one metric."""

    why: str
    #: The gateway refused the statement as written, which names no build: a
    #: replica still answering from a build that lacks the metric refuses it
    #: so too. Otherwise Trino's analysis failed the metric's own SQL, which
    #: only a build that defines the metric sends to Trino.
    as_written: bool

    def __str__(self) -> str:
        return self.why


class FileChanged(Exception):
    """A save or a delete named a version of a file that is no longer the
    stored one (HTTP 412): someone else wrote it."""


@dataclass(frozen=True)
class Issue:
    level: str
    rule: str | None
    message: str | None
    file: str | None = None
    element: str | None = None

    def __str__(self) -> str:
        where = " ".join(part for part in (self.file, self.element) if part)
        head = " ".join(part for part in (self.level, self.rule) if part)
        return f"{head} {where}: {self.message}" if where else f"{head}: {self.message}"


@dataclass(frozen=True)
class Build:
    """A build, or what a validation found: ``id`` is ``None`` for a
    validation, which stores nothing."""

    id: int | None
    status: str
    issues: tuple[Issue, ...] = field(default_factory=tuple)

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == "ERROR"]


@dataclass(frozen=True)
class StoredFile:
    path: str
    etag: str | None
    content: str | None = None


@dataclass(frozen=True)
class Serving:
    """The build the gateway answers the caller from, and how long, in
    seconds, it keeps a caller's view of the project, which a newly served
    build can take to show; ``None`` when the gateway does not say."""

    build_id: int | None
    session_seconds: int | None = None


def status_of(error: BaseException) -> int | None:
    """The HTTP status of an error of the client: its own, or its
    response's."""
    for owner in (error, getattr(error, "response", None)):
        code = getattr(owner, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def denies_the_caller(error: BaseException | None) -> bool:
    """Whether ``error``, or an error it was raised from, says the caller
    may not read what was asked: the gateway's 401 or 403, or Trino's
    access denied."""
    while error is not None:
        if status_of(error) in (401, 403):
            return True
        if _ACCESS_DENIED in (getattr(error, "usr_msg", None) or str(error)):
            return True
        error = error.__cause__
    return False


def refused_as_written(error: BaseException) -> bool:
    """Whether ``error`` is the gateway's refusal of a statement as written,
    which a build that lacks a metric the statement reads gives too."""
    return (
        status_of(error) == _BAD_REQUEST
        and getattr(error, "error_code", None) == _INVALID_QUERY
    )


def fails_the_definition(error: BaseException) -> bool:
    """Whether ``error``, of a query of one metric, is a known Trino analysis
    error of the metric's own SQL, which every later query of the metric
    meets too."""
    if (
        status_of(error) != _ENGINE_FAILED
        or getattr(error, "error_code", None) != _EXECUTION_FAILED
    ):
        return False
    engine = getattr(error, "usr_msg", None) or ""
    return (
        _DEFINITION_ERROR.match(engine) is not None
        and len(_PLACED.findall(engine)) == 1
    )


def fails_analysis(error: BaseException) -> bool:
    """Whether ``error``, of a statement the gateway compiled, is Trino's
    analysis refusing it as it is written (``line 1:8: ...``), such as a
    filter that compares a date with text: another statement of the same
    question may run. A view Trino cannot analyze, what the caller may not
    read, and any other failure are not."""
    if (
        status_of(error) != _ENGINE_FAILED
        or getattr(error, "error_code", None) != _EXECUTION_FAILED
    ):
        return False
    engine = getattr(error, "usr_msg", None) or ""
    return (
        _ANALYSIS.match(engine) is not None
        and "Failed analyzing stored view" not in engine
        and " does not exist" not in engine
        and _ACCESS_DENIED not in engine
    )


def refuses_the_definition(error: BaseException) -> bool:
    """Whether ``error``, of a query of one metric, is the gateway's refusal
    of the query as written or a known Trino analysis error of the metric's
    own SQL."""
    return refused_as_written(error) or fails_the_definition(error)


def _field(item: Any, name: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(name)
    return getattr(item, name, None)


def _issue(item: Any) -> Issue:
    return Issue(
        level=str(_field(item, "level") or "ERROR").upper(),
        rule=_field(item, "rule"),
        message=_field(item, "message"),
        file=_field(item, "file"),
        element=_field(item, "element"),
    )


def _build(item: Any) -> Build:
    issues = _field(item, "issues") or ()
    found = _field(item, "id")
    return Build(
        int(found) if found is not None else None,
        str(_field(item, "status") or "").upper(),
        tuple(_issue(issue) for issue in issues),
    )


def _int(value: Any) -> int | None:
    return int(value) if value not in (None, "") else None


def _text(value: Any) -> str | None:
    return str(value) if value not in (None, "") else None


# ---------------------------------------------------------------------------
# What a served build holds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Field:
    """A field of a table of the catalog. ``kind`` is ``column``,
    ``calculation`` (a row-level one), ``metric`` (an aggregate calculation
    of a dataset or a metric of a constellation), ``relationship``, ``role``,
    ``attribute`` or ``key``; ``datatype`` a Trino type, ``None`` when
    MetricFlow could not infer it; ``target`` the table a relationship, or a
    role that references one, points to; ``group_by`` what a query that reads
    a metric over a window must group by, as :func:`group_by_name` names it."""

    name: str
    kind: str
    datatype: str | None = None
    label: str | None = None
    description: str | None = None
    expr: str | None = None
    target: str | None = None
    group_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class Table:
    """A table of the catalog: a ``dataset``, an ``entity``, a
    ``constellation`` or a ``saved_query``."""

    name: str
    type: str
    label: str | None = None
    description: str | None = None
    fields: tuple[Field, ...] = ()

    def field(self, name: str) -> Field | None:
        return next((found for found in self.fields if found.name == name), None)

    def metrics(self) -> list[Field]:
        return [found for found in self.fields if found.kind == METRIC]


@dataclass(frozen=True)
class GatewayMetric:
    """A metric of the served build. ``name`` is ``<table>.<field>``, which
    names it across the project; a query of ``table`` reads it as
    ``AGG(<field>)``. ``type`` is ``derived`` for one whose expression reads
    other metrics, ``aggregate`` otherwise. ``group_by`` is what a query of
    it must group by (:class:`Field`)."""

    name: str
    label: str | None = None
    description: str | None = None
    type: str | None = None
    table: str = ""
    field: str = ""
    expr: str | None = None
    group_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class GroupBy:
    """A name a query of one table can select, group and filter by: a field
    of the table, or of a table its relationships reach, by its path
    (``customer.city.name``). ``path`` is the same, apart; ``field`` the
    field it reads, as ``<table>.<field>``, the same whatever table the
    query reads. A ``TIME`` one takes one of its ``grains`` after a colon,
    as ``order_date:month``."""

    name: str
    type: str = CATEGORICAL
    label: str | None = None
    description: str | None = None
    grains: tuple[str, ...] = ()
    field: str = ""
    path: tuple[str, ...] = ()
    datatype: str | None = None

    @property
    def time(self) -> bool:
        return self.type == TIME

    def accepts(self, qualified: str) -> bool:
        """Whether ``qualified`` names this group-by, with a grain it takes
        when it is a time."""
        path, grain = split_grain(qualified)
        return path == self.name and (
            grain is None or (self.time and grain in self.grains)
        )


def group_by_name(sql: str) -> str:
    """The group-by the catalog writes as ``sql``, by the name a
    :class:`QueryRequest` gives it: ``customer.country`` for
    ``"customer"."country"``, ``ordered_at:month`` for
    ``DATE_TRUNC('MONTH', "ordered_at")``. ``sql`` itself for an expression
    no request can name."""
    try:
        tree = sqlglot.parse_one(sql, read="trino")
    except (sqlglot.errors.SqlglotError, ValueError):
        return sql
    grain = ""
    if isinstance(tree, (exp.DateTrunc, exp.TimestampTrunc)):
        grain = f"{GRAIN}{tree.text('unit').lower()}"
        tree = tree.this
    if not isinstance(tree, exp.Column):
        return sql
    return PATH.join(part.name for part in tree.parts) + grain


def _grains(data_type: str | None) -> tuple[str, ...]:
    base = base_type(data_type)
    if base == "date":
        return _DATE_GRAINS
    return _TIMESTAMP_GRAINS if base == "timestamp" else ()


@dataclass(frozen=True)
class Catalog:
    """The tables of one served build, as the gateway lists them, with the
    build's id and whether a newer definition waits to be served."""

    tables: tuple[Table, ...] = ()
    build_id: int | None = None
    stale: bool | None = None

    @classmethod
    def read(cls, answer: Mapping[str, Any] | None) -> Catalog:
        """The gateway's ``catalog`` answer. A table or a field without a
        name is passed over."""
        answer = answer or {}
        tables = []
        for table in answer.get("tables") or ():
            if not _field(table, "name"):
                continue
            fields = tuple(
                Field(
                    name=str(_field(found, "name")),
                    kind=str(_field(found, "kind") or "column").lower(),
                    datatype=_text(_field(found, "datatype")),
                    label=_text(_field(found, "label")),
                    description=_text(_field(found, "description")),
                    expr=_text(_field(found, "expr")),
                    target=_text(_field(found, "target")),
                    group_by=tuple(
                        group_by_name(str(sql))
                        for sql in _field(found, "groupBy") or ()
                    ),
                )
                for found in _field(table, "fields") or ()
                if _field(found, "name")
            )
            tables.append(
                Table(
                    name=str(_field(table, "name")),
                    type=str(_field(table, "type") or "dataset").lower(),
                    label=_text(_field(table, "label")),
                    description=_text(_field(table, "description")),
                    fields=fields,
                )
            )
        return cls(
            tuple(tables),
            _int(answer.get("buildId", answer.get("build_id"))),
            answer.get("stale"),
        )

    def table(self, name: str | None) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def metrics(self) -> list[GatewayMetric]:
        """Every metric of the build, by table."""
        return [
            GatewayMetric(
                name=f"{table.name}.{found.name}",
                label=found.label,
                description=found.description,
                type="derived" if "AGG(" in (found.expr or "").upper() else "aggregate",
                table=table.name,
                field=found.name,
                expr=found.expr,
                group_by=found.group_by,
            )
            for table in self.tables
            for found in table.metrics()
        ]

    def labels(self, request: QueryRequest) -> dict[str, str]:
        """What the build calls the columns of ``request``'s answer, by
        column, for those whose field it labels: a metric's or a group-by's
        label, with the grain. Two columns are never given the same one."""
        table = self.table(request.table)
        if table is None:
            return {}
        fields = {found.name: found for found in self.group_bys(table.name)}
        found: dict[str, str] = {}
        for column, name in request.asked_as().items():
            path, grain = split_grain(name)
            metric = table.field(name) if name in request.metrics else None
            label = metric.label if metric else getattr(fields.get(path), "label", None)
            if label:
                found[column] = f"{label} ({grain})" if grain else label
        told = list(found.values())
        return {c: label for c, label in found.items() if told.count(label) == 1}

    def group_bys(self, table: str | None) -> list[GroupBy]:
        """What a query of ``table`` can be grouped and filtered by: the
        table's own fields, then those of the datasets and entities its
        relationships reach, :data:`MAX_HOPS` relationships away at most and
        no table twice on one path. Empty for an unknown table."""
        root = self.table(table)
        if root is None:
            return []
        found: dict[str, GroupBy] = {}

        def walk(current: Table, path: tuple[str, ...], seen: frozenset[str]) -> None:
            for declared in current.fields:
                if declared.kind not in VALUE_KINDS or declared.target is not None:
                    continue
                if base_type(declared.datatype) in _UNREADABLE:
                    continue
                if PATH in declared.name or GRAIN in declared.name:
                    continue
                grains = _grains(declared.datatype)
                steps = (*path, declared.name)
                found.setdefault(
                    PATH.join(steps),
                    GroupBy(
                        name=PATH.join(steps),
                        type=TIME if grains else CATEGORICAL,
                        label=declared.label,
                        description=declared.description,
                        grains=grains,
                        field=f"{current.name}.{declared.name}",
                        path=steps,
                        datatype=declared.datatype,
                    ),
                )
            if len(path) >= MAX_HOPS:
                return
            for declared in current.fields:
                target = self.table(declared.target)
                if (
                    target is None
                    or target.type not in ROW_TABLES
                    or target.name in seen
                ):
                    continue
                walk(target, (*path, declared.name), seen | {target.name})

        walk(root, (), frozenset({root.name}))
        return list(found.values())


# ---------------------------------------------------------------------------
# A query
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeRange:
    """A period a query is bounded to, both ends inclusive ISO dates and
    either may be ``None``: of ``field``, a date of its table by its
    :class:`GroupBy` name. ``field`` is ``None`` for a period kept before a
    request named the date it bounds, which no statement is written for."""

    field: str | None
    start: str | None = None
    end: str | None = None


@dataclass(frozen=True)
class QueryRequest:
    """A query of one table of the semantic layer, by the names its catalog
    gives.

    ``table`` is the dataset or constellation it reads and ``metrics`` that
    table's metrics, by field name. ``group_by`` names are :class:`GroupBy`
    names of the table. ``filters`` are ``(group-by, operator, value)``, the
    value written as a literal of the field's type; ``where`` are SQL
    conditions over fields by their paths, for what filters cannot say;
    ``having`` are ``(metric, operator, value)``; an ``order_by`` that
    starts with ``-`` is descending; ``time_range`` bounds one of the
    table's dates. ``apply_group_by`` ``False`` lists every row of a query
    without metrics instead of each combination of its group-bys once."""

    table: str | None = None
    metrics: tuple[str, ...] = ()
    group_by: tuple[str, ...] = ()
    where: tuple[str, ...] = ()
    filters: tuple[tuple[str, str, Any], ...] = ()
    having: tuple[tuple[str, str, Any], ...] = ()
    order_by: tuple[str, ...] = ()
    limit: int | None = None
    time_range: TimeRange | None = None
    apply_group_by: bool = True

    def columns(self) -> tuple[str, ...]:
        """The columns an answer has (:func:`column_names`): the statement
        names each one so."""
        return column_names(self.group_by, self.metrics)

    def asked_as(self) -> dict[str, str]:
        """What each column of an answer is, by its name: the group-by or
        the metric."""
        return dict(zip(self.columns(), (*self.group_by, *self.metrics), strict=True))

    def metric_names(self) -> tuple[str, ...]:
        """Its metrics as the project names them, ``<table>.<field>``."""
        return tuple(f"{self.table}.{metric}" for metric in self.metrics)

    def names(self) -> list[str]:
        """Every group-by the request names, in its group-bys, filters and
        order; its ``where`` texts are not parsed here."""
        found = [*self.group_by, *(f[0] for f in self.filters)]
        found += [
            name.lstrip("-")
            for name in self.order_by
            if name.lstrip("-") not in self.metrics
        ]
        return list(dict.fromkeys(found))

    def record(self) -> dict[str, Any]:
        """The request as JSON-ready values, which :meth:`from_record` reads
        back."""
        return {
            "table": self.table,
            "metrics": list(self.metrics),
            "group_by": list(self.group_by),
            "where": list(self.where),
            "filters": [
                {"group_by": name, "op": op, "value": value}
                for name, op, value in self.filters
            ],
            "having": [
                {"metric": name, "op": op, "value": value}
                for name, op, value in self.having
            ],
            "order_by": list(self.order_by),
            "limit": self.limit,
            "time_range": asdict(self.time_range) if self.time_range else None,
            "apply_group_by": self.apply_group_by,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> QueryRequest:
        bounds = record.get("time_range") or {}
        return cls(
            table=_text(record.get("table")),
            metrics=tuple(record.get("metrics") or ()),
            group_by=tuple(record.get("group_by") or ()),
            where=tuple(record.get("where") or ()),
            filters=tuple(
                (str(f["group_by"]), str(f["op"]), f.get("value"))
                for f in record.get("filters") or ()
            ),
            having=tuple(
                (str(h["metric"]), str(h["op"]), h.get("value"))
                for h in record.get("having") or ()
            ),
            order_by=tuple(record.get("order_by") or ()),
            limit=record.get("limit"),
            time_range=(
                TimeRange(
                    _text(bounds.get("field")), bounds.get("start"), bounds.get("end")
                )
                if any(bounds.get(key) for key in ("field", "start", "end"))
                else None
            ),
            apply_group_by=bool(record.get("apply_group_by", True)),
        )


@dataclass(frozen=True)
class Execution:
    """The rows of a statement, each keyed by column, and what the gateway
    said about the run; a value it did not send is ``None``. ``sql`` is the
    Trino SQL it compiled and ran; ``cache`` is ``hit``, ``miss`` or
    ``bypass``."""

    rows: list[dict[str, Any]]
    columns: list[str]
    sql: str | None = None
    build_id: int | None = None
    stale: bool | None = None
    truncated: bool | None = None
    cache: str | None = None


# ---------------------------------------------------------------------------
# The client's semantic project
# ---------------------------------------------------------------------------


class Project:
    """``sdk``, a ``SemanticProject`` of the ``hopsworks`` client.

    ``member`` is a member's token (the request header
    ``X-Hopsworks-User-Token``): with one, every gateway call of this object
    is sent as that member. It is held only by this object, which is made
    for one request (:meth:`as_member`) and never kept.
    """

    def __init__(self, sdk: Any, *, member: str | None = None) -> None:
        self.sdk = sdk
        self._member = member

    def __repr__(self) -> str:
        who = "a member" if self._member else "the process's login"
        return f"Project({self.name!r}, as {who})"

    def as_member(self, token: str) -> Project:
        """This project with its gateway calls sent as the member ``token``
        was issued to. Raises ``ValueError`` without one: the calls would
        then be the process's login's."""
        if not token:
            raise ValueError("no member token")
        return Project(self.sdk, member=token)

    @property
    def bound(self) -> bool:
        """Whether its gateway calls are sent as a member."""
        return self._member is not None

    # -- what it is ---------------------------------------------------------

    @property
    def id(self) -> int:
        return int(self.sdk.id)

    @property
    def name(self) -> str:
        return str(self.sdk.name)

    @property
    def deployment_mode(self) -> str:
        return str(getattr(self.sdk, "deployment_mode", None) or "FOLLOW").upper()

    @property
    def current_build_id(self) -> int | None:
        found = getattr(self.sdk, "current_build_id", None)
        return int(found) if found is not None else None

    # -- definition files ---------------------------------------------------

    def validate(self, files: Mapping[str, str | None]) -> Build:
        """What a compile would find in the stored files with ``files`` laid
        over them, ``None`` for one left out, storing nothing."""
        return _build(self.sdk.validate(files=dict(files)))

    def list_files(self) -> list[StoredFile]:
        return [
            StoredFile(str(_field(f, "path")), _field(f, "etag"))
            for f in self.sdk.list_files()
        ]

    def read_file(self, path: str) -> StoredFile | None:
        """The stored file at ``path``, ``None`` when there is none."""
        try:
            found = self.sdk.read_file(path)
        except Exception as error:
            if status_of(error) == _NOT_FOUND:
                return None
            raise
        return StoredFile(path, found.etag, found.content)

    def save_file(self, path: str, content: str, etag: str | None) -> StoredFile:
        """Create the file (``etag`` ``None``) or replace the version
        ``etag`` names. Raises :class:`FileChanged` when that is not the
        stored one."""
        try:
            saved = self.sdk.save_file(path, content, etag=etag)
        except Exception as error:
            if status_of(error) == _PRECONDITION_FAILED:
                raise FileChanged(f"{path} changed since it was read") from error
            raise
        return StoredFile(path, saved.etag, content)

    def delete_file(self, path: str, etag: str) -> None:
        """Delete the version ``etag`` names. Raises :class:`FileChanged`
        when that is not the stored one."""
        try:
            self.sdk.delete_file(path, etag)
        except Exception as error:
            if status_of(error) == _PRECONDITION_FAILED:
                raise FileChanged(f"{path} changed since it was read") from error
            raise

    # -- builds -------------------------------------------------------------

    def compile(self) -> Build:
        """Compile the stored files and wait for the build to end: ``VALID``,
        ``INVALID`` or ``FAILED``. Raises what the client raises when it
        cannot tell, such as a timeout: the outcome is then unknown."""
        try:
            return _build(self.sdk.compile(wait=True))
        except Exception as error:
            build = getattr(error, "build", None)
            if build is None:
                raise
            found = _build(build)
            issues = getattr(error, "issues", None)
            if issues and not found.issues:
                found = Build(found.id, found.status, tuple(_issue(i) for i in issues))
            return found

    def builds(self) -> list[Build]:
        """The retained builds, newest first, without their issues."""
        return [_build(build) for build in self.sdk.get_builds()]

    def build(self, build_id: int) -> Build:
        return _build(self.sdk.get_build(build_id))

    def promote(self, build_id: int) -> None:
        self.sdk.promote(build_id)

    def artifact(self, build_id: int) -> dict[str, Any]:
        """The compiled document of the valid build ``build_id``: its
        ``fragments``, the definition files as JSON text by path, and
        ``relations``, the feature group each dataset reads."""
        return dict(self.sdk.get_artifact(build_id))

    # -- the gateway --------------------------------------------------------

    def serving(self) -> Serving:
        """The build the gateway answers this process's login from, and how
        long it keeps the login's view of the project. Reads the whole
        catalog."""
        found = self.sdk.serving()
        return Serving(
            _int(getattr(found, "build_id", None)),
            _int(getattr(found, "session_seconds", None)),
        )

    def serving_build(self, table: str | None = None) -> int | None:
        """The build the gateway answers this process's login from. With
        ``table``, a table the build is expected to have, only that table of
        the catalog is read; the whole catalog without one, or when the
        build has no such table."""
        if table is not None:
            try:
                return _int(self.sdk.catalog(table=table).get("buildId"))
            except Exception as error:
                if status_of(error) != _NOT_FOUND:
                    raise
        return self.serving().build_id

    def catalog(self, table: str | None = None) -> Catalog:
        """The tables of the build the gateway serves the caller, or only
        ``table``. Raises what the client raises, such as for a project that
        serves no build, a table it does not have (404) or a member's token
        the gateway refuses."""
        if table is None:
            return Catalog.read(self.sdk.catalog(as_member=self._member))
        return Catalog.read(self.sdk.catalog(table=table, as_member=self._member))

    def refuses(self, statement: str) -> Refusal | None:
        """Why the served build cannot answer ``statement``, a query of one
        metric, or ``None`` when it does. Raises :class:`ProbeFailed` for
        any failure but the gateway's refusal of the query as written and a
        known Trino analysis error of the metric's own SQL, which every
        later query of the metric meets too."""
        try:
            self.sdk.query(
                sql=statement, dataframe_type="python", as_member=self._member
            )
        except Exception as error:
            why = str(error) or type(error).__name__
            if not refuses_the_definition(error):
                raise ProbeFailed(why) from error
            return Refusal(why, refused_as_written(error))
        return None

    def plan(self, statement: str) -> str:
        """The Trino SQL the served build compiles ``statement`` to, which
        nothing runs. Raises what the client raises for a statement the
        gateway refuses."""
        return str(self.sdk.sql(statement, as_member=self._member))

    def execute(self, statement: str, columns: Sequence[str] = ()) -> Execution:
        """Run ``statement`` as the caller this project is bound to, with
        what the gateway said about the run. ``columns`` names the
        statement's columns for an answer without rows. Raises what the
        client raises."""
        found = self.sdk.execute(
            sql=statement, dataframe_type="python", as_member=self._member
        )
        rows = [dict(row) for row in _field(found, "rows") or ()]
        return Execution(
            rows=rows,
            columns=list(rows[0]) if rows else list(columns),
            sql=_field(found, "sql"),
            build_id=_int(_field(found, "build_id")),
            stale=_field(found, "stale"),
            truncated=_field(found, "truncated"),
            cache=_field(found, "cache"),
        )
