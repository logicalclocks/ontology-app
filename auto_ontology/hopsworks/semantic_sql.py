# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A :class:`~auto_ontology.hopsworks.semantic_project.QueryRequest` as
MetricFlow SQL over a served catalog, and back.

:func:`statement` writes the one ``SELECT`` a request is::

    SELECT <group-bys>, AGG(<metric>) FROM <table>
    WHERE ... GROUP BY ... HAVING ... ORDER BY ... LIMIT ...

Each column has a plain name
(:func:`~auto_ontology.hopsworks.semantic_project.column_names`), which the
rows come back keyed by. A group-by is the path the request names it with
(``customer.city.name``); one with a grain (``order_date:month``) is
``DATE_TRUNC('month', order_date)``; a value compared with a field, in a
filter or as text in a condition, is written as a literal of the field's
type, and one that is none is refused before Trino would. A name is quoted
only when it does
not read as an identifier, such as a field named ``value`` or ``date``.

:func:`request_of` reads such a statement back as the metrics and group-bys
it asks for, which is how the query history tells what members asked.
"""

from __future__ import annotations

import datetime
import json
import math
import re
from collections.abc import Mapping
from typing import Any

import sqlglot
import sqlglot.expressions as exp

from auto_ontology.hopsworks.semantic_project import (
    PATH,
    Catalog,
    Field,
    GroupBy,
    QueryRequest,
    Table,
    TimeRange,
    base_type,
    group_by_name,
    own_name,
    split_grain,
)

#: What MetricFlow SQL and Trino are read and written as.
DIALECT = "trino"
OPERATORS = frozenset(
    {
        "=",
        "!=",
        "<>",
        "<",
        "<=",
        ">",
        ">=",
        "IN",
        "NOT IN",
        "IS NULL",
        "IS NOT NULL",
        "LIKE",
    }
)
_NUMERIC = frozenset(
    "tinyint smallint int integer bigint real double float decimal numeric".split()
)
_TEXT = frozenset({"varchar", "char", "string"})
#: A number as Trino reads one: ``12``, ``-0.5``, ``1e3``.
_NUMBER = re.compile(r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\Z")
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_]*\Z")
#: Parsed nodes a ``where`` condition may have, and a whole statement: far
#: below the 10,000 the compiler refuses a statement past
#: (``runtime.MAX_STATEMENT_NODES``).
MAX_CONDITION_NODES = 500
MAX_STATEMENT_NODES = 5_000
#: A condition may not read what a group-by is not: another table, an
#: aggregate, ``AGG`` of a metric included (an ``exp.Agg``), a window.
_REFUSED = (exp.Select, exp.Subquery, exp.AggFunc, exp.Window, exp.Star)


def _nodes(tree: exp.Expression) -> int:
    return sum(1 for _ in tree.walk())


class Unrendered(ValueError):
    """Why a request is no statement of the catalog, worded to end a
    sentence."""


#: The words an expression parser may not read as a column name, such as
#: ``value`` or ``date``: a column named so is quoted in an ``expr``.
SQL_KEYWORDS = frozenset(
    """
    abs all allocate allow alter and any are array array_max_cardinality as asensitive
    asof asymmetric at atomic authorization avg begin begin_frame begin_partition
    between bigint binary bit blob boolean both by call called cardinality cascaded
    case cast ceil ceiling char char_length character character_length check classifier
    clob close coalesce collate collect column commit condition connect constraint
    contains convert corr corresponding count covar_pop covar_samp create cross cube
    cume_dist current current_row current_transform_group_for_type cursor cycle date
    datetime day deallocate dec decimal declare default define delete dense_rank deref
    describe deterministic disallow disconnect distinct double drop dynamic each
    element else empty end end_frame end_partition equals escape every except exec
    execute exists exp explain extend external extract false fetch filter first_value
    float floor for foreign frame_row free friday from full function fusion get global
    grant group grouping groups having hold hour identity import in indicator initial
    inner inout insensitive insert int integer intersect intersection interval into is
    join json_array json_arrayagg json_exists json_object json_objectagg json_query
    json_scope json_value lag language large last_value lateral lead leading left like
    like_regex limit ln local lower match match_condition match_number match_recognize
    matches max measure measures member merge method min minus minute mod modifies
    module monday month multiset national natural nchar nclob new next no none
    normalize not nth_value ntile null nullif numeric occurrences_regex octet_length of
    offset old omit on one only open or order ordinal out outer over overlaps overlay
    parameter partition pattern per percent percent_rank percentile_cont
    percentile_disc period permute portion position position_regex power precedes
    precision prepare prev primary procedure qualify range rank reads real recursive
    ref references referencing regr_avgx regr_avgy regr_count regr_intercept regr_r2
    regr_slope regr_sxx regr_sxy regr_syy release reset result return returns revoke
    right rollback rollup row row_number rows running safe_cast safe_offset
    safe_ordinal saturday savepoint scope scroll search second seek select sensitive
    set show similar skip smallint some specific specifictype sql sqlexception sqlstate
    sqlwarning sqrt start static stddev_pop stddev_samp stream submultiset subset
    substring substring_regex succeeds sum sunday symmetric system system_time table
    tablesample then thursday time timestamp timezone_hour timezone_minute tinyint to
    trailing translate translate_regex translation treat trigger trim trim_array true
    truncate try_cast tuesday uescape union unique unknown unnest unsigned update upper
    upsert using uuid value value_of values var_pop var_samp varbinary varchar variant
    varying versioning wednesday when whenever where width_bucket window with within
    without year
    """.split()  # noqa: SIM905 - one word per line would take 368 lines
)


def identifier(name: str) -> str:
    """``name`` as an SQL identifier: bare when it reads as one, else
    double-quoted."""
    if _IDENTIFIER.match(name) and name not in SQL_KEYWORDS:
        return name
    return '"' + name.replace('"', '""') + '"'


def _string(value: Any) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _is_date(text: str) -> bool:
    try:
        datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _date(value: Any) -> str:
    text = str(value).strip()
    try:
        return datetime.date.fromisoformat(text[:10]).isoformat()
    except ValueError:
        raise Unrendered(f"{text!r} is not an ISO date") from None


def literal(value: Any, data_type: str | None = None) -> str:
    """``value`` as an SQL literal of ``data_type``, a Trino type; of its own
    Python type when the field's is unknown. Raises :class:`Unrendered` for
    a number that is not finite, and for a value that is no number of a
    numeric field, no ``true`` or ``false`` of a boolean one, or no date or
    time of a date or timestamp field: Trino refuses to compare those."""
    if value is None:
        return "NULL"
    base = base_type(data_type)
    if isinstance(value, bool):
        if base in _TEXT:
            return _string(str(value).lower())
        if base in ("", "boolean"):
            return "TRUE" if value else "FALSE"
        raise Unrendered(f"{value} is no value of a field of type {data_type}")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise Unrendered(f"{value} is not a number to compare with")
        if base in _TEXT:
            return _string(value)
        if base not in ("date", "timestamp", "boolean"):
            return repr(value)
    text = str(value)
    if base == "date":
        return f"DATE '{_date(text)}'"
    if base == "timestamp":
        stamp = text.strip()
        try:
            found = datetime.datetime.fromisoformat(stamp)
        except ValueError:
            raise Unrendered(f"{text!r} is not an ISO date or time") from None
        if _is_date(stamp):
            return f"DATE '{found.date().isoformat()}'"
        if ":" not in stamp:
            raise Unrendered(
                f"{text!r} is a time without its minutes: write it as "
                "YYYY-MM-DD HH:MM, or as a date alone"
            )
        return f"TIMESTAMP '{found.isoformat(sep=' ')}'"
    if base in _NUMERIC:
        if _NUMBER.match(text.strip()):
            return text.strip()
        raise Unrendered(
            f"{text!r} is not a number, which a field of type {data_type} is "
            "compared with"
        )
    if base == "boolean":
        if text.strip().lower() in ("true", "false"):
            return text.strip().upper()
        raise Unrendered(
            f"{text!r} is not true or false, which a boolean field is compared with"
        )
    return _string(text)


class _Names:
    """The group-bys of one table, and each as an SQL expression."""

    def __init__(self, table: Table, catalog: Catalog) -> None:
        self.table = table
        self.group_bys = {g.name: g for g in catalog.group_bys(table.name)}

    def find(self, name: str) -> tuple[GroupBy, str | None]:
        """The group-by ``name`` names and the grain it names it with.
        Raises :class:`Unrendered` for a name the table does not offer."""
        path, grain = split_grain(name)
        # A field of the table itself may be named with the table, as SQL does.
        found = self.group_bys.get(path) or self.group_bys.get(
            own_name(path, self.table.name)
        )
        if found is None or (grain is not None and grain not in found.grains):
            raise Unrendered(f"{name} is not a group-by of {self.table.name}")
        return found, grain

    def sql(self, name: str) -> str:
        found, grain = self.find(name)
        path = ".".join(identifier(step) for step in found.path)
        return path if grain is None else f"DATE_TRUNC('{grain}', {path})"


def _compared(
    name: str, left: str, op: str, value: Any, data_type: str | None = None
) -> str:
    """The condition ``op`` with ``value`` on ``left``, the SQL of ``name``,
    of type ``data_type``."""
    operator = op.strip().upper()
    if operator not in OPERATORS:
        raise Unrendered(f"{op!r} is not a filter operator")
    if operator in ("IS NULL", "IS NOT NULL"):
        return f"{left} {operator}"
    if operator in ("IN", "NOT IN"):
        values = value if isinstance(value, (list, tuple)) else [value]
        if not values:
            raise Unrendered(f"{name} {operator} names no value")
        listed = ", ".join(literal(v, data_type) for v in values)
        return f"{left} {operator} ({listed})"
    if isinstance(value, (list, tuple)):
        raise Unrendered(f"{name} {operator} takes one value, not a list")
    if value is None:
        raise Unrendered(f"{name} {operator} names no value")
    if operator == "LIKE":
        data_type = "varchar"
    return f"{left} {operator} {literal(value, data_type)}"


def _metric_type(declared: Field | None, value: Any) -> str | None:
    """The type a ``having`` value of a metric is written as: the metric's,
    else a number's for a text that reads as one, as most metrics are."""
    if declared is not None and declared.datatype:
        return declared.datatype
    if isinstance(value, str) and _NUMBER.match(value.strip()):
        return "double"
    return None


def _condition(names: _Names, name: str, op: str, value: Any) -> str:
    found, _ = names.find(name)
    return _compared(name, names.sql(name), op, value, found.datatype)


def _path(node: exp.Expression) -> str | None:
    """The path ``node`` reads a field by: ``customer.city.name``, which
    parses as a column of up to four parts and, past them, as ``Dot``s.
    ``None`` for any other expression."""
    if isinstance(node, exp.Column):
        return PATH.join(part.name for part in node.parts)
    if isinstance(node, exp.Dot) and isinstance(node.expression, exp.Identifier):
        before = _path(node.this)
        return f"{before}{PATH}{node.expression.name}" if before else None
    return None


def _field_of(names: _Names, node: exp.Expression) -> GroupBy | None:
    """The group-by ``node`` reads by its path, alone or at a grain."""
    if isinstance(node, (exp.DateTrunc, exp.TimestampTrunc)):
        node = node.this
    path = _path(node)
    if path is None:
        return None
    try:
        return names.find(path)[0]
    except Unrendered:
        return None


def _typed(names: _Names, tree: exp.Expression) -> None:
    """Write each text ``tree`` compares a field of a date, time, number or
    boolean type with as a literal of that type (:func:`literal`), which
    Trino compares; it refuses to compare such a field with text."""
    pairs: list[tuple[exp.Expression, Any]] = []
    for node in tree.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE):
        pairs += [(node.left, node.right), (node.right, node.left)]
    for node in tree.find_all(exp.In):
        pairs += [(node.this, value) for value in node.expressions]
    for node in tree.find_all(exp.Between):
        pairs += [(node.this, node.args.get("low")), (node.this, node.args.get("high"))]
    for side, value in pairs:
        if not (isinstance(value, exp.Literal) and value.is_string):
            continue
        found = _field_of(names, side)
        if found is None or base_type(found.datatype) in ("", *_TEXT):
            continue
        value.replace(
            sqlglot.parse_one(literal(value.this, found.datatype), read=DIALECT)
        )


def _where(names: _Names, text: str) -> str:
    """The condition ``text``, SQL over the table's fields by their paths,
    each path written as the statement reads it, and each text it compares
    a typed field with as a literal of the field's type."""
    try:
        tree = sqlglot.parse_one(text, read=DIALECT)
    except (sqlglot.errors.SqlglotError, ValueError):
        raise Unrendered(
            f"the condition {text!r} does not parse: it is SQL over fields by their "
            "paths, in which a grain is DATE_TRUNC('month', order_date)"
        ) from None
    nodes = _nodes(tree)
    if nodes > MAX_CONDITION_NODES:
        raise Unrendered(
            f"a condition has {nodes} parts, more than {MAX_CONDITION_NODES}"
        )
    if not isinstance(tree, exp.Condition):
        raise Unrendered(f"{text!r} is not a condition")
    if tree.find(*_REFUSED) is not None:
        raise Unrendered(
            f"the condition {text!r} reads more than group-bys of {names.table.name}"
        )
    _typed(names, tree)
    read = [
        node
        for node in tree.find_all(exp.Column, exp.Dot)
        if not isinstance(node.parent, exp.Dot)
    ]
    for node in read:
        path = _path(node)
        if path is None:
            raise Unrendered(f"the condition {text!r} reads no field by its path")
        replacement = sqlglot.parse_one(names.sql(path), read=DIALECT)
        if node is tree:
            tree = replacement
        else:
            node.replace(replacement)
    return f"({tree.sql(dialect=DIALECT)})"


#: Why a request whose period names no date is not run (:class:`TimeRange`).
_UNDATED = "its period was kept without the date it bounds: ask the question again"


def _time_range(names: _Names, bounds: TimeRange) -> list[str]:
    if bounds.field is None:
        raise Unrendered(_UNDATED)
    found, grain = names.find(bounds.field)
    if not found.time or grain is not None:
        raise Unrendered(f"{bounds.field} is no date of {names.table.name}")
    day = names.sql(bounds.field)
    if base_type(found.datatype) != "date":
        day = f"CAST({day} AS DATE)"
    conditions = []
    if bounds.start:
        conditions.append(f"{day} >= DATE '{_date(bounds.start)}'")
    if bounds.end:
        conditions.append(f"{day} <= DATE '{_date(bounds.end)}'")
    return conditions


def _grouped_as_read(names: _Names, request: QueryRequest) -> None:
    """Raises :class:`Unrendered` for a metric over a window that ``request``
    does not group by what the window orders by: the gateway compiles it to
    SQL that orders by an ungrouped column, which fails only once it runs."""
    for metric in request.metrics:
        declared = names.table.field(metric)
        lacking = [
            name
            for name in (declared.group_by if declared else ())
            if name not in request.group_by
        ]
        if lacking:
            raise Unrendered(
                f"{metric} is computed over {', '.join(lacking)}: a query that reads "
                "it must group by that"
            )


def statement(
    request: QueryRequest,
    catalog: Catalog,
    inline: Mapping[str, str] | None = None,
) -> str:
    """``request`` as one MetricFlow SQL statement of ``catalog``. ``inline``
    gives metrics no build defines by their expressions, which the statement
    then computes itself: how a drafted metric is tried before it is saved.

    Raises :class:`Unrendered` for a request that names no table, a table,
    metric or group-by the catalog lacks, a metric over a window it does not
    group by what the window orders by, an operator that is none, a value
    that is no value of the field it is compared with (:func:`literal`), an
    order by something it does not select, a time range of something that is
    no date or that names no date, or a condition or statement past
    :data:`MAX_CONDITION_NODES` or :data:`MAX_STATEMENT_NODES` parsed nodes.
    """
    table = catalog.table(request.table)
    if table is None:
        raise Unrendered(
            f"the semantic project has no table {request.table}"
            if request.table
            else "the query names no table"
        )
    names = _Names(table, catalog)
    read = {m.name: f"AGG({identifier(m.name)})" for m in table.metrics()}
    read |= inline or {}
    unknown = [metric for metric in request.metrics if metric not in read]
    if unknown:
        raise Unrendered(f"{table.name} has no metric {', '.join(unknown)}")
    columns = request.columns()
    if not columns:
        raise Unrendered("the query selects nothing")
    _grouped_as_read(names, request)
    asked = (*request.group_by, *request.metrics)
    selected = [
        f"{read[name] if name in request.metrics else names.sql(name)} "
        f"AS {identifier(column)}"
        for name, column in zip(asked, columns, strict=True)
    ]
    parts = [f"SELECT {', '.join(selected)}", f"FROM {identifier(table.name)}"]
    conditions = [_condition(names, *found) for found in request.filters]
    conditions += [_where(names, text) for text in request.where]
    if request.time_range is not None:
        conditions += _time_range(names, request.time_range)
    if conditions:
        parts.append("WHERE " + " AND ".join(conditions))
    grouped = request.group_by and (request.metrics or request.apply_group_by)
    if grouped:
        ordinals = ", ".join(str(n) for n in range(1, len(request.group_by) + 1))
        parts.append(f"GROUP BY {ordinals}")
    having = []
    for metric, op, value in request.having:
        if metric not in request.metrics:
            raise Unrendered(f"having names {metric}, which it does not select")
        declared = table.field(metric)
        having.append(
            _compared(metric, read[metric], op, value, _metric_type(declared, value))
        )
    if having:
        parts.append("HAVING " + " AND ".join(having))
    ordered = []
    for name in request.order_by:
        bare = name.lstrip("-")
        if bare not in asked:
            raise Unrendered(f"it orders by {bare}, which it does not select")
        position = asked.index(bare) + 1
        ordered.append(f"{position} DESC" if name.startswith("-") else str(position))
    if ordered:
        parts.append("ORDER BY " + ", ".join(ordered))
    if request.limit is not None:
        parts.append(f"LIMIT {int(request.limit)}")
    text = " ".join(parts)
    nodes = _nodes(sqlglot.parse_one(text, read=DIALECT))
    if nodes > MAX_STATEMENT_NODES:
        raise Unrendered(
            f"the statement has {nodes} parts, more than {MAX_STATEMENT_NODES}"
        )
    return text


def probe(table: str, metric: str) -> str:
    """The statement that asks no row of ``metric`` of ``table``, which
    tells whether the served build answers the metric at all: Trino analyzes
    it as any query of the metric, and with ``LIMIT 0`` reads no data."""
    return f"SELECT AGG({identifier(metric)}) AS {identifier(metric)} FROM {identifier(table)} LIMIT 0"


def request_of(text: str, catalog: Catalog) -> QueryRequest | None:
    """What a statement as :func:`statement` writes one asks for: its table,
    its metrics and its group-bys, without its conditions, order and limit.
    ``None`` for any other statement: more than one table, a column that is
    neither ``AGG`` of a metric of the table nor a group-by of it."""
    try:
        tree = sqlglot.parse_one(text, read=DIALECT)
    except (sqlglot.errors.SqlglotError, ValueError):
        return None
    if not isinstance(tree, exp.Select):
        return None
    tables = list(tree.find_all(exp.Table))
    table = catalog.table(tables[0].name) if len(tables) == 1 else None
    if table is None:
        return None
    names = _Names(table, catalog)
    declared = {found.name for found in table.metrics()}
    metrics: list[str] = []
    group_by: list[str] = []
    for selected in tree.expressions:
        inner = selected.unalias()
        if isinstance(inner, exp.Agg):
            argument = inner.this
            if not isinstance(argument, exp.Column) or argument.name not in declared:
                return None
            metrics.append(argument.name)
            continue
        name = group_by_name(inner.sql(dialect=DIALECT))
        try:
            names.find(name)
        except Unrendered:
            return None
        group_by.append(name)
    if not metrics and not group_by:
        return None
    return QueryRequest(
        table=table.name, metrics=tuple(metrics), group_by=tuple(group_by)
    )


def metrics_read(text: str, catalog: Catalog) -> list[str]:
    """The metrics of ``catalog`` that the statement ``text`` reads with
    ``AGG``, each ``<table>.<metric>``, in no more tables than it names.
    Empty for a text that is no statement."""
    try:
        tree = sqlglot.parse_one(text, read=DIALECT)
    except (sqlglot.errors.SqlglotError, ValueError):
        return []
    named = dict.fromkeys(found.name for found in tree.find_all(exp.Table))
    tables = [table for name in named if (table := catalog.table(name)) is not None]
    found: dict[str, None] = {}
    for aggregate in tree.find_all(exp.Agg):
        column = aggregate.this
        if not isinstance(column, exp.Column):
            continue
        for table in tables:
            if any(metric.name == column.name for metric in table.metrics()):
                found[f"{table.name}.{column.name}"] = None
    return list(found)


def sent(request: Any) -> str | None:
    """The MetricFlow SQL of a row of the query history's ``request``: the
    body the gateway was sent, a mapping or its JSON text with ``sql``.
    ``None`` for a run of a saved query or anything else."""
    if isinstance(request, str):
        try:
            request = json.loads(request)
        except ValueError:
            return None
    if not isinstance(request, Mapping) or request.get("savedQuery"):
        return None
    found = request.get("sql")
    return str(found) if found else None
