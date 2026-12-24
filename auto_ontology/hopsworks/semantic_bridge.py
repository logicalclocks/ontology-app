# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the ontology and the Hopsworks semantic layer share: names,
aggregates and questions.

Names: a dataset, a field or a saved query is named with lower case letters,
digits and underscores, starting with a letter, at most
:data:`MAX_NAME_LENGTH` characters (``hopsworks-semantic-compiler``
``definitions.NAME``). The generator also keeps a name free of the SQL
keywords of :data:`ELEMENT_KEYWORDS`, so that a statement a person writes
needs no quotes.

Aggregates: a metric of a dataset is an aggregate calculation, such as
``SUM(quantity * unit_price)``. :func:`aggregate_expr` writes one and
:func:`aggregate_of` reads one back.

Questions: a :class:`Suggestion` is a question the semantic layer answers
with one query of one table. A certified one is carried by the semantic
project as a saved query, a file of MetricFlow SQL (:func:`saved_query_file`).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import sqlglot
import sqlglot.expressions as exp

from auto_ontology.hopsworks.semantic_project import (
    PATH,
    Catalog,
    ProbeFailed,
    Project,
    QueryRequest,
    refuses_the_definition,
    split_grain,
)
from auto_ontology.hopsworks.semantic_sql import (
    DIALECT,
    Unrendered,
    request_of,
    sent,
    statement,
)
from auto_ontology.utils.plural import plural

MAX_NAME_LENGTH = 100
#: Words a statement would have to quote as the name of a table or a field.
ELEMENT_KEYWORDS = frozenset(
    """
    all and any as between by case cast create distinct else end exists for from full group
    having in inner into is join left like limit natural not null offset on or order over
    partition range right rows select table then to union using when where window with
    """.split()  # noqa: SIM905 - one word per line would take 48 lines
)
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")

#: Where the semantic project keeps the certified questions, one saved query
#: a file, relative to its root.
SAVED = "models/saved/"


def snake(raw: str) -> str:
    """``raw`` in lower snake case, starting with a letter and ending with a
    letter or digit, cut to :data:`MAX_NAME_LENGTH`."""
    name = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    name = name if name[:1].isalpha() else f"f_{name}".rstrip("_")
    return name[:MAX_NAME_LENGTH].rstrip("_")


def valid_name(name: str) -> bool:
    """Whether ``name`` is one the generator gives a dataset or a field."""
    return (
        _IDENTIFIER.match(name) is not None
        and len(name) <= MAX_NAME_LENGTH
        and name not in ELEMENT_KEYWORDS
    )


def element_name(raw: str) -> str:
    """``raw`` as a name the generator gives, suffixed ``_value`` when it is
    an SQL keyword."""
    name = snake(raw)
    return name if valid_name(name) else f"{name[: MAX_NAME_LENGTH - 6]}_value"


def claim(name: str, prefix: str, free: Callable[[str], bool]) -> str:
    """``name``, or ``<prefix>_<name>`` when it is not free, numbered when
    that is not free either."""
    candidate, n = name, 1
    while not free(candidate):
        candidate = f"{prefix}_{name}" if n == 1 else f"{prefix}_{name}_{n}"
        n += 1
    return candidate


def key_noun(column: str, dataset: str) -> str:
    """What the key ``column`` of ``dataset`` identifies: ``order`` for
    ``order_id``, the dataset for ``id``, the column itself for any
    other."""
    if column == "id":
        return dataset
    return snake(column.removesuffix("_id"))


def relationship_name(column: str, target: str) -> str:
    """What a relationship over the key ``column`` is named: ``customer``
    for ``customer_id``; the ``target`` dataset for ``id`` and for a column
    whose stem is a keyword, as ``order_id``."""
    noun = key_noun(column, target)
    return noun if valid_name(noun) else target


def _valid(name: str, used: Iterable[str]) -> str:
    """``name`` as the semantic layer accepts one, and not in ``used``."""
    made = re.sub(r"[^a-z0-9_]+", "_", name.lower())
    made = re.sub(r"_{2,}", "_", made).strip("_")
    if not made or not made[0].isalpha():
        made = f"n_{made}" if made else "n"
    made = made[: MAX_NAME_LENGTH - 8].rstrip("_")
    if made in ELEMENT_KEYWORDS:
        made = f"{made}_value"
    taken = set(used)
    candidate, number = made, 2
    while candidate in taken:
        candidate = f"{made}_{number}"
        number += 1
    return candidate


def semantic_name(name: str, used: Iterable[str] = ()) -> str:
    """``name`` as the semantic layer accepts the name of a dataset, a field
    or a saved query, and not in ``used``."""
    return _valid(name, used)


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------

_FUNCTIONS = {
    "sum": "SUM({})",
    "count": "COUNT({})",
    "count_distinct": "COUNT(DISTINCT {})",
    "average": "AVG({})",
    "min": "MIN({})",
    "max": "MAX({})",
}
#: The aggregations :func:`aggregate_expr` writes.
AGGREGATIONS = tuple(_FUNCTIONS)
_AGGREGATES: dict[type[exp.Expression], str] = {
    exp.Sum: "sum",
    exp.Avg: "average",
    exp.Min: "min",
    exp.Max: "max",
}


def aggregate_expr(agg: str, expr: str) -> str:
    """The aggregate calculation ``agg`` of the row-level ``expr``."""
    return _FUNCTIONS[agg].format(expr)


def aggregate_of(expr: str | None) -> tuple[str, str] | None:
    """``(aggregation, row-level expression)`` of an ``expr`` that is one
    aggregate of :data:`AGGREGATIONS` over the rows, ``*`` for a count of
    rows. ``None`` for any other: a filtered or windowed aggregate, an
    expression over several, one over metrics."""
    try:
        tree = sqlglot.parse_one(str(expr or ""), read=DIALECT)
    except (sqlglot.errors.SqlglotError, ValueError):
        return None
    while isinstance(tree, exp.Paren):
        tree = tree.this
    inner = tree.this if isinstance(tree, exp.Expression) else None
    if isinstance(tree, exp.Count):
        if isinstance(inner, exp.Distinct):
            if len(inner.expressions) != 1:
                return None
            agg, inner = "count_distinct", inner.expressions[0]
        else:
            agg = "count"
    else:
        agg = _AGGREGATES.get(type(tree), "")
    if not agg or inner is None or inner.find(exp.AggFunc, exp.Window) is not None:
        return None
    return agg, inner.sql(dialect=DIALECT)


def without_filter(expr: str | None) -> str | None:
    """The aggregate ``expr`` takes over a subset of the rows, over all of
    them: ``SUM(a)`` for ``SUM(a) FILTER (WHERE c)`` and for ``SUM(CASE WHEN
    c THEN a ELSE 0 END)``. ``None`` for an ``expr`` that selects no
    subset."""
    try:
        tree = sqlglot.parse_one(str(expr or ""), read=DIALECT)
    except (sqlglot.errors.SqlglotError, ValueError):
        return None
    while isinstance(tree, exp.Paren):
        tree = tree.this
    if isinstance(tree, exp.Filter):
        return tree.this.sql(dialect=DIALECT)
    if not isinstance(tree, exp.AggFunc):
        return None
    read = tree.this
    if isinstance(read, exp.Distinct) and len(read.expressions) == 1:
        read = read.expressions[0]
    if not isinstance(read, exp.Case) or read.this is not None:
        return None
    default = read.args.get("default")
    adds_nothing = default is None or (
        isinstance(tree, exp.Sum) and default.sql(dialect=DIALECT) == "0"
    )
    if len(read.args["ifs"]) != 1 or not adds_nothing:
        return None
    read.replace(read.args["ifs"][0].args["true"])
    return tree.sql(dialect=DIALECT)


_COMMUTES = (exp.Add, exp.Mul, exp.And, exp.Or, exp.EQ, exp.NEQ)


def canonical(expr: str | None) -> str:
    """What ``expr`` computes, comparable across spellings and only for
    that: the same text for two that differ in case, quotes around names,
    needless parentheses, spaces, or the order of the operands of ``+``,
    ``*``, ``=``, ``AND`` and ``OR``. One that does not parse is compared by
    its text without spaces."""
    try:
        tree = sqlglot.parse_one(str(expr or ""), read=DIALECT)
    except (sqlglot.errors.SqlglotError, ValueError):
        return "".join(str(expr or "").split())

    def told(value: Any) -> str:
        if isinstance(value, list):
            return f"[{', '.join(told(found) for found in value)}]"
        if not isinstance(value, exp.Expression):
            return str(value).lower()
        node = value.unnest()
        if isinstance(node, exp.Identifier):
            return node.name.lower()
        if isinstance(node, exp.Literal):
            return repr(node.this) if node.is_string else node.this
        if isinstance(node, _COMMUTES):
            return f"{node.key}({', '.join(sorted(told(n) for n in node.flatten()))})"
        parts = [f"{k}={told(v)}" for k, v in node.args.items() if v not in (None, [])]
        return f"{node.key}({', '.join(parts)})"

    return told(tree)


def fractional(expr: str) -> str:
    """``expr`` with each division as ``CAST(a AS DOUBLE) / NULLIF(b, 0)``.
    Trino divides whole numbers as whole numbers, so a ratio of two counts
    below 1 would read 0, and it fails a query that divides by 0. An
    ``expr`` that does not parse is given back."""
    try:
        tree = sqlglot.parse_one(expr, read=DIALECT)
    except (sqlglot.errors.SqlglotError, ValueError):
        return expr
    divisions = list(tree.find_all(exp.Div))
    if not divisions:
        return expr
    for division in divisions:
        numerator = division.this.unnest()
        if not (
            isinstance(numerator, exp.Cast)
            and numerator.is_type(exp.DataType.Type.DOUBLE)
        ):
            division.set("this", exp.cast(numerator, "DOUBLE", copy=False))
        denominator = division.expression.unnest()
        never_zero = denominator.is_number and float(denominator.name or 1) != 0
        if not never_zero and not isinstance(denominator, exp.Nullif):
            division.set(
                "expression",
                exp.Nullif(this=denominator, expression=exp.Literal.number(0)),
            )
    return tree.sql(dialect=DIALECT)


def aggregated(expr: str | None) -> list[str]:
    """The metrics an ``expr`` reads with ``AGG(...)``, in order."""
    try:
        tree = sqlglot.parse_one(str(expr or ""), read=DIALECT)
    except (sqlglot.errors.SqlglotError, ValueError):
        return []
    found = [
        node.this.name
        for node in tree.find_all(exp.Agg)
        if isinstance(node.this, exp.Column)
    ]
    return list(dict.fromkeys(found))


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Suggestion:
    """A question about the data, as the semantic layer answers it with one
    query of ``table``, as :class:`QueryRequest` names things.

    ``metrics`` are metrics of that table, and ``group_by`` and ``order_by``
    names such as ``customer.country`` and ``order_date:month``; an
    ``order_by`` that starts with ``-`` is descending. ``where`` holds SQL
    conditions, such as ``status = 'COMPLETED'``.
    """

    name: str
    question: str
    metrics: tuple[str, ...]
    group_by: tuple[str, ...] = ()
    where: tuple[str, ...] = ()
    order_by: tuple[str, ...] = ()
    limit: int | None = None
    #: Why the question is worth asking.
    why: str | None = None
    #: A person has confirmed it. Until then it is marked as generated.
    certified: bool = False
    table: str | None = None

    def request(self) -> QueryRequest:
        """The query that answers it."""
        return QueryRequest(
            table=self.table,
            metrics=self.metrics,
            group_by=self.group_by,
            where=self.where,
            order_by=self.order_by,
            limit=self.limit,
        )


def saved_path(name: str) -> str:
    return f"{SAVED}{name}.sql"


def _config_text(text: str, limit: int) -> str:
    """``text`` as a literal of a saved query's ``config(...)`` header, which
    is read up to its first ``) }}``."""
    flat = re.sub(r"\}(?=\})", "} ", " ".join(text.split()))
    return repr(flat[:limit])


def _mark(system: str) -> str:
    return f"meta={{'ontology': {{'system': {system!r}}}}}"


def saved_query_file(suggestion: Suggestion, sql: str, system: str) -> str:
    """The saved query of ``suggestion``, a certified question, whose query
    is the MetricFlow SQL ``sql``: its ``config(...)`` header, read as
    literals, then the statement. The header names the ontology system that
    wrote the file."""
    description = " ".join(filter(None, ("Certified in the ontology.", suggestion.why)))
    return (
        "{{ config(metricflow=true, "
        f"label={_config_text(suggestion.question, 255)}, "
        f"description={_config_text(description, 1000)}, "
        f"{_mark(system)}) }}}}\n{sql}\n"
    )


def written_by(content: str | None, system: str) -> bool:
    """Whether a saved query's file is one :func:`saved_query_file` wrote
    for ``system``."""
    return _mark(system) in (content or "").split("\n", 1)[0]


@dataclass(frozen=True)
class Asked:
    """A question members have put to the semantic layer, by its shape."""

    suggestion: Suggestion
    #: Executions that succeeded with rows.
    times: int
    #: Members who ran it.
    users: int


def _words(name: str) -> str:
    path, grain = split_grain(name)
    if grain is not None:
        return f"per {grain}"
    return path.rpartition(PATH)[2].replace("_", " ")


def asked(history: Iterable[Mapping[str, Any]], catalog: Catalog) -> list[Asked]:
    """The questions in a semantic project's query history, most asked first.

    ``history`` are the rows of the client's ``SemanticProject.query_history``
    as mappings, and ``catalog`` the served build's. A question is the
    table, the metrics and the grouping of a statement that succeeded and
    returned rows, read back from its MetricFlow SQL
    (:func:`~auto_ontology.hopsworks.semantic_sql.request_of`), so only a
    statement whose columns are metrics and group-bys of one table counts;
    two that differ only in
    their conditions, order or limit are one question, counted by executions
    and by members. Conditions are left out on purpose: they hold the values
    a member filtered on, which are nobody else's to read and no part of a
    question worth offering to everyone. A run of a saved query is not
    counted: it is a question the project already has.
    """
    found: dict[tuple[str, tuple[str, ...], tuple[str, ...]], tuple[int, set[str]]] = {}
    for row in history:
        text = sent(row.get("request"))
        if text is None:
            continue
        if str(row.get("status", "")).upper() != "SUCCEEDED" or not row.get("rows"):
            continue
        request = request_of(text, catalog)
        if request is None or not request.metrics or request.table is None:
            continue
        key = (
            request.table,
            tuple(sorted(request.metrics)),
            tuple(sorted(request.group_by)),
        )
        times, users = found.get(key, (0, set()))
        found[key] = (times + 1, users | {str(row.get("user"))})
    questions = []
    for (table, metrics, group_by), (times, users) in found.items():
        shape = "|".join((table, "", *metrics, "", *group_by))
        digest = hashlib.sha256(shape.encode()).hexdigest()[:8]
        dimensions = [
            _words(name) for name in group_by if not _words(name).startswith("per ")
        ]
        grains = [_words(name) for name in group_by if _words(name).startswith("per ")]
        question = " and ".join(_words(metric) for metric in metrics)
        if dimensions:
            question += f" by {', '.join(dimensions)}"
        if grains:
            question += f", {' '.join(grains)}"
        questions.append(
            Asked(
                Suggestion(
                    name=f"asked_{_valid(metrics[0], ())[:40]}_{digest}",
                    question=question[:1].upper() + question[1:],
                    metrics=metrics,
                    group_by=group_by,
                    why=(
                        f"Asked {plural(times, 'time')} by "
                        f"{plural(len(users), 'member')}."
                    ),
                    table=table,
                ),
                times,
                len(users),
            )
        )
    return sorted(questions, key=lambda q: (-q.users, -q.times, q.suggestion.name))


def unanswerable(
    project: Project, suggestion: Suggestion, catalog: Catalog
) -> str | None:
    """Why ``project`` cannot answer ``suggestion`` on the build whose
    catalog is ``catalog``, or ``None`` when it answers with rows.

    The question is run as the caller ``project`` is bound to, with at most
    ten rows asked for, so it need not be a saved query yet. A suggestion is
    worth keeping only if this returns ``None``. Raises :class:`ProbeFailed`
    when the run says nothing of the question: it timed out, the login was
    refused, or the gateway or Trino failed for another reason than the
    statement as written or Trino's analysis of it.
    """
    request = replace(suggestion.request(), limit=min(suggestion.limit or 10, 10))
    try:
        rows = project.execute(statement(request, catalog), request.columns()).rows
    except Unrendered as refused:
        return str(refused)
    except Exception as exc:
        if not refuses_the_definition(exc):
            raise ProbeFailed(str(exc) or type(exc).__name__) from exc
        return f"the semantic layer refused it: {exc}"
    return None if rows else "it returns no rows"


def project_name(slug: str) -> str:
    """The semantic project of the ontology system ``slug``: its name as the
    semantic layer accepts one."""
    return _valid(slug, ())
