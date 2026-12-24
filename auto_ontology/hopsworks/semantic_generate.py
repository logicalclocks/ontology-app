# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The system's semantic project, generated from the ontology (HWORKS-4265).

:func:`generate` makes the definitions compile owns, MetricFlow v2
``knowledge:`` YAML in ``models/generated.yml``, from a :class:`Schema`: the
feature groups the graph holds, their features with types, the Terms that
name and describe them, their keys and the semantic foreign keys marked for
join paths.

  dataset          one per feature group, ``source: ref('<feature group>')``
                   with its feature group and version pinned in
                   ``meta.hopsworks``; label and description from its Term.
                   Its columns are the feature group's features, which the
                   semantic layer reads with their types, so none is declared
  primary key      the feature group's key
  relationship     a semantic foreign key used in join paths, to the dataset
                   whose key it points at, named after its column
                   (:func:`~auto_ontology.hopsworks.semantic_bridge.relationship_name`)
  metric           an aggregate calculation: a distinct count of the key, and
                   what the strong model proposes for the table
                   (:class:`TableProposal`); never a sum or an average over
                   anything but numbers
  reporting date   recorded with why in ``meta.ontology``: the date the
                   dataset's metrics are reported by, the feature group's
                   event time, else the model's choice among the table's own
                   dates, else a parent's date over one relationship
                   (``sales_orders.order_date``), else none. No calculation
                   stands for it: a query names the date itself
  ratio, derived   a few, proposed by the strong model, each over metrics of
                   one dataset, as an expression over ``AGG(...)``
  saved queries    the certified questions, given by the caller, each a file
                   of MetricFlow SQL under ``models/saved/``

What a stored ``generated.yml`` defined is kept when it still holds
(:class:`Previous`), each dataset by the feature group and version it
reads, so that a dataset and its metrics keep their names and definitions
from one publication to the next and the model is asked only about tables it
has not seen. A dataset new to the file is named after its feature group;
of several versions of one, the newest takes the plain name and the others
are suffixed ``_v<version>``. The names the other files of the project use
are never taken (:class:`Reserved`).

What the layer refuses at validation is dropped by its element
(:meth:`Generated.drop`), with what depends on it.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, TypeVar

import sqlglot
import sqlglot.expressions as exp
import yaml
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from auto_ontology.hopsworks import semantic_project as catalog_of
from auto_ontology.hopsworks.semantic_bridge import (
    AGGREGATIONS,
    Suggestion,
    aggregate_expr,
    aggregate_of,
    aggregated,
    claim,
    canonical,
    element_name,
    fractional,
    key_noun,
    relationship_name,
    saved_path,
    saved_query_file,
    semantic_name,
)
from auto_ontology.hopsworks.semantic_project import PATH, base_type, split_grain
from auto_ontology.hopsworks.semantic_sql import Unrendered, identifier, statement
from auto_ontology.utils.llm_invoke import StrictLLMOutputModel

logger = logging.getLogger(__name__)

#: The file compile owns, relative to the semantic project's root.
GENERATED = "models/generated.yml"
#: Where the app saves a confirmed draft's file, ``<dataset>.<metric>.yml``.
DRAFTED = "models/drafted/"
#: The most a definition file may hold (``SemanticSources.java``).
MAX_FILE_BYTES = 1_048_576

#: The key of a dataset's ``meta`` block where the generator records its
#: choices: whether the model was asked for metrics, and under
#: :data:`REPORTED_BY` the date its metrics are reported by, with why. The
#: compiler ignores it.
NOTES = "ontology"
REPORTED_BY = "time"

TIME = "time"
CATEGORICAL = "categorical"

_NUMERIC_AGGREGATIONS = frozenset({"sum", "average"})
_ORDERED_AGGREGATIONS = frozenset({"min", "max"})

#: Metrics the model is asked for per table, and ratio and derived metrics
#: per system.
MAX_TABLE_MEASURES = 5
MAX_CROSS_METRICS = 5
#: Tables asked about at once.
ASK_WORKERS = 4

_NUMERIC = frozenset(
    {
        "tinyint",
        "smallint",
        "int",
        "integer",
        "bigint",
        "long",
        "float",
        "double",
        "real",
        "decimal",
        "numeric",
    }
)
_TIME_TYPES = frozenset({"date", "timestamp", "datetime"})
#: Types no metric reads: the gateway does not return a ``json`` or a
#: composite value as a cell.
_UNREADABLE = frozenset({"json", "array", "map", "row", "struct"})
_SAMPLES = 3
_SAMPLE_CHARS = 40
#: Parsed nodes a proposed expression may have: far below the 10,000 the
#: compiler refuses an expression past (``runtime.MAX_STATEMENT_NODES``).
MAX_EXPRESSION_NODES = 500

#: An issue's ``element``: what it names in the definitions.
_ELEMENT = re.compile(
    r"(?:dataset:(?P<dataset>[^.]+)"
    r"|(?P<kind>calculation|relationship):(?P<owner>[^.]+)\.(?P<part>.+)"
    r"|saved_query:(?P<saved>.+))\Z"
)
#: A field's path in a condition.
_WORD = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*")


def field_type(data_type: str | None) -> str | None:
    """``time`` for a date or a timestamp, ``categorical`` for any other
    column a query can return, ``None`` for one it cannot."""
    base = base_type(data_type)
    if base in _UNREADABLE:
        return None
    return TIME if base in _TIME_TYPES else CATEGORICAL


def is_numeric(data_type: str | None) -> bool:
    return base_type(data_type) in _NUMERIC


# ---------------------------------------------------------------------------
# What the generator reads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceColumn:
    """A feature of a feature group, as the ontology knows it."""

    name: str
    data_type: str | None
    #: The name of its column attribute, the ontology's word for it.
    label: str | None = None
    description: str | None = None
    samples: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceTable:
    """A feature group of the system."""

    name: str
    version: int
    columns: tuple[SourceColumn, ...]
    primary_key: tuple[str, ...] = ()
    event_time: str | None = None
    #: Only for a feature group of another feature store than the project's.
    feature_store: str | None = None
    term: str | None = None
    description: str | None = None

    def column(self, name: str) -> SourceColumn | None:
        lowered = name.lower()
        return next((c for c in self.columns if c.name.lower() == lowered), None)

    @property
    def key(self) -> Key:
        """The feature group it is, as a dataset records it: ``(feature
        store, name, version)``, the store ``None`` for the project's."""
        return (self.feature_store, self.name, self.version)


#: A feature group as :attr:`SourceTable.key` names it.
Key = tuple[str | None, str, int | None]


@dataclass(frozen=True)
class Join:
    """A semantic foreign key used in join paths: ``table.column`` points at
    ``target.target_column``, tables by feature group name and, when given,
    version; without one, the newest version of the name."""

    table: str
    column: str
    target: str
    target_column: str
    table_version: int | None = None
    target_version: int | None = None


@dataclass(frozen=True)
class Schema:
    tables: tuple[SourceTable, ...]
    joins: tuple[Join, ...] = ()


@dataclass
class Reserved:
    """The names the other files of the semantic project use, which the
    generated file never takes."""

    #: Datasets, entities, constellations and saved queries.
    tables: set[str] = field(default_factory=set)
    #: The calculations and relationships another file gives a dataset it
    #: does not declare the source of, by dataset: a drafted metric's.
    fields: dict[str, set[str]] = field(default_factory=dict)


def _items(document: Any, key: str) -> list[Mapping[str, Any]]:
    found = document.get(key) if isinstance(document, Mapping) else None
    return [item for item in found or () if isinstance(item, Mapping)]


def _knowledge(text: str | None) -> Mapping[str, Any]:
    """The ``knowledge:`` block of a definition file; empty for a file that
    is absent, has none or does not parse."""
    try:
        document = yaml.safe_load(text) if text else None
    except yaml.YAMLError:
        return {}
    found = document.get("knowledge") if isinstance(document, Mapping) else None
    return found if isinstance(found, Mapping) else {}


def _hopsworks(dataset: Mapping[str, Any]) -> Mapping[str, Any]:
    meta = dataset.get("meta")
    found = meta.get("hopsworks") if isinstance(meta, Mapping) else None
    return found if isinstance(found, Mapping) else {}


def reserved(files: Mapping[str, str]) -> Reserved:
    """The names ``files`` (path to text) define. A file that does not parse
    reserves nothing: validation reports it. A ``.sql`` file reserves the
    saved query it would be, by its name."""
    names = Reserved()
    for path, text in files.items():
        if path.endswith(".sql"):
            names.tables.add(path.rsplit("/", 1)[-1].removesuffix(".sql"))
            continue
        knowledge = _knowledge(text)
        for dataset in _items(knowledge, "datasets"):
            name = str(dataset.get("name"))
            if dataset.get("source") is not None or _hopsworks(dataset):
                names.tables.add(name)
                continue
            added = names.fields.setdefault(name, set())
            for kind in ("calculations", "relationships"):
                added.update(str(found.get("name")) for found in _items(dataset, kind))
        for kind in ("entities", "constellations"):
            names.tables.update(
                str(found.get("name")) for found in _items(knowledge, kind)
            )
    return names


def _version(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class Previous:
    """What a stored ``generated.yml`` defined: each dataset by the feature
    group and version it reads (:attr:`SourceTable.key`)."""

    datasets: Mapping[Key, Mapping[str, Any]] = field(default_factory=dict)

    @classmethod
    def parse(cls, text: str | None) -> Previous:
        """``text`` as :meth:`Generated.render` wrote it; nothing for a file
        that is absent or does not parse."""
        datasets: dict[Key, Mapping[str, Any]] = {}
        for dataset in _items(_knowledge(text), "datasets"):
            pinned = _hopsworks(dataset)
            group = pinned.get("feature_group")
            if group:
                store = pinned.get("feature_store")
                key = (
                    str(store) if store else None,
                    str(group),
                    _version(pinned.get("version")),
                )
                datasets[key] = dataset
        return cls(datasets)

    def matched(self, tables: Sequence[SourceTable]) -> dict[Key, Mapping[str, Any]]:
        """The previous dataset of each of ``tables``, by its key: the one of
        its feature group and version; else, as when a new version replaced
        the one the file read, one of a version of its feature group that no
        table has any more, the newest of them to the newest table."""
        found = {t.key: self.datasets[t.key] for t in tables if t.key in self.datasets}
        current = {t.key for t in tables}
        gone = sorted(
            (key for key in self.datasets if key not in current),
            key=lambda key: -(key[2] or 0),
        )
        for table in sorted(tables, key=lambda t: -t.version):
            if table.key in found:
                continue
            replaced = next((key for key in gone if key[:2] == table.key[:2]), None)
            if replaced is not None:
                found[table.key] = self.datasets[replaced]
                gone.remove(replaced)
        return found


# ---------------------------------------------------------------------------
# What the generator writes
# ---------------------------------------------------------------------------


@dataclass
class Relationship:
    name: str
    #: The dataset it points at, and that dataset's key column.
    target: str
    target_column: str
    #: The feature of its own dataset that holds the key.
    column: str


@dataclass
class Metric:
    """An aggregate calculation of a dataset."""

    name: str
    expr: str
    label: str | None = None
    description: str | None = None
    #: The features of its dataset it reads.
    columns: tuple[str, ...] = ()
    #: The metrics of its dataset a ratio or derived one reads.
    inputs: tuple[str, ...] = ()


@dataclass
class Dataset:
    name: str
    table: SourceTable
    label: str | None = None
    description: str | None = None
    relationships: list[Relationship] = field(default_factory=list)
    metrics: list[Metric] = field(default_factory=list)
    #: The date its metrics are reported by, as a query names it: one of its
    #: own, or a parent's over a relationship.
    time: str | None = None
    time_reason: str | None = None
    #: The generator's other choices, under ``meta.ontology`` (:data:`NOTES`).
    notes: dict[str, Any] = field(default_factory=dict)

    def relationship(self, name: str) -> Relationship | None:
        return next((r for r in self.relationships if r.name == name), None)

    def time_columns(self) -> list[SourceColumn]:
        return [c for c in self.table.columns if field_type(c.data_type) == TIME]


def _clean(document: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in document.items() if value not in (None, [])}


@dataclass
class Generated:
    """The generated definitions, and one report line for each thing left
    out or chosen on the way. ``saved_queries`` are the certified questions
    it carries, each with its statement."""

    datasets: list[Dataset] = field(default_factory=list)
    saved_queries: list[tuple[Suggestion, str]] = field(default_factory=list)
    report: list[str] = field(default_factory=list)
    #: The YAML comment the file opens with.
    header: str = ""
    #: The ontology system the saved queries are written for.
    system: str = ""

    def dataset(self, name: str) -> Dataset | None:
        return next((d for d in self.datasets if d.name == name), None)

    def reported_by(self) -> dict[str, str]:
        """The date each dataset's metrics are reported by, for those with
        one."""
        return {d.name: d.time for d in self.datasets if d.time is not None}

    def metric_names(self) -> list[str]:
        """Every metric, as the project names it: ``<dataset>.<metric>``."""
        return [f"{d.name}.{m.name}" for d in self.datasets for m in d.metrics]

    def render(self) -> str:
        """The text of :data:`GENERATED`."""
        document = {
            "knowledge": {"datasets": [_render_dataset(d) for d in self.datasets]}
        }
        body = yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=1000)
        return f"{self.header}{body}"

    def files(self) -> dict[str, str]:
        """Every file of the publication, by path: the generated file and
        one per saved query."""
        found = {GENERATED: self.render()}
        for question, sql in sorted(self.saved_queries, key=lambda q: q[0].name):
            found[saved_path(question.name)] = saved_query_file(
                question, sql, self.system
            )
        return found

    def catalog(self) -> catalog_of.Catalog:
        """What a build of these definitions would serve, for the statement
        of a saved query before any build exists."""
        tables = []
        for dataset in self.datasets:
            fields = [
                catalog_of.Field(c.name, "column", c.data_type, c.label, c.description)
                for c in dataset.table.columns
            ]
            fields += [
                catalog_of.Field(
                    m.name, catalog_of.METRIC, None, m.label, m.description, m.expr
                )
                for m in dataset.metrics
            ]
            fields += [
                catalog_of.Field(r.name, "relationship", target=r.target)
                for r in dataset.relationships
            ]
            tables.append(
                catalog_of.Table(
                    dataset.name,
                    "dataset",
                    dataset.label,
                    dataset.description,
                    tuple(fields),
                )
            )
        return catalog_of.Catalog(tuple(tables))

    def carry(self, questions: Iterable[Suggestion], taken: Iterable[str] = ()) -> None:
        """Carry ``questions`` as saved queries: each whose statement these
        definitions give, under a name no table of the project has
        (``taken`` are the other files'). The others are a report line."""
        catalog = self.catalog()
        used = {*taken, *(d.name for d in self.datasets)}
        for question in questions:
            if question.name in used:
                self.report.append(
                    f"saved query {question.name} left out: its name is taken"
                )
                continue
            try:
                sql = statement(question.request(), catalog)
            except Unrendered as refused:
                self.report.append(f"saved query {question.name} left out: {refused}")
                continue
            used.add(question.name)
            self.saved_queries.append((question, sql))

    # -- leaving out what the layer refuses ----------------------------------

    def drop(self, element: str, why: str) -> bool:
        """Leave out what the layer's ``element`` names (``dataset:<d>``,
        ``calculation:<d>.<c>``, ``relationship:<d>.<r>``,
        ``saved_query:<q>``) and what reads it, with a report line each;
        whether it named anything generated."""
        found = _ELEMENT.match(element or "")
        if found is None:
            return False
        if found["saved"] is not None:
            return self._drop_saved_queries({found["saved"]}, why)
        if found["dataset"] is not None:
            dataset = self.dataset(found["dataset"])
            if dataset is None:
                return False
            self._drop_dataset(dataset, why)
            return True
        dataset = self.dataset(found["owner"])
        if dataset is None:
            return False
        if found["kind"] == "relationship":
            return self._drop_relationship(dataset, found["part"], why)
        return self.drop_metrics({f"{dataset.name}.{found['part']}"}, why)

    def drop_metrics(self, names: set[str], why: str) -> bool:
        """Leave out the metrics ``names`` (``<dataset>.<metric>``), and
        every metric and saved query that reads one."""
        dropped = dict.fromkeys(names & set(self.metric_names()), why)
        if not dropped:
            return False
        changed = True
        while changed:
            changed = False
            for dataset in self.datasets:
                for metric in dataset.metrics:
                    name = f"{dataset.name}.{metric.name}"
                    read = {f"{dataset.name}.{i}" for i in metric.inputs} & set(dropped)
                    if name not in dropped and read:
                        dropped[name] = f"it reads {', '.join(sorted(read))}"
                        changed = True
        for name, reason in dropped.items():
            self.report.append(f"metric {name} left out: {reason}")
        for dataset in self.datasets:
            dataset.metrics = [
                m for m in dataset.metrics if f"{dataset.name}.{m.name}" not in dropped
            ]
        self._drop_readers(
            {tuple(name.split(".", 1)) for name in dropped},
            "a metric it asks for is left out",
        )
        return True

    def _drop_saved_queries(self, names: set[str], why: str) -> bool:
        kept = [q for q in self.saved_queries if q[0].name not in names]
        for name in sorted(names & {q[0].name for q in self.saved_queries}):
            self.report.append(f"saved query {name} left out: {why}")
        changed = len(kept) != len(self.saved_queries)
        self.saved_queries = kept
        return changed

    def _read(self, question: Suggestion) -> set[tuple[str, str]]:
        """``(dataset, field)`` of each metric, relationship and field the
        names of ``question`` read."""
        table = question.table or ""
        found = {(table, metric) for metric in question.metrics}
        names = [*question.group_by, *(n.lstrip("-") for n in question.order_by)]
        names += [word for text in question.where for word in _WORD.findall(text)]
        for name in names:
            current = self.dataset(table)
            for step in split_grain(name)[0].split(PATH):
                if current is None:
                    break
                found.add((current.name, step))
                followed = current.relationship(step)
                current = self.dataset(followed.target) if followed else None
        return found

    def _drop_readers(self, fields: set[tuple[str, ...]], why: str) -> None:
        self._drop_saved_queries(
            {q.name for q, _ in self.saved_queries if self._read(q) & fields}, why
        )

    def _drop_dataset(self, dataset: Dataset, why: str) -> None:
        self.report.append(f"dataset {dataset.name} left out: {why}")
        self.datasets.remove(dataset)
        self._drop_saved_queries(
            {q.name for q, _ in self.saved_queries if q.table == dataset.name},
            f"dataset {dataset.name} is left out",
        )
        for other in self.datasets:
            for found in [r for r in other.relationships if r.target == dataset.name]:
                self._drop_relationship(
                    other, found.name, f"dataset {dataset.name} is left out"
                )

    def _drop_relationship(self, dataset: Dataset, name: str, why: str) -> bool:
        found = dataset.relationship(name)
        if found is None:
            return False
        self.report.append(f"relationship {dataset.name}.{name} left out: {why}")
        dataset.relationships.remove(found)
        if (dataset.time or "").startswith(f"{name}{PATH}"):
            self.report.append(
                f"{dataset.name} is reported by no date: its relationship {name} is "
                "left out"
            )
            dataset.time = None
        self._drop_readers(
            {(dataset.name, name)},
            f"its relationship {dataset.name}.{name} is left out",
        )
        return True


def _render_dataset(dataset: Dataset) -> dict[str, Any]:
    table = dataset.table
    hopsworks: dict[str, Any] = {"feature_group": table.name, "version": table.version}
    if table.feature_store:
        hopsworks["feature_store"] = table.feature_store
    meta: dict[str, Any] = {"hopsworks": hopsworks}
    notes = dict(dataset.notes)
    if dataset.time is not None:
        notes.update({REPORTED_BY: dataset.time, "time_reason": dataset.time_reason})
    if notes:
        meta[NOTES] = notes
    calculations = [
        _clean(
            {
                "name": m.name,
                "label": m.label,
                "description": m.description,
                "expr": m.expr,
            }
        )
        for m in dataset.metrics
    ]
    return _clean(
        {
            "name": dataset.name,
            "label": dataset.label,
            "description": dataset.description,
            "source": f"ref('{table.name}')",
            "meta": meta,
            "primary_key": [
                found.name
                for key in table.primary_key
                if (found := table.column(key)) is not None
            ],
            "relationships": [
                {
                    "name": r.name,
                    "target": r.target,
                    "key": [{"name": r.target_column, "expr": identifier(r.column)}],
                }
                for r in dataset.relationships
            ],
            "calculations": calculations,
        }
    )


# ---------------------------------------------------------------------------
# What the strong model is asked
# ---------------------------------------------------------------------------


class ProposedMeasure(StrictLLMOutputModel):
    name: str
    label: str
    description: str
    agg: str
    expr: str


class TableProposal(StrictLLMOutputModel):
    """The model's metrics for one table, and the time they are reported
    by."""

    measures: list[ProposedMeasure]
    time: str | None
    time_reason: str | None


class ProposedMetric(StrictLLMOutputModel):
    name: str
    label: str
    description: str
    kind: str
    numerator: str | None
    denominator: str | None
    expr: str | None
    metrics: list[str]


class MetricProposals(StrictLLMOutputModel):
    metrics: list[ProposedMetric]


T = TypeVar("T", bound=BaseModel)
#: ``(messages, schema) -> reply or None``, as
#: :func:`~auto_ontology.utils.llm_invoke.invoke_with_structured_output` with
#: a client bound.
Ask = Callable[[list[BaseMessage], type[T]], T | None]

_TABLE_SYSTEM = f"""\
You define the metrics of one table for a semantic layer: aggregations a \
business user would ask for, each over this table's own columns.

Rules:
- agg is one of {", ".join(AGGREGATIONS)}.
- expr is a Trino SQL expression over the listed columns only, such as \
quantity * unit_price: no sub-queries, no aggregate functions (agg is applied \
to expr), no other table.
- sum and average only over numeric columns, never over a key, an \
identifier, a code, a boolean, a date or a time.
- The number of distinct keys is already defined: do not repeat it.
- Prefer amounts, prices, quantities, durations and their products.
- name is a short snake_case identifier, label a short title, description one \
sentence saying what is measured.
- When time choices are listed, time is the one every metric of this table \
is reported by, and time_reason says why in one sentence; otherwise both are null.
- At most {MAX_TABLE_MEASURES} measures; none when the table holds nothing to \
add up."""

_METRICS_SYSTEM = f"""\
You define a few metrics over existing metrics of a semantic layer: ratios \
(a numerator metric over a denominator metric, such as revenue per order) and \
derived metrics (an arithmetic expression over metrics, such as revenue minus \
cost).

Rules:
- Use only the metric names listed, written as listed: table.metric.
- Every metric one of them reads is of the same table.
- kind is ratio or derived. A ratio names numerator and denominator and leaves \
expr null; a derived metric gives expr over the names in metrics, each \
written without its table, and leaves numerator and denominator null.
- expr uses + - * / and parentheses only. A division keeps its fraction, \
also of two counts, and has no value where it divides by 0.
- name is a short snake_case identifier that is not a metric of that table, \
label a short title, description one sentence.
- At most {MAX_CROSS_METRICS}, only ones a business user would ask for; none \
is fine."""


def _clip(text: Any, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def table_prompt(
    table: SourceTable, columns: Sequence[SourceColumn], times: Sequence[str]
) -> list[BaseMessage]:
    """The messages that ask for ``table``'s metrics, showing only
    ``columns`` and the ``times`` they may be reported by."""
    lines = [f"Table: {table.name}"]
    if table.term:
        lines.append(f"Business term: {table.term}")
    if table.description:
        lines.append(f"Description: {_clip(table.description, 500)}")
    if table.primary_key:
        lines.append(f"Key: {', '.join(table.primary_key)}")
    lines += ["", "Columns:"]
    for column in columns:
        line = f"- {column.name} ({column.data_type or '?'})"
        if column.label:
            line += f" {column.label}"
        if column.description:
            line += f": {_clip(column.description, 200)}"
        if column.samples:
            shown = ", ".join(
                repr(_clip(value, _SAMPLE_CHARS)) for value in column.samples[:_SAMPLES]
            )
            line += f" e.g. {shown}"
        lines.append(line)
    if len(times) > 1:
        lines += ["", "Time choices:", *(f"- {time}" for time in times)]
    return [
        SystemMessage(content=_TABLE_SYSTEM),
        HumanMessage(content="\n".join(lines)),
    ]


def metrics_prompt(datasets: Sequence[Dataset]) -> list[BaseMessage]:
    lines = ["Metrics:"]
    for dataset in datasets:
        for metric in dataset.metrics:
            line = f"- {dataset.name}.{metric.name} on {dataset.label or dataset.name}"
            if metric.label:
                line += f": {metric.label}"
            if metric.description:
                line += f". {_clip(metric.description, 200)}"
            lines.append(line)
    return [
        SystemMessage(content=_METRICS_SYSTEM),
        HumanMessage(content="\n".join(lines)),
    ]


def default_ask(messages: list[BaseMessage], schema: type[T]) -> T | None:
    """The strong model (``REASONING``) the system is configured with."""
    from auto_ontology.utils.llm_invoke import (
        get_llm_client,
        invoke_with_structured_output,
    )

    return invoke_with_structured_output(get_llm_client(), messages, schema)


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------

_REFUSED = (
    exp.Select,
    exp.Subquery,
    exp.AggFunc,
    exp.Window,
    exp.Star,
    exp.Placeholder,
)
_ARITHMETIC = (
    exp.Column,
    exp.Identifier,
    exp.Literal,
    exp.Add,
    exp.Sub,
    exp.Mul,
    exp.Div,
    exp.Paren,
    exp.Neg,
)


def _parse(text: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(text, read="trino")
    except (sqlglot.errors.SqlglotError, ValueError):
        return None


def _nodes(tree: exp.Expression) -> int:
    return sum(1 for _ in tree.walk())


def measure_expression(
    text: str,
    agg: str,
    table: SourceTable,
    keys: Iterable[str] = (),
) -> tuple[str, tuple[str, ...]] | str:
    """``text`` as the row-level expression of a metric of ``table`` that
    aggregates with ``agg``, and the features it reads; or why it may not be
    one. ``keys`` are the columns of its keys, which a sum or an average
    never reads."""
    if agg not in AGGREGATIONS:
        return f"no aggregation {agg!r}"
    keys = {key.lower() for key in keys}
    tree = _parse(text)
    if tree is None:
        return f"{text!r} does not parse"
    nodes = _nodes(tree)
    if nodes > MAX_EXPRESSION_NODES:
        return f"the expression has {nodes} parts, more than {MAX_EXPRESSION_NODES}"
    if tree.find(*_REFUSED) is not None:
        return f"{text!r} is not a row-level expression"
    columns: list[str] = []
    for found in tree.find_all(exp.Column):
        if found.table and found.table.lower() != table.name.lower():
            return f"{text!r} reads another table"
        column = table.column(found.name)
        if column is None:
            return f"{text!r} reads {found.name}, which {table.name} does not have"
        if field_type(column.data_type) is None:
            return f"{text!r} reads {column.name}, of type {column.data_type}"
        if agg in _NUMERIC_AGGREGATIONS and not is_numeric(column.data_type):
            return f"a {agg} over {column.name}, of type {column.data_type}"
        if agg in _NUMERIC_AGGREGATIONS and column.name.lower() in keys:
            return f"a {agg} over the key {column.name}"
        if (
            agg in _ORDERED_AGGREGATIONS
            and not is_numeric(column.data_type)
            and field_type(column.data_type) != TIME
        ):
            return f"a {agg} over {column.name}, of type {column.data_type}"
        found.set("table", None)
        found.set(
            "this",
            exp.to_identifier(
                column.name, quoted=identifier(column.name) != column.name
            ),
        )
        if column.name not in columns:
            columns.append(column.name)
    if not columns and agg != "sum":
        return f"a {agg} of {text!r} reads no column"
    if isinstance(tree, exp.Column):
        return identifier(columns[0]), tuple(columns)
    return fractional(tree.sql(dialect="trino")), tuple(columns)


def derived_expression(text: str, inputs: Sequence[str]) -> str | None:
    """``text``, arithmetic over the metrics ``inputs`` that reads each, as
    an expression over ``AGG(<metric>)``; else ``None``."""
    tree = _parse(text)
    if tree is None or _nodes(tree) > MAX_EXPRESSION_NODES:
        return None
    if any(not isinstance(n, _ARITHMETIC) for n in tree.walk()):
        return None
    columns = list(tree.find_all(exp.Column))
    if {column.name for column in columns} != set(inputs):
        return None
    for column in columns:
        read = exp.Agg(this=exp.column(column.name))
        if column is tree:
            tree = read
        else:
            column.replace(read)
    return fractional(tree.sql(dialect="trino"))


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


class _Names:
    """Every name the generated file takes: a dataset's among the tables of
    the project, a relationship's and a metric's among the fields of its
    dataset, the feature group's features included."""

    def __init__(self, taken: Reserved) -> None:
        self.reserved = taken
        self.tables: set[str] = set()
        self.fields: dict[str, set[str]] = {}

    def dataset(self, table: SourceTable, kept: str | None = None) -> str:
        """The dataset name of ``table``: ``kept``, the name the previous
        file gave it, while no other file takes it; else the feature group's
        name, suffixed with its version when that is taken."""
        name = element_name(table.name)

        def free(candidate: str) -> bool:
            return (
                candidate not in self.tables and candidate not in self.reserved.tables
            )

        if kept and kept == element_name(kept) and free(kept):
            made = kept
        elif free(name):
            made = name
        else:
            made = claim(f"{name}_v{table.version}", name, free)
        self.tables.add(made)
        self.fields[made] = {column.name.lower() for column in table.columns}
        self.fields[made] |= self.reserved.fields.get(made, set())
        return made

    def field(self, dataset: str, *names: str) -> str:
        """The first of ``names`` that no field of ``dataset`` has, else the
        last one numbered."""
        taken = self.fields[dataset]
        free = next((name for name in names if name not in taken), None)
        claimed = free or semantic_name(names[-1], taken)
        taken.add(claimed)
        return claimed


@dataclass
class _Table:
    """A table while its dataset is made."""

    table: SourceTable
    dataset: Dataset
    #: What its metrics may be reported by (:func:`_time_choices`).
    times: tuple[str, ...] = ()
    #: The previous file's dataset of its feature group.
    previous: Mapping[str, Any] = field(default_factory=dict)
    proposal: TableProposal | None = None

    @property
    def notes(self) -> Mapping[str, Any]:
        """What the previous file recorded of the generator's choices."""
        meta = self.previous.get("meta")
        found = meta.get(NOTES) if isinstance(meta, Mapping) else None
        return found if isinstance(found, Mapping) else {}

    @property
    def previous_metrics(self) -> list[Mapping[str, Any]]:
        return _items(self.previous, "calculations")


def generate(
    schema: Schema,
    *,
    reserved_names: Reserved | None = None,
    previous: Previous | None = None,
    ask: Ask | None = None,
    saved_queries: Sequence[Suggestion] = (),
    header: str = "",
    system: str = "",
) -> Generated:
    """The generated definitions for ``schema``.

    ``reserved_names`` are the other files' names, ``previous`` what the
    stored generated file defined, ``ask`` the strong model, without which
    only the definitions that need no model are made, and ``saved_queries``
    the certified questions to carry as saved queries of ``system``. Never
    raises for a model's reply: one it cannot use is a report line.
    """
    names = _Names(reserved_names or Reserved())
    out = Generated(header=header, system=system)
    tables = _datasets(schema, names, previous or Previous())
    out.datasets = [item.dataset for item in tables]
    _relationships(schema, tables, names, out)
    for item in tables:
        item.times = _time_choices(item, tables)
    _ask_tables(tables, ask, out)
    # The datasets of the previous file name their metrics first: a feature
    # group added since never takes a name they had.
    for item in sorted(tables, key=lambda item: not item.previous):
        _choose_time(item, out)
        _metrics(item, names, out)
    _cross_metrics(tables, names, ask, out)
    out.carry(saved_queries, names.reserved.tables)
    return out


def _order(table: SourceTable) -> tuple[str, str, int]:
    return (table.feature_store or "", table.name, table.version)


def _datasets(schema: Schema, names: _Names, previous: Previous) -> list[_Table]:
    """A dataset per feature group, in the order of the file. The names the
    previous file gave are claimed first, so that no other table takes one;
    then each new table's, the newest version of a feature group first."""
    matched = previous.matched(schema.tables)
    claiming = sorted(
        schema.tables,
        key=lambda t: (t.key not in matched, t.feature_store or "", t.name, -t.version),
    )
    made: dict[Key, _Table] = {}
    for table in claiming:
        earlier = matched.get(table.key) or {}
        kept = earlier.get("name")
        made[table.key] = _Table(
            table,
            Dataset(
                names.dataset(table, str(kept) if kept else None),
                table,
                table.term,
                table.description,
            ),
            previous=earlier,
        )
    return [made[table.key] for table in sorted(schema.tables, key=_order)]


def _joined(tables: Sequence[_Table], name: str, version: int | None) -> _Table | None:
    """The table of the feature group ``name`` a join names: of ``version``,
    else the newest one."""
    found = [item for item in tables if item.table.name == name]
    if version is not None:
        return next((item for item in found if item.table.version == version), None)
    return max(found, key=lambda item: item.table.version, default=None)


def _relationships(
    schema: Schema, tables: list[_Table], names: _Names, out: Generated
) -> None:
    """A relationship per join, from the dataset that holds the foreign key
    to the one whose key it is."""
    for join in sorted(
        schema.joins,
        key=lambda j: (j.table, j.table_version or 0, j.column, j.target),
    ):
        source = _joined(tables, join.table, join.table_version)
        target = _joined(tables, join.target, join.target_version)
        if source is None or target is None:
            continue
        why = _join_refused(join, source, target)
        if why is not None:
            out.report.append(
                f"join {join.table}.{join.column} to {join.target} left out: {why}"
            )
            continue
        column = source.table.column(join.column)
        key = target.table.column(join.target_column)
        assert column is not None and key is not None
        source.dataset.relationships.append(
            Relationship(
                names.field(
                    source.dataset.name,
                    relationship_name(column.name, target.dataset.name),
                    target.dataset.name,
                ),
                target.dataset.name,
                key.name,
                column.name,
            )
        )


def _join_refused(join: Join, source: _Table, target: _Table) -> str | None:
    column = source.table.column(join.column)
    if column is None:
        return "the column is gone"
    if field_type(column.data_type) is None:
        return f"{column.name} cannot be read"
    key = target.table.primary_key
    if (
        len(key) != 1
        or key[0].lower() != join.target_column.lower()
        or target.table.column(key[0]) is None
    ):
        return f"{join.target}.{join.target_column} is not the key of {join.target}"
    if source is target:
        return "a table that joins itself is not read through itself"
    if any(r.column == column.name for r in source.dataset.relationships):
        return f"{column.name} is a relationship of {join.table} already"
    return None


def _time_choices(item: _Table, tables: Sequence[_Table]) -> tuple[str, ...]:
    """What a metric of ``item`` may be reported by: its own dates, else the
    dates of the datasets one relationship away, as
    ``<relationship>.<column>``."""
    own = tuple(c.name for c in item.dataset.time_columns())
    if own:
        return own
    parents = {t.dataset.name: t.dataset for t in tables}
    return tuple(
        f"{relationship.name}{PATH}{column.name}"
        for relationship in item.dataset.relationships
        if (parent := parents.get(relationship.target)) is not None
        for column in parent.time_columns()
    )


def _event_time(item: _Table) -> str | None:
    """The feature group's event time, when it is one of its dates."""
    event = (item.table.event_time or "").lower()
    return next(
        (
            column.name
            for column in item.dataset.time_columns()
            if column.name.lower() == event
        ),
        None,
    )


def _offered(item: _Table) -> list[SourceColumn]:
    return [c for c in item.table.columns if field_type(c.data_type) is not None]


def _ask_tables(tables: list[_Table], ask: Ask | None, out: Generated) -> None:
    """Ask the model, all at once, about each table it has not been asked
    about before, and each whose time has to be chosen again."""
    if ask is None:
        return

    def needs(item: _Table) -> bool:
        if not item.notes.get("proposed"):
            return bool(_offered(item))
        return (
            len(item.times) > 1
            and item.notes.get(REPORTED_BY) not in item.times
            and _event_time(item) is None
        )

    wanted = [item for item in tables if needs(item)]

    def one(item: _Table) -> TableProposal | None:
        try:
            return ask(
                table_prompt(item.table, _offered(item), item.times),
                TableProposal,
            )
        except Exception:
            logger.exception("The model call for %s failed", item.table.name)
            return None

    with ThreadPoolExecutor(max_workers=ASK_WORKERS) as pool:
        for item, reply in zip(wanted, pool.map(one, wanted), strict=True):
            item.proposal = reply
            if reply is None:
                out.report.append(f"{item.table.name}: the model proposed nothing")


def _choose_time(item: _Table, out: Generated) -> None:
    """The date the dataset's metrics are reported by, with why; none when
    it has no date."""
    if item.proposal is not None or item.notes.get("proposed"):
        item.dataset.notes["proposed"] = True
    if item.times:
        chosen, why = _chosen_time(item)
        item.dataset.time, item.dataset.time_reason = chosen, why
        if len(item.times) > 1 or PATH in chosen:
            out.report.append(f"{item.dataset.name} is reported by {chosen}: {why}")


def _chosen_time(item: _Table) -> tuple[str, str]:
    event = _event_time(item)
    if event is not None:
        return event, "it is the feature group's event time"
    times = item.times
    if len(times) == 1:
        return times[0], "it is the only one"
    stored = item.notes.get(REPORTED_BY)
    if stored in item.times:
        return str(stored), str(item.notes.get("time_reason") or "chosen before")
    proposed = item.proposal.time if item.proposal is not None else None
    if proposed in item.times:
        reason = item.proposal.time_reason if item.proposal is not None else None
        return str(proposed), reason or "the model chose it"
    return times[0], "the first one: the model chose none"


def _reads_as(agg: str, expr: str, key: str | None) -> tuple[str, str]:
    """``(agg, expr)`` comparable across spellings (:func:`canonical`), a
    count of ``key``, a key no two rows share, as its distinct count."""
    text = canonical(expr)
    if agg == "count" and key is not None and text == canonical(identifier(key)):
        agg = "count_distinct"
    return agg, text


#: What a metric is called when a field of its table has the name the model
#: gave it, by aggregation.
_QUALIFIED = {
    "sum": "total_{}",
    "average": "average_{}",
    "min": "lowest_{}",
    "max": "highest_{}",
    "count": "number_of_{}",
    "count_distinct": "distinct_{}",
}


def _metrics(item: _Table, names: _Names, out: Generated) -> None:
    """The distinct count of the key, the previous file's aggregates that
    still hold, and the model's proposals. One that reads as one made before
    it is left out, so the name made first, and kept from one file to the
    next, stays."""
    dataset = item.dataset
    table = item.table
    key = table.column(table.primary_key[0]) if len(table.primary_key) == 1 else None
    if key is not None and field_type(key.data_type) is None:
        key = None
    keys = {r.column for r in dataset.relationships} | set(table.primary_key)
    # A feature group with an event time repeats its key over time.
    unique = key.name if key is not None and not table.event_time else None
    seen: dict[tuple[str, str], str] = {}

    def add(
        name: str,
        agg: str,
        expr: str,
        label: str | None,
        description: str | None,
    ) -> None:
        made = measure_expression(expr, agg, table, keys)
        if isinstance(made, str):
            out.report.append(f"metric {dataset.name}.{name} left out: {made}")
            return
        text, columns = made
        reads = _reads_as(agg, text, unique)
        if reads in seen:
            if seen[reads] != name:
                out.report.append(
                    f"metric {dataset.name}.{name} left out: it reads as "
                    f"{seen[reads]} does"
                )
            return
        named = element_name(name)
        metric = Metric(
            names.field(
                dataset.name, named, element_name(_QUALIFIED[agg].format(named))
            ),
            aggregate_expr(agg, text),
            label,
            description,
            columns,
        )
        seen[reads] = metric.name
        dataset.metrics.append(metric)

    stored = [
        (found, read)
        for found in item.previous_metrics
        if (read := aggregate_of(found.get("expr"))) is not None
    ]
    if key is not None:
        counted = next(
            (
                found
                for found, read in stored
                if read == ("count_distinct", identifier(key.name))
            ),
            None,
        )
        noun = table.term or table.name
        add(
            str(counted["name"])
            if counted
            else f"{key_noun(key.name, dataset.name)}_count",
            "count_distinct",
            key.name,
            (counted or {}).get("label") or f"{noun} count",
            (counted or {}).get("description")
            or f"The number of distinct {key.name} values of {table.name}.",
        )
    for found, (agg, expr) in stored:
        add(
            str(found.get("name")),
            agg,
            expr,
            found.get("label"),
            found.get("description"),
        )
    if item.proposal is None or item.notes.get("proposed"):
        return
    for proposed in item.proposal.measures[:MAX_TABLE_MEASURES]:
        add(
            proposed.name,
            proposed.agg.strip().lower(),
            proposed.expr,
            _clip(proposed.label, 120) or None,
            _clip(proposed.description, 500) or None,
        )


def _cross_metrics(
    tables: list[_Table], names: _Names, ask: Ask | None, out: Generated
) -> None:
    """The ratio and derived metrics: the previous file's whose inputs are
    still defined, else what the model proposes."""
    kept = False
    for item in tables:
        for stored in item.previous_metrics:
            inputs = tuple(aggregated(stored.get("expr")))
            if inputs:
                kept |= _cross(
                    item.dataset,
                    str(stored.get("name")),
                    stored.get("label"),
                    stored.get("description"),
                    str(stored.get("expr")),
                    inputs,
                    names,
                    out,
                )
    asked = [item.dataset for item in tables if len(item.dataset.metrics) > 1]
    if kept or ask is None or not asked:
        return
    try:
        reply = ask(metrics_prompt(asked), MetricProposals)
    except Exception:
        logger.exception("The model call for ratio and derived metrics failed")
        reply = None
    if reply is None:
        out.report.append("the model proposed no ratio or derived metric")
        return
    by_name = {dataset.name: dataset for dataset in asked}
    for proposed in reply.metrics[:MAX_CROSS_METRICS]:
        _proposed_cross(proposed, by_name, names, out)


def _proposed_cross(
    proposed: ProposedMetric,
    datasets: Mapping[str, Dataset],
    names: _Names,
    out: Generated,
) -> None:
    kind = proposed.kind.strip().lower()
    if kind == "ratio":
        read = [proposed.numerator or "", proposed.denominator or ""]
    elif kind == "derived":
        read = list(proposed.metrics)
    else:
        out.report.append(f"metric {proposed.name} left out: no metric type {kind}")
        return
    owners = {name.rpartition(".")[0] for name in read}
    inputs = tuple(name.rpartition(".")[2] for name in read)
    dataset = datasets.get(owners.pop()) if len(owners) == 1 else None
    if dataset is None or not all(inputs):
        out.report.append(
            f"metric {proposed.name} left out: it is not a {kind} of the metrics "
            "of one table"
        )
        return
    if kind == "ratio":
        text = None if inputs[0] == inputs[1] else " / ".join(map(identifier, inputs))
    else:
        text = proposed.expr
    expr = derived_expression(str(text or ""), inputs)
    if expr is None:
        out.report.append(
            f"metric {proposed.name} left out: it is not a {kind} of defined metrics"
        )
        return
    _cross(
        dataset,
        proposed.name,
        _clip(proposed.label or "", 120) or None,
        _clip(proposed.description or "", 500) or None,
        expr,
        tuple(dict.fromkeys(inputs)),
        names,
        out,
    )


def _cross(
    dataset: Dataset,
    name: str,
    label: str | None,
    description: str | None,
    expr: str,
    inputs: tuple[str, ...],
    names: _Names,
    out: Generated,
) -> bool:
    """Add the metric ``name`` of ``dataset``, whose ``expr`` reads its
    metrics ``inputs`` with ``AGG``; whether it was added."""
    defined = {metric.name for metric in dataset.metrics}
    if not set(inputs) <= defined:
        out.report.append(
            f"metric {dataset.name}.{name} left out: it reads a metric "
            f"{dataset.name} no longer has"
        )
        return False
    reads = canonical(expr)
    same = next((m.name for m in dataset.metrics if canonical(m.expr) == reads), None)
    if same is not None:
        out.report.append(
            f"metric {dataset.name}.{name} left out: it reads as {same} does"
        )
        return False
    dataset.metrics.append(
        Metric(
            names.field(dataset.name, element_name(name)),
            expr,
            label,
            description,
            inputs=inputs,
        )
    )
    return True


def _described(
    own: str | None, origin: str | None, semantic: str | None, certified: bool
) -> str | None:
    """The description a dataset gets: a document's description of its table
    (HWORKS-3942) unless its Term's is certified, else that one, else its
    own."""
    if origin == "document" and own and not certified:
        return own
    return semantic or own


def read_schema(
    database_name: str, event_times: Mapping[str, str | None] | None = None
) -> Schema:
    """The :class:`Schema` of the feature groups the bound graph files under
    ``database_name``, the system's feature store, with each feature group's
    event time from ``event_times`` (by name), which the graph does not
    hold. A column tagged PII has no samples, even when clearing its stored
    ones failed."""
    from auto_ontology.dal.attributes import fetch_semantic_fk_join_groups
    from auto_ontology.dal.metrics import fetch_semantic_tables
    from auto_ontology.dal.pii import pii_tagged_column_ids
    from auto_ontology.utils.sample_values import stringify_sample_values

    event_times = event_times or {}
    rows = fetch_semantic_tables(database_name)
    groups = {row["id"]: str(row["feature_group"]) for row in rows}
    versions = {row["id"]: int(row["feature_group_version"] or 1) for row in rows}
    personal = pii_tagged_column_ids(
        [column["id"] for row in rows for column in row["columns"]]
    )
    tables = []
    for row in rows:
        group = groups[row["id"]]
        store = row["feature_store"]
        tables.append(
            SourceTable(
                name=group,
                version=versions[row["id"]],
                columns=tuple(
                    SourceColumn(
                        name=str(column["name"]),
                        data_type=column["data_type"],
                        label=column["attribute"],
                        description=_described(
                            column["description"],
                            column.get("description_origin"),
                            column["attribute_description"],
                            column.get("attribute_certified", False),
                        ),
                        samples=()
                        if column["id"] in personal
                        else tuple(
                            stringify_sample_values(
                                column["sample_values"], max_len=_SAMPLE_CHARS
                            )
                            or ()
                        ),
                    )
                    for column in row["columns"]
                ),
                primary_key=tuple(row["pk"] or ()),
                event_time=event_times.get(group),
                feature_store=store if store and store != database_name else None,
                term=row["term"],
                description=_described(
                    row["description"],
                    row.get("description_origin"),
                    row["term_description"],
                    row.get("term_certified", False),
                ),
            )
        )
    joins = tuple(
        Join(
            groups[link["source_table_id"]],
            str(link["source_column_name"]),
            groups[link["target_table_id"]],
            str(link["target_column_name"]),
            versions[link["source_table_id"]],
            versions[link["target_table_id"]],
        )
        for link in fetch_semantic_fk_join_groups(database_name)
        if link["use_in_join_paths"]
        and link["source_table_id"] in groups
        and link["target_table_id"] in groups
    )
    return Schema(tuple(tables), joins)
