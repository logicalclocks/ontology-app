# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Questions worth asking of a database, each answered by one MetricFlow SQL
query of its semantic project, certified ones carried as saved queries.

Once a database's semantic project has compiled, :meth:`Suggester.run` takes
candidate questions from two places: the most asked questions of the
project's query history (:func:`~auto_ontology.hopsworks.semantic_bridge.asked`),
which need no model, then a model that is given the catalog the build
serves (each table with its metrics and what a query of it can group by) and
the profiles of the database's tables. A candidate is kept only when the
semantic layer answers its statement with rows
(:func:`~auto_ontology.hopsworks.semantic_bridge.unanswerable`), and is
stored as a suggested custom analysis with that statement. What is dropped
is in the report with its reason.

A question already stored, in any state, is not stored again, so a rejected
one is never suggested again. At most :data:`MAX_SUGGESTIONS` of a database
wait for a person at a time, and at most :data:`MAX_TRIED` candidates are run
on the query engine per database and run. Candidates and certified questions
are run as the job's Hopsworks login, ten rows at most, and no row is kept.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from auto_ontology.dal import schema as s
from auto_ontology.hopsworks.semantic_bridge import (
    Suggestion,
    asked,
    semantic_name,
    unanswerable,
)
from auto_ontology.hopsworks.semantic_project import (
    GRAIN,
    Catalog,
    GroupBy,
    ProbeFailed,
    Project,
    own_name,
    own_order,
)
from auto_ontology.hopsworks.semantic_sql import Unrendered, statement
from auto_ontology.utils.llm_invoke import StrictLLMOutputModel

logger = logging.getLogger(__name__)

#: Suggestions of one database waiting for a person, at most.
MAX_SUGGESTIONS = 12
#: Candidates run on the query engine per database and run, at most.
MAX_TRIED = 2 * MAX_SUGGESTIONS
#: Queries of the history read per run. The semantic layer keeps 30 days.
HISTORY_LIMIT = 1000
#: Characters of the prompt's user message, at most.
PROMPT_LIMIT = 30_000

#: Where a stored suggestion came from, which provenance names at the switch
#: to the graph store.
FROM_MODEL = "model"
FROM_HISTORY = "query_history"

_METRICS = 40
_GROUP_BYS = 60
_TABLES = 40
_COLUMNS = 30
_SAMPLES = 3
_SAMPLE_CHARS = 40
_DESCRIPTION_CHARS = 200
_QUESTION_CHARS = 240
_WHY_CHARS = 500
_NAME_CHARS = 60
_LIMIT_MAX = 1000
#: Asked for beyond the room left, since some candidates are dropped.
_SPARE = 4

_SYSTEM = """\
You suggest questions that people would find worth asking of a database, each \
answered by one query of one table of its semantic layer.

Rules:
- table is one listed table. metrics are metrics of that table and group_by \
group-bys of that table, each written exactly as listed for it.
- A group-by over a related table is written with its path, as listed, such \
as customer.country.
- A date takes one of its grains after a colon, such as order_date:month. A \
trend of a table's metrics is over the date it is reported by, where one is \
listed.
- A where condition is a Trino SQL condition over the table's group-bys, such \
as customer.country = 'SE' or order_date >= DATE '2024-01-01'; a grain is \
written DATE_TRUNC('month', order_date) in one. Use only values shown in the \
table profiles.
- An order_by entry is a metric or group-by of the same question; a leading - \
sorts descending. Set limit when the question asks for a top or bottom few, \
otherwise null.
- Prefer questions that compare, rank or follow a trend over ones that return \
a single number, and different metrics over variations of one.
- name is a short snake_case identifier. why says in one sentence what a \
reader learns from the answer.
- Do not repeat a question listed as already offered."""


class SuggestedQuestion(StrictLLMOutputModel):
    """One question as the model proposes it."""

    name: str
    question: str
    table: str
    metrics: list[str]
    group_by: list[str]
    where: list[str]
    order_by: list[str]
    limit: int | None
    why: str


class SuggestedQuestions(StrictLLMOutputModel):
    """The model's reply."""

    questions: list[SuggestedQuestion]


#: ``(messages, schema) -> reply or None``, as
#: :func:`~auto_ontology.utils.llm_invoke.invoke_with_structured_output` with
#: a client bound.
Ask = Callable[[list[BaseMessage], type[SuggestedQuestions]], SuggestedQuestions | None]


@dataclass
class Outcome:
    """What a database's semantic project carries after :meth:`Suggester.run`."""

    #: Certified questions that answer with rows, by name.
    published: list[Suggestion]
    #: One line for each question left out, dropped or added.
    report: list[str] = field(default_factory=list)
    #: Certified questions whose check said nothing of them, by name: the
    #: catalog could not be read, or their run failed for another reason
    #: than the question. Their saved queries stay as they are.
    unchecked: list[Suggestion] = field(default_factory=list)

    def carried(self) -> list[Suggestion]:
        """The certified questions the project carries as saved queries:
        those that answer and those not checked, by name."""
        return sorted([*self.published, *self.unchecked], key=_by_name)


def shape(suggestion: Suggestion) -> tuple[Any, ...]:
    """What makes two suggestions the same query, whatever their wording."""
    return (
        suggestion.table,
        tuple(sorted(suggestion.metrics)),
        tuple(sorted(suggestion.group_by)),
        tuple(sorted(suggestion.where)),
        tuple(suggestion.order_by),
        suggestion.limit,
    )


def question_of(suggestion: Suggestion) -> tuple[Any, ...]:
    """What makes two queries one question as
    :func:`~auto_ontology.hopsworks.semantic_bridge.asked` counts them: the
    table, the metrics and the grouping."""
    return (
        suggestion.table,
        tuple(sorted(suggestion.metrics)),
        tuple(sorted(suggestion.group_by)),
    )


def stored_suggestion(row: Mapping[str, Any]) -> Suggestion:
    """The :class:`Suggestion` a stored suggested analysis holds."""
    query = row["structured_query"] or {}
    return Suggestion(
        name=str(query["name"]),
        question=str(query.get("question") or row["name"]),
        metrics=tuple(query.get("metrics") or ()),
        group_by=tuple(query.get("group_by") or ()),
        where=tuple(query.get("where") or ()),
        order_by=tuple(query.get("order_by") or ()),
        limit=query.get("limit"),
        why=query.get("why"),
        certified=row["state"] == s.ANALYSIS_STATE_CERTIFIED,
        table=query.get("table"),
    )


def structured_query(
    suggestion: Suggestion,
    database_name: str,
    source: str,
    model: str | None,
    sql: str | None = None,
) -> dict[str, Any]:
    """``suggestion`` as a suggested analysis stores it: the question, its
    MetricFlow SQL ``sql``, the database it was asked of, and where it came
    from (``source`` and, for :data:`FROM_MODEL`, the ``model``'s name)."""
    stored = asdict(suggestion)
    stored.pop("certified")
    for key in ("metrics", "group_by", "where", "order_by"):
        stored[key] = list(stored[key])
    return {
        **stored,
        "sql": sql,
        "database": database_name,
        "source": source,
        "model": model if source == FROM_MODEL else None,
    }


def _group_by_text(group_by: GroupBy) -> str:
    if not group_by.time:
        return group_by.name
    return f"{group_by.name}{GRAIN}<{'|'.join(group_by.grains)}>"


def catalog_text(catalog: Catalog, reported_by: Mapping[str, str]) -> list[str]:
    """The tables of ``catalog`` that have metrics, as the prompt lists
    them: each with the date of ``reported_by`` its metrics are reported by,
    its metrics and what a query of it can group by, at most
    :data:`_METRICS` metrics in all."""
    lines = []
    left = _METRICS
    for table in catalog.tables:
        metrics = table.metrics()[:left]
        if not metrics:
            continue
        left -= len(metrics)
        head = f"- {table.name}"
        if table.description or table.label:
            head += f": {_clip(table.description or table.label, _DESCRIPTION_CHARS)}"
        lines.append(head)
        if table.name in reported_by:
            lines.append(f"  reported by: {reported_by[table.name]}")
        for metric in metrics:
            line = f"  metric {metric.name}"
            if metric.description or metric.label:
                line += (
                    f": {_clip(metric.description or metric.label, _DESCRIPTION_CHARS)}"
                )
            lines.append(line)
        group_bys = catalog.group_bys(table.name)[:_GROUP_BYS]
        lines.append(
            "  group-bys: "
            + (", ".join(_group_by_text(g) for g in group_bys) or "(none)")
        )
        if left <= 0:
            break
    return lines


def table_profiles(database_name: str) -> list[str]:
    """Each table of ``database_name`` in the catalog as a few lines of text:
    its description and key, and its columns with type, description and a
    few sample values. Values of a column tagged PII are left out."""
    from auto_ontology.dal.datasources import (
        fetch_columns_for_table,
        fetch_table_by_id,
        fetch_table_column_names,
    )
    from auto_ontology.dal.pii import pii_tagged_column_ids

    profiles = []
    listed = sorted(
        fetch_table_column_names(database_name),
        key=lambda table: (table["schema_name"], table["name"]),
    )
    for table in listed[:_TABLES]:
        header = fetch_table_by_id(table["id"]) or {}
        found = fetch_columns_for_table(table["id"], limit=_COLUMNS) or {}
        columns = found.get("columns") or []
        personal = pii_tagged_column_ids([column["id"] for column in columns])
        qualified = ".".join(
            part for part in (table["schema_name"], table["name"]) if part
        )
        line = qualified
        if header.get("description"):
            line += f": {_clip(header['description'], _DESCRIPTION_CHARS)}"
        if header.get("pk"):
            line += f" Key: {', '.join(header['pk'])}."
        lines = [line]
        for column in columns:
            text = f"  - {column['column_name']} ({column.get('data_type') or '?'})"
            if column.get("description"):
                text += f": {_clip(column['description'], _DESCRIPTION_CHARS)}"
            samples = column.get("sample_values") or []
            if samples and column["id"] not in personal:
                shown = ", ".join(
                    repr(_clip(str(value), _SAMPLE_CHARS))
                    for value in samples[:_SAMPLES]
                )
                text += f" e.g. {shown}"
            lines.append(text)
        profiles.append("\n".join(lines))
    return profiles


def _clip(text: Any, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def prompt(
    database_name: str,
    catalog: Catalog,
    profiles: Sequence[str],
    offered: Iterable[Suggestion],
    wanted: int,
    reported_by: Mapping[str, str],
) -> list[BaseMessage]:
    """The messages that ask for ``wanted`` questions. Table profiles are
    dropped from the end until the user message fits :data:`PROMPT_LIMIT`."""
    lines = ["Tables of the semantic layer:", *catalog_text(catalog, reported_by)]
    already = [f"- {suggestion.question}" for suggestion in offered]
    if already:
        lines += ["", "Already offered or turned down:", *already[:MAX_TRIED]]
    head = f"Database: {database_name}\n\n" + "\n".join(lines)
    tail = f"\n\nSuggest up to {wanted} questions."
    budget = PROMPT_LIMIT - len(head) - len(tail)
    kept: list[str] = []
    for profile in profiles:
        if len(profile) + 2 > budget:
            break
        kept.append(profile)
        budget -= len(profile) + 2
    tables = "\n\nTable profiles:\n" + "\n\n".join(kept) if kept else ""
    return [
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=(head + tables + tail)[:PROMPT_LIMIT]),
    ]


def from_model(found: SuggestedQuestion) -> Suggestion | None:
    """The model's question as a :class:`Suggestion`, cut to size, or
    ``None`` when it names no table, no metric or no question."""
    question = _clip(found.question, _QUESTION_CHARS)
    metrics = tuple(name.strip() for name in found.metrics if name.strip())
    table = found.table.strip()
    if not metrics or not question or not table:
        return None
    limit = found.limit if found.limit is not None and found.limit > 0 else None
    return Suggestion(
        name=semantic_name(found.name[:_NAME_CHARS] or question[:_NAME_CHARS]),
        question=question,
        metrics=tuple(own_name(name, table) for name in metrics),
        group_by=tuple(
            own_name(name.strip(), table) for name in found.group_by if name.strip()
        ),
        where=tuple(text.strip() for text in found.where if text.strip()),
        order_by=tuple(
            own_order(name.strip(), table) for name in found.order_by if name.strip()
        ),
        limit=min(limit, _LIMIT_MAX) if limit is not None else None,
        why=_clip(found.why, _WHY_CHARS) or None,
        table=table,
    )


def unknown_names(suggestion: Suggestion, catalog: Catalog) -> str | None:
    """Why ``suggestion`` is no statement of ``catalog``, the served build's,
    or ``None``."""
    try:
        statement(suggestion.request(), catalog)
    except Unrendered as refused:
        return str(refused)
    return None


def history_records(history: Any) -> list[Mapping[str, Any]]:
    """The rows of ``SemanticProject.query_history``, a pandas frame, as
    mappings whose missing values are ``None``."""
    if hasattr(history, "astype"):
        return history.astype(object).where(history.notna(), None).to_dict("records")
    return list(history)


def _default_ask(
    messages: list[BaseMessage], schema: type[SuggestedQuestions]
) -> SuggestedQuestions | None:
    from auto_ontology.utils.llm_invoke import (
        get_llm_client,
        invoke_with_structured_output,
    )

    return invoke_with_structured_output(get_llm_client(), messages, schema)


def _default_model() -> str:
    from auto_ontology.utils.model_config import resolve

    return resolve("REASONING", "MODEL")


@dataclass
class Suggester:
    """The questions of a database's semantic project, and the step that
    suggests new ones.

    ``generate`` off only checks and publishes what is stored, which is what
    a certify or a reject needs. ``ask`` and ``model`` default to the
    reasoning model the ontology is configured with.
    """

    generate: bool = True
    ask: Ask = _default_ask
    model: Callable[[], str] = _default_model

    def published(self, database_name: str) -> list[Suggestion]:
        """The certified questions of ``database_name``, by name: the ones
        its semantic project carries as saved queries."""
        from auto_ontology.dal.custom_analyses import list_suggestions

        rows = list_suggestions(database_name, states=[s.ANALYSIS_STATE_CERTIFIED])
        return sorted((stored_suggestion(row) for row in rows), key=_by_name)

    def run(
        self,
        project: Project,
        database_name: str,
        reported_by: Mapping[str, str] | None = None,
    ) -> Outcome:
        """Check the certified questions of ``database_name`` against the
        build ``project`` serves and, with ``generate``, store new ones.
        ``reported_by`` is the date each dataset's metrics are reported by.

        Runs each as ``project``'s caller, the job's Hopsworks login, ten
        rows at most. Never raises for a candidate: a failure to read the
        catalog, the history or to ask the model is a report line, and the
        step goes on with what it has; without a catalog no question is
        checked, and every certified one is unchecked.
        """
        from auto_ontology.dal.custom_analyses import list_suggestions

        report: list[str] = []
        try:
            catalog = project.catalog()
        except Exception as error:
            report.append(
                f"cannot read the served build's catalog: {error}; the saved queries "
                "stay as they are"
            )
            return Outcome([], report, self.published(database_name))
        rows = list_suggestions(database_name)
        stored = [(row["state"], stored_suggestion(row)) for row in rows]
        published = []
        unchecked = []
        for state, suggestion in stored:
            if state != s.ANALYSIS_STATE_CERTIFIED:
                continue
            try:
                reason = unanswerable(project, suggestion, catalog)
            except ProbeFailed as failed:
                unchecked.append(suggestion)
                report.append(
                    f"saved query {suggestion.name} stays unchecked: its run failed: "
                    f"{failed}"
                )
                continue
            if reason is None:
                published.append(suggestion)
            else:
                report.append(
                    f"saved query {suggestion.name} left out this time: {reason}"
                )
        published.sort(key=_by_name)
        unchecked.sort(key=_by_name)
        if not self.generate:
            return Outcome(published, report, unchecked)
        waiting = sum(state == s.ANALYSIS_STATE_SUGGESTED for state, _ in stored)
        room = MAX_SUGGESTIONS - waiting
        if room <= 0:
            report.append(
                f"no new suggestions: {waiting} are waiting for a person to "
                "certify or reject them"
            )
            return Outcome(published, report, unchecked)
        run = _Run(
            database_name,
            project,
            catalog,
            {shape(suggestion): state for state, suggestion in stored},
            {question_of(suggestion): state for state, suggestion in stored},
            {suggestion.name for _, suggestion in stored}
            | {table.name for table in catalog.tables},
            room,
            report,
        )
        try:
            history = asked(
                history_records(project.sdk.query_history(HISTORY_LIMIT)), catalog
            )
        except Exception as error:
            history = []
            report.append(f"cannot read the query history: {error}")
        for found in history:
            if run.full:
                break
            run.consider(found.suggestion, FROM_HISTORY, None)
        if not run.full and catalog.metrics():
            for found in self._ask(
                database_name, catalog, stored, run, report, reported_by or {}
            ):
                if run.full:
                    break
                run.consider(found, FROM_MODEL, self.model())
        report.append(f"{len(run.kept)} new suggested questions stored")
        return Outcome(published, report, unchecked)

    def _ask(
        self,
        database_name: str,
        catalog: Catalog,
        stored: Sequence[tuple[str, Suggestion]],
        run: _Run,
        report: list[str],
        reported_by: Mapping[str, str],
    ) -> list[Suggestion]:
        wanted = min(MAX_SUGGESTIONS, run.room - len(run.kept) + _SPARE)
        try:
            profiles = table_profiles(database_name)
        except Exception as error:
            profiles = []
            report.append(f"cannot read the table profiles: {error}")
        offered = [suggestion for _, suggestion in stored] + run.kept
        reply = self.ask(
            prompt(database_name, catalog, profiles, offered, wanted, reported_by),
            SuggestedQuestions,
        )
        if reply is None:
            report.append("the model suggested nothing: its call failed")
            return []
        made = []
        for found in reply.questions[:wanted]:
            suggestion = from_model(found)
            if suggestion is None:
                report.append(
                    f"candidate {found.name!r} dropped: it names no question, table "
                    "or metric"
                )
            else:
                made.append(suggestion)
        return made


def _by_name(suggestion: Suggestion) -> str:
    return suggestion.name


@dataclass
class _Run:
    """The candidates of one database in one run."""

    database_name: str
    project: Project
    catalog: Catalog
    #: State by shape of every stored question, rejected ones included.
    shapes: dict[tuple[Any, ...], str]
    #: The same, by :func:`question_of`.
    questions: dict[tuple[Any, ...], str]
    #: Names a saved query may not take: those of the stored questions and
    #: of the project's tables.
    names: set[str]
    room: int
    report: list[str]
    kept: list[Suggestion] = field(default_factory=list)
    tried: int = 0

    @property
    def full(self) -> bool:
        return len(self.kept) >= self.room or self.tried >= MAX_TRIED

    def drop(self, suggestion: Suggestion, reason: str) -> None:
        self.report.append(f"candidate {suggestion.question!r} dropped: {reason}")

    def consider(self, suggestion: Suggestion, source: str, model: str | None) -> None:
        from auto_ontology.dal.custom_analyses import (
            CustomAnalysisNameConflict,
            insert_suggestion,
        )

        state = self.shapes.get(shape(suggestion))
        if state is None and source == FROM_HISTORY:
            # The history holds this step's own check of every certified
            # question as a query of its own, and asked() leaves out its
            # conditions, order and limit, so only the question can match.
            state = self.questions.get(question_of(suggestion))
        if state == s.ANALYSIS_STATE_REJECTED:
            return self.drop(suggestion, "a person rejected the same query")
        if state is not None:
            return self.drop(suggestion, f"the same query is stored, {state}")
        reason = unknown_names(suggestion, self.catalog)
        if reason is None:
            self.tried += 1
            try:
                reason = unanswerable(self.project, suggestion, self.catalog)
            except ProbeFailed as failed:
                reason = f"it did not run: {failed}"
        if reason is not None:
            return self.drop(suggestion, reason)
        name = semantic_name(suggestion.name, self.names)
        kept = replace(suggestion, name=name, certified=False)
        query = structured_query(
            kept,
            self.database_name,
            source,
            model,
            statement(kept.request(), self.catalog),
        )
        for title in _titles(kept.question, self.database_name):
            try:
                insert_suggestion(title, kept.why, query)
                break
            except CustomAnalysisNameConflict:
                continue
        else:
            return self.drop(suggestion, "every name for it is taken")
        self.names.add(name)
        self.shapes[shape(kept)] = s.ANALYSIS_STATE_SUGGESTED
        self.questions[question_of(kept)] = s.ANALYSIS_STATE_SUGGESTED
        self.kept.append(kept)
        self.report.append(f"suggested question {kept.question!r} stored as {name}")


def _titles(question: str, database_name: str) -> Iterable[str]:
    """Names for the custom analysis of ``question``, the plain one first;
    a custom analysis's name is unique across databases."""
    yield question[:191]
    for number in range(1, 10):
        suffix = (
            f" ({database_name})" if number == 1 else f" ({database_name} {number})"
        )
        yield question[: 191 - len(suffix)] + suffix
