# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The strong model's one structured answer to a question (plan D42 step 5,
D43): a metric query or a listing of one table, "no metric fits" with a
drafted metric, "no group-by for this", or an answer about the ontology
itself; the messages that ask for it, and the check of its query against
the served catalog (step 6). The query is a
:class:`~auto_ontology.hopsworks.semantic_project.QueryRequest`, which
:mod:`auto_ontology.hopsworks.semantic_sql` writes as MetricFlow SQL. A
question about the ontology's structure is
answered by one of the app's fixed graph queries (``graph``,
:mod:`.graph_queries`), which the reply names with its parameters.

In a conversation the model is shown its earlier turns (:class:`Earlier`):
each question, answer, query and the rows the turn showed. A change of an
earlier query is planned from that query, and a reply about what was shown
needs none: ``redraw`` shows an earlier result another way, ``about_result``
answers a question about it, and ``no_earlier_turn`` says that a question
which refers to an earlier answer has none to refer to.

When the system's documents offer the question passages (HWORKS-3942 plan
D8), the model is shown them and answers a :class:`DocumentPlan`: a sixth
kind, ``document``, answered from the passages with citations, and a query
that may ask for the documents beside its result (``with_documents``) and
names the statements of documents that decided it (``used``). Without
passages the messages and the schema are those of a system without
documents."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from auto_ontology.hopsworks.semantic_project import (
    PATH,
    Catalog,
    GatewayMetric,
    GroupBy,
    QueryRequest,
    TimeRange,
    own_name,
    own_order,
    split_grain,
)
from auto_ontology.hopsworks.semantic_sql import Unrendered, statement
from auto_ontology.retrieval.semantic_chat import graph_queries
from auto_ontology.retrieval.semantic_chat.citations import CitedStatement
from auto_ontology.retrieval.semantic_chat.documents import (
    Offered,
    fitted_to,
    prompt_part,
)
from auto_ontology.utils.llm_invoke import StrictLLMOutputModel
from auto_ontology.utils.plural import plural

METRIC_QUERY = "metric_query"
LISTING = "listing"
NO_METRIC = "no_metric_fits"
NO_DIMENSION = "no_dimension"
INFORMATION = "information"
#: An earlier turn's result shown another way, from its rows, with no query.
REDRAW = "redraw"
#: A question about an earlier turn's result, answered from its rows.
ABOUT_RESULT = "about_result"
#: A question that refers to an earlier turn of a conversation that has none.
NO_EARLIER_TURN = "no_earlier_turn"
#: A question about the ontology's structure, answered by one of the app's
#: fixed graph queries (:mod:`.graph_queries`).
GRAPH = "graph"
#: The kinds of a reply about what an earlier turn showed.
EARLIER_KINDS = (REDRAW, ABOUT_RESULT)
KINDS = (
    METRIC_QUERY,
    LISTING,
    NO_METRIC,
    NO_DIMENSION,
    INFORMATION,
    REDRAW,
    ABOUT_RESULT,
    NO_EARLIER_TURN,
    GRAPH,
)
DOCUMENT = "document"
#: The kinds of a question the documents offer passages.
DOCUMENT_KINDS = (*KINDS, DOCUMENT)
#: Characters of the user message, at most.
PROMPT_LIMIT = 40_000
#: Characters of the organization's instructions and glossary shown, at most.
INSTRUCTIONS_CHARS = 4_000
#: The parts of the user message after the question, in order, each with the
#: share of what the question, the conversation and the instructions leave
#: of :data:`PROMPT_LIMIT` it is given at least when the parts do not all
#: fit. A part that needs less leaves the rest to the parts that need more,
#: the first first; a part cut to fit says what it left out. Each table of
#: the listing is given an equal share of the listing's, and what a table
#: needs less is left to the tables after it.
SHARES = {
    "metrics": 0.15,
    "tables": 0.30,
    "documents": 0.28,
    "saved": 0.07,
    "datasets": 0.12,
    "terms": 0.08,
}
#: Characters of the full group-by sets a ``no_dimension`` reply is shown.
SETS_CHARS = 20_000
#: Room kept for the line that says what a cut part left out.
_LEFT_OUT_CHARS = 60
#: The conversation as the plan is shown it: the turns the conversation's
#: history keeps (its last five), each question clipped to
#: :data:`CONTEXT_QUESTION_CHARS` characters, each answer to
#: :data:`CONTEXT_ANSWER_CHARS`, each result to its columns and first
#: :data:`CONTEXT_ROWS` rows, a value to :data:`CONTEXT_VALUE_CHARS`; and
#: :data:`CONTEXT_CHARS` in all, the oldest turns left out first.
CONTEXT_CHARS = 8_000
CONTEXT_QUESTION_CHARS = 300
CONTEXT_ANSWER_CHARS = 500
CONTEXT_ROWS = 8
CONTEXT_VALUE_CHARS = 60
#: The chart types a redraw may ask for, ``table`` for the rows as a table.
REDRAW_TYPES = ("bar", "hbar", "line", "area", "grouped-bar", "delta", "kpi", "table")
_DESCRIPTION_CHARS = 160
_COLUMN_CHARS = 80

_SYSTEM = """\
You answer a question about data with one query of one table of a semantic \
layer, or say why no query answers it. Choose one kind:

- metric_query: one or more listed metrics, all of one table. Each group_by, \
filter and order_by name must be in that table's group-by set.
- listing: the question asks for rows or values rather than an aggregate. \
table is the listed table to list from, group_by and filters only from its \
group-by set, no metrics. every_row true lists every row, false each \
distinct combination once.
- no_metric_fits: no listed metric measures what is asked, but a dataset \
shown has the columns to compute it. Draft one metric in draft, and write \
the query as if it existed: metrics [<dataset>.<the draft's name>], with \
group_by and filters of that dataset's group-by set. A filter, group-by or \
time range the question adds belongs in the query and is never a reason to \
draft: the sales of one region are a listed sales metric with a filter on \
the region.
- no_dimension: a listed metric measures it, but the question groups or \
filters by something its table's group-by set does not cover. Say in missing \
what has to be added to the semantic project. A drafted metric cannot add a \
group-by.
- information: a question about the ontology itself (what a term means, \
which metrics or tables there are), answered in answer from the ontology \
shown, with no query.
- graph: a question about the ontology's structure that needs a count, a \
complete list, the steps of a process, what an item is related to or a path \
between two items: answered by one of the app's fixed graph queries, which \
graph names with its parameters, with no query of the data.
- redraw: the question asks to see an earlier turn's result another way (a \
chart, another chart type, a table) and that result's columns hold what it \
asks for. No query. refers_to is that turn and chart says how: type one of \
bar, hbar, line, area, grouped-bar, delta, kpi or table, and x, y and hue \
columns of that result, or null to have them chosen: x the categories or \
the time, y the numbers, whichever way the chart is drawn. When the result \
lacks what is asked (it is not by month, say), write the query instead. For \
an earlier graph answer, type is the chart the question asks for even when \
its rows hold no number: the answer then says there is nothing to chart.
- about_result: a question about an earlier turn's result or what it means \
(which is largest, why one is lower, what a column counts). No query: it is \
answered from that result's rows and the definitions. refers_to is that \
turn; answer is null.
- no_earlier_turn: the question refers to an earlier answer ("this", "it", \
"graph this", "by month") and the conversation has no earlier turn.

The conversation:
- Its earlier turns are shown, numbered, each with the question, the answer, \
the query and the result it showed. "Question as asked" is the member's own \
words; "As a standalone question" is a rewrite of it for searching, which \
may leave out or add something: plan from the question as asked and the \
conversation.
- A question that changes an earlier turn's query (by month, only 2025, top \
5 instead, and for Georgia?) is a metric_query or a listing built from that \
query: keep its table, metrics, group-bys, filters, time range and order, \
and change only what the question changes. refers_to is that turn.
- A question that asks something new is planned from nothing: it keeps no \
metric, group-by, filter or time range of an earlier turn, and refers_to is \
null.
- A question that changes an earlier graph turn (the next page, only the \
certified ones) is a graph reply with that turn's graph query and only what \
the question changes; refers_to is that turn.

Names and values:
- Use names exactly as listed; never make one up. A metric is named \
<table>.<metric>, as listed. table is the table the query reads: the table \
of its metrics, or for a listing the table it lists from.
- A group-by is a name of the table's group-by set: one of its own fields \
(status), or a field of a related table by its path, the relationships that \
reach it and the field with dots between (customer.country, \
customer.region.name). For \
"which X" or "per X", group by a field that names X (a name, code or label) \
rather than its id, unless the question asks for ids.
- A date takes one of its grains after a colon, as order_date:month. A \
table's metrics are reported by the date it lists as "reported by": a \
period of the metric's own time (by month, per year) is that date with the \
grain, as order_date:month or sales_orders.order_date:year; another date \
only when the question names it.
- filters: group_by, op (one of = != < <= > >= IN, NOT IN, LIKE, IS NULL, \
IS NOT NULL) and value as a JSON literal: "Delivered", 20, ["SE", "NO"], or \
null for IS NULL.
- where only for what filters cannot say (OR, expressions): a Trino SQL \
condition over the table's group-bys, as status = 'Delivered' OR \
customer.country = 'SE'. A grain is written DATE_TRUNC('month', order_date) \
in it, never with a colon.
- having filters on a metric's value: metric, op, value.
- order_by names a metric or a group-by of the query; a leading - sorts \
descending. Set limit for a top or bottom few, otherwise null.
- time_start and time_end bound the date the table is reported by, \
inclusive ISO dates, only for a period the question names, relative (today, \
this month, last year) or absolute (March 2025, in 2025); a table reported \
by no date takes a filter on one of its dates instead, and so does a period \
of another date. period quotes the words that name it, exactly as the question \
or the earlier turn whose time range the query keeps writes them. A \
question that names no period has no time range and period null, whatever \
the date: today's date is given to resolve a relative period, never to add \
one.
- A value under "Values named in the question" is filtered on with the \
group-by listed for it in the query's table and that exact value.

A drafted metric:
- dataset is a dataset shown under "Datasets and their columns", the one \
whose rows the metric measures.
- expr is Trino SQL: one aggregate over that dataset's own columns, such as \
SUM(quantity * unit_price), COUNT(DISTINCT customer_id), \
AVG(CASE WHEN status = 'returned' THEN 1 ELSE 0 END) for the share of a \
subset or AVG(DATE_DIFF('day', order_date, delivered_on)) for a time \
between two dates; or an expression over listed metrics of that dataset, each read as \
AGG(<metric>), such as \
CAST(AGG(revenue) AS DOUBLE) / NULLIF(AGG(order_count), 0).
- A division is always written CAST(a AS DOUBLE) / NULLIF(b, 0): whole \
numbers divide as whole numbers, so a share of two counts would read 0.
- Trino's date functions are DATE_DIFF('day', earlier, later), \
DATE_TRUNC('month', order_date), DATE_ADD('day', 7, order_date) and \
YEAR(order_date): never DATEDIFF, DATEADD or another dialect's.
- name in snake_case and not a metric of that dataset; label and \
description say what it measures.

Counts:
- counts names what a question that asks how many counts: the Term of the \
ontology or of a statement of the documents that names it (Customer, \
Backorder), else the thing as the question says it, singular; null for any \
other question.
- A count is answered only by a metric that counts that very thing: the rows \
of its dataset are it, as its label, its description and the Term of the \
dataset say. A count of something else is never an answer, not even the \
closest one: a count of orders does not count backorders. A kind of the \
thing a metric counts is counted with a filter that selects the kind. When \
no listed metric counts the thing, the kind is no_metric_fits, with a draft \
only over a dataset whose rows are the thing, and with no such dataset no \
draft.

The ontology's graph (kind graph):
- graph names one query: count, the items of type, or of each of types \
when the question counts several; list, the items of type by name, \
page_size of them (at most 200, 50 when null) from offset (0 when null); \
neighbours, what the item name is related to, depth 1 or 2 steps away, by \
one relationship when the question names one, with the tables and Terms \
the Terms page relates a Term or a table to; process, the steps of the \
process name in order with their roles and systems, and the business rules \
stated in the same documents; path, how the item name is related to the \
item to: through a table two Terms share, as the Terms page relates them, \
else in at most 4 steps; gaps, the items of type missing a definition, a \
source, a role (a Step no role performs, a Process with such a step), or \
whose source was lost (missing: definition, source, role or source_lost), \
also when the question asks how many miss it: the answer gives the total.
- type is one of Term, Acronym, Process, Step, Role, System, BusinessRule, \
Table, Column, Metric, Document, Database, Schema or Tag: the items \
counted, listed or checked; for neighbours and path the type of name, and \
to_type of to, when the question says it, else null. types, only for a \
count of several types, lists each of them as type names one ("How many \
Terms, Roles and Systems are there?" is count with types Term, Role and \
System), else null.
- chart, for a graph question that also asks to see the answer as a chart: \
its type as for a redraw, x, y and hue null; null otherwise. A count draws \
one bar per type; rows without a number have nothing to chart, which the \
answer says.
- name and to are an item as the question names it, without "the" or its \
type: "the returns process" is name "returns". Never an id.
- state (extracted, waiting for review, or certified), document (the \
document the items come from, as the question names it) and contains \
(words of their names, for a list) only when the question asks for them; \
relationship, for neighbours, one of IS_A, PART_OF, RELATED_TO, HAS_STEP, \
NEXT, PERFORMS, USES, ABOUT, SAME_AS, REPRESENTS, CONTAINS, READS, TAGGED, \
FOREIGN_KEY or CITES. Every parameter a query does not take is null.
- graph or information: information answers what a term means, or which \
metrics or tables a question can use, from the ontology shown. The ontology \
shown is only what the search found for the question, so a count, a \
complete list, the steps of a process, what an item is related to, a path, \
or the items missing something is graph, even when passages describe it. A \
count or list of the data's own rows (orders, customers) is a metric_query \
or a listing, never graph.
- Examples: "How many processes are there?" is count of Process. "List the \
acronyms" is list of Acronym. "What are the steps of the returns process?" \
is process, name "returns". "What is a frog run related to?" is neighbours, \
name "frog run", depth 1. "How is a frog run related to a customer?" is \
path, name "frog run", to "customer". "Which Terms have no definition?" is \
gaps of Term, missing definition. "How many processes are missing a \
role?" is gaps of Process, missing role. "How many certified Terms come from the \
order guide?" is count of Term, state certified, document "order guide". \
"What does backorder mean?" is information when no passage shown says it. \
"How many orders were placed?" is a metric_query.
- graph is null for every other kind.

explanation says in one sentence what the query computes and any \
assumption made."""

_DOCUMENTS = """

The organization's documents:
- document: a further kind, for a question the passages of the \
documents shown answer with no query (what a term means, how a process \
runs, what a rule says), in the question's own language. A question for \
the steps, roles or rules of a named process, or for a count, a list or a \
path of the ontology's items, is graph even when passages describe it: the \
graph holds them complete and in order, the passages shown only some. Write the answer \
in statements, one or two sentences each, source "document", with the \
numbers of the passages that state it in passages and the labels of the \
statements from documents it rests on in items, never in its text, and in \
sentences the numbers of the sentences of those passages it rests on, as \
3.2 for the second sentence of passage [3], whatever their language: the \
answer quotes them from the passage. Say only what the passages state. stated is true for a statement the passages state; a statement that \
says the documents do not state something has stated false and cites no \
passage or statement. When the passages do not state what is asked, the \
answer is that one statement, with nothing on what else they state. When \
a passage states what a term means, a question of its meaning is document, \
not information, though the ontology shown defines the term too: the \
answer then cites where it is stated. A question that also asks for a number, a total or rows \
of the data is never a document or a graph question, though its other part \
alone would be: it is a metric_query or a listing with with_documents true. Nor is a question for the values a \
group-by of a table holds (which statuses the orders have, which \
categories there are), even when a passage lists them: the data is the \
system of record and the documents describe it, so it is a listing, with \
with_documents true when the passages state them too.
- with_documents: true for a metric_query or a listing whose answer should \
also say what the documents state about the question (a definition, a \
rule, a step of a process it asks about), and always when a part of the \
question asks what no query gives, as the second part of "How many \
suppliers are there, and who approves a new one?"; the answer is then \
written once the query has run. Also true for no_metric_fits and no_dimension when the \
question asks what the documents state too: the answer then says what \
they state and why the data could not answer. false otherwise.
- used: the labels of the statements from documents that decided a \
metric, group-by, filter or time range of the query, [] when none did. A \
rule or a definition the documents state decides between metrics, \
dimensions and filters as the question's own words would.
- statements: [] unless the kind is document.
- A question the documents do not answer is planned as without them."""


class PlanFilter(StrictLLMOutputModel):
    group_by: str
    op: str
    value: str | None


class PlanHaving(StrictLLMOutputModel):
    metric: str
    op: str
    value: str


class DraftMetric(StrictLLMOutputModel):
    """A metric the model drafts for a question no metric answers: an
    aggregate calculation of ``dataset``."""

    name: str
    label: str
    description: str
    dataset: str
    expr: str


class ChartAsked(StrictLLMOutputModel):
    """How a redraw shows an earlier result, or a graph answer its rows: a
    chart type of :data:`REDRAW_TYPES` and its columns, ``None`` to have them
    chosen."""

    type: str
    x: str | None
    y: str | None
    hue: str | None


class GraphAsked(StrictLLMOutputModel):
    """The fixed graph query a ``graph`` reply asks for, with its parameters
    (:mod:`.graph_queries`)."""

    query: str
    type: str | None
    #: The types a count of several counts, one row each.
    types: list[str] | None
    name: str | None
    to: str | None
    to_type: str | None
    state: str | None
    document: str | None
    contains: str | None
    depth: int | None
    relationship: str | None
    missing: str | None
    offset: int | None
    page_size: int | None


class SemanticPlan(StrictLLMOutputModel):
    """The model's reply."""

    kind: str
    table: str | None
    metrics: list[str]
    group_by: list[str]
    filters: list[PlanFilter]
    where: list[str]
    having: list[PlanHaving]
    order_by: list[str]
    limit: int | None
    time_start: str | None
    time_end: str | None
    #: The words of the question, or of the earlier turn whose range the
    #: query keeps, that name the period ``time_start`` and ``time_end``
    #: bound.
    period: str | None
    every_row: bool
    draft: DraftMetric | None
    missing: str | None
    answer: str | None
    #: What a question that asks how many counts, as a Term names it;
    #: ``None`` for any other question.
    counts: str | None
    #: The number of the earlier turn the reply is about or builds on.
    refers_to: int | None
    #: How a redraw shows the earlier result, or a graph answer the chart
    #: its question asks for.
    chart: ChartAsked | None
    #: The graph query of a ``graph`` reply.
    graph: GraphAsked | None
    explanation: str


class DocumentPlan(SemanticPlan):
    """The model's reply when documents are offered."""

    with_documents: bool
    used: list[str]
    statements: list[CitedStatement]


#: ``(messages, schema) -> reply or None``, as
#: :func:`~auto_ontology.utils.llm_invoke.invoke_with_structured_output`
#: with a client bound.
Ask = Callable[[list[BaseMessage], type[SemanticPlan]], SemanticPlan | None]


@dataclass(frozen=True)
class Anchor:
    """A name in the question resolved to a stored value of a field,
    ``<dataset>.<column>``."""

    phrase: str
    field: str
    value: str


@dataclass(frozen=True)
class Earlier:
    """An earlier turn of the conversation: its number in the plan's prompt,
    the question as asked, the answer's text, its kind and query, and the
    result it showed: the columns and every row of the chart or table
    (``shown`` says which; ``None`` when it showed none)."""

    number: int
    question: str
    answer: str
    kind: str | None = None
    request: QueryRequest | None = None
    shown: str | None = None
    columns: tuple[str, ...] = ()
    rows: tuple[Mapping[str, Any], ...] = ()
    #: The title of the chart it showed.
    title: str | None = None
    #: For a turn that showed an earlier turn's result again, the question
    #: that result answers.
    answers: str | None = None
    #: The id the answer's message is kept under.
    message_id: str | None = None
    #: For a graph answer, its graph query (:meth:`.graph_queries.Answer.record`).
    graph: Mapping[str, Any] | None = None
    #: Whether its rows are only a part of what its query has.
    cut: bool | None = None

    @property
    def subject(self) -> str:
        """The question the rows this turn showed answer."""
        return self.answers or self.question

    def reference(self) -> dict[str, Any]:
        """What an answer that refers to this turn records of it: its number,
        its answer's message id and the question its rows answer."""
        return {
            "turn": self.number,
            "message_id": self.message_id,
            "question": self.subject,
        }


@dataclass
class Offer:
    """What one question is shown: names from the served catalog, the rest
    from the graph."""

    question: str
    #: Metrics, each ``<table>.<field>``.
    metrics: list[GatewayMetric]
    #: What a query of each table offered can group and filter by, by table:
    #: the tables of the metrics and those a listing may read.
    group_bys: dict[str, list[GroupBy]]
    #: The date each table's metrics are reported by, of those with one.
    reported_by: dict[str, str] = field(default_factory=dict)
    anchors: list[Anchor] = field(default_factory=list)
    #: Datasets a draft may read, as the tables of
    #: :func:`~auto_ontology.dal.metrics.fetch_semantic_context`.
    tables: list[dict[str, Any]] = field(default_factory=list)
    terms: list[dict[str, Any]] = field(default_factory=list)
    saved: list[dict[str, Any]] = field(default_factory=list)
    today: str = ""
    instructions: str = ""
    evidence: str = ""
    #: What the system's documents offer the question; ``None`` without
    #: documents or when they offer no passage.
    documents: Offered | None = None
    #: The question in the member's own words, when ``question`` is its
    #: standalone rewrite.
    asked: str = ""
    #: The earlier turns of the conversation, oldest first; ``None`` for a
    #: question asked outside one.
    conversation: Sequence[Earlier] | None = None
    #: The fields the question reaches, each ``<dataset>.<column>``: a table
    #: listed in part lists their group-bys first.
    dimensions: Sequence[str] = ()


def instructions(
    custom_prompts: str | None, acronyms: Sequence[Mapping[str, Any]] | None
) -> str:
    """The organization's custom prompts and acronyms as a section of the
    question, ``""`` when neither is set."""
    parts = []
    if text := (custom_prompts or "").strip():
        parts.append(f"ORGANIZATION INSTRUCTIONS\n{text}")
    definitions = [
        f"- {name}: {(entry.get('description') or '').strip()}"
        for entry in acronyms or []
        if (name := (entry.get("name") or "").strip())
    ]
    if definitions:
        parts.append(
            "GLOSSARY\nDefinitions the user's organization has registered. Use "
            "them to resolve abbreviations, shortcuts, and internal jargon in the "
            "question.\n" + "\n".join(definitions)
        )
    return "\n\n".join(parts)


def _clip(text: Any, limit: int = _DESCRIPTION_CHARS) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def _group_by_text(group_by: GroupBy) -> str:
    if group_by.time:
        return f"{group_by.name} (time: {'|'.join(group_by.grains) or 'any grain'})"
    return group_by.name


def table_line(
    table: str,
    group_bys: Sequence[GroupBy],
    date: str | None,
    budget: int | None = None,
    wanted: Collection[str] = (),
) -> str:
    """``table`` as a prompt lists it: the ``date`` its metrics are reported
    by, and its group-by set. With ``budget``, the line is cut to so many
    characters, keeping the group-bys over ``wanted`` fields
    (``<table>.<field>``) first, then those the fewest relationships away,
    and says how many it left out."""
    reported = f" (reported by: {date})" if date else ""
    head = f"- {table}{reported}: "
    names = [_group_by_text(g) for g in group_bys]
    listed = ", ".join(names)
    if budget is None or len(head) + len(listed) <= budget:
        return head + (listed or "(none)")
    ordered = sorted(group_bys, key=lambda g: (g.field not in wanted, len(g.path)))
    kept: list[str] = []
    used = len(head)
    for group_by in ordered:
        text = _group_by_text(group_by)
        if used + len(text) + 2 > budget - _LEFT_OUT_CHARS:
            break
        kept.append(text)
        used += len(text) + 2
    left = len(names) - len(kept)
    return f"{head}{', '.join(kept)} (and {plural(left, 'group-by')} more, left out for length)"


def _table_text(table: Mapping[str, Any]) -> str | None:
    """A dataset and what the ontology says of its columns, which the served
    catalog does not describe."""
    dataset = table.get("semantic_model")
    if not dataset:
        return None
    keys = set(table.get("pk") or ())
    columns = []
    for column in table.get("columns") or ():
        notes = [str(column.get("data_type") or "?")]
        if column["name"] in keys:
            notes.append("key")
        told = f"{column['name']} ({', '.join(notes)})"
        if column.get("description"):
            told += f": {_clip(column['description'], _COLUMN_CHARS)}"
        columns.append(told)
    head = f"- {dataset}" + (f" ({table['term']})" if table.get("term") else "")
    return f"{head}: {'; '.join(columns)}"


def _anchor_text(anchor: Anchor, group_bys: Mapping[str, Sequence[GroupBy]]) -> str:
    """``anchor`` with the group-by each offered table reads its field as."""
    found = [
        f"{group_by.name} in {table}"
        for table, offered in group_bys.items()
        for group_by in offered
        if group_by.field == anchor.field
    ]
    where = f" (as {', '.join(found)})" if found else ""
    return f'- "{anchor.phrase}": {anchor.field} = {json.dumps(anchor.value)}{where}'


def request_text(request: QueryRequest) -> str:
    """``request`` as compact JSON without its empty parts."""
    shown = {
        key: value
        for key, value in request.record().items()
        if value not in (None, [], {}) and not (key == "apply_group_by" and value)
    }
    return json.dumps(shown, default=str, ensure_ascii=False)


_SHOWN = {
    "table": "a table",
    "kpi": "a figure",
    "bar": "a bar chart",
    "hbar": "a horizontal bar chart",
    "line": "a line chart",
    "area": "an area chart",
    "grouped-bar": "a grouped bar chart",
    "delta": "a chart of the changes",
}


def shown_as(shown: str) -> str:
    """How a result shown as ``shown``, a chart type or ``table``, is
    named in a sentence."""
    return _SHOWN.get(shown, f"a {shown} chart")


def _cell(value: Any) -> Any:
    return _clip(value, CONTEXT_VALUE_CHARS) if isinstance(value, str) else value


def _turn_text(turn: Earlier) -> str:
    lines = [
        f"Turn {turn.number}. Asked: {_clip(turn.question, CONTEXT_QUESTION_CHARS)}"
    ]
    if turn.answer:
        lines.append(f"Answered: {_clip(turn.answer, CONTEXT_ANSWER_CHARS)}")
    if turn.request is not None:
        lines.append(f"Query ({turn.kind}): {request_text(turn.request)}")
    elif turn.graph is not None:
        lines.append(f"Graph query: {graph_queries.prompt_text(turn.graph)}")
    elif turn.kind:
        lines.append(f"Kind: {turn.kind}, no query")
    if turn.shown:
        rows = turn.rows[:CONTEXT_ROWS]
        lines.append(
            f"Result shown as {shown_as(turn.shown)}: {len(turn.rows)} rows, columns "
            f"{', '.join(turn.columns)}"
            + (", only a part of what the query has" if turn.cut else "")
            + (f"; the first {len(rows)}:" if len(rows) < len(turn.rows) else ":")
        )
        lines += [
            "  "
            + json.dumps(
                {key: _cell(value) for key, value in row.items()},
                default=str,
                ensure_ascii=False,
            )
            for row in rows
        ]
    else:
        lines.append("Result: no rows shown")
    return "\n".join(lines)


def conversation_part(turns: Sequence[Earlier]) -> str:
    """The earlier turns as the plan's prompt shows them, within
    :data:`CONTEXT_CHARS`: the newest turn always, clipped if it must be,
    and the older ones while they fit."""
    if not turns:
        return "The conversation so far: none, this is its first question."
    texts = [_turn_text(turn) for turn in turns]
    budget = CONTEXT_CHARS
    kept: list[str] = []
    for text in reversed(texts):
        if kept and len(text) + 2 > budget:
            break
        kept.append(text[:budget])
        budget -= len(text) + 2
    head = "The conversation so far, oldest first"
    if len(kept) < len(texts):
        head += f" (turns 1 to {len(texts) - len(kept)} left out for length)"
    return f"{head}:\n" + "\n\n".join(reversed(kept))


def _head(offer: Offer) -> str:
    """The question, with its conversation, evidence, the organization's
    instructions and the values it names."""
    lines = [f"Today: {offer.today}" if offer.today else ""]
    if offer.conversation is None:
        lines.append(f"Question: {offer.question}")
    else:
        asked = offer.asked or offer.question
        lines += ["", conversation_part(offer.conversation), ""]
        lines.append(f"Question as asked: {asked}")
        if offer.question != asked:
            lines.append(f"As a standalone question: {offer.question}")
    if offer.evidence:
        lines.append(f"Evidence: {offer.evidence}")
    if offer.instructions:
        shown = offer.instructions[:INSTRUCTIONS_CHARS]
        if len(shown) < len(offer.instructions):
            shown += (
                "\n(the rest of the organization's instructions left out for length)"
            )
        lines += ["", shown]
    if offer.anchors:
        lines += ["", "Values named in the question:"]
        lines += [_anchor_text(a, offer.group_bys) for a in offer.anchors]
    return "\n".join(lines).strip()


def _listed(
    title: str,
    items: Sequence[str],
    noun: str,
    cut: Callable[[str, int], str | None] | None = None,
) -> Callable[[int], str]:
    """A part of ``title`` and ``items``, as long as a budget lets it be.
    With ``cut``, which shortens an item to at most a length or gives
    ``None``, each item is given an equal share of the budget and what the
    items that need less leave (:func:`_shared`), and cut to it; without, the
    items that fit, in order. Then how many were left out."""

    def within(budget: int) -> str:
        whole = "\n".join([title, *items])
        if len(whole) <= budget:
            return whole
        room = budget - len(title) - _LEFT_OUT_CHARS
        kept = [title]
        if cut is not None:
            shares = _shared([len(item) + 1 for item in items], max(room, 0))
            for item, share in zip(items, shares, strict=True):
                fitted = item if len(item) < share else cut(item, share - 1)
                if fitted is not None:
                    kept.append(fitted)
        else:
            used = 0
            for item in items:
                if used + 1 + len(item) <= room:
                    kept.append(item)
                    used += 1 + len(item)
        left = len(items) - (len(kept) - 1)
        if left:
            kept.append(f"({plural(left, noun)} more left out for length)")
        return "\n".join(kept)

    return within


def _cut_columns(text: str, limit: int) -> str | None:
    """A dataset's line (:func:`_table_text`) with the first columns that fit
    in ``limit`` characters and how many were left out; ``None`` when not
    even its name does."""
    head, _, rest = text.partition(": ")
    columns = rest.split("; ") if rest else []
    fitted = None
    for count in range(len(columns)):
        left = f"({len(columns) - count} more columns left out for length)"
        line = f"{head}: {'; '.join([*columns[:count], left])}"
        if len(line) > limit:
            break
        fitted = line
    return fitted


_TABLES = (
    "Tables, each with its group-by set: what a query of it can group and "
    "filter by, and what a listing of it can list:"
)


#: A budget no part reaches, for a part's whole length.
_WHOLE = 10**9
#: A part of the user message: ``budget -> text``, at most that long.
Part = Callable[[int], str]


def _shared(needs: Sequence[int], room: int) -> list[int]:
    """Equal shares of ``room``, a need below its share given in full and
    the rest shared by the others."""
    given = list(needs)
    left = list(range(len(needs)))
    while left:
        share = room // len(left)
        small = [index for index in left if needs[index] <= share]
        if not small:
            for index in left:
                given[index] = share
            break
        room -= sum(needs[index] for index in small)
        left = [index for index in left if index not in small]
    return given


def _tables(offer: Offer) -> Part:
    """The tables' part, each table's line given an equal share of the
    part's budget, and what the lines that need less leave
    (:func:`table_line`)."""
    tables = [
        (table, group_bys, offer.reported_by.get(table))
        for table, group_bys in offer.group_bys.items()
    ]
    wanted = {*offer.dimensions, *(anchor.field for anchor in offer.anchors)}
    whole = [table_line(*table) for table in tables]

    def within(budget: int) -> str:
        if not tables:
            return f"{_TABLES}\n(none)"
        if len(_TABLES) + sum(len(line) + 1 for line in whole) <= budget:
            return "\n".join([_TABLES, *whole])
        shares = _shared([len(line) + 1 for line in whole], budget - len(_TABLES))
        return "\n".join(
            [
                _TABLES,
                *(
                    table_line(*table, share - 1, wanted)
                    for table, share in zip(tables, shares, strict=True)
                ),
            ]
        )

    return within


def _metric_line(metric: GatewayMetric) -> str:
    line = f"- {metric.name}"
    if metric.label and metric.label != metric.field:
        line += f": {metric.label}."
    if metric.description:
        line += f" {_clip(metric.description)}"
    if metric.group_by:
        line += f" A query of it must group by {', '.join(metric.group_by)}."
    return line


def _term_line(term: Mapping[str, Any]) -> str:
    line = f"TERM {term['name']}"
    if term.get("description"):
        line += f": {_clip(term['description'], 300)}"
    if term.get("synonyms"):
        line += f" Synonyms: {', '.join(term['synonyms'])}."
    return line


def _parts(offer: Offer) -> list[tuple[str, Part]]:
    """The parts after the question that ``offer`` has, in order, by their
    :data:`SHARES` name."""
    metrics = [_metric_line(metric) for metric in offer.metrics] or ["(none)"]
    found = [
        ("metrics", _listed("Metrics, each <table>.<metric>:", metrics, "metric")),
        ("tables", _tables(offer)),
    ]
    documents = offer.documents
    if documents:
        # Cut to its budget by fitted(), whose passages an answer cites.
        found.append(("documents", lambda _: prompt_part(documents)))
    if offer.saved:
        saved = [
            f'- "{_clip(s["question"], 200)}": {json.dumps(s["query"], sort_keys=True)}'
            for s in offer.saved
        ]
        found.append(("saved", _listed("Saved questions:", saved, "saved question")))
    tables = [text for text in map(_table_text, offer.tables) if text]
    if tables:
        found.append(
            (
                "datasets",
                _listed("Datasets and their columns:", tables, "dataset", _cut_columns),
            )
        )
    if offer.terms:
        terms = [_term_line(term) for term in offer.terms]
        found.append(("terms", _listed("Ontology:", terms, "Term")))
    return found


def _budgets(names: Sequence[str], needs: Sequence[int], room: int) -> list[int]:
    """What each part is given of ``room`` characters: what it needs when
    all fit; else its :data:`SHARES` share of ``room``, or what it needs
    when that is less, and what the parts that need less leave, to the
    parts in order."""
    if sum(needs) <= room:
        return list(needs)
    given = [
        min(need, int(room * SHARES[name]))
        for name, need in zip(names, needs, strict=True)
    ]
    spare = room - sum(given)
    for index, need in enumerate(needs):
        more = min(need - given[index], spare)
        given[index] += more
        spare -= more
    return given


def _laid_out(offer: Offer) -> tuple[str, list[tuple[str, int, Part]]]:
    """The question's part, and each later part with its budget."""
    head = _head(offer)
    parts = _parts(offer)
    needs = [len(part(_WHOLE)) for _, part in parts]
    room = max(0, PROMPT_LIMIT - len(head) - 2 * len(parts))
    budgets = _budgets([name for name, _ in parts], needs, room)
    return head, [
        (name, budget, part)
        for (name, part), budget in zip(parts, budgets, strict=True)
    ]


def fitted(offer: Offer) -> Offer:
    """``offer`` with only the documents' passages the user message has
    room for (:data:`SHARES`), and the statements they state
    (:func:`~auto_ontology.retrieval.semantic_chat.documents.fitted_to`);
    ``offer`` itself when they all fit. An answer cites only these."""
    if not offer.documents:
        return offer
    _, parts = _laid_out(offer)
    budget = next(budget for name, budget, _ in parts if name == "documents")
    if len(prompt_part(offer.documents)) <= budget:
        return offer
    return replace(offer, documents=fitted_to(offer.documents, budget))


def messages(offer: Offer) -> list[BaseMessage]:
    """The messages that ask the strong model for a :class:`SemanticPlan`.
    When the parts after the question do not all fit :data:`PROMPT_LIMIT`,
    each is given its share (:data:`SHARES`) and says what it left out; the
    documents keep the passages :func:`fitted` keeps, which is the offer an
    answer's citations are checked against. The conversation is bounded by
    itself (:func:`conversation_part`), the instructions by
    :data:`INSTRUCTIONS_CHARS`."""
    offer = fitted(offer)
    head, parts = _laid_out(offer)
    text = "\n\n".join([head, *(part(budget) for _, budget, part in parts)])
    system = _SYSTEM + _DOCUMENTS if offer.documents else _SYSTEM
    return [SystemMessage(content=system), HumanMessage(content=text[:PROMPT_LIMIT])]


def repair(
    asked: list[BaseMessage],
    reply: SemanticPlan,
    reason: str,
    *,
    citations: bool = False,
    told: str | None = None,
) -> list[BaseMessage]:
    """``asked`` with the refused reply and why, for the next attempt; with
    ``citations``, a reply whose citations did not check out; with ``told``,
    that message instead of a refusal's."""
    if told is None and citations:
        told = (
            f"The answer's citations do not check out: {reason}\n"
            "Answer again citing only the passages and statements shown, or "
            "choose another kind."
        )
    elif told is None:
        told = (
            f"The semantic layer refused that: {reason}\n"
            "Answer again with only the listed names, or choose another kind."
        )
    return [
        *asked,
        AIMessage(content=reply.model_dump_json()),
        HumanMessage(content=told),
    ]


def _value(text: str | None) -> Any:
    """A filter's value from the model's JSON literal; the text itself when
    it is not one."""
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


def request_of(plan: SemanticPlan, reported_by: Mapping[str, str]) -> QueryRequest:
    """The query a metric query or a listing asks for. Its table is the
    reply's, else the one its metrics are named in; a metric of another
    table keeps its whole name, which no table has. A time range bounds the
    date of ``reported_by`` for the table."""
    listing = plan.kind == LISTING
    metrics = [] if listing else [m.strip() for m in plan.metrics if m.strip()]
    tables = {name.rpartition(".")[0] for name in metrics if "." in name}
    table = (plan.table or "").strip() or (tables.pop() if len(tables) == 1 else None)
    time_range = (
        TimeRange(
            reported_by.get(table or "", ""),
            plan.time_start or None,
            plan.time_end or None,
        )
        if (plan.time_start or plan.time_end) and not listing
        else None
    )
    return QueryRequest(
        table=table,
        metrics=tuple(dict.fromkeys(own_name(m, table) for m in metrics)),
        group_by=tuple(
            dict.fromkeys(
                own_name(g.strip(), table) for g in plan.group_by if g.strip()
            )
        ),
        where=tuple(w.strip() for w in plan.where if w.strip()),
        filters=tuple(
            (own_name(f.group_by.strip(), table), f.op.strip().upper(), _value(f.value))
            for f in plan.filters
        ),
        having=()
        if listing
        else tuple(
            (own_name(h.metric.strip(), table), h.op.strip(), _value(h.value))
            for h in plan.having
        ),
        order_by=tuple(own_order(o.strip(), table) for o in plan.order_by if o.strip()),
        limit=plan.limit if plan.limit and plan.limit > 0 else None,
        time_range=time_range,
        apply_group_by=not (listing and plan.every_row),
    )


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def period_asked(reply: SemanticPlan, offer: Offer) -> bool:
    """Whether the time range of ``reply`` is one its question asks for:
    the words its ``period`` quotes are in the question as asked or in its
    standalone rewrite, or the reply keeps the range of the earlier turn it
    refers to, by its words or as it was. ``True`` for a reply without a
    time range."""
    if not (reply.time_start or reply.time_end):
        return True
    texts = [offer.question, offer.asked]
    turns = offer.conversation or ()
    if reply.refers_to is not None and 1 <= reply.refers_to <= len(turns):
        before = turns[reply.refers_to - 1]
        kept = (reply.time_start or None, reply.time_end or None)
        bounds = before.request.time_range if before.request is not None else None
        if bounds is not None and (bounds.start, bounds.end) == kept:
            return True
        texts += [before.question, before.subject]
    quoted = _words(reply.period or "")
    return bool(quoted) and any(f" {quoted} " in f" {_words(t)} " for t in texts)


#: A group-by's name over a relationship as a prompt or a reply writes it: a
#: path of more than one step.
GROUP_BY_NAME = re.compile(r"\b[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+\b")


def same_as(name: str, group_bys: Sequence[GroupBy]) -> str | None:
    """The one group-by of ``group_bys`` over the field ``name`` names
    through another relationship path, as ``city.state_province.name`` is
    ``state_province.name`` reached from a customer: the last two steps the
    same. ``None`` when none is, or several are."""
    path, _ = split_grain(name)
    tail = path.split(PATH)[-2:]
    if len(tail) < 2:
        return None
    found = {
        group_by.name
        for group_by in group_bys
        if group_by.name != path and group_by.name.split(PATH)[-2:] == tail
    }
    return found.pop() if len(found) == 1 else None


def refused_names(request: QueryRequest, catalog: Catalog) -> str | None:
    """Why ``request`` is no statement of ``catalog``, the served build's,
    worded to end a sentence; ``None`` when it is one
    (:func:`~auto_ontology.hopsworks.semantic_sql.statement`). A group-by its
    table does not offer is told the one that reads the same field through
    another path, when there is one."""
    if not request.metrics and not request.group_by:
        return "a query without metrics needs at least one group-by"
    stray = [m for m in request.metrics if PATH in m]
    if stray:
        return (
            f"{', '.join(stray)} {'is' if len(stray) == 1 else 'are'} not of "
            f"{request.table or 'one table'}: a query reads the metrics of one table"
        )
    if request.time_range is not None and request.time_range.field == "":
        return (
            f"{request.table} is reported by no date, so it takes no time range: "
            "filter one of its dates instead"
        )
    try:
        statement(request, catalog)
    except Unrendered as refused:
        told = str(refused)
        offered = catalog.group_bys(request.table)
        names = {g.name for g in offered}
        hints = []
        for name in request.names():
            if split_grain(name)[0] in names:
                continue
            other = same_as(name, offered)
            if other is not None:
                hints.append(f"{name} is {other}")
        if hints:
            told += f"; through another path {', '.join(hints)}, the same field"
        return told
    return None
