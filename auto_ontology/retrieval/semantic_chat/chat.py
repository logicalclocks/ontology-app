# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One question answered through the system's semantic project, as chat
events (plan D42; the steps are in the package's docstring).

Events, as the chat worker streams them: ``step`` (``start`` and ``end`` per
node, the end with a ``thought``), ``sql`` once the semantic layer compiled
the query, then ``result`` with the ``answer``, or ``error``. An answer
carries ``response``, ``sql_code`` (the SQL the semantic layer compiled the
query's MetricFlow SQL to, which is what Trino ran), ``sql_columns``,
``sql_response_from_db`` (the rows, as one JSON text in a list, the form the
chart step and the UI read), ``semantic_query`` (:meth:`SemanticChat.record`,
with the request and its MetricFlow SQL ``statement``) and, for a drafted
metric, ``draft`` and ``state`` ``pending_confirmation``.

Every call of the semantic layer that reads the served catalog or runs a
query is made as the member who asked, with the member token the question
carries (:attr:`Question.member_token`); a question without one ends in an
``error`` event. The project's definition files and builds are read and
written as the process's Hopsworks login, and nothing keeps a token or
hands one member's catalog to another
(:meth:`~auto_ontology.hopsworks.semantic_project.Project.as_member`).

A plan whose query cannot be written for the served build, such as one that
compares a number with a value that is none, or whose query Trino's analysis
refuses as it is written when it runs
(:func:`~auto_ontology.hopsworks.semantic_project.fails_analysis`), is
repaired: the model is told why and plans again, at most :data:`REPAIRS`
times.

With the system's documents (HWORKS-3942 plan D8), retrieval also offers
passages and statements of documents (:mod:`.documents`) to the plan, which
may answer from them alone (``document``) or ask for them beside a query's
result (``with_documents``); such an answer carries ``passages``, the
passages it cites as the sources record them (:mod:`.citations`). A reply
whose citations do not check out is repaired as a refused name is; after
the repairs a ``document`` reply is refused, and a query's answer is given
without the documents. A question that asked for the documents and whose
data half is refused (no metric fits, no dimension, a drafted metric or a
query refused after the repairs) is answered with what they state and
which part the data could not answer, and why.

A question about the ontology's structure (``graph``) is answered by one of
the app's fixed graph queries (:mod:`.graph_queries`) on the generation the
chat reads, which the reply names with its parameters: the answer's text is
the app's sentence above the rows, which the router keeps as its table with
no model call (``as_table``), or as the chart the question asks for
(``charts``) when the rows hold a quantity; ``semantic_query.graph`` keeps
the query, its parameters and what each name it gives was taken for. A
question for the steps of a process the graph holds is answered by its
process query even when the plan answered it from the documents, which
pass over steps their passages do not show; the passages it cited stay the
answer's sources.

In a conversation the plan is shown its earlier turns (:mod:`.earlier`),
and a reply about what one of them showed runs no query: a ``redraw``
answer carries the turn's rows and ``redrawn``, the chart the router keeps
as its chart message, or none for a table; an ``about_result`` answer is
written from the turn's rows and the served definitions by the model that
words answers, each figure it states checked against them; a question
that refers to an earlier turn of a conversation that has none is told
so (``no_earlier_turn``). Such an answer's ``semantic_query`` carries the
earlier turn's request and ``refers_to``, which names that turn, as does
a query's that the plan built from an earlier one.

A question that asks how many is answered only by a count metric, or a
drafted one, whose dataset's rows are what the plan says it counts
(``counts``): a count of something else is refused and repaired as a
refused name is, so that it ends without a figure rather than with another
thing's count. So is a filter on a text no row has, which would count 0 of
a value the plan made up; when the last reply then finds that no metric
counts it, the answer ends with that reply's reason, not with how an earlier
draft or query was repaired.
"""

from __future__ import annotations

import datetime
import json
import logging
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from typing import Any

import yaml

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from auto_ontology.hopsworks.semantic_bridge import (
    aggregate_of,
    fractional,
    semantic_name,
    without_filter,
)
from auto_ontology.hopsworks.semantic_mirror import NO_VALID_BUILD, computed_metrics
from auto_ontology.hopsworks.semantic_project import (
    Catalog,
    Execution,
    ProbeFailed,
    Project,
    QueryRequest,
    base_type,
    fails_analysis,
    status_of,
)
from auto_ontology.hopsworks.semantic_sql import Unrendered, statement
from auto_ontology.retrieval.semantic_chat import (
    citations,
    drafts,
    earlier,
    graph_queries,
    plan,
)
from auto_ontology.retrieval.semantic_chat.documents import (
    DocumentRetriever,
    Offered,
    OfferedItem,
    prompt_part,
)
from auto_ontology.retrieval.semantic_chat.retrieve import Retrieved, Retriever
from auto_ontology.store.context import GraphContextError
from auto_ontology.utils.plural import plural

logger = logging.getLogger(__name__)

RETRIEVE = "semantic_retrieve"
PLAN = "semantic_plan"
QUERY = "semantic_query"
EXPLAIN = "semantic_explain"
GRAPH = "semantic_graph"
#: Labels of the steps, for the UI.
NODE_LABELS = {
    RETRIEVE: "Finding metrics and dimensions",
    PLAN: "Writing the semantic query",
    QUERY: "Running the semantic query",
    EXPLAIN: "Answering from the result shown",
    GRAPH: "Querying the ontology graph",
}
#: Repairs of a refused reply, at most (plan D42 step 6, D43 step 1).
REPAIRS = 3
#: Further drafts asked for after one whose query does not run, at most.
DRAFT_RETRIES = 2
#: A question for the steps of a process, and the words that name it. A
#: ``document`` reply to one about a process the graph holds is answered by
#: the graph's process query, which has every step in order.
_STEPS_OF = re.compile(
    r"\bsteps?\s+(?:of|in|for)\s+(?P<name>.+?)[\s?.!]*$", re.IGNORECASE
)
#: The explanation such an answer records.
STEPS_FROM_THE_GRAPH = (
    "The question asks for the steps of a process the graph holds: they are read "
    "from the graph, complete and in order, and the passages that describe them "
    "are kept as the answer's sources."
)
#: Rows an answer keeps, at most (plan D50).
MAX_ROWS = 1000
#: Rows the answer's text is written from, at most.
TEXT_ROWS = 30
#: Metrics of the earlier queries of a conversation offered to the plan
#: beside those retrieval found, at most: a change of a query is planned
#: from it.
EARLIER_METRICS = 4
#: Tables whose group-by sets the plan is shown, at most.
MAX_TABLES = 8
PENDING = "pending_confirmation"
#: The types of a column whose values are text.
_TEXT = frozenset({"varchar", "char", "string"})
#: Why a question or a stored query without a member token is not run.
NO_TOKEN = (
    "the request carries no member token for the semantic layer, so nothing can "
    "be run as you: open the ontology app through Hopsworks"
)
NO_BUILD = (
    "the semantic project serves no build yet: run the compile job, or promote a "
    "valid build in Hopsworks"
)

#: ``prompt -> text``: the model that writes an answer's text.
Write = Callable[[str], str]
#: ``(messages, schema) -> answer or None``: the model that writes an answer
#: that composes a query's result and the documents.
Cite = Callable[
    [list[BaseMessage], type[citations.CitedAnswer]], citations.CitedAnswer | None
]


@dataclass
class Question:
    """One question as the chat worker hands it over: the asked text, the
    standalone one the follow-up rewrite made of it, the entity phase's
    anchors (``tbl``, ``col``, ``stored_value``, ``phrase``), the custom
    prompts and acronyms as one section, and who asked in which
    conversation, which a drafted metric records.

    ``history`` is the conversation's earlier turns, oldest first, as the
    router hands them over (:func:`~.earlier.turns` reads them); ``None``
    for a question asked outside a conversation. ``member_token`` is the
    asker's member token (``X-Hopsworks-User-Token``), which every call of
    the semantic layer for the question is sent with."""

    question: str
    processing_question: str = ""
    evidence: str = ""
    anchors: Sequence[Mapping[str, Any]] = ()
    instructions: str = ""
    asker: str | None = None
    conversation_id: str | None = None
    history: Sequence[Mapping[str, Any]] | None = None
    member_token: str | None = field(default=None, repr=False)

    @property
    def text(self) -> str:
        return (self.processing_question or self.question).strip()


def _step(node: str, phase: str, thought: str | None = None) -> dict[str, Any]:
    return {"type": "step", "phase": phase, "node": node, "thought": thought}


def _today() -> str:
    return datetime.date.today().isoformat()


def _default_ask(
    messages: list[BaseMessage], schema: type[plan.SemanticPlan]
) -> plan.SemanticPlan | None:
    from auto_ontology.utils.llm_invoke import (
        get_llm_client,
        invoke_with_structured_output,
    )

    return invoke_with_structured_output(get_llm_client(), messages, schema)


def _default_write(prompt: str) -> str:
    from auto_ontology.utils.llm_invoke import (
        get_non_reasoning_llm_client,
        safe_invoke_text,
    )

    return safe_invoke_text(get_non_reasoning_llm_client(max_tokens=1024), prompt)


def _default_cite(
    messages: list[BaseMessage], schema: type[citations.CitedAnswer]
) -> citations.CitedAnswer | None:
    from auto_ontology.utils.llm_invoke import (
        get_non_reasoning_llm_client,
        invoke_with_structured_output,
    )

    return invoke_with_structured_output(
        get_non_reasoning_llm_client(max_tokens=2048), messages, schema
    )


def _default_lease() -> AbstractContextManager[Any]:
    from auto_ontology.store import lease

    return lease.held(drafts.LEASE, wait_seconds=drafts.VALIDATE_WAIT_SECONDS)


def _default_dimensions(
    columns: Sequence[tuple[str | None, str, str]],
) -> dict[tuple[str | None, str, str], str]:
    from auto_ontology.dal.metrics import fetch_column_dimensions

    return fetch_column_dimensions(columns)


def _default_reported_by() -> dict[str, str]:
    from auto_ontology.dal.metrics import fetch_reporting_dates

    return fetch_reporting_dates()


def _default_store(**draft: Any) -> dict[str, Any]:
    from auto_ontology.dal.metric_drafts import insert_draft

    return insert_draft(**draft)


def _default_drafted() -> set[str]:
    from auto_ontology.dal.metric_drafts import drafted_names

    return drafted_names()


def _default_counting(counted: str, models: Sequence[str]) -> dict[str, Any]:
    from auto_ontology.dal.metrics import fetch_counting

    return fetch_counting(counted, models)


def _default_held(project: Project, sent: str) -> set[Any]:
    return {value for row in project.execute(sent).rows for value in row.values()}


#: The aggregations of a metric that counts the rows of its dataset.
_COUNTING = frozenset({"count", "count_distinct"})


def _anchor_column(anchor: Mapping[str, Any]) -> tuple[str | None, str, str]:
    schema, _, table = str(anchor.get("tbl") or "").rpartition(".")
    return (schema or None, table, str(anchor.get("col") or ""))


class _Stop(Exception):
    """Ends a question with an error event."""


class _Unanalyzed(Exception):
    """Trino's analysis refused the query as it is written, which a repair
    of the plan may change; its text is Trino's message."""


class QueryRefused(Exception):
    """The build the semantic project serves does not accept a stored
    request: its text says why, worded to end a sentence."""


class QueryFailed(Exception):
    """A stored request could not be run, for a reason that is not the
    request's: no semantic project or served build, or the semantic layer
    failed. Its text says why, worded to end a sentence."""


@dataclass
class _Turn:
    """What one question has gathered by the time it is planned.
    ``project`` is bound to the asker, ``catalog`` what the gateway gave
    them."""

    project: Project
    catalog: Catalog
    offer: plan.Offer
    retrieved: Retrieved
    #: What the documents offer the question; ``None`` without documents.
    offered: Offered | None = None
    #: The conversation's earlier turns; ``None`` outside a conversation.
    conversation: list[plan.Earlier] | None = None
    #: Whether the model was told that a value a draft names is none of the
    #: column's, and how many of its drafts did not run.
    values_told: bool = False
    drafts_failed: int = 0

    @property
    def build(self) -> int | None:
        """The build the gateway serves the asker."""
        return self.catalog.build_id


@dataclass
class SemanticChat:
    """The chat of one system. Every collaborator is replaceable for a test:
    ``open_project`` gives the semantic project of ``ontology.yaml`` as the
    app's login (``None`` before it exists), which is kept and bound to each
    asker per question (:meth:`Project.as_member
    <auto_ontology.hopsworks.semantic_project.Project.as_member>`), ``ask`` is
    the strong model's
    structured call, ``write`` the model that words an answer (``None``
    words it plainly), ``documents`` retrieves the system's documents
    (``None`` without them), ``cite`` writes an answer from a query's
    result and the documents (``None`` gives the query's answer alone), and
    the rest read the graph and RonDB."""

    open_project: Callable[[], Project | None]
    ask: plan.Ask = _default_ask
    write: Write | None = _default_write
    retriever: Retriever = field(default_factory=Retriever)
    clock: drafts.Clock = field(default_factory=drafts.Clock)
    today: Callable[[], str] = _today
    dimensions_of: Callable[
        [Sequence[tuple[str | None, str, str]]],
        dict[tuple[str | None, str, str], str],
    ] = _default_dimensions
    reported_by: Callable[[], dict[str, str]] = _default_reported_by
    store_draft: Callable[..., dict[str, Any]] = _default_store
    drafted: Callable[[], set[str]] = _default_drafted
    counting: Callable[[str, Sequence[str]], dict[str, Any]] = _default_counting
    #: The values a statement of one column returns.
    held: Callable[[Project, str], set[Any]] = _default_held
    draft_turn: Callable[[], AbstractContextManager[Any]] = _default_lease
    documents: DocumentRetriever | None = None
    cite: Cite | None = _default_cite
    graph: graph_queries.GraphQueries = field(
        default_factory=graph_queries.GraphQueries
    )
    _project: Project | None = field(default=None, init=False, repr=False)

    # -- the question -------------------------------------------------------

    def stream(self, question: Question) -> Iterator[dict[str, Any]]:
        """The events of one question, as the module says. Never raises for
        a failure of the semantic layer or the model: it ends in an
        ``error`` event. A graph that is not bound raises."""
        try:
            yield _step(RETRIEVE, "start")
            turn = self._gather(question)
            found = (
                f"{plural(len(turn.offer.metrics), 'candidate metric')} and "
                f"{plural(len(turn.offer.group_bys), 'table')} from build "
                f"{turn.build} of {turn.project.name}"
            )
            if turn.offered is not None:
                found += (
                    f"; {plural(len(turn.offered.passages), 'passage')} and "
                    f"{plural(len(turn.offered.items), 'statement')} of documents"
                )
                skipped = list(turn.offered.skipped)
                if turn.offered.left_out:
                    skipped.append(
                        f"{plural(turn.offered.left_out, 'more passage')} left out "
                        "for length"
                    )
                if skipped:
                    found += f" ({'; '.join(skipped)})"
            yield _step(RETRIEVE, "end", found)
            yield _step(PLAN, "start")
            yield from self._answer(question, turn)
        except GraphContextError:
            raise
        except _Stop as stop:
            yield {"type": "error", "message": str(stop)}
        except Exception as error:
            logger.exception("The semantic chat failed")
            yield {
                "type": "error",
                "message": f"The question could not be answered: {error}",
                "error_type": type(error).__name__,
            }

    def project(self) -> Project:
        """The system's semantic project as the process's login, which
        carries no member's credential and is kept across questions. Raises
        :class:`QueryFailed` when there is none, or it cannot be opened."""
        if self._project is None:
            try:
                self._project = self.open_project()
            except Exception as error:
                raise QueryFailed(
                    f"the semantic project cannot be opened: {error}"
                ) from error
        if self._project is None:
            raise QueryFailed(
                "the system has no semantic project yet: run the compile job, which "
                "publishes it"
            )
        return self._project

    def served(self, token: str | None) -> tuple[Project, Catalog]:
        """The system's semantic project bound to the member ``token``
        names, and the catalog the gateway gives them, whose ``build_id``
        is the build they are served. The gateway keeps each caller's view
        of a project for up to a minute, so the process's login may be on
        another build: it is never asked. Raises :class:`QueryFailed`
        without a token, when there is no project or no served build, or
        when the semantic layer does not answer."""
        if not token:
            raise QueryFailed(NO_TOKEN)
        member = self.project().as_member(token)
        try:
            catalog = member.catalog()
        except Exception as error:
            if status_of(error) not in (401, 403):
                # The project may have been replaced; a refused member says
                # nothing about it.
                self._project = None
            if getattr(error, "error_code", None) == NO_VALID_BUILD:
                raise QueryFailed(NO_BUILD) from error
            raise QueryFailed(f"the semantic layer does not answer: {error}") from error
        if catalog.build_id is None:
            raise QueryFailed(NO_BUILD)
        return member, catalog

    def _gather(self, question: Question) -> _Turn:
        try:
            member, catalog = self.served(question.member_token)
        except QueryFailed as failed:
            why = str(failed).rstrip(" .")
            raise _Stop(f"The question cannot be answered: {why}.") from failed
        metrics = catalog.metrics()
        anchors = self._anchors(question.anchors)
        retrieved = self.retriever.retrieve(
            question.text, metrics, [anchor.field for anchor in anchors]
        )
        by_name = {metric.name: metric for metric in metrics}
        conversation = (
            earlier.turns(question.history) if question.history is not None else None
        )
        named = list(retrieved.metrics)
        tables: list[str] = []
        added = 0
        for before in reversed(conversation or []):
            if before.request is None:
                continue
            tables += [before.request.table] if before.request.table else []
            for name in before.request.metric_names():
                if name in by_name and name not in named and added < EARLIER_METRICS:
                    named.append(name)
                    added += 1
        shown = [by_name[name] for name in named]
        tables = [
            *(metric.table for metric in shown),
            *tables,
            *(found.rpartition(".")[0] for found in retrieved.dimensions),
        ]
        offered_tables = [
            table for table in dict.fromkeys(tables) if catalog.table(table) is not None
        ] or list(dict.fromkeys(metric.table for metric in metrics))
        group_bys = {
            table: catalog.group_bys(table) for table in offered_tables[:MAX_TABLES]
        }
        offered = (
            self.documents.retrieve(
                question.text, [str(t["id"]) for t in retrieved.terms if t.get("id")]
            )
            if self.documents is not None
            else None
        )
        reported_by = {
            table: date
            for table, date in self.reported_by().items()
            if table not in group_bys or any(g.name == date for g in group_bys[table])
        }
        offer = plan.Offer(
            question=question.text,
            metrics=shown,
            group_bys=group_bys,
            reported_by=reported_by,
            anchors=anchors,
            tables=retrieved.tables,
            terms=retrieved.terms,
            saved=retrieved.saved,
            today=self.today(),
            instructions=question.instructions,
            evidence=question.evidence,
            documents=offered or None,
            asked=question.question.strip(),
            conversation=conversation,
            dimensions=retrieved.dimensions,
        )
        # The passages the plan's prompt has room for, which alone an answer
        # may cite.
        offer = plan.fitted(offer)
        if offered:
            offered = offer.documents
        return _Turn(member, catalog, offer, retrieved, offered, conversation)

    def _anchors(self, anchors: Sequence[Mapping[str, Any]]) -> list[plan.Anchor]:
        """Each anchor whose column the served build has a field over, as
        that field and the stored value (plan D42 step 2)."""
        if not anchors:
            return []
        found = self.dimensions_of([_anchor_column(a) for a in anchors])
        made = []
        for anchor in anchors:
            column = _anchor_column(anchor)
            over = found.get(column) or found.get((None, column[1], column[2]))
            if over is not None:
                made.append(
                    plan.Anchor(
                        str(anchor.get("phrase") or ""),
                        over,
                        str(anchor.get("stored_value") or ""),
                    )
                )
        return list(dict.fromkeys(made))

    # -- the model's answer --------------------------------------------------

    def _answer(self, question: Question, turn: _Turn) -> Iterator[dict[str, Any]]:
        asked = plan.messages(turn.offer)
        offered = turn.offer.documents
        schema = plan.DocumentPlan if offered else plan.SemanticPlan
        kinds = plan.DOCUMENT_KINDS if offered else plan.KINDS
        reason = None
        reply = None
        # Why the last drafted metric was refused, as the asker is told it
        # and as the repair was: a repair that then gives neither a query
        # nor a draft ends the question with it.
        refused_draft: str | None = None
        draft_reason: str | None = None
        # What the count check found of this attempt, in the asker's words:
        # a counting question that ends on it is answered with that.
        miscounted: str | None = None
        # Why the last answer from the documents was refused, which a
        # question that ends unanswered is told.
        uncited: str | None = None
        # Whether a reply asked for the documents beside the data, or said
        # the question counts something: a data half refused at the end is
        # then answered with what the documents state of it.
        with_documents = False
        # Whether a no_dimension reply was shown the full group-by sets of
        # its metrics' tables, which one is before it may stand.
        sets_shown = False
        # Whether a reply said the question counts something.
        counting = False
        # Whether a repair was told that some of a filter's values have no row:
        # those left after it may be the question's own.
        partly_told = False
        for attempt in range(REPAIRS + 1):
            reply = self.ask(asked, schema)
            if reply is None:
                raise _Stop("The model gave no answer to the question.")
            if not plan.period_asked(reply, turn.offer):
                logger.info(
                    "Dropped the time range %s to %s: the question names no period",
                    reply.time_start,
                    reply.time_end,
                )
                reply = reply.model_copy(
                    update={"time_start": None, "time_end": None, "period": None}
                )
            with_documents |= bool(getattr(reply, "with_documents", False))
            with_documents |= bool((reply.counts or "").strip())
            counting |= bool((reply.counts or "").strip())
            citing = False
            told: str | None = None
            # The reason the model's repair is told in place of ``reason``,
            # which is logged.
            repaired: str | None = None
            miscounted = None
            if reply.kind not in kinds:
                reason = f"{reply.kind!r} is not one of {', '.join(kinds)}"
            elif refused_draft is not None and _gives_up(reply):
                break
            elif (
                reply.kind in (*plan.EARLIER_KINDS, plan.NO_EARLIER_TURN)
                and not turn.conversation
            ):
                yield _step(PLAN, "end", "the conversation has no earlier turn")
                yield self._result(
                    turn,
                    reply,
                    kind=plan.NO_EARLIER_TURN,
                    response=earlier.NOTHING_EARLIER,
                )
                return
            elif reply.kind == plan.NO_EARLIER_TURN:
                assert turn.conversation is not None
                told = (
                    f"The conversation has {len(turn.conversation)} earlier turns, "
                    "so no_earlier_turn does not answer it. Answer again: about "
                    "one of them, or a query."
                )
                reason = "the conversation has earlier turns"
            elif reply.kind in plan.EARLIER_KINDS and (
                (told := self._unreferred(turn, reply)) is not None
            ):
                reason = told
            elif reply.kind in plan.EARLIER_KINDS:
                assert turn.conversation is not None and reply.refers_to is not None
                before = turn.conversation[reply.refers_to - 1]
                if reply.kind == plan.ABOUT_RESULT:
                    yield _step(
                        PLAN, "end", f"about the result of turn {before.number}"
                    )
                    yield from self._about(question, turn, reply, before)
                    return
                drawn = self._redraw(turn, reply, before)
                if isinstance(drawn, dict):
                    yield _step(
                        PLAN,
                        "end",
                        f"drawn again from the rows of turn {before.number}",
                    )
                    yield drawn
                    return
                told = (
                    f"Turn {before.number}'s result cannot be shown as asked: {drawn}.\n"
                    "Answer again: a redraw with columns that result has, or a "
                    f"metric_query built from turn {before.number}'s query that gives "
                    "what is asked."
                )
                reason = drawn
            elif (
                offered
                and reply.kind == plan.DOCUMENT
                and (steps := self._steps_asked(question)) is not None
            ):
                assert isinstance(reply, plan.DocumentPlan)
                yield _step(
                    PLAN,
                    "end",
                    f'the steps of the process "{steps.name}", which the graph '
                    "holds: a process query of the ontology graph",
                )
                yield from self._graph(
                    turn,
                    reply.model_copy(update={"explanation": STEPS_FROM_THE_GRAPH}),
                    steps,
                    self._cited(reply, offered),
                )
                return
            elif offered and reply.kind == plan.DOCUMENT:
                assert isinstance(reply, plan.DocumentPlan)
                reason = citations.check(reply.statements, offered, data=False)
                if reason is None and citations.states_nothing(reply.statements):
                    yield _step(PLAN, "end", "the documents do not state it")
                    composed = citations.compose(reply.statements, offered)
                    yield self._result(
                        turn,
                        reply,
                        kind=plan.INFORMATION,
                        response=composed.response,
                    )
                    return
                if reason is None:
                    yield _step(PLAN, "end", "answered from the documents")
                    composed = citations.compose(reply.statements, offered)
                    result = self._result(turn, reply, response=composed.response)
                    result["answer"]["passages"] = composed.passages
                    yield result
                    return
                citing = True
                uncited = reason
            elif reply.kind == plan.GRAPH:
                checked = graph_queries.check(reply.graph)
                if isinstance(checked, str):
                    reason = checked
                    told = (
                        f"The graph query cannot run: {checked}.\n"
                        "Answer again with a graph query and parameters as the "
                        "instructions give them, or choose another kind."
                    )
                else:
                    yield _step(
                        PLAN, "end", f"a {checked.query} query of the ontology graph"
                    )
                    yield from self._graph(turn, reply, checked)
                    return
            elif reply.kind == plan.INFORMATION:
                yield _step(PLAN, "end", "answered from the ontology")
                yield self._result(turn, reply, response=reply.answer or "")
                return
            elif reply.kind == plan.NO_DIMENSION and (
                (reason := self._dimension_offered(turn, reply)) is not None
            ):
                # A metric of the reply offers what it calls missing: repaired
                # below like a refused name, never answered as missing.
                pass
            elif (
                reply.kind == plan.NO_DIMENSION
                and not sets_shown
                and attempt < REPAIRS
                and (told := self._group_by_sets(turn, reply)) is not None
            ):
                sets_shown = True
                reason = "it was shown the full group-by sets"
            elif reply.kind == plan.NO_DIMENSION:
                yield _step(PLAN, "end", "no dimension or join answers it")
                missing = (reply.missing or "a dimension or join").rstrip(" .")
                yield self._refused_data(
                    question,
                    turn,
                    reply,
                    with_documents,
                    response=(
                        "No field or relationship of the semantic project answers "
                        f"this, and a drafted metric cannot add one: {missing}. "
                        "Compile or a person in Hopsworks has to add it."
                    ),
                )
                return
            elif reply.kind == plan.NO_METRIC:
                if reply.draft is None:
                    yield _step(PLAN, "end", "no metric fits")
                    yield self._refused_data(
                        question,
                        turn,
                        reply,
                        with_documents,
                        response=(
                            "No metric of the semantic project measures this, and "
                            "none could be drafted from the datasets shown."
                        ),
                    )
                    return
                outcome = self._draft(question, turn, reply, reply.draft)
                if isinstance(outcome, dict):
                    yield _step(PLAN, "end", "no metric fits: a metric is drafted")
                    yield outcome
                    return
                if isinstance(outcome, _Miscount):
                    miscounted = outcome.found
                refused_draft = (
                    outcome.found
                    if isinstance(outcome, (_Miscount, _Unheld))
                    else str(outcome)
                )
                reason = draft_reason = _draft_refused(str(outcome))
                if isinstance(outcome, _Unheld):
                    repaired = _draft_refused(outcome.repair)
                if isinstance(outcome, _Spent):
                    break
            else:
                request = plan.request_of(reply, turn.offer.reported_by)
                refusal = self._refused(turn, request, (reply.counts or "").strip())
                if isinstance(refusal, _Miscount):
                    miscounted = refusal.found
                reason = None if refusal is None else str(refusal)
                unheld = self._value_unheld(turn, request) if reason is None else None
                if unheld is not None and not (
                    unheld.partly and (partly_told or attempt == REPAIRS)
                ):
                    partly_told |= unheld.partly
                    reason = unheld.found
                    told = str(unheld)
                    if (reply.counts or "").strip():
                        miscounted = unheld.found
                elif reason is None:
                    sent = statement(_capped(request), turn.catalog)
                    try:
                        planned = turn.project.plan(sent)
                    except Exception as error:
                        reason = str(error) or type(error).__name__
                    else:
                        yield _step(PLAN, "end", reply.explanation or None)
                        try:
                            yield from self._run(
                                question,
                                turn,
                                reply,
                                request,
                                sent,
                                planned,
                                None if unheld is None else unheld.found,
                            )
                        except _Unanalyzed as refused:
                            reason = str(refused)
                        else:
                            return
            if attempt < REPAIRS:
                logger.info("Semantic chat repair %d: %s", attempt + 1, reason)
                asked = plan.repair(
                    asked, reply, repaired or reason or "", citations=citing, told=told
                )
        found = (reply.explanation or "").strip() if reply is not None else ""
        if counting and found and refused_draft is not None and _gives_up(reply):
            yield _step(PLAN, "end", f"no metric counts it: {found}")
            yield self._refused_data(
                question,
                turn,
                reply,
                with_documents,
                response=(
                    "No metric of the semantic project counts this: "
                    f"{found.rstrip(' .')}."
                ),
                kind="refused",
            )
            return
        if counting and miscounted is not None:
            yield _step(PLAN, "end", f"no metric counts it: {miscounted}")
            yield self._refused_data(
                question,
                turn,
                reply,
                with_documents,
                response=(
                    f"No metric of the semantic project counts this: {miscounted}."
                ),
                kind="refused",
            )
            return
        unqueried = (
            "I could not write a query the semantic layer accepts for this question: "
            f"{reason}"
        )
        if uncited is not None and reason == uncited:
            yield _step(PLAN, "end", f"refused after {REPAIRS} repairs: {reason}")
            yield self._result(
                turn,
                reply,
                kind="refused",
                response=(
                    "The documents hold passages about this, but I could not write "
                    f"an answer whose citations check out: {reason}"
                ),
            )
            return
        if refused_draft is None:
            yield _step(PLAN, "end", f"refused after {REPAIRS} repairs: {reason}")
            response = unqueried
        else:
            yield _step(PLAN, "end", _draft_refused(refused_draft))
            why = refused_draft.rstrip(" .")
            if counting:
                # The listed metric counts more than the question asks for:
                # queried as advised, it would answer with that count.
                repeats = f" {drafts.ALREADY}: {drafts.QUERY_IT}"
                if why.endswith(repeats):
                    why = (
                        why.removesuffix(repeats).replace(
                            "the listed metric", "the draft repeats the listed metric"
                        )
                        + ", which does not answer the question by itself"
                    )
            response = f"No metric could be drafted for this question: {why}."
            if reason != draft_reason:
                response = f"{unqueried.rstrip(' .')}. {response}"
        yield self._refused_data(
            question, turn, reply, with_documents, response=response, kind="refused"
        )

    # -- a graph query --------------------------------------------------------

    def _steps_asked(self, question: Question) -> graph_queries.Asked | None:
        """The graph's process query for a question that asks for the steps
        of a process the graph holds, found by the graph's name lookup;
        ``None`` for another question, a process it does not hold, or a
        lookup past its time limit."""
        for text in dict.fromkeys([question.question.strip(), question.text]):
            found = _STEPS_OF.search(text)
            if found is None:
                continue
            try:
                process = self.graph.process_named(found.group("name"))
            except graph_queries.TimedOut:
                logger.info("The lookup of a process named in the question timed out")
                return None
            if process is not None:
                values: dict[str, Any] = dict.fromkeys(plan.GraphAsked.model_fields)
                values.update(query=graph_queries.PROCESS, name=process.name)
                checked = graph_queries.check(plan.GraphAsked(**values))
                return checked if isinstance(checked, graph_queries.Asked) else None
        return None

    def _cited(
        self, reply: plan.DocumentPlan, offered: Offered
    ) -> list[dict[str, Any]]:
        """The passages ``reply`` cites, when its citations check out and
        it states something; otherwise none."""
        if citations.check(reply.statements, offered, data=False) is not None:
            return []
        if citations.states_nothing(reply.statements):
            return []
        return citations.compose(reply.statements, offered).passages

    def _graph(
        self,
        turn: _Turn,
        reply: plan.SemanticPlan,
        asked: graph_queries.Asked,
        passages: Sequence[Mapping[str, Any]] = (),
    ) -> Iterator[dict[str, Any]]:
        """The answer of a graph query: the sentence the app composes, and
        its rows, which the router keeps as the answer's table with no
        model call (``as_table``), or as the chart ``reply`` asks for
        (``charts``) when they hold a number to draw; otherwise the sentence
        says there is nothing to chart. A name that fits nothing ends the
        answer with no query and no rows. ``passages`` are the documents'
        passages that describe what the graph answered, kept as its
        sources."""
        yield _step(GRAPH, "start")
        try:
            found = self.graph.answer(asked)
        except graph_queries.TimedOut as error:
            raise _Stop(
                "The graph query ran past "
                f"{graph_queries.TIMEOUT_SECONDS:g} s and was stopped: {error}"
            ) from error
        yield _step(
            GRAPH,
            "end",
            f"{plural(len(found.rows), 'row')} from the graph"
            if found.ran
            else "a name fits nothing in the graph, so no query ran",
        )
        text, charts = found.text, None
        asked_chart = reply.chart
        if found.rows and asked_chart and asked_chart.type.strip().lower() != "table":
            shown = plan.Earlier(
                number=0,
                question=turn.offer.asked or turn.offer.question,
                answer=found.text,
                kind=plan.GRAPH,
                columns=tuple(found.columns),
                rows=tuple(found.rows),
                graph=found.record(),
            )
            spec = (
                earlier.chart(
                    shown,
                    asked_chart.model_copy(
                        update={"type": asked_chart.type.strip().lower()}
                    ),
                )
                if earlier.charted(shown)
                else None
            )
            if isinstance(spec, dict):
                charts = [spec]
            elif spec is None:
                text = f"{text} {earlier.NOTHING_TO_CHART}"
            else:
                text = f"{text} It is shown as a table: {spec}."
        result = self._result(turn, reply, kind=plan.GRAPH, response=text)
        answer = result["answer"]
        record = answer["semantic_query"]
        record["graph"] = found.record()
        record["refers_to"] = self._reference(turn, reply)
        if found.ran:
            record["rows"] = len(found.rows)
            record["cut"] = found.cut
        if found.rows:
            answer["sql_columns"] = found.columns
            answer["sql_response_from_db"] = [json.dumps(found.rows, default=str)]
            answer["as_table"] = True
            if charts:
                answer["charts"] = charts
        if passages:
            answer["passages"] = [dict(p, number=None) for p in passages]
        yield result

    # -- a reply about an earlier turn ---------------------------------------

    def _unreferred(self, turn: _Turn, reply: plan.SemanticPlan) -> str | None:
        """What a reply about an earlier turn is told when it names none of
        the conversation's turns, or asks to draw again one that showed no
        rows; ``None`` when it names one it may be about."""
        count = len(turn.conversation or ())
        number = reply.refers_to
        if number is None or not 1 <= number <= count:
            return (
                f"refers_to is {number}, and the conversation's turns are 1 to "
                f"{count}. Answer again with the turn the question is about."
            )
        before = (turn.conversation or [])[number - 1]
        if reply.kind == plan.REDRAW and not before.rows:
            return (
                f"Turn {number} showed no rows to draw again. Answer again: a query "
                "for what is asked, or another kind."
            )
        return None

    def _reference(
        self, turn: _Turn, reply: plan.SemanticPlan
    ) -> dict[str, Any] | None:
        """What an answer records of the earlier turn ``reply`` builds on."""
        number = reply.refers_to
        if not turn.conversation or number is None:
            return None
        if not 1 <= number <= len(turn.conversation):
            return None
        return turn.conversation[number - 1].reference()

    def _about_earlier(
        self,
        turn: _Turn,
        reply: plan.SemanticPlan,
        before: plan.Earlier,
        kind: str,
        response: str,
    ) -> dict[str, Any]:
        """The result of a reply about ``before``: its query is ``before``'s,
        and nothing ran."""
        result = self._result(turn, reply, kind=kind, response=response)
        record = result["answer"]["semantic_query"]
        if before.request is not None:
            record["request"] = before.request.record()
            record["labels"] = turn.catalog.labels(before.request)
        if before.graph is not None:
            record["graph"] = dict(before.graph)
        record["refers_to"] = before.reference()
        record["cut"] = before.cut
        return result

    def _redraw(
        self, turn: _Turn, reply: plan.SemanticPlan, before: plan.Earlier
    ) -> dict[str, Any] | str:
        """The result that shows ``before``'s rows as ``reply`` asks, with no
        query: its chart, or the rows as a table, which the router keeps as
        the answer's chart message (``redrawn``). Otherwise why not, worded
        to end a sentence."""
        asked = reply.chart or plan.ChartAsked(type="bar", x=None, y=None, hue=None)
        shown = asked.type.strip().lower()
        if shown not in plan.REDRAW_TYPES:
            return f"{asked.type} is none of {', '.join(plan.REDRAW_TYPES)}"
        charts = None
        text = None
        if shown != "table" and not earlier.charted(before):
            shown, text = "table", earlier.nothing_to_chart(before)
        if shown != "table":
            spec = earlier.chart(before, asked.model_copy(update={"type": shown}))
            if isinstance(spec, str):
                return spec
            charts = [spec]
            shown = str(spec.get("type") or "kpi")
        result = self._about_earlier(
            turn, reply, before, plan.REDRAW, text or earlier.drawn(before, shown)
        )
        answer = result["answer"]
        answer["semantic_query"]["rows"] = len(before.rows)
        answer["sql_columns"] = list(before.columns)
        answer["sql_response_from_db"] = [
            json.dumps([dict(row) for row in before.rows], default=str)
        ]
        answer["redrawn"] = {"charts": charts}
        return result

    def _about(
        self,
        question: Question,
        turn: _Turn,
        reply: plan.SemanticPlan,
        before: plan.Earlier,
    ) -> Iterator[dict[str, Any]]:
        """The answer to a question about ``before``'s result, from its rows
        and the served definitions of what it names, written by the model
        that words answers. Every figure it states is checked against them
        alone (:func:`~.earlier.unstated`), never against the question, an
        earlier answer or the query; one that is not there is repaired at
        most :data:`REPAIRS` times, and then the answer is refused."""
        yield _step(EXPLAIN, "start")
        if self.write is None:
            yield _step(EXPLAIN, "end", "no model words answers here")
            yield self._about_earlier(
                turn,
                reply,
                before,
                "refused",
                "I cannot answer this from the result shown: no model words answers here.",
            )
            return
        defined = earlier.definitions(before.request, before.columns, turn.catalog)
        prompt = earlier.explanation_prompt(
            question.question,
            question.text,
            before,
            defined,
            turn.conversation or [],
        )
        asked = prompt
        reason = "the model gave no answer"
        for attempt in range(REPAIRS + 1):
            try:
                text = self.write(asked).strip()
            except Exception as error:
                logger.warning("Could not answer from the result shown", exc_info=True)
                reason = f"the model failed: {error}"
                break
            if not text:
                continue
            missing = earlier.unstated(text, before.rows, defined)
            if not missing:
                yield _step(
                    EXPLAIN, "end", f"from the {plural(len(before.rows), 'row')} shown"
                )
                yield self._about_earlier(turn, reply, before, plan.ABOUT_RESULT, text)
                return
            reason = (
                f"it states {', '.join(missing)}, which neither the rows nor the "
                "definitions hold"
            )
            if attempt < REPAIRS:
                logger.info(
                    "Answer from the result shown, repair %d: it states %s that "
                    "neither the rows nor the definitions hold",
                    attempt + 1,
                    plural(len(missing), "figure"),
                )
                asked = (
                    f"{prompt}\n\nYour answer was:\n{text}\n\nIt states figures that "
                    f"neither the rows nor the definitions hold: {', '.join(missing)}. "
                    "Answer again, stating only figures they hold."
                )
        yield _step(EXPLAIN, "end", f"refused: {reason}")
        yield self._about_earlier(
            turn,
            reply,
            before,
            "refused",
            f"I could not answer this from the result shown: {reason}.",
        )

    def _refused(
        self, turn: _Turn, request: QueryRequest, counted: str | None
    ) -> str | _Miscount | None:
        refused = plan.refused_names(request, turn.catalog)
        if refused is not None or not counted:
            return refused
        asked = set(request.metric_names())
        counters = {
            name: table
            for (table, aggregation, _), name in computed_metrics(turn.catalog).items()
            if name in asked and aggregation in _COUNTING
        }
        return self._miscounted(
            counted, counters, bool(request.filters or request.where)
        )

    def _tables_of(self, turn: _Turn, reply: plan.SemanticPlan) -> list[str]:
        """The served tables of the metrics ``reply`` names, and its own."""
        listed = {metric.name for metric in turn.catalog.metrics()}
        tables = [name.rpartition(".")[0] for name in reply.metrics if name in listed]
        if reply.table and turn.catalog.table(reply.table) is not None:
            tables.append(reply.table)
        return list(dict.fromkeys(tables))

    def _group_by_sets(self, turn: _Turn, reply: plan.SemanticPlan) -> str | None:
        """What a ``no_dimension`` reply is told before it may stand: the
        full group-by set the served build offers each table of the metrics
        it names, or of the metrics shown when it names none, and to answer
        with one of them if one answers. ``None`` when there is no such
        table."""
        named = self._tables_of(turn, reply)
        tables = named or list(dict.fromkeys(m.table for m in turn.offer.metrics))
        if not tables:
            return None
        whose = f"the table of each metric {'you named' if named else 'shown'}"
        wanted = {*turn.offer.dimensions, *(a.field for a in turn.offer.anchors)}
        return (
            "Before answering no_dimension, read the full group-by set the "
            f"semantic layer serves for {whose}:\n"
            + "\n".join(
                plan.table_line(
                    table,
                    turn.catalog.group_bys(table),
                    turn.offer.reported_by.get(table),
                    plan.SETS_CHARS // len(tables),
                    wanted,
                )
                for table in tables
            )
            + "\nIf one of these group-bys answers the question, through any "
            "relationship path (a name, code or label of what is asked for), "
            "answer the metric_query with it. Answer no_dimension again only if "
            "none does."
        )

    def _value_unheld(self, turn: _Turn, request: QueryRequest) -> _Miscount | None:
        """The first filter of ``request`` on texts of which no row the asker
        may read has one or more, which would answer 0, or without those, as
        if the data said so; ``None`` when there is none, or when that cannot
        be told. A value the search found in the data is not looked up
        again."""
        stored = {(a.field, a.value) for a in turn.offer.anchors}
        texts = {
            g.name: g.field
            for g in turn.catalog.group_bys(request.table)
            if base_type(g.datatype) in _TEXT
        }
        for name, op, value in request.filters:
            values = value if op == "IN" and isinstance(value, list) else [value]
            if (
                name not in texts
                or op not in ("=", "IN")
                or not values
                or not all(isinstance(v, str) for v in values)
            ):
                continue
            unknown = [
                v for v in dict.fromkeys(values) if (texts[name], v) not in stored
            ]
            if not unknown:
                continue
            try:
                looked_up = QueryRequest(
                    table=request.table,
                    group_by=(name,),
                    filters=(
                        (name, "IN", unknown)
                        if len(unknown) > 1
                        else (name, "=", unknown[0]),
                    ),
                    limit=len(unknown),
                )
                held = self.held(turn.project, statement(looked_up, turn.catalog))
            except Exception:
                logger.warning("Cannot look up a value of %s", name, exc_info=True)
                continue
            missing = [v for v in unknown if v not in held]
            if not missing:
                continue
            found = f"no row has {' or '.join(map(repr, missing))} as its {name}"
            if len(missing) < len(set(values)):
                return _Miscount(
                    found,
                    "keep such a value only when the question itself names it so. "
                    "Answer again, with the value the ontology shown gives in place "
                    "of one you assumed",
                    partly=True,
                )
            return _Miscount(
                found,
                "never filter on a value you assume. Answer again with a value "
                "the question or the ontology shown gives, or, when none "
                "selects what the question asks for, no_metric_fits without a "
                "draft",
            )
        return None

    def _dimension_offered(self, turn: _Turn, reply: plan.SemanticPlan) -> str | None:
        """Why a ``no_dimension`` reply cannot stand, worded to end a
        sentence: the table of a metric it names can be grouped by every
        group-by its ``missing`` names, under that name or as the same field
        through another relationship path (:func:`~.plan.same_as`). ``None``
        when one of them is missing indeed, or ``missing`` names no
        group-by."""
        named = list(dict.fromkeys(plan.GROUP_BY_NAME.findall(reply.missing or "")))
        if not named:
            return None
        for table in self._tables_of(turn, reply):
            group_bys = turn.catalog.group_bys(table)
            names = {g.name for g in group_bys}
            found = [
                name if name in names else plan.same_as(name, group_bys)
                for name in named
            ]
            if None not in found:
                offered = ", ".join(dict.fromkeys(str(name) for name in found))
                return (
                    f"a query of {table} can be grouped and filtered by {offered}, "
                    f"which is what is said to be missing: query {table} with it"
                )
        return None

    def _miscounted(
        self, counted: str, counters: Mapping[str, str], filtered: bool
    ) -> _Miscount | None:
        """Why a count metric of ``counters`` (its name, with its dataset)
        counts something else than ``counted``, what the plan says the
        question counts; ``None`` when each counts it, or when that cannot be
        told.

        A metric counts the rows of its dataset: the Terms its table
        represents. It counts ``counted`` when that names one of them (by
        name or synonym, singular aside); a Term that is a kind of one of
        them (``IS_A``) only with a filter; and otherwise when the last word
        of ``counted`` is the last word of one of their names or synonyms,
        as orders of Sales Order. A dataset whose table represents no Term
        cannot be told."""
        from auto_ontology.dal.metrics import name_forms

        if not counters:
            return None
        found = self.counting(counted, sorted(set(counters.values())))
        named = {term["id"] for term in found["terms"]}

        def head(name: str) -> set[str]:
            words = str(name).split()
            return name_forms(words[-1]) if words else set()

        for metric, model in counters.items():
            represented = found["models"].get(model) or []
            ids = {term["id"] for term in represented}
            if not represented or named & ids:
                continue
            what = " and ".join(sorted({str(term["name"]) for term in represented}))
            if named and found["broader"] & ids:
                if filtered:
                    continue
                return _Miscount(
                    f"{metric} counts every {what}, and {counted} is a kind of {what}",
                    f"filter it to {counted}, or answer no_metric_fits",
                )
            heads = {
                form
                for term in represented
                for name in [term["name"], *term["synonyms"]]
                for form in head(name)
            }
            if head(counted) & heads:
                continue
            return _Miscount(
                f"{metric} counts {what} (dataset {model}), not {counted}",
                f"a count of {counted} is a metric over a dataset whose rows are "
                f"{counted}; when no listed metric is one, answer no_metric_fits, "
                "with a draft only over such a dataset",
            )
        return None

    # -- a query ------------------------------------------------------------

    def _run(
        self,
        question: Question,
        turn: _Turn,
        reply: plan.SemanticPlan,
        request: QueryRequest,
        sent: str,
        planned: str,
        unheld: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """The steps and the answer of ``request``, which says ``unheld``, the
        values it filters on that no row has."""
        record = self.record(
            turn.project, turn.catalog, reply.kind, request, sent, planned
        )
        record["explanation"] = reply.explanation or None
        record["refers_to"] = self._reference(turn, reply)
        offered = turn.offer.documents
        used: list[OfferedItem] = []
        if offered and isinstance(reply, plan.DocumentPlan):
            used = [
                item
                for label in dict.fromkeys(reply.used)
                if (item := offered.item(label)) is not None
            ]
            record["with_documents"] = reply.with_documents
            record["document_items"] = [_item_record(item) for item in used]
        yield {"type": "sql", "node": QUERY, "sql": planned, "semantic_query": record}
        yield _step(QUERY, "start")
        try:
            execution = turn.project.execute(sent, request.columns())
        except Exception as error:
            if fails_analysis(error):
                why = getattr(error, "usr_msg", None) or str(error)
                yield _step(QUERY, "end", f"Trino refused the query: {why}")
                yield _step(PLAN, "start")
                raise _Unanalyzed(f"Trino refused the query: {why}") from error
            raise _Stop(
                f"The semantic layer could not run the query: {error}"
            ) from error
        merged = None
        if offered and isinstance(reply, plan.DocumentPlan) and reply.with_documents:
            merged = self._merged(
                question.text,
                offered,
                f"Query: {sent}\n{_rows_told(execution.rows, _run_of(execution))}",
            )
        if isinstance(merged, list) and offered:
            composed = citations.compose(merged, offered, used)
            answer = self.answer_of(None, request, execution, record)
            answer["response"] = composed.response
            answer["passages"] = composed.passages
        else:
            if isinstance(merged, str):
                record["documents_left_out"] = merged
            answer = self.answer_of(question.text, request, execution, record)
            if used and offered:
                answer["passages"] = citations.compose([], offered, used).passages
        if unheld:
            answer["response"] += f"\n\n{unheld[0].upper()}{unheld[1:]}."
        yield _step(
            QUERY,
            "end",
            f"{plural(len(execution.rows), 'row')} from build {execution.build_id}"
            + (", cut at the semantic layer's row cap" if execution.truncated else ""),
        )
        yield {"type": "result", "answer": answer}

    def _refused_data(
        self,
        question: Question,
        turn: _Turn,
        reply: plan.SemanticPlan,
        with_documents: bool,
        *,
        response: str,
        kind: str | None = None,
    ) -> dict[str, Any]:
        """The result of a question whose data half is refused with
        ``response``. When a reply asked for the documents beside the data,
        it is one answer: what the documents state, cited, and which part
        the data could not answer and why, with ``response`` kept in the
        record as ``refusal``; ``response`` alone when the documents' part
        does not check out, which ``documents_left_out`` says."""
        result = self._result(turn, reply, response=response, kind=kind)
        offered = turn.offer.documents
        if not (with_documents and offered):
            return result
        answer = result["answer"]
        record = answer["semantic_query"]
        record["with_documents"] = True
        merged = self._merged(
            question.text,
            offered,
            f"What the data could not answer, and why: {response}",
            refused=True,
        )
        if isinstance(merged, list):
            composed = citations.compose(merged, offered)
            answer["response"] = composed.response
            answer["passages"] = composed.passages
            record["refusal"] = response
        elif isinstance(merged, str):
            record["documents_left_out"] = merged
        return result

    def _merged(
        self,
        question: str,
        offered: Offered,
        data: str,
        *,
        refused: bool = False,
    ) -> list[citations.CitedStatement] | str | None:
        """The statements of one answer from ``data``, the query's result or,
        when ``refused``, why the data could not answer, and the documents,
        their citations checked and repaired at most :data:`REPAIRS` times;
        otherwise why they were refused, or ``None`` without a writer."""
        if self.cite is None:
            return None
        asked: list[BaseMessage] = [
            SystemMessage(content=_REFUSED if refused else _MERGED),
            HumanMessage(
                content=f"Question: {question}\n{data}\n\n" + prompt_part(offered)
            ),
        ]
        reason = "the model gave no answer"
        for attempt in range(REPAIRS + 1):
            try:
                answer = self.cite(asked, citations.CitedAnswer)
            except Exception as error:
                logger.warning(
                    "Could not write the answer with the documents", exc_info=True
                )
                return f"the model failed: {error}"
            if answer is None:
                return reason
            reason = (
                citations.check(answer.statements, offered, data=True, refused=refused)
                or ""
            )
            if not reason:
                return list(answer.statements)
            if attempt < REPAIRS:
                logger.info("Merged answer repair %d: %s", attempt + 1, reason)
                asked = [
                    *asked,
                    AIMessage(content=answer.model_dump_json()),
                    HumanMessage(
                        content=(
                            f"The answer's citations do not check out: {reason}\n"
                            "Answer again citing only the passages and statements shown."
                        )
                    ),
                ]
        return reason

    def record(
        self,
        project: Project,
        catalog: Catalog,
        kind: str,
        request: QueryRequest | None,
        sent: str | None,
        planned: str | None,
    ) -> dict[str, Any]:
        """The ``semantic_query`` of an answer: the request, the MetricFlow
        SQL ``sent`` for it and the SQL it ``planned`` to, the project, the
        build of ``catalog`` and what it calls the answer's columns, and once
        it ran what the gateway said about the run."""
        return {
            "kind": kind,
            "project": project.name,
            "build": catalog.build_id,
            "saved_query": None,
            "request": request.record() if request is not None else None,
            "labels": catalog.labels(request) if request is not None else None,
            "statement": sent,
            "sql": planned,
            "truncated": None,
            "cache": None,
            "stale": None,
            "rows": None,
            "cut": None,
            "missing": None,
            "explanation": None,
            "draft": None,
            "refers_to": None,
        }

    def answer_of(
        self,
        question: str | None,
        request: QueryRequest,
        execution: Execution,
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """The answer to ``question`` from ``execution``, its record filled
        with what the gateway said; without a question its text is plain."""
        rows = execution.rows[:MAX_ROWS]
        record = {
            **record,
            "build": execution.build_id
            if execution.build_id is not None
            else record["build"],
            "sql": execution.sql or record["sql"],
            "cache": execution.cache,
            "stale": execution.stale,
            **_run_of(execution),
        }
        return {
            "response": (
                self._words(question, request, rows, record)
                if question
                else _plain(rows, record)
            ),
            "sql_code": record["sql"] or "",
            "sql_columns": execution.columns or list(request.columns()),
            "sql_response_from_db": [json.dumps(rows, default=str)],
            "semantic_query": record,
        }

    def _words(
        self,
        question: str,
        request: QueryRequest,
        rows: list[dict[str, Any]],
        record: Mapping[str, Any],
    ) -> str:
        plain = _plain(rows, record)
        if self.write is None:
            return plain
        prompt = (
            "Answer the question in at most three sentences from the result of a "
            "query of the semantic layer, in the question's own words: say what a "
            "value counts or measures, never a column or metric name such as "
            "total_amount. Name the values the result holds and nothing it "
            "does not hold, with no unit or currency that neither the question "
            "nor the result names.\n\n"
            f"Question: {question}\n"
            f"Query: {json.dumps(request.record(), default=str)}\n"
            f"{_rows_told(rows, record)}"
        )
        try:
            return self.write(prompt).strip() or plain
        except Exception:
            logger.warning("Could not word the answer", exc_info=True)
            return plain

    def _result(
        self,
        turn: _Turn,
        reply: plan.SemanticPlan,
        *,
        response: str,
        kind: str | None = None,
    ) -> dict[str, Any]:
        record = self.record(
            turn.project, turn.catalog, kind or reply.kind, None, None, None
        )
        record["missing"] = reply.missing if reply.kind == plan.NO_DIMENSION else None
        record["explanation"] = reply.explanation or None
        return {
            "type": "result",
            "answer": {
                "response": response,
                "sql_code": "",
                "sql_columns": [],
                "sql_response_from_db": None,
                "semantic_query": record,
            },
        }

    # -- a drafted metric ----------------------------------------------------

    def _draft(
        self,
        question: Question,
        turn: _Turn,
        reply: plan.SemanticPlan,
        draft: plan.DraftMetric,
    ) -> dict[str, Any] | str | _Miscount | _Unheld:
        """The result event that offers ``draft``, the draft of ``reply``, or
        why it is refused, worded to end a sentence."""
        if question.asker is None:
            return "a metric is drafted only for a signed-in member"
        draft = draft.model_copy(update={"expr": fractional(draft.expr)})
        request = plan.request_of(reply, turn.offer.reported_by)
        if request.table is None:
            request = replace(request, table=draft.dataset)
        if request.table != draft.dataset:
            return (
                f"it is a metric of {draft.dataset}, but its question's query reads "
                f"{request.table}: draft it over {request.table}, or query "
                f"{draft.dataset}"
            )
        if draft.name not in request.metrics:
            request = replace(request, metrics=(*request.metrics, draft.name))
        waiting = self.drafted()
        if drafts.name_of(draft) in waiting:
            # Another asker's draft waits under this name; this one is offered
            # under the next free one, and its query follows.
            dataset = turn.catalog.table(draft.dataset)
            taken = {found.name for found in dataset.fields} if dataset else set()
            taken |= {
                name.partition(".")[2]
                for name in waiting
                if name.startswith(f"{draft.dataset}.")
            }
            renamed = semantic_name(draft.name, taken)
            request = replace(
                request,
                metrics=tuple(
                    renamed if m == draft.name else m for m in request.metrics
                ),
                order_by=tuple(
                    o.replace(draft.name, renamed) if o.lstrip("-") == draft.name else o
                    for o in request.order_by
                ),
            )
            draft = draft.model_copy(update={"name": renamed})
        name = drafts.name_of(draft)
        # Corrected first: two literals that differ only in case can name the
        # same value, which the checks below compare.
        draft, missing = drafts.corrected(draft, self._known_values(turn, draft))
        computed = computed_metrics(turn.catalog)
        counted = (reply.counts or "").strip()
        all_rows = without_filter(draft.expr)
        aggregation = aggregate_of(all_rows or draft.expr)
        refused = None
        # Before drafts.refusal: a count draft equal to a listed metric is
        # refused there with "query the listed metric instead", which is wrong
        # when that metric counts something else than the question does.
        if counted and aggregation is not None and aggregation[0] in _COUNTING:
            refused = self._miscounted(
                counted,
                {name: draft.dataset},
                bool(request.filters or request.where or all_rows),
            )
        if refused is None:
            refused = drafts.refusal(
                draft,
                tables=turn.retrieved.tables,
                catalog=turn.catalog,
                computed=computed,
                reported_by=turn.offer.reported_by,
            )
        if refused is not None:
            return refused
        if missing and not turn.values_told:
            turn.values_told = True
            return _Unheld(
                "; ".join(str(value) for value in missing),
                "; ".join(value.told() for value in missing),
            )
        from auto_ontology.store.errors import LeaseHeldError

        text = drafts.render(draft)
        try:
            with self.draft_turn():
                checked = drafts.validate(turn.project, name, text, self.clock)
        except LeaseHeldError:
            return "another drafted metric is being checked or added; ask again in a moment"
        except GraphContextError:
            raise
        except Exception as error:
            logger.warning("The draft could not be validated", exc_info=True)
            return f"the semantic layer could not check it: {error}"
        refused = drafts.layer_refusal(checked, name)
        if refused is not None:
            return f"the semantic layer refuses it: {refused}"
        refused = self._tried(turn, request, draft)
        if refused is not None:
            turn.drafts_failed += 1
            spent = turn.drafts_failed > DRAFT_RETRIES
            why = f"its query does not run: {refused}"
            return _Spent(why) if spent else why
        stored = self.store_draft(
            asker=question.asker,
            conversation_id=question.conversation_id,
            name=name,
            definition=text,
            definition_hash=drafts.digest(text),
            words=drafts.words(draft, missing),
            question=question.text,
            query=request.record(),
        )
        record = self.record(turn.project, turn.catalog, "draft", request, None, None)
        record["explanation"] = reply.explanation or None
        # The stored turn keeps the draft with its query, so a conversation
        # read back later can show it and ask where its confirmation stands.
        record["draft"] = draft_view(stored)
        return {
            "type": "result",
            "answer": {
                "response": (
                    "No metric of the semantic project measures this. I drafted one: "
                    f"{stored['words']} Confirm it to add it to the semantic layer, "
                    "and the question is answered with it."
                ),
                "sql_code": "",
                "sql_columns": [],
                "sql_response_from_db": None,
                "semantic_query": record,
                "draft": record["draft"],
                "state": PENDING,
            },
        }

    def _known_values(
        self, turn: _Turn, draft: plan.DraftMetric
    ) -> dict[str, list[str]]:
        """Every value of each text column ``draft`` compares with a string,
        as the asker reads them: of those with at most
        :data:`~.drafts.KNOWN_VALUES`, and only of a column of the retrieved
        tables that is not tagged PII, since the values go to the model. The
        tags are the graph's, which knows the columns of the build it
        mirrors, so values the asker is served from another build are left
        out."""
        from auto_ontology.dal.metrics import semantic_mirror_state
        from auto_ontology.dal.pii import pii_tagged_column_ids

        dataset = turn.catalog.table(draft.dataset)
        shown = next(
            (
                table.get("columns") or ()
                for table in turn.retrieved.tables
                if table.get("semantic_model") == draft.dataset
            ),
            (),
        )
        ids = {str(c["name"]): str(c["id"]) for c in shown if c.get("id")}
        personal = pii_tagged_column_ids(list(ids.values()))
        mirrored = semantic_mirror_state()["build_id"]
        found: dict[str, list[str]] = {}
        for column in drafts.compared_columns(draft.expr):
            declared = dataset.field(column) if dataset is not None else None
            if declared is None or base_type(declared.datatype) not in _TEXT:
                continue
            if column not in ids or ids[column] in personal:
                continue
            request = QueryRequest(
                table=draft.dataset,
                group_by=(column,),
                limit=drafts.KNOWN_VALUES + 1,
            )
            try:
                execution = turn.project.execute(
                    statement(request, turn.catalog), request.columns()
                )
            except Exception:
                logger.warning("The values of %s could not be read", column)
                continue
            if execution.build_id is None or execution.build_id != mirrored:
                continue
            if execution.truncated or len(execution.rows) > drafts.KNOWN_VALUES:
                continue
            values = [value for row in execution.rows for value in row.values()]
            found[column] = [str(value) for value in values if value is not None]
        return found

    def _tried(
        self, turn: _Turn, request: QueryRequest, draft: plan.DraftMetric
    ) -> str | None:
        """Why the question's query does not run as the asker with the
        expression of ``draft`` written into it, or ``None``: the semantic
        layer accepts a definition Trino then fails, such as a function it
        does not have. An expression with a window inside an aggregate is
        tried as the rows the aggregate reads, each such argument listed over
        its dataset, and the question's query with a count in its place: the
        aggregate over those rows, and what the expression does with it, run
        first once a build serves the metric, where the confirmation takes
        the metric out again when Trino fails a query of it alone
        (:meth:`~.drafts.Confirmer.confirm`)."""
        windowed = drafts.windowed_arguments(draft.expr)
        try:
            for argument in windowed:
                refused = turn.project.refuses(
                    f"SELECT {argument} AS probe FROM {draft.dataset} LIMIT 1"
                )
                if refused is not None:
                    return refused.why
            expr = "COUNT(*)" if windowed else draft.expr
            sent = statement(
                replace(request, limit=1), turn.catalog, {draft.name: expr}
            )
            refused = turn.project.refuses(sent)
        except (Unrendered, ProbeFailed) as failed:
            return str(failed)
        return refused.why if refused is not None else None

    # -- a confirmed draft's question ----------------------------------------

    def run_record(
        self, project: Project, catalog: Catalog, request_record: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The answer to a stored request written for ``catalog``, the one
        the member ``project`` is bound to is given, and run as them: what a
        confirmed draft answers with. Raises :class:`QueryRefused` for a
        request ``catalog`` has no statement of, and what the client
        raises."""
        request = QueryRequest.from_record(request_record)
        try:
            sent = statement(_capped(request), catalog)
        except Unrendered as refused:
            raise QueryRefused(str(refused)) from refused
        planned = project.plan(sent)
        record = self.record(
            project, catalog, plan.METRIC_QUERY, request, sent, planned
        )
        execution = project.execute(sent, request.columns())
        return self.answer_of(None, request, execution, record)

    # -- a saved answer's query ------------------------------------------------

    def rerun(
        self,
        request_record: Mapping[str, Any],
        kind: str = plan.METRIC_QUERY,
        question: str | None = None,
        *,
        token: str | None,
    ) -> dict[str, Any]:
        """The answer to a stored request, ``kind`` a metric query or a
        listing, on the build the system's semantic project serves now, with
        no plan: what refreshes a saved answer. It runs as the member
        ``token`` names: the request is checked as a question's query is,
        against the catalog the gateway gives them,
        then written as MetricFlow SQL, compiled and run. The answer's text
        is plain, and no model is asked; with a ``question`` the fast model
        words it.

        Raises :class:`QueryRefused` when the request or its statement is
        refused, and :class:`QueryFailed` without a token, with no served
        build to ask, or when the semantic layer fails.
        """
        project, catalog = self.served(token)
        request = QueryRequest.from_record(request_record)
        refused = plan.refused_names(request, catalog)
        if refused is not None:
            raise QueryRefused(refused)
        sent = statement(_capped(request), catalog)
        try:
            planned = project.plan(sent)
        except Exception as error:
            raise QueryRefused(str(error) or type(error).__name__) from error
        record = self.record(project, catalog, kind, request, sent, planned)
        try:
            execution = project.execute(sent, request.columns())
        except Exception as error:
            raise QueryFailed(
                f"the semantic layer could not run the query: {error}"
            ) from error
        return self.answer_of(question, request, execution, record)

    def starting(
        self,
        question: str,
        query: Mapping[str, Any],
        *,
        token: str | None,
    ) -> Iterator[dict[str, Any]]:
        """The events of a starting question (:mod:`.starting`) asked as it
        is written: ``query``, the semantic-layer query the ontology
        suggested it with, is run with no plan as the asker, whom ``token``
        names, and its answer is a query's answer, kept and built
        on as any other.

        Raises :class:`QueryRefused` or :class:`QueryFailed`, after the
        step's end, when the served build no longer runs the query: the
        question is then planned as it is asked.
        """
        from auto_ontology.retrieval.semantic_chat import starting

        yield _step(QUERY, "start")
        try:
            answer = self.rerun(
                starting.request_of(query),
                starting.kind_of(query),
                question,
                token=token,
            )
        except (QueryRefused, QueryFailed) as error:
            yield _step(QUERY, "end", f"The saved query did not run: {error}")
            raise
        record = {**answer["semantic_query"], "saved_query": query.get("name")}
        answer = {**answer, "semantic_query": record}
        yield {
            "type": "sql",
            "node": QUERY,
            "sql": answer["sql_code"],
            "semantic_query": record,
        }
        yield _step(
            QUERY,
            "end",
            f"{plural(record['rows'] or 0, 'row')} from the saved query "
            f"{query.get('name')}, with no plan"
            + (", cut at the semantic layer's row cap" if record["truncated"] else ""),
        )
        yield {"type": "result", "answer": answer}


_DOCUMENT_STATEMENT = """\
- A statement from the documents (source "document") says what the \
passages state about the question: a definition, a rule, a step of a \
process. Give the numbers of the passages that state it in passages and \
the labels of the statements from documents it rests on in items, never \
in its text, and in sentences the numbers of the sentences of those \
passages it rests on, as 3.2 for the second sentence of passage [3], \
whatever their language: the answer quotes them from the passage.
- stated is true for a statement the passages state. A statement that says \
the documents do not state something has stated false and cites no passage \
or statement."""

_MERGED = f"""\
You answer a question in its own language from the result of a query of \
the semantic layer and passages of the organization's documents, in at \
most five statements of one or two sentences each.
- A statement from the data (source "data") says what the result holds: \
name the values it holds and nothing it does not, in the question's own \
words, never a column or metric name, with no unit or currency that \
neither the question nor the result names. It cites nothing.
{_DOCUMENT_STATEMENT}
- Say what the result is first, then what the documents add. Leave out a \
passage that adds nothing to the question."""

_REFUSED = f"""\
You answer a question in its own language from passages of the \
organization's documents, in at most five statements of one or two \
sentences each. The question also asks for data, which the semantic layer \
could not answer, for the reason given.
{_DOCUMENT_STATEMENT}
- Last, one statement from the data (source "data") that says which part \
of the question the data could not answer and gives the reason given, in \
the question's own language. It cites nothing.
- Leave out a passage that adds nothing to the question."""


def _item_record(item: OfferedItem) -> dict[str, Any]:
    """What an answer's record keeps of a statement of a document."""
    return {"kind": item.kind, "id": item.id, "name": item.name, "state": item.state}


@dataclass(frozen=True)
class _Miscount:
    """A query that would count something else than the question does, or
    nothing at all: ``found`` is what the asker is told of it, and with
    ``repair``, what to do about it, what the model is told. ``partly`` is of
    a filter some of whose values have rows."""

    found: str
    repair: str
    partly: bool = False

    def __str__(self) -> str:
        return f"{self.found}: {self.repair}"


@dataclass(frozen=True)
class _Unheld:
    """Values a draft compares a column with that no row has: ``found`` says
    which, what the asker is told; ``repair`` adds the values the column
    has, read as the asker, which only the model is told."""

    found: str
    repair: str

    def __str__(self) -> str:
        return self.found


class _Spent(str):
    """Why a draft is refused when the model has no further try at one."""


def _gives_up(reply: plan.SemanticPlan) -> bool:
    """Whether ``reply`` answers with neither a query nor a draft."""
    return reply.kind in (plan.INFORMATION, plan.NO_DIMENSION) or (
        reply.kind == plan.NO_METRIC and reply.draft is None
    )


def _draft_refused(why: str) -> str:
    """The repair's reason for a draft refused because ``why``."""
    return f"the drafted metric is refused: {why}"


def draft_view(row: Mapping[str, Any]) -> dict[str, Any]:
    """What the asker is shown of a stored draft."""
    return {
        "id": row["id"],
        "name": row["name"],
        "label": _label(row["definition"]) or row["name"],
        "hash": row["definition_hash"],
        "words": row["words"],
        "definition": row["definition"],
        "state": row["state"],
        "message": row.get("message"),
        "build_id": row.get("build_id"),
    }


def _label(definition: str) -> str | None:
    try:
        found = yaml.safe_load(definition) or {}
    except yaml.YAMLError:
        return None
    knowledge = found.get("knowledge") if isinstance(found, dict) else None
    datasets = knowledge.get("datasets") if isinstance(knowledge, dict) else None
    dataset = datasets[0] if isinstance(datasets, list) and datasets else {}
    calculations = dataset.get("calculations") if isinstance(dataset, dict) else None
    first = calculations[0] if isinstance(calculations, list) and calculations else {}
    return first.get("label") if isinstance(first, dict) else None


def _capped(request: QueryRequest) -> QueryRequest:
    """``request`` with a limit of at most one row more than an answer
    keeps, which is how an answer knows it was cut. A request without
    group-bys has one row and is left as it is."""
    if not request.group_by:
        return request
    cap = MAX_ROWS + 1
    return replace(request, limit=min(request.limit or cap, cap))


def _run_of(execution: Execution) -> dict[str, Any]:
    """What an answer's record says of the rows ``execution`` returned:
    how many, whether the gateway's row cap cut them (``truncated``), and
    whether the answer holds only a part of what the query has, for that
    cap or for :data:`MAX_ROWS` (``cut``)."""
    return {
        "rows": len(execution.rows),
        "truncated": execution.truncated,
        "cut": bool(execution.truncated) or len(execution.rows) > MAX_ROWS,
    }


def _part(kept: int, record: Mapping[str, Any]) -> str:
    """Which rows of a ``cut`` result an answer keeps ``kept`` of. Past
    :data:`MAX_ROWS` the count is the query's limit (:func:`_capped`)."""
    if record["rows"] > MAX_ROWS:
        return f"the first {kept} of more than {MAX_ROWS} rows"
    more = "more than " if record.get("truncated") else ""
    return f"the first {kept} of {more}{record['rows']} rows"


def _rows_told(rows: Sequence[Mapping[str, Any]], record: Mapping[str, Any]) -> str:
    """The rows of a result as a model that words an answer is told them."""
    cut = record.get("cut")
    held = (
        _part(min(len(rows), MAX_ROWS), record)
        if cut
        else f"{len(rows)} of {record['rows']}"
    )
    text = (
        f"Rows ({held}, the first {TEXT_ROWS} shown): "
        f"{json.dumps(list(rows[:TEXT_ROWS]), default=str)[:6000]}"
    )
    if cut:
        text += (
            "\nThe query has more rows than these. Say that the answer rests on "
            f"{_part(min(len(rows), MAX_ROWS), record)}, and state no number of "
            "rows, total or extreme as the whole result's."
        )
    return text


def _plain(rows: Sequence[Mapping[str, Any]], record: Mapping[str, Any]) -> str:
    """An answer's text without a model."""
    if not rows:
        return "The query returned no rows."
    if record.get("cut"):
        return f"Here is the result, {_part(len(rows), record)}."
    if len(rows) == 1 and len(rows[0]) == 1:
        [(column, value)] = rows[0].items()
        return f"{column}: {value}."
    return f"Here is the result, {plural(len(rows), 'row')}."


def configured() -> SemanticChat:
    """The chat of the system ``ontology.yaml`` names, as the process's
    Hopsworks login; nothing is opened until a question needs it."""
    from auto_ontology.hopsworks.semantic_publish import system_project
    from auto_ontology.retrieval.semantic_chat import documents

    return SemanticChat(open_project=system_project, documents=documents.configured())


__all__ = [
    "MAX_ROWS",
    "NODE_LABELS",
    "QueryFailed",
    "QueryRefused",
    "Question",
    "SemanticChat",
    "configured",
    "draft_view",
]
