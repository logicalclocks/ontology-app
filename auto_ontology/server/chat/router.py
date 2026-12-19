# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat streaming endpoint: a question answered through the system's
semantic project (:mod:`auto_ontology.retrieval.semantic_chat`, plan D42).

Each chat request runs in a prewarmed agent subprocess from
``WarmPool``. See ``worker.py`` for why subprocess isolation is
necessary (cancellation of sync, C-blocked agent code) and how the warm
pool keeps the cold-start cost off the request path.

Concurrency model
-----------------
Each conversation gets its own warm agent subprocess and may only have one
in-flight stream at a time; different conversations run fully independently
(each `WarmPool.acquire()` cold-starts a fresh subprocess if no standby is
free, so there's no cap on how many conversations can run concurrently).
Slots are keyed by the authenticated user plus ``conversation_id``. Stateless
calls (no ``conversation_id``, see ``ChatRequest``) get a fresh, unique key
per request instead and so never contend with anything.

* If the conversation's slot is empty → request runs.
* If the slot is held by a stream whose **client is still connected**
  (typical case: a second browser window/tab posting concurrently into the
  same conversation) → the new request is rejected with HTTP 409.
* If the slot is held by an **orphaned** stream (its ASGI client disconnected
  and ``client_alive`` was cleared) → the new request preempts: the orphan
  worker is killed-and-replaced via the pool, and the new request takes the
  standby.

  **Web-app caveat:** the Next.js ``/api/chat/completions`` proxy tees the
  upstream SSE stream and keeps the FastAPI connection alive until the run
  finishes (so ``after()`` can persist the assistant turn). Browser
  navigate-away therefore does **not** free the slot for web-app requests —
  a second submit into the same conversation still gets 409 until the run
  completes. Use ``/chat/watch`` to reattach instead.

Disconnecting never cuts the answer short
------------------------------------------
A disconnected client (navigate-away, switch to another conversation, closed
tab) only clears ``client_alive`` — it does **not** cancel the run. ``_pump``
keeps draining the worker and persisting the result independently of any HTTP
connection, so the agent always finishes and the full answer always lands in
the conversation, whether or not anyone is still watching. The only things
that actually kill an in-flight worker are an explicit ``POST /chat/cancel``
(Stop button) or a genuinely new question preempting an orphaned slot above.
Reattach with ``/chat/watch`` to see a run that kept going after you left.

The chart/table bubble is guaranteed too
-----------------------------------------
Once the SQL answer ("Message 1") lands, ``_pump`` immediately generates and
persists the chart-or-table bubble ("Message 2") itself — see
``_build_charts_event``. It streams back as its own ``charts`` SSE event once
ready, so a still-connected client renders it with no extra request, and
``/chat/watch`` replays it for anyone who reattaches later. Same guarantee as
the SQL answer: it exists whether or not a browser tab is still around to ask
for it — provided the call had a ``conversation_id`` to persist into.
Stateless calls (no ``conversation_id``) don't get a chart step at all, same
as they never got the old client-driven visualize step without an
authenticated conversation to save into.

Disconnect detection
--------------------
A relying-on-write-failure ("the next heartbeat will fail") detection is too
slow in practice — the kernel buffers small writes and disconnect-triggered
GeneratorExit only fires when the response object is garbage-collected,
which can be tens of seconds. We instead spawn a per-request async watchdog
that polls ASGI ``http.disconnect`` and clears ``client_alive`` within one
poll interval (~100 ms), freeing the slot for any follow-up request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Generator
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from auto_ontology.dal.terms import semantic_layer_calculated
from auto_ontology.dal.types import utcnow
from auto_ontology.retrieval.visualization import analyze_and_visualize
from auto_ontology.server import capacity
from auto_ontology.server.authz import current_caller, has_permission, member_token
from auto_ontology.server.chat.helpers import (
    NODE_LABELS,
    ChatRequest,
    build_result_message,
)
from auto_ontology.server.chat.conversation_dal import (
    ConversationAccessError,
    ConversationTurn,
    conversation_owner,
    create_stateless_analytics,
    persist_analytics_result,
    persist_assistant_result,
    persist_result_message,
    persist_stopped,
    prepare_conversation,
)
from auto_ontology.server.chat import sources
from auto_ontology.server.models import SourceSemanticQuery
from auto_ontology.server.chat.settings_dal import is_visualization_enabled
from auto_ontology.server.chat.worker import (
    SOURCES_EVENT,
    PrewarmedWorker,
    get_pool,
)
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.utils.llm_invoke import get_llm_client, get_non_reasoning_llm_client
from auto_ontology.server.responses import ChatCancelResponse

logger = logging.getLogger(__name__)

router = APIRouter()


class EventStreamResponse(StreamingResponse):
    """Declares the SSE media type so the spec doesn't also claim JSON."""

    media_type = "text/event-stream"


# The two streaming routes emit OpenAI-style SSE frames rather than a JSON
# body, so they document a media type instead of a response_model.
SSE_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
        "description": "Server-sent events; the stream ends with `data: [DONE]`",
    }
}

# Built once at import time: prefer the cheaper non-reasoning model, fall
# back to the main reasoning model. Neither client does I/O at
# construction time, so this is safe to build eagerly; a missing API key
# just leaves the client as ``None`` and ``_build_charts_event`` soft-fails
# per run.
try:
    _non_reasoning_llm = get_non_reasoning_llm_client(max_tokens=2048)
except (ValueError, EnvironmentError) as e:
    logger.warning("Chart generation: failed to init non-reasoning LLM: %s", e)
    _non_reasoning_llm = None

try:
    _reasoning_llm = get_llm_client()
except (ValueError, EnvironmentError) as e:
    logger.warning("Chart generation: failed to init reasoning LLM: %s", e)
    _reasoning_llm = None

# Returned as the 409 detail when a chat is attempted before the semantic
# layer has been built.
_SEMANTIC_MISSING_MSG = (
    "The semantic layer hasn't been created yet, so I can't answer questions. "
    "Enable semantic compilation to build it."
)

# Returned as the 409 detail while the vectors are being built: before the
# first job built them, or after a change of model, dimension or prefix.
_VECTORS_MISSING_MSG = (
    "The ontology's vectors are being built, so I can't answer questions yet. "
    "Try again once the compile or embed job has run."
)

# How often the watchdog polls the ASGI disconnect signal. Small enough that
# a navigate-away → come-back-and-ask flow always finds the slot free.
_DISCONNECT_POLL_S = 0.1

# How often `_stream_slot` re-checks `slot.buffer` for new events when it
# has caught up to the live tail. Also the SSE heartbeat cadence.
_BUFFER_POLL_S = 0.25

# Headers every SSE response here carries. Shared so the two endpoints cannot
# drift apart — ``/chat/watch`` is a GET, so it is the one a shared cache would
# actually be willing to store.
#
# ``no-store``, not ``no-cache``: the latter permits storing the response and
# only requires revalidation before reuse, and these bodies carry the user's
# SQL and the rows it returned. ``X-Accel-Buffering`` is what stops nginx from
# buffering the stream; the cache directive has no bearing on that.
_SSE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Accel-Buffering": "no",
}


@dataclass
class _Slot:
    """In-flight stream descriptor stored in ``_active_slots``."""

    key: str
    worker: PrewarmedWorker
    user_id: str | None
    conversation_id: UUID | None
    analytics_id: str | None
    # The question this run answers — needed by ``_pump`` to generate the
    # chart step itself (mirrors what the client used to pass to
    # ``POST /chat/visualize``).
    question: str
    client_alive: threading.Event
    # Set if the watchdog detected a client disconnect. Tells the stream's
    # finally whether to ``replace`` the worker (cancel) or ``return_alive``
    # it to the warm pool (natural completion).
    cancelled: threading.Event
    # Latches the moment any path (watchdog or pump) has called back into
    # the pool, so the second path doesn't double-release.
    released: threading.Event
    # Append-only log of every SSE event this run has produced so far,
    # filled by ``_pump`` independently of any HTTP connection. Any number
    # of ``_stream_slot`` consumers (the original submitter, plus any
    # ``/chat/watch`` reconnects) replay it from index 0 and then keep
    # tailing it live — this is what lets a reloaded browser tab resume
    # watching a run that started before the reload.
    buffer: list[dict] = field(default_factory=list)
    buffer_lock: threading.Lock = field(default_factory=threading.Lock)
    # Set once the worker's event generator ends (naturally or via error),
    # i.e. once ``buffer`` is complete and no more events will ever be
    # appended.
    finished: threading.Event = field(default_factory=threading.Event)
    # Last SQL the run streamed out (from a ``sql`` event). A failure after
    # the query was validated — execution errors that exhaust the retry
    # budget, or a hard error — produces an answer with no ``sql_code``, so
    # without remembering it here the query the user just watched fail would
    # vanish from the persisted turn the moment the page reloaded. A run that
    # never got a query past validation has no ``sql`` event and so persists
    # none. See ``_pump``.
    last_sql: str | None = None
    # The semantic query of the last ``sql`` event, persisted with a run that
    # failed after the gateway planned it, as ``last_sql`` is.
    last_semantic_query: dict[str, Any] | None = None
    # When the question was accepted: where the answer's sources record starts.
    started_at: datetime = field(default_factory=utcnow)
    # The answer sources' fields the worker read in its own generation: the
    # first phase's and the data source of each database.
    worker_sources: dict[str, Any] = field(default_factory=dict)
    # Decides between a Stop and the run's end: a Stop counts only until the
    # run's ``result`` or ``error`` is taken, and nothing of the run is taken
    # into the buffer or kept after a Stop counted.
    lock: threading.Lock = field(default_factory=threading.Lock)
    # Whether the run's ``result`` or ``error`` was taken; guarded by ``lock``.
    answered: bool = False
    # Whether the question was kept in its conversation; guarded by ``lock``.
    prepared: bool = False
    # The id of the question's message, once it was kept in its conversation.
    question_id: str | None = None


# Keyed by authenticated user + conversation_id (or a per-request unique key
# for stateless calls), so distinct users and conversations never contend.
_active_slots: dict[str, _Slot] = {}
_slot_lock = threading.Lock()


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def _try_claim_slot(new_slot: _Slot) -> _Slot | None:
    """Install ``new_slot`` under its key if the previous holder is gone.

    Returns the displaced slot (caller must replace its worker via the pool)
    on success. Raises HTTPException(409) if the previous slot for this key
    still has a live client.
    """

    with _slot_lock:
        prev = _active_slots.get(new_slot.key)
        if prev is not None and prev.client_alive.is_set():
            raise HTTPException(
                status_code=409,
                detail="Conversation in progress",
            )
        _active_slots[new_slot.key] = new_slot
        return prev


def _release(slot: _Slot) -> None:
    """Free the slot and hand the worker back to the pool.

    Idempotent. ``slot.cancelled`` decides whether the worker is killed
    (cancel) or returned alive (natural end). The first caller wins; the
    second is a no-op via ``slot.released``.
    """

    with _slot_lock:
        if slot.released.is_set():
            return
        slot.released.set()
        if _active_slots.get(slot.key) is slot:
            del _active_slots[slot.key]
    slot.client_alive.clear()
    capacity.release()

    pool = get_pool()
    if slot.cancelled.is_set():
        pool.replace(slot.worker)
    else:
        pool.return_alive(slot.worker)


async def _watch_disconnect(http_request: Request, slot: _Slot) -> None:
    """Mark the slot orphaned the moment the ASGI client disconnects.

    Without this, the sync streaming generator only learns the client is
    gone when its next write to the socket fails — and the kernel happily
    buffers small heartbeat writes, so that signal can lag by tens of
    seconds, holding the slot and forcing follow-up requests into 409.

    Crucially, this only clears ``client_alive`` — it never cancels the
    run or releases the slot itself. A disconnected client (navigated
    away, switched to another conversation, closed the tab) must not cut
    the agent off mid-answer: ``_pump`` keeps draining the worker and
    persisting the result regardless of whether anyone is watching, so the
    run always finishes and the full answer always lands in the
    conversation. Clearing ``client_alive`` only makes the slot eligible
    for preemption — i.e. a genuinely new question posted into the same
    conversation (see ``_try_claim_slot``) is what actually cancels an
    orphaned run, not the mere act of disconnecting.
    """

    while slot.client_alive.is_set():
        try:
            disconnected = await http_request.is_disconnected()
        except Exception:  # noqa: BLE001 — defensive; never want to leak
            logger.exception("Disconnect watchdog failed")
            return
        if disconnected:
            slot.client_alive.clear()
            return
        await asyncio.sleep(_DISCONNECT_POLL_S)


def history_of(turns: list[ConversationTurn]) -> list[dict[str, Any]]:
    """The conversation's earlier turns as the chat worker is handed them:
    each question, answer, SQL and semantic query, the answer's message id,
    and what the member was shown of its rows (``shown``: ``table`` or the
    chart's type, with the columns, the rows and the chart's title)."""
    return [
        {
            "question": turn.question,
            "response": turn.response,
            "sql_code": turn.sql_code,
            "semantic_query": turn.semantic_query,
            "message_id": turn.message_id,
            "shown": (
                {
                    "shown": turn.shown.shown,
                    "columns": list(turn.shown.columns),
                    "rows": list(turn.shown.rows),
                    "title": turn.shown.title,
                }
                if turn.shown is not None
                else None
            ),
        }
        for turn in turns
    ]


def _build_charts_event(slot: _Slot, answer: dict[str, Any]) -> dict[str, Any] | None:
    """Compute and persist Message 2 (chart, or the raw result table) for ``answer``.

    Runs unconditionally from ``_pump`` — the same guarantee the SQL answer
    already gets — instead of depending on a browser tab staying around to
    ask for it. Returns the SSE event to buffer (so any live/reattached
    consumer renders it immediately), or ``None`` when there's nothing to
    show (no executed result). An answer that shows an earlier result again
    (``redrawn``) brings its chart, or none for a table, and asks no model;
    so does a graph query's answer (``as_table``), whose rows are a table
    unless it brings the chart its question asked for (``charts``).
    """

    # Stateless calls (no ``conversation_id``) have nowhere to persist a
    # chart bubble to, so they simply don't get one.
    if slot.conversation_id is None or slot.user_id is None:
        return None

    sql_response_from_db = answer.get("sql_response_from_db")
    if not sql_response_from_db:
        return None

    charts: list[dict[str, Any]] | None = None
    llm = _non_reasoning_llm or _reasoning_llm
    redrawn = answer.get("redrawn")
    if isinstance(redrawn, dict):
        charts = redrawn.get("charts") or None
    elif answer.get("as_table"):
        charts = answer.get("charts") or None
    elif llm is not None:
        try:
            if is_visualization_enabled():
                charts = analyze_and_visualize(
                    llm=llm,
                    question=slot.question,
                    sql=str(answer.get("sql_code") or ""),
                    sql_response_from_db=sql_response_from_db,
                )
        except Exception:  # noqa: BLE001 — charts are best-effort
            logger.exception("Chart generation failed")

    if slot.cancelled.is_set():
        return None

    built = build_result_message(sql_response_from_db, charts)
    if built is None:
        return None
    content, sql_response = built

    if slot.cancelled.is_set():
        return None

    try:
        persist_result_message(
            conversation_id=slot.conversation_id,
            user_id=slot.user_id,
            content=content,
            sql_response=sql_response,
        )
    except Exception:  # noqa: BLE001 — persistence must not break SSE
        logger.exception("Failed to persist chart/result message")

    return {"type": "charts", "content": content, "sql_response": sql_response}


def _with_sources(
    slot: _Slot, event: dict[str, Any], generation: str | None
) -> dict[str, Any]:
    """``event``, a ``result`` or ``error``, with the answer's ``sources``
    record, which takes the entities the question's names resolved to from
    the worker (:data:`~auto_ontology.server.chat.worker.SOURCES_EVENT`). An
    event whose record cannot be built goes out without one.
    """
    event = dict(event)
    answer = event.get("answer") or {}
    try:
        semantic = answer.get("semantic_query") or slot.last_semantic_query
        record = sources.build_sources(
            question=slot.question,
            started_at=slot.started_at,
            finished_at=utcnow(),
            semantic_query=(
                SourceSemanticQuery.model_validate(semantic) if semantic else None
            ),
            ontology_generation=generation,
            models=sources.configured_models(),
            entity_resolutions=slot.worker_sources.get("entity_resolutions") or [],
            entity_resolution_skipped=slot.worker_sources.get(
                "entity_resolution_skipped"
            ),
            passages=answer.get("passages") or (),
        )
    except Exception:  # noqa: BLE001 — the answer matters more than its record
        logger.exception("Could not record where the answer came from")
        return event
    event["sources"] = record.model_dump(mode="json")
    return event


def _pump(slot: _Slot) -> None:
    """Drain ``slot.worker``'s event queue into ``slot.buffer``.

    Runs in its own thread, independent of any HTTP request/response — this
    decoupling is what lets a reloaded/reopened browser tab "reconnect" via
    ``/chat/watch`` and see every step of a run from the start, not just
    whatever happens to arrive after it joins. Releases the slot back to
    the pool once the run ends, naturally or via error, regardless of
    whether anyone is currently watching.

    The ``result`` or ``error`` event that ends a run goes out, and is
    persisted, with the answer's ``sources``, which name the generation the
    worker read and what the worker read in it. A ``result`` kept in a
    conversation goes out with ``message_id``, the id its message is kept
    under, which is what names the answer to the dashboard.

    Once a Stop counted (:func:`chat_cancel`), nothing more of the run goes
    out or is kept, an event the worker queued before it was killed
    included.
    """

    persisted = False
    generation = slot.worker.generation

    def persist_event(event: dict) -> None:
        """Keep the turn ``event`` ends, once; a ``result`` then carries the
        ``message_id`` of its message."""
        nonlocal persisted
        if persisted or slot.user_id is None or slot.analytics_id is None:
            return

        event_type = event.get("type")
        if event_type == "result":
            answer = event.get("answer") or {}
            response = str(answer.get("response") or "")
            # An answer that gave up carries no SQL, even when a query was
            # planned earlier in the turn. Fall back to the last one streamed
            # so the failed query is still in history, matching what the user
            # watched live.
            sql_code = answer.get("sql_code") or slot.last_sql
            semantic_query = answer.get("semantic_query") or slot.last_semantic_query
        elif event_type == "error":
            response = str(event.get("message") or "")
            sql_code = slot.last_sql
            semantic_query = slot.last_semantic_query
        else:
            return
        if not response and not sql_code:
            return

        try:
            if slot.conversation_id is not None:
                message_id = persist_assistant_result(
                    conversation_id=slot.conversation_id,
                    user_id=slot.user_id,
                    analytics_id=slot.analytics_id,
                    response=response,
                    sql_code=sql_code,
                    sources=event.get("sources"),
                    semantic_query=semantic_query,
                )
                if event_type == "result" and message_id:
                    event["message_id"] = message_id
            else:
                persist_analytics_result(
                    analytics_id=slot.analytics_id,
                    user_id=slot.user_id,
                    response=response,
                    sql_code=sql_code,
                )
            persisted = True
        except Exception:  # noqa: BLE001 — persistence must not break SSE
            logger.exception("Failed to persist assistant conversation turn")

    def taken(event: dict) -> bool:
        """Whether ``event`` still belongs to the run, a Stop not having
        counted; the run's ``result`` or ``error`` makes any later Stop too
        late."""
        with slot.lock:
            if slot.cancelled.is_set():
                return False
            if event.get("type") in ("result", "error"):
                slot.answered = True
            return True

    def buffered(event: dict) -> None:
        with slot.lock:
            if slot.cancelled.is_set() and not slot.answered:
                return
            with slot.buffer_lock:
                slot.buffer.append(event)

    try:
        for item in slot.worker.events():
            if item is None:
                # Just a queue-poll heartbeat from the worker side; the
                # heartbeat clients actually see is generated per-consumer
                # in `_stream_slot` instead, so there's nothing to buffer.
                continue
            event = item
            if event.get("type") == SOURCES_EVENT:
                slot.worker_sources = event
                continue
            if event.get("type") == "step":
                node_name = event.get("node", "")
                event = {**event, "label": NODE_LABELS.get(node_name, node_name)}
            elif event.get("type") == "sql":
                # Streamed straight through for the live view; remembered so
                # the failure paths above have something to persist.
                slot.last_sql = str(event.get("sql") or "") or None
                slot.last_semantic_query = event.get("semantic_query")
            elif event.get("type") in ("result", "error"):
                event = _with_sources(slot, event, generation)
            if not taken(event):
                break
            persist_event(event)
            buffered(event)
            if event.get("type") == "result" and not slot.cancelled.is_set():
                try:
                    charts_event = _build_charts_event(slot, event.get("answer") or {})
                except Exception:  # noqa: BLE001 — the chart step must not break the run
                    logger.exception("Chart step failed")
                    charts_event = None
                if charts_event is not None:
                    with slot.buffer_lock:
                        slot.buffer.append(charts_event)
    except RuntimeError as exc:
        logger.exception("Agent stream failed")
        error_event = _with_sources(
            slot,
            {"type": "error", "message": f"Agent stream failed: {exc}"},
            generation,
        )
        if taken(error_event):
            persist_event(error_event)
            buffered(error_event)
    finally:
        slot.finished.set()
        _release(slot)


def _stream_slot(slot: _Slot) -> Generator[str, None, None]:
    """Replay ``slot.buffer`` from the start, then tail it live.

    Shared by the submitting request and any later ``/chat/watch``
    reconnects — every consumer just reads the same growing buffer, so a
    client that reconnects mid-run sees every step from the beginning
    before catching up to the live tail.
    """

    index = 0
    while True:
        with slot.buffer_lock:
            new_events = slot.buffer[index:]
            index = len(slot.buffer)
        for event in new_events:
            yield _sse(event)
        if new_events:
            continue
        if slot.finished.is_set():
            break
        # SSE comment — keeps the connection alive against any intermediary
        # (proxy/load balancer) that drops idle streams. Clients ignore
        # non-"data:" lines.
        yield ": ping\n\n"
        time.sleep(_BUFFER_POLL_S)

    yield "data: [DONE]\n\n"


@router.post(
    "/chat/completions",
    response_class=EventStreamResponse,
    responses=SSE_RESPONSES,
)
async def chat_completions(
    request: ChatRequest, http_request: Request
) -> StreamingResponse:
    """Answer one chat message through the system's semantic project and
    stream OpenAI-style SSE frames back.

    A question is answered by one MetricFlow SQL query of one table of the
    semantic project that ``ontology.yaml`` names, run as the member who
    asks with the member token Hopsworks sends with the request
    (``X-Hopsworks-User-Token``), or for a question the system's chat agent
    asks, the one the app keeps for the member (``POST
    /api/agent-chat/turn``); without one the request is refused with 401. A
    query is a metric query or a listing of rows or values; a question is
    answered in words when no field or relationship answers it or it asks
    about the ontology itself. Emits a ``sql`` event once the semantic layer
    compiled the query, with the compiled SQL and the ``semantic_query``,
    just before it runs. Emits the final answer as a ``result`` event, whose
    ``answer`` carries ``semantic_query`` (the request, its MetricFlow SQL
    ``statement``, the project and build, and what the gateway said of the
    run: rows, cut, cache) and ``sql_code``, the SQL the semantic layer
    compiled. Then, if the answer has rows, it generates and
    persists the chart/table bubble and streams it as a ``charts`` event
    before the stream closes with ``[DONE]``.

    When no metric fits, the answer may carry a drafted metric (``draft``,
    with ``state`` ``pending_confirmation``), which its asker confirms through
    ``POST /api/metric-drafts/{id}/confirm``.

    Before the question is planned, the names in it are looked up among the
    entities of the Terms with certified entity columns, and each entity found
    is given as a value of its column's field, with its spellings.

    The ``result`` event, or the ``error`` event of a run that failed, carries
    ``sources``: where the answer came from and when, an ``AnswerSources``
    (the question, the ontology generation, the semantic query, the entities
    the question's names were resolved to, the models, the start and end
    time, and the passages of the system's documents it cites, each with
    the link that opens its file in the Hopsworks file browser). It is
    stored with the turn, with ``semantic_query`` and ``sql_code``, so the
    conversation's history returns them too. A ``result`` kept in a
    conversation also carries ``message_id``, the id its message is kept
    under, which ``POST /api/dashboard/tiles`` takes to save the answer as a
    tile of the dashboard.

    In a conversation the question is planned with its earlier turns: each
    question, answer and query, and the rows the turn showed in its chart or
    table. A request about what was shown runs no query: ``redraw`` shows an
    earlier result again another way, streamed as the ``charts`` event with
    no model call; ``about_result`` answers a question about it from its
    rows and the served definitions; ``no_earlier_turn`` says that the
    conversation has no earlier turn to refer to. Each, and a query built
    from an earlier one, names that turn in ``semantic_query.refers_to``.

    A question about the ontology's structure, a count, a complete list, a
    process's steps, what an item is related to, a path between two items
    or the items missing a definition or a source, is answered by one of
    the app's fixed read-only graph queries (``semantic_query.kind``
    ``graph``), which the model names with its parameters and never writes
    as Cypher. It reads the generation the chat reads, within 10 s, and
    shows at most 200 rows, as a table with no model call; a rejected
    statement, or one only documents the path guard refuses state, is never
    shown. ``semantic_query.graph`` keeps the query, its parameters, what
    each name was taken for, the rows' count and whether they were cut.

    A system whose ``ontology.yaml`` names documents also answers from them:
    a question the documents alone answer gets an answer with numbered
    citations (``semantic_query.kind`` ``document``), and a query's answer
    may say what the documents state beside its result.

    Requires a compiled semantic layer and vectors built for it; without
    either the request is rejected with 409 rather than run against a bare
    schema. ``conversation_id`` persists the
    turn and claims that conversation's single run slot — a second concurrent
    request for the same conversation gets 409 too. Omitting ``conversation_id``
    runs the question statelessly: no history, no persisted turn, and no chart
    step (``_build_charts_event`` needs a conversation to save into).
    """
    logger.info("Chat completions request: %s", request.model_dump())

    # Block chat when the semantic layer hasn't been built. The chat page
    # gates on the status API; this is the backstop.
    if not await asyncio.to_thread(semantic_layer_calculated):
        raise HTTPException(status_code=409, detail=_SEMANTIC_MISSING_MSG)
    vectors = getattr(http_request.app.state, "vectors", None)
    if vectors is not None and not await asyncio.to_thread(vectors.ready):
        raise HTTPException(status_code=409, detail=_VECTORS_MISSING_MSG)

    user_id = resolve_internal_user(
        http_request, required=request.conversation_id is not None
    )
    caller = current_caller(http_request)
    token = member_token(
        http_request,
        str(request.conversation_id) if request.conversation_id is not None else None,
    )
    if request.conversation_id is not None and not has_permission(
        caller, "conversation:write"
    ):
        raise HTTPException(
            status_code=403, detail="Missing permission: conversation:write"
        )
    key = (
        f"{user_id}:{request.conversation_id}"
        if request.conversation_id is not None
        else str(uuid.uuid4())
    )

    capacity.acquire()
    pool = get_pool()
    try:
        worker = await asyncio.to_thread(pool.acquire)
    except BaseException:
        capacity.release()
        raise
    slot = _Slot(
        key=key,
        worker=worker,
        user_id=user_id,
        conversation_id=request.conversation_id,
        analytics_id=None,
        question=request.question,
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    slot.client_alive.set()

    try:
        displaced = _try_claim_slot(slot)
    except HTTPException:
        # Lost the race against a still-connected sibling — return the
        # acquired worker to the pool so we don't waste its warm state.
        pool.return_alive(worker)
        capacity.release()
        raise

    if displaced is not None:
        # Previous client was gone — replace the orphan via the pool so a
        # fresh standby is on its way for the next request.
        displaced.cancelled.set()
        _release(displaced)

    conversation_history: list[dict[str, Any]] | None = None
    if request.conversation_id is not None and user_id is not None:
        try:
            prepared = await asyncio.to_thread(
                prepare_conversation,
                conversation_id=request.conversation_id,
                user_id=user_id,
                question=request.question,
                source=http_request.headers.get("x-auto-ontology-source") or "api",
            )
        except ConversationAccessError as exc:
            _release(slot)
            raise HTTPException(
                status_code=404, detail="Conversation not found"
            ) from exc
        except Exception as exc:
            logger.exception("Failed to prepare conversation history")
            _release(slot)
            raise HTTPException(
                status_code=503, detail="Conversation storage unavailable"
            ) from exc

        slot.analytics_id = prepared.analytics_id
        slot.question_id = prepared.question_id
        conversation_history = history_of(prepared.history)
    elif user_id is not None:
        try:
            slot.analytics_id = await asyncio.to_thread(
                create_stateless_analytics,
                user_id=user_id,
                question=request.question,
                source=http_request.headers.get("x-auto-ontology-source") or "api",
            )
        except Exception:  # noqa: BLE001 — analytics is best-effort
            logger.exception("Failed to create stateless conversation analytics")

    with slot.lock:
        slot.prepared = True
        stopped = slot.cancelled.is_set()
    if stopped:
        # The Stop came before its question was kept, so it could not mark it.
        await asyncio.to_thread(_keep_stopped, slot)
        slot.finished.set()
        return StreamingResponse(
            _stream_slot(slot),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    worker.submit(
        request.question,
        conversation_history=conversation_history,
        evidence=request.evidence,
        user_id=user_id,
        conversation_id=(
            str(request.conversation_id)
            if request.conversation_id is not None
            else None
        ),
        member_token=token,
    )
    threading.Thread(target=_pump, args=(slot,), daemon=True).start()
    asyncio.create_task(_watch_disconnect(http_request, slot))

    return StreamingResponse(
        _stream_slot(slot),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.get(
    "/chat/watch",
    response_class=EventStreamResponse,
    responses=SSE_RESPONSES,
)
async def chat_watch(conversation_id: UUID, request: Request) -> StreamingResponse:
    """Reattach to an in-flight run for ``conversation_id``, if any.

    Purely a passive observer: it never submits a question, never touches
    ``client_alive``/``cancelled`` (so it can't trigger or block the 409
    "Conversation in progress" logic in `_try_claim_slot`), and has no
    effect on the run if it disconnects. This is what lets a reloaded or
    reopened browser tab recover the live progress UI (and, once it lands,
    the final answer) for a run it didn't itself start — replaying every
    buffered step from the beginning, then tailing new ones as they arrive.

    If nothing is running for this conversation, the stream ends
    immediately with `[DONE]` and no events, which the frontend treats
    identically to "nothing to resume" — no separate status endpoint
    needed.
    """

    user_id = resolve_internal_user(request, required=True)
    key = f"{user_id}:{conversation_id}"
    with _slot_lock:
        slot = _active_slots.get(key)

    if slot is None:
        return StreamingResponse(
            iter(["data: [DONE]\n\n"]),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    return StreamingResponse(
        _stream_slot(slot),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


def _keep_stopped(slot: _Slot) -> None:
    """Mark the slot's question stopped in its conversation."""
    if slot.conversation_id is None or slot.user_id is None or not slot.question_id:
        return
    try:
        persist_stopped(
            conversation_id=slot.conversation_id,
            user_id=slot.user_id,
            question_id=slot.question_id,
        )
    except Exception:  # noqa: BLE001 (the run is stopped whether or not it is marked)
        logger.exception("Could not mark a stopped question in its conversation")


@router.post("/chat/cancel", response_model=ChatCancelResponse)
async def chat_cancel(conversation_id: UUID, request: Request) -> dict[str, bool]:
    """Stop the caller's question in flight in ``conversation_id``: the
    chat UI's Stop.

    Its worker is killed, so it makes no further model call or query, and
    nothing of the run is kept as an answer or sent on: the stream sends a
    ``stopped`` event and closes with ``[DONE]``. The conversation keeps the
    question, and after it a ``stopped`` message whose ``stops`` is the id
    of the question's message, since the next question may be asked at once
    and kept before it. The conversation's history leaves a stopped
    question out of the turns a later question is planned with.

    ``cancelled`` is false, and nothing changes, when no question of the
    caller runs there, or its answer or error was already kept: a Stop that
    comes after the answer. 403 when the conversation is another member's:
    only the member who asked stops a question.
    """

    user_id = resolve_internal_user(request, required=True)
    key = f"{user_id}:{conversation_id}"
    with _slot_lock:
        slot = _active_slots.get(key)

    if slot is None:
        owner = await asyncio.to_thread(conversation_owner, str(conversation_id))
        if owner is not None and owner != user_id:
            raise HTTPException(
                status_code=403,
                detail="Only the member who asked a question can stop it",
            )
        return {"cancelled": False}

    with slot.lock:
        if slot.answered or slot.finished.is_set() or slot.cancelled.is_set():
            return {"cancelled": False}
        slot.cancelled.set()
        prepared = slot.prepared
        with slot.buffer_lock:
            slot.buffer.append({"type": "stopped"})
    await asyncio.to_thread(_release, slot)
    if prepared:
        await asyncio.to_thread(_keep_stopped, slot)
    return {"cancelled": True}
