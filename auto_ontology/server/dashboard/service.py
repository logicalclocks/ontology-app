# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The system's dashboard: chat answers that members saved as tiles.

One dashboard per system, shared by the members who may chat. A tile is an
answer that ran a query of the semantic layer: the question as its title,
the query's request, how the answer charted its rows, and the conversation
and message it came from. The tiles are shared; their rows are not. Each
member runs a tile's query as themselves, with their member token, and its
result, what the query returned when that member last ran it with the time
and the build of the semantic project, is that member's alone.

A tile's row is in RonDB (:mod:`auto_ontology.dal.dashboard`) and each
member's result a file (:mod:`auto_ontology.infra.dashboard_files`), which
no RonDB transaction covers, so the order of the steps is what keeps the
two consistent:

* A result is kept once its file is written, and the member's files it
  replaces are deleted after that. A crash in between leaves the member
  with the result they had.
* A tile is removed files first, then row, then files again, for a result
  whose refresh saw the row just before it went.

A refresh runs the tile's request again through the semantic layer, checked
as a question's query is (:meth:`SemanticChat.rerun
<auto_ontology.retrieval.semantic_chat.chat.SemanticChat.rerun>`), with no
model call: the chart is rebuilt from the new rows by the columns the
answer's chart was drawn from. A refresh the semantic layer refuses or
fails leaves the member's result as it was and records why, which marks it
as not current until a refresh of theirs succeeds; one refused because the
member may not read what the query reads (the gateway's 401 or 403, or
Trino's access denied) deletes the member's result and keeps only why.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from auto_ontology.dal import dashboard as dal
from auto_ontology.dal.types import new_id, utcnow
from auto_ontology.hopsworks.semantic_project import denies_the_caller
from auto_ontology.infra import dashboard_files
from auto_ontology.retrieval.semantic_chat import plan
from auto_ontology.retrieval.semantic_chat.chat import (
    MAX_ROWS,
    QueryFailed,
    QueryRefused,
    SemanticChat,
)
from auto_ontology.retrieval.visualization.chart_specs import (
    build_chart_spec,
    recommendation_of,
)
from auto_ontology.retrieval.visualization.helpers import (
    parse_sql_response_to_dataframe,
)
from auto_ontology.retrieval.visualization.prompts import PlotRecommendation
from auto_ontology.server.chat import conversation_dal
from auto_ontology.server.chat.helpers import chart_in

logger = logging.getLogger(__name__)

#: Tiles the dashboard holds, at most. Counted before a tile's query runs,
#: and again once its row is in (:func:`_admission`).
MAX_TILES = 24
#: Queries of the semantic layer the dashboard runs at once in this app, the
#: first run of a new tile included.
REFRESHES = 2
#: How long a refresh waits for one of them, and for another refresh of the
#: same tile, before it is refused with 429.
REFRESH_WAIT_SECONDS = 20.0
RETRY_AFTER_SECONDS = 5
#: Characters of a title, at most.
TITLE_CHARS = 200

_TILE_KINDS = (plan.METRIC_QUERY, plan.LISTING)


class _TileLock:
    """The lock of one member's refreshes of one tile, and how many of them
    hold it or wait for it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.users = 0


_slots = threading.BoundedSemaphore(REFRESHES)
_tile_locks: dict[tuple[str, str], _TileLock] = {}
_tile_locks_guard = threading.Lock()
_chat: SemanticChat | None = None


class DashboardError(Exception):
    """Why the dashboard refuses a request, with the HTTP status that says
    it; ``retry_after`` seconds when trying again later may pass."""

    def __init__(
        self, status: int, detail: str, *, retry_after: int | None = None
    ) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.retry_after = retry_after


def chat() -> SemanticChat:
    """The semantic chat the dashboard runs its queries through, each as
    the member who asks; it asks no model."""
    global _chat
    if _chat is None:
        from auto_ontology.hopsworks.semantic_publish import system_project

        _chat = SemanticChat(open_project=system_project, write=None, cite=None)
    return _chat


def limits() -> dict[str, int]:
    return {"tiles": MAX_TILES, "rows": MAX_ROWS, "refreshes": REFRESHES}


# -- reading ----------------------------------------------------------------


def dashboard(caller: str, *, results: bool = True) -> dict[str, Any]:
    """The tiles, oldest first, as ``caller`` sees them, each with
    ``caller``'s own result, and the limits. Without ``results`` no result
    file is read."""
    rows = dal.list_tiles()
    owned = _owned(rows, caller)
    return {
        "tiles": [_view(row, owned, caller if results else None) for row in rows],
        "limits": limits(),
    }


def _owned(rows: Sequence[Mapping[str, Any]], caller: str) -> set[str]:
    """The conversations of ``rows`` that ``caller`` can still open."""
    ids = {row["conversation_id"] for row in rows if row["conversation_id"]}
    return conversation_dal.owned(ids, caller) if ids else set()


def _view(
    row: Mapping[str, Any], owned: Collection[str], member: str | None
) -> dict[str, Any]:
    """The tile ``row`` with ``member``'s result, or none read without a
    member."""
    conversation = row["conversation_id"]
    # A conversation is its owner's alone: nobody else is told which one.
    available = conversation in owned
    view: dict[str, Any] = {
        "id": row["id"],
        "title": row["title"],
        "kind": row["kind"],
        "request": row["query"],
        "charted": row["chart"] is not None,
        "created_by": row["created_by"],
        "created_at": row["created_at"],
        "source": (
            {
                "conversation_id": conversation if available else None,
                "message_id": row["message_id"] if available else None,
                "available": available,
            }
            if conversation
            else None
        ),
        "refresh_error": None,
    }
    if member is not None:
        kept = _kept(row["id"], member)
        view["result"] = kept.result
        view["refresh_error"] = kept.error
    return view


def _kept(tile_id: str, member: str) -> dashboard_files.Kept:
    """What ``member`` keeps of the tile; nothing when their files cannot
    be read: the tile then says so, and a refresh gives them a result."""
    try:
        return dashboard_files.files().kept(tile_id, member)
    except (OSError, ValueError) as error:
        # The error's type alone: its text may quote what the file holds.
        logger.warning(
            "Cannot read a result of tile %s: %s", tile_id, type(error).__name__
        )
        return dashboard_files.Kept()


def _tile(tile_id: str) -> dict[str, Any]:
    row = dal.get_tile(tile_id)
    if row is None:
        raise DashboardError(404, "Tile not found")
    return row


# -- running a tile's query ---------------------------------------------------


@contextmanager
def _slot(wait_seconds: float) -> Iterator[None]:
    """One of the :data:`REFRESHES` queries the dashboard runs at once."""
    if not _slots.acquire(timeout=max(wait_seconds, 0.0)):
        raise _busy()
    try:
        yield
    finally:
        _slots.release()


def _busy() -> DashboardError:
    return DashboardError(
        429,
        f"The dashboard is running {REFRESHES} queries already; try again shortly",
        retry_after=RETRY_AFTER_SECONDS,
    )


def _result(
    answer: Mapping[str, Any], plot: Mapping[str, Any] | None
) -> dict[str, Any]:
    """What a tile keeps of ``answer``, a query's answer as chat gives it."""
    record = answer["semantic_query"]
    # NaN and the infinities are not JSON: one in a row would fail every
    # response that carries the dashboard.
    rows = [
        {
            column: None
            if isinstance(value, float) and not math.isfinite(value)
            else value
            for column, value in row.items()
        }
        for row in json.loads(answer["sql_response_from_db"][0])
    ]
    return {
        "refreshed_at": utcnow().isoformat(),
        "build": record["build"],
        "columns": list(answer["sql_columns"]),
        "rows": rows,
        "chart": _chart(plot, rows),
        "semantic_query": record,
    }


def _chart(
    plot: Mapping[str, Any] | None, rows: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """The chart of ``rows`` as ``plot`` draws it, or ``None`` when the tile
    is a table or the rows give the chart nothing to draw."""
    if not plot or not rows:
        return None
    try:
        frame = parse_sql_response_to_dataframe(rows)
        if frame is None or frame.empty:
            return None
        return build_chart_spec(frame, PlotRecommendation(**plot))
    except Exception as error:
        # The error's type alone: its text may quote a value of the rows.
        logger.warning("Could not chart a tile's result: %s", type(error).__name__)
        return None


# -- adding -------------------------------------------------------------------


def add_tile(
    conversation_id: str, message_id: str, caller: str, token: str
) -> dict[str, Any]:
    """Save the answer ``message_id`` of ``caller``'s conversation as a tile
    and return it. Its query runs once, now, as ``caller`` with their member
    ``token``, so the tile starts with a result of theirs.

    Raises :class:`DashboardError`: 404 for a conversation or an answer the
    caller has none of, 422 for an answer that ran no query (from the
    documents alone, a refusal, a drafted metric awaiting confirmation), 409
    for an answer that is a tile already, a full dashboard, also when another
    add filled it or added the same answer meanwhile, or a query the served
    build no longer accepts, 429 while the dashboard runs its other queries,
    and 502 when the semantic layer fails the query.
    """
    conversation = conversation_dal.get_conversation(conversation_id, caller)
    if conversation is None:
        raise DashboardError(404, "Conversation not found")
    messages = conversation["messages"]
    index = next((i for i, m in enumerate(messages) if m["id"] == message_id), None)
    if index is None:
        raise DashboardError(404, "No such answer in the conversation")
    source = _source_of(messages, index)
    semantic = _tile_query(messages[source])
    if dal.tile_of_message(message_id) is not None:
        raise DashboardError(409, "This answer is on the dashboard already")
    if dal.count_tiles() >= MAX_TILES:
        raise _full()
    try:
        with _slot(REFRESH_WAIT_SECONDS):
            ran = chat().rerun(semantic["request"], semantic["kind"], token=token)
    except QueryRefused as refused:
        raise DashboardError(
            409, f"The semantic layer no longer accepts the answer's query: {refused}"
        ) from refused
    except QueryFailed as failed:
        raise DashboardError(
            502, f"The answer's query could not be run: {failed}"
        ) from failed
    spec = _chart_of(messages[index + 1]) if index + 1 < len(messages) else None
    found = recommendation_of(spec, ran["sql_columns"]) if spec else None
    plot = found.model_dump() if found is not None else None
    tile_id = new_id()
    dashboard_files.files().write_result(tile_id, caller, _result(ran, plot))
    try:
        row = dal.insert_tile(
            tile_id=tile_id,
            title=_question(messages, source),
            kind=semantic["kind"],
            query=semantic["request"],
            chart=plot,
            conversation_id=conversation_id,
            message_id=message_id,
            created_by=caller,
        )
        refused = _admission(message_id)
    except BaseException:
        # The row may be in: the insert commits before it is read back and
        # counted.
        _remove(tile_id)
        raise
    if refused is not None:
        _remove(tile_id)
        raise refused
    return _view(row, {conversation_id}, caller)


def _admission(message_id: str) -> DashboardError | None:
    """Why the tile just added from the answer ``message_id`` may not stay,
    or ``None``. Under RonDB's READ COMMITTED two adds may both pass the
    checks made before their rows are in; each counts again once its own row
    is, and one that finds the dashboard over :data:`MAX_TILES`, or another
    tile of its answer, takes its row out. Adds made at the same moment may
    all be refused; they never leave the dashboard over its limit or an
    answer on it twice."""
    if dal.count_tiles(message_id) > 1:
        return DashboardError(
            409,
            "This answer was being added to the dashboard twice at once: add it "
            "again if the dashboard does not show it",
        )
    if dal.count_tiles() > MAX_TILES:
        return _full()
    return None


def _full() -> DashboardError:
    return DashboardError(
        409, f"The dashboard holds {MAX_TILES} tiles, the most it can: remove one first"
    )


def _source_of(messages: Sequence[Mapping[str, Any]], index: int) -> int:
    """The index of the answer whose query the answer at ``index`` shows:
    itself, or for a redraw the answer its ``refers_to`` names, through
    redraws of redraws. A redraw is a tile of that query, drawn as the
    redraw drew it. Raises :class:`DashboardError` 422 for a redraw whose
    answer is no longer in the conversation."""
    at = {message["id"]: i for i, message in enumerate(messages)}
    seen: set[int] = set()
    while True:
        semantic = messages[index].get("semantic_query")
        if not isinstance(semantic, dict) or semantic.get("kind") != plan.REDRAW:
            return index
        seen.add(index)
        target = at.get(str((semantic.get("refers_to") or {}).get("message_id")))
        if target is None or target in seen:
            raise DashboardError(
                422, "This answer redrew an answer the conversation no longer holds"
            )
        index = target


def _tile_query(answer: Mapping[str, Any]) -> dict[str, Any]:
    """The semantic query of ``answer``, a message, when it ran one that a
    tile can run again. Raises :class:`DashboardError` 422 otherwise."""
    semantic = answer.get("semantic_query")
    if answer.get("role") != "assistant" or not isinstance(semantic, dict):
        raise DashboardError(
            422, "Only an answer that ran a query of the semantic layer can be a tile"
        )
    kind = semantic.get("kind")
    if kind == "draft":
        raise DashboardError(
            422,
            "A drafted metric has no result until it is confirmed: add the answer "
            "it gives then",
        )
    if kind == plan.DOCUMENT:
        raise DashboardError(
            422,
            "This answer comes from the documents alone: it ran no query to refresh",
        )
    if (
        kind not in _TILE_KINDS
        or not semantic.get("request")
        or semantic.get("rows") is None
    ):
        raise DashboardError(
            422,
            "This answer ran no query of the semantic layer, so a tile would have "
            "nothing to refresh",
        )
    return semantic


def _question(messages: Sequence[Mapping[str, Any]], index: int) -> str:
    """The question the answer at ``index`` was given to, as a title."""
    for message in reversed(messages[:index]):
        if message.get("role") == "user":
            text = " ".join(str(message.get("content") or "").split())
            if len(text) > TITLE_CHARS:
                text = f"{text[: TITLE_CHARS - 1]}…"
            return text or "Untitled"
    return "Untitled"


def _chart_of(message: Mapping[str, Any]) -> dict[str, Any] | None:
    """The chart spec of ``message`` when it is an answer's chart, the
    message chat keeps right after the answer."""
    if message.get("role") != "assistant" or message.get("semantic_query"):
        return None
    return chart_in(str(message.get("content") or ""))


# -- refreshing, renaming, removing -------------------------------------------


@contextmanager
def _refreshing(tile_id: str, member: str) -> Iterator[None]:
    """Held by one refresh of the tile by ``member`` at a time; a lock is
    kept only while a refresh holds it or waits for it. Raises 429 when the
    other did not end in :data:`REFRESH_WAIT_SECONDS`."""
    key = (tile_id, member)
    with _tile_locks_guard:
        held = _tile_locks.setdefault(key, _TileLock())
        held.users += 1
    try:
        if not held.lock.acquire(timeout=REFRESH_WAIT_SECONDS):
            raise _busy()
        try:
            yield
        finally:
            held.lock.release()
    finally:
        with _tile_locks_guard:
            held.users -= 1
            if held.users == 0:
                del _tile_locks[key]


def refresh_tile(tile_id: str, caller: str, token: str) -> dict[str, Any]:
    """Run the tile's query again as ``caller``, with their member
    ``token``, and return the tile with ``caller``'s result. That result is
    replaced when the query ran; otherwise it stays as it was and the tile's
    ``refresh_error`` says why, except that a refresh refused because
    ``caller`` may not read what the query reads deletes it. A refresh that
    waited for another one of the same tile by the same member returns what
    that one left.

    Raises :class:`DashboardError`: 404 for no such tile, also when it was
    removed meanwhile, and 429 when the dashboard's other queries, or
    another refresh of this tile by ``caller``, did not end in
    :data:`REFRESH_WAIT_SECONDS`.
    """
    row = _tile(tile_id)
    seen = _kept(tile_id, caller).names
    deadline = time.monotonic() + REFRESH_WAIT_SECONDS
    with _refreshing(tile_id, caller):
        row = _tile(tile_id)
        if _kept(tile_id, caller).names == seen:
            with _slot(deadline - time.monotonic()):
                _refresh(row, caller, token)
            row = _tile(tile_id)
    return _view(row, _owned([row], caller), caller)


def _refresh(row: Mapping[str, Any], member: str, token: str) -> None:
    tile_id = row["id"]
    files = dashboard_files.files()
    # Whether the file this refresh writes is all the member keeps of the
    # tile: a result, or the error of a refresh refused for what the member
    # may not read. Kept by its name, not as the newest: a clock set back
    # names a new file before an older one.
    alone = True
    try:
        ran = chat().rerun(row["query"], row["kind"], token=token)
    except QueryRefused as refused:
        why = f"The semantic layer no longer accepts this query: {refused}"
        written = files.write_error(tile_id, member, why)
        alone = denies_the_caller(refused)
    except QueryFailed as failed:
        why = f"The query could not be run: {failed}"
        written = files.write_error(tile_id, member, why)
        alone = denies_the_caller(failed)
    else:
        written = files.write_result(tile_id, member, _result(ran, row["chart"]))
    if dal.get_tile(tile_id) is None:
        files.remove_tile(tile_id)
        raise DashboardError(404, "Tile not found")
    try:
        # Not through _kept: files that cannot be read are no files to delete.
        kept = (written,) if alone else (*files.kept(tile_id, member).names, written)
        files.keep_only(tile_id, member, kept)
    except (OSError, ValueError) as error:
        logger.warning(
            "Could not delete the earlier results of tile %s: %s",
            tile_id,
            type(error).__name__,
        )


def rename_tile(tile_id: str, title: str, caller: str) -> dict[str, Any]:
    """Set the tile's title and return the tile without its result. Raises
    :class:`DashboardError` 404 for no such tile."""
    row = dal.rename_tile(tile_id, title)
    if row is None:
        raise DashboardError(404, "Tile not found")
    return _view(row, _owned([row], caller), None)


def remove_tile(tile_id: str) -> None:
    """Remove the tile and its results. Raises :class:`DashboardError` 404
    for no such tile."""
    if not _remove(tile_id):
        raise DashboardError(404, "Tile not found")


def _remove(tile_id: str) -> bool:
    """Remove the tile and its results; whether it had a row."""
    files = dashboard_files.files()
    files.remove_tile(tile_id)
    removed = dal.delete_tile(tile_id)
    # A result whose refresh saw the row just before it went.
    files.remove_tile(tile_id)
    return removed
