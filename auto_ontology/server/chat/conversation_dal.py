# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistence and bounded history loading for chat conversations.

A conversation belongs to the Hopsworks member who started it; every read and
write here is scoped by ``user_id`` (a username), and a conversation owned by
someone else reads as absent.

A conversation's row is in RonDB and says who owns it. Its messages, and the
analytics of the questions asked, are files
(:mod:`auto_ontology.infra.chat_files`), which no RonDB transaction covers,
so the order of the steps is what keeps the two consistent:

* A message is kept once its file is written; its conversation's row is
  touched after it. A crash between the two leaves a readable message in a
  conversation with an older time.
* A conversation is deleted messages first, then row: the row that proves
  ownership outlives the files, and a delete that stopped half way is
  repeated by deleting again.
* No row is locked while a file is written. A message written while its
  conversation was being deleted is removed again (:func:`_append`,
  :func:`_drop`).
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from sqlalchemy import select

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.types import new_id, utcnow
from auto_ontology.hopsworks.semantic_project import QueryRequest
from auto_ontology.infra import chat_files
from auto_ontology.retrieval.visualization.chart_specs import shown_rows
from auto_ontology.server.chat.helpers import chart_in

logger = logging.getLogger(__name__)

_MAX_HISTORY_TURNS = 5
_MAX_HISTORY_CHARS = 12_000
_MAX_QUESTION_CHARS = 2_000
_MAX_RESPONSE_CHARS = 4_000
_MAX_SQL_CHARS = 6_000

#: The role of the message that says its asker stopped a question, the one
#: its ``stops`` names.
STOPPED = "stopped"

_CONVERSATION_COLUMNS = (
    s.conversations.c.id,
    s.conversations.c.user_id,
    s.conversations.c.title,
    s.conversations.c.created_at,
    s.conversations.c.updated_at,
)


class ConversationAccessError(Exception):
    """Raised when a conversation exists but belongs to another user."""


@dataclass(frozen=True)
class ShownResult:
    """What the member was shown of an answer's rows, in the message kept
    after it: ``shown`` is ``table`` or the chart's type, and the columns
    and rows are the table's, or those the chart draws
    (:func:`~auto_ontology.retrieval.visualization.chart_specs.shown_rows`)."""

    shown: str
    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    #: The chart's title.
    title: str | None = None


@dataclass(frozen=True)
class ConversationTurn:
    """One completed user/assistant exchange suitable for LLM context."""

    question: str
    response: str
    sql_code: str | None = None
    #: What the answer asked of the semantic layer.
    semantic_query: dict[str, Any] | None = None
    #: The id the answer's message is kept under.
    message_id: str | None = None
    #: What the member was shown of its rows; ``None`` when it showed none.
    shown: ShownResult | None = None


@dataclass(frozen=True)
class PreparedConversation:
    """Identifiers and prior history created when accepting a chat turn."""

    history: list[ConversationTurn]
    analytics_id: str
    #: The id of the question's message.
    question_id: str


def _is_context_assistant(row: dict) -> bool:
    if row["role"] != "assistant" or row["sql_response"] is not None:
        return False
    content = (row["content"] or "").strip()
    if content.startswith("```chart") or content.startswith("```chart-carousel"):
        return False
    if content.startswith("Agent failed:") or content.startswith(
        "Agent stream failed:"
    ):
        return False
    return bool(content or row["sql_code"])


def _turns(rows: Iterable[dict]) -> list[ConversationTurn]:
    """The completed exchanges in ``rows``, which are oldest first, each
    with what the message kept right after its answer showed of its rows."""
    turns: list[ConversationTurn] = []
    pending_question: str | None = None
    # The turn whose answer is the last message read, which the message
    # that shows its rows follows.
    answered: int | None = None

    for row in rows:
        role = row["role"]
        if role == "user":
            pending_question = (row["content"] or "").strip()
            answered = None
            continue
        if pending_question and _is_context_assistant(row):
            turns.append(
                ConversationTurn(
                    question=pending_question[:_MAX_QUESTION_CHARS],
                    response=(row["content"] or "").strip()[:_MAX_RESPONSE_CHARS],
                    sql_code=(row["sql_code"] or "")[:_MAX_SQL_CHARS] or None,
                    semantic_query=_request_of(row.get("semantic_query")),
                    message_id=row.get("id"),
                )
            )
            pending_question = None
            answered = len(turns) - 1
            continue
        if answered is not None:
            shown = _shown(row, turns[answered].semantic_query)
            if shown is not None:
                turns[answered] = replace(turns[answered], shown=shown)
            answered = None
    return turns


def _shown(row: Mapping[str, Any], semantic_query: Any) -> ShownResult | None:
    """What ``row``, the message kept after an answer, showed of the
    answer's rows: the table's, or those its chart draws; ``None`` for a
    message that shows no rows."""
    if row["role"] != "assistant" or row.get("semantic_query"):
        return None
    request = (semantic_query or {}).get("request") or {}
    columns = QueryRequest.from_record(request).columns()
    if row["sql_response"]:
        try:
            rows = json.loads(row["sql_response"])
            # As the router keeps a table: the answer's rows, one JSON text
            # in a list.
            if isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], str):
                rows = json.loads(rows[0])
        except ValueError:
            return None
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            return None
        return ShownResult(
            "table", tuple(map(str, rows[0]) if rows else columns), tuple(rows)
        )
    spec = chart_in(str(row["content"] or ""))
    found = shown_rows(spec, columns) if spec is not None else None
    if spec is None or found is None:
        return None
    return ShownResult(
        str(spec.get("type") or "kpi"),
        tuple(found[0]),
        tuple(found[1]),
        str(spec["title"]) if spec.get("title") else None,
    )


def _request_of(semantic_query: Any) -> dict[str, Any] | None:
    """What a turn's semantic query, or its graph query, asked, and whether
    its rows were only a part of the result, without what else the gateway
    said of the run."""
    if not isinstance(semantic_query, dict):
        return None
    kept = {
        key: semantic_query.get(key)
        for key in ("kind", "request", "graph", "missing", "refers_to", "cut")
        if semantic_query.get(key) is not None
    }
    return kept or None


def _rows_to_history(rows: list[dict]) -> list[ConversationTurn]:
    selected: list[ConversationTurn] = []
    used_chars = 0
    for turn in reversed(_turns(rows)):
        turn_chars = (
            len(turn.question)
            + len(turn.response)
            + len(turn.sql_code or "")
            + len(json.dumps(turn.semantic_query) if turn.semantic_query else "")
        )
        if selected and used_chars + turn_chars > _MAX_HISTORY_CHARS:
            break
        selected.append(turn)
        used_chars += turn_chars
        if len(selected) >= _MAX_HISTORY_TURNS:
            break
    return list(reversed(selected))


def _history(conversation_id: str) -> list[ConversationTurn]:
    """The conversation's last turns, as :func:`_rows_to_history` gives them
    for all of its messages, reading only the newest ones.

    An exchange starts at its user message, so the messages from one user
    message on hold every exchange that starts there or later: reading back
    stops at the user message that starts the last exchange history keeps.
    """
    newest: list[dict] = []
    for row in chat_files.files().messages(conversation_id, newest_first=True):
        newest.append(row)
        if (
            row["role"] == "user"
            and len(_turns(reversed(newest))) >= _MAX_HISTORY_TURNS
        ):
            break
    return _rows_to_history(newest[::-1])


def _owned(conversation_id: str, user_id: str) -> bool:
    return bool(
        store().query_read(
            select(s.conversations.c.id).where(
                s.conversations.c.id == conversation_id,
                s.conversations.c.user_id == user_id,
            )
        )
    )


def _touch(conversation_id: str) -> None:
    store().query_write(
        s.conversations.update()
        .where(s.conversations.c.id == conversation_id)
        .values(updated_at=utcnow())
    )


def _append(conversation_id: str, user_id: str, **message: Any) -> dict[str, Any]:
    """Add a message to a conversation ``user_id`` owns, touch the
    conversation, and return the message.

    Raises :class:`ConversationAccessError` when the user owns no such
    conversation: before anything is written, or after, when the conversation
    was deleted while the message was written, which is then removed.
    """
    if not _owned(conversation_id, user_id):
        raise ConversationAccessError(conversation_id)
    files = chat_files.files()
    written = files.append_message(conversation_id, **message)
    if not _owned(conversation_id, user_id):
        files.remove_conversation(conversation_id)
        raise ConversationAccessError(conversation_id)
    _touch(conversation_id)
    return written


def _drop(conversation_id: str) -> None:
    """Delete a conversation: its messages, then its row."""
    files = chat_files.files()
    files.remove_conversation(conversation_id)
    store().query_write(
        s.conversations.delete().where(s.conversations.c.id == conversation_id)
    )
    # A message whose writer saw the row just before it went.
    files.remove_conversation(conversation_id)


def prepare_conversation(
    *,
    conversation_id: uuid.UUID,
    user_id: str,
    question: str,
    source: str,
) -> PreparedConversation:
    """Verify/create a conversation, load prior turns, then persist the user turn.

    ``analytics_id`` of the result names the question's analytics for
    :func:`persist_assistant_result`.

    Raises :class:`ConversationAccessError` when the id names another user's
    conversation. When the question cannot be recorded, a conversation this
    call created is deleted again.
    """
    conversation_str = str(conversation_id)
    # Asked for first: without chat files no conversation is created.
    files = chat_files.files()
    with write_transaction():
        owner = store().query_read(
            select(s.conversations.c.user_id)
            .where(s.conversations.c.id == conversation_str)
            .with_for_update()
        )
        created = not owner
        if created:
            store().query_write(
                s.conversations.insert().values(
                    id=conversation_str,
                    user_id=user_id,
                    title=question[:50] or "New conversation",
                )
            )
        elif owner[0]["user_id"] != user_id:
            raise ConversationAccessError(conversation_str)

    try:
        history = _history(conversation_str)
        # Before the message: a failure after this leaves a question nobody
        # answered, not a turn in the transcript that the client was refused.
        analytics_id = files.record_question(
            user_id=user_id, source=source, question=question
        )
        asked = _append(conversation_str, user_id, role="user", content=question)
    except Exception:
        if created:
            try:
                _drop(conversation_str)
            except Exception:
                logger.exception(
                    "Could not delete conversation %s, whose first turn failed",
                    conversation_str,
                )
        raise

    return PreparedConversation(
        history=history, analytics_id=analytics_id, question_id=str(asked["id"])
    )


def persist_assistant_result(
    *,
    conversation_id: uuid.UUID,
    user_id: str,
    analytics_id: str,
    response: str,
    sql_code: str | None,
    sources: dict[str, Any] | None = None,
    semantic_query: dict[str, Any] | None = None,
) -> str:
    """Persist one final assistant turn and complete its analytics; returns
    the id the turn's message is kept under.

    ``sources`` is the answer's
    :class:`~auto_ontology.server.models.AnswerSources` and
    ``semantic_query`` what it asked of the semantic layer, both as
    JSON-ready values, stored with the turn and read back by
    :func:`get_conversation`; ``sql_code`` is the SQL the gateway planned.

    Raises :class:`ConversationAccessError` when the user owns no such
    conversation, and what writing the turn raises. The turn is persisted
    once its message is: analytics that cannot be completed after it are
    logged, since a caller told of a failure persists the turn again.
    """
    written = _append(
        str(conversation_id),
        user_id,
        role="assistant",
        content=response,
        sql_code=sql_code,
        sources=sources,
        semantic_query=semantic_query,
    )
    try:
        _complete_analytics(analytics_id, user_id, response, sql_code)
    except Exception:
        logger.exception("Could not complete the analytics of a persisted turn")
    return str(written["id"])


def persist_result_message(
    *,
    conversation_id: uuid.UUID,
    user_id: str,
    content: str,
    sql_response: str | None,
) -> None:
    """Persist the chart/table bubble ("Message 2") for a completed turn.

    Called unconditionally from ``_pump`` so this bubble is guaranteed to
    exist -- same guarantee ``persist_assistant_result`` already gives the
    SQL answer -- instead of depending on a browser tab staying around to
    ask for it.
    """
    _append(
        str(conversation_id),
        user_id,
        role="assistant",
        content=content,
        sql_response=sql_response,
    )


def persist_stopped(
    *, conversation_id: uuid.UUID, user_id: str, question_id: str
) -> None:
    """Mark the question whose message is ``question_id`` as stopped by its
    asker: a :data:`STOPPED` message whose ``stops`` names it, with no
    content. Another question of the conversation may be kept between the
    two, since a Stop frees the conversation before its mark is written. A
    stopped question is no turn of :func:`_turns`, and its analytics keep
    no answer.

    Raises :class:`ConversationAccessError` when the user owns no such
    conversation, and what writing the message raises.
    """
    _append(str(conversation_id), user_id, role=STOPPED, stops=question_id)


def _complete_analytics(
    analytics_id: str, user_id: str, response: str, sql_code: str | None
) -> None:
    chat_files.files().record_answer(
        analytics_id, user_id=user_id, response=response, sql=sql_code
    )


def create_stateless_analytics(*, user_id: str, question: str, source: str) -> str:
    """Create analytics for an authenticated one-shot request; returns the id
    :func:`persist_analytics_result` takes."""
    return chat_files.files().record_question(
        user_id=user_id, source=source, question=question
    )


def persist_analytics_result(
    *,
    analytics_id: str,
    user_id: str,
    response: str,
    sql_code: str | None,
) -> None:
    """Complete the analytics of a stateless authenticated request. Nothing
    is recorded for an id that is not ``user_id``'s question."""
    _complete_analytics(analytics_id, user_id, response, sql_code)


def list_conversations(user_id: str) -> list[dict[str, Any]]:
    """The user's conversations, newest first, without messages."""
    return store().query_read(
        select(*_CONVERSATION_COLUMNS)
        .where(s.conversations.c.user_id == user_id)
        .order_by(s.conversations.c.created_at.desc())
    )


def create_conversation(user_id: str, title: str = "") -> dict[str, Any]:
    """Start an empty conversation owned by ``user_id``."""
    conversation_id = new_id()
    with write_transaction():
        store().query_write(
            s.conversations.insert().values(
                id=conversation_id, user_id=user_id, title=title
            )
        )
        return store().query_read(
            select(*_CONVERSATION_COLUMNS).where(
                s.conversations.c.id == conversation_id
            )
        )[0]


def get_conversation(conversation_id: str, user_id: str) -> dict[str, Any] | None:
    """The conversation with its messages oldest first, or ``None`` when the
    user owns no conversation with that id. An answer's message carries its
    ``sources`` and ``semantic_query``; every other message carries ``None``
    there, or lacks the second when it was written before it existed."""
    rows = store().query_read(
        select(*_CONVERSATION_COLUMNS).where(
            s.conversations.c.id == conversation_id,
            s.conversations.c.user_id == user_id,
        )
    )
    if not rows:
        return None
    conversation = dict(rows[0])
    conversation["messages"] = list(chat_files.files().messages(conversation_id))
    return conversation


def rename_conversation(
    conversation_id: str, user_id: str, title: str
) -> dict[str, Any] | None:
    """Set the title; ``None`` when the user owns no such conversation."""
    with write_transaction():
        if not _owned(conversation_id, user_id):
            return None
        store().query_write(
            s.conversations.update()
            .where(s.conversations.c.id == conversation_id)
            .values(title=title)
        )
        return store().query_read(
            select(*_CONVERSATION_COLUMNS).where(
                s.conversations.c.id == conversation_id
            )
        )[0]


def delete_conversation(conversation_id: str, user_id: str) -> bool:
    """Delete the conversation and its messages; ``False`` when not owned."""
    if not _owned(conversation_id, user_id):
        return False
    _drop(conversation_id)
    return True


def add_message(
    conversation_id: str,
    user_id: str,
    *,
    role: str,
    content: str = "",
    sql_code: str | None = None,
    sql_response: str | None = None,
    semantic_query: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Append a message; ``None`` when the user owns no such conversation."""
    try:
        return _append(
            conversation_id,
            user_id,
            role=role,
            content=content,
            sql_code=sql_code,
            sql_response=sql_response,
            semantic_query=semantic_query,
        )
    except ConversationAccessError:
        return None


def conversation_owner(conversation_id: str) -> str | None:
    """The username owning the conversation, or ``None`` when it does not exist."""
    rows = store().query_read(
        select(s.conversations.c.user_id).where(s.conversations.c.id == conversation_id)
    )
    return rows[0]["user_id"] if rows else None


def owned(conversation_ids: Iterable[str], user_id: str) -> set[str]:
    """Those of ``conversation_ids`` that exist and belong to ``user_id``."""
    ids = sorted(set(conversation_ids))
    if not ids:
        return set()
    rows = store().query_read(
        select(s.conversations.c.id).where(
            s.conversations.c.user_id == user_id, s.conversations.c.id.in_(ids)
        )
    )
    return {row["id"] for row in rows}


__all__ = [
    "STOPPED",
    "ConversationAccessError",
    "ConversationTurn",
    "PreparedConversation",
    "ShownResult",
    "add_message",
    "conversation_owner",
    "create_conversation",
    "create_stateless_analytics",
    "delete_conversation",
    "get_conversation",
    "list_conversations",
    "owned",
    "persist_analytics_result",
    "persist_assistant_result",
    "persist_result_message",
    "persist_stopped",
    "prepare_conversation",
    "rename_conversation",
]
