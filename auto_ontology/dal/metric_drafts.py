# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The metrics drafted in chat and where their confirmation stands (plan
D43), in RonDB's ``metric_drafts``.

A draft is stored ``pending_confirmation`` at the end of the chat turn that
drafted it. A confirmation moves it to ``confirming`` while it saves and
compiles the definition, and from there to ``completed``,
``pending_promotion`` or ``failed``. Every move is one conditional update,
so two confirmations of one draft never both move it. ``saved_at`` records
that a confirmation saved the definition file, which only then is the
draft's to delete again.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.dal.types import new_id, utcnow
from auto_ontology.store import _db

_COLUMNS = (
    s.metric_drafts.c.id,
    s.metric_drafts.c.asker,
    s.metric_drafts.c.conversation_id,
    s.metric_drafts.c.name,
    s.metric_drafts.c.definition,
    s.metric_drafts.c.definition_hash,
    s.metric_drafts.c.words,
    s.metric_drafts.c.question,
    s.metric_drafts.c.query,
    s.metric_drafts.c.state,
    s.metric_drafts.c.message,
    s.metric_drafts.c.build_id,
    s.metric_drafts.c.saved_at,
    s.metric_drafts.c.created_at,
    s.metric_drafts.c.updated_at,
)


def insert_draft(
    *,
    asker: str,
    conversation_id: str | None,
    name: str,
    definition: str,
    definition_hash: str,
    words: str,
    question: str,
    query: dict[str, Any],
) -> dict[str, Any]:
    """Store a draft ``pending_confirmation`` and return it."""
    draft_id = new_id()
    store().query_write(
        s.metric_drafts.insert().values(
            id=draft_id,
            asker=asker,
            conversation_id=conversation_id,
            name=name,
            definition=definition,
            definition_hash=definition_hash,
            words=words,
            question=question,
            query=query,
            state=s.METRIC_DRAFT_PENDING,
        )
    )
    found = get_draft(draft_id)
    assert found is not None
    return found


def get_draft(draft_id: str) -> dict[str, Any] | None:
    """The draft, or ``None`` when there is none of that id."""
    rows = store().query_read(select(*_COLUMNS).where(s.metric_drafts.c.id == draft_id))
    return rows[0] if rows else None


def move_draft(
    draft_id: str,
    *,
    from_states: tuple[str, ...],
    state: str,
    message: str | None = None,
    build_id: int | None = None,
) -> bool:
    """Move the draft to ``state`` when it is in one of ``from_states``;
    whether it moved. ``message`` and ``build_id`` replace what it held."""
    statement = (
        s.metric_drafts.update()
        .where(
            s.metric_drafts.c.id == draft_id,
            s.metric_drafts.c.state.in_(from_states),
        )
        .values(state=state, message=message, build_id=build_id)
    )
    return bool(_db.changed(statement))


def mark_saved(draft_id: str) -> bool:
    """Record that the confirmation of the draft, ``confirming``, saved its
    definition file; whether it was recorded."""
    statement = (
        s.metric_drafts.update()
        .where(
            s.metric_drafts.c.id == draft_id,
            s.metric_drafts.c.state == s.METRIC_DRAFT_CONFIRMING,
        )
        .values(saved_at=utcnow())
    )
    return bool(_db.changed(statement))


def drafted_names(states: tuple[str, ...] = (s.METRIC_DRAFT_PENDING,)) -> set[str]:
    """The names of the drafts in ``states``, by default those waiting for
    their asker."""
    rows = store().query_read(
        select(s.metric_drafts.c.name).where(s.metric_drafts.c.state.in_(states))
    )
    return {row["name"] for row in rows}
