# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The command chat's history, in RonDB's ``command_history`` (HWORKS-3744):
each command a member gave in the Taxonomy or the Processes view of a
system, with the chat's answer, the summaries of the operations its preview
showed, and what became of it.

A thread is one member's commands in one view of one system. It keeps its
newest :data:`KEPT` entries: recording one drops the older ones. A row holds
what the preview showed, names, counts, states and the text the member
gave, never a value of the data.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import and_, func, select

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.types import new_id, utcnow
from auto_ontology.store import _db

PROPOSED, APPLIED, CANCELLED, REFUSED, STALE, EXPIRED = s.COMMAND_STATES
#: Entries a thread keeps.
KEPT = 200

_TABLE = s.command_history


def _thread(username: str, system: str, tab: str) -> Any:
    return and_(
        _TABLE.c.username == username,
        _TABLE.c.system_slug == system,
        _TABLE.c.tab == tab,
    )


def _newest_first(query: Any) -> Any:
    return query.order_by(_TABLE.c.created_at.desc(), _TABLE.c.id.desc())


def record(
    *,
    username: str,
    system: str,
    tab: str,
    command: str,
    answer: str,
    operations: Sequence[dict[str, Any]],
    objects: int,
    preview: str | None,
) -> dict[str, Any]:
    """Add a command to its thread and return the entry: ``proposed`` with
    the id of its ``preview``, ``refused`` without one. Drops the thread's
    entries beyond the newest :data:`KEPT`."""
    entry_id = new_id()
    with write_transaction():
        store().query_write(
            _TABLE.insert().values(
                id=entry_id,
                username=username,
                system_slug=system,
                tab=tab,
                command=command,
                answer=answer,
                operations=list(operations) or None,
                objects=objects,
                preview=preview,
                state=PROPOSED if preview else REFUSED,
                created_at=utcnow(),
            )
        )
        older = store().query_read(
            _newest_first(
                select(_TABLE.c.id).where(_thread(username, system, tab))
            ).offset(KEPT)
        )
        if older:
            store().query_write(
                _TABLE.delete().where(_TABLE.c.id.in_([row["id"] for row in older]))
            )
    [entry] = store().query_read(select(*_TABLE.c).where(_TABLE.c.id == entry_id))
    return entry


def settle(
    preview: str,
    *,
    username: str,
    system: str,
    tab: str,
    state: str,
    generation: int | None = None,
    outcome: dict[str, Any] | None = None,
    reason: str | None = None,
) -> bool:
    """Record what became of the proposed entry of the thread whose preview
    is ``preview``; whether there was one. An entry is settled once: a later
    call for it changes nothing."""
    return bool(
        _db.changed(
            _TABLE.update()
            .where(
                _TABLE.c.preview == preview,
                _thread(username, system, tab),
                _TABLE.c.state == PROPOSED,
            )
            .values(
                state=state,
                generation=generation,
                outcome=outcome,
                reason=reason,
                decided_at=utcnow(),
            )
        )
    )


def entries(
    username: str, system: str, tab: str, *, skip: int = 0, limit: int = KEPT
) -> list[dict[str, Any]]:
    """One page of the thread, newest first."""
    return store().query_read(
        _newest_first(select(*_TABLE.c).where(_thread(username, system, tab)))
        .offset(skip)
        .limit(limit)
    )


def count_entries(username: str, system: str, tab: str) -> int:
    [row] = store().query_read(
        select(func.count().label("entries"))
        .select_from(_TABLE)
        .where(_thread(username, system, tab))
    )
    return int(row["entries"])


def clear(username: str, system: str, tab: str) -> int:
    """Delete the thread; how many entries it had."""
    return _db.changed(_TABLE.delete().where(_thread(username, system, tab)))
