# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The tiles of the system's dashboard, in RonDB's ``dashboard_tiles``: chat
answers that ran a query of the semantic layer, saved by the members who may
chat and shared between them.

A row is what a tile is: its title, its query, how its rows are charted and
where it came from. What its query returns is each member's own and is kept
in files (:mod:`auto_ontology.infra.dashboard_files`), never in the row.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.store import _db

_TABLE = s.dashboard_tiles


def list_tiles() -> list[dict[str, Any]]:
    """Every tile, in the order they were added."""
    return store().query_read(
        select(*_TABLE.c).order_by(_TABLE.c.created_at, _TABLE.c.id)
    )


def get_tile(tile_id: str) -> dict[str, Any] | None:
    rows = store().query_read(select(*_TABLE.c).where(_TABLE.c.id == tile_id))
    return rows[0] if rows else None


def tile_of_message(message_id: str) -> dict[str, Any] | None:
    """The tile saved from the answer ``message_id``, or ``None``."""
    rows = store().query_read(
        select(*_TABLE.c).where(_TABLE.c.message_id == message_id)
    )
    return rows[0] if rows else None


def count_tiles(message_id: str | None = None) -> int:
    """How many tiles there are, or with ``message_id`` how many were saved
    from that answer."""
    query = select(func.count().label("tiles")).select_from(_TABLE)
    if message_id is not None:
        query = query.where(_TABLE.c.message_id == message_id)
    [row] = store().query_read(query)
    return int(row["tiles"])


def insert_tile(
    *,
    tile_id: str,
    title: str,
    kind: str,
    query: dict[str, Any],
    chart: dict[str, Any] | None,
    conversation_id: str | None,
    message_id: str | None,
    created_by: str,
) -> dict[str, Any]:
    """Add a tile and return it. ``tile_id`` is the caller's, who keeps
    their result under it before the row exists."""
    store().query_write(
        _TABLE.insert().values(
            id=tile_id,
            title=title,
            kind=kind,
            query=query,
            chart=chart,
            conversation_id=conversation_id,
            message_id=message_id,
            created_by=created_by,
        )
    )
    found = get_tile(tile_id)
    assert found is not None
    return found


def rename_tile(tile_id: str, title: str) -> dict[str, Any] | None:
    """Set the title; ``None`` when there is no such tile."""
    store().query_write(
        _TABLE.update().where(_TABLE.c.id == tile_id).values(title=title)
    )
    return get_tile(tile_id)


def delete_tile(tile_id: str) -> bool:
    """Delete the tile's row; whether there was one."""
    return bool(_db.changed(_TABLE.delete().where(_TABLE.c.id == tile_id)))
