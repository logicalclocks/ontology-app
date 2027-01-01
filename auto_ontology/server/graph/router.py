# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which generation of the ontology graph the app serves, where it is read
without the app, the earlier generations a Data owner can restore, and a
member's read-only Cypher statement on it (:mod:`.query`).

The app serves one accepted generation of the graph store
(:class:`~auto_ontology.store.serving.GraphService`).
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Literal

import relate
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from auto_ontology.graph import reader
from auto_ontology.hopsworks.identity import app_owner
from auto_ontology.server import graph_binding
from auto_ontology.server.authz import by_agent, current_caller
from auto_ontology.server.graph import query as cypher_query
from auto_ontology.store import history, manifest
from auto_ontology.store.allowlist import ALLOWLIST
from auto_ontology.store.errors import (
    CheckpointError,
    CheckpointMissingError,
    UnknownCheckpointError,
)
from auto_ontology.store.files import CHECKPOINT_PREFIX
from auto_ontology.store.history import ACCEPTED, LOST, RETIRED
from auto_ontology.store.serving import GraphService

logger = logging.getLogger(__name__)

router = APIRouter()

#: The states of a generation that a restore takes, while its directory is
#: in the store root.
RESTORABLE = (ACCEPTED, RETIRED, LOST)


class RestoreRequest(BaseModel):
    checkpoint_id: str = Field(
        pattern=r"^[0-9a-f]{32}$",
        description="The id of a generation, as GET /api/graph/history lists it.",
    )


class CypherQuery(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=20_000,
        description="One Cypher statement that reads.",
    )
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="Values of the statement's $parameters."
    )
    store: Literal["graph", "copy"] | None = Field(
        default=None,
        description=(
            "graph: the generation the app serves, for the system's owner "
            "only; copy: the project's copy. The owner's graph, everyone "
            "else's copy without."
        ),
    )
    limit: int = Field(
        default=cypher_query.DEFAULT_LIMIT, ge=1, le=cypher_query.MAX_LIMIT
    )


def _service(request: Request) -> GraphService:
    service = getattr(request.app.state, "graph", None)
    if service is None:
        raise HTTPException(status_code=503, detail="The app serves no ontology graph")
    return service


def _served(request: Request) -> dict[str, Any]:
    service = _service(request)
    with service.reading() as view:
        document, _ = manifest.read(view.path)
        generation = view.head.generation
    head = history.head(document.store)
    # A reader may call this route: the counts cover the labels and types the
    # project's copy holds, which a reader may see, and nothing else.
    return {
        "published": True,
        "path": str(reader.store_root()),
        "name": document.system,
        "checkpoint": f"{CHECKPOINT_PREFIX}{document.checkpoint_id}",
        "checkpoint_id": document.checkpoint_id,
        "generation": generation,
        "head_generation": head.generation,
        "published_at": document.published_at.isoformat(),
        "graph_model": document.model,
        "nodes": {
            label: count
            for label, count in document.counts.nodes.items()
            if label in ALLOWLIST.nodes
        },
        "relationships": {
            kind: count
            for kind, count in document.counts.relationships.items()
            if kind in ALLOWLIST.relationships
        },
        "project_copy": str(reader.project_copy_root()),
    }


@router.get("/graph")
def get_graph(request: Request) -> dict[str, Any]:
    """Which generation of the ontology graph the app serves, and where to
    read it with Cypher.

    ``generation`` is the generation the app reads and ``head_generation``
    the newest the history accepted; they differ for the seconds the app
    takes to install what a job published. ``path`` is the graph store's
    root in the owner's home, and ``checkpoint`` the directory there that
    holds the served generation, which only the owner can read.
    ``project_copy`` is where every member reads the project's copy of the
    graph, which leaves out what an Observer may not see: the newest
    ``checkpoint-<generation>-v<allowlist version>-<id>`` directory there,
    built when a job ends and shortly after the app serves an edit.
    ``checkpoint_id``, ``published_at``, ``graph_model`` and the counts per
    label and relationship type come from the served checkpoint's
    publication manifest; the counts cover the labels and types of the
    project's copy. 503 when the app serves no graph.
    """
    return _served(request)


@router.get("/graph/history")
def get_graph_history(request: Request) -> dict[str, Any]:
    """The generations of the ontology graph a restore can publish again,
    newest first: each accepted, retired or lost generation whose checkpoint
    directory is in the graph store's root.

    Each has its ``checkpoint_id``, ``generation``, ``epoch`` (a restore
    starts the next one), ``state``, ``accepted_at`` and ``origin`` (what a
    restored generation was restored from, else ``null``); ``head`` marks the
    newest accepted one. Retention keeps the last five generations, every
    generation younger than an hour and the last of each of the previous
    seven days; a retired one is listed until its directory is deleted. A
    lost one was found missing or damaged by an earlier restore, and is
    restored only if what is left of it verifies. 503 when the app serves no
    graph.
    """
    lineage = _service(request).lineage
    present = set(lineage.files.checkpoint_ids())
    head = history.head(lineage.store)
    rows = [
        row
        for row in history.rows(lineage.store)
        if row["state"] in RESTORABLE and row["generation"] and row["id"] in present
    ]
    rows.sort(key=lambda row: (row["epoch"], row["generation"]), reverse=True)
    return {
        "generations": [
            {
                "checkpoint_id": row["id"],
                "generation": row["generation"],
                "epoch": row["epoch"],
                "state": row["state"],
                "accepted_at": row["accepted_at"].isoformat(),
                "origin": row["origin"],
                "head": row["id"] == head.id,
            }
            for row in rows
        ]
    }


@router.post("/graph/restore")
def restore_graph(request: Request, body: RestoreRequest) -> dict[str, Any]:
    """Publish an earlier generation of the ontology graph again, as the next
    generation, and serve it.

    The generation is named by its ``checkpoint_id`` in the history (GET
    /api/graph/history); its directory must still be in the graph store's
    root, as retention left it or as a copy put back there under its
    ``checkpoint-<id>`` name. It is verified against the manifest digest the
    history recorded, published under the writer's lease as the generation
    after the current head and the first of a new epoch, and served; the
    generation it replaces stays in the history and can be restored in turn.
    The vectors are reconciled with it in the background, and a job checks
    them against it when it starts.

    Returns the new generation's ``checkpoint_id``, ``generation`` and
    ``epoch``, and the ``restored_from`` id and ``restored_generation``. 404
    when the history has no accepted, retired or lost generation of that id,
    or its directory is not in the store root; 409 when the directory does
    not verify, or this build cannot read its graph model, relate version or
    store format; 423 while a job holds the lease; 503 when the app serves
    no graph.
    """
    service = _service(request)
    graph_binding.refuse_if_held(request)
    logger.info(
        "%s restores checkpoint %s",
        current_caller(request).username,
        body.checkpoint_id,
    )
    try:
        restored = service.restore(body.checkpoint_id)
    except CheckpointMissingError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (CheckpointError, UnknownCheckpointError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    source = history.row(body.checkpoint_id)
    return {
        "checkpoint_id": restored.id,
        "generation": restored.generation,
        "epoch": restored.epoch,
        "restored_from": body.checkpoint_id,
        "restored_generation": source["generation"] if source else None,
    }


_copies_made = threading.Lock()


def _is_owner(request: Request) -> bool:
    owner = app_owner()
    return owner is not None and current_caller(request).username == owner


def _reads_graph(request: Request) -> bool:
    """Whether the caller's statements may read the served graph: the
    system's owner's, and those the chat agent runs for a member."""
    return _is_owner(request) or by_agent(request)


def _copies(request: Request) -> cypher_query.CopyReaders:
    state = request.app.state
    with _copies_made:
        copies = getattr(state, "cypher_copies", None)
        if copies is None:
            copies = state.cypher_copies = cypher_query.CopyReaders()
    return copies


@router.get("/graph/stores")
def get_graph_stores(request: Request) -> dict[str, Any]:
    """What the caller's Cypher statements read (POST /api/graph/query):
    a Data owner's or the system owner's, 403 for any other member.

    ``owner`` is whether the caller is the system's owner, the member the
    app runs as. ``stores`` lists what they may read, the default first:
    for the owner ``graph``, the generation the app serves, then ``copy``;
    for a Data owner who is not, ``copy`` only, the project's copy of the
    newest generation that has one. Each has its ``generation`` and
    ``checkpoint_id``, ``null`` for a copy not built yet.
    """
    stores = []
    owner = _is_owner(request)
    if owner:
        with _service(request).reading() as view:
            stores.append(
                {
                    "store": cypher_query.GRAPH,
                    "generation": view.head.generation,
                    "checkpoint_id": view.head.id,
                }
            )
    try:
        copy = _copies(request).find()
        stores.append(
            {
                "store": cypher_query.COPY,
                "generation": copy.head.generation,
                "checkpoint_id": copy.head.id,
            }
        )
    except reader.GraphNotPublishedError:
        stores.append(
            {"store": cypher_query.COPY, "generation": None, "checkpoint_id": None}
        )
    return {"owner": owner, "stores": stores}


@router.post("/graph/query")
def query_graph(request: Request, body: CypherQuery) -> dict[str, Any]:
    """Run one Cypher statement that reads, and return its rows: for a
    Data owner and for the system's owner, whatever their role.

    The system's owner reads the generation the app serves (``graph``) or
    the project's copy (``copy``), by default the first; a Data owner who
    is not, the project's copy, which leaves out what an Observer may not
    see. The system's chat agent reads both as the owner does, for any
    member who may chat.
    Nothing is written: both are opened read-only, and relate refuses a
    statement that writes.

    The statement and the reading of its rows run for at most 10 s.
    ``rows`` holds at most ``limit`` rows, each a list of values in the
    order of ``columns``: a node as its ``labels`` and ``properties``, a
    relationship as its ``type`` and ``properties``, a path as its
    ``nodes`` and ``relationships``. ``truncated`` says that rows were left
    out, or a value whose JSON is longer than 4,096 characters was cut, or
    the rows stopped before the columns and rows, as JSON, passed 2 MiB.
    ``store``, ``generation`` and ``checkpoint_id`` say what was read,
    ``ms`` how long the statement took.

    The statement runs with ``LIMIT <limit + 1>`` appended, which stops
    relate at the rows asked for; one that ends with a ``LIMIT`` of its
    own runs as written when that is at most ``limit``. Either runs only
    when relate's plan of it shows that ``LIMIT`` capping all of its rows.

    400 with relate's message for a statement it refuses or fails, for
    ``LOAD CSV`` and for a call of a procedure other than those that read
    the graph (``db.labels``, ``db.propertyKeys``,
    ``db.relationshipTypes``, ``db.schema.*``, ``db.index.fulltext.*``,
    ``db.index.vector.*``, ``db.info``, ``db.ping``, ``dbms.components``,
    ``dbms.info``), wherever they are in the statement, and for ``CALL``
    followed by any other dotted name, or by a name and ``(``; a comment or
    a string literal is not read. 400 too for a statement relate cannot
    take the appended ``LIMIT`` after, such as one with a ``LIMIT`` of its
    own above ``limit`` or a procedure call without ``YIELD``, and for a
    ``UNION`` of the statement's own branches outside a subquery, the last
    of which alone the appended ``LIMIT`` caps. 403 for a member who is
    neither a Data owner nor the system's owner, and for ``graph`` from any
    member but the owner; 408 past the time limit; 409
    before a job has built the project's copy; 429 while the pod runs two
    statements, or one on the graph store; 503 when the app serves no
    graph.
    """
    store = body.store or (
        cypher_query.GRAPH if _reads_graph(request) else cypher_query.COPY
    )
    if store == cypher_query.GRAPH and not _reads_graph(request):
        raise HTTPException(
            status_code=403,
            detail=(
                "Only the system's owner queries the graph store; other members "
                "query the project's copy"
            ),
        )
    try:
        statement = cypher_query.check(body.query)
    except cypher_query.Refused as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    def work(db: relate.Connection) -> cypher_query.Answer:
        return cypher_query.run(db, statement, body.parameters, body.limit)

    try:
        with cypher_query.slot(store):
            if store == cypher_query.GRAPH:
                with _service(request).reading() as view:
                    answer = view.call(work)
                    head = view.head
            else:
                with _copies(request).reading() as (copy, snapshot):
                    answer = snapshot.call(work)
                    head = copy.head
    except cypher_query.Refused as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cypher_query.Busy as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except cypher_query.TimedOut as exc:
        raise HTTPException(
            status_code=408,
            detail=f"The statement ran past {cypher_query.TIMEOUT_SECONDS:g} s "
            f"and was stopped: {exc}",
        ) from exc
    except reader.GraphNotPublishedError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"The project's copy of the graph is not built yet: {exc}",
        ) from exc
    except relate.Error as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "store": store,
        "generation": head.generation,
        "checkpoint_id": head.id,
        "columns": answer.columns,
        "rows": answer.rows,
        "truncated": answer.truncated,
        "ms": answer.ms,
    }
