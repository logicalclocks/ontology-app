# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The context files of the system's chat agent (HWORKS-3744): read by
every member, written by those who edit the ontology, a policy by a Data
owner alone (:mod:`auto_ontology.dal.context`)."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from auto_ontology.dal import context
from auto_ontology.server.agent_changes import held
from auto_ontology.server.authz import by_agent, current_caller
from auto_ontology.server.context import review, tree
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.store import outline

logger = logging.getLogger(__name__)

router = APIRouter()


class ContextWrite(BaseModel):
    path: str = Field(min_length=1, max_length=200)
    body: str = Field(max_length=context.MAX_CHARS)
    #: Refuse to replace a file.
    create: bool = False
    #: When the file the body was made from was last written: its ``modified``,
    #: or ``created`` when nobody changed it.
    base: datetime | None = None


def may_write(request: Request, path: str) -> str:
    """The kind of the file at ``path``, which the caller may write. Raises
    422 for a path no context file has, and 403 for a policy from a member
    who is not a Data owner."""
    try:
        kind = context.kind_of(path)
    except context.Refused as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if kind == context.POLICY and current_caller(request).role != "admin":
        raise HTTPException(
            status_code=403, detail="Only a Data owner of the project writes a policy"
        )
    return kind


def unwritten(path: str) -> str:
    """What the chat agent follows for the file at ``path`` while there is
    none: the default ``AGENTS.md``, and nothing for any other."""
    return outline.DEFAULT_AGENTS if path == context.AGENTS else ""


def _by_a_member(request: Request) -> None:
    if by_agent(request):
        raise HTTPException(
            status_code=403,
            detail="The chat agent changes a context file through /api/agent/context",
        )


@router.get("/context")
def list_context() -> dict[str, Any]:
    """Every context file without its body, by path: ``path``, ``kind``
    (``agents``, ``skill``, ``policy`` or ``guide``), ``size`` in characters
    and who created and last changed it, when."""
    return {"data": context.files()}


def _agent() -> review.Agent | None:
    """The system's chat agent as the Hopsworks agent SDK reads it; ``None``
    before the agent has said which deployment it is."""
    from auto_ontology.agent import link
    from auto_ontology.hopsworks.client import login
    from auto_ontology.hopsworks.config import system_directory

    deployment = link.read_agent(system_directory())
    if deployment is None:
        return None
    return login().get_agent_serving().get_agent(deployment)


@router.get("/context/review")
def review_context(
    limit: int = Query(default=review.LIMIT, ge=1, le=200),
) -> dict[str, Any]:
    """What the chat agent's answers that members marked wrong drew on: the
    newest ``limit`` negative verdicts, ``items`` the metrics and context
    files their turns used, the most used first, each with ``negative``, how
    many, and up to three of the questions; ``general`` the turns answered
    from the model's general knowledge, with the question and the member's
    note; ``unread`` the verdicts whose trace was not read, gone or past the
    review's 20 s. Read from the agent's feedback and traces in Hopsworks.
    404 when the system has no chat agent yet, 502 when Hopsworks does not
    answer for its feedback."""
    try:
        agent = _agent()
        found = None if agent is None else review.review(agent, limit=limit)
    except Exception as exc:
        logger.exception("The chat agent's feedback could not be read")
        raise HTTPException(
            status_code=502,
            detail="Hopsworks did not answer for the chat agent's feedback",
        ) from exc
    if found is None:
        raise HTTPException(status_code=404, detail="The system has no chat agent yet")
    return {"data": found}


@router.get("/context/tree")
def context_tree() -> dict[str, Any]:
    """The files the chat agent reads beside the graph, as the newest
    project copy holds them: ``generation``, that copy's, and ``files``, each
    with its ``path`` under ``context/`` (the context files, a default
    ``AGENTS.md`` and the business rules of the documents read as policies)
    or ``views/`` (the ontology as Markdown) and ``size`` in bytes. No
    generation and no files before such a copy is built."""
    return {"data": tree.listing()}


@router.get("/context/tree/file")
def context_tree_file(
    path: str = Query(min_length=1, max_length=300),
) -> dict[str, Any]:
    """The ``body`` of the file at ``path`` of :func:`context_tree`, as the
    chat agent reads it, and the ``generation`` of the copy it was read from,
    which may be newer than the one listed. 422 for a path outside
    ``context/`` and ``views/``, 404 when the newest copy has no such file."""
    try:
        found = tree.read(path)
    except tree.Refused as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if found is None:
        raise HTTPException(status_code=404, detail=f"No file {path}")
    return {"data": {"path": path, **found}}


@router.get("/context/file")
def read_context(
    request: Request, path: str = Query(min_length=1, max_length=200)
) -> dict[str, Any]:
    """The context file at ``path`` with its ``body``. 404 when there is none.
    For the chat agent, an ``AGENTS.md`` nobody wrote is the default it
    follows, with no ``created``, and ``waiting`` is what the newest change
    that waits for the member's confirmation makes of the file: its ``body``,
    ``null`` to delete it. A file only such a change makes has no ``created``
    either."""
    found = context.read(path)
    change = (
        held.changes.waiting_file(path, current_caller(request).username)
        if by_agent(request)
        else None
    )
    default = unwritten(path) if by_agent(request) else ""
    if found is None and change is None and not default:
        raise HTTPException(status_code=404, detail=f"No context file {path}")
    found = found or {"path": path, "body": default, "created": None, "modified": None}
    if change is not None:
        found = {**found, "waiting": {"body": change.body}}
    return {"data": found}


@router.post("/context/file")
def write_context(request: Request, body: ContextWrite) -> dict[str, Any]:
    """Make ``body`` the context file at ``path``, created when there is
    none, in a new generation of the ontology; every project copy built from
    it holds the file. ``path`` is ``AGENTS.md``, ``skills/<name>/SKILL.md``,
    ``skills/<name>/references/<file>.md``, ``policies/<file>.md`` or
    ``guides/<file>.md``, in lower case. A ``SKILL.md`` starts with front
    matter naming the skill and saying when it is used. 422 for another path
    or such a ``SKILL.md`` without it; 403 for a policy from a member who is
    not a Data owner; 409, with nothing written, when ``create`` is set and
    there is such a file, or when the file was written after ``base``."""
    _by_a_member(request)
    may_write(request, body.path)
    try:
        written = context.write(
            body.path,
            body.body,
            by=resolve_internal_user(request, required=False),
            create=body.create,
            base=body.base,
        )
    except context.Changed as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except context.Refused as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"data": written}


@router.delete("/context/file")
def delete_context(
    request: Request,
    path: str = Query(min_length=1, max_length=200),
    base: datetime | None = Query(default=None),
) -> dict[str, Any]:
    """Delete the context file at ``path`` in a new generation. 404 when
    there is none; 403 for a policy from a member who is not a Data owner;
    409, with nothing deleted, when the file was written after ``base``, when
    the caller read it."""
    _by_a_member(request)
    may_write(request, path)
    try:
        deleted = context.delete(path, base=base)
    except context.Changed as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"No context file {path}")
    return {"data": {"path": path}}
