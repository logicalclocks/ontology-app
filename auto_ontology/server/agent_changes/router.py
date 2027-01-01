# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The context files the chat agent writes for a member, and the member's
word on the changes it only proposes (:mod:`.held`).

The agent writes a guide at once. ``AGENTS.md``, a skill or a policy, and a
rule of a policy document (:mod:`auto_ontology.server.agent_operations`),
wait: the member is shown the difference, on ``#/change/<id>`` of the UI, and
confirms or discards it.
"""

from __future__ import annotations

import difflib
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field, model_validator

from auto_ontology.dal import context
from auto_ontology.server import graph_binding
from auto_ontology.server.agent_changes import held
from auto_ontology.server.agent_operations import router as operations
from auto_ontology.server.authz import current_caller
from auto_ontology.server.context.router import may_write, unwritten
from auto_ontology.store import provenance

router = APIRouter()

#: Lines shown around each difference.
AROUND = 3


class AgentFile(BaseModel):
    path: str = Field(min_length=1, max_length=200)
    #: The whole file; ``None`` deletes it.
    body: str | None = Field(default=None, max_length=context.MAX_CHARS)
    #: When the file ``body`` was made from was last written; ``None`` for a
    #: new one.
    base: datetime | None = None

    @model_validator(mode="after")
    def _is_read_before_it_is_deleted(self) -> AgentFile:
        if self.body is None and self.base is None:
            raise ValueError("a file is read before it is deleted: give its base")
        return self


def _make(file: held.FileChange, by: str) -> tuple[str, dict[str, Any] | None]:
    """Make the change of ``file`` in the write bound now: what was done,
    and the file written."""
    if file.body is None:
        context.refuse_changed(file.path, base=file.base)
        context.delete(file.path)
        return f"Deleted the context file {file.path}", None
    written = context.write(
        file.path, file.body, by=by, create=file.base is None, base=file.base
    )
    return f"Wrote the context file {file.path}", written


@router.post("/agent/context")
def write_agent_file(
    request: Request,
    body: AgentFile,
    after: str | None = Query(default=None, max_length=64),
) -> dict[str, Any]:
    """Make ``body`` the context file at ``path`` for the member the chat
    agent asks for, or delete the file when ``body`` is ``null``. ``base`` is
    when the file it was made from was last written, ``null`` for a new one.

    A guide is written at once: ``done``, and ``modified``, when it was
    written. ``AGENTS.md``, a file of a skill or a policy is not: ``waiting``
    is the id of the change that ``POST /api/agent/changes/{id}/confirm``
    makes, together with what the change ``after`` held, and ``changes`` what
    it would do.

    422 for a path or a body no context file has, or a body the file has
    already; 403 for a policy from a member who is not a Data owner; 409 when
    there is such a file and no ``base``, or it was written after it."""
    kind = may_write(request, body.path)
    member = current_caller(request).username
    file = held.FileChange(body.path, body.body, body.base)
    try:
        if kind not in context.FOLLOWED:
            with graph_binding.writing(request):
                done, written = _make(file, member)
            modified = written and (written["modified"] or written["created"])
            return {"data": {"done": [done], "modified": modified}}
        if body.body is not None:
            context.check(body.path, body.body)
        with graph_binding.reading(request):
            context.refuse_changed(body.path, create=body.base is None, base=body.base)
            now = context.read(body.path)
        if now is not None and now["body"] == body.body:
            raise context.Refused(f"{body.path} holds that already")
        change = held.changes.propose(member, file=file, after=after)
    except context.Changed as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (context.Refused, held.TooMany) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"data": {"waiting": change.id, "changes": change.would()}}


def difference(before: str, after: str) -> list[dict[str, Any]]:
    """What makes ``after`` of ``before``, line by line: ``op`` is ``added``,
    ``removed``, ``same`` for the :data:`AROUND` lines beside those, or
    ``skipped`` for the others, whose ``count`` it gives."""
    old, new = before.splitlines(), after.splitlines()
    found: list[dict[str, Any]] = []
    seen = 0
    for group in difflib.SequenceMatcher(None, old, new).get_grouped_opcodes(AROUND):
        if group[0][1] > seen:
            found.append({"op": "skipped", "text": "", "count": group[0][1] - seen})
        for op, a, b, c, d in group:
            if op == "equal":
                found += ({"op": "same", "text": line} for line in old[a:b])
                continue
            found += ({"op": "removed", "text": line} for line in old[a:b])
            found += ({"op": "added", "text": line} for line in new[c:d])
        seen = group[-1][2]
    if found and seen < len(old):
        found.append({"op": "skipped", "text": "", "count": len(old) - seen})
    return found


def _file_shown(file: held.FileChange) -> dict[str, Any]:
    """``file`` against the graph bound now, or what the agent follows while
    there is none; ``changed`` when somebody wrote it since the agent read it."""
    now = context.read(file.path)
    default = unwritten(file.path)
    try:
        context.refuse_changed(file.path, create=file.base is None, base=file.base)
        changed = False
    except context.Changed:
        changed = True
    return {
        "path": file.path,
        "action": "delete"
        if file.body is None
        else "create"
        if file.base is None and not default
        else "replace",
        "changed": changed,
        "lines": difference(
            now["body"] if now else default,
            default if file.body is None else file.body,
        ),
    }


def _shown(change: held.Change) -> dict[str, Any]:
    return {
        "data": {
            "id": change.id,
            "state": change.state,
            "files": [_file_shown(file) for file in change.files],
            "operations": operations.shown(change.operations)
            if change.operations
            else [],
            "done": change.done,
            "skipped": change.skipped,
            "generation": change.generation,
        }
    }


def _refusal(exc: held.Gone | held.Decided) -> HTTPException:
    status = 404 if isinstance(exc, held.Gone) else 409
    return HTTPException(status_code=status, detail=str(exc))


@router.get("/agent/changes/{change_id}")
def read_change(request: Request, change_id: str) -> dict[str, Any]:
    """A change the chat agent proposed for the caller, against the ontology
    as it is now. ``state`` is ``waiting``, ``applying``, ``applied``,
    ``unchanged``, when it was confirmed and the ontology allowed none of it,
    or ``discarded``; ``files`` each with its ``path``, ``action`` (``create``,
    ``replace`` or ``delete``), the ``lines`` that differ and whether it
    ``changed`` since the agent read it, which refuses the change;
    ``operations`` each with its ``summary``, the ``lines`` it is about, the
    paths of the ``documents`` whose rules those are, whether it
    ``restores`` a rejected rule, and whether what it is about ``changed``.
    Of a confirmed one, ``done``, ``skipped`` and ``generation`` as
    ``POST /api/agent/operations`` gives them. 404 when there is none, it was
    another member's, or it is not held any more."""
    try:
        return _shown(held.changes.get(change_id, current_caller(request).username))
    except held.Gone as exc:
        raise _refusal(exc) from exc


@router.post("/agent/changes/{change_id}/confirm")
def confirm_change(request: Request, change_id: str) -> dict[str, Any]:
    """Make the change ``change_id``, all of it in one write of the ontology,
    as the member it was proposed for, with the role they have now. Answers
    as ``GET /api/agent/changes/{id}``. 404 as there; 409, with nothing
    written, when it was confirmed or discarded before, or a file changed
    since the agent read it; 422 when an object of the graph did; 403 when
    the member may not make it. A change that could not be made waits
    still."""
    caller = current_caller(request)
    try:
        change = held.changes.claim(change_id, caller.username)
    except (held.Gone, held.Decided) as exc:
        raise _refusal(exc) from exc
    try:
        done: list[str] = []
        skipped: list[dict[str, str]] = []
        with (
            graph_binding.writing(request) as writing,
            provenance.source(provenance.Source.PERSON, graph_binding.AGENT_REF),
        ):
            for file in change.files:
                may_write(request, file.path)
                done.append(_make(file, caller.username)[0])
            if change.operations is not None:
                made, skipped = operations.write(
                    change.operations,
                    by=caller.username,
                    owner=caller.role == "admin",
                )
                done += made
    except BaseException as exc:
        held.changes.release(change)
        if isinstance(exc, context.Changed):
            raise HTTPException(
                status_code=409,
                detail="A file of this change was written since the agent read it. "
                "Nothing was changed: ask the agent again.",
            ) from exc
        raise
    generation = writing.head.generation if writing is not None and done else None
    return _shown(
        held.changes.applied(change, done=done, skipped=skipped, generation=generation)
    )


@router.delete("/agent/changes/{change_id}")
def discard_change(request: Request, change_id: str) -> dict[str, Any]:
    """Discard the change ``change_id``, which writes nothing. Answers as
    ``GET /api/agent/changes/{id}``. 404 as there; 409 when it was confirmed
    or discarded before."""
    try:
        change = held.changes.discard(change_id, current_caller(request).username)
    except (held.Gone, held.Decided) as exc:
        raise _refusal(exc) from exc
    return _shown(change)
