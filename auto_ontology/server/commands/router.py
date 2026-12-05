# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A member's text commands in the Taxonomy and Processes views: proposed,
then applied on confirmation, each kept in the member's history of the view
(HWORKS-3744)."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from auto_ontology.dal import command_history as history
from auto_ontology.server import graph_binding
from auto_ontology.server.commands import apply as applying
from auto_ontology.server.commands import interpret as interpreting
from auto_ontology.server.commands.operations import Tab
from auto_ontology.server.commands.previews import GONE, Gone, Preview, Previews
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.server.pagination import MAX_PAGE_SIZE, SKIP_QUERY
from auto_ontology.store import context

router = APIRouter()
_previews_made = threading.Lock()

TAB_QUERY = Query(description="The view: taxonomy or processes.")


class CommandRequest(BaseModel):
    tab: Tab
    command: str = Field(min_length=1, max_length=2000)
    process_id: str | None = Field(
        default=None, description="The process open in the Processes view."
    )


class ApplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tab: Tab
    preview: str = Field(
        min_length=1,
        max_length=64,
        description="The id of the preview, from POST /api/commands/interpret.",
    )


class OperationSummary(BaseModel):
    op: str
    summary: str
    count: int


class SkippedOperation(BaseModel):
    summary: str
    reason: str


class HistoryEntry(BaseModel):
    """A command of the member's history of a view, with what became of it."""

    id: str
    tab: Tab
    command: str
    answer: str
    operations: list[OperationSummary]
    count: int = Field(description="Objects the preview changes in all.")
    preview: str | None = Field(
        description="What Apply and Cancel name, while the entry is proposed."
    )
    state: Literal["proposed", "applied", "cancelled", "refused", "stale", "expired"]
    generation: int | None = Field(
        description="The generation of the graph an apply was published in."
    )
    done: list[str]
    skipped: list[SkippedOperation]
    reason: str | None = Field(
        description="Why it was refused, stale or expired, as the member was told."
    )
    created_at: datetime
    decided_at: datetime | None


class HistoryPage(BaseModel):
    data: list[HistoryEntry]
    count: int
    total: int


class InterpretResponse(BaseModel):
    answer: str
    preview: str | None
    operations: list[dict[str, Any]]
    count: int
    entry: HistoryEntry


class Cleared(BaseModel):
    deleted: int


class ClearResponse(BaseModel):
    data: Cleared


def _previews(request: Request) -> Previews:
    state = request.app.state
    with _previews_made:
        previews = getattr(state, "command_previews", None)
        if previews is None:
            previews = state.command_previews = Previews()
    return previews


def _system(request: Request) -> str:
    service = getattr(request.app.state, "graph", None)
    return service.lineage.system if service is not None else ""


def _entry(row: dict[str, Any], held: set[str]) -> HistoryEntry:
    """``row`` as the member reads it: a proposed entry whose preview the
    app no longer holds is expired."""
    state, reason = row["state"], row["reason"]
    if state == history.PROPOSED and row["preview"] not in held:
        state, reason = history.EXPIRED, GONE
    outcome = row["outcome"] or {}
    return HistoryEntry(
        id=row["id"],
        tab=row["tab"],
        command=row["command"],
        answer=row["answer"],
        operations=row["operations"] or [],
        count=row["objects"],
        preview=row["preview"] if state == history.PROPOSED else None,
        state=state,
        generation=row["generation"],
        done=outcome.get("done", []),
        skipped=outcome.get("skipped", []),
        reason=reason,
        created_at=row["created_at"],
        decided_at=row["decided_at"],
    )


@router.post("/commands/interpret", response_model=InterpretResponse)
def interpret_command(request: Request, body: CommandRequest) -> InterpretResponse:
    """Propose what a command asks of the Taxonomy or the Processes view,
    without writing anything to the ontology.

    The system's strong model maps ``command`` to operations of the view's
    closed set, given the names and states of what the view shows; the
    names are resolved to ids against the graph. ``answer`` is the chat's
    reply; ``operations`` the preview, each with its ``summary``, what it
    changes (``targets``) and ``count``, empty when the command asks for
    something outside the set, the model did not answer, a name matches
    nothing or several objects, which ``answer`` says with the candidates,
    or the Processes view has no process yet. ``count`` is the objects
    changed in all, each once, a step whose number changes among them, at
    most 200. ``preview`` is the id that ``POST /api/commands/apply`` takes,
    ``null`` without operations: the app holds the preview for the caller
    and the view for 15 minutes.

    ``entry`` is the command as the caller's history of the view keeps it
    (``GET /api/commands/history``): ``proposed`` with its preview,
    ``refused`` without one.

    Taxonomy: add_edge, remove_edge (IS_A or PART_OF between two Terms),
    certify and reject a Term or an edge, certify_all and reject_all the
    statements shown that nobody decided. Processes: rename_role,
    edit_text of a process or a step, certify and reject a process, step,
    role or rule, certify_all and reject_all in a process or everywhere,
    add_step, remove_step, move_step, link_steps and unlink_steps (a NEXT
    from one step to another), add_rule, edit_rule and remove_rule.
    """
    member = resolve_internal_user(request, required=False)
    system = _system(request)
    plan = interpreting.interpret(body.tab, body.command, selected=body.process_id)
    preview = None
    if plan.operations:
        preview = _previews(request).keep(
            Preview(
                member=member,
                system=system,
                tab=body.tab,
                command=body.command,
                operations=tuple(plan.operations),
            )
        )
    row = history.record(
        username=member or "",
        system=system,
        tab=body.tab,
        command=body.command,
        answer=plan.answer,
        operations=[
            {"op": op.op, "summary": op.summary, "count": op.count}
            for op in plan.operations
        ],
        objects=plan.count,
        preview=preview,
    )
    return InterpretResponse(
        answer=plan.answer,
        preview=preview,
        operations=[
            operation.model_dump(exclude={"checks"}) for operation in plan.operations
        ],
        count=plan.count,
        entry=_entry(row, {preview} if preview else set()),
    )


@router.post("/commands/apply")
def apply_command(request: Request, body: ApplyRequest) -> dict[str, Any]:
    """Write the operations of the preview ``preview`` of
    ``POST /api/commands/interpret`` as the caller, in one write of the
    ontology, published once.

    Only a preview the app holds is written, one made for the caller in
    the view ``tab``: 409 for any other id, an expired one (after 15
    minutes), a cancelled one or one made before the app restarted, and the
    answer says to ask again. Each object the preview read is checked first,
    a process's steps in their order among them: 409 when one changed
    since, and nothing is written. An operation the graph no longer allows,
    such as an IS_A or a PART_OF that would close a cycle, added or
    certified again after a rejection, is skipped with its reason. ``done``
    lists the summaries of the operations written, ``skipped`` the others
    with the reason. What a command adds, renames or rewrites is certified
    as the caller's; removing what a document states rejects it, so the
    document does not state it again; removing what a person added deletes
    it. A preview is written once. 422 above 200 objects changed; 423 while
    a job holds the ontology, and the preview can be applied again later.

    The caller's history of the view keeps what became of the command:
    ``applied`` with the generation the write was published in once it is
    accepted, ``expired`` for an id the app does not hold, ``stale`` for a
    409 on a changed object, ``refused`` for a 422; after a 423 it stays
    ``proposed``.
    """
    previews = _previews(request)
    member = resolve_internal_user(request, required=False)
    thread = {"username": member or "", "system": _system(request), "tab": body.tab}
    try:
        preview = previews.get(
            body.preview, member=member, system=thread["system"], tab=body.tab
        )
    except Gone as exc:
        history.settle(body.preview, state=history.EXPIRED, reason=str(exc), **thread)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    try:
        outcome = applying.apply(
            preview.tab, preview.command, preview.operations, by=member
        )
    except applying.Refused as exc:
        previews.drop(body.preview)
        history.settle(body.preview, state=history.REFUSED, reason=str(exc), **thread)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except applying.Stale as exc:
        previews.drop(body.preview)
        history.settle(body.preview, state=history.STALE, reason=str(exc), **thread)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    previews.drop(body.preview)

    def applied() -> None:
        head = context.bound_head() if outcome.done else None
        history.settle(
            body.preview,
            state=history.APPLIED,
            generation=None if head is None else head.generation,
            outcome={"done": outcome.done, "skipped": outcome.skipped},
            **thread,
        )

    graph_binding.after_commit(applied)
    return {"data": {"done": outcome.done, "skipped": outcome.skipped}}


@router.post("/commands/cancel")
def cancel_command(request: Request, body: ApplyRequest) -> dict[str, Any]:
    """Drop the preview ``preview`` of ``POST /api/commands/interpret``
    without writing anything, and keep it ``cancelled`` in the caller's
    history of the view ``tab``. 409 when the app does not hold it for the
    caller and the view, as for an apply: the entry is then ``expired``."""
    previews = _previews(request)
    member = resolve_internal_user(request, required=False)
    thread = {"username": member or "", "system": _system(request), "tab": body.tab}
    try:
        previews.get(body.preview, member=member, system=thread["system"], tab=body.tab)
    except Gone as exc:
        history.settle(body.preview, state=history.EXPIRED, reason=str(exc), **thread)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    previews.drop(body.preview)
    history.settle(body.preview, state=history.CANCELLED, **thread)
    return {"data": {"cancelled": True}}


@router.get("/commands/history", response_model=HistoryPage)
def command_history(
    request: Request,
    tab: Tab = TAB_QUERY,
    skip: int = SKIP_QUERY,
    limit: int = Query(default=50, ge=1, le=MAX_PAGE_SIZE, description="Page size."),
) -> HistoryPage:
    """One page of the caller's own commands in the view ``tab``, newest
    first, each with the chat's answer, the summaries of the operations its
    preview showed and what became of it: ``proposed`` (``preview`` names
    it for Apply and Cancel), ``applied`` with ``generation``, ``done`` and
    ``skipped``, ``cancelled``, ``refused``, ``stale`` or ``expired`` with
    ``reason``. A preview is held for 15 minutes and not across a restart of
    the app; a proposed entry whose preview is not held any more is
    ``expired``. The newest 200 entries of a member's view are kept.
    ``total`` counts them."""
    member = resolve_internal_user(request, required=False)
    system = _system(request)
    held = _previews(request).held(member=member, system=system, tab=tab)
    rows = history.entries(member or "", system, tab, skip=skip, limit=limit)
    return HistoryPage(
        data=[_entry(row, held) for row in rows],
        count=len(rows),
        total=history.count_entries(member or "", system, tab),
    )


@router.delete("/commands/history", response_model=ClearResponse)
def clear_command_history(request: Request, tab: Tab = TAB_QUERY) -> ClearResponse:
    """Delete the caller's own commands in the view ``tab``, and drop the
    previews held for them: none of them can be applied after. ``deleted``
    counts the entries."""
    member = resolve_internal_user(request, required=False)
    system = _system(request)
    _previews(request).drop_thread(member=member, system=system, tab=tab)
    return ClearResponse(data=Cleared(deleted=history.clear(member or "", system, tab)))
