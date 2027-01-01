# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A member's text commands in the Taxonomy and Processes views and on the
Terms and Analysis pages: proposed, then applied on confirmation, each kept
in the member's history of the view (HWORKS-3744)."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from auto_ontology.dal import command_history as history
from auto_ontology.server import graph_binding
from auto_ontology.server.commands import apply as applying
from auto_ontology.server.commands import interpret as interpreting
from auto_ontology.server.authz import current_caller, has_permission
from auto_ontology.server.commands.operations import ANALYSIS, Tab
from auto_ontology.server.commands.previews import (
    GONE,
    Applying,
    Gone,
    Preview,
    Previews,
)
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.server.pagination import MAX_PAGE_SIZE, SKIP_QUERY
from auto_ontology.store import history as graph_history
from auto_ontology.store.serving import Write

logger = logging.getLogger(__name__)

router = APIRouter()
_previews_made = threading.Lock()

TAB_QUERY = Query(description="The view: taxonomy, processes, terms or analysis.")
#: What deciding a suggested question takes on the Analysis page's own
#: routes, and so in its commands.
ANALYSIS_PERMISSION = "analysis:manage"

#: What an entry reads when its apply's write was made and the app stopped,
#: or failed, before it recorded whether the graph accepted it.
UNKNOWN = "unknown"
UNKNOWN_REASON = (
    "The app stopped before it recorded the outcome: look at the view before "
    "asking again."
)


class CommandRequest(BaseModel):
    tab: Tab
    command: str = Field(min_length=1, max_length=2000)
    process_id: str | None = Field(
        default=None, description="The process open in the Processes view."
    )
    request_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="An id the client gives the command while it is read, "
        "which POST /api/commands/stop names.",
    )


class StopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tab: Tab
    request_id: str = Field(min_length=1, max_length=64)


class Stopped(BaseModel):
    stopped: bool


class StopResponse(BaseModel):
    data: Stopped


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
    text: str | None = Field(
        default=None,
        description="The whole new name or text the operation writes, which "
        "``summary`` cuts short.",
    )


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
    state: Literal[
        "proposed",
        "applying",
        "applied",
        "unknown",
        "cancelled",
        "refused",
        "stale",
        "expired",
    ]
    generation: int | None = Field(
        description="The generation of the graph an apply was published in."
    )
    done: list[str]
    skipped: list[SkippedOperation]
    reason: str | None = Field(
        description="Why it was refused, stale, expired or unknown, as the "
        "member was told."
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


#: What the entry of a command stopped while it was read says.
STOPPED = "Stopped while it was being read: nothing was changed."
#: What became of an earlier command's changes, as the next command's
#: interpretation reads it, by the state of its entry.
_OUTCOMES = {
    history.PROPOSED: "shown, not applied yet",
    history.APPLYING: "being applied",
    history.APPLIED: "applied",
    "unknown": "unknown: the view shows whether they were made",
    history.CANCELLED: "cancelled, not made",
    history.REFUSED: "refused, not made",
    history.STALE: "not made: something they read had changed",
    history.EXPIRED: "expired, not made",
}


@dataclass
class _Reading:
    member: str | None
    system: str
    tab: str
    command: str
    stopped: bool = False


class Readings:
    """The commands this process is reading, by the id their client gave
    each, which a Stop names; safe to share between threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: dict[str, _Reading] = {}

    def start(self, request_id: str, reading: _Reading) -> None:
        """Hold ``reading``; 409 when the id is held already."""
        with self._lock:
            if request_id in self._held:
                raise HTTPException(
                    status_code=409, detail="A command with this id is being read"
                )
            self._held[request_id] = reading

    def end(self, request_id: str) -> bool:
        """Let go of the reading; whether it was not stopped."""
        with self._lock:
            reading = self._held.pop(request_id, None)
        return reading is not None and not reading.stopped

    def stop(self, request_id: str, member: str | None) -> _Reading | None:
        """Stop the member's reading under the id: the reading, or ``None``
        when the id names none being read, or one already stopped. 403 for
        another member's."""
        with self._lock:
            reading = self._held.get(request_id)
            if reading is None or reading.stopped:
                return None
            if reading.member != member:
                raise HTTPException(
                    status_code=403,
                    detail="Only the member who gave a command can stop it",
                )
            reading.stopped = True
            return reading


def _readings(request: Request) -> Readings:
    state = request.app.state
    with _previews_made:
        readings = getattr(state, "command_readings", None)
        if readings is None:
            readings = state.command_readings = Readings()
    return readings


def _previews(request: Request) -> Previews:
    state = request.app.state
    with _previews_made:
        previews = getattr(state, "command_previews", None)
        if previews is None:
            previews = state.command_previews = Previews()
    return previews


def _may_use(request: Request, tab: str) -> None:
    """403 unless the caller may use the commands of the view ``tab``: those
    of the Analysis page decide suggested questions, which takes
    :data:`ANALYSIS_PERMISSION` beside what every commands route takes."""
    if tab == ANALYSIS and not has_permission(
        current_caller(request), ANALYSIS_PERMISSION
    ):
        raise HTTPException(
            status_code=403, detail=f"Missing permission: {ANALYSIS_PERMISSION}"
        )


def _system(request: Request) -> str:
    service = getattr(request.app.state, "graph", None)
    return service.lineage.system if service is not None else ""


def _store_name(request: Request) -> str | None:
    service = getattr(request.app.state, "graph", None)
    return service.lineage.store if service is not None else None


def _entry(
    row: dict[str, Any],
    held: set[str],
    claimed: set[str],
    accepted: dict[str, int],
) -> HistoryEntry:
    """``row`` as the member reads it, given the previews this process
    ``held``, and ``claimed`` for an Apply, before the row was read:
    ``applying`` while an Apply of this process writes it; a proposed entry
    whose preview is in neither is ``expired``; an applying one in neither
    is ``applied`` in the generation ``accepted`` names for its write, and
    ``unknown`` when it names none."""
    state, reason, generation = row["state"], row["reason"], row["generation"]
    preview = row["preview"]
    live = preview in held or preview in claimed
    if state == history.PROPOSED and preview in claimed:
        state = history.APPLYING
    elif state == history.PROPOSED and not live:
        state, reason = history.EXPIRED, GONE
    elif state == history.APPLYING and not live:
        generation = accepted.get(row["operation_id"] or "")
        state, reason = (
            (history.APPLIED, None)
            if generation is not None
            else (UNKNOWN, UNKNOWN_REASON)
        )
    outcome = row["outcome"] or {}
    return HistoryEntry(
        id=row["id"],
        tab=row["tab"],
        command=row["command"],
        answer=row["answer"],
        operations=row["operations"] or [],
        count=row["objects"],
        preview=preview if state == history.PROPOSED else None,
        state=state,
        generation=generation,
        done=outcome.get("done", []),
        skipped=outcome.get("skipped", []),
        reason=reason,
        created_at=row["created_at"],
        decided_at=row["decided_at"],
    )


def _remembered(
    request: Request, member: str | None, system: str, tab: str
) -> list[interpreting.Turn]:
    """The caller's last commands in the view ``tab``, oldest first, as the
    interpretation of the next one reads them; a command stopped while it
    was read is none of them."""
    previews = _previews(request)
    held = previews.held(member=member, system=system, tab=tab)
    claimed = previews.applying(member=member, system=system, tab=tab)
    rows = history.entries(member or "", system, tab, limit=interpreting.REMEMBERED)
    accepted = _accepted(request, rows)
    turns: list[interpreting.Turn] = []
    for row in reversed(rows):
        entry = _entry(row, held, claimed, accepted)
        if not entry.answer and not entry.operations:
            continue
        outcome = _OUTCOMES[entry.state]
        if entry.skipped:
            outcome += "; skipped: " + "; ".join(
                f"{skipped.summary} ({skipped.reason})" for skipped in entry.skipped
            )
        turns.append(
            interpreting.Turn(
                command=entry.command,
                answer=entry.answer,
                changes=tuple(operation.summary for operation in entry.operations),
                outcome=outcome,
            )
        )
    return turns


@router.post("/commands/interpret", response_model=InterpretResponse)
def interpret_command(request: Request, body: CommandRequest) -> InterpretResponse:
    """Propose what a command asks of the Taxonomy or the Processes view, or
    of the Terms or the Analysis page, without writing anything to the
    ontology.

    The system's strong model maps ``command`` to operations of the view's
    closed set, given the names and states of what the view shows; the
    names are resolved to ids against the graph. ``answer`` is the chat's
    reply; ``operations`` the preview, each with its ``summary``, what it
    changes (``targets``) and ``count``, empty when the command asks for
    something outside the set, the model did not answer, or a name matches
    nothing or several objects, which ``answer`` says with the candidates.
    ``count`` is the objects
    changed in all, each once, a step whose number changes among them, at
    most 200. ``preview`` is the id that ``POST /api/commands/apply`` takes,
    ``null`` without operations: the app holds the preview for the caller
    and the view for 15 minutes.

    A command that asks what the ontology holds and changes nothing (how
    many items of a type there are, which, or which lack a definition, a
    source or a role) is answered in ``answer`` from the whole ontology, by
    one of the graph queries the chat answers the ontology's structure
    with, and has no operations and no preview.

    The model is also given the caller's last 10 commands in the view, as
    ``GET /api/commands/history`` keeps them, each with its answer, the
    summaries of its preview and what became of it, so that a command can
    refer to an earlier one ("the same for step 2"). ``DELETE
    /api/commands/history`` makes the next command start afresh.

    ``entry`` is the command as the caller's history of the view keeps it
    (``GET /api/commands/history``): ``proposed`` with its preview,
    ``refused`` without one, a question that was answered among them.

    With ``request_id``, ``POST /api/commands/stop`` stops the command while
    it is read: the answer is then 409, and neither a preview nor an entry
    is kept for it but the one the stop keeps. 409 too for an id another
    command being read holds.

    Taxonomy: add_edge, remove_edge (IS_A or PART_OF between two Terms),
    certify and reject a Term or an edge, certify_all and reject_all the
    statements shown that nobody decided, add_term (certified, with its
    definition when given), rename_term, define_term and remove_term (a
    Term compile makes for a table cannot be removed). Processes:
    rename_role, edit_text of a process or a step, certify and reject a
    process, step, role, system or rule, certify_all and reject_all in a
    process or everywhere, add_step (with the role that performs it and the
    system it uses, when the command says them), remove_step, move_step,
    link_steps and unlink_steps (a NEXT from one step to another), add_rule,
    edit_rule and remove_rule, assign_role and unassign_role (a role
    performs a step, or no longer does; assign_role adds a role no role has
    the name of), remove_role, assign_system, unassign_system,
    rename_system and remove_system (the same for the systems a step
    uses), add_process (a process of no document, which add_step fills)
    and remove_process. What a document states is rejected when it is
    removed, so that reading the document again does not bring it back;
    what a person added is deleted, a process with its steps.

    Terms (the Terms page): certify and reject a Term, certify_all the
    Terms not certified yet and reject_all those a document made that nobody
    decided, each of the glossary or of the Terms from data alone when the
    command says so, and add_term, rename_term, define_term and remove_term
    as in the Taxonomy view; a Term from data cannot be rejected or removed.
    Analysis (the Analysis page): certify and reject a suggested question,
    certify_all and reject_all those nobody decided. A command of the
    Analysis page takes ``analysis:manage`` too, as deciding a suggested
    question does: 403 without it.

    On those two pages a command can also ask to have one item explained
    ("explain Backorder to me"): ``answer`` then says what the ontology
    holds of it, a Term's list, review, definition, other names and what it
    is related to, a suggested question's state, description and what its
    query reads, written by the app from the ontology and not by the model;
    it has no operations and no preview. A command of the Analysis page
    that asks how many suggested questions there are, or which, in a state
    or all those listed, is answered the same way.
    """
    _may_use(request, body.tab)
    member = resolve_internal_user(request, required=False)
    system = _system(request)
    readings = _readings(request)
    if body.request_id is not None:
        readings.start(
            body.request_id, _Reading(member, system, body.tab, body.command)
        )
    try:
        plan = interpreting.interpret(
            body.tab,
            body.command,
            selected=body.process_id,
            earlier=_remembered(request, member, system, body.tab),
        )
    finally:
        stopped = body.request_id is not None and not readings.end(body.request_id)
    if stopped:
        raise HTTPException(status_code=409, detail=STOPPED)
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
            {"op": op.op, "summary": op.summary, "count": op.count, "text": op.text}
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
        entry=_entry(row, {preview} if preview else set(), set(), {}),
    )


@router.post("/commands/apply")
def apply_command(request: Request, body: ApplyRequest) -> dict[str, Any]:
    """Write the operations of the preview ``preview`` of
    ``POST /api/commands/interpret`` as the caller, in one write of the
    ontology, published once.

    Only a preview the app holds is written, one made for the caller in
    the view ``tab``: 409 for any other id, an expired one (after 15
    minutes), a cancelled one or one made before the app restarted, and the
    answer says to ask again; 409 too, saying so, while an earlier Apply of
    it is being applied. Each object the preview read is checked first, a
    process's steps in their order among them: 409 when one changed since,
    and nothing is written. An operation the graph no longer allows, such as
    an IS_A or a PART_OF that would close a cycle, added or certified again
    after a rejection, is skipped with its reason. ``done`` lists the
    summaries of the operations written, ``skipped`` the others with the
    reason. What a command adds, renames or rewrites is certified as the
    caller's; removing what a document states rejects it, so the document
    does not state it again; removing what a person added deletes it. A
    preview is written once. 422 above 200 objects changed; 423 while a job
    holds the ontology, and the preview can be applied again later, as
    after any write that fails.

    The caller's history of the view keeps what became of the command:
    ``applying`` from the moment its write is made, then ``applied`` with
    the generation that write was published in once it is accepted, or
    ``proposed`` again when it fails; ``expired`` for an id the app does
    not hold, ``stale`` for a 409 on a changed object, ``refused`` for a
    422.

    Once the write is accepted, a Term the command added, renamed, defined
    or removed has its search vector brought up to date, and a decision on
    a suggested question starts the compile job's publication of the saved
    queries, as the Terms and Analysis pages' own edits do. 403 for a
    command of the Analysis page without ``analysis:manage``.
    """
    _may_use(request, body.tab)
    previews = _previews(request)
    member = resolve_internal_user(request, required=False)
    thread = {"username": member or "", "system": _system(request), "tab": body.tab}
    try:
        preview = previews.claim(
            body.preview, member=member, system=thread["system"], tab=body.tab
        )
    except Applying as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Gone as exc:
        history.settle(body.preview, state=history.EXPIRED, reason=str(exc), **thread)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    write: Write | None = None
    written: dict[str, Any] | None = None
    try:
        with graph_binding.writing(request) as write:
            outcome = applying.apply(
                preview.tab,
                preview.command,
                preview.operations,
                by=member,
                owner=current_caller(request).role == "admin",
            )
            result = {"done": outcome.done, "skipped": outcome.skipped}
            history.begin_applying(
                body.preview,
                operation_id=None if write is None else write.operation_id,
                outcome=result,
                **thread,
            )
            written = result
    except (applying.Refused, applying.Stale) as exc:
        refused = isinstance(exc, applying.Refused)
        state = history.REFUSED if refused else history.STALE
        try:
            history.settle(body.preview, state=state, reason=str(exc), **thread)
        finally:
            previews.finish(body.preview)
        status = 403 if isinstance(exc, applying.NotOwner) else 422
        raise HTTPException(
            status_code=status if refused else 409, detail=str(exc)
        ) from exc
    except BaseException:
        _after_a_failed_write(request, previews, body.preview, write, written, thread)
        raise
    _applied(
        previews,
        body.preview,
        None if write is None else write.head.generation,
        result,
        thread,
    )
    return {"data": result}


def _applied(
    previews: Previews,
    preview_id: str,
    generation: int | None,
    result: dict[str, Any],
    thread: dict[str, str],
) -> None:
    """Record the accepted apply of ``preview_id`` as ``applied`` in
    ``generation``, when it wrote something. A failure to record it is
    logged: the entry stays applying, which the history reconciles with
    the graph's."""
    try:
        history.settle(
            preview_id,
            state=history.APPLIED,
            generation=generation if result["done"] else None,
            outcome=result,
            **thread,
        )
    except Exception:
        logger.exception("The applied command %s was not recorded", preview_id)
    finally:
        previews.finish(preview_id)


def _after_a_failed_write(
    request: Request,
    previews: Previews,
    preview_id: str,
    write: Write | None,
    written: dict[str, Any] | None,
    thread: dict[str, str],
) -> None:
    """Settle the Apply of ``preview_id`` whose write raised: ``applied``
    when the graph's history accepted the write, and when it did not, or
    the write's body never ``written`` its operations, ``proposed`` again
    with the preview held. When the history cannot tell, the entry stays
    applying."""
    generation = None
    if written is not None and write is not None:
        try:
            generation = (
                write.head.generation
                if write.published
                else graph_history.accepted_generations(
                    _store_name(request) or "", {write.operation_id}
                ).get(write.operation_id)
            )
        except Exception:
            logger.exception("Cannot tell whether the write of %s stands", preview_id)
            previews.finish(preview_id)
            return
    if generation is not None:
        _applied(previews, preview_id, generation, written or {}, thread)
        return
    try:
        history.reopen(preview_id, **thread)
    finally:
        previews.release(preview_id)


@router.post("/commands/cancel")
def cancel_command(request: Request, body: ApplyRequest) -> dict[str, Any]:
    """Drop the preview ``preview`` of ``POST /api/commands/interpret``
    without writing anything, and keep it ``cancelled`` in the caller's
    history of the view ``tab``. 409 when the app does not hold it for the
    caller and the view, as for an apply: the entry is then ``expired``;
    409 too, saying so, while it is being applied."""
    _may_use(request, body.tab)
    previews = _previews(request)
    member = resolve_internal_user(request, required=False)
    thread = {"username": member or "", "system": _system(request), "tab": body.tab}
    try:
        previews.take(
            body.preview, member=member, system=thread["system"], tab=body.tab
        )
    except Applying as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Gone as exc:
        history.settle(body.preview, state=history.EXPIRED, reason=str(exc), **thread)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    history.settle(body.preview, state=history.CANCELLED, **thread)
    return {"data": {"cancelled": True}}


@router.post("/commands/stop", response_model=StopResponse)
def stop_command(request: Request, body: StopRequest) -> StopResponse:
    """Stop the caller's command that ``POST /api/commands/interpret`` is
    reading under ``request_id``: its interpretation keeps no preview and
    no answer, the model call under way being the last it makes, and the
    caller's history of the view ``tab`` keeps it ``cancelled``, saying it
    was stopped. ``stopped`` is false, and nothing changes, when no command
    is being read under the id: one whose answer came first included. 403
    for another member's command."""
    _may_use(request, body.tab)
    member = resolve_internal_user(request, required=False)
    reading = _readings(request).stop(body.request_id, member)
    if reading is None:
        return StopResponse(data=Stopped(stopped=False))
    history.record(
        username=member or "",
        system=reading.system,
        tab=reading.tab,
        command=reading.command,
        answer="",
        operations=[],
        objects=0,
        preview=None,
        stopped=STOPPED,
    )
    return StopResponse(data=Stopped(stopped=True))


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
    it for Apply and Cancel), ``applying`` while its write is made,
    ``applied`` with ``generation``, ``done`` and ``skipped``,
    ``cancelled``, ``refused``, ``stale`` or ``expired`` with ``reason``,
    and ``unknown`` with ``reason`` when the app stopped, or failed to
    record it, before it knew whether the graph accepted the write and the
    graph's history does not say it did. A preview is held for 15 minutes
    and not across a restart of the app; a proposed entry whose preview is
    not held any more is ``expired``, and nothing was changed. The newest
    200 entries of a member's view are kept. ``total`` counts them. An
    operation's ``text`` is the whole new name or text it writes, where
    ``summary`` cuts a long one short."""
    _may_use(request, tab)
    member = resolve_internal_user(request, required=False)
    system = _system(request)
    previews = _previews(request)
    held = previews.held(member=member, system=system, tab=tab)
    claimed = previews.applying(member=member, system=system, tab=tab)
    rows = history.entries(member or "", system, tab, skip=skip, limit=limit)
    accepted = _accepted(request, rows)
    return HistoryPage(
        data=[_entry(row, held, claimed, accepted) for row in rows],
        count=len(rows),
        total=history.count_entries(member or "", system, tab),
    )


def _accepted(request: Request, rows: list[dict[str, Any]]) -> dict[str, int]:
    """The generation the graph's history accepted the write of each
    applying row as, by operation id."""
    operations = {
        row["operation_id"]
        for row in rows
        if row["state"] == history.APPLYING and row["operation_id"]
    }
    store_name = _store_name(request)
    if not operations or store_name is None:
        return {}
    return graph_history.accepted_generations(store_name, operations)


@router.delete("/commands/history", response_model=ClearResponse)
def clear_command_history(request: Request, tab: Tab = TAB_QUERY) -> ClearResponse:
    """Delete the caller's own commands in the view ``tab``, and drop the
    previews held for them: none of them can be applied after. ``deleted``
    counts the entries."""
    _may_use(request, tab)
    member = resolve_internal_user(request, required=False)
    system = _system(request)
    _previews(request).drop_thread(member=member, system=system, tab=tab)
    return ClearResponse(data=Cleared(deleted=history.clear(member or "", system, tab)))
