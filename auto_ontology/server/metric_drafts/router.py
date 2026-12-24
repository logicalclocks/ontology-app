# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The metrics chat drafted for questions no metric answered (plan D43):
read one, and confirm one, which adds it to the system's semantic project.

Only the member who asked sees and confirms a draft; anyone else's id reads
as absent. A confirmation answers the draft's question as the asker, with
the member token Hopsworks sends with the request. Both routes are plain
``def``, so FastAPI runs their Hopsworks and RonDB calls on a worker
thread.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from auto_ontology.dal import schema as s
from auto_ontology.dal.metric_drafts import get_draft
from auto_ontology.retrieval.semantic_chat.chat import (
    QueryRefused,
    SemanticChat,
    draft_view,
)
from auto_ontology.retrieval.semantic_chat.drafts import (
    Confirmed,
    Confirmer,
    DraftBusy,
    DraftChanged,
    DraftNotFound,
)
from auto_ontology.server import graph_binding
from auto_ontology.server.authz import member_token
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.server.responses import MetricDraftResponse

logger = logging.getLogger(__name__)

router = APIRouter()


class DraftConfirmation(BaseModel):
    hash: str = Field(
        ...,
        min_length=64,
        max_length=64,
        description="The draft's hash as chat showed it: what is confirmed.",
    )


def _not_found() -> HTTPException:
    return HTTPException(
        status_code=404, detail="No drafted metric of yours by that id"
    )


def confirmer(request: Request) -> Confirmer:
    """The confirmation of the app's system: its semantic project as the
    app's login, which writes and compiles the draft, the question answered
    as chat answers it, as the asker, and the served
    build mirrored in a write of the app's graph stamped as the app's own,
    so that who asked for the metric stays out of the graph (plan D41)."""
    from auto_ontology.hopsworks.semantic_mirror import mirror
    from auto_ontology.hopsworks.semantic_publish import system_project

    def mirrored(project: Any, build: int) -> None:
        with graph_binding.writing(request, as_app=True):
            mirror(project, build)

    chat = SemanticChat(open_project=system_project, write=None)
    return Confirmer(
        open_project=system_project,
        answer=chat.run_record,
        refusal=(QueryRefused,),
        mirror=mirrored,
    )


def _remember(row: dict[str, Any], answer: dict[str, Any] | None) -> None:
    """Add the answer of a draft confirmed now to the conversation it was
    asked in, as chat persists an answer: its text and query, then its
    rows. Best effort: the confirmation's response carries it anyway."""
    from auto_ontology.server.chat.conversation_dal import (
        ConversationAccessError,
        add_message,
    )

    if not row.get("conversation_id") or answer is None or answer.get("error"):
        return
    try:
        add_message(
            row["conversation_id"],
            row["asker"],
            role="assistant",
            content=str(answer.get("response") or ""),
            sql_code=answer.get("sql_code") or None,
            semantic_query=answer.get("semantic_query"),
        )
        rows = answer.get("sql_response_from_db") or []
        if rows:
            add_message(
                row["conversation_id"],
                row["asker"],
                role="assistant",
                sql_response=rows[0] if isinstance(rows[0], str) else json.dumps(rows),
            )
    except ConversationAccessError:
        logger.info("The conversation of draft %s is gone", row["id"])
    except Exception:
        logger.exception("Could not add the answer of draft %s", row["id"])


def _state(confirmed: Confirmed) -> dict[str, Any]:
    return {"data": {"draft": draft_view(confirmed.draft), "answer": confirmed.answer}}


@router.get("/metric-drafts/{draft_id}", response_model=MetricDraftResponse)
def get_metric_draft(draft_id: str, request: Request) -> dict[str, Any]:
    """A metric chat drafted for the caller, with where its confirmation
    stands. 404 when the caller drafted none by that id."""
    user = resolve_internal_user(request, required=True)
    row = get_draft(draft_id)
    if row is None or row["asker"] != user:
        raise _not_found()
    return {"data": {"draft": draft_view(row), "answer": None}}


@router.post(
    "/metric-drafts/{draft_id}/confirm",
    response_model=MetricDraftResponse,
    responses={
        401: {"description": "The request carries no member token"},
        409: {
            "description": "The hash is not the draft's, or another draft is being added"
        },
    },
)
def confirm_metric_draft(
    draft_id: str, body: DraftConfirmation, request: Request
) -> Any:
    """Add a drafted metric to the system's semantic project, and answer the
    question it was drafted for.

    The definition, a calculation of a dataset as ``knowledge:`` YAML, is
    saved as ``models/drafted/<dataset>.<metric>.yml`` only if no such file
    exists, and compiled. An ``INVALID`` build deletes the file again when
    this confirmation saved it and it still holds what was saved, and the
    draft is ``failed`` with the layer's message. A valid build in
    ``FOLLOW`` is waited for until the gateway serves it, up to about a
    minute, then the question is run as the caller, with the member token
    Hopsworks sends, and the draft is ``completed``, with its ``answer``;
    the answer is also added to the conversation the question was asked
    in. When the caller's catalog cannot be read then, as when the token
    expired during the compile, the draft is ``pending_confirmation`` again
    with why, and the next confirmation checks the served build anew. In
    ``PINNED`` the draft is ``pending_promotion``: a Data owner promotes
    the build in Hopsworks. 401 when the request carries no member token.

    Only the asker confirms, naming the hash chat showed. Repeating the call
    once the draft ended, as after a lost connection, answers with where the
    first left the draft and runs nothing again. 404 for another member's or
    an unknown draft; 409 for another hash, or while another draft is being
    added (with ``Retry-After``).
    """
    user = resolve_internal_user(request, required=True)
    token = member_token(request)
    try:
        confirmed = confirmer(request).confirm(draft_id, body.hash, user or "", token)
    except DraftNotFound as error:
        raise _not_found() from error
    except DraftChanged as error:
        raise HTTPException(
            status_code=409, detail="That is not the definition chat drafted"
        ) from error
    except DraftBusy as busy:
        retry = max(int(busy.retry_after or 5), 1)
        return JSONResponse(
            status_code=409,
            content={"detail": str(busy)},
            headers={"Retry-After": str(retry)},
        )
    if confirmed.moved and confirmed.draft["state"] == s.METRIC_DRAFT_COMPLETED:
        _remember(confirmed.draft, confirmed.answer)
    return _state(confirmed)
