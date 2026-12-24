# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Whether the system's agent serves the chat, and where; and the member
tokens its questions run with."""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

from auto_ontology.server.agent_chat import service, turns
from auto_ontology.server.authz import current_caller, member_token

router = APIRouter()


class AgentChatStatus(BaseModel):
    """Whether the chat of the system's agent deployment is served, and where."""

    enabled: bool
    #: The agent's chat app, relative to this app; ``None`` when it is off.
    page: str | None = None


class KeepTurn(BaseModel):
    """The session the chat page holds, when it holds one."""

    session: str | None = None


class KeptTurn(BaseModel):
    """The session the token is kept under, and for how long, in seconds."""

    session: str
    seconds: float


@router.get("/agent-chat", response_model=AgentChatStatus)
def agent_chat_status() -> AgentChatStatus:
    """Whether the system's agent deployment has a chat app that serves, and
    its address relative to this app: a Hopsworks app beside this one. The
    app's Chat page frames it. Without one, the app's own chat page answers
    through ``POST /api/chat/completions``."""
    app = service.chat_app()
    if app is None or not app.serving:
        return AgentChatStatus(enabled=False)
    return AgentChatStatus(enabled=True, page=f"../{app.name}/")


@router.post("/agent-chat/turn", response_model=KeptTurn)
def keep_turn(body: KeepTurn, request: Request) -> KeptTurn:
    """Keep the calling member's token for the semantic layer, which
    Hopsworks sends with this request, for the questions the system's chat
    agent asks this app for the member, and return the session it is kept
    under: ``session`` when that is a live session of the caller's, else a
    new one. The agent's chat page asks this while it is open, and sends
    the session with each question it asks the agent; a question the agent
    asks for the member runs with the token kept under the session it
    carries, and is refused with 401 without a live one of that member's.
    The token is kept in the app's memory for ``seconds``, in place of the
    one kept under the session before, and never written. 401 when the
    request carries no token."""
    caller = current_caller(request)
    session = turns.keep(caller.username, member_token(request), body.session)
    return KeptTurn(session=session, seconds=turns.KEEP_SECONDS)
