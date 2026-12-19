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
    """The conversation the token is kept for; any of the member's when
    absent."""

    conversation_id: str | None = None


class KeptTurn(BaseModel):
    """How long the token is kept, in seconds."""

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
    agent asks this app for the member: in ``conversation_id``, the app's
    conversation, or in any of theirs when it is not given. The agent's
    questions run as the member with it; one asked when no token is kept is
    refused with 401. The token is kept in the app's memory for ``seconds``,
    in place of the one kept before, and never written. The Chat page asks
    this while it frames the agent's chat. 401 when the request carries no
    token."""
    caller = current_caller(request)
    turns.keep(caller.username, member_token(request), body.conversation_id)
    return KeptTurn(seconds=turns.KEEP_SECONDS)
