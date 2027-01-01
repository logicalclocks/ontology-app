# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Who the caller is and what they may do, for every request.

:class:`IdentityMiddleware` verifies the Hopsworks app proxy's signature and
resolves the caller's project role (:mod:`auto_ontology.hopsworks.identity`),
refusing anything unsigned except the readiness probe. :func:`authorize`, an
app-wide dependency, then checks the route's permissions against the role, from
``route_permissions.json`` (generated from upstream's public API spec by
``dev_tools/generate_route_permissions.py``). A route missing from that table is
admin-only, so a new route is closed until someone lists it.

Readers (Observers and feature-store-restricted members) cannot preview data
sources in Hopsworks, so ``sample_values`` -- profiled values from those
sources -- are removed from every JSON response they get, whichever endpoint
carries them. :func:`may_read_values` is that rule for any other value a
response or a prompt would carry.

Rows store the username of whoever created, modified or tagged them; on the
routes in :data:`AUTHOR_PATHS` each such row also gets ``created_by_user``,
``modified_by_user`` or ``tagged_by_user`` as ``{id, name, email}`` of that
member, or ``None`` for an account that is no longer one.

The system's chat agent asks for a member with its own signature
(:mod:`auto_ontology.agent.link`), which is taken on :data:`AGENT_PATHS` only,
and only with a live session the member's chat page had the app make
(:mod:`auto_ontology.server.agent_chat.turns`): there the member the agent
names, who must be the session's, is the caller, with their own project role.
A member who may chat reads the served graph through the agent whatever their
role (HWORKS-3744): :func:`permissions_for` adds ``cypher:query`` to what they
hold, for the agent's requests alone.

Every query of the semantic layer runs as the member who asked, with the
member's token: the one Hopsworks sends with the request in
:data:`TOKEN_HEADER`, or, for a question the agent asks, the one the app
keeps under the request's session. :func:`member_token` gives it to a route
and refuses one without it.

For local runs without the proxy, ``ONTOLOGY_DEV_USER`` (and optionally
``ONTOLOGY_DEV_ROLE``, default ``admin``) names the caller; it is refused when
the identity key is set, so it cannot loosen a deployed app.
"""

from __future__ import annotations

import json
import logging
import os
import re
from functools import cache
from importlib import resources
from typing import Any

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse, Response

from auto_ontology.agent import link as agent_link
from auto_ontology.hopsworks.identity import (
    KEY_ENV,
    Caller,
    IdentityError,
    app_owner,
    caller_from,
    member_roles,
)
from auto_ontology.server.agent_chat import service as agent_chat
from auto_ontology.server.agent_chat import turns as agent_turns
from auto_ontology.server.users.permissions import permissions_for_role

logger = logging.getLogger(__name__)

#: Paths answered without a caller: the readiness and liveness probes.
OPEN_PATHS = frozenset({"/health", "/api/health", "/api/health/live"})

#: What the system's chat agent may ask for a member: who they are, a
#: question, its stop, the questions the chat page starts from, and what its
#: tools read and write. The routes a member confirms its changes on
#: (``/api/agent/changes``) are the member's own and never go here.
AGENT_PATHS = frozenset(
    {
        "/api/me",
        "/api/chat/completions",
        "/api/chat/cancel",
        "/api/custom-analyses/suggestions",
        "/api/graph/query",
        "/api/search/global-search",
        "/api/agent/context",
        "/api/agent/operations",
        "/api/agent/semantic",
        "/api/context",
        "/api/context/file",
    }
)

#: The member's token for the semantic layer, a JWT of audience ``semantic``
#: that the Hopsworks app proxy adds to a member's request for an app with
#: semantic access, replacing any value a client sent.
TOKEN_HEADER = "x-hopsworks-user-token"

#: Routes whose rows carry ``created_by``, ``modified_by`` or ``tagged_by``.
AUTHOR_PATHS = ("/api/tags", "/api/rules", "/api/sql-attributes/", "/api/terms/")
_AUTHOR_COLUMNS = {
    "created_by": "created_by_user",
    "modified_by": "modified_by_user",
    "tagged_by": "tagged_by_user",
}

_PARAMETER = re.compile(r"\{[^}]+\}")


@cache
def route_permissions() -> dict[str, frozenset[str]]:
    raw = json.loads(
        resources.files("auto_ontology.server")
        .joinpath("route_permissions.json")
        .read_text()
    )
    return {route: frozenset(permissions) for route, permissions in raw.items()}


def _dev_caller() -> Caller | None:
    user = os.environ.get("ONTOLOGY_DEV_USER")
    if not user or os.environ.get(KEY_ENV):
        return None
    return Caller(username=user, role=os.environ.get("ONTOLOGY_DEV_ROLE", "admin"))


def _agent_caller(request: Request) -> Caller | None:
    """The member the chat agent asks for, or ``None`` for a request the
    agent did not sign. Raises :class:`IdentityError` for one it signed that
    is refused: outside :data:`AGENT_PATHS`, badly signed, without a live
    session made for that member, or for a member the project does not
    have."""
    if not agent_link.signed(request.headers):
        return None
    if request.url.path not in AGENT_PATHS:
        raise IdentityError("the chat agent may not call this route")
    username = agent_link.verify(request.headers, agent_chat.key())
    if agent_turns.token(username, _agent_session(request)) is None:
        raise IdentityError(NO_AGENT_TOKEN)
    role = member_roles.role(username)
    if role is None:
        raise IdentityError(f"{username} is not a member of this project")
    return Caller(username=username, role=role)


def _agent_session(request: Request) -> str | None:
    return request.headers.get(agent_link.SESSION_HEADER) or None


def may_read_values(caller: Caller) -> bool:
    """Whether ``caller`` may read the values a source column holds.

    A reader may not: Observers cannot preview data sources in Hopsworks.
    Zones narrow nothing on Hopsworks: every router reads with
    ``zone_ids=None``.
    """
    return caller.role != "reader"


def _holds_sample_values(key: str) -> bool:
    return key == "sample_values" or key.endswith("_sample_values")


def _strip_sample_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip_sample_values(v)
            for k, v in value.items()
            if not _holds_sample_values(k)
        }
    if isinstance(value, list):
        return [_strip_sample_values(item) for item in value]
    return value


def _author(username: Any) -> dict[str, str] | None:
    if not username:
        return None
    try:
        return member_roles.profile(username)
    except Exception as exc:
        # The request already succeeded; a members lookup failing only costs the name.
        logger.warning("Could not resolve author %s: %s", username, exc)
        return None


def _with_authors(payload: Any) -> Any:
    data = payload.get("data") if isinstance(payload, dict) else None
    for row in data if isinstance(data, list) else [data]:
        if not isinstance(row, dict):
            continue
        for column, author in _AUTHOR_COLUMNS.items():
            if column in row:
                row[author] = _author(row[column])
    return payload


class IdentityMiddleware(BaseHTTPMiddleware):
    """Sets ``request.state.caller``, ``request.state.member_token``, the
    proxy's :data:`TOKEN_HEADER` (never one on a request the agent signed),
    and ``request.state.agent_session``, the session a request the agent
    signed carries; or answers 401/403 itself."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        if request.url.path in OPEN_PATHS:
            return await call_next(request)
        caller = _dev_caller()
        agent = None
        if caller is None:
            try:
                agent = _agent_caller(request)
                caller = agent or caller_from(request.headers)
            except IdentityError as exc:
                logger.warning(
                    "Refused %s %s: %s", request.method, request.url.path, exc
                )
                status = 403 if "not a member" in str(exc) else 401
                return JSONResponse({"detail": str(exc)}, status_code=status)
        request.state.caller = caller
        request.state.by_agent = agent is not None
        request.state.agent_session = (
            _agent_session(request) if agent is not None else None
        )
        request.state.member_token = (
            None if agent is not None else request.headers.get(TOKEN_HEADER) or None
        )
        response = await call_next(request)
        strip = not may_read_values(caller)
        authors = request.url.path.startswith(AUTHOR_PATHS)
        if not (strip or authors) or not response.headers.get(
            "content-type", ""
        ).startswith("application/json"):
            return response
        body = b"".join([chunk async for chunk in response.body_iterator])
        headers = {
            k: v for k, v in response.headers.items() if k.lower() != "content-length"
        }
        payload = json.loads(body or b"null")
        if authors and response.status_code < 400:
            payload = _with_authors(payload)
        if strip:
            payload = _strip_sample_values(payload)
        return JSONResponse(payload, status_code=response.status_code, headers=headers)


def by_agent(request: Request) -> bool:
    """Whether the system's chat agent asks, for the member who is the caller."""
    return getattr(request.state, "by_agent", False)


def current_caller(request: Request) -> Caller:
    """The verified caller. Raises 401 when the middleware set none."""
    caller = getattr(request.state, "caller", None)
    if caller is None:
        raise HTTPException(status_code=401, detail="No verified caller")
    return caller


#: Why a request is refused that would query the semantic layer without a
#: member token.
NO_MEMBER_TOKEN = (
    "This request carries no member token for the semantic layer, so its query "
    "cannot run as you: open the ontology app through Hopsworks, and ask a Data "
    "owner to give the app semantic access if it has none"
)
#: The same for a question of the chat agent, which shows it to the member.
NO_AGENT_TOKEN = (
    "The ontology app keeps no member token of yours, so this question cannot "
    "run as you: ask it again on the ontology app's Chat page, which has the "
    "app keep one while it is open, and ask a Data owner to give the app "
    "semantic access if it has none"
)


def member_token(request: Request) -> str:
    """The token the caller's queries of the semantic layer are sent with:
    the one Hopsworks sent with the request, or for a question the agent
    asks, the one the app keeps under the request's session. Raises 401
    when there is none."""
    caller = current_caller(request)
    session = getattr(request.state, "agent_session", None)
    if session is not None:
        found = agent_turns.token(caller.username, session)
        detail = NO_AGENT_TOKEN
    else:
        found = getattr(request.state, "member_token", None)
        detail = NO_MEMBER_TOKEN
    if not found:
        raise HTTPException(status_code=401, detail=detail)
    return found


#: What the system's owner, the member the app runs as, holds whatever their
#: project role: the Cypher tab's, which a Data owner holds too, and deleting
#: documents' files, which the documents job does as the owner and no role
#: grants. The route that deletes them takes ``document:manage`` beside it,
#: so an owner deletes files only while a Data owner.
OWNER_PERMISSIONS = ("cypher:query", "document:delete")


def permissions_of(caller: Caller) -> list[str]:
    """``caller``'s ``resource:action`` permissions: their role's, and
    :data:`OWNER_PERMISSIONS` for the system's owner."""
    found = permissions_for_role(caller.role)
    owner = app_owner()
    if owner is not None and caller.username == owner:
        found += [p for p in OWNER_PERMISSIONS if p not in found]
    return found


def permissions_for(request: Request) -> list[str]:
    """What the caller holds for this request: :func:`permissions_of`, and
    ``cypher:query`` when the agent asks for a member who may chat."""
    found = permissions_of(current_caller(request))
    if by_agent(request) and "chat:use" in found and "cypher:query" not in found:
        found.append("cypher:query")
    return found


def has_permission(caller: Caller, permission: str) -> bool:
    return permission in permissions_of(caller)


def route_key(request: Request) -> str | None:
    """The matched route as ``route_permissions.json`` and ``route_graph.json``
    name it, ``"<METHOD> /api/<path>"`` with every parameter as ``{}``; ``None``
    for a request outside ``/api`` or one no route matched."""
    route = request.scope.get("route")
    if route is None or not request.url.path.startswith("/api/"):
        return None
    # FastAPI 0.141 keeps an included router's routes unflattened, so the matched
    # route's path lacks the router's "/api" prefix; every router is included under it.
    template = route.path if route.path.startswith("/api/") else f"/api{route.path}"
    return f"{request.method} {_PARAMETER.sub('{}', template)}"


def authorize(request: Request) -> None:
    """403 unless the caller holds every permission the matched route requires."""
    if request.url.path in OPEN_PATHS:
        return
    key = route_key(request)
    if key is None:
        return
    caller = current_caller(request)
    required = route_permissions().get(key)
    if required is None:
        if caller.role != "admin":
            raise HTTPException(status_code=403, detail="Admins only")
        return
    granted = set(permissions_for(request))
    missing = sorted(required - granted)
    if missing:
        raise HTTPException(
            status_code=403, detail=f"Missing permission: {', '.join(missing)}"
        )
