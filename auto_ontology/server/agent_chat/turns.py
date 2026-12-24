# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The member tokens the questions of the system's chat agent run with.

The agent asks this app a question for a member with its own signature,
which names the member and carries no credential
(:mod:`auto_ontology.agent.link`). A member's token for the semantic layer
(``X-Hopsworks-User-Token``) reaches the app only on that member's own
requests through the Hopsworks app proxy. So while the agent's chat page is
open it has the app keep that token (``POST /api/agent-chat/turn``) under a
session: a random secret the app makes for that page and returns to it
alone. The page sends the session with each question it asks the agent, the
agent sends it on with its question to the app, and the question runs with
the token kept under it, for the member the session was made for only
(:mod:`auto_ontology.server.authz`).

A session lives in this process's memory only, for :data:`KEEP_SECONDS`
after its page last had the token kept, which leaves a token minted for five
minutes time to answer a question. Hopsworks runs a Python app as one
replica, which this relies on: a restarted app knows no session until each
open page renews its own. A member holds at most
:data:`MEMBER_SESSIONS` sessions, one per open chat page: a new one ends
the member's session kept least recently. Neither a session nor a token is
written, logged or handed to another member.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

#: How long a kept token is used after it arrived.
KEEP_SECONDS = 240.0
#: The most live sessions of one member.
MEMBER_SESSIONS = 8
#: Random bytes of a session.
_SESSION_BYTES = 32


@dataclass(frozen=True)
class _Kept:
    member: str
    token: str
    until: float


_lock = threading.Lock()
#: Every live session, kept least recently first. Each keep gives a session
#: the same :data:`KEEP_SECONDS` on a monotonic clock, so this is also the
#: order they expire in.
_kept: OrderedDict[str, _Kept] = OrderedDict()
#: Each member's live sessions, kept least recently first.
_members: dict[str, OrderedDict[str, None]] = {}
_now: Callable[[], float] = time.monotonic


def keep(member: str, token: str, session: str | None = None) -> str:
    """Keep ``token``, ``member``'s, under ``session`` in place of the one
    kept before, or under a new session when ``session`` is not a live one
    of ``member``'s; the session it is kept under. A new session past
    :data:`MEMBER_SESSIONS` ends ``member``'s session kept least
    recently."""
    with _lock:
        now = _now()
        _expire(now)
        found = _kept.get(session) if session else None
        if session is None or found is None or found.member != member:
            session = secrets.token_urlsafe(_SESSION_BYTES)
        held = _members.setdefault(member, OrderedDict())
        held[session] = None
        held.move_to_end(session)
        while len(held) > MEMBER_SESSIONS:
            oldest, _ = held.popitem(last=False)
            del _kept[oldest]
        _kept[session] = _Kept(member, token, now + KEEP_SECONDS)
        _kept.move_to_end(session)
        return session


def _expire(now: float) -> None:
    while _kept:
        session, kept = next(iter(_kept.items()))
        if kept.until > now:
            return
        del _kept[session]
        held = _members[kept.member]
        del held[session]
        if not held:
            del _members[kept.member]


def token(member: str, session: str | None) -> str | None:
    """The token kept under ``session`` when that session was made for
    ``member`` and has not expired; ``None`` otherwise."""
    if not session:
        return None
    with _lock:
        found = _kept.get(session)
        if found is None or found.member != member or found.until <= _now():
            return None
        return found.token


def forget() -> None:
    """Drop every session, as the app does when it stops."""
    with _lock:
        _kept.clear()
        _members.clear()
