# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The member tokens the questions of the system's chat agent run with.

The agent asks this app a question for a member with its own signature,
which names the member and carries no credential
(:mod:`auto_ontology.agent.link`). A member's token for the semantic layer
(``X-Hopsworks-User-Token``) reaches the app only on that member's own
requests through the Hopsworks app proxy. So while the Chat page frames the
agent's chat it has the app keep that token (``POST /api/agent-chat/turn``),
and a question the agent asks for the member runs with it; one for a member
the app keeps no token of is refused.

A token is kept by member and conversation, the app's conversation or any
of the member's when none is named, in this process's memory only, for
:data:`KEEP_SECONDS` at most, which leaves a token minted for five minutes
time to answer a question. It is never written, logged or handed to
another member.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

#: How long a kept token is used after it arrived.
KEEP_SECONDS = 240.0

_lock = threading.Lock()
_kept: dict[tuple[str, str | None], tuple[str, float]] = {}
_now: Callable[[], float] = time.monotonic


def keep(member: str, token: str, conversation_id: str | None = None) -> None:
    """Keep ``token``, ``member``'s, for the agent's questions in
    ``conversation_id``, or in any of the member's conversations, in place
    of the one kept before."""
    with _lock:
        now = _now()
        for key in [key for key, (_, until) in _kept.items() if until <= now]:
            del _kept[key]
        _kept[(member, conversation_id)] = (token, now + KEEP_SECONDS)


def token(member: str, conversation_id: str | None = None) -> str | None:
    """The token kept for ``member``'s question in ``conversation_id``: the
    one kept for that conversation, else the one for any; ``None`` when
    neither is kept or both have expired."""
    with _lock:
        now = _now()
        for key in ((member, conversation_id), (member, None)):
            found = _kept.get(key)
            if found is not None and found[1] > now:
                return found[0]
    return None


def forget() -> None:
    """Drop every kept token, as the app does when it stops."""
    with _lock:
        _kept.clear()
