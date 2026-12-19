# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The app's side of the system's chat agent.

At every start the app keeps the link the agent reaches it over
(:mod:`auto_ontology.agent.link`): the key the agent signs with, and where
the app is. The agent says there which deployment it is.

The agent's chat is its chat app, a Hopsworks app beside this one that runs
the Hopsworks agent SDK's chat page: it decides who is chatting, keeps each
member's conversations apart and reaches the agent. :func:`chat_app` asks
Hopsworks whether the agent has one and whether it serves; the app's Chat
page frames it when it does, and is the app's own chat when it does not.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from auto_ontology.agent import link
from auto_ontology.server.agent_chat import turns

logger = logging.getLogger(__name__)

#: How long what Hopsworks said of the chat app is taken for current.
CACHE_SECONDS = 30.0


@dataclass(frozen=True)
class ChatApp:
    """The agent's chat app: its name, and whether it serves."""

    name: str
    serving: bool


_lock = threading.Lock()
_key: str | None = None
_system: Path | None = None
_found: tuple[float, ChatApp | None] | None = None


def key() -> str | None:
    """The key the agent signs with, ``None`` before :func:`start`."""
    return _key


def start(system: Path) -> None:
    """Keep the agent's link in ``system``, the system's directory."""
    global _key, _system, _found
    with _lock:
        _key = link.ensure_key(system)
        link.write_address(system, link.own_address())
        _system = system
        _found = None


def stop() -> None:
    global _key, _system, _found
    with _lock:
        _key = None
        _system = None
        _found = None
    turns.forget()


def _lookup(deployment: str) -> ChatApp | None:
    """The chat app of the agent deployment ``deployment``, as Hopsworks has
    it now; ``None`` when the project has no such agent or it has no chat app."""
    from auto_ontology.hopsworks.client import login

    agent = login().get_agent_serving().get_agent(deployment)
    app = agent.chat_app() if agent is not None else None
    if app is None:
        return None
    return ChatApp(name=app.name, serving=bool(app.serving))


def chat_app() -> ChatApp | None:
    """The chat app of the system's agent, asked of Hopsworks at most every
    :data:`CACHE_SECONDS`; ``None`` when the system has no agent, the agent
    has no chat app, or Hopsworks could not say."""
    global _found
    with _lock:
        system = _system
        found = _found
    if system is None:
        return None
    now = time.monotonic()
    if found is not None and now - found[0] < CACHE_SECONDS:
        return found[1]
    deployment = link.read_agent(system)
    app = None
    if deployment is not None:
        try:
            app = _lookup(deployment)
        except Exception:  # noqa: BLE001 — the app's own chat answers instead
            logger.warning(
                "Could not ask for the chat app of %s", deployment, exc_info=True
            )
    with _lock:
        _found = (now, app)
    return app
