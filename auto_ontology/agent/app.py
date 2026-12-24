# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The system's chat agent, as a Hopsworks agent deployment serves it.

:func:`build_app` makes the ``AgentApp`` of the Hopsworks agent SDK. One
handler serves AG-UI (``/v1/run``), ``/v1/chat`` and A2A: it asks the app's
chat for whoever is chatting (:mod:`.engine`), with the session the
member's chat page puts in the run's state under :data:`SESSION_STATE`,
and streams what comes back (:mod:`.turn`). The app answers a question only
with a live session of the member it is asked for, which only that member's
chat page holds; a question that carries none, as one from the Hopsworks
agent panel, another agent over A2A or an evaluation does, is refused here
with where to ask it. The SDK keeps the conversation's memory as the deployment's
policy says, traces every turn and records the feedback given on it; each
step of the app's chat is a span of the turn's trace, and so a tool call in
the chat page.

The deployment's entry script is two lines::

    from auto_ontology.agent.app import build_app

    agent_app = build_app("my-system")
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Protocol

from auto_ontology.agent import link
from auto_ontology.agent import turn as turns
from auto_ontology.agent.engine import Engine, EngineError, conversation_of

logger = logging.getLogger("ontology_agent")

HOME_ENV = "HOPSFS_USER_HOME_DIR"
#: The name of the deployment the agent runs as, which Hopsworks gives its pod.
DEPLOYMENT_ENV = "DEPLOYMENT_NAME"


def only_on_the_chat_page(address: str | None) -> str:
    """Why a question that carries no member's session is not answered, and
    where to ask it: the app's Chat page at ``address``, where the app has
    said it. Begins as the app's own refusal does (``NO_AGENT_TOKEN`` of
    ``server/authz.py``), which the agent's chat page renews its session
    on."""
    page = f" ({address}#/chat)" if address else ""
    return (
        "The ontology app keeps no member token of yours for this question, so it "
        f"cannot run as you. Ask it on the ontology app's Chat page{page}, which has "
        "the app keep one while it is open: questions from the Hopsworks agent "
        "panel, from another agent or from an evaluation carry none."
    )


_SPAN_KIND = "openinference.span.kind"
#: The key of a run's ``state`` that holds the session the app keeps the
#: member's token under (``POST /api/agent-chat/turn`` of the app). The SDK
#: records a run's ``context`` on the turn's trace and not its ``state``, so
#: the session travels in the state.
SESSION_STATE = "ontology_session"
_SESSION = re.compile(r"[A-Za-z0-9_-]{1,128}")


def session_of(request: Any) -> str | None:
    """The session ``request``'s state carries, or ``None``."""
    state = getattr(request, "state", None)
    found = state.get(SESSION_STATE) if isinstance(state, dict) else None
    return found if isinstance(found, str) and _SESSION.fullmatch(found) else None


def system_directory(system: str) -> Path:
    """The directory of the system named ``system`` in its owner's home,
    which the deployment mounts; ``system`` itself when it is a path."""
    given = Path(system)
    if given.is_absolute():
        return given
    return Path(os.environ.get(HOME_ENV) or Path.home()) / system


def announce(directory: Path) -> None:
    """Record in the system's directory which deployment this agent is, so
    that the app finds the agent's chat app; nothing outside a deployment."""
    deployment = os.environ.get(DEPLOYMENT_ENV)
    if not deployment:
        return
    try:
        link.write_agent(directory, deployment)
    except OSError:
        logger.warning(
            "Could not record the agent in %s: the app serves its own chat",
            directory,
            exc_info=True,
        )


class Steps(Protocol):
    """Where a turn's steps are shown as they open and close."""

    async def open(self, opened: turns.Opened) -> None: ...

    async def close(self, closed: turns.Closed) -> None: ...


async def run_turn(
    chat: Engine,
    question: str,
    *,
    member: str,
    thread: str,
    session: str | None,
    steps: Steps,
) -> AsyncIterator[str | turns.Reply]:
    """One question of ``member`` in the agent's conversation ``thread``,
    asked with ``session``: the reply's text as the app sends it, then the
    whole :class:`~.turn.Reply`.

    A turn that ends before the app is done, because the asker stopped it,
    stops the app's work on the question too, which then keeps nothing of it.
    A question without ``session`` is refused without asking the app
    (:func:`only_on_the_chat_page`).
    """
    if session is None:
        yield turns.Reply(
            text=only_on_the_chat_page(chat.public_address()),
            citations=[],
            metadata={"ontology": {"failed": True}},
            failed=True,
        )
        return
    conversation = conversation_of(thread)
    turn = turns.Turn(conversation, chat.public_address())
    done = False

    async def act(actions: list[turns.Action]) -> list[str]:
        said = []
        for action in actions:
            if isinstance(action, turns.Opened):
                await steps.open(action)
            elif isinstance(action, turns.Closed):
                await steps.close(action)
            else:
                said.append(action.text)
        return said

    try:
        try:
            async for event in chat.ask(
                question, member=member, conversation=conversation, session=session
            ):
                for text in await act(turn.take(event)):
                    yield text
            for text in await act(turn.closing()):
                yield text
        except EngineError as error:
            logger.warning("The app did not take a question: %s", error)
            done = True
            yield turns.Reply(
                text=str(error),
                citations=[],
                metadata={"ontology": {"failed": True}},
                failed=True,
            )
            return
        done = True
        yield turn.reply()
    finally:
        if not done:
            # Shielded: the turn's own task is the one being cancelled.
            await asyncio.shield(
                chat.stop(member=member, conversation=conversation, session=session)
            )


class _Shown:
    """A turn's steps as spans of its trace, which the SDK shows as tool
    calls; as the SDK's own step events where tracing is off."""

    def __init__(self, provider: Any, ctx: Any, question: str) -> None:
        self._tracer = provider.get_tracer("ontology_agent") if provider else None
        self._ctx = ctx
        self._question = question
        self._spans: dict[str, Any] = {}
        self._labels: dict[str, str] = {}

    async def open(self, opened: turns.Opened) -> None:
        if self._tracer is None:
            self._labels[opened.key] = opened.label
            await self._ctx.emit_event(
                opened.label, status="running", event_id=opened.key
            )
            return
        self._spans[opened.key] = self._tracer.start_span(
            opened.node,
            attributes={
                _SPAN_KIND: "RETRIEVER" if opened.lookup else "TOOL",
                "tool.name": opened.node,
                "tool.description": opened.label,
                "input.value": turns.step_input(self._question, opened),
            },
        )

    async def close(self, closed: turns.Closed) -> None:
        if self._tracer is None:
            await self._ctx.emit_event(
                self._labels.pop(closed.key, closed.key),
                status="failed" if closed.failed else "done",
                message=closed.thought,
                data=closed.detail or None,
                event_id=closed.key,
            )
            return
        span = self._spans.pop(closed.key, None)
        if span is None:
            return
        span.set_attribute("output.value", turns.step_output(closed))
        if closed.failed:
            from opentelemetry.trace import Status, StatusCode

            span.set_status(Status(StatusCode.ERROR, closed.thought or "failed"))
        span.end()

    def end(self) -> None:
        """Close what a turn that was cut short left open."""
        for span in self._spans.values():
            span.end()
        self._spans.clear()


def build_app(system: str, *, engine: Engine | None = None) -> Any:
    """The ``AgentApp`` of the system ``system``: its directory's name in the
    owner's home, or the directory's absolute path."""
    from hopsworks_agents.protocol import AgentApp, AgentResponse

    directory = system_directory(system)
    chat = engine or Engine(directory)
    announce(directory)
    agent_app = AgentApp(
        name=f"{directory.name} ontology",
        description=(
            "Answers questions about the project's data from its ontology: the "
            "metrics and definitions of its semantic layer, and the documents "
            "that describe them."
        ),
        # The steps are its own spans, which no framework instrumentation makes.
        framework="custom",
        # No memory= here: the deployment's policy configures it.
        welcome_message="Ask a question about your data.",
        tool_events=True,
    )
    provider = getattr(agent_app, "tracer_provider", None)

    @agent_app.stream
    async def stream(request: Any, ctx: Any) -> AsyncIterator[Any]:
        if not ctx.has_subject:
            yield AgentResponse.text(only_on_the_chat_page(chat.public_address()))
            return
        question = (request.text or "").strip()
        shown = _Shown(provider, ctx, question)
        try:
            async for part in run_turn(
                chat,
                question,
                member=ctx.subject,
                thread=ctx.conversation_id,
                session=session_of(request),
                steps=shown,
            ):
                if isinstance(part, turns.Reply):
                    yield AgentResponse.text(
                        part.text, citations=part.citations, metadata=part.metadata
                    )
                else:
                    yield part
        finally:
            shown.end()

    return agent_app
