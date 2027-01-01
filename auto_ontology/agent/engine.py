# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The app, asked by the agent for a member.

Every request is signed for the member (:mod:`.link`) and carries the session
the member's chat page sent with the question. :meth:`Engine.call`
is one of the app's JSON routes. One question to the app's chat is one
``POST /api/chat/completions``; the reply is the app's server-sent events,
read here into the dicts the app's own page reads. The conversation is the app's:
a UUID made from the agent's conversation id names it, so the app plans each
question with the turns it kept of that conversation, and keeps the answer
with the rows it showed.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from auto_ontology.agent import link

#: Makes the app's conversation id of the agent's, the same one every turn.
_CONVERSATIONS = uuid.UUID("6f1d5c0e-3b0a-5d43-9c1e-5a8f0d6f4b21")
#: What the app records as where a question came from.
SOURCE = "agent"
_DONE = "[DONE]"
#: The permission a member needs for the app's chat, and so for the agent.
CHAT = "chat:use"
#: Seconds a JSON route has to answer: the Cypher route stops a statement at 10.
_CALL_SECONDS = 30.0
#: Seconds a route that changes the ontology has: it waits for the writes
#: before it, then publishes a generation.
WRITE_SECONDS = 120.0
#: Seconds without a byte from the app before a question is given up. The
#: app's stream sends a ping every 0.25 s; the margin is for what comes
#: before the stream, where the app may start a chat worker.
_IDLE_SECONDS = 60.0
#: Seconds a stop waits for the app, which ends the question's chat worker
#: before it replies.
_STOP_SECONDS = 10.0
_NOT_RUNNING = (
    "The ontology app is not answering. Start it in Hopsworks (Apps), then ask again."
)
_NO_REPLY = "The ontology app did not answer in time. Ask again."
_MAY_BE_DONE = (
    "The ontology app did not say whether it made the change, which may be in the "
    "ontology already. Look it up before you try again."
)
_NO_LINK = (
    "The ontology app has not started since this agent was deployed, so the "
    "agent cannot reach it. Start it in Hopsworks (Apps), then ask again."
)


class EngineError(Exception):
    """The app did not take the question; the text is for whoever asked.
    ``unsettled`` is of a change the app may have made all the same."""

    def __init__(
        self, message: str, status: int | None = None, *, unsettled: bool = False
    ) -> None:
        super().__init__(message)
        self.status = status
        self.unsettled = unsettled


def conversation_of(thread: str) -> uuid.UUID:
    """The app's conversation of the agent's conversation ``thread``."""
    return uuid.uuid5(_CONVERSATIONS, thread)


def _detail(body: bytes, status: int) -> str:
    try:
        detail = json.loads(body).get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str) and detail.strip():
        return detail
    if isinstance(detail, list):
        # FastAPI's, of a body its model refused.
        said = [
            f"{'.'.join(str(part) for part in found.get('loc') or ())}: {found['msg']}"
            for found in detail
            if isinstance(found, dict) and found.get("msg")
        ]
        if said:
            return "; ".join(said)
    return f"The ontology app refused the question (HTTP {status})."


class Engine:
    """The app of the system in ``system``, as its agent reaches it."""

    def __init__(
        self, system: Path, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._system = system
        self._transport = transport

    # The system's directory is read on threads: it is on HopsFS, and every
    # other conversation's turn is on this event loop.

    async def public_address(self) -> str | None:
        """Where members open the app, when the app has said."""
        address = await asyncio.to_thread(link.read_address, self._system)
        return address.public if address else None

    async def _client(self, member: str, session: str | None) -> httpx.AsyncClient:
        # Read at every question: the app writes both when it starts.
        key = await asyncio.to_thread(link.read_key, self._system)
        address = await asyncio.to_thread(link.read_address, self._system)
        if key is None or address is None:
            raise EngineError(_NO_LINK)
        headers = link.sign(member, key)
        if session:
            headers[link.SESSION_HEADER] = session
        return httpx.AsyncClient(
            base_url=address.internal,
            headers=headers,
            timeout=httpx.Timeout(10.0, read=_IDLE_SECONDS),
            transport=self._transport,
            trust_env=False,
        )

    async def call(
        self,
        method: str,
        path: str,
        *,
        member: str,
        session: str,
        body: Any = None,
        params: dict[str, str] | None = None,
        changes: bool = False,
    ) -> Any:
        """The JSON ``path`` answers ``member``. Raises :class:`EngineError`,
        with the app's reason, when it is not reached or refuses. ``changes``
        is for a route that writes: one the app was sent and did not answer
        may have been carried out, which the error then says."""
        seconds = WRITE_SECONDS if changes else _CALL_SECONDS
        async with await self._client(member, session) as client:
            try:
                response = await client.request(
                    method, path, json=body, params=params, timeout=seconds
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                raise EngineError(_NOT_RUNNING) from error
            except httpx.HTTPError as error:
                raise EngineError(
                    _MAY_BE_DONE if changes else _NO_REPLY, unsettled=changes
                ) from error
        if response.status_code >= 400:
            raise EngineError(
                _detail(response.content, response.status_code),
                response.status_code,
                unsettled=changes and response.status_code >= 500,
            )
        try:
            return response.json()
        except ValueError as error:
            raise EngineError(
                _MAY_BE_DONE if changes else _NO_REPLY, unsettled=changes
            ) from error

    async def may_chat(self, member: str, session: str) -> bool:
        """Whether the app lets ``member`` chat. Raises :class:`EngineError`
        when it cannot be asked, does not know the member, or keeps no live
        ``session`` of theirs."""
        found = await self.call("GET", "/api/me", member=member, session=session)
        return CHAT in (found.get("permissions") or ())

    async def ask(
        self,
        question: str,
        *,
        member: str,
        conversation: uuid.UUID,
        session: str | None,
    ) -> AsyncIterator[dict[str, Any]]:
        """The app's events for ``question`` in ``conversation``, as it sends
        them, until it says it is done. ``session`` is the one the member's
        chat page sent with the question; the app refuses a question without
        a live one of the member's.

        Raises :class:`EngineError` when the app is not reached, refuses the
        question before it streams, or sends nothing for
        :data:`_IDLE_SECONDS`.
        """
        async with await self._client(member, session) as client:
            try:
                async with client.stream(
                    "POST",
                    "/api/chat/completions",
                    json={"question": question, "conversation_id": str(conversation)},
                    headers={"x-auto-ontology-source": SOURCE},
                ) as response:
                    if response.status_code != 200:
                        raise EngineError(
                            _detail(await response.aread(), response.status_code),
                            response.status_code,
                        )
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[6:].strip()
                        if data == _DONE:
                            return
                        try:
                            event = json.loads(data)
                        except ValueError:
                            continue
                        if isinstance(event, dict):
                            yield event
            except httpx.HTTPError as error:
                raise EngineError(_NOT_RUNNING) from error

    async def stop(
        self, *, member: str, conversation: uuid.UUID, session: str | None
    ) -> bool:
        """Stop ``member``'s question in flight in ``conversation``, asked
        with ``session``; whether the app stopped one."""
        try:
            async with await self._client(member, session) as client:
                response = await client.post(
                    "/api/chat/cancel",
                    params={"conversation_id": str(conversation)},
                    timeout=_STOP_SECONDS,
                )
        except (httpx.HTTPError, EngineError):
            return False
        if response.status_code != 200:
            return False
        try:
            return response.json().get("cancelled") is True
        except (ValueError, AttributeError):
            return False
