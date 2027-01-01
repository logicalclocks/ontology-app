# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""One turn of the agent, made of the events the app's chat streams.

The app sends ``step`` events as it works (a start and an end per step, the
end with what the step found), the query it runs (``sql``), the answer
(``result``), the chart or table it kept after it (``charts``), or why it
failed (``error``) or that the asker stopped it (``stopped``). :class:`Turn`
takes them in order and says what the agent does with each: open or close a
step, or say text. When the app is done, :meth:`Turn.reply` is the whole
reply; a stream that ends with no answer, failure or stop is a failed reply
that says the answer was interrupted.

The reply's text is the app's answer. When the app kept the answer with a
query, rows, a drafted metric or the passages it cites, the text ends with a
link to that answer in the app: the app's chat page shows the answer's result in its place, and any
other client has a link that opens it.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

#: The steps of the app's chat that look something up, not work something out.
_LOOKUPS = frozenset({"semantic_retrieve"})
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
#: A link to a kept answer, as :func:`reference` writes it.
REFERENCE = re.compile(
    rf"\n*\[[^\]\n]*\]\((?P<app>[^()\s]*)#/chat\?focus=(?P<conversation>{_UUID})"
    rf"&message=(?P<message>{_UUID})\)\s*$"
)
_REFERENCE_TEXT = "Open this answer in the ontology app"
_INTERRUPTED = "The answer was interrupted. Ask the question again."
#: A chart an answer's text carries, as a fenced block.
_CHART = re.compile(r"(^|\n)```(?:chart|chart-carousel)\b[\s\S]*?```")


@dataclass(frozen=True)
class Opened:
    """A step of the app's chat began."""

    key: str
    node: str
    label: str
    #: Whether the step looks something up.
    lookup: bool


@dataclass(frozen=True)
class Closed:
    """A step ended: what it found, and what it ran when it ran a query."""

    key: str
    thought: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    failed: bool = False


@dataclass(frozen=True)
class Said:
    """Text of the reply."""

    text: str


Action = Opened | Closed | Said


@dataclass(frozen=True)
class Reply:
    """The turn's whole reply: its text, the passages it cites, and under
    ``ontology`` in its metadata what the app kept of it: the conversation and
    the answer's message, the kind of its semantic query, and the table,
    metrics, group-bys, MetricFlow SQL, compiled SQL, row count, whether the
    answer holds only a part of the rows, and drafted metric of that query. A reply that
    failed or was stopped says so there, under ``failed`` or ``stopped``.
    ``rows`` is what the query returned, as the app's JSON text."""

    text: str
    citations: list[dict[str, Any]]
    metadata: dict[str, Any]
    failed: bool = False
    rows: str = ""


def prose(response: Any) -> str:
    """An answer's text without the chart it may carry, which the app keeps
    and shows with the answer."""
    text = _CHART.sub("\n", str(response or ""))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def reference(app: str | None, conversation: uuid.UUID, message: str) -> str:
    """The link to the answer ``message`` of ``conversation`` in the app at
    ``app``, the address members open it at; relative to the chat page where
    the app has not said its address."""
    return (
        f"[{_REFERENCE_TEXT}]"
        f"({app or '../'}#/chat?focus={conversation}&message={message})"
    )


def _rows(value: Any) -> str:
    parts = value if isinstance(value, list) else [value]
    return "\n".join(
        part if isinstance(part, str) else json.dumps(part, default=str)
        for part in parts
        if part
    )


def _citations(sources: Any) -> list[dict[str, Any]]:
    passages = sources.get("passages") if isinstance(sources, dict) else None
    found = []
    for passage in passages or []:
        if not isinstance(passage, dict) or passage.get("number") is None:
            continue
        found.append(
            {
                "number": passage.get("number"),
                "title": passage.get("name"),
                "url": passage.get("link"),
                "page": passage.get("page"),
                "text": passage.get("quote"),
            }
        )
    return found


class Turn:
    """The events of one question, in the order the app sends them."""

    def __init__(self, conversation: uuid.UUID, app: str | None = None) -> None:
        self._conversation = conversation
        self._app = app
        self._open: Opened | None = None
        self._steps = 0
        self._query: dict[str, Any] = {}
        #: The step the query belongs to, as the app names it.
        self._query_node: str | None = None
        self._text = ""
        self._message: str | None = None
        self._kept = False
        self._kind: str | None = None
        #: What the answer asked of the semantic layer, for whoever records it.
        self._asked: dict[str, Any] = {}
        self._state: str | None = None
        self._rows = ""
        self._sources: Any = None
        self._answered = False
        self._failed = False
        self._stopped = False

    def take(self, event: dict[str, Any]) -> list[Action]:
        """What the agent does with ``event``."""
        kind = event.get("type")
        if kind == "step":
            return self._step(event)
        if kind == "sql":
            self._query = {
                key: event[key] for key in ("sql", "semantic_query") if event.get(key)
            }
            self._query_node = event.get("node")
            return []
        if kind == "result":
            self._answered = True
            return [*self._close(), *self._result(event)]
        if kind == "charts":
            self._kept = True
            return []
        if kind == "error":
            self._failed = True
            self._sources = event.get("sources")
            message = str(event.get("message") or "").strip()
            return [*self._close(failed=True), *self._say(message)]
        if kind == "stopped":
            self._stopped = True
            return self._close()
        return []

    def _step(self, event: dict[str, Any]) -> list[Action]:
        node = str(event.get("node") or "step")
        if event.get("phase") == "end":
            if self._open is not None and self._open.node == node:
                return self._close(thought=event.get("thought"))
            # An end whose start was not sent: a step that opens and closes.
            return [
                *self._close(),
                *self._begin(node, event),
                *self._close(thought=event.get("thought")),
            ]
        return [*self._close(), *self._begin(node, event)]

    def _begin(self, node: str, event: dict[str, Any]) -> list[Action]:
        self._steps += 1
        self._open = Opened(
            key=f"{node}-{self._steps}",
            node=node,
            label=str(event.get("label") or node),
            lookup=node in _LOOKUPS,
        )
        return [self._open]

    def _close(self, thought: Any = None, failed: bool = False) -> list[Action]:
        if self._open is None:
            return []
        opened, self._open = self._open, None
        detail: dict[str, Any] = {}
        if self._query_node in (None, opened.node):
            detail, self._query = self._query, {}
        return [
            Closed(
                key=opened.key,
                thought=str(thought) if thought else None,
                detail=detail,
                failed=failed,
            )
        ]

    def _say(self, text: str) -> list[Action]:
        if not text:
            return []
        self._text += text
        return [Said(text)]

    def _result(self, event: dict[str, Any]) -> list[Action]:
        answer = event.get("answer") if isinstance(event.get("answer"), dict) else {}
        self._message = event.get("message_id")
        self._sources = event.get("sources")
        self._state = answer.get("state")
        self._rows = _rows(answer.get("sql_response_from_db"))
        semantic = answer.get("semantic_query")
        if isinstance(semantic, dict):
            self._kind = semantic.get("kind")
            request = semantic.get("request")
            request = request if isinstance(request, dict) else {}
            draft = answer.get("draft") or semantic.get("draft")
            self._asked = {
                "table": request.get("table") or None,
                "metrics": list(request.get("metrics") or ()) or None,
                "group_by": list(request.get("group_by") or ()) or None,
                "statement": semantic.get("statement") or None,
                "sql": semantic.get("sql") or answer.get("sql_code") or None,
                "rows": semantic.get("rows"),
                "cut": semantic.get("cut"),
                # Of a graph answer, and of one that shows it again.
                "graph": bool(semantic.get("graph")) or None,
                "draft": draft.get("name") if isinstance(draft, dict) else None,
            }
        asked = isinstance(semantic, dict) and (
            semantic.get("request") or semantic.get("graph")
        )
        self._kept = bool(
            asked
            or answer.get("sql_code")
            or answer.get("sql_response_from_db")
            or answer.get("draft")
            or _citations(self._sources)
        )
        return self._say(prose(answer.get("response")))

    def stopped(self) -> bool:
        return self._stopped

    def closing(self) -> list[Action]:
        """What is left to do when the app is done: close a step it left
        open, and say where the kept answer is. When the app sent no answer,
        failure or stop, the turn fails and says the answer was interrupted."""
        if not (self._answered or self._failed or self._stopped):
            self._failed = True
            return [*self._close(failed=True), *self._say(_INTERRUPTED)]
        actions = self._close()
        if self._message and self._kept and not self._failed:
            link = reference(self._app, self._conversation, self._message)
            actions += self._say(f"\n\n{link}")
        return actions

    def reply(self) -> Reply:
        """The whole reply, once :meth:`closing` was taken."""
        ontology = {
            "conversation_id": str(self._conversation),
            "message_id": self._message,
            "kind": self._kind,
            **self._asked,
            "state": self._state,
            "stopped": self._stopped or None,
            "failed": self._failed or None,
        }
        return Reply(
            text=self._text,
            citations=_citations(self._sources),
            metadata={"ontology": {k: v for k, v in ontology.items() if v is not None}},
            failed=self._failed,
            rows=self._rows,
        )


def step_input(question: str, opened: Opened) -> str:
    """What a step was given, as its span records it."""
    return json.dumps({"question": question, "step": opened.label}, ensure_ascii=False)


def step_output(closed: Closed) -> str:
    """What a step found, as its span records it."""
    # What it found first: a client may be given the start of this only.
    found: dict[str, Any] = {"found": closed.thought} if closed.thought else {}
    found.update(closed.detail)
    return json.dumps(found, ensure_ascii=False, default=str)
