# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What a turn of the agent drew on, and what its answer says of that.

:class:`Sources` is filled from the turn's tool calls, never from what the
model says it used. :meth:`Sources.label` names them, and says so when the
turn used none and the answer is the model's general knowledge; it says
nothing when the app's chat found no answer in the data and nothing else
gave one, or when the reply only asks the member back, since the reply then
answers nothing.
:meth:`Sources.worked_out` lists the figures of the answer that no tool gave.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

#: Where the agent sees the files of the served generation.
CONTEXT = "/context/"
VIEWS = "/views/"

GENERAL = "From the model's general knowledge, not from your data or documents."
#: The same of a turn with policies in its prompt, which the model may have
#: answered from without any tool.
POLICY_OR_GENERAL = (
    "From the organisation's policies or the model's general knowledge, not from "
    "your data or documents."
)


def asks_back(answer: str) -> bool:
    """Whether ``answer`` only asks the member something: short, with no
    figure, ending in a question."""
    text = answer.strip()
    return (
        text.endswith("?")
        and len(text) <= _ASKS_BACK_CHARS
        and not re.search(r"\d", text)
    )


def is_general(label: str) -> bool:
    """Whether ``label`` is one of an answer no tool gave anything to."""
    return label in (GENERAL, POLICY_OR_GENERAL)


#: The kinds of a planner's answer (``retrieval/semantic_chat/plan.py``) that
#: read rows of the data, and those that read the ontology. ``redraw`` and
#: ``about_result`` show an earlier answer again, which may be a graph one.
_DATA_KINDS = frozenset({"metric_query", "listing", "redraw", "about_result"})
_ONTOLOGY_KINDS = frozenset({"graph", "information"})
#: Those that say the semantic layer has no answer to the question; a
#: ``draft`` proposes a metric, which nobody has confirmed or run.
_UNANSWERED_KINDS = frozenset(
    {"no_metric_fits", "no_dimension", "no_earlier_turn", "draft", "refused"}
)

#: The semantic layer's tool that reads rows of the data.
_QUERY = "query_semantic_layer"
_DEFINITIONS = frozenset(
    {
        "cypher",
        "search_ontology",
        "list_tables",
        "list_metrics",
        "get_semantic_catalog",
    }
)
_FILES = frozenset({"read_file", "grep", "glob", "ls"})
_CHANGES = frozenset({"change_ontology", "write_context", "delete_context"})
#: The tool that reads a context file as the app has it now.
_READ_CONTEXT = "read_context"

#: Characters of a reply that, ending in a question, asks the member back.
_ASKS_BACK_CHARS = 200

_WORKED_OUT = "Worked out by the model, not read from a source: "
_CHANGED = "Changed in the ontology"
_WAITING = "Waiting for your confirmation, not changed yet"
#: The link to what waits, which the chat page shows as a dialog in its place.
_CONFIRM_TEXT = "Review and confirm the change"
_UNSETTLED = "The app did not say whether it made this change, so look before you ask"
_UNCHANGED = "Nothing was changed in the ontology"
#: What :func:`~auto_ontology.agent.app.think` writes after an answer: the
#: lines of :meth:`Sources.signature`, any of which may be missing, then links
#: to kept answers.
_SIGNATURE = re.compile(
    rf"(?:(?:\n\n|^)\*From [^\n]*\.\*)?(?:(?:\n\n|^)\*{re.escape(_CHANGED)}[^\n]*\*)?"
    rf"(?:(?:\n\n|^)\*{re.escape(_WAITING)}[^\n]*\*)?"
    rf"(?:(?:\n\n|^)\*{re.escape(_UNSETTLED)}[^\n]*\*)?"
    rf"(?:(?:\n\n|^)\*{re.escape(_UNCHANGED)}\.\*)?"
    rf"(?:(?:\n\n|^)\*{re.escape(_WORKED_OUT)}[^\n]*\*)?"
    r"(?:(?:\n\n|^)\[[^\]\n]*\]\([^()\s]*#/(?:chat\?focus=|change/)[^()\s]*\))*\s*$"
)

_MARK = re.compile(r"\[(\d+)\]")
_CONTEXT_FILE = re.compile(rf"{re.escape(CONTEXT)}([^\s:]+\.md)")
_MARKS = re.compile(r" ?(?:\[\d+\])+")
#: The end of a text that may go on as citation marks.
_OPEN_MARKS = re.compile(r" ?(?:\[\d+\])*(?:\[\d*)?$")
#: Counts up to here are how people write ("two reasons", "step 3").
_SMALL = 10


def unsigned(text: str) -> str:
    """An earlier answer of the agent without what was written after it, which
    the model would otherwise write too."""
    return _SIGNATURE.sub("", text)


def _queried(found: str) -> Any:
    """The metrics the app says the statement of a query's answer reads."""
    try:
        return json.loads(found).get("metrics")
    except (ValueError, AttributeError):
        return None


def _names(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable) and not isinstance(value, Mapping):
        return [str(item) for item in value]
    return []


class Cited:
    """The model's text as it is written, without the citation marks that
    cite nothing: a model writes ``[1]`` after a fact no document gave it.
    Code and an index such as ``rows[0]`` are left as they are."""

    def __init__(self, sources: Sources) -> None:
        self._sources = sources
        self._held = ""
        self._last = ""
        self._ticks = 0

    def take(self, text: str) -> str:
        """``text`` as far as it is known not to end inside a mark."""
        text = self._held + text
        cut = _OPEN_MARKS.search(text).start()
        self._held = text[cut:]
        return self._known(text[:cut])

    def rest(self) -> str:
        held, self._held = self._held, ""
        return self._known(held)

    def _known(self, text: str) -> str:
        numbers = {c["number"] for c in self._sources.citations}

        def keep(marks: re.Match[str]) -> str:
            found, at = marks.group(0), marks.start()
            before = text[at - 1] if at else self._last
            in_code = (self._ticks + text.count("`", 0, at)) % 2
            index = found[0] == "[" and (before.isalnum() or before in tuple("_)]"))
            if in_code or index:
                return found
            cited = "".join(f"[{n}]" for n in _MARK.findall(found) if int(n) in numbers)
            return f" {cited}" if cited and found[0] == " " else cited

        written = _MARKS.sub(keep, text)
        self._ticks += text.count("`")
        self._last = text[-1:] or self._last
        return written


@dataclass
class Sources:
    """One turn's. ``held`` is every text a tool gave the model, ``links``
    the kept answers of the app the turn can open, and ``answer`` what the
    app kept of the last one it planned."""

    data: bool = False
    ontology: bool = False
    metrics: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    #: Each change the turn made, with the generation that holds it.
    changed: list[tuple[str, int | None]] = field(default_factory=list)
    #: Each change sent to the app that it has not said it made or refused.
    unsettled: list[str] = field(default_factory=list)
    #: Whether a tool that changes the ontology failed.
    refused: bool = False
    #: The change the app holds for the member to confirm, by its id, and
    #: what it would do.
    waiting: str | None = None
    proposed: list[str] = field(default_factory=list)
    #: Whether the organisation's policies are in the turn's prompt.
    policies: bool = False
    #: Whether the app's chat last said the data holds no answer.
    unanswered: bool = False
    #: Whether the reply only asks the member back (:func:`asks_back`).
    asked_back: bool = False
    held: list[str] = field(default_factory=list)
    answer: dict[str, Any] = field(default_factory=dict)

    def planned(
        self, answer: Mapping[str, Any], citations: list[dict[str, Any]], text: str
    ) -> str:
        """Take an answer of the app's planner: ``answer`` is what the app
        kept of it and ``text`` its words, returned with its citation marks
        numbered after those the turn already has."""
        self.answer = dict(answer)
        kind = answer.get("kind")
        of_data = kind in _DATA_KINDS and not answer.get("graph")
        self.data |= of_data
        self.ontology |= kind in _ONTOLOGY_KINDS or bool(answer.get("graph"))
        # A document answer that cites no passage says the documents hold none.
        self.unanswered = kind in _UNANSWERED_KINDS or (
            kind == "document" and not citations
        )
        if of_data:
            table = answer.get("table")
            self._measure(
                f"{table}.{metric}" if table and "." not in metric else metric
                for metric in _names(answer.get("metrics"))
            )
        first = len(self.citations)
        numbers = {c["number"]: first + i for i, c in enumerate(citations, start=1)}
        self.citations += [{**c, "number": numbers[c["number"]]} for c in citations]
        return _MARK.sub(
            lambda mark: f"[{numbers.get(int(mark.group(1)), mark.group(1))}]", text
        )

    def called(self, tool: str, given: Any, found: str) -> None:
        """Take a tool call that succeeded: its name, arguments and answer."""
        self.held.append(found)
        given = given if isinstance(given, Mapping) else {}
        if tool in _CHANGES:
            self.ontology = True
        elif tool == _READ_CONTEXT:
            self._read(str(given.get("path") or ""))
        elif tool == _QUERY:
            self.data = True
            self._measure(_queried(found))
        elif tool in _DEFINITIONS:
            self.ontology = True
        elif tool in _FILES:
            path = str(given.get("file_path") or given.get("path") or "")
            if path.startswith(VIEWS):
                self.ontology = True
            elif tool == "read_file" and path.startswith(CONTEXT):
                self._read(path.removeprefix(CONTEXT))
            elif tool == "grep" and path.startswith(CONTEXT):
                for name in _CONTEXT_FILE.findall(found):
                    self._read(name)

    def failed(self, tool: str) -> None:
        self.refused = self.refused or tool in _CHANGES

    def _read(self, name: str) -> None:
        if name not in self.files:
            self.files.append(name)

    def sending(self, change: str) -> None:
        """Take ``change`` as sent to the app: until :meth:`settled`, the
        answer says that it may have been made."""
        self.unsettled.append(change)

    def settled(self, change: str, written: Mapping[str, Any] | None = None) -> None:
        """Take what became of ``change``: refused, or ``written``, what the
        app did, which settles an earlier try of it too."""
        if written is None:
            self.unsettled.remove(change)
            return
        self.unsettled = [sent for sent in self.unsettled if sent != change]
        generation = written.get("generation")
        self.changed += [(str(done), generation) for done in written.get("done") or ()]

    def waits(self, change: str, held: str, would: Iterable[str]) -> None:
        """Take ``change`` as held by the app under ``held``, with what the
        turn proposed before: all that ``would`` be done once confirmed."""
        self.settled(change, {})
        self.waiting = held
        self.proposed = list(would)

    def confirmation(self, app: str | None) -> list[str]:
        """The link to the change that waits, on the page of the app at
        ``app`` where the member confirms it; none when nothing waits."""
        if self.waiting is None:
            return []
        return [f"[{_CONFIRM_TEXT}]({app or '../'}#/change/{self.waiting})"]

    def _measure(self, metrics: Any) -> None:
        self.metrics += [m for m in _names(metrics) if m not in self.metrics]

    def label(self) -> str:
        """Where the answer came from; empty, with nothing used, for a reply
        that relays the app's chat finding no answer or asks the member back."""
        used = []
        if self.data:
            named = f" ({', '.join(self.metrics)})" if self.metrics else ""
            used.append(f"your data{named}")
        if self.ontology:
            used.append("the ontology")
        if self.citations:
            used.append("your documents")
        if self.files:
            used.append(f"the context files {', '.join(self.files)}")
        if not used and (self.unanswered or self.asked_back):
            return ""
        if not used:
            return POLICY_OR_GENERAL if self.policies else GENERAL
        head, last = used[:-1], used[-1]
        return f"From {', '.join(head)} and {last}." if head else f"From {last}."

    def signature(self, figures: list[str]) -> list[str]:
        """What is written after an answer: where it came from, and the
        ``figures`` that :meth:`worked_out` found in it."""
        label = self.label()
        lines = [f"*{label}*"] if label else []
        lines += self.changes()
        if figures:
            lines.append(f"*{_WORKED_OUT}{', '.join(figures)}.*")
        return lines

    def changes(self) -> list[str]:
        """The line that says what the turn changed in the ontology, each change
        with the generation that holds it, the line of what waits for the
        member, and the line of those it may have changed; that it changed
        nothing when it only failed to, whatever the model said of it."""

        def listed(what: list[str]) -> str:
            return "; ".join(" ".join(one.split()) for one in what)

        rest = []
        if self.proposed:
            rest.append(f"*{_WAITING}: {listed(self.proposed)}.*")
        if self.unsettled:
            rest.append(f"*{_UNSETTLED} again: {listed(self.unsettled)}.*")
        if not self.changed:
            if self.refused and not rest:
                return [f"*{_UNCHANGED}.*"]
            return rest
        generations = {generation for _, generation in self.changed}
        if len(generations) == 1:
            (only,) = generations
            at = f" (generation {only})" if only else ""
            said = "; ".join(done for done, _ in self.changed)
        else:
            at = ""
            said = "; ".join(
                f"{done} (generation {generation})" if generation else done
                for done, generation in self.changed
            )
        return [f"*{_CHANGED}{at}: {said}.*", *rest]

    def worked_out(self, text: str, said: Iterable[str] = ()) -> list[str]:
        """The figures ``text`` states that neither a tool nor the
        conversation ``said`` holds. None for an answer from general
        knowledge, whose label says it already."""
        if is_general(self.label()):
            return []
        # Imported here: it reads the model settings, set after this is loaded.
        from auto_ontology.retrieval.semantic_chat.earlier import unstated

        return [
            figure
            for figure in unstated(text, [], [*self.held, *said])
            if not (figure.isdigit() and int(figure) <= _SMALL)
        ]
