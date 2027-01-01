# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A member's command in the Taxonomy or Processes view, or on the Terms or
Analysis page, as the operations it asks for (HWORKS-3744).

The system's strong model reads the command with the names and states of
what the view shows, at most :data:`CONTEXT_LINES` lines of it and never a
value of the data, and answers operations of the view's closed set
(:mod:`.operations`) by name. The names are resolved to ids here, against
the graph: a Term by its name, then by a synonym, which holds its
translations; a process, a role by name; a step by its process and number;
a business rule by its words; a suggested question by its name. A command
with a part the model cannot map, or a name that matches nothing or more
than one object, is answered with what went wrong and plans nothing.

A command that asks what the ontology holds, such as how many processes
lack a role, plans nothing either: the model names one of the graph
queries the chat answers the ontology's structure with
(:mod:`auto_ontology.retrieval.semantic_chat.graph_queries`), and its
answer, the query's sentence and the names it found, is the command's. On
the Terms and Analysis pages a command can also ask to have one item
explained: the model names the item, and the explanation is written here
from what the ontology holds of it, never by the model.

The model is also shown the member's last commands in the view
(:class:`Turn`), with what each was answered and what became of its
changes, so that a command can refer to an earlier one ("the same for step
2"). They are read from the thread the app keeps; no agent holds them.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from auto_ontology.dal import commands as dal
from auto_ontology.dal import custom_analyses as analyses_dal
from auto_ontology.dal import schema as s
from auto_ontology.documents.items import CERTIFIED, EXTRACTED, REJECTED, name_key
from auto_ontology.retrieval.semantic_chat import graph_queries
from auto_ontology.retrieval.semantic_chat.plan import GraphAsked
from auto_ontology.server.commands.apply import changed_objects
from auto_ontology.utils.plural import plural
from auto_ontology.server.commands.operations import (
    ANALYSIS,
    MAX_OBJECTS,
    PROCESSES,
    TAXONOMY,
    TERMS,
    AnalysisAnswer,
    AnalysisOperation,
    AnalysisQuestion,
    Check,
    Planned,
    ProcessAnswer,
    ProcessOperation,
    Question,
    Target,
    TaxonomyAnswer,
    TaxonomyOperation,
    TermsAnswer,
    TermsOperation,
)

#: Lines of the view's names and states the model is shown at most.
CONTEXT_LINES = 400
#: Candidates an ambiguous name lists.
CANDIDATES = 5
#: Names the answer to a question lists at most.
LISTED = 50
#: Relationships an explanation of an item states at most.
RELATED = 15
#: Earlier commands of the member's thread the model is shown, at most.
REMEMBERED = 10
#: Characters of an earlier command, and of its answer, the model is shown.
TURN_COMMAND = 300
TURN_ANSWER = 600
#: The word a process is called by, before or after its name.
_PROCESS_WORD = re.compile(r"^(?:the\s+)?(?:process\s+)?|\s+process$", re.IGNORECASE)

Ask = Callable[[list[BaseMessage], type[BaseModel]], BaseModel | None]
#: ``asked -> answer``: the graph query of a question, run on the bound graph.
Answering = Callable[[graph_queries.Asked], graph_queries.Answer]


class Unresolved(ValueError):
    """A name of the model's answer matches no object, or several."""


@dataclass(frozen=True)
class Turn:
    """An earlier command of the member's thread in the view: what it asked,
    what the chat answered, and for one with a preview the changes it showed
    and what became of them, in words."""

    command: str
    answer: str
    changes: tuple[str, ...] = ()
    outcome: str = ""


@dataclass
class Plan:
    """The chat's answer and the operations it proposes; none when the
    command cannot be done as it stands. ``count`` is the objects they
    change in all, each once."""

    answer: str
    operations: list[Planned] = field(default_factory=list)
    count: int = 0


def _strong_model(
    messages: list[BaseMessage], schema: type[BaseModel]
) -> BaseModel | None:
    from auto_ontology.utils.llm_invoke import (
        get_llm_client,
        invoke_with_structured_output,
    )

    return invoke_with_structured_output(get_llm_client(), messages, schema)


def _short(text: str | None, size: int = 60) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= size else text[: size - 3] + "..."


def _one(
    found: Sequence[dict[str, Any]],
    what: str,
    named: str,
    label: Callable[[dict[str, Any]], str],
) -> dict[str, Any]:
    if not found:
        raise Unresolved(f"I found no {what} {named!r}.")
    if len(found) > 1:
        listed = "; ".join(label(row) for row in found[:CANDIDATES])
        many = f"{what}es" if what.endswith("s") else f"{what}s"
        raise Unresolved(f"{named!r} matches {len(found)} {many}: {listed}. Say which.")
    return found[0]


def _checks(rows: Iterable[tuple[str, dict[str, Any], str]]) -> list[Check]:
    rows = list(rows)
    prints = dal.fingerprints((label, row["id"]) for label, row, _ in rows)
    return [
        Check(
            label=label,
            id=row["id"],
            name=name,
            fingerprint=prints.get((label, row["id"]), ""),
        )
        for label, row, name in rows
    ]


@dataclass(frozen=True)
class _Tied:
    """What a step is tied to by name: a role, which performs it, or a
    system, which it uses, with the words of each sentence about the tie."""

    label: str
    relation: str
    word: str
    #: The key of a step's ids of them (:func:`auto_ontology.dal.commands.processes`).
    of_step: str
    put: str
    added: str
    taken: str
    has: str
    has_not: str
    none: str
    several: str


_ROLE = _Tied(
    dal.ROLE,
    dal.PERFORMS,
    "role",
    "roles",
    put="Have {name} perform {where}",
    added="Add the role {name} and have it perform {where}",
    taken="Take {name} off {where}",
    has="{name} performs {where} already.",
    has_not="{name} does not perform {where}.",
    none="No role performs {where}.",
    several="{count} roles perform {where}: {names}. Say which.",
)
_SYSTEM = _Tied(
    dal.SYSTEM,
    dal.USES,
    "system",
    "systems",
    put="Have {where} use {name}",
    added="Add the system {name} and have {where} use it",
    taken="Have {where} no longer use {name}",
    has="{name} is used by {where} already.",
    has_not="{name} is not used by {where}.",
    none="No system is used by {where}.",
    several="{count} systems are used by {where}: {names}. Say which.",
)


def _tied(op: str) -> _Tied:
    return _SYSTEM if op.endswith("_system") else _ROLE


# region Terms


class _WithTerms:
    """The Terms a command names, for the views that change them."""

    terms: list[dict[str, Any]]

    def answer(
        self, question: Question, command: str, answering: Answering | None
    ) -> str:
        return _answered(question, command, answering)

    def term(self, named: str | None) -> dict[str, Any]:
        if not named:
            raise Unresolved("A Term is missing from the command.")
        key = name_key(named)
        found = [term for term in self.terms if name_key(term["name"] or "") == key]
        if not found:
            found = [
                term
                for term in self.terms
                if any(name_key(synonym) == key for synonym in term["synonyms"])
            ]
        return _one(
            found,
            "Term",
            named,
            lambda term: (
                f"{term['name']} (from {'a document' if term['source'] == 'document' else 'data'})"
            ),
        )

    def _decided(self, op: str, named: str | None) -> Planned:
        """One Term certified or rejected."""
        term = self.term(named)
        verb = "Certify" if op == "certify" else "Reject"
        return Planned(
            op=op,
            summary=f"{verb} the Term {term['name']}",
            targets=[Target(label=dal.TERM, id=term["id"], name=term["name"])],
            checks=_checks([(dal.TERM, term, term["name"])]),
        )

    def _term_change(self, op: str, named: str | None, text: str | None) -> Planned:
        """A Term added, renamed, defined or removed."""
        if op == "add_term":
            new = _new_text(named, "the new Term's name")
            if any(
                name_key(term["name"] or "") == name_key(new) for term in self.terms
            ):
                raise Unresolved(f"A Term named {new!r} exists already.")
            definition = " ".join((text or "").split()) or None
            return Planned(
                op=op,
                summary=f"Add the Term {new}"
                + (f": {_short(definition)!r}" if definition else ""),
                name=new,
                text=definition,
            )
        term = self.term(named)
        target = Target(label=dal.TERM, id=term["id"], name=term["name"])
        checks = _checks([(dal.TERM, term, term["name"])])
        if op == "remove_term":
            if term["source"] != "document":
                raise Unresolved(
                    f"{term['name']} stands for a table, and compile makes it "
                    "again: it cannot be removed."
                )
            return Planned(
                op=op,
                summary=f"Remove the Term {term['name']}",
                targets=[target],
                checks=checks,
            )
        if op == "rename_term":
            new = _new_text(text, "the Term's new name")
            if any(
                name_key(other["name"] or "") == name_key(new)
                and other["id"] != term["id"]
                for other in self.terms
            ):
                raise Unresolved(f"A Term named {new!r} exists already.")
            summary = f"Rename the Term {term['name']} to {new}"
        else:
            new = _new_text(text, "the Term's definition")
            summary = f"Define {term['name']} as {_short(new)!r}"
        return Planned(
            op=op, summary=summary, targets=[target], text=new, checks=checks
        )


#: What the Terms page calls a Term's review, as a command reads it.
_WAITING = "waiting for review"


class _Terms(_WithTerms):
    """The Terms page as a command reads it: every Term it lists, under the
    glossary or under data."""

    def __init__(self) -> None:
        self.terms = dal.terms()

    @staticmethod
    def _list(term: dict[str, Any]) -> str:
        return "glossary" if term["glossary"] else "data"

    @staticmethod
    def _review(term: dict[str, Any]) -> str:
        if term["certified"]:
            return CERTIFIED
        return _WAITING if term["state"] == EXTRACTED else "not certified"

    def context(self) -> list[str]:
        lines = ["Terms listed (name, list, review):"]
        lines += [
            f"- {term['name']} ({self._list(term)}, {self._review(term)})"
            for term in self.terms
        ]
        return lines

    def plan(self, operation: TermsOperation) -> Planned:
        op = operation.op
        if op in ("certify_all", "reject_all"):
            return self._all(op, operation.view)
        if op in ("add_term", "rename_term", "define_term", "remove_term"):
            return self._term_change(op, operation.name, operation.text)
        term = self.term(operation.name)
        if op == "certify" and term["certified"]:
            raise Unresolved(f"{term['name']} is certified already.")
        if op == "reject" and term["source"] != "document":
            raise Unresolved(
                f"{term['name']} stands for a table, and compile makes it again: "
                "it cannot be rejected."
            )
        return self._decided(op, term["name"])

    def _all(self, op: str, view: str | None) -> Planned:
        listed = [
            term for term in self.terms if view is None or self._list(term) == view
        ]
        where = {None: "", "glossary": " of the glossary", "data": " from data"}[view]
        if op == "certify_all":
            found = [term for term in listed if not term["certified"]]
            what = f"Terms{where} not certified yet"
        else:
            # A Term from data stands for a table and cannot be rejected.
            found = [
                term
                for term in listed
                if term["source"] == "document" and term["state"] == EXTRACTED
            ]
            what = f"Terms{where} that a document made and nobody decided"
        return _every(op, [(dal.TERM, term, term["name"]) for term in found], what)

    def explain(self, named: str, answering: Answering | None) -> str:
        """What the ontology holds of the Term ``named``: where it is listed
        and its review, its definition, its other names, and what it is
        related to, as the graph query of its neighbours reads them."""
        term = self.term(named)
        listed = (
            "a Term of the glossary"
            if term["glossary"]
            else "a Term from data, which stands for a table"
        )
        parts = [f"{term['name']} is {listed}, {self._review(term)}."]
        definition = " ".join((term["description"] or "").split())
        parts.append(
            f"Definition: {definition.rstrip('.')}."
            if definition
            else "It has no definition yet."
        )
        if term["synonyms"]:
            parts.append(f"Also called: {', '.join(term['synonyms'])}.")
        parts.append(_related(dal.TERM, term["name"], answering))
        return " ".join(parts)


# endregion
# region Taxonomy


class _Taxonomy(_WithTerms):
    """The Taxonomy view as a command reads it."""

    def __init__(self) -> None:
        self.terms = dal.terms()
        self.by_id = {term["id"]: term for term in self.terms}
        self.edges = dal.hierarchy()
        shown = {end for edge in self.edges for end in (edge["source"], edge["target"])}
        self.shown = [term for term in self.terms if term["id"] in shown]

    def context(self) -> list[str]:
        lines = ["Terms shown (name, where from, review state):"]
        lines += [
            f"- {term['name']} ({'document' if term['source'] == 'document' else 'data'}"
            f", {term['state'] or 'no review'})"
            for term in self.shown
        ]
        lines.append("Edges shown (narrower, kind, broader, review state):")
        lines += [
            f"- {self.name(edge['source'])} {edge['kind']} {self.name(edge['target'])}"
            f" ({edge['state']})"
            for edge in self.edges
        ]
        return lines

    def name(self, term_id: str) -> str:
        return (self.by_id.get(term_id) or {}).get("name") or term_id

    def edges_between(
        self, kind: str, source: str, target: str
    ) -> list[dict[str, Any]]:
        return [
            edge
            for edge in self.edges
            if (edge["kind"], edge["source"], edge["target"]) == (kind, source, target)
        ]

    def plan(self, operation: TaxonomyOperation) -> Planned:
        op = operation.op
        if op in ("certify_all", "reject_all"):
            return self._all(op)
        if op in ("add_term", "rename_term", "define_term", "remove_term"):
            return self._term_change(
                op, operation.name or operation.narrower, operation.text
            )
        if (
            op in ("certify", "reject")
            and operation.target in (None, "term")
            and not operation.relation
        ):
            return self._decided(op, operation.name or operation.narrower)
        if operation.relation is None:
            raise Unresolved(
                "Say whether the edge is IS_A (a kind of) or PART_OF (a part of)."
            )
        narrower, broader = self.term(operation.narrower), self.term(operation.broader)
        kind = operation.relation
        described = f"{narrower['name']} {kind} {broader['name']}"
        ends = [
            (dal.TERM, narrower, narrower["name"]),
            (dal.TERM, broader, broader["name"]),
        ]
        if op == "add_edge":
            return Planned(
                op=op,
                summary=f"Add {described}",
                relation=kind,
                targets=[
                    Target(label=dal.TERM, id=narrower["id"], name=narrower["name"]),
                    Target(label=dal.TERM, id=broader["id"], name=broader["name"]),
                ],
                checks=_checks(ends),
            )
        wanted = {
            "remove_edge": lambda state: state != REJECTED,
            "certify": lambda state: state != "certified",
            "reject": lambda state: state != REJECTED,
        }[op]
        edges = [
            edge
            for edge in self.edges_between(kind, narrower["id"], broader["id"])
            if wanted(edge["state"])
        ]
        if not edges:
            raise Unresolved(f"No {described} is stated that this could change.")
        verb = {"remove_edge": "Remove", "certify": "Certify", "reject": "Reject"}[op]
        return Planned(
            op=op,
            summary=f"{verb} {described}"
            + (f" ({len(edges)} statements)" if len(edges) > 1 else ""),
            relation=kind,
            targets=[
                Target(label=kind, id=edge["id"], name=described) for edge in edges
            ],
            checks=_checks((kind, edge, described) for edge in edges),
        )

    def _all(self, op: str) -> Planned:
        terms = [
            (dal.TERM, term, term["name"])
            for term in self.shown
            if term["source"] == "document" and term["state"] == EXTRACTED
        ]
        edges = [
            (
                edge["kind"],
                edge,
                f"{self.name(edge['source'])} {edge['kind']} {self.name(edge['target'])}",
            )
            for edge in self.edges
            if edge["state"] == EXTRACTED
        ]
        return _every(op, [*terms, *edges], "statements shown that nobody decided")


# endregion
# region Processes


class _Processes:
    """The Processes view as a command reads it; ``selected`` is the process
    the member has open, if any."""

    def answer(
        self, question: Question, command: str, answering: Answering | None
    ) -> str:
        return _answered(question, command, answering)

    def __init__(self, selected: str | None) -> None:
        self.processes = dal.processes()
        self.roles = dal.roles()
        self.systems = dal.systems()
        self.rules = dal.rules()
        self.selected = next(
            (process for process in self.processes if process["id"] == selected), None
        )
        self.names = {row["id"]: row["name"] for row in (*self.roles, *self.systems)}
        #: Steps the command's earlier operations add, by process: the next
        #: one it adds goes after them.
        self.adding: dict[str, int] = {}

    def context(self) -> list[str]:
        ordered = sorted(
            self.processes, key=lambda process: process is not self.selected
        )
        lines: list[str] = []
        for process in ordered:
            opened = " (open)" if process is self.selected else ""
            lines.append(
                f"Process {process['name']}{opened} ({process['state']}), steps:"
            )
            for step in process["steps"]:
                performers = ", ".join(self.names.get(r, r) for r in step["roles"])
                used = ", ".join(self.names.get(y, y) for y in step["systems"])
                lines.append(
                    f"  {step['position']}. {_short(step['text'], 120)} ({step['state']})"
                    + (f" by {performers}" if performers else "")
                    + (f" using {used}" if used else "")
                )
            for rule in self.rules_of(process):
                lines.append(f"  Rule: {_short(rule['text'], 160)} ({rule['state']})")
        lines.append("Roles (name, review state):")
        lines += [f"- {role['name']} ({role['state']})" for role in self.roles]
        lines.append("Systems (name, review state):")
        lines += [f"- {system['name']} ({system['state']})" for system in self.systems]
        return lines

    def rules_of(self, process: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            rule for rule in self.rules if process["document_id"] in rule["documents"]
        ]

    def process(self, named: str | None) -> dict[str, Any]:
        if not named:
            if self.selected is not None:
                return self.selected
            if len(self.processes) == 1:
                return self.processes[0]
            raise Unresolved("Say which process.")
        key = name_key(named)
        found = [p for p in self.processes if name_key(p["name"] or "") == key]
        if not found:
            # "the Picking process", or "Process Picking" as the view's line reads.
            key = name_key(_PROCESS_WORD.sub("", named.strip()))
            found = [p for p in self.processes if name_key(p["name"] or "") == key]
        if self.selected is not None and self.selected in found:
            return self.selected
        return _one(found, "process", named, lambda p: f"{p['name']} ({p['id'][:8]})")

    def step(
        self, process: dict[str, Any], position: int | None, words: str | None
    ) -> dict[str, Any]:
        if position is not None:
            found = [s for s in process["steps"] if s["position"] == position]
            return _one(
                found,
                "step",
                f"{position} of {process['name']}",
                lambda s: str(s["position"]),
            )
        if not words:
            raise Unresolved(f"Say which step of {process['name']}, by its number.")
        needle = " ".join(words.lower().split())
        found = [
            s
            for s in process["steps"]
            if needle in " ".join((s["text"] or "").lower().split())
        ]
        return _one(
            found, "step", words, lambda s: f"{s['position']}. {_short(s['text'])}"
        )

    def held(self, kind: _Tied) -> list[dict[str, Any]]:
        return self.systems if kind is _SYSTEM else self.roles

    def _held_as(self, kind: _Tied, named: str | None) -> dict[str, Any] | None:
        """The role or the system the graph holds under ``named``, if any."""
        key = name_key(named or "")
        return next(
            (
                row
                for row in self.held(kind)
                if named and name_key(row["name"] or "") == key
            ),
            None,
        )

    def tied(self, kind: _Tied, named: str | None) -> dict[str, Any]:
        """The role or the system ``named``."""
        if not named:
            raise Unresolved(f"A {kind.word} is missing from the command.")
        key = name_key(named)
        found = [row for row in self.held(kind) if name_key(row["name"] or "") == key]
        return _one(found, kind.word, named, lambda row: row["name"])

    def rule(self, words: str | None, process: dict[str, Any] | None) -> dict[str, Any]:
        if not words:
            raise Unresolved("Say which business rule, with some of its words.")
        pool = self.rules_of(process) if process is not None else self.rules
        needle = " ".join(words.lower().split())
        found = [
            r for r in pool if " ".join((r["text"] or "").lower().split()) == needle
        ]
        if not found:
            found = [
                r for r in pool if needle in " ".join((r["text"] or "").lower().split())
            ]
        return _one(found, "business rule", _short(words), lambda r: _short(r["text"]))

    def _steps_checks(
        self, process: dict[str, Any]
    ) -> list[tuple[str, dict[str, Any], str]]:
        return [
            (dal.PROCESS, process, process["name"]),
            (dal.HAS_STEP, process, f"the steps of {process['name']}"),
        ] + [
            (dal.STEP, step, f"step {step['position']} of {process['name']}")
            for step in process["steps"]
        ]

    def plan(self, operation: ProcessOperation) -> Planned:
        op = operation.op
        if op in ("certify_all", "reject_all"):
            return self._all(op, operation)
        if op in ("certify", "reject"):
            return self._decide(op, operation)
        if op in ("rename_role", "rename_system", "remove_role", "remove_system"):
            kind = _tied(op)
            found = self.tied(kind, _name_of(kind, operation))
            target = Target(label=kind.label, id=found["id"], name=found["name"])
            checks = _checks([(kind.label, found, found["name"])])
            if op.startswith("remove"):
                return Planned(
                    op=op,
                    summary=f"Remove the {kind.word} {found['name']}",
                    targets=[target],
                    checks=checks,
                )
            new = _new_text(operation.text, f"the {kind.word}'s new name")
            if any(
                name_key(other["name"] or "") == name_key(new)
                and other["id"] != found["id"]
                for other in self.held(kind)
            ):
                raise Unresolved(f"A {kind.word} named {new!r} exists already.")
            return Planned(
                op=op,
                summary=f"Rename the {kind.word} {found['name']} to {new}",
                targets=[target],
                text=new,
                checks=checks,
            )
        if op in ("edit_rule", "remove_rule"):
            process = self.process(operation.process) if operation.process else None
            rule = self.rule(operation.rule, process)
            target = Target(label=dal.RULE, id=rule["id"], name=_short(rule["text"]))
            checks = _checks([(dal.RULE, rule, target.name)])
            if op == "remove_rule":
                return Planned(
                    op=op,
                    summary=f"Remove the rule {target.name!r}",
                    targets=[target],
                    checks=checks,
                )
            new = _new_text(operation.text, "the rule's new text")
            return Planned(
                op=op,
                summary=f"Rewrite the rule {target.name!r} as {_short(new)!r}",
                targets=[target],
                text=new,
                checks=checks,
            )
        if op == "add_process":
            new = _new_text(
                operation.text or operation.name or operation.process,
                "the new process's name",
            )
            same = [
                p for p in self.processes if name_key(p["name"] or "") == name_key(new)
            ]
            if any(process["state"] != REJECTED for process in same):
                raise Unresolved(f"A process named {new!r} exists already.")
            if same:
                raise Unresolved(
                    f"The process {same[0]['name']} was rejected: certify it to "
                    "bring it back."
                )
            return Planned(op=op, summary=f"Add the process {new}", text=new)
        process = self.process(
            operation.process or (operation.name if op == "remove_process" else None)
        )
        if op == "remove_process":
            steps = len(process["steps"])
            return Planned(
                op=op,
                summary=f"Remove the process {process['name']}"
                + (f" and its {plural(steps, 'step')}" if steps else ""),
                targets=[
                    Target(label=dal.PROCESS, id=process["id"], name=process["name"])
                ],
                process=process["id"],
                checks=_checks(self._steps_checks(process)),
            )
        if op in ("assign_role", "unassign_role", "assign_system", "unassign_system"):
            return self._tie(op, operation, process)
        if op == "add_rule":
            if not process["document_id"]:
                # A rule is of a document, which ties it to the document's processes.
                raise Unresolved(
                    f"{process['name']} was added here and belongs to no document, "
                    "so it takes no business rule."
                )
            new = _new_text(operation.text, "the rule's text")
            return Planned(
                op=op,
                summary=f"Add the rule {_short(new)!r} to {process['name']}",
                process=process["id"],
                text=new,
                checks=_checks([(dal.PROCESS, process, process["name"])]),
            )
        if op == "edit_text":
            if operation.target == "process":
                new = _new_text(operation.text, "the process's new name")
                return Planned(
                    op=op,
                    summary=f"Rename the process {process['name']} to {new}",
                    targets=[
                        Target(
                            label=dal.PROCESS, id=process["id"], name=process["name"]
                        )
                    ],
                    text=new,
                    checks=_checks([(dal.PROCESS, process, process["name"])]),
                )
            step = self.step(process, operation.position, operation.name)
            new = _new_text(operation.text, "the step's new text")
            return Planned(
                op=op,
                summary=f"Rewrite step {step['position']} of {process['name']} as {_short(new)!r}",
                targets=[
                    Target(label=dal.STEP, id=step["id"], name=_short(step["text"]))
                ],
                process=process["id"],
                text=new,
                checks=_checks(
                    [(dal.STEP, step, f"step {step['position']} of {process['name']}")]
                ),
            )
        checks = _checks(self._steps_checks(process))
        last = len(process["steps"])
        if op == "add_step":
            new = _new_text(operation.text, "the new step's text")
            end = last + self.adding.get(process["id"], 0) + 1
            position = min(max(operation.position or end, 1), end)
            self.adding[process["id"]] = end - last
            role = " ".join((operation.name or "").split()) or None
            system = " ".join((operation.system or "").split()) or None
            for kind, named in ((_ROLE, role), (_SYSTEM, system)):
                held = self._held_as(kind, named)
                if held is None:
                    continue
                if held["state"] == REJECTED:
                    raise Unresolved(
                        f"The {kind.word} {held['name']} was rejected: "
                        "certify it first."
                    )
                # Read with the step, so that a rejection made since stops the apply.
                checks = checks + _checks([(kind.label, held, held["name"])])
            return Planned(
                op=op,
                summary=f"Add step {position} to {process['name']}: {_short(new)!r}"
                + (f", performed by {role}" if role else "")
                + (f", using {system}" if system else ""),
                process=process["id"],
                position=position,
                text=new,
                role=role,
                system=system,
                checks=checks,
            )
        step = self.step(process, operation.position, operation.name)
        target = Target(label=dal.STEP, id=step["id"], name=_short(step["text"]))
        if op == "remove_step":
            return Planned(
                op=op,
                summary=f"Remove step {step['position']} of {process['name']}: {target.name!r}",
                targets=[target],
                process=process["id"],
                checks=checks,
            )
        if operation.to_position is None:
            raise Unresolved("Say the number of the other step.")
        if op == "move_step":
            position = min(max(operation.to_position, 1), last)
            return Planned(
                op=op,
                summary=f"Move step {step['position']} of {process['name']} to {position}",
                targets=[target],
                process=process["id"],
                position=position,
                checks=checks,
            )
        other = self.step(process, operation.to_position, None)
        if other["id"] == step["id"]:
            raise Unresolved("A step cannot follow itself.")
        described = (
            f"step {step['position']} to step {other['position']} of {process['name']}"
        )
        verb = "Link" if op == "link_steps" else "Unlink"
        return Planned(
            op=op,
            summary=f"{verb} {described}",
            relation=dal.NEXT,
            targets=[
                target,
                Target(label=dal.STEP, id=other["id"], name=_short(other["text"])),
            ],
            process=process["id"],
            checks=checks,
        )

    def _tie(
        self, op: str, operation: ProcessOperation, process: dict[str, Any]
    ) -> Planned:
        """A role put on a step or taken off it, or a system a step uses or
        no longer does; the apply adds a role or a system no one has the
        name of."""
        kind = _tied(op)
        taking = op.startswith("unassign")
        step = self.step(process, operation.position, None)
        where = f"step {step['position']} of {process['name']}"
        on_step = Target(label=dal.STEP, id=step["id"], name=_short(step["text"]))
        read = (dal.STEP, step, where)
        named = " ".join((_name_of(kind, operation) or "").split())
        if not named and taking:
            # A model leaves out the name as readily as the member does.
            named = self._only(kind, step, where)
        named = _new_text(named, f"the {kind.word}")
        if not taking and not any(
            name_key(row["name"] or "") == name_key(named) for row in self.held(kind)
        ):
            return Planned(
                op=op,
                summary=kind.added.format(name=named, where=where),
                relation=kind.relation,
                targets=[on_step],
                process=process["id"],
                text=named,
                checks=_checks([read]),
            )
        found = self.tied(kind, named)
        tied = found["id"] in step[kind.of_step]
        if taking and not tied:
            raise Unresolved(kind.has_not.format(name=found["name"], where=where))
        if not taking and tied:
            raise Unresolved(kind.has.format(name=found["name"], where=where))
        if not taking and found["state"] == REJECTED:
            raise Unresolved(
                f"The {kind.word} {found['name']} was rejected: certify it first."
            )
        words = kind.taken if taking else kind.put
        return Planned(
            op=op,
            summary=words.format(name=found["name"], where=where),
            relation=kind.relation,
            targets=[
                Target(label=kind.label, id=found["id"], name=found["name"]),
                on_step,
            ],
            process=process["id"],
            checks=_checks([(kind.label, found, found["name"]), read]),
        )

    def _only(self, kind: _Tied, step: dict[str, Any], where: str) -> str:
        """The name of the one role that performs ``step``, or of the one
        system it uses."""
        names = sorted(self.names.get(found, found) for found in step[kind.of_step])
        if not names:
            raise Unresolved(kind.none.format(where=where))
        if len(names) > 1:
            raise Unresolved(
                kind.several.format(
                    count=len(names), where=where, names=", ".join(names)
                )
            )
        return names[0]

    def _decide(self, op: str, operation: ProcessOperation) -> Planned:
        verb = "Certify" if op == "certify" else "Reject"
        # What is named is meant, and not the process that holds it.
        target = operation.target or next(
            (kind for kind in ("rule", "system") if getattr(operation, kind)),
            "process",
        )
        if target in ("role", "system"):
            kind = _SYSTEM if target == "system" else _ROLE
            row = self.tied(kind, _name_of(kind, operation))
            found = (kind.label, row, f"the {kind.word} {row['name']}")
        elif target == "rule":
            process = self.process(operation.process) if operation.process else None
            rule = self.rule(operation.rule or operation.text, process)
            found = (dal.RULE, rule, f"the rule {_short(rule['text'])!r}")
        elif target == "step":
            process = self.process(operation.process)
            step = self.step(process, operation.position, operation.name)
            found = (dal.STEP, step, f"step {step['position']} of {process['name']}")
        elif target == "process":
            process = self.process(operation.process or operation.name)
            found = (dal.PROCESS, process, f"the process {process['name']}")
        else:
            raise Unresolved(f"The Processes view does not {op} a {target}.")
        label, row, name = found
        return Planned(
            op=op,
            summary=f"{verb} {name}",
            targets=[Target(label=label, id=row["id"], name=name)],
            checks=_checks([found]),
        )

    def _all(self, op: str, operation: ProcessOperation) -> Planned:
        if operation.scope == "process" or operation.process:
            processes = [self.process(operation.process)]
            where = f"in {processes[0]['name']}"
        else:
            processes = self.processes
            where = "shown that nobody decided"
        found: list[tuple[str, dict[str, Any], str]] = []
        seen: set[str] = set()
        for process in processes:
            found.append((dal.PROCESS, process, process["name"]))
            for step in process["steps"]:
                found.append(
                    (dal.STEP, step, f"step {step['position']} of {process['name']}")
                )
                for kind in (_ROLE, _SYSTEM):
                    held = {row["id"]: row for row in self.held(kind)}
                    found += [
                        (kind.label, held[tied], held[tied]["name"])
                        for tied in step[kind.of_step]
                        if tied in held
                    ]
            found += [
                (dal.RULE, rule, _short(rule["text"]))
                for rule in self.rules_of(process)
            ]
        undecided = []
        for entry in found:
            if entry[1]["state"] == EXTRACTED and entry[1]["id"] not in seen:
                seen.add(entry[1]["id"])
                undecided.append(entry)
        return _every(op, undecided, f"statements {where}")


# endregion
# region Analysis

#: A suggested question's state, in the words of a sentence about it.
_DECISION = {
    s.ANALYSIS_STATE_SUGGESTED: "waiting for a decision",
    s.ANALYSIS_STATE_CERTIFIED: "certified",
    s.ANALYSIS_STATE_REJECTED: "rejected",
}


class _Analysis:
    """The Analysis page as a command reads it: the questions the ontology
    suggested, the rejected ones among them, which the page leaves out."""

    def __init__(self) -> None:
        self.analyses = analyses_dal.list_suggestions()

    def context(self) -> list[str]:
        lines = ["Suggested questions (name, state):"]
        lines += [
            f"- {analysis['name']} ({analysis['state']})" for analysis in self.analyses
        ]
        return lines

    def analysis(self, named: str | None) -> dict[str, Any]:
        if not named:
            raise Unresolved("A suggested question is missing from the command.")
        key = name_key(named)
        found = [a for a in self.analyses if name_key(a["name"] or "") == key]
        if not found:
            found = [a for a in self.analyses if key in name_key(a["name"] or "")]
        return _one(
            found,
            "suggested question",
            named,
            lambda analysis: f"{analysis['name']} ({analysis['state']})",
        )

    def plan(self, operation: AnalysisOperation) -> Planned:
        op = operation.op
        if op in ("certify_all", "reject_all"):
            undecided = [
                (dal.ANALYSIS, analysis, analysis["name"])
                for analysis in self.analyses
                if analysis["state"] == s.ANALYSIS_STATE_SUGGESTED
            ]
            return _every(op, undecided, "suggested questions that nobody decided")
        analysis = self.analysis(operation.name)
        wanted = (
            s.ANALYSIS_STATE_CERTIFIED if op == "certify" else s.ANALYSIS_STATE_REJECTED
        )
        if analysis["state"] == wanted:
            raise Unresolved(f"{analysis['name']} is {wanted} already.")
        verb = "Certify" if op == "certify" else "Reject"
        return Planned(
            op=op,
            summary=f"{verb} the question {analysis['name']}",
            targets=[
                Target(label=dal.ANALYSIS, id=analysis["id"], name=analysis["name"])
            ],
            checks=_checks([(dal.ANALYSIS, analysis, analysis["name"])]),
        )

    def answer(
        self, question: AnalysisQuestion, command: str, answering: Answering | None
    ) -> str:
        """How many suggested questions there are, or which, in the state the
        command has a word for; without one, those the page lists."""
        state = _said(question.state, command, _ANALYSIS_STATE_WORDS)
        found = [
            analysis
            for analysis in self.analyses
            if (
                analysis["state"] == state
                if state
                else analysis["state"] != s.ANALYSIS_STATE_REJECTED
            )
        ]
        noun = plural(len(found), "suggested question")
        which = f" {_DECISION[state]}" if state else " listed"
        verb = "is" if len(found) == 1 else "are"
        head = f"There {verb} {noun}{which}"
        if question.query == "count" or not found:
            return f"{head}."
        names = ", ".join(f'"{analysis["name"]}"' for analysis in found[:LISTED])
        more = (
            f", and {len(found) - LISTED} more the page lists"
            if len(found) > LISTED
            else ""
        )
        return f"{head}: {names}{more}."

    def explain(self, named: str, answering: Answering | None) -> str:
        """What the ontology holds of the suggested question ``named``: its
        state, its description, and what its query reads of the semantic
        layer."""
        analysis = self.analysis(named)
        query = analysis["structured_query"] or {}
        parts = [
            f"{analysis['name']} is a question the ontology suggested, "
            f"{_DECISION.get(analysis['state'], analysis['state'])}."
        ]
        described = " ".join((analysis["description"] or "").split())
        if described:
            parts.append(f"{described.rstrip('.')}.")
        asked = " ".join(str(query.get("question") or "").split())
        if asked and name_key(asked) != name_key(analysis["name"] or ""):
            parts.append(f"It asks: {asked.rstrip('.?')}?")
        reads = _query_words(query)
        if reads:
            parts.append(f"Its query reads {reads}.")
        if query.get("name"):
            certified = analysis["state"] == s.ANALYSIS_STATE_CERTIFIED
            parts.append(
                f"{'It is' if certified else 'Certified, it becomes'} the saved "
                f"query {query['name']} of the semantic project and an example the "
                "chat retrieves; rejected, it is never suggested again."
            )
        return " ".join(parts)


def _query_words(query: dict[str, Any]) -> str:
    """A semantic query in words: its metrics and their table, what they are
    grouped by, its conditions, its order and its row limit."""
    metrics = ", ".join(query.get("metrics") or [])
    if not metrics:
        return ""
    text = f"the metrics {metrics}"
    if query.get("table"):
        text += f" of the table {query['table']}"
    if query.get("database"):
        text += f" of the database {query['database']}"
    if query.get("group_by"):
        text += ", by " + ", ".join(query["group_by"])
    if query.get("where"):
        text += ", where " + " and ".join(query["where"])
    if query.get("order_by"):
        text += ", ordered by " + ", ".join(query["order_by"])
    if query.get("limit") is not None:
        text += f", at most {plural(int(query['limit']), 'row')}"
    return text


# endregion


def _related(label: str, name: str, answering: Answering | None) -> str:
    """What the item of ``label`` named ``name`` is related to, one step
    away, as the graph query of an item's neighbours reads it: its sentence,
    then the first :data:`RELATED` relationships in words."""
    asked = graph_queries.check(
        GraphAsked(
            query=graph_queries.NEIGHBOURS,
            type=label,
            types=None,
            name=name,
            to=None,
            to_type=None,
            state=None,
            document=None,
            contains=None,
            depth=1,
            relationship=None,
            missing=None,
            offset=None,
            page_size=None,
        )
    )
    if isinstance(asked, str):
        return ""
    try:
        found = (answering or graph_queries.GraphQueries().answer)(asked)
    except graph_queries.TimedOut:
        return "What it is related to took too long to read; ask again."
    stated = [str(row["statement"]) for row in found.rows if row.get("statement")]
    if not stated:
        return found.text
    more = (
        f"; and {len(stated) - RELATED} more, which the chat lists"
        if len(stated) > RELATED
        else ""
    )
    return f"{found.text} {'; '.join(stated[:RELATED])}{more}."


def _name_of(kind: _Tied, operation: ProcessOperation) -> str | None:
    """The name ``operation`` gives the role or the system: a system's is
    its own field, which a model fills less surely than ``name``."""
    return (operation.system or operation.name) if kind is _SYSTEM else operation.name


def _new_text(text: str | None, what: str) -> str:
    text = " ".join((text or "").split())
    if not text:
        raise Unresolved(f"Say {what}.")
    return text


def _every(
    op: str, found: list[tuple[str, dict[str, Any], str]], where: str
) -> Planned:
    if not found:
        raise Unresolved(f"There are no {where} to {op.removesuffix('_all')}.")
    verb = "Certify" if op == "certify_all" else "Reject"
    kept = found[:MAX_OBJECTS]
    more = (
        f", the first {MAX_OBJECTS} of {len(found)}: at most {MAX_OBJECTS} at a time"
        if len(found) > MAX_OBJECTS
        else ""
    )
    return Planned(
        op=op,
        summary=f"{verb} {len(kept)} {where}{more}",
        targets=[
            Target(label=label, id=row["id"], name=name) for label, row, name in kept
        ],
        checks=_checks(kept),
    )


_RULES = {
    TAXONOMY: """\
You turn a member's command about the taxonomy of an ontology into operations. \
The taxonomy is Terms and two kinds of edges between them: IS_A (the narrower \
Term is a kind of the broader one) and PART_OF (the narrower Term is a part of \
the broader one). The operations, and the fields each uses:
- add_edge: relation, narrower, broader.
- remove_edge: relation, narrower, broader.
- certify, reject: a Term (target term, name) or an edge (target edge, \
relation, narrower, broader).
- certify_all, reject_all: every statement shown that nobody decided.
- add_term: name, and text, its definition, when the command gives one. \
rename_term: name, text (its new name). define_term: name, text (its \
definition, word for word). remove_term: name.
The lines below show only the Terms that have an edge; the others can be named \
in every operation too.""",
    PROCESSES: """\
You turn a member's command about business processes into operations. A \
process has numbered steps, a role performs a step, and business rules belong \
to the process's documents. The operations, and the fields each uses:
- add_process: text (the new process's name; its steps come with add_step). \
remove_process: process.
- rename_role: name (the role), text (its new name). remove_role: name.
- edit_text: target process with process and text (its new name), or target \
step with process, position and text (its new text).
- certify, reject: target process (process), step (process, position), role \
(name), system (system) or rule (rule: words of it, process if named).
- certify_all, reject_all: scope process (process, or the one open) or tab.
- add_step: process, position (where it goes; null for the end), text, and \
when the command says them name, the role that performs it, and system, the \
system it uses.
- remove_step: process, position.
- move_step: process, position, to_position.
- link_steps, unlink_steps: process, position (from), to_position (to).
- add_rule: process, text. edit_rule: rule, text. remove_rule: rule.
- assign_role: name (the role that performs the step, which is added when \
no role has the name), process, position (the step). unassign_role: name \
(the role), process, position: the role no longer performs the step; \
"remove the Picker from step 2 of Picking" is name Picker, process Picking, \
position 2.
- assign_system: system (the system the step uses, which is added when no \
system has the name), process, position. unassign_system: system, process, \
position: the step no longer uses it. rename_system: system, text (its new \
name). remove_system: system.""",
    TERMS: """\
You turn a member's command on the Terms page of an ontology into operations. \
The page lists every Term in one of two lists: the glossary (a document made \
the Term, or a person edited or certified it) or data (the Term stands for a \
table). The operations, and the fields each uses:
- certify, reject: name (the Term). A Term from data cannot be rejected.
- certify_all: every Term listed that is not certified yet. reject_all: every \
Term a document made that nobody decided. Give view, glossary or data, only \
when the command names one of the two lists.
- add_term: name, and text, its definition, when the command gives one. \
rename_term: name, text (its new name). define_term: name, text (its \
definition, word for word). remove_term: name.""",
    ANALYSIS: """\
You turn a member's command on the Analysis page of an ontology into \
operations. The page lists the questions the ontology suggested for its chat, \
each suggested (waiting for a decision), certified or rejected. The \
operations, and the fields each uses:
- certify, reject: name (the question's name, as shown).
- certify_all, reject_all: every suggested question that nobody decided.""",
}

#: What a refusal says the view takes, so that the next command can be one.
_FIELDS = "The operations, and the fields each uses:\n"


def fields(tab: str) -> str:
    """What each operation of the view ``tab`` takes, as the view's model is
    told it."""
    return _RULES[tab].partition(_FIELDS)[2]


_TAKES = {
    TAXONOMY: (
        "This view takes: add, rename, define or remove a Term, add or remove "
        "an IS_A or PART_OF edge between two Terms, certify or reject a Term "
        "or an edge, or all that nobody decided, and questions on how many or "
        "which items the ontology holds. Processes, steps, roles, systems and "
        "business rules are changed in the Processes view."
    ),
    PROCESSES: (
        "This view takes: add, rename or remove a process, rename or remove a "
        "role or a system, say which role performs a step and which system it "
        "uses, or no longer, rewrite, add, remove, move, link or unlink steps, "
        "add, rewrite or remove a business rule, certify or reject a process, "
        "step, role, system or rule, or all that nobody decided, and questions "
        "on how many or which items the ontology holds. Terms and their edges "
        "are changed in the Taxonomy view."
    ),
    TERMS: (
        "This page takes: certify or reject a Term, or all that nobody decided, "
        "add, rename, define or remove a Term, questions on how many or which "
        'items the ontology holds, and "explain" with a Term\'s name. IS_A and '
        "PART_OF edges between Terms are changed in the Taxonomy view."
    ),
    ANALYSIS: (
        "This page takes: certify or reject a suggested question, or all that "
        'nobody decided, how many or which there are, and "explain" with a '
        "question's name."
    ),
}

_COPY = """
Copy names, numbers and texts from the command as the member wrote them; \
never invent a name, and leave a field null when the command does not give it. \
One operation per change: "certify Backorder and Order line" is two. The app \
looks every name up in the whole ontology and says so when it holds none: \
plan the change of a name that the lines below do not show, never refuse it.
"""

_ASKS = """
A command that asks what the ontology holds and changes nothing gets no \
operations and a question, which the app answers from the whole ontology, \
never you from the lines below: count for how many items of a type there \
are, list for which, gaps for the items that lack something, also when it \
asks how many lack it. "How many processes are missing a role?" is gaps of \
Process, missing role. "Which steps have no role?" is gaps of Step, missing \
role. "How many certified roles are there?" is count of Role, state \
certified. "Which Terms have no definition?" is gaps of Term, missing \
definition.
"""

_ASKS_ANALYSIS = """
A command that asks how many suggested questions there are, or which, and \
changes nothing gets no operations and a question, which the app answers, \
never you from the lines below: count for how many, list for which, with \
state when the command names one. "How many are waiting for a decision?" is \
count, state suggested. "Which questions are certified?" is list, state \
certified.
"""

_EXPLAINS = """
A command that asks what one item is or means and changes nothing, such as \
"explain Backorder to me", "what is a Tote?" or "tell me about Late orders", \
gets no operations, no question, and explain with the item's name as the \
member wrote it. The app writes the explanation from the ontology, never you.
"""

_ELSE = """
A command that asks for anything else, such as reading the rows of the \
data, changing data, a change another view makes, or both a change and \
a question, gets no operations and no question: say in not_understood what \
you cannot do.
"""

_SHOWN = """
What the view shows follows; it may be cut. After it may come the member's \
earlier commands in this view, oldest first, each with the answer it got, \
the changes its preview showed and what became of them. Use them only to \
read what the new command refers to, such as "it", "that step", "the first \
one", "the same for step 2" or "yes, do it", and write the names, numbers \
and texts they stand for out in the fields. Never add a change of an \
earlier command that the new command does not ask for. A command that asks \
for the same change again, in the same words too, is done like any other: a \
change that was shown and not applied, cancelled or refused was not made."""

#: What the model is told for each view: its operations, then what a
#: question, an explanation and anything else get.
_INSTRUCTIONS = {
    TAXONOMY: _RULES[TAXONOMY] + _COPY + _ASKS + _ELSE + _SHOWN,
    PROCESSES: _RULES[PROCESSES] + _COPY + _ASKS + _ELSE + _SHOWN,
    TERMS: _RULES[TERMS] + _COPY + _ASKS + _EXPLAINS + _ELSE + _SHOWN,
    ANALYSIS: _RULES[ANALYSIS] + _COPY + _ASKS_ANALYSIS + _EXPLAINS + _ELSE + _SHOWN,
}


def _remembered(earlier: Sequence[Turn]) -> list[str]:
    """The last :data:`REMEMBERED` of ``earlier``, oldest first, as the
    model reads them."""
    kept = list(earlier)[-REMEMBERED:]
    if not kept:
        return []
    lines = ["", "The member's earlier commands in this view, oldest first:"]
    for number, turn in enumerate(kept, 1):
        lines.append(f"{number}. Command: {_short(turn.command, TURN_COMMAND)}")
        lines.append(f"   Answer: {_short(turn.answer, TURN_ANSWER)}")
        if turn.changes:
            lines.append(f"   Changes shown: {'; '.join(turn.changes)}")
            lines.append(f"   Outcome: {turn.outcome}")
    return lines


def _messages(
    tab: str, context: list[str], command: str, earlier: Sequence[Turn] = ()
) -> list[BaseMessage]:
    shown = context[:CONTEXT_LINES]
    if len(context) > CONTEXT_LINES:
        shown.append(f"({len(context) - CONTEXT_LINES} more lines not shown)")
    shown += _remembered(earlier)
    return [
        SystemMessage(content=_INSTRUCTIONS[tab]),
        HumanMessage(content="\n".join(shown) + f"\n\nThe command: {command}"),
    ]


#: Words of a command that ask for the items in a review state.
_STATE_WORDS = {
    "certified": ("certif",),
    "extracted": ("extract", "review", "decided", "waiting"),
}
#: The same for the states of a suggested question.
_ANALYSIS_STATE_WORDS = {
    s.ANALYSIS_STATE_SUGGESTED: ("suggest", "review", "decided", "decision", "waiting"),
    s.ANALYSIS_STATE_CERTIFIED: ("certif",),
    s.ANALYSIS_STATE_REJECTED: ("reject",),
}
_TOO_LONG = (
    "A name of the command is longer than 200 characters, or a text longer "
    "than 2000: shorten it."
)
#: Words of a command that asks to have an item explained.
_EXPLAIN_WORDS = ("explain", "what is", "what are", "what does", "describe", "mean")


def _said(
    state: str | None, command: str, words: dict[str, tuple[str, ...]]
) -> str | None:
    """``state``, when the command has one of its ``words``: a model fills
    the field for a command that names no state too."""
    said = command.casefold()
    return state if any(word in said for word in words.get(state or "", ())) else None


def _state(question: Question, command: str) -> str | None:
    """The review state the question asks for, when the command has a word
    for it."""
    return _said(question.state, command, _STATE_WORDS)


def _answered(question: Question, command: str, answering: Answering | None) -> str:
    """The answer to ``question``: the sentence of its graph query, then the
    names it found, the first :data:`LISTED` of them."""
    asked = graph_queries.check(
        GraphAsked(
            query=question.query,
            type=question.type,
            types=None,
            name=None,
            to=None,
            to_type=None,
            state=_state(question, command),
            document=None,
            contains=None,
            depth=None,
            relationship=None,
            missing=question.missing,
            offset=None,
            page_size=LISTED,
        )
    )
    if isinstance(asked, str):
        return f"I cannot answer that: {asked}."
    try:
        found = (answering or graph_queries.GraphQueries().answer)(asked)
    except graph_queries.TimedOut:
        return (
            f"The question ran past {graph_queries.TIMEOUT_SECONDS:g} s and was "
            "stopped. Ask about less at a time."
        )
    # No earlier command is read with the next one, so "the next page" would
    # name nothing here.
    text = found.text.replace(graph_queries.NEXT_PAGE, "the chat lists the rest")
    names = [f'"{row["name"]}"' for row in found.rows if row.get("name")]
    return f"{text} {', '.join(names)}." if names else text


def interpret(
    tab: str,
    command: str,
    *,
    selected: str | None = None,
    earlier: Sequence[Turn] = (),
    ask: Ask | None = None,
    answering: Answering | None = None,
) -> Plan:
    """The operations ``command`` asks of the view ``tab``, resolved against
    the graph bound now, or the answer to the question it asks instead, or
    on the Terms and Analysis pages the explanation of the item it names;
    ``selected`` is the process the member has open in the Processes view,
    ``earlier`` the member's commands in the view before this one, oldest
    first. ``ask`` stands in for the strong model, ``answering`` for the
    graph queries."""
    view: _Taxonomy | _Processes | _Terms | _Analysis
    schema: type[BaseModel]
    if tab == TAXONOMY:
        view, schema = _Taxonomy(), TaxonomyAnswer
    elif tab == PROCESSES:
        view, schema = _Processes(selected), ProcessAnswer
    elif tab == TERMS:
        view, schema = _Terms(), TermsAnswer
    else:
        view, schema = _Analysis(), AnalysisAnswer
    answer = (ask or _strong_model)(
        _messages(tab, view.context(), command, earlier), schema
    )
    if not isinstance(answer, schema):
        return Plan("The model did not answer; nothing was changed. Try again.")
    if not answer.operations and not answer.not_understood:
        explain = getattr(answer, "explain", None)
        asks_to = any(word in command.casefold() for word in _EXPLAIN_WORDS)
        # A model fills explain beside a question as readily as alone.
        if explain and (asks_to or not answer.question):
            try:
                return Plan(view.explain(explain.name, answering))  # type: ignore[union-attr]
            except Unresolved as problem:
                return Plan(str(problem))
        if answer.question:
            return Plan(view.answer(answer.question, command, answering))  # type: ignore[arg-type]
    if answer.not_understood or not answer.operations:
        reason = answer.not_understood or "the command asks for nothing I can do here"
        # The model ends its sentence itself as often as not.
        return Plan(
            f"I cannot do that: {reason.rstrip(' .')}. Nothing was changed. "
            f"{_TAKES[tab]}"
        )
    planned: list[Planned] = []
    problems: list[str] = []
    for operation in answer.operations:
        try:
            planned.append(view.plan(operation))  # type: ignore[arg-type]
        except Unresolved as problem:
            problems.append(str(problem))
        except ValidationError:
            # A name or a text longer than a preview holds.
            problems.append(_TOO_LONG)
    if problems:
        return Plan(" ".join(problems) + " Nothing was changed.")
    processes = view.processes if isinstance(view, _Processes) else []
    changed = changed_objects(planned, processes)
    for operation, objects in zip(planned, changed, strict=True):
        operation.count = len(objects)
    count = len(set().union(*changed))
    if count > MAX_OBJECTS:
        return Plan(
            f"That changes {count} objects, more than {MAX_OBJECTS} at a time: "
            "narrow the command. Nothing was changed."
        )
    return Plan(
        f"{len(planned)} {'change' if len(planned) == 1 else 'changes'}, "
        f"{count} {'object' if count == 1 else 'objects'}: Apply to make them.",
        planned,
        count,
    )
