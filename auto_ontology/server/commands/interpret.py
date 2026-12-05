# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A member's command in the Taxonomy or Processes view, as the operations
it asks for (HWORKS-3744).

The system's strong model reads the command with the names and states of
what the view shows, at most :data:`CONTEXT_LINES` lines of it and never a
value of the data, and answers operations of the view's closed set
(:mod:`.operations`) by name. The names are resolved to ids here, against
the graph: a Term by its name, then by a synonym, which holds its
translations; a process, a role by name; a step by its process and number;
a business rule by its words. A command with a part the model cannot map,
or a name that matches nothing or more than one object, is answered with
what went wrong and plans nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from auto_ontology.dal import commands as dal
from auto_ontology.documents.items import EXTRACTED, REJECTED, name_key
from auto_ontology.server.commands.apply import changed_objects
from auto_ontology.server.commands.operations import (
    MAX_OBJECTS,
    PROCESSES,
    TAXONOMY,
    Check,
    Planned,
    ProcessAnswer,
    ProcessOperation,
    Target,
    TaxonomyAnswer,
    TaxonomyOperation,
)

#: Lines of the view's names and states the model is shown at most.
CONTEXT_LINES = 400
#: Candidates an ambiguous name lists.
CANDIDATES = 5
#: The answer in the Processes view before any process: every operation of
#: its set names a process, or a role, step or rule of one.
NO_PROCESS = (
    "There is no process yet: the documents job adds the processes your "
    "documents describe. Nothing was changed."
)

Ask = Callable[[list[BaseMessage], type[BaseModel]], BaseModel | None]


class Unresolved(ValueError):
    """A name of the model's answer matches no object, or several."""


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


# region Taxonomy


class _Taxonomy:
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
        if (
            op in ("certify", "reject")
            and operation.target in (None, "term")
            and not operation.relation
        ):
            term = self.term(operation.name or operation.narrower)
            verb = "Certify" if op == "certify" else "Reject"
            return Planned(
                op=op,
                summary=f"{verb} the Term {term['name']}",
                targets=[Target(label=dal.TERM, id=term["id"], name=term["name"])],
                checks=_checks([(dal.TERM, term, term["name"])]),
            )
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

    def __init__(self, selected: str | None) -> None:
        self.processes = dal.processes()
        self.roles = dal.roles()
        self.rules = dal.rules()
        self.selected = next(
            (process for process in self.processes if process["id"] == selected), None
        )
        self.role_names = {role["id"]: role["name"] for role in self.roles}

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
                performers = ", ".join(
                    self.role_names.get(role, role) for role in step["roles"]
                )
                lines.append(
                    f"  {step['position']}. {_short(step['text'], 120)} ({step['state']})"
                    + (f" by {performers}" if performers else "")
                )
            for rule in self.rules_of(process):
                lines.append(f"  Rule: {_short(rule['text'], 160)} ({rule['state']})")
        lines.append("Roles (name, review state):")
        lines += [f"- {role['name']} ({role['state']})" for role in self.roles]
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

    def role(self, named: str | None) -> dict[str, Any]:
        if not named:
            raise Unresolved("A role is missing from the command.")
        key = name_key(named)
        found = [role for role in self.roles if name_key(role["name"] or "") == key]
        return _one(found, "role", named, lambda role: role["name"])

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
        if op == "rename_role":
            role = self.role(operation.name)
            new = _new_text(operation.text, "the role's new name")
            if any(
                name_key(r["name"] or "") == name_key(new) and r["id"] != role["id"]
                for r in self.roles
            ):
                raise Unresolved(f"A role named {new!r} exists already.")
            return Planned(
                op=op,
                summary=f"Rename the role {role['name']} to {new}",
                targets=[Target(label=dal.ROLE, id=role["id"], name=role["name"])],
                text=new,
                checks=_checks([(dal.ROLE, role, role["name"])]),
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
        process = self.process(operation.process)
        if op == "add_rule":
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
            position = min(max(operation.position or last + 1, 1), last + 1)
            return Planned(
                op=op,
                summary=f"Add step {position} to {process['name']}: {_short(new)!r}",
                process=process["id"],
                position=position,
                text=new,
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

    def _decide(self, op: str, operation: ProcessOperation) -> Planned:
        verb = "Certify" if op == "certify" else "Reject"
        if operation.target == "role":
            role = self.role(operation.name)
            found = (dal.ROLE, role, f"the role {role['name']}")
        elif operation.target == "rule":
            process = self.process(operation.process) if operation.process else None
            rule = self.rule(operation.rule or operation.text, process)
            found = (dal.RULE, rule, f"the rule {_short(rule['text'])!r}")
        elif operation.target == "step":
            process = self.process(operation.process)
            step = self.step(process, operation.position, operation.name)
            found = (dal.STEP, step, f"step {step['position']} of {process['name']}")
        elif operation.target in (None, "process"):
            process = self.process(operation.process or operation.name)
            found = (dal.PROCESS, process, f"the process {process['name']}")
        else:
            raise Unresolved(f"The Processes view does not {op} a {operation.target}.")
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
                for role_id in step["roles"]:
                    role = next((r for r in self.roles if r["id"] == role_id), None)
                    if role is not None:
                        found.append((dal.ROLE, role, role["name"]))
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
- certify_all, reject_all: every statement shown that nobody decided.""",
    PROCESSES: """\
You turn a member's command about business processes into operations. A \
process has numbered steps, a role performs a step, and business rules belong \
to the process's documents. The operations, and the fields each uses:
- rename_role: name (the role), text (its new name).
- edit_text: target process with process and text (its new name), or target \
step with process, position and text (its new text).
- certify, reject: target process (process), step (process, position), role \
(name) or rule (rule: words of it, process if named).
- certify_all, reject_all: scope process (process, or the one open) or tab.
- add_step: process, position (where it goes; null for the end), text.
- remove_step: process, position.
- move_step: process, position, to_position.
- link_steps, unlink_steps: process, position (from), to_position (to).
- add_rule: process, text. edit_rule: rule, text. remove_rule: rule.""",
}

_COMMON = """
Copy names, numbers and texts from the command as the member wrote them; \
never invent a name, and leave a field null when the command does not give it. \
One operation per change: "certify Backorder and Order line" is two. A command \
that asks for anything else, such as deleting a Term or a process, running a \
query or changing data, gets no operations: say in not_understood what you \
cannot do. What the view shows follows; it may be cut."""


def _messages(tab: str, context: list[str], command: str) -> list[BaseMessage]:
    shown = context[:CONTEXT_LINES]
    if len(context) > CONTEXT_LINES:
        shown.append(f"({len(context) - CONTEXT_LINES} more lines not shown)")
    return [
        SystemMessage(content=_RULES[tab] + _COMMON),
        HumanMessage(content="\n".join(shown) + f"\n\nThe command: {command}"),
    ]


def interpret(
    tab: str,
    command: str,
    *,
    selected: str | None = None,
    ask: Ask | None = None,
) -> Plan:
    """The operations ``command`` asks of the view ``tab``, resolved against
    the graph bound now; ``selected`` is the process the member has open in
    the Processes view. ``ask`` stands in for the strong model."""
    view: _Taxonomy | _Processes = (
        _Taxonomy() if tab == TAXONOMY else _Processes(selected)
    )
    if isinstance(view, _Processes) and not view.processes:
        return Plan(NO_PROCESS)
    schema = TaxonomyAnswer if tab == TAXONOMY else ProcessAnswer
    answer = (ask or _strong_model)(_messages(tab, view.context(), command), schema)
    if not isinstance(answer, (TaxonomyAnswer, ProcessAnswer)):
        return Plan("The model did not answer; nothing was changed. Try again.")
    if answer.not_understood or not answer.operations:
        reason = answer.not_understood or "the command asks for nothing I can do here"
        return Plan(f"I cannot do that: {reason}. Nothing was changed.")
    planned: list[Planned] = []
    problems: list[str] = []
    for operation in answer.operations:
        try:
            planned.append(view.plan(operation))  # type: ignore[arg-type]
        except Unresolved as problem:
            problems.append(str(problem))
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
