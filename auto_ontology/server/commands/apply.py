# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Writing the operations of a command's preview (HWORKS-3744), in the
caller's one write of the graph.

Each operation is checked against the view's closed set and against the
graph as it is now: an object it read that changed since the preview stops
the whole apply (:class:`Stale`), before anything is written, and so do
more than :data:`MAX_OBJECTS` objects changed, counted on the graph as it
is (:func:`changed_objects`). Then each is written through
:mod:`auto_ontology.dal.commands` and the review paths of
:mod:`auto_ontology.dal.documents` and :mod:`auto_ontology.dal.terms`,
stamped as the person's, with the command as where it came from. One that
the graph no longer allows, such as an ``IS_A`` that would close a cycle,
added or certified again after a rejection, is skipped with the reason and
the others are written.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from auto_ontology.dal import commands as dal
from auto_ontology.dal import custom_analyses as analyses_dal
from auto_ontology.dal import documents as documents_dal
from auto_ontology.dal import terms as terms_dal
from auto_ontology.documents.items import CERTIFIED, REJECTED, name_key, term_id
from auto_ontology.documents.taxonomy import kept
from auto_ontology.server.commands.operations import (
    ANALYSIS,
    MAX_OBJECTS,
    OPERATIONS,
    PROCESSES,
    TAXONOMY,
    TERMS,
    Check,
    Planned,
)
from auto_ontology.store import context, provenance
from auto_ontology.store.graph_schema import DOCUMENT_SOURCE
from auto_ontology.store.provenance import Source

logger = logging.getLogger(__name__)

FROM_DATA = "It stands for a table; compile makes it again."
#: Characters of the command kept as where its writes came from.
NOTE_CHARACTERS = 200

_REVIEWED = {
    TAXONOMY: frozenset({dal.TERM, dal.IS_A, dal.PART_OF}),
    PROCESSES: frozenset({dal.PROCESS, dal.STEP, dal.ROLE, dal.SYSTEM, dal.RULE}),
    TERMS: frozenset({dal.TERM}),
    ANALYSIS: frozenset({dal.ANALYSIS}),
}
#: The labels each operation's targets may have, and how many it takes;
#: ``None`` for any number.
_TARGETS: dict[str, tuple[frozenset[str] | None, int | None]] = {
    "add_edge": (frozenset({dal.TERM}), 2),
    "remove_edge": (frozenset({dal.IS_A, dal.PART_OF}), None),
    "rename_role": (frozenset({dal.ROLE}), 1),
    "edit_text": (frozenset({dal.PROCESS, dal.STEP}), 1),
    "add_step": (frozenset(), 0),
    "remove_step": (frozenset({dal.STEP}), 1),
    "move_step": (frozenset({dal.STEP}), 1),
    "link_steps": (frozenset({dal.STEP}), 2),
    "unlink_steps": (frozenset({dal.STEP}), 2),
    "add_rule": (frozenset(), 0),
    "edit_rule": (frozenset({dal.RULE}), 1),
    "remove_rule": (frozenset({dal.RULE}), 1),
    "assign_role": (frozenset({dal.ROLE, dal.STEP}), None),
    "unassign_role": (frozenset({dal.ROLE, dal.STEP}), 2),
    "remove_role": (frozenset({dal.ROLE}), 1),
    "add_process": (frozenset(), 0),
    "remove_process": (frozenset({dal.PROCESS}), 1),
    "assign_system": (frozenset({dal.SYSTEM, dal.STEP}), None),
    "unassign_system": (frozenset({dal.SYSTEM, dal.STEP}), 2),
    "rename_system": (frozenset({dal.SYSTEM}), 1),
    "remove_system": (frozenset({dal.SYSTEM}), 1),
    "add_term": (frozenset(), 0),
    "rename_term": (frozenset({dal.TERM}), 1),
    "define_term": (frozenset({dal.TERM}), 1),
    "remove_term": (frozenset({dal.TERM}), 1),
}
#: The operations that tie a role or a system to a step, or untie it, with
#: the label of what they tie.
_TIES = {
    "assign_role": dal.ROLE,
    "unassign_role": dal.ROLE,
    "assign_system": dal.SYSTEM,
    "unassign_system": dal.SYSTEM,
}
#: The operations on a process's steps, which read the process and its
#: steps in their order.
_STEP_OPS = frozenset(
    {"add_step", "remove_step", "move_step", "link_steps", "unlink_steps"}
)


class Refused(ValueError):
    """The operations are not ones a preview of this view makes."""


class NotOwner(Refused):
    """The operations change rules of a policy document, which bind the chat
    agent's answers: a Data owner's alone, as a policy file is."""


class Stale(Exception):
    """An object the preview read changed since."""


@dataclass
class Outcome:
    done: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)

    def skip(self, operation: Planned, reason: str) -> None:
        self.skipped.append({"summary": operation.summary, "reason": reason})


def check(tab: str, operations: Sequence[Planned]) -> None:
    """Raise :class:`Refused` unless each operation is of the view ``tab``'s
    set, has the targets its kind takes, and reads what it changes and, for
    an operation on a process's steps or rules, the process; on steps,
    the process's steps in their order too."""
    allowed = OPERATIONS[tab]
    for operation in operations:
        if operation.op not in allowed:
            raise Refused(f"{operation.op} is not an operation of the {tab} view")
        labels, number = _TARGETS.get(operation.op, (_REVIEWED[tab], None))
        found = {target.label for target in operation.targets}
        if (labels is not None and not found <= labels) or (
            number is not None and len(operation.targets) != number
        ):
            raise Refused(
                f"{operation.summary!r} does not name what {operation.op} acts on"
            )
        if (
            operation.op
            in ("certify", "reject", "certify_all", "reject_all", "remove_edge")
            and not operation.targets
        ):
            raise Refused(f"{operation.summary!r} names nothing to change")
        if operation.op == "add_edge" and operation.relation not in dal.HIERARCHY:
            raise Refused(f"{operation.summary!r} names no IS_A or PART_OF")
        if operation.op in _TIES:
            labels = [target.label for target in operation.targets]
            # One the apply adds is named by the text, not among the targets.
            added = (
                operation.op.startswith("assign")
                and labels == [dal.STEP]
                and (operation.text or "").strip()
            )
            if labels != [_TIES[operation.op], dal.STEP] and not added:
                raise Refused(
                    f"{operation.summary!r} names no "
                    f"{_TIES[operation.op].lower()} and step"
                )
        if operation.op == "add_term" and not (operation.name or "").strip():
            raise Refused(f"{operation.summary!r} names no Term")
        if (
            operation.op
            in (
                "add_step",
                "remove_step",
                "move_step",
                "link_steps",
                "unlink_steps",
                "add_rule",
            )
            and not operation.process
        ):
            raise Refused(f"{operation.summary!r} names no process")
        if (
            operation.op
            in (
                "rename_role",
                "rename_system",
                "rename_term",
                "define_term",
                "edit_text",
                "add_step",
                "add_rule",
                "edit_rule",
                "add_process",
            )
            and not (operation.text or "").strip()
        ):
            raise Refused(f"{operation.summary!r} has no text")
        read = {(check.label, check.id) for check in operation.checks}
        if any((target.label, target.id) not in read for target in operation.targets):
            raise Refused(f"{operation.summary!r} was not made by a preview")
        if (operation.op in _STEP_OPS or operation.op == "add_rule") and (
            dal.PROCESS,
            operation.process,
        ) not in read:
            raise Refused(f"{operation.summary!r} did not read its process")
        if operation.op in _STEP_OPS and (dal.HAS_STEP, operation.process) not in read:
            raise Refused(f"{operation.summary!r} did not read the process's steps")


def _changed(operations: Sequence[Planned]) -> list[tuple[Planned, Check]]:
    """Each check of ``operations`` the graph no longer passes."""
    checks = [
        (operation, check) for operation in operations for check in operation.checks
    ]
    now = dal.fingerprints((check.label, check.id) for _, check in checks)
    return [
        (operation, check)
        for operation, check in checks
        if now.get((check.label, check.id)) != check.fingerprint
    ]


def outdated(operations: Sequence[Planned]) -> list[Planned]:
    """Those of ``operations`` that :func:`apply` refuses as :class:`Stale`:
    what they read changed since, or is gone."""
    return [operation for operation, _ in _changed(operations)]


def _stale(operations: Sequence[Planned]) -> None:
    for _, check in _changed(operations):
        raise Stale(
            f"{check.name} changed since the preview, or is gone: ask again to "
            "see what the command would do now"
        )


def _members(operations: Sequence[Planned], processes: list[dict[str, Any]]) -> None:
    steps = {process["id"]: set(_order(process)) for process in processes}
    for operation in operations:
        if operation.op in _STEP_OPS and any(
            target.id not in steps.get(operation.process or "", set())
            for target in operation.targets
        ):
            raise Refused(f"{operation.summary!r} names a step of another process")


def changed_objects(
    operations: Sequence[Planned], processes: list[dict[str, Any]]
) -> list[set[str]]:
    """For each of ``operations``, in order, the objects it changes: the ids
    of those it decides, rewrites or removes, every step whose number it
    changes, and a key of its own for what it adds. ``processes`` are
    :func:`auto_ontology.dal.commands.processes` before the first; an apply
    changes the union."""
    orders = {process["id"]: _order(process) for process in processes}
    positions = {
        step["id"]: step["position"]
        for process in processes
        for step in process["steps"]
    }
    stated = {
        step["id"]
        for process in processes
        for step in process["steps"]
        if step["stated"]
    }

    def renumbered(order: list[str]) -> set[str]:
        moved = {step for n, step in enumerate(order, 1) if positions.get(step) != n}
        positions.update({step: n for n, step in enumerate(order, 1)})
        return moved

    changed: list[set[str]] = []
    for index, operation in enumerate(operations):
        added = f"+{index}"
        order = orders.get(operation.process or "", [])
        targets = [target.id for target in operation.targets]
        if operation.op == "add_step":
            order.insert((operation.position or len(order) + 1) - 1, added)
            changed.append({added} | renumbered(order))
        elif operation.op == "remove_step":
            (step,) = targets
            if step in stated or step not in order:
                changed.append({step})
            else:
                order.remove(step)
                changed.append({step} | renumbered(order))
        elif operation.op == "move_step":
            (step,) = targets
            if step in order:
                order.remove(step)
                order.insert((operation.position or 1) - 1, step)
            changed.append({step} | renumbered(order))
        elif operation.op in (
            "add_edge",
            "link_steps",
            "add_rule",
            "assign_role",
            "assign_system",
            "add_process",
            "add_term",
        ):
            changed.append({added})
        elif operation.op == "remove_process":
            changed.append({*targets, *orders.get(targets[0], [])})
        elif operation.op in ("unlink_steps", "unassign_role", "unassign_system"):
            changed.append({"->".join(targets)})
        else:
            changed.append(set(targets))
    return changed


def _cap(operations: Sequence[Planned]) -> None:
    counted = _STEP_OPS | {"remove_process"}
    processes = dal.processes() if any(op.op in counted for op in operations) else []
    _members(operations, processes)
    total = len(set().union(*changed_objects(operations, processes)))
    if total > MAX_OBJECTS:
        raise Refused(f"the operations change {total} objects, more than {MAX_OBJECTS}")


def binding(operations: Sequence[Planned]) -> list[str]:
    """The summaries of ``operations`` that add, change or decide a rule of
    a policy document."""
    rules = {
        target.id
        for operation in operations
        for target in operation.targets
        if target.label == dal.RULE
    }
    processes = {
        operation.process
        for operation in operations
        if operation.op == "add_rule" and operation.process
    }
    found = dal.policy_rules(rules, processes)
    return [
        operation.summary
        for operation in operations
        if any(t.id in found for t in operation.targets if t.label == dal.RULE)
        or (operation.op == "add_rule" and operation.process in found)
    ]


def apply(
    tab: str,
    command: str,
    operations: Sequence[Planned],
    *,
    by: str | None,
    owner: bool = False,
) -> Outcome:
    """Write ``operations``, a preview of the view ``tab`` for ``command``,
    as person ``by``, a Data owner when ``owner``. Raises :class:`Refused`,
    :class:`NotOwner` for a rule of a policy document changed by anyone else,
    and :class:`Stale`, before it writes anything. To be called in one write
    of the graph."""
    check(tab, operations)
    if not owner and (summaries := binding(operations)):
        raise NotOwner(
            "Only a Data owner of the project changes the rules of a policy: "
            f"{'; '.join(summaries)}. Nothing was changed."
        )
    _stale(operations)
    _cap(operations)
    outcome = Outcome()
    with provenance.source(Source.PERSON, f"command: {command[:NOTE_CHARACTERS]}"):
        for operation in operations:
            _WRITERS[operation.op](operation, outcome, by)
    return outcome


# region Writers


def _once_accepted(what: str, effect: Callable[[], object]) -> None:
    """Run ``effect`` once the apply's write is accepted. One that fails is
    logged: the write stands without it, as it does for the pages' own edits."""

    def run() -> None:
        try:
            effect()
        except Exception:
            logger.warning("After a command: could not %s", what, exc_info=True)

    context.after_commit(run)


def _term_changed(term: str, *, renamed: bool = False) -> None:
    """Have the Term's vector follow the write, and with ``renamed`` those
    of its attributes, whose text names it, as an edit on the Terms page
    does: a search by meaning drops a vector older than its object."""
    from auto_ontology.server.terms import service as term_service

    _once_accepted(
        f"refresh the vectors of Term {term}",
        lambda: term_service.refresh_term_vectors(
            term, refresh_dependent_attrs=renamed
        ),
    )


def _suggestions_decided(ids: list[str]) -> None:
    """What a decision on the Analysis page does once it is accepted: the
    questions' vectors follow, and the compile job publishes the semantic
    project's saved queries again."""
    from auto_ontology.server.custom_analyses import router as suggestions
    from auto_ontology.vectors import bound as bound_vectors
    from auto_ontology.vectors import render

    _once_accepted(
        "refresh the vectors of the suggested questions",
        lambda: bound_vectors.refresh({render.CUSTOM_ANALYSIS: ids}),
    )
    _once_accepted("start the publication of the saved queries", suggestions.republish)


def _decide(operation: Planned, outcome: Outcome, by: str | None) -> None:
    state = CERTIFIED if operation.op.startswith("certify") else REJECTED
    by_label: dict[str, list[str]] = {}
    for target in operation.targets:
        by_label.setdefault(target.label, []).append(target.id)
    terms = by_label.pop(dal.TERM, [])
    origins = terms_dal.term_origins(terms)
    documented = [
        t for t in terms if origins.get(t, {}).get("source") == DOCUMENT_SOURCE
    ]
    decided = len(documents_dal.decide_terms(documented, state, by=by))
    from_data = [t for t in terms if t in origins and t not in documented]
    reasons: list[str] = []
    if state == CERTIFIED:
        decided += len(terms_dal.certify_terms(from_data, by=by))
    elif from_data:
        reasons.append(f"{len(from_data)} from data kept: {FROM_DATA}")
    for label, ids in by_label.items():
        if label in dal.LINK_KINDS:
            closing = documents_dal.closing(label, ids) if state == CERTIFIED else set()
            if closing:
                reasons.append(f"It would close a cycle of {label}.")
            ids = [link for link in ids if link not in closing]
            decided += len(dal.decide_links(label, ids, state, by=by))
        elif label == dal.ANALYSIS:
            # A suggested question's states are named as a statement's are.
            moved = analyses_dal.set_suggestion_states(ids, state)
            decided += len(moved)
            if moved:
                _suggestions_decided(moved)
        else:
            decided += len(dal.decide_nodes(label, ids, state, by=by))
    if decided:
        outcome.done.append(operation.summary)
    if reasons:
        outcome.skip(operation, " ".join(reasons))
    elif not decided:
        outcome.skip(operation, "Nothing it names could be decided.")


def _add_link(operation: Planned, outcome: Outcome, by: str | None) -> None:
    kind = operation.relation or dal.NEXT
    label = dal.TERM if kind in dal.HIERARCHY else dal.STEP
    source, target = operation.targets
    stated = dal.links_between(kind, (label, source.id), (label, target.id))
    if any(link["state"] != REJECTED for link in stated):
        outcome.skip(operation, "It is stated already.")
        return
    if kind in dal.HIERARCHY:
        existing = [
            (edge["source"], edge["target"])
            for edge in dal.hierarchy()
            if edge["kind"] == kind and edge["state"] != REJECTED
        ]
        if not kept(existing, [(source.id, target.id)])[0]:
            outcome.skip(operation, f"It would close a cycle of {kind}.")
            return
    if stated:
        dal.decide_links(kind, [link["id"] for link in stated], CERTIFIED, by=by)
    else:
        dal.add_link(kind, (label, source.id), (label, target.id), by=by)
    outcome.done.append(operation.summary)


def _ends(kind: str, tied: str, step: str) -> tuple[tuple[str, str], tuple[str, str]]:
    """The start and the end of the relationship ``kind`` between a step
    and what it is tied to: a role performs a step, a step uses a system."""
    if kind == dal.USES:
        return (dal.STEP, step), (dal.SYSTEM, tied)
    return (dal.ROLE, tied), (dal.STEP, step)


def _assign(operation: Planned, outcome: Outcome, by: str | None) -> None:
    *named, step = operation.targets
    of_system = operation.op == "assign_system"
    kind = dal.USES if of_system else dal.PERFORMS
    add = dal.add_system if of_system else dal.add_role
    if not named and not dal.stands(dal.STEP, step.id):
        # An earlier operation of the command removed the step: adding the
        # role or the system would leave it tied to nothing.
        outcome.skip(operation, "What it ties is gone.")
        return
    tied = named[0].id if named else add((operation.text or "").strip(), by=by)
    source, target = _ends(kind, tied, step.id)
    stated = dal.links_between(kind, source, target)
    if any(link["state"] != REJECTED for link in stated):
        outcome.skip(operation, "It is stated already.")
        return
    if stated:
        dal.decide_links(kind, [link["id"] for link in stated], CERTIFIED, by=by)
    elif dal.add_link(kind, source, target, by=by) is None:
        outcome.skip(operation, "What it ties is gone.")
        return
    outcome.done.append(operation.summary)


def _remove_links(operation: Planned, outcome: Outcome, by: str | None) -> None:
    if operation.op == "unlink_steps":
        first, second = operation.targets
        kind = dal.NEXT
        ends = ((dal.STEP, first.id), (dal.STEP, second.id))
    elif operation.op in _TIES:
        tied, step = operation.targets
        kind = dal.USES if operation.op == "unassign_system" else dal.PERFORMS
        ends = _ends(kind, tied.id, step.id)
    else:
        ends = None
        ids = [target.id for target in operation.targets]
        kind = operation.relation or operation.targets[0].label
    if ends is not None:
        ids = [
            link["id"]
            for link in dal.links_between(kind, *ends)
            if link["state"] != REJECTED
        ]
    if dal.remove_links(kind, ids, by=by):
        outcome.done.append(operation.summary)
    else:
        outcome.skip(operation, "It is not stated.")


def _rewrite(operation: Planned, outcome: Outcome, by: str | None) -> None:
    (target,) = operation.targets
    text = (operation.text or "").strip()
    if operation.op in ("rename_role", "rename_system"):
        held = dal.systems() if target.label == dal.SYSTEM else dal.roles()
        if any(
            name_key(row["name"] or "") == name_key(text) and row["id"] != target.id
            for row in held
        ):
            word = target.label.lower()
            outcome.skip(operation, f"A {word} named {text!r} exists already.")
            return
    prop = "text" if target.label in (dal.STEP, dal.RULE) else "name"
    if dal.rewrite(target.label, target.id, {prop: text}, by=by):
        outcome.done.append(operation.summary)
    else:
        outcome.skip(operation, "It is gone.")


def _process(operation: Planned) -> dict | None:
    return next((p for p in dal.processes() if p["id"] == operation.process), None)


def _order(process: dict) -> list[str]:
    return [step["id"] for step in process["steps"]]


def _add_step(operation: Planned, outcome: Outcome, by: str | None) -> None:
    process = _process(operation)
    if process is None:
        outcome.skip(operation, "The process is gone.")
        return
    order = _order(process)
    step_id = dal.add_step(process, (operation.text or "").strip(), by=by)
    order.insert((operation.position or len(order) + 1) - 1, step_id)
    dal.place_steps(process["id"], order)
    outcome.done.append(operation.summary)
    for named, held, kind, add in (
        (operation.role, dal.roles, dal.PERFORMS, dal.add_role),
        (operation.system, dal.systems, dal.USES, dal.add_system),
    ):
        named = (named or "").strip()
        if not named:
            continue
        # One the graph holds is tied as it stands, as assigning it does: the
        # step does not decide it, and a rejected one stays rejected.
        same = next(
            (row for row in held() if name_key(row["name"] or "") == name_key(named)),
            None,
        )
        if same is not None and same["state"] == REJECTED:
            outcome.skip(operation, f"{same['name']} was rejected: it is not tied.")
            continue
        tied = same["id"] if same is not None else add(named, by=by)
        dal.add_link(kind, *_ends(kind, tied, step_id), by=by)


def _remove_step(operation: Planned, outcome: Outcome, by: str | None) -> None:
    (target,) = operation.targets
    removed = dal.remove_node(dal.STEP, target.id, by=by)
    if removed is None:
        outcome.skip(operation, "It is gone.")
        return
    process = _process(operation)
    if removed == "deleted" and process is not None:
        dal.place_steps(process["id"], _order(process))
    outcome.done.append(operation.summary)


def _move_step(operation: Planned, outcome: Outcome, by: str | None) -> None:
    (target,) = operation.targets
    process = _process(operation)
    if process is None or target.id not in _order(process):
        outcome.skip(operation, "The step is gone.")
        return
    order = [step for step in _order(process) if step != target.id]
    order.insert((operation.position or 1) - 1, target.id)
    dal.place_steps(process["id"], order)
    dal.rewrite(dal.STEP, target.id, {}, by=by)
    outcome.done.append(operation.summary)


def _add_rule(operation: Planned, outcome: Outcome, by: str | None) -> None:
    process = _process(operation)
    if process is None:
        outcome.skip(operation, "The process is gone.")
        return
    text = (operation.text or "").strip()
    if any(
        process["document_id"] in rule["documents"]
        and " ".join((rule["text"] or "").split()).lower()
        == " ".join(text.split()).lower()
        for rule in dal.rules()
    ):
        outcome.skip(operation, "The process has that rule already.")
        return
    dal.add_rule(process["document_id"], text, by=by)
    outcome.done.append(operation.summary)


def _remove_node(operation: Planned, outcome: Outcome, by: str | None) -> None:
    (target,) = operation.targets
    if dal.remove_node(target.label, target.id, by=by) is None:
        outcome.skip(operation, "It is gone.")
    else:
        outcome.done.append(operation.summary)


def _add_term(operation: Planned, outcome: Outcome, by: str | None) -> None:
    name = (operation.name or "").strip()
    definition = (operation.text or "").strip() or None
    if any(name_key(term["name"] or "") == name_key(name) for term in dal.terms()):
        outcome.skip(operation, f"A Term named {name!r} exists already.")
        return
    term = term_id(name)
    held = dal.term_held(term)
    if held is not None and name_key(held["name"] or "") == name_key(name):
        # A rejected Term of that name: it is brought back, not made twice.
        if definition:
            terms_dal.update_term(
                term, description=definition, modified_by=by, touch=True
            )
    elif dal.term_taken(name, DOCUMENT_SOURCE):
        outcome.skip(operation, "A rejected Term has that name.")
        return
    else:
        # The id of the name can be held by a Term renamed since, which
        # keeps it: the new Term then gets an id of its own.
        term = dal.add_term(name, definition, by=by)
    documents_dal.decide_terms([term], CERTIFIED, by=by)
    _term_changed(term)
    outcome.done.append(operation.summary)


def _edit_term(operation: Planned, outcome: Outcome, by: str | None) -> None:
    (target,) = operation.targets
    text = (operation.text or "").strip()
    origin = terms_dal.term_origins([target.id]).get(target.id)
    if origin is None:
        outcome.skip(operation, "It is gone.")
        return
    if operation.op == "rename_term":
        if dal.term_taken(text, origin["source"], but=target.id):
            outcome.skip(operation, f"A Term named {text!r} exists already.")
            return
        values = {"name": text}
    else:
        values = {"description": text}
    terms_dal.update_term(target.id, **values, modified_by=by, touch=True)
    _term_changed(target.id, renamed=operation.op == "rename_term")
    outcome.done.append(operation.summary)


def _remove_term(operation: Planned, outcome: Outcome, by: str | None) -> None:
    (target,) = operation.targets
    origin = terms_dal.term_origins([target.id]).get(target.id)
    if origin is None:
        outcome.skip(operation, "It is gone.")
    elif origin["source"] != DOCUMENT_SOURCE:
        outcome.skip(operation, FROM_DATA)
    else:
        if dal.term_stated(target.id):
            documents_dal.decide_terms([target.id], REJECTED, by=by)
        else:
            dal.delete_term(target.id)
        _term_changed(target.id)
        outcome.done.append(operation.summary)


def _add_process(operation: Planned, outcome: Outcome, by: str | None) -> None:
    name = (operation.text or "").strip()
    if any(
        name_key(process["name"] or "") == name_key(name)
        and process["state"] != REJECTED
        for process in dal.processes()
    ):
        outcome.skip(operation, f"A process named {name!r} exists already.")
        return
    dal.add_process(name, by=by)
    outcome.done.append(operation.summary)


def _remove_process(operation: Planned, outcome: Outcome, by: str | None) -> None:
    (target,) = operation.targets
    if dal.remove_process(target.id, by=by) is None:
        outcome.skip(operation, "It is gone.")
    else:
        outcome.done.append(operation.summary)


_WRITERS: dict[str, Callable[[Planned, Outcome, str | None], None]] = {
    "certify": _decide,
    "reject": _decide,
    "certify_all": _decide,
    "reject_all": _decide,
    "add_edge": _add_link,
    "link_steps": _add_link,
    "remove_edge": _remove_links,
    "unlink_steps": _remove_links,
    "rename_role": _rewrite,
    "edit_text": _rewrite,
    "edit_rule": _rewrite,
    "add_step": _add_step,
    "remove_step": _remove_step,
    "move_step": _move_step,
    "add_rule": _add_rule,
    "remove_rule": _remove_node,
    "assign_role": _assign,
    "unassign_role": _remove_links,
    "remove_role": _remove_node,
    "add_process": _add_process,
    "remove_process": _remove_process,
    "assign_system": _assign,
    "unassign_system": _remove_links,
    "rename_system": _rewrite,
    "remove_system": _remove_node,
    "add_term": _add_term,
    "rename_term": _edit_term,
    "define_term": _edit_term,
    "remove_term": _remove_term,
}

# endregion
