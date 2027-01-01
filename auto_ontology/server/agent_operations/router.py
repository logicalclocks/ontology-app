# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What the system's chat agent changes in the ontology for a member.

The operations are those of the Taxonomy and Processes views' commands
(:mod:`auto_ontology.server.commands.operations`), named by the agent as a
command's model names them, and resolved and written by the same code. A
command is previewed for a person to apply; the agent's are written at once,
unless they change a rule of a policy document, which every member's later
answers follow: those wait for the member's confirmation
(:mod:`auto_ontology.server.agent_changes`).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field, model_validator

from auto_ontology.dal import commands as commands_dal
from auto_ontology.dal import settings as settings_dal
from auto_ontology.dal import terms as terms_dal
from auto_ontology.server import graph_binding
from auto_ontology.server.agent_changes import held
from auto_ontology.server.commands import apply as applying
from auto_ontology.server.commands import interpret as interpreting
from auto_ontology.server.commands.operations import (
    MAX_OBJECTS,
    MAX_OPERATIONS,
    PROCESSES,
    TAXONOMY,
    Planned,
    ProcessOperation,
    TaxonomyOperation,
)
from auto_ontology.server.authz import current_caller, has_permission
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.store.graph_schema import name_key

logger = logging.getLogger(__name__)

router = APIRouter()


class Synonyms(BaseModel):
    term: str = Field(min_length=1, max_length=200, description="The Term's name.")
    add: list[str] = Field(
        default_factory=list,
        max_length=50,
        description="Other names to give the Term, beside those it has.",
    )
    remove: list[str] = Field(
        default_factory=list,
        max_length=50,
        description="Other names of the Term to take away.",
    )

    @model_validator(mode="after")
    def _changes_something(self) -> Synonyms:
        if not (self.add or self.remove):
            raise ValueError("give the other names to add or to remove")
        return self

    def applied(self, synonyms: list[str]) -> list[str]:
        """``synonyms`` with those of :attr:`add` it lacks after them, and
        without those of :attr:`remove`, names compared as a command's are; a
        name removed and added in another spelling is written that way."""
        gone = {name_key(name) for name in self.remove}
        kept = [name for name in synonyms if name_key(name) not in gone]
        known = {name_key(name) for name in kept}
        removed = {name.strip() for name in self.remove}
        for name in self.add:
            if not name.strip() or name.strip() in removed:
                continue
            if name_key(name) not in known:
                kept.append(name.strip())
                known.add(name_key(name))
        return kept


class Acronym(BaseModel):
    name: str = Field(min_length=1, max_length=50)
    description: str = Field(min_length=1, max_length=500)


class AgentOperations(BaseModel):
    reason: str = Field(
        min_length=1,
        max_length=500,
        description="Why, in one sentence: kept with each change in the graph.",
    )
    terms: list[TaxonomyOperation] = Field(
        default_factory=list, max_length=MAX_OPERATIONS
    )
    processes: list[ProcessOperation] = Field(
        default_factory=list, max_length=MAX_OPERATIONS
    )
    synonyms: list[Synonyms] = Field(default_factory=list, max_length=MAX_OPERATIONS)
    acronyms: list[Acronym] = Field(default_factory=list, max_length=MAX_OPERATIONS)

    @model_validator(mode="after")
    def _asks_something(self) -> AgentOperations:
        if not (self.terms or self.processes or self.synonyms or self.acronyms):
            raise ValueError("no change was given")
        return self


def _term(name: str, terms: list[dict[str, Any]]) -> dict[str, Any]:
    """The Term the Terms list shows as ``name``, or else the one that has it
    as a synonym, as a command's names are found."""
    key = name_key(name)
    found = [term for term in terms if name_key(term["name"]) == key] or [
        term
        for term in terms
        if key in {name_key(synonym) for synonym in term["synonyms"]}
    ]
    if len(found) != 1:
        raise HTTPException(
            status_code=422,
            detail=f"{len(found) or 'No'} Terms are named {name!r}. Nothing was changed.",
        )
    return found[0]


def _refresh_vectors(terms: list[str], acronyms: list[str]) -> None:
    from auto_ontology.vectors import bound as bound_vectors
    from auto_ontology.vectors import render

    try:
        bound_vectors.refresh(
            {render.TERM: terms, render.ACRONYM: acronyms}, dependents=True
        )
    except Exception:
        # The change stands without its vectors, as an edit on the pages does:
        # a search by meaning drops a vector older than its object.
        logger.warning("Could not refresh the vectors the agent changed", exc_info=True)


@dataclass(frozen=True)
class Asked:
    """The changes of a call, with the operations of each view resolved to
    the ids the graph had, and ``terms``, the id and the name of the Term of
    each of the body's ``synonyms``."""

    body: AgentOperations
    plans: tuple[tuple[str, tuple[Planned, ...]], ...]
    terms: tuple[tuple[str, str], ...] = ()

    @property
    def why(self) -> str:
        return f"chat agent: {self.body.reason}"

    def with_more(self, more: Asked) -> Asked:
        """These changes, then those of ``more`` that are not among them."""
        edits = list(zip(self.terms, self.body.synonyms, strict=True))
        for edit in zip(more.terms, more.body.synonyms, strict=True):
            if edit not in edits:
                edits.append(edit)
        acronyms = {a.name.strip(): a for a in self.body.acronyms + more.body.acronyms}
        reasons = dict.fromkeys((self.body.reason, more.body.reason))
        body = self.body.model_copy(
            update={
                "reason": "; ".join(reasons),
                "terms": self.body.terms + more.body.terms,
                "processes": self.body.processes + more.body.processes,
                "synonyms": [edit for _, edit in edits],
                "acronyms": list(acronyms.values()),
            }
        )
        plans = []
        for tab in (TAXONOMY, PROCESSES):
            held = self._of(tab)
            added = tuple(p for p in more._of(tab) if p not in held)
            plans.append((tab, held + added))
        return Asked(body, tuple(plans), tuple(term for term, _ in edits))

    def _of(self, tab: str) -> tuple[Planned, ...]:
        return next((planned for name, planned in self.plans if name == tab), ())

    def binds(self) -> bool:
        """Whether an operation changes a rule of a policy document."""
        return any(applying.binding(planned) for _, planned in self.plans)

    def summaries(self) -> list[str]:
        """What it changes, a line for each."""
        return [
            *(operation.summary for _, planned in self.plans for operation in planned),
            *(f"Change the other names of {name}" for _, name in self.terms),
            *(f"Add the acronym {a.name.strip()}" for a in self.body.acronyms),
        ]


def resolve(body: AgentOperations) -> Asked:
    """``body`` against the graph bound now. Raises 422 with every name that
    matches nothing or several objects."""
    why = f"chat agent: {body.reason}"
    plans = []
    for tab, operations in ((TAXONOMY, body.terms), (PROCESSES, body.processes)):
        if operations:
            plan = interpreting.interpret(
                tab,
                why,
                ask=lambda _, schema, named=operations: schema(operations=named),
            )
            plans.append((tab, plan))
    problems = [plan.answer for _, plan in plans if not plan.operations]
    if problems:
        raise HTTPException(status_code=422, detail=" ".join(problems))
    listed = commands_dal.terms() if body.synonyms else []
    terms = [_term(edit.term, listed) for edit in body.synonyms]
    return Asked(
        body,
        tuple((tab, tuple(plan.operations)) for tab, plan in plans),
        tuple((term["id"], term["name"]) for term in terms),
    )


@dataclass(frozen=True)
class _Names:
    """The other names each Term is left with, by its id, and the names of
    the new acronyms."""

    synonyms: dict[str, tuple[str, list[str]]]
    acronyms: list[str]


def check(asked: Asked) -> _Names:
    """The names ``asked`` leaves on the graph bound now. Raises 422 for a
    Term that is gone or has another name since, for an acronym that exists or is named twice, and above
    :data:`MAX_OBJECTS`."""
    body = asked.body
    shown = {t["id"]: t for t in commands_dal.terms()} if asked.terms else {}
    # Edits of one Term apply in order to what the one before left.
    renamed: dict[str, tuple[str, list[str]]] = {}
    for (term_id, name), edit in zip(asked.terms, body.synonyms, strict=True):
        term = shown.get(term_id)
        if term is None or term["name"] != name:
            raise HTTPException(
                status_code=422,
                detail=f"The Term {name!r} was renamed or removed since. Nothing "
                "was changed: ask the agent again.",
            )
        _, current = renamed.get(term_id, (name, term["synonyms"]))
        renamed[term_id] = (name, edit.applied(current))
    names = [a.name.strip() for a in body.acronyms]
    twice = sorted({name for name in names if names.count(name) > 1})
    taken = [name for name in names if settings_dal.find_acronym(name)]
    if twice or taken:
        said = [f"Acronyms named twice: {', '.join(twice)}." if twice else ""]
        said += [f"Acronyms exist already: {', '.join(taken)}." if taken else ""]
        raise HTTPException(
            status_code=422,
            detail=f"{' '.join(filter(None, said))} Nothing was changed.",
        )
    total = len(renamed) + len(names)
    processes = commands_dal.processes() if any(p for _, p in asked.plans) else []
    for _, planned in asked.plans:
        total += len(set().union(*applying.changed_objects(planned, processes)))
    if total > MAX_OBJECTS:
        raise HTTPException(
            status_code=422,
            detail=f"That changes {total} objects, more than {MAX_OBJECTS} at a "
            "time: ask for less. Nothing was changed.",
        )
    return _Names(renamed, names)


def holdable(asked: Asked) -> None:
    """Raises 422 for changes the member could not confirm as they are shown:
    those :func:`check` refuses, and two of one rule, which would be made one
    on the other."""
    changed: set[str] = set()
    for _, planned in asked.plans:
        for operation in planned:
            rules = [t for t in operation.targets if t.label == commands_dal.RULE]
            for rule in rules:
                if rule.id in changed:
                    raise HTTPException(
                        status_code=422,
                        detail=f"The rule {rule.name!r} would be changed twice. "
                        "Change each rule once, or have the member confirm or "
                        "discard what waits first. Nothing was changed.",
                    )
            changed.update(rule.id for rule in rules)
    check(asked)


def write(
    asked: Asked, *, by: str | None, owner: bool
) -> tuple[list[str], list[dict[str, str]]]:
    """Make the changes of ``asked`` as person ``by``, a Data owner when
    ``owner``, in the write of the graph bound now. Returns what was written
    and what the graph does not allow, with the reason. Raises as
    :func:`check` does, 422 for an object that changed since it was resolved,
    and 403 for a rule of a policy document from anyone but a Data owner."""
    names = check(asked)
    done: list[str] = []
    skipped: list[dict[str, str]] = []
    for tab, planned in asked.plans:
        if not planned:
            continue
        try:
            outcome = applying.apply(tab, asked.why, planned, by=by, owner=owner)
        except applying.NotOwner as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (applying.Refused, applying.Stale) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        done += outcome.done
        skipped += outcome.skipped
    terms = []
    for term_id, (name, synonyms) in names.synonyms.items():
        summary = f"Changed the other names of {name}"
        if terms_dal.update_term(
            term_id, synonyms=synonyms, modified_by=by, touch=True
        ):
            terms.append(term_id)
            done.append(summary)
        else:
            skipped.append({"summary": summary, "reason": "the Term is gone"})
    added = [
        settings_dal.create_acronym(name, a.description)["id"]
        for name, a in zip(names.acronyms, asked.body.acronyms, strict=True)
    ]
    done += [f"Added the acronym {name}" for name in names.acronyms]
    if terms or added:
        graph_binding.after_commit(lambda: _refresh_vectors(terms, added))
    return done, skipped


#: The operations that leave a rule out of force.
_AGAINST = frozenset({"remove_rule", "reject", "reject_all"})


def shown(asked: Asked) -> list[dict[str, Any]]:
    """Each change of ``asked`` for the member who confirms it: its line of
    :meth:`Asked.summaries`, which cuts long texts short, as ``summary``;
    ``lines``, the whole text of the rules it is about and of what it writes,
    each with ``op``: ``removed``, ``added`` or ``same``; ``documents``, the
    paths of the documents those rules are of; ``restores``, whether it puts
    a rejected rule back in force; and ``changed``, whether what it is about
    was changed since it was resolved, which refuses it."""
    planned = [operation for _, operations in asked.plans for operation in operations]
    rules: dict[str, dict[str, Any]] = {}
    processes: dict[str, str | None] = {}
    if any(t.label == commands_dal.RULE for o in planned for t in o.targets):
        rules = {rule["id"]: rule for rule in commands_dal.rules()}
    if any(o.op == "add_rule" for o in planned):
        processes = {p["id"]: p["document_id"] for p in commands_dal.processes()}

    outdated = applying.outdated(planned)

    def of_rules(operation: Planned) -> dict[str, Any]:
        gone = operation.op in _AGAINST or operation.op == "edit_rule"
        lines = []
        documents: set[str | None] = set()
        restores = False
        for target in operation.targets:
            if target.label != commands_dal.RULE:
                continue
            rule = rules.get(target.id, {})
            text = rule.get("text") or target.name
            lines.append({"op": "removed" if gone else "same", "text": text})
            documents.update(rule.get("documents", ()))
            restores |= (
                rule.get("state") == commands_dal.REJECTED
                and operation.op not in _AGAINST
            )
        if operation.op == "add_rule":
            documents.add(processes.get(operation.process or ""))
        if operation.text:
            lines.append({"op": "added", "text": operation.text})
        return {
            "lines": lines,
            "documents": documents,
            "restores": restores,
            "changed": any(operation is other for other in outdated),
        }

    def of_names(
        removed: Iterable[str], added: Iterable[str], *, changed: bool = False
    ) -> dict[str, Any]:
        return {
            "lines": [
                *({"op": "removed", "text": name} for name in removed),
                *({"op": "added", "text": name} for name in added),
            ],
            "documents": set(),
            "restores": False,
            "changed": changed,
        }

    terms = {t["id"]: t for t in commands_dal.terms()} if asked.terms else {}
    names = {term_id: term["synonyms"] for term_id, term in terms.items()}

    def of_synonyms(term_id: str, name: str, edit: Synonyms) -> dict[str, Any]:
        if term_id not in terms or terms[term_id]["name"] != name:
            return of_names(edit.remove, edit.add, changed=True)
        before = names[term_id]
        after = names[term_id] = edit.applied(before)
        return of_names(
            [name for name in before if name not in after],
            [name for name in after if name not in before],
        )

    found = [
        *(of_rules(operation) for operation in planned),
        *(
            of_synonyms(*term, edit)
            for term, edit in zip(asked.terms, asked.body.synonyms, strict=True)
        ),
        *(of_names([], [a.description]) for a in asked.body.acronyms),
    ]
    named = set().union(*(change["documents"] for change in found)) - {None}
    paths = commands_dal.document_paths(named) if named else {}
    return [
        {
            **change,
            "summary": summary,
            "documents": sorted(paths[d] for d in change["documents"] if d in paths),
        }
        for summary, change in zip(asked.summaries(), found, strict=True)
    ]


class _Waits(Exception):
    """The changes are ones the member confirms, held as ``change``."""

    def __init__(self, change: held.Change) -> None:
        super().__init__(change.id)
        self.change = change


@router.post("/agent/operations")
def write_operations(
    request: Request,
    body: AgentOperations,
    after: str | None = Query(default=None, max_length=64),
) -> dict[str, Any]:
    """Make the changes the body names, as the caller, in one write of the
    ontology, published once: ``terms`` (Terms and their IS_A and PART_OF)
    and ``processes`` (processes, steps, roles, systems and business rules)
    as the operations of ``POST /api/commands/interpret``, ``synonyms`` (other
    names added to a Term or taken from it) and new ``acronyms``.

    Names are resolved before anything is written, so a change cannot name
    what another of the same call adds. 422 with every name that matches
    nothing or several objects, for an acronym that exists, and above 200
    objects changed in all, or an acronym named twice; 403 for acronyms
    from a member who may not create them, and for a rule of a policy
    document from a member who is not a Data owner; nothing is written then.
    ``done`` lists what was written and ``skipped`` what the graph does not
    allow, with the reason, as ``POST /api/commands/apply`` does;
    ``generation`` is the one that holds the changes, ``null`` when none
    was made.

    A call that changes a rule of a policy document writes nothing: ``waiting``
    is the id of the change that ``POST /api/agent/changes/{id}/confirm``
    makes, together with what the change ``after`` held, and ``changes`` what
    it would do. 422 when the two would change one rule twice.
    """
    caller = current_caller(request)
    if body.acronyms and not has_permission(caller, "acronym:create"):
        raise HTTPException(
            status_code=403,
            detail="Your role does not let you add acronyms. Nothing was changed.",
        )
    owner = caller.role == "admin"
    try:
        with graph_binding.writing(request) as writing:
            asked = resolve(body)
            if owner and asked.binds():
                raise _Waits(
                    held.changes.propose(
                        caller.username, operations=asked, after=after, valid=holdable
                    )
                )
            # Of anyone else, the write below refuses the rules.
            done, skipped = write(
                asked, by=resolve_internal_user(request, required=False), owner=owner
            )
    except _Waits as waits:
        change = waits.change
        return {"data": {"waiting": change.id, "changes": change.would()}}
    generation = writing.head.generation if writing is not None and done else None
    return {"data": {"done": done, "skipped": skipped, "generation": generation}}
