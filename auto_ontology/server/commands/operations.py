# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The closed sets of operations a command in the Taxonomy and Processes
views can be: what the model answers, by names, and what a preview holds
and an apply takes, by ids."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from auto_ontology.utils.llm_invoke import StrictLLMOutputModel

TAXONOMY = "taxonomy"
PROCESSES = "processes"
Tab = Literal["taxonomy", "processes"]

TaxonomyOp = Literal[
    "add_edge", "remove_edge", "certify", "reject", "certify_all", "reject_all"
]
ProcessOp = Literal[
    "rename_role",
    "edit_text",
    "certify",
    "reject",
    "certify_all",
    "reject_all",
    "add_step",
    "remove_step",
    "move_step",
    "link_steps",
    "unlink_steps",
    "add_rule",
    "edit_rule",
    "remove_rule",
]
Op = Literal[TaxonomyOp, ProcessOp]
OPERATIONS: dict[str, frozenset[str]] = {
    TAXONOMY: frozenset(TaxonomyOp.__args__),
    PROCESSES: frozenset(ProcessOp.__args__),
}

#: The labels and relationship types a preview names, the graph's own
#: (:mod:`auto_ontology.dal.commands`): every label and type a statement
#: of a command names comes from these.
NodeLabel = Literal["Term", "Process", "Step", "Role", "BusinessRule"]
LinkKind = Literal["IS_A", "PART_OF", "NEXT"]

#: Objects one apply changes at most.
MAX_OBJECTS = 200
#: Operations one command makes at most.
MAX_OPERATIONS = 50


class _Named(StrictLLMOutputModel):
    target: Literal["term", "edge", "process", "step", "role", "rule"] | None = Field(
        default=None,
        description="What certify or reject acts on, and what edit_text rewrites.",
    )
    relation: Literal["IS_A", "PART_OF"] | None = Field(
        default=None, description="The kind of an edge."
    )
    name: str | None = Field(
        default=None,
        description="A Term's, role's or process's name, as the member wrote it.",
    )
    narrower: str | None = Field(
        default=None,
        description="An edge's narrower Term: the kind or the part.",
    )
    broader: str | None = Field(
        default=None,
        description="An edge's broader Term: what it is a kind or a part of.",
    )
    process: str | None = Field(default=None, description="A process's name.")
    position: int | None = Field(
        default=None,
        description="A step's number; for add_step where the new step goes.",
    )
    to_position: int | None = Field(
        default=None,
        description="move_step: the step's new number; link_steps and "
        "unlink_steps: the number of the step the link goes to.",
    )
    rule: str | None = Field(
        default=None, description="Words of the business rule meant, as shown."
    )
    text: str | None = Field(
        default=None, description="The new name or text, word for word."
    )
    scope: Literal["tab", "process"] | None = Field(
        default=None,
        description="certify_all and reject_all: everything shown, or one process.",
    )


class TaxonomyOperation(_Named):
    op: TaxonomyOp


class ProcessOperation(_Named):
    op: ProcessOp


class TaxonomyAnswer(StrictLLMOutputModel):
    operations: list[TaxonomyOperation] = Field(max_length=MAX_OPERATIONS)
    not_understood: str | None = Field(
        default=None,
        description="What of the command none of the operations can do, in one "
        "sentence; null when the operations do all of it.",
    )


class ProcessAnswer(StrictLLMOutputModel):
    operations: list[ProcessOperation] = Field(max_length=MAX_OPERATIONS)
    not_understood: str | None = Field(
        default=None,
        description="What of the command none of the operations can do, in one "
        "sentence; null when the operations do all of it.",
    )


class Target(BaseModel):
    """An object an operation acts on: a node by its label, or a
    relationship by its type."""

    label: NodeLabel | LinkKind
    id: str
    name: str


class Check(BaseModel):
    """What an object was when the preview was made
    (:func:`auto_ontology.dal.commands.fingerprints`); a ``HAS_STEP``
    check is the steps of the process ``id``, in their order."""

    label: NodeLabel | LinkKind | Literal["HAS_STEP"]
    id: str
    name: str
    fingerprint: str


class Planned(BaseModel):
    """One operation of a preview, by ids. ``targets`` are what it changes:
    for ``add_edge`` and ``link_steps`` the two ends, narrower or first
    step first. ``process`` is the process of a step or rule operation,
    ``position`` where ``add_step`` and ``move_step`` put the step, ``text``
    the new name or text. ``count`` is how many objects it changes, each
    step whose number it changes among them."""

    op: Op
    summary: str
    relation: LinkKind | None = None
    targets: list[Target] = Field(default_factory=list)
    process: str | None = None
    position: int | None = None
    text: str | None = Field(default=None, max_length=2000)
    count: int = 1
    checks: list[Check] = Field(default_factory=list)
