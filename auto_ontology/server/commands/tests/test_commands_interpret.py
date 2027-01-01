# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A command to operations: a fake model's answers resolved against the
wwi order desk's handbook in the session's store."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ValidationError

from auto_ontology.dal.tests.builders import Ontology, built
from auto_ontology.documents.items import ProcessItem, StepItem
from auto_ontology.retrieval.semantic_chat import graph_queries
from auto_ontology.server.commands import interpret
from auto_ontology.server.commands.operations import (
    MAX_OBJECTS,
    PROCESSES,
    TAXONOMY,
    ProcessAnswer,
    ProcessOperation,
    TaxonomyAnswer,
    TaxonomyOperation,
)
from auto_ontology.server.commands.tests import desk


@pytest.fixture(autouse=True)
def require_store() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")


@pytest.fixture
def ontology() -> Iterator[Ontology]:
    yield from built()


@pytest.fixture
def ids(ontology: Ontology) -> dict[str, Any]:
    desk.write()
    return desk.ids()


class Model:
    """Answers each command with the operations given, and keeps what it
    was asked."""

    def __init__(self, answer: BaseModel | None) -> None:
        self.answer = answer
        self.asked: list[list[BaseMessage]] = []

    def __call__(
        self, messages: list[BaseMessage], schema: type[BaseModel]
    ) -> BaseModel | None:
        self.asked.append(messages)
        assert self.answer is None or isinstance(self.answer, schema)
        return self.answer


def taxonomy(
    *operations: dict[str, Any],
    not_understood: str | None = None,
    question: dict[str, Any] | None = None,
) -> Model:
    return Model(
        TaxonomyAnswer(
            operations=[TaxonomyOperation(**op) for op in operations],
            question=question,
            not_understood=not_understood,
        )
    )


def processes(
    *operations: dict[str, Any],
    not_understood: str | None = None,
    question: dict[str, Any] | None = None,
) -> Model:
    return Model(
        ProcessAnswer(
            operations=[ProcessOperation(**op) for op in operations],
            question=question,
            not_understood=not_understood,
        )
    )


def test_an_edge_to_add_is_two_terms_found_by_name_or_synonym(
    ids: dict[str, Any],
) -> None:
    model = taxonomy(
        {
            "op": "add_edge",
            "relation": "PART_OF",
            "narrower": "restorder",
            "broader": "pick waves",
        }
    )

    plan = interpret.interpret(TAXONOMY, "restorder is part of pick waves", ask=model)

    (planned,) = plan.operations
    assert (planned.op, planned.relation) == ("add_edge", "PART_OF")
    assert [(t.id, t.name) for t in planned.targets] == [
        (ids["Backorder"], "Backorder"),
        (ids["Pick wave"], "Pick wave"),
    ]
    assert {check.id for check in planned.checks} == {
        ids["Backorder"],
        ids["Pick wave"],
    }
    assert planned.summary == "Add Backorder PART_OF Pick wave"
    assert plan.count == 1 and "Apply" in plan.answer
    (system, human) = model.asked[0]
    assert "IS_A" in system.content and "PART_OF" in system.content
    assert "- Backorder IS_A Order line (extracted)" in human.content
    assert ids["Backorder"] not in human.content
    assert human.content.endswith("The command: restorder is part of pick waves")


@pytest.mark.parametrize("tab", list(interpret._INSTRUCTIONS))
def test_the_model_is_told_to_plan_a_name_the_view_does_not_show(tab: str) -> None:
    """A view shows some of the names, and the app looks up the others."""
    (system, _) = interpret._messages(tab, [], "certify Dry goods")

    assert "a name that the lines below do not show, never refuse it" in " ".join(
        str(system.content).split()
    )


def test_an_edge_to_remove_certify_or_reject_is_the_stated_one(
    ids: dict[str, Any],
) -> None:
    for op in ("remove_edge", "certify", "reject"):
        model = taxonomy(
            {
                "op": op,
                "target": "edge",
                "relation": "IS_A",
                "narrower": "Backorder",
                "broader": "Order line",
            }
        )
        (planned,) = interpret.interpret(TAXONOMY, op, ask=model).operations
        assert [(t.label, t.id) for t in planned.targets] == [("IS_A", ids["IS_A"])]

    model = taxonomy(
        {
            "op": "remove_edge",
            "relation": "PART_OF",
            "narrower": "Backorder",
            "broader": "Order line",
        }
    )
    plan = interpret.interpret(TAXONOMY, "remove", ask=model)
    assert plan.operations == []
    assert "No Backorder PART_OF Order line is stated" in plan.answer


def test_a_term_is_certified_or_rejected_and_all_takes_what_nobody_decided(
    ids: dict[str, Any],
) -> None:
    (planned,) = interpret.interpret(
        TAXONOMY,
        "certify pick wave",
        ask=taxonomy({"op": "certify", "target": "term", "name": "pick wave"}),
    ).operations
    assert [(t.label, t.id) for t in planned.targets] == [("Term", ids["Pick wave"])]

    (every,) = interpret.interpret(
        TAXONOMY, "certify all", ask=taxonomy({"op": "certify_all"})
    ).operations
    assert {t.id for t in every.targets} == {
        ids["Backorder"],
        ids["Order line"],
        ids["IS_A"],
    }
    assert every.count == 3
    assert every.summary == "Certify 3 statements shown that nobody decided"


def test_all_is_capped_at_two_hundred(
    ids: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(interpret, "MAX_OBJECTS", 2)

    (every,) = interpret.interpret(
        TAXONOMY, "reject all", ask=taxonomy({"op": "reject_all"})
    ).operations

    assert every.count == 2 and len(every.targets) == 2
    assert "the first 2 of 3: at most 2 at a time" in every.summary
    assert MAX_OBJECTS == 200


def test_a_name_that_matches_nothing_or_several_plans_nothing(
    ids: dict[str, Any], ontology: Ontology
) -> None:
    missing = interpret.interpret(
        TAXONOMY,
        "Backorder is a kind of Shipment",
        ask=taxonomy(
            {
                "op": "add_edge",
                "relation": "IS_A",
                "narrower": "Backorder",
                "broader": "Shipment",
            }
        ),
    )
    assert missing.operations == []
    assert "I found no Term 'Shipment'." in missing.answer
    assert "Nothing was changed." in missing.answer

    schema = ontology.schema(ontology.database(f"wwi-two-{ontology.prefix}"))
    ontology.term("Pick wave", represents=[ontology.table(schema, "pick_waves")])
    twice = interpret.interpret(
        TAXONOMY,
        "certify pick wave",
        ask=taxonomy({"op": "certify", "target": "term", "name": "Pick wave"}),
    )
    assert twice.operations == []
    assert "'Pick wave' matches 2 Terms" in twice.answer
    assert (
        "Pick wave (from a document)" in twice.answer
        and "Pick wave (from data)" in twice.answer
    )


def test_a_question_is_answered_from_the_whole_ontology_and_plans_nothing(
    ontology: Ontology, monkeypatch: pytest.MonkeyPatch
) -> None:
    handbook = desk.handbook()
    loading = StepItem(1, "The driver loads the order.", desk.CITED)
    shipping = ProcessItem("Shipping", (loading,), desk.CITED)
    desk.write(dataclasses.replace(handbook, processes=[*handbook.processes, shipping]))
    queries = graph_queries.GraphQueries(hidden=set, search=lambda _text, _labels: [])

    def answer(command: str, **question: Any) -> interpret.Plan:
        return interpret.interpret(
            PROCESSES,
            command,
            ask=processes(question=question),
            answering=queries.answer,
        )

    lacking = answer(
        "how many processes are missing a role",
        query="gaps",
        type="Process",
        missing="role",
    )
    # A model fills the state for a command that names none: it is left out.
    steps = answer(
        "which steps have no role",
        query="gaps",
        type="steps",
        missing="role",
        state="certified",
    )
    roles = answer("how many roles are there", query="count", type="Role")
    certified = answer(
        "how many certified roles are there",
        query="count",
        type="Role",
        state="certified",
    )
    widgets = answer("how many widgets are there", query="count", type="Widget")
    monkeypatch.setattr(interpret, "LISTED", 2)
    listed = answer("list the steps", query="list", type="Step")

    assert (lacking.operations, lacking.count) == ([], 0)
    assert lacking.answer == '1 process has a step with no role: "Shipping".'
    assert steps.answer == '1 step has no role: "The driver loads the order.".'
    assert roles.answer == "There are 2 roles."
    assert certified.answer == "There are no certified roles."
    assert widgets.answer.startswith(
        "I cannot answer that: type 'Widget' is none of Term"
    )
    assert listed.answer == (
        "There are 4 steps. Here are 1 to 2, by name; the list is cut there, "
        'the chat lists the rest: "The driver loads the order.", '
        '"The packer packs the order.".'
    )


def test_the_members_earlier_commands_are_read_with_the_next_one(
    ids: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    earlier = [
        interpret.Turn("how many processes are there", "There is 1 process."),
        interpret.Turn(
            "the Packer performs step 1   of Picking",
            "1 change, 1 object: Apply to make them.",
            ("Have Packer perform step 1 of Picking",),
            "cancelled, not made",
        ),
        interpret.Turn("x" * 400, "y" * 700),
    ]
    model = processes(
        {"op": "assign_role", "name": "Packer", "process": "Picking", "position": 2}
    )

    plan = interpret.interpret(
        PROCESSES, "the same for step 2", earlier=earlier, ask=model
    )
    alone = processes({"op": "certify", "target": "process", "process": "Picking"})
    interpret.interpret(PROCESSES, "certify Picking", ask=alone)
    monkeypatch.setattr(interpret, "REMEMBERED", 1)
    last = processes({"op": "certify", "target": "process", "process": "Picking"})
    interpret.interpret(PROCESSES, "certify Picking", earlier=earlier[:2], ask=last)

    assert [planned.summary for planned in plan.operations] == [
        "Have Packer perform step 2 of Picking"
    ]
    (system, human) = model.asked[0]
    assert "earlier commands in this view" in system.content
    assert human.content.endswith(
        "- Picker (extracted)\n"
        "Systems (name, review state):\n"
        "\n"
        "The member's earlier commands in this view, oldest first:\n"
        "1. Command: how many processes are there\n"
        "   Answer: There is 1 process.\n"
        "2. Command: the Packer performs step 1 of Picking\n"
        "   Answer: 1 change, 1 object: Apply to make them.\n"
        "   Changes shown: Have Packer perform step 1 of Picking\n"
        "   Outcome: cancelled, not made\n"
        f"3. Command: {'x' * 297}...\n"
        f"   Answer: {'y' * 597}...\n"
        "\n"
        "The command: the same for step 2"
    )
    assert "earlier commands in this view, oldest" not in alone.asked[0][1].content
    kept = last.asked[0][1].content
    assert "1. Command: the Packer performs" in kept
    assert "how many processes are there" not in kept


def test_a_question_takes_no_free_text_from_the_model() -> None:
    """A model given a field of text fills it for a command that has none,
    with a word of the command or the word null."""
    with pytest.raises(ValidationError):
        ProcessAnswer(
            operations=[],
            question={
                "query": "gaps",
                "type": "Step",
                "missing": "role",
                "contains": "role",
            },
        )


def test_a_question_beside_a_change_or_something_else_is_not_answered(
    ids: dict[str, Any],
) -> None:
    question = {"query": "count", "type": "Role"}
    refused = interpret.interpret(
        PROCESSES,
        "how many roles are there, and read the orders table",
        ask=processes(question=question, not_understood="I cannot read the data."),
    )
    changed = interpret.interpret(
        PROCESSES,
        "certify Picking and say how many roles there are",
        ask=processes(
            {"op": "certify", "target": "process", "process": "Picking"},
            question=question,
        ),
    )

    # A reason the model ended itself gets one full stop, and the refusal
    # says what the view does take.
    assert refused.answer.startswith(
        "I cannot do that: I cannot read the data. Nothing was changed. "
        "This view takes: add, rename or remove a process, rename or remove a role"
    )
    assert refused.answer.endswith(
        "Terms and their edges are changed in the Taxonomy view."
    )
    assert [planned.op for planned in changed.operations] == ["certify"]


def test_a_command_outside_the_set_or_unanswered_plans_nothing(
    ids: dict[str, Any],
) -> None:
    refused = interpret.interpret(
        TAXONOMY,
        "delete the Term Order",
        ask=taxonomy(not_understood="deleting a Term is not something this view does"),
    )
    assert refused.operations == []
    assert refused.answer.startswith("I cannot do that: deleting a Term")

    silent = interpret.interpret(TAXONOMY, "anything", ask=Model(None))
    assert silent.operations == [] and "did not answer" in silent.answer

    partly = interpret.interpret(
        PROCESSES,
        "certify Picking and drop the orders table",
        ask=processes(
            {"op": "certify", "target": "process", "process": "Picking"},
            not_understood="dropping a table",
        ),
    )
    assert partly.operations == []


def test_the_first_process_is_added_by_a_command(ontology: Ontology) -> None:
    model = processes({"op": "add_process", "text": "Returns"})

    plan = interpret.interpret(PROCESSES, "add the process Returns", ask=model)
    other = interpret.interpret(
        PROCESSES,
        "certify all in Picking",
        ask=processes({"op": "certify_all", "process": "Picking"}),
    )

    assert [planned.summary for planned in plan.operations] == [
        "Add the process Returns"
    ]
    assert model.asked[0][1].content.startswith("Roles (name, review state):")
    assert other.answer == "I found no process 'Picking'. Nothing was changed."


def test_each_process_operation_resolves_by_name_number_and_words(
    ids: dict[str, Any],
) -> None:
    cases = [
        (
            {"op": "rename_role", "name": "picker", "text": "Order picker"},
            [ids["Picker"]],
        ),
        (
            {
                "op": "edit_text",
                "target": "process",
                "process": "Picking",
                "text": "Picking orders",
            },
            [ids["Picking"]],
        ),
        (
            {
                "op": "edit_text",
                "target": "step",
                "process": "Picking",
                "position": 2,
                "text": "Pick the goods.",
            },
            [ids["step 2"]],
        ),
        (
            {"op": "certify", "target": "step", "process": "Picking", "position": 3},
            [ids["step 3"]],
        ),
        ({"op": "reject", "target": "role", "name": "Packer"}, [ids["Packer"]]),
        ({"op": "certify", "target": "rule", "rule": "credit hold"}, [ids["rule"]]),
        (
            {"op": "certify", "target": "process", "process": "picking"},
            [ids["Picking"]],
        ),
        (
            {
                "op": "add_step",
                "process": "Picking",
                "position": 2,
                "text": "Check the stock.",
            },
            [],
        ),
        ({"op": "remove_step", "process": "Picking", "position": 1}, [ids["step 1"]]),
        (
            {"op": "move_step", "process": "Picking", "position": 3, "to_position": 1},
            [ids["step 3"]],
        ),
        (
            {"op": "link_steps", "process": "Picking", "position": 3, "to_position": 1},
            [ids["step 3"], ids["step 1"]],
        ),
        (
            {
                "op": "unlink_steps",
                "process": "Picking",
                "position": 1,
                "to_position": 2,
            },
            [ids["step 1"], ids["step 2"]],
        ),
        (
            {
                "op": "add_rule",
                "process": "Picking",
                "text": "A backorder is picked first.",
            },
            [],
        ),
        (
            {
                "op": "edit_rule",
                "rule": "An order on credit hold is not picked.",
                "text": "Held orders wait.",
            },
            [ids["rule"]],
        ),
        ({"op": "remove_rule", "rule": "credit hold"}, [ids["rule"]]),
        ({"op": "reject", "rule": "credit hold"}, [ids["rule"]]),
        ({"op": "reject", "process": "Picking"}, [ids["Picking"]]),
    ]
    for operation, targets in cases:
        plan = interpret.interpret(PROCESSES, "a command", ask=processes(operation))
        assert plan.operations, (operation, plan.answer)
        (planned,) = plan.operations
        assert [t.id for t in planned.targets] == targets, operation
    (added,) = interpret.interpret(
        PROCESSES, "add", ask=processes(cases[7][0])
    ).operations
    assert (added.process, added.position, added.text) == (
        ids["Picking"],
        2,
        "Check the stock.",
    )
    step_checks = {check.id for check in added.checks}
    assert {ids["Picking"], ids["step 1"], ids["step 2"], ids["step 3"]} <= step_checks


def test_the_open_process_is_the_default_and_all_in_it_is_scoped(
    ids: dict[str, Any],
) -> None:
    model = processes({"op": "certify_all", "scope": "process"})
    (every,) = interpret.interpret(
        PROCESSES, "certify all", selected=ids["Picking"], ask=model
    ).operations
    assert {t.id for t in every.targets} == {
        ids["Picking"],
        ids["step 1"],
        ids["step 2"],
        ids["step 3"],
        ids["Picker"],
        ids["Packer"],
        ids["rule"],
    }
    (_, human) = model.asked[0]
    assert "Process Picking (open) (extracted), steps:" in human.content
    assert "1. The picker prints the pick list. (extracted) by Picker" in human.content

    nameless = interpret.interpret(
        PROCESSES, "remove step 9", ask=processes({"op": "remove_step", "position": 9})
    )
    assert "I found no step '9 of Picking'." in nameless.answer


def test_a_role_rename_to_a_name_taken_is_refused(ids: dict[str, Any]) -> None:
    plan = interpret.interpret(
        PROCESSES,
        "rename Picker to Packer",
        ask=processes({"op": "rename_role", "name": "Picker", "text": "packer"}),
    )
    assert plan.operations == []
    assert "A role named 'packer' exists already." in plan.answer


def test_a_name_longer_than_a_preview_holds_is_refused(ids: dict[str, Any]) -> None:
    long = "Backorder " * 21

    plan = interpret.interpret(
        TAXONOMY, "add it", ask=taxonomy({"op": "add_term", "name": long})
    )

    assert plan.operations == []
    assert plan.answer == (
        "A name of the command is longer than 200 characters, or a text longer "
        "than 2000: shorten it. Nothing was changed."
    )
