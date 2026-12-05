# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A command to operations: a fake model's answers resolved against the
wwi order desk's handbook in the session's store."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from auto_ontology.dal.tests.builders import Ontology, built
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


def taxonomy(*operations: dict[str, Any], not_understood: str | None = None) -> Model:
    return Model(
        TaxonomyAnswer(
            operations=[TaxonomyOperation(**op) for op in operations],
            not_understood=not_understood,
        )
    )


def processes(*operations: dict[str, Any], not_understood: str | None = None) -> Model:
    return Model(
        ProcessAnswer(
            operations=[ProcessOperation(**op) for op in operations],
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


def test_the_processes_view_without_a_process_answers_without_the_model(
    ontology: Ontology,
) -> None:
    model = processes({"op": "rename_role", "name": "Picker", "text": "Packer"})

    plan = interpret.interpret(PROCESSES, "rename the role Picker to Packer", ask=model)

    assert plan.operations == []
    assert plan.answer == interpret.NO_PROCESS
    assert model.asked == []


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
