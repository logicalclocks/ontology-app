# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Applying a command's preview to the wwi order desk's handbook in the
session's store: each operation, what the documents job does after it,
and what an apply refuses."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import pytest
from pydantic import ValidationError

from auto_ontology.dal import commands as dal
from auto_ontology.dal import documents as graph
from auto_ontology.dal.tests.builders import Ontology, built
from auto_ontology.documents.items import Extraction, ProcessItem, StepItem
from auto_ontology.server.commands import apply, interpret
from auto_ontology.server.commands.operations import PROCESSES, TAXONOMY, Planned
from auto_ontology.server.commands.tests import desk
from auto_ontology.server.commands.tests.test_commands_interpret import (
    processes,
    taxonomy,
)
from auto_ontology.store import cypher

BY = "anna"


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


def _plan(
    tab: str, *operations: dict[str, Any], selected: str | None = None
) -> list[Planned]:
    model = taxonomy(*operations) if tab == TAXONOMY else processes(*operations)
    plan = interpret.interpret(tab, "a command", selected=selected, ask=model)
    assert plan.operations, plan.answer
    return plan.operations


def _run(
    tab: str, *operations: dict[str, Any], command: str = "a command"
) -> apply.Outcome:
    return apply.apply(tab, command, _plan(tab, *operations), by=BY)


def _edges() -> dict[tuple[str, str, str], dict[str, Any]]:
    names = {
        row["id"]: row["name"]
        for row in cypher.read("MATCH (t:Term) RETURN t.id AS id, t.name AS name")
    }
    return {
        (names[e["source"]], e["kind"], names[e["target"]]): e for e in dal.hierarchy()
    }


def _picking() -> dict[str, Any]:
    (found,) = [p for p in dal.processes() if p["name"].startswith("Picking")]
    return found


def _steps() -> list[tuple[int, str, str]]:
    return [(s["position"], s["text"], s["state"]) for s in _picking()["steps"]]


# region Taxonomy


def test_an_edge_added_is_a_certified_statement_the_views_and_chat_read(
    ids: dict[str, Any],
) -> None:
    outcome = _run(
        TAXONOMY,
        {
            "op": "add_edge",
            "relation": "IS_A",
            "narrower": "Pick wave",
            "broader": "Order",
        },
        command="pick wave is a kind of order",
    )

    assert outcome.done == ["Add Pick wave IS_A Order"] and outcome.skipped == []
    edge = _edges()[("Pick wave", "IS_A", "Order")]
    assert (edge["state"], edge["document_id"]) == ("certified", None)
    (stamp,) = cypher.read(
        "MATCH ()-[r:IS_A]->() WHERE r.id = $id RETURN r.decided_by AS by, r.src AS src,"
        " r.src_ref AS ref",
        id=edge["id"],
    )
    assert stamp == {
        "by": BY,
        "src": "person",
        "ref": "command: pick wave is a kind of order",
    }
    drawn = {link["id"] for link in graph.document_graph()["links"]}
    assert edge["id"] in drawn
    said = graph.broader_and_narrower([ids["Pick wave"]])
    assert [row["id"] for row in said] == [edge["id"]]


def test_an_edge_stated_already_or_closing_a_cycle_is_skipped(
    ids: dict[str, Any],
) -> None:
    outcome = _run(
        TAXONOMY,
        {
            "op": "add_edge",
            "relation": "IS_A",
            "narrower": "Backorder",
            "broader": "Order line",
        },
        {
            "op": "add_edge",
            "relation": "IS_A",
            "narrower": "Order line",
            "broader": "Pick wave",
        },
        {
            "op": "add_edge",
            "relation": "IS_A",
            "narrower": "Pick wave",
            "broader": "Backorder",
        },
    )

    assert outcome.done == ["Add Order line IS_A Pick wave"]
    assert outcome.skipped == [
        {"summary": "Add Backorder IS_A Order line", "reason": "It is stated already."},
        {
            "summary": "Add Pick wave IS_A Backorder",
            "reason": "It would close a cycle of IS_A.",
        },
    ]
    assert ("Pick wave", "IS_A", "Backorder") not in _edges()


def test_certifying_a_rejected_edge_that_would_close_a_cycle_is_skipped(
    ids: dict[str, Any],
) -> None:
    _run(
        TAXONOMY,
        {
            "op": "reject",
            "target": "edge",
            "relation": "IS_A",
            "narrower": "Backorder",
            "broader": "Order line",
        },
    )
    _run(
        TAXONOMY,
        {
            "op": "add_edge",
            "relation": "IS_A",
            "narrower": "Order line",
            "broader": "Backorder",
        },
    )

    outcome = _run(
        TAXONOMY,
        {
            "op": "certify",
            "target": "edge",
            "relation": "IS_A",
            "narrower": "Backorder",
            "broader": "Order line",
        },
    )

    assert outcome.done == []
    assert outcome.skipped == [
        {
            "summary": "Certify Backorder IS_A Order line",
            "reason": "It would close a cycle of IS_A.",
        }
    ]
    edges = _edges()
    assert edges[("Backorder", "IS_A", "Order line")]["state"] == "rejected"
    assert edges[("Order line", "IS_A", "Backorder")]["state"] == "certified"
    again = _run(
        TAXONOMY,
        {
            "op": "add_edge",
            "relation": "IS_A",
            "narrower": "Backorder",
            "broader": "Order line",
        },
    )
    assert again.skipped[0]["reason"] == "It would close a cycle of IS_A."


def test_removing_a_documents_edge_rejects_it_for_good_and_a_persons_goes(
    ids: dict[str, Any],
) -> None:
    _run(
        TAXONOMY,
        {
            "op": "add_edge",
            "relation": "PART_OF",
            "narrower": "Order line",
            "broader": "Order",
        },
    )
    outcome = _run(
        TAXONOMY,
        {
            "op": "remove_edge",
            "relation": "IS_A",
            "narrower": "Backorder",
            "broader": "Order line",
        },
        {
            "op": "remove_edge",
            "relation": "PART_OF",
            "narrower": "Order line",
            "broader": "Order",
        },
    )

    assert len(outcome.done) == 2
    edges = _edges()
    assert edges[("Backorder", "IS_A", "Order line")]["state"] == "rejected"
    assert ("Order line", "PART_OF", "Order") not in edges
    desk.write()
    assert _edges()[("Backorder", "IS_A", "Order line")]["state"] == "rejected"


def test_terms_and_edges_are_certified_and_rejected(
    ids: dict[str, Any], ontology: Ontology
) -> None:
    schema = ontology.schema(ontology.database(f"wwi-data-{ontology.prefix}"))
    ontology.term("Shipment", represents=[ontology.table(schema, "shipments")])

    certified = _run(
        TAXONOMY,
        {"op": "certify", "target": "term", "name": "Pick wave"},
        {"op": "certify", "target": "term", "name": "Shipment"},
        {
            "op": "certify",
            "target": "edge",
            "relation": "IS_A",
            "narrower": "Backorder",
            "broader": "Order line",
        },
    )
    rejected = _run(TAXONOMY, {"op": "reject", "target": "term", "name": "Shipment"})

    assert len(certified.done) == 3
    terms = {term["name"]: term for term in dal.terms()}
    assert terms["Pick wave"]["state"] == "certified"
    (flags,) = cypher.read(
        "MATCH (t:Term {id: $id}) RETURN t.name_certified AS n, t.description_certified AS d",
        id=terms["Shipment"]["id"],
    )
    assert flags == {"n": True, "d": True}
    assert _edges()[("Backorder", "IS_A", "Order line")]["state"] == "certified"
    assert rejected.done == []
    assert rejected.skipped[0]["reason"].endswith(apply.FROM_DATA)


def test_certify_all_decides_what_nobody_decided(ids: dict[str, Any]) -> None:
    graph.reject("Term", ids["Order line"], by=BY)

    outcome = _run(TAXONOMY, {"op": "certify_all"})

    assert outcome.done == ["Certify 2 statements shown that nobody decided"]
    states = {term["name"]: term["state"] for term in dal.terms()}
    assert states["Backorder"] == "certified"
    assert "Order line" not in states
    assert _edges()[("Backorder", "IS_A", "Order line")]["state"] == "certified"


# endregion
# region Processes


def test_a_role_renamed_keeps_its_name_when_the_document_is_read_again(
    ids: dict[str, Any],
) -> None:
    outcome = _run(
        PROCESSES, {"op": "rename_role", "name": "Picker", "text": "Order picker"}
    )

    assert outcome.done == ["Rename the role Picker to Order picker"]
    desk.write()
    roles = {role["id"]: role for role in dal.roles()}
    assert (roles[ids["Picker"]]["name"], roles[ids["Picker"]]["state"]) == (
        "Order picker",
        "certified",
    )


def test_texts_are_rewritten_and_certified(ids: dict[str, Any]) -> None:
    _run(
        PROCESSES,
        {
            "op": "edit_text",
            "target": "step",
            "process": "Picking",
            "position": 2,
            "text": "Pick the goods by wave.",
        },
        {
            "op": "edit_text",
            "target": "process",
            "process": "Picking",
            "text": "Picking orders",
        },
    )
    desk.write()

    assert _picking()["name"] == "Picking orders"
    assert _steps()[1] == (2, "Pick the goods by wave.", "certified")


def test_steps_are_added_moved_and_removed_in_order(ids: dict[str, Any]) -> None:
    _run(
        PROCESSES,
        {
            "op": "add_step",
            "process": "Picking",
            "position": 2,
            "text": "Check the stock.",
        },
    )
    assert _steps() == [
        (1, "The picker prints the pick list.", "extracted"),
        (2, "Check the stock.", "certified"),
        (3, "The picker picks the goods.", "extracted"),
        (4, "The packer packs the order.", "extracted"),
    ]
    view = graph.process_view()
    (picking,) = view["processes"]
    assert [step["text"] for step in picking["steps"]][1] == "Check the stock."

    _run(
        PROCESSES,
        {"op": "move_step", "process": "Picking", "position": 4, "to_position": 1},
    )
    assert [text for _, text, _ in _steps()] == [
        "The packer packs the order.",
        "The picker prints the pick list.",
        "Check the stock.",
        "The picker picks the goods.",
    ]
    assert _steps()[0][2] == "certified"

    _run(PROCESSES, {"op": "remove_step", "process": "Picking", "position": 3})
    assert [text for _, text, _ in _steps()] == [
        "The packer packs the order.",
        "The picker prints the pick list.",
        "The picker picks the goods.",
    ]
    _run(PROCESSES, {"op": "remove_step", "process": "Picking", "position": 2})
    assert _steps()[1] == (2, "The picker prints the pick list.", "rejected")
    (picking,) = graph.process_view()["processes"]
    assert "The picker prints the pick list." not in [
        s["text"] for s in picking["steps"]
    ]


def test_steps_are_linked_and_unlinked_with_next(ids: dict[str, Any]) -> None:
    outcome = _run(
        PROCESSES,
        {"op": "link_steps", "process": "Picking", "position": 3, "to_position": 1},
        {"op": "unlink_steps", "process": "Picking", "position": 1, "to_position": 2},
    )
    desk.write()

    assert outcome.done == [
        "Link step 3 to step 1 of Picking",
        "Unlink step 1 to step 2 of Picking",
    ]
    loop = dal.links_between(
        dal.NEXT, (dal.STEP, ids["step 3"]), (dal.STEP, ids["step 1"])
    )
    assert [(link["state"], link["document_id"]) for link in loop] == [
        ("certified", None)
    ]
    (picking,) = graph.process_view()["processes"]
    following = {step["position"]: step["next"] for step in picking["steps"]}
    assert following == {1: [], 2: [ids["step 3"]], 3: [ids["step 1"]]}
    cut = dal.links_between(
        dal.NEXT, (dal.STEP, ids["step 1"]), (dal.STEP, ids["step 2"])
    )
    assert [link["state"] for link in cut] == ["rejected"]
    again = _run(
        PROCESSES,
        {"op": "unlink_steps", "process": "Picking", "position": 1, "to_position": 2},
    )
    assert again.skipped == [
        {"summary": "Unlink step 1 to step 2 of Picking", "reason": "It is not stated."}
    ]


def test_rules_are_added_rewritten_and_removed(ids: dict[str, Any]) -> None:
    _run(
        PROCESSES,
        {
            "op": "add_rule",
            "process": "Picking",
            "text": "A backorder is picked first.",
        },
        {
            "op": "edit_rule",
            "rule": "credit hold",
            "text": "An order on credit hold waits.",
        },
    )
    (picking_rules,) = [graph.process_view()["rules"]]
    texts = {rule["name"]: rule["state"] for rule in picking_rules}
    assert texts == {
        "A backorder is picked first.": "certified",
        "An order on credit hold waits.": "certified",
    }
    desk.write()
    assert {rule["name"] for rule in graph.process_view()["rules"]} == set(texts)

    _run(
        PROCESSES,
        {"op": "remove_rule", "rule": "picked first"},
        {"op": "remove_rule", "rule": "credit hold"},
    )
    rules = {rule["text"]: rule["state"] for rule in dal.rules()}
    assert rules == {"An order on credit hold waits.": "rejected"}


def test_certify_all_in_a_process(ids: dict[str, Any]) -> None:
    plan = _plan(
        PROCESSES, {"op": "certify_all", "scope": "process"}, selected=ids["Picking"]
    )
    outcome = apply.apply(PROCESSES, "certify all", plan, by=BY)

    assert outcome.done and outcome.skipped == []
    assert {s for _, _, s in _steps()} == {"certified"}
    assert {role["state"] for role in dal.roles()} == {"certified"}


# endregion
# region Refusals


def test_a_preview_of_what_changed_since_is_refused_and_nothing_written(
    ids: dict[str, Any],
) -> None:
    plan = _plan(
        PROCESSES,
        {"op": "rename_role", "name": "Packer", "text": "Order packer"},
        {
            "op": "edit_text",
            "target": "step",
            "process": "Picking",
            "position": 1,
            "text": "Print it.",
        },
    )
    graph.certify("Step", ids["step 1"], by="olle")

    with pytest.raises(
        apply.Stale, match="step 1 of Picking changed since the preview"
    ):
        apply.apply(PROCESSES, "a command", plan, by=BY)
    assert {role["name"] for role in dal.roles()} == {"Picker", "Packer"}


def test_an_operation_no_preview_makes_is_refused(ids: dict[str, Any]) -> None:
    (planned,) = _plan(
        TAXONOMY, {"op": "certify", "target": "term", "name": "Backorder"}
    )
    (edge,) = _plan(
        TAXONOMY,
        {
            "op": "add_edge",
            "relation": "IS_A",
            "narrower": "Pick wave",
            "broader": "Order",
        },
    )
    (added,) = _plan(
        PROCESSES, {"op": "add_step", "process": "Picking", "text": "Seal the box."}
    )

    with pytest.raises(apply.Refused, match="not an operation of the processes view"):
        apply.check(PROCESSES, [edge])
    with pytest.raises(apply.Refused, match="does not name what certify acts on"):
        apply.check(PROCESSES, [planned])
    forged = planned.model_copy(update={"checks": []})
    with pytest.raises(apply.Refused, match="was not made by a preview"):
        apply.check(TAXONOMY, [forged])
    renamed = planned.model_copy(update={"op": "rename_role"})
    with pytest.raises(apply.Refused):
        apply.check(TAXONOMY, [renamed])
    unread = added.model_copy(
        update={"checks": [c for c in added.checks if c.label != dal.PROCESS]}
    )
    with pytest.raises(apply.Refused, match="did not read its process"):
        apply.check(PROCESSES, [unread])
    unordered = added.model_copy(
        update={"checks": [c for c in added.checks if c.label != dal.HAS_STEP]}
    )
    with pytest.raises(apply.Refused, match="did not read the process's steps"):
        apply.check(PROCESSES, [unordered])


def test_a_label_or_type_outside_the_closed_sets_never_reaches_a_statement(
    ids: dict[str, Any],
) -> None:
    (edge,) = _plan(
        TAXONOMY,
        {
            "op": "certify",
            "target": "edge",
            "relation": "IS_A",
            "narrower": "Backorder",
            "broader": "Order line",
        },
    )
    injected = "IS_A]->() DETACH DELETE r //"
    for field, value in (
        ("relation", injected),
        ("targets", [{"label": injected, "id": ids["IS_A"], "name": "x"}]),
        (
            "checks",
            [
                {
                    "label": "Term`) DETACH DELETE n //",
                    "id": "x",
                    "name": "x",
                    "fingerprint": "",
                }
            ],
        ),
    ):
        with pytest.raises(ValidationError):
            Planned.model_validate({**edge.model_dump(), field: value})

    for call in (
        lambda: dal.fingerprints([(injected, ids["IS_A"])]),
        lambda: dal.decide_links(injected, [ids["IS_A"]], "certified", by=BY),
        lambda: dal.decide_nodes("Term) DETACH DELETE n //", ["x"], "certified", by=BY),
        lambda: dal.remove_links(injected, [ids["IS_A"]], by=BY),
        lambda: dal.links_between(
            dal.IS_A, (dal.TERM, ids["Backorder"]), ("Term) DETACH DELETE a //", "x")
        ),
        lambda: dal.add_link(
            injected, (dal.TERM, ids["Backorder"]), (dal.TERM, ids["Order"]), by=BY
        ),
        lambda: dal.rewrite("Term) DETACH DELETE n //", "x", {}, by=BY),
        lambda: dal.remove_node("Term) DETACH DELETE n //", "x", by=BY),
    ):
        with pytest.raises(ValueError, match="is not one of"):
            call()
    assert ("Backorder", "IS_A", "Order line") in _edges()


def _long_process(steps: int) -> None:
    desk.write(
        Extraction(
            processes=[
                ProcessItem(
                    "Picking",
                    tuple(
                        StepItem(n, f"The picker checks shelf {n}.", desk.CITED)
                        for n in range(1, steps + 1)
                    ),
                    desk.CITED,
                )
            ]
        )
    )


@pytest.mark.parametrize("steps", [200, 201])
def test_a_reorder_counts_every_step_it_renumbers(
    ontology: Ontology, steps: int
) -> None:
    _long_process(steps)
    move = {
        "op": "move_step",
        "process": "Picking",
        "position": steps,
        "to_position": 1,
    }

    plan = interpret.interpret(PROCESSES, "last first", ask=processes(move))

    if steps == 200:
        (planned,) = plan.operations
        assert (plan.count, planned.count) == (200, 200)
        apply.apply(PROCESSES, "last first", plan.operations, by=BY)
        assert _steps()[0][1] == "The picker checks shelf 200."
    else:
        assert plan.operations == []
        assert "That changes 201 objects, more than 200" in plan.answer
        with pytest.raises(apply.Refused, match="201 objects, more than 200"):
            apply.apply(PROCESSES, "last first", _planned_move(steps), by=BY)
        assert _steps()[0][1] == "The picker checks shelf 1."


def _planned_move(steps: int) -> list[Planned]:
    """The move of the last of ``steps`` steps to the first, as a preview
    would hold it, made without the preview's cap."""
    picking = _picking()
    last = picking["steps"][-1]
    rows = [(dal.PROCESS, picking, "Picking"), (dal.HAS_STEP, picking, "its steps")]
    rows += [(dal.STEP, step, "a step") for step in picking["steps"]]
    return [
        Planned(
            op="move_step",
            summary=f"Move step {steps} of Picking to 1",
            targets=[{"label": dal.STEP, "id": last["id"], "name": "last"}],
            process=picking["id"],
            position=1,
            checks=interpret._checks(rows),
        )
    ]


def test_counts_take_each_object_once_and_only_the_steps_that_move(
    ids: dict[str, Any],
) -> None:
    (moved,) = _plan(
        PROCESSES,
        {"op": "move_step", "process": "Picking", "position": 2, "to_position": 3},
    )
    (appended,) = _plan(
        PROCESSES, {"op": "add_step", "process": "Picking", "text": "Seal the box."}
    )
    (inserted,) = _plan(
        PROCESSES,
        {"op": "add_step", "process": "Picking", "position": 1, "text": "Read it."},
    )
    (rejected,) = _plan(
        PROCESSES, {"op": "remove_step", "process": "Picking", "position": 1}
    )
    plan = interpret.interpret(
        PROCESSES,
        "certify Picker twice",
        ask=processes(
            {"op": "certify", "target": "role", "name": "Picker"},
            {"op": "rename_role", "name": "Picker", "text": "Order picker"},
        ),
    )

    assert (moved.count, appended.count, inserted.count) == (2, 1, 4)
    assert rejected.count == 1
    assert [op.count for op in plan.operations] == [1, 1] and plan.count == 1


def test_a_step_appended_since_the_preview_makes_it_stale(
    ids: dict[str, Any],
) -> None:
    plan = _plan(
        PROCESSES,
        {"op": "add_step", "process": "Picking", "position": 2, "text": "Weigh it."},
    )
    dal.add_step(_picking(), "Seal the box.", by="olle")

    with pytest.raises(apply.Stale, match="the steps of Picking changed"):
        apply.apply(PROCESSES, "a command", plan, by=BY)
    assert [text for _, text, _ in _steps()][-1] == "Seal the box."
    assert "Weigh it." not in [text for _, text, _ in _steps()]


# endregion
