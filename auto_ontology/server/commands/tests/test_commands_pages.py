# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Commands of the Terms and Analysis pages: a fake model's answers resolved
against the wwi order desk's handbook and its suggested questions, then
applied."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import pytest

from auto_ontology.dal import commands as dal
from auto_ontology.dal import custom_analyses as analyses
from auto_ontology.dal.tests.builders import Ontology, built
from auto_ontology.retrieval.semantic_chat import graph_queries
from auto_ontology.server.commands import apply, interpret
from auto_ontology.server.commands.operations import (
    ANALYSIS,
    TERMS,
    AnalysisAnswer,
    AnalysisOperation,
    TermsAnswer,
    TermsOperation,
)
from auto_ontology.server.commands.tests import desk
from auto_ontology.server.commands.tests.test_commands_interpret import Model
from auto_ontology.store import cypher
from auto_ontology.vectors import render

BY = "anna"
LATE = {
    "name": "late_orders_by_month",
    "question": "How many orders were late each month?",
    "database": "wwi",
    "table": "orders",
    "metrics": ["late_orders"],
    "group_by": ["ordered_on:month"],
    "where": ["status = 'late'"],
    "order_by": ["ordered_on:month"],
    "limit": 12,
}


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


@pytest.fixture
def shipment(ontology: Ontology, ids: dict[str, Any]) -> str:
    """A Term from data beside the handbook's."""
    schema = ontology.schema(ontology.database(f"wwi-data-{ontology.prefix}"))
    return ontology.term("Shipment", represents=[ontology.table(schema, "shipments")])


@pytest.fixture
def questions(ontology: Ontology) -> dict[str, str]:
    """Three suggested questions by name: two nobody decided, one rejected."""
    late = analyses.insert_suggestion(
        "Late orders by month", "Orders shipped after their promised date.", LATE
    )
    stock = analyses.insert_suggestion(
        "Stock on hand", None, {"database": "wwi", "metrics": ["stock"], "limit": None}
    )
    picks = analyses.insert_suggestion(
        "Picks per picker", None, {"database": "wwi", "metrics": ["picks"]}
    )
    analyses.set_suggestion_states([picks["id"]], "rejected")
    return {row["name"]: row["id"] for row in (late, stock, picks)}


@pytest.fixture
def decided(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The suggested questions each apply decided, in place of their vectors
    and of the compile job."""
    seen: list[list[str]] = []
    monkeypatch.setattr(apply, "_suggestions_decided", seen.append)
    return seen


def terms_page(
    *operations: dict[str, Any],
    not_understood: str | None = None,
    question: dict[str, Any] | None = None,
    explain: dict[str, Any] | None = None,
) -> Model:
    return Model(
        TermsAnswer(
            operations=[TermsOperation(**op) for op in operations],
            question=question,
            explain=explain,
            not_understood=not_understood,
        )
    )


def analysis_page(
    *operations: dict[str, Any],
    not_understood: str | None = None,
    question: dict[str, Any] | None = None,
    explain: dict[str, Any] | None = None,
) -> Model:
    return Model(
        AnalysisAnswer(
            operations=[AnalysisOperation(**op) for op in operations],
            question=question,
            explain=explain,
            not_understood=not_understood,
        )
    )


def _queries() -> graph_queries.GraphQueries:
    return graph_queries.GraphQueries(hidden=set, search=lambda _text, _labels: [])


def _flags(term: str) -> dict[str, Any]:
    (found,) = cypher.read(
        "MATCH (t:Term {id: $id}) RETURN t.state AS state,\n"
        "  t.name_certified AS name, t.description_certified AS description",
        id=term,
    )
    return found


def _states() -> dict[str, str]:
    return {row["name"]: row["state"] for row in analyses.list_suggestions()}


# region Terms


def test_the_terms_page_shows_each_term_with_its_list_and_review(
    ids: dict[str, Any], shipment: str
) -> None:
    model = terms_page({"op": "certify", "name": "restorder"})

    (planned,) = interpret.interpret(TERMS, "certify restorder", ask=model).operations

    assert planned.summary == "Certify the Term Backorder"
    assert [target.id for target in planned.targets] == [ids["Backorder"]]
    system, human = model.asked[0]
    assert "on the Terms page" in system.content
    assert "explain with the item's name" in system.content
    assert "- Backorder (glossary, waiting for review)" in human.content
    assert "- Shipment (data, not certified)" in human.content


def test_a_term_is_certified_and_rejected_on_the_terms_page(
    ids: dict[str, Any], shipment: str
) -> None:
    def ask(operation: dict[str, Any]) -> interpret.Plan:
        return interpret.interpret(TERMS, "a command", ask=terms_page(operation))

    outcome = apply.apply(
        TERMS,
        "a command",
        interpret.interpret(
            TERMS,
            "a command",
            ask=terms_page(
                {"op": "certify", "name": "Backorder"},
                {"op": "certify", "name": "Shipment"},
                {"op": "reject", "name": "Order"},
            ),
        ).operations,
        by=BY,
    )

    assert outcome.done == [
        "Certify the Term Backorder",
        "Certify the Term Shipment",
        "Reject the Term Order",
    ]
    assert outcome.skipped == []
    assert _flags(ids["Backorder"]) == {
        "state": "certified",
        "name": True,
        "description": True,
    }
    assert (_flags(shipment)["name"], _flags(shipment)["description"]) == (True, True)
    assert _flags(ids["Order"])["state"] == "rejected"
    assert ask({"op": "certify", "name": "Backorder"}).answer == (
        "Backorder is certified already. Nothing was changed."
    )
    assert ask({"op": "reject", "name": "Shipment"}).answer == (
        "Shipment stands for a table, and compile makes it again: it cannot be "
        "rejected. Nothing was changed."
    )
    assert "I found no Term 'Tote'." in ask({"op": "certify", "name": "Tote"}).answer


def test_every_term_of_a_list_is_decided_at_once(
    ids: dict[str, Any], shipment: str
) -> None:
    def every(op: str, view: str | None = None) -> interpret.Plan:
        return interpret.interpret(
            TERMS, "a command", ask=terms_page({"op": op, "view": view})
        )

    documented = {
        ids[name] for name in ("Backorder", "Order line", "Pick wave", "Order")
    }
    (all_listed,) = every("certify_all").operations
    (from_data,) = every("certify_all", "data").operations
    (of_glossary,) = every("certify_all", "glossary").operations
    (rejected,) = every("reject_all").operations

    assert {t.id for t in all_listed.targets} == documented | {shipment}
    assert from_data.summary == "Certify 1 Terms from data not certified yet"
    assert [t.id for t in from_data.targets] == [shipment]
    assert {t.id for t in of_glossary.targets} == documented
    # A Term from data stands for a table: reject_all leaves it out.
    assert rejected.summary == (
        "Reject 4 Terms that a document made and nobody decided"
    )
    assert {t.id for t in rejected.targets} == documented
    assert every("reject_all", "data").answer == (
        "There are no Terms from data that a document made and nobody decided "
        "to reject. Nothing was changed."
    )

    outcome = apply.apply(TERMS, "certify all from data", [from_data], by=BY)

    assert outcome.done == [from_data.summary]
    assert (_flags(shipment)["name"], _flags(shipment)["description"]) == (True, True)
    assert _flags(ids["Backorder"])["state"] == "extracted"
    assert "to certify" in every("certify_all", "data").answer


def test_the_terms_page_adds_renames_defines_and_removes_a_term(
    ids: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    refreshed: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        "auto_ontology.server.terms.service.refresh_term_vectors",
        lambda term, *, refresh_dependent_attrs: refreshed.append(
            (term, refresh_dependent_attrs)
        ),
    )
    plan = interpret.interpret(
        TERMS,
        "a command",
        ask=terms_page(
            {"op": "add_term", "name": "Tote", "text": "A crate for picked goods."},
            {"op": "rename_term", "name": "Pick wave", "text": "Wave"},
            {"op": "define_term", "name": "Order", "text": "What a customer buys."},
            {"op": "remove_term", "name": "Order line"},
        ),
    )

    outcome = apply.apply(TERMS, "a command", plan.operations, by=BY)

    assert outcome.done == [
        "Add the Term Tote: 'A crate for picked goods.'",
        "Rename the Term Pick wave to Wave",
        "Define Order as 'What a customer buys.'",
        "Remove the Term Order line",
    ]
    held = {term["name"]: term for term in dal.terms()}
    assert held["Tote"]["description"] == "A crate for picked goods."
    assert held["Wave"]["id"] == ids["Pick wave"]
    assert held["Order"]["description"] == "What a customer buys."
    assert "Order line" not in held
    # Each write has the Term's vector follow it, a rename its attributes' too.
    assert refreshed == [
        (held["Tote"]["id"], False),
        (ids["Pick wave"], True),
        (ids["Order"], False),
        (ids["Order line"], False),
    ]


def test_explain_says_what_the_ontology_holds_of_a_term(
    ids: dict[str, Any], shipment: str
) -> None:
    def explained(command: str, name: str) -> interpret.Plan:
        return interpret.interpret(
            TERMS,
            command,
            ask=terms_page(explain={"name": name}),
            answering=_queries().answer,
        )

    backorder = explained("explain restorder to me", "restorder")
    from_data = explained("what is a shipment?", "shipment")

    assert backorder.operations == []
    assert backorder.answer.startswith(
        "Backorder is a Term of the glossary, waiting for review. Definition: "
        "An order line that waits for stock. Also called: restorder."
    )
    assert "Order line" in backorder.answer.split("Also called: restorder.")[1]
    assert from_data.answer.startswith(
        "Shipment is a Term from data, which stands for a table, not certified."
    )
    assert explained("explain tote", "Tote").answer == "I found no Term 'Tote'."


def test_what_an_explanation_relates_is_cut_and_a_slow_read_says_so(
    ids: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def many(asked: graph_queries.Asked) -> graph_queries.Answer:
        return graph_queries.Answer(
            asked=asked,
            text="The Term Backorder is related to 3 items, 1 step away:",
            rows=[{"statement": f"Backorder IS_A Line {n}"} for n in (1, 2, 3)],
        )

    def slow(asked: graph_queries.Asked) -> graph_queries.Answer:
        raise graph_queries.TimedOut

    monkeypatch.setattr(interpret, "RELATED", 2)
    model = terms_page(explain={"name": "Backorder"})

    cut = interpret.interpret(TERMS, "explain Backorder", ask=model, answering=many)
    late = interpret.interpret(TERMS, "explain Backorder", ask=model, answering=slow)

    assert cut.answer.endswith(
        "The Term Backorder is related to 3 items, 1 step away: Backorder IS_A "
        "Line 1; Backorder IS_A Line 2; and 1 more, which the chat lists."
    )
    assert late.answer.endswith(
        "What it is related to took too long to read; ask again."
    )


def test_an_explanation_wins_over_a_question_only_when_the_command_asks_for_one(
    ids: dict[str, Any],
) -> None:
    # A model fills both for either command.
    model = terms_page(
        question={"query": "count", "type": "Term"}, explain={"name": "Backorder"}
    )

    explained = interpret.interpret(
        TERMS, "what does Backorder mean", ask=model, answering=_queries().answer
    )
    counted = interpret.interpret(
        TERMS, "how many terms are there", ask=model, answering=_queries().answer
    )

    assert explained.answer.startswith("Backorder is a Term of the glossary")
    assert not counted.answer.startswith("Backorder is")
    assert "4" in counted.answer


# endregion
# region Analysis


def test_a_suggested_question_is_decided_by_name(
    questions: dict[str, str], decided: list[list[str]]
) -> None:
    def ask(operation: dict[str, Any]) -> interpret.Plan:
        return interpret.interpret(ANALYSIS, "a command", ask=analysis_page(operation))

    model = analysis_page(
        # Part of a name finds the question when no name is the whole of it.
        {"op": "certify", "name": "late orders"},
        {"op": "certify", "name": "picks per picker"},
        {"op": "reject", "name": "Stock on hand"},
    )
    plan = interpret.interpret(ANALYSIS, "a command", ask=model)

    outcome = apply.apply(ANALYSIS, "a command", plan.operations, by=BY)

    assert outcome.done == [
        "Certify the question Late orders by month",
        "Certify the question Picks per picker",
        "Reject the question Stock on hand",
    ]
    assert outcome.skipped == []
    assert _states() == {
        "Late orders by month": "certified",
        "Picks per picker": "certified",
        "Stock on hand": "rejected",
    }
    assert decided == [
        [questions["Late orders by month"]],
        [questions["Picks per picker"]],
        [questions["Stock on hand"]],
    ]
    (_, human) = model.asked[0]
    assert "- Late orders by month (suggested)" in human.content
    assert "- Picks per picker (rejected)" in human.content
    assert ask({"op": "reject", "name": "stock"}).answer == (
        "Stock on hand is rejected already. Nothing was changed."
    )
    assert "I found no suggested question 'Returns'." in (
        ask({"op": "certify", "name": "Returns"}).answer
    )
    assert "A suggested question is missing from the command." in (
        ask({"op": "certify"}).answer
    )


def test_every_undecided_suggested_question_is_decided_at_once(
    questions: dict[str, str], decided: list[list[str]]
) -> None:
    model = analysis_page({"op": "reject_all"})
    (planned,) = interpret.interpret(ANALYSIS, "reject all", ask=model).operations

    outcome = apply.apply(ANALYSIS, "reject all", [planned], by=BY)

    undecided = [questions["Late orders by month"], questions["Stock on hand"]]
    assert planned.summary == "Reject 2 suggested questions that nobody decided"
    assert sorted(target.id for target in planned.targets) == sorted(undecided)
    assert outcome.done == [planned.summary]
    assert set(_states().values()) == {"rejected"}
    assert [sorted(ids) for ids in decided] == [sorted(undecided)]
    assert interpret.interpret(ANALYSIS, "reject all", ask=model).answer == (
        "There are no suggested questions that nobody decided to reject. "
        "Nothing was changed."
    )


def test_a_decision_refreshes_the_vectors_and_starts_the_publication(
    questions: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    effects: list[Any] = []

    def failing() -> str:
        effects.append("publish")
        raise RuntimeError("no job service")

    monkeypatch.setattr("auto_ontology.vectors.bound.refresh", effects.append)
    monkeypatch.setattr(
        "auto_ontology.server.custom_analyses.router.republish", failing
    )
    plan = interpret.interpret(
        ANALYSIS, "certify stock", ask=analysis_page({"op": "certify", "name": "stock"})
    )

    outcome = apply.apply(ANALYSIS, "certify stock", plan.operations, by=BY)

    # An effect that fails is logged: the decision stands without it.
    assert outcome.done == ["Certify the question Stock on hand"]
    assert effects == [
        {render.CUSTOM_ANALYSIS: [questions["Stock on hand"]]},
        "publish",
    ]
    assert _states()["Stock on hand"] == "certified"


def test_a_question_changed_since_the_preview_is_not_decided(
    questions: dict[str, str], decided: list[list[str]]
) -> None:
    plan = interpret.interpret(
        ANALYSIS, "certify stock", ask=analysis_page({"op": "certify", "name": "stock"})
    )
    analyses.set_suggestion_states([questions["Stock on hand"]], "rejected")

    with pytest.raises(apply.Stale, match="Stock on hand changed since the preview"):
        apply.apply(ANALYSIS, "certify stock", plan.operations, by=BY)

    assert _states()["Stock on hand"] == "rejected"
    assert decided == []


def test_the_analysis_page_says_how_many_questions_there_are_and_which(
    questions: dict[str, str],
) -> None:
    def asked(command: str, **question: Any) -> str:
        return interpret.interpret(
            ANALYSIS, command, ask=analysis_page(question=question)
        ).answer

    assert asked("how many questions are there", query="count") == (
        "There are 2 suggested questions listed."
    )
    # A model fills the state for a command that names none: it is left out.
    assert asked("which are there", query="list", state="certified") == (
        'There are 2 suggested questions listed: "Late orders by month", '
        '"Stock on hand".'
    )
    assert asked("which were rejected?", query="list", state="rejected") == (
        'There is 1 suggested question rejected: "Picks per picker".'
    )
    assert asked("how many are waiting", query="count", state="suggested") == (
        "There are 2 suggested questions waiting for a decision."
    )
    assert asked("which are certified", query="list", state="certified") == (
        "There are 0 suggested questions certified."
    )


def test_explain_says_what_a_suggested_question_asks_and_reads(
    questions: dict[str, str],
) -> None:
    def explained(name: str) -> str:
        return interpret.interpret(
            ANALYSIS, f"explain {name}", ask=analysis_page(explain={"name": name})
        ).answer

    assert explained("late orders") == (
        "Late orders by month is a question the ontology suggested, waiting for "
        "a decision. Orders shipped after their promised date. It asks: How many "
        "orders were late each month? Its query reads the metrics late_orders of "
        "the table orders of the database wwi, by ordered_on:month, where "
        "status = 'late', ordered by ordered_on:month, at most 12 rows. "
        "Certified, it becomes the saved query late_orders_by_month of the "
        "semantic project and an example the chat retrieves; rejected, it is "
        "never suggested again."
    )
    assert explained("Picks per picker") == (
        "Picks per picker is a question the ontology suggested, rejected. Its "
        "query reads the metrics picks of the database wwi."
    )
    assert explained("returns") == "I found no suggested question 'returns'."


def test_an_operation_of_another_page_is_refused(
    ids: dict[str, Any], questions: dict[str, str]
) -> None:
    (planned,) = interpret.interpret(
        TERMS, "certify", ask=terms_page({"op": "certify", "name": "Backorder"})
    ).operations
    (question,) = interpret.interpret(
        ANALYSIS, "certify", ask=analysis_page({"op": "certify", "name": "stock"})
    ).operations
    (defined,) = interpret.interpret(
        TERMS,
        "define",
        ask=terms_page({"op": "define_term", "name": "Order", "text": "An order."}),
    ).operations

    # A Term is no suggested question, and the Analysis page edits no Term.
    with pytest.raises(apply.Refused):
        apply.apply(ANALYSIS, "certify", [planned], by=BY)
    with pytest.raises(apply.Refused):
        apply.apply(TERMS, "certify", [question], by=BY)
    with pytest.raises(apply.Refused):
        apply.apply(ANALYSIS, "define", [defined], by=BY)


# endregion
