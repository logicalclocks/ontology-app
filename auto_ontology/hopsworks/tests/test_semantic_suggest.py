# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The step that suggests questions of a database's semantic project.

The semantic project and the model are fakes; what is kept is stored in the
session's store, under a database name of each test's own.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

import pandas as pd
import pytest
from langchain_core.messages import BaseMessage

from auto_ontology.dal import custom_analyses as ca
from auto_ontology.dal import schema as s
from auto_ontology.hopsworks import semantic_suggest
from auto_ontology.hopsworks.semantic_bridge import Suggestion
from auto_ontology.hopsworks.semantic_project import Project
from auto_ontology.hopsworks.semantic_suggest import (
    FROM_HISTORY,
    FROM_MODEL,
    MAX_SUGGESTIONS,
    MAX_TRIED,
    PROMPT_LIMIT,
    Outcome,
    SuggestedQuestion,
    SuggestedQuestions,
    Suggester,
    history_records,
    prompt,
    stored_suggestion,
    structured_query,
)
from auto_ontology.hopsworks.tests.semantic_fakes import (
    FakeSemanticLayerError,
    FakeSemanticProject,
)

MODEL = "test/model-1"
SHOP = """\
knowledge:
  datasets:
    - name: orders
      label: Orders
      source: ref('orders')
      relationships:
        - {name: customer, target: customers, key: [{name: id, expr: customer_id}]}
      calculations:
        - {name: total_revenue, description: What was charged., expr: SUM(amount)}
        - {name: order_count, label: Orders placed, expr: COUNT(*)}
    - name: customers
      source: ref('customers')
"""
GROUPS = {
    "orders": {
        "id": 1,
        "columns": {"customer_id": "bigint", "ordered_on": "date", "amount": "double"},
    },
    "customers": {"id": 2, "columns": {"id": "bigint", "country": "varchar"}},
}


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(
        semantic_suggest,
        "table_profiles",
        lambda database_name: [
            "sales.customer: People who buy.\n  - country (text) e.g. 'SE', 'DE'"
        ],
    )
    return f"retail_{uuid.uuid4().hex[:8]}"


def shop(*history: dict[str, Any], extra: str = "") -> FakeSemanticProject:
    """A project that serves :data:`SHOP`, whose metrics named in
    ``empty`` a query finds no rows of."""
    fake = FakeSemanticProject("shop", groups=GROUPS)
    fake.serve({"models/shop.yml": SHOP + extra})
    fake.history = list(history)
    fake.calls.clear()
    return fake


def empty(fake: FakeSemanticProject, *metrics: str) -> None:
    rows = fake.rows
    fake.rows = lambda sql: [] if any(f"({m})" in sql for m in metrics) else rows(sql)


def ran(fake: FakeSemanticProject) -> list[str]:
    """The statements run, each checked to be the process's login's and of
    ten rows at most."""
    found = []
    for call, token, *rest in fake.gateway_calls():
        assert token is None
        if call == "execute":
            assert int(rest[0].rpartition(" LIMIT ")[2]) <= 10
            found.append(rest[0])
    return found


class FakeModel:
    def __init__(self, *questions: SuggestedQuestion) -> None:
        self.questions = list(questions)
        self.asked: list[list[BaseMessage]] = []

    def __call__(
        self, messages: list[BaseMessage], schema: type[SuggestedQuestions]
    ) -> SuggestedQuestions | None:
        self.asked.append(messages)
        return schema(questions=self.questions)


def question(
    name: str,
    metrics: Sequence[str] = ("total_revenue",),
    group_by: Sequence[str] = ("customer.country",),
    **parts: Any,
) -> SuggestedQuestion:
    values = {
        "name": name,
        "question": f"Question {name}?",
        "table": "orders",
        "metrics": list(metrics),
        "group_by": list(group_by),
        "where": [],
        "order_by": [],
        "limit": None,
        "why": f"Because {name}.",
        **parts,
    }
    return SuggestedQuestion(**values)


def suggest(
    fake: FakeSemanticProject,
    database: str,
    model: FakeModel,
    *,
    generate: bool = True,
) -> Outcome:
    suggester = Suggester(generate=generate, ask=model, model=lambda: MODEL)
    return suggester.run(Project(fake), database)


def stored(database: str) -> dict[str, dict[str, Any]]:
    """The stored questions of ``database``, by name."""
    return {r["structured_query"]["name"]: r for r in ca.list_suggestions(database)}


def decide(database: str, name: str, state: str) -> None:
    ca.set_suggestion_state(stored(database)[name]["id"], state)


def asked_row(user: str, metric: str, group_by: str | None = None) -> dict[str, Any]:
    path = "customer.country AS customer_country, " if group_by else ""
    grouped = " GROUP BY 1" if group_by else ""
    sql = f"SELECT {path}AGG({metric}) AS {metric} FROM orders{grouped}"
    return {"user": user, "status": "SUCCEEDED", "rows": 3, "request": {"sql": sql}}


def dropped(outcome: Outcome) -> list[str]:
    return [line for line in outcome.report if "dropped" in line]


def test_a_question_that_answers_is_stored_with_its_statement_and_provenance(
    database: str,
) -> None:
    fake = shop()
    model = FakeModel(question("by_country", metrics=["orders.total_revenue"], limit=5))

    outcome = suggest(fake, database, model)

    # A suggested question is no saved query until a person certifies it.
    assert outcome.published == []
    [row] = ca.list_suggestions(database)
    assert row["name"] == "Question by_country?"
    assert row["description"] == "Because by_country."
    assert (row["origin"], row["state"]) == ("suggested", "suggested")
    sql = (
        "SELECT customer.country AS country, AGG(total_revenue) AS "
        "total_revenue FROM orders GROUP BY 1 LIMIT 5"
    )
    assert row["structured_query"] == {
        "database": database,
        "name": "by_country",
        "question": "Question by_country?",
        "table": "orders",
        "metrics": ["total_revenue"],
        "group_by": ["customer.country"],
        "where": [],
        "order_by": [],
        "limit": 5,
        "sql": sql,
        "why": "Because by_country.",
        "source": FROM_MODEL,
        "model": MODEL,
    }
    assert ran(fake) == [sql]
    assert "suggested question 'Question by_country?' stored as by_country" in (
        outcome.report
    )


def test_what_the_build_cannot_answer_is_dropped_with_its_reason(
    database: str,
) -> None:
    fake = shop()
    empty(fake, "order_count")
    fake.failing_metrics["orders.refused"] = "Trino said no"
    fake.serve(
        {
            "models/more.yml": (
                "knowledge:\n  datasets:\n    - name: orders\n"
                "      calculations: [{name: refused, expr: MAX(amount)}]\n"
            )
        }
    )
    model = FakeModel(
        question("no_such", metrics=["margin"]),
        question("no_table", table="lines"),
        question("bad_grouping", group_by=["customer.city"]),
        question("bad_grain", group_by=["ordered_on:hour"]),
        question("bad_order", order_by=["-order_count"]),
        question("empty", metrics=["order_count"]),
        question("monthly", group_by=["ordered_on:month"]),
        question("refused", metrics=["refused"]),
        question("nothing", metrics=[]),
    )

    outcome = suggest(fake, database, model)

    assert set(stored(database)) == {"monthly"}
    assert dropped(outcome) == [
        "candidate 'nothing' dropped: it names no question, table or metric",
        "candidate 'Question no_such?' dropped: orders has no metric margin",
        "candidate 'Question no_table?' dropped: the semantic project has no table "
        "lines",
        "candidate 'Question bad_grouping?' dropped: customer.city is not a "
        "group-by of orders",
        "candidate 'Question bad_grain?' dropped: ordered_on:hour is not a "
        "group-by of orders",
        "candidate 'Question bad_order?' dropped: it orders by order_count, which "
        "it does not select",
        "candidate 'Question empty?' dropped: it returns no rows",
        "candidate 'Question refused?' dropped: it did not run: Trino said no",
    ]
    # What the build does not have never reaches the query engine.
    assert len(ran(fake)) == 3


def test_the_most_asked_questions_come_first_and_need_no_model(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(semantic_suggest, "MAX_SUGGESTIONS", 1)
    fake = shop(
        asked_row("ann", "order_count"),
        asked_row("ann", "total_revenue", "country"),
        asked_row("bob", "total_revenue", "country"),
        {**asked_row("bob", "order_count"), "rows": None},
    )
    model = FakeModel(question("never_asked"))

    suggest(fake, database, model)

    [row] = ca.list_suggestions(database)
    query = row["structured_query"]
    assert (query["table"], query["metrics"]) == ("orders", ["total_revenue"])
    assert query["why"] == "Asked 2 times by 2 members."
    assert (query["source"], query["model"]) == (FROM_HISTORY, None)
    assert model.asked == []


def test_the_model_is_asked_only_for_the_room_left(
    database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(semantic_suggest, "MAX_SUGGESTIONS", 3)
    model = FakeModel(*(question(f"q{n}", limit=n + 1) for n in range(10)))

    suggest(shop(), database, model)

    assert len(stored(database)) == 3
    assert "Suggest up to 3 questions." in model.asked[0][1].content
    again = suggest(shop(), database, FakeModel(question("more", limit=99)))
    assert (
        "no new suggestions: 3 are waiting for a person to certify or reject them"
        in again.report
    )
    assert len(stored(database)) == 3


def test_the_model_reply_is_cut_to_what_was_asked_for(database: str) -> None:
    fake = shop()
    empty(fake, "total_revenue")
    suggest(
        fake,
        database,
        FakeModel(*(question(f"q{n}", limit=n + 1) for n in range(40))),
    )
    assert stored(database) == {}
    assert len(ran(fake)) == MAX_SUGGESTIONS


def test_no_more_candidates_are_run_than_the_bound(database: str) -> None:
    names = [f"m{n}" for n in range(30)]
    more = "knowledge:\n  datasets:\n    - name: orders\n      calculations:\n"
    more += "".join(f"        - {{name: {n}, expr: SUM(amount)}}\n" for n in names)
    fake = shop(*(asked_row("ann", name) for name in names))
    fake.serve({"models/more.yml": more})
    fake.rows = lambda sql: []
    model = FakeModel(question("late", metrics=["m0"], group_by=[]))

    suggest(fake, database, model)

    assert stored(database) == {}
    assert len(ran(fake)) == MAX_TRIED
    assert model.asked == []


def test_a_question_stored_already_is_not_stored_again(database: str) -> None:
    outcome = suggest(
        shop(), database, FakeModel(question("first"), question("first_again"))
    )
    suggest(shop(), database, FakeModel(question("first_reworded")))

    assert dropped(outcome) == [
        "candidate 'Question first_again?' dropped: the same query is stored, suggested"
    ]
    assert set(stored(database)) == {"first"}


def test_a_rejected_question_is_never_suggested_again(database: str) -> None:
    suggest(shop(), database, FakeModel(question("disliked")))
    decide(database, "disliked", s.ANALYSIS_STATE_REJECTED)

    model = FakeModel(question("disliked_again"))
    outcome = suggest(shop(), database, model)

    assert dropped(outcome) == [
        "candidate 'Question disliked_again?' dropped: a person rejected the same query"
    ]
    assert [r["state"] for r in ca.list_suggestions(database)] == ["rejected"]
    assert "- Question disliked?" in model.asked[0][1].content


def test_the_historys_copy_of_a_stored_question_is_not_stored_again(
    database: str,
) -> None:
    model = FakeModel(
        question("top", order_by=["-total_revenue"], limit=5),
        question("disliked", metrics=["order_count"], limit=3),
    )
    suggest(shop(), database, model)
    decide(database, "disliked", s.ANALYSIS_STATE_REJECTED)
    # What the checks of the two left in the history, as asked() reads it.
    fake = shop(
        asked_row("ann", "total_revenue", "country"),
        asked_row("ann", "order_count", "country"),
    )

    outcome = suggest(fake, database, FakeModel())

    assert sorted(dropped(outcome)) == [
        "candidate 'Order count by country' dropped: a person rejected the same query",
        "candidate 'Total revenue by country' dropped: the same query is stored, "
        "suggested",
    ]
    assert set(stored(database)) == {"top", "disliked"}


def test_only_certified_questions_that_answer_are_carried(database: str) -> None:
    suggest(
        shop(),
        database,
        FakeModel(
            question("kept"),
            question("stale", metrics=["order_count"]),
            question("waiting", group_by=[]),
        ),
    )
    for name in ("kept", "stale"):
        decide(database, name, s.ANALYSIS_STATE_CERTIFIED)
    fake = shop()
    empty(fake, "order_count")
    model = FakeModel(question("new"))

    outcome = suggest(fake, database, model, generate=False)

    [kept] = outcome.published
    assert (kept.name, kept.table, kept.certified) == ("kept", "orders", True)
    assert outcome.report == [
        "saved query stale left out this time: it returns no rows"
    ]
    assert model.asked == []
    # A question that waits for a person is not run, nor carried.
    assert len(ran(fake)) == 2
    published = Suggester(ask=model).published(database)
    assert [q.name for q in published] == ["kept", "stale"]


def test_a_certified_question_whose_run_fails_otherwise_stays_unchecked(
    database: str,
) -> None:
    suggest(shop(), database, FakeModel(question("kept")))
    decide(database, "kept", s.ANALYSIS_STATE_CERTIFIED)
    fake = shop()
    fake.unanswered = FakeSemanticLayerError(504, "the query ran longer than 300 s")

    outcome = suggest(fake, database, FakeModel(), generate=False)

    assert outcome.published == []
    assert [q.name for q in outcome.unchecked] == ["kept"]
    assert [q.name for q in outcome.carried()] == ["kept"]
    assert outcome.report == [
        "saved query kept stays unchecked: its run failed: the query ran longer "
        "than 300 s"
    ]


def test_without_a_catalog_every_certified_question_stays_unchecked(
    database: str,
) -> None:
    suggest(shop(), database, FakeModel(question("kept")))
    decide(database, "kept", s.ANALYSIS_STATE_CERTIFIED)
    fake = shop()

    def refused(**_: Any) -> Any:
        raise FakeSemanticLayerError(503, "the gateway is restarting")

    fake.catalog = refused  # type: ignore[method-assign]

    outcome = suggest(fake, database, FakeModel())

    assert outcome.published == []
    assert [q.name for q in outcome.carried()] == ["kept"]


def test_a_question_takes_no_name_of_the_projects_tables(database: str) -> None:
    suggest(shop(), database, FakeModel(question("orders")))
    assert set(stored(database)) == {"orders_2"}


def test_without_a_catalog_nothing_is_checked(database: str) -> None:
    fake = shop()

    def refused(**_: Any) -> Any:
        raise FakeSemanticLayerError(409, "no valid build")

    fake.catalog = refused  # type: ignore[method-assign]
    model = FakeModel(question("new"))
    outcome = suggest(fake, database, model)
    assert outcome.published == [] and model.asked == []
    assert outcome.report == [
        "cannot read the served build's catalog: no valid build; the saved queries "
        "stay as they are"
    ]


def test_the_prompt_names_what_the_build_has_and_fits_its_bound() -> None:
    catalog = Project(shop()).catalog()
    offered = [Suggestion("old", "Revenue per month?", ("total_revenue",))]

    [system, user] = prompt(
        "retail",
        catalog,
        ["t" * 20_000] * 3,
        offered,
        5,
        {"orders": "ordered_on"},
    )

    assert "table is one listed table" in str(system.content)
    assert "{{" not in str(system.content)
    text = str(user.content)
    assert (
        "- orders\n"
        "  reported by: ordered_on\n"
        "  metric total_revenue: What was charged.\n"
        "  metric order_count: Orders placed\n"
        "  group-bys: customer_id, ordered_on:<day|week|month|quarter|year>, amount, "
        "customer.id, customer.country"
    ) in text
    # A table without a metric answers no metric query.
    assert "- customers" not in text
    assert "- Revenue per month?" in text
    assert text.endswith("Suggest up to 5 questions.")
    assert len(text) <= PROMPT_LIMIT
    assert text.count("t" * 20_000) == 1


def test_a_stored_question_says_where_it_came_from_and_reads_back() -> None:
    suggestion = Suggestion(
        "q", "Q?", ("m",), where=("a = 1",), certified=True, table="orders"
    )

    query = structured_query(suggestion, "retail", FROM_HISTORY, MODEL, "SELECT 1")

    assert "certified" not in query
    assert (query["database"], query["source"], query["model"], query["sql"]) == (
        "retail",
        FROM_HISTORY,
        None,
        "SELECT 1",
    )
    row = {"name": "Q?", "state": "certified", "structured_query": query}
    assert stored_suggestion(row) == suggestion


def test_history_rows_lose_pandas_missing_values() -> None:
    frame = pd.DataFrame({"rows": [1, None], "user": ["a", None]})
    frame["rows"] = frame["rows"].astype("Int64")

    assert history_records(frame) == [
        {"rows": 1, "user": "a"},
        {"rows": None, "user": None},
    ]


def test_a_table_profile_withholds_the_values_of_personal_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from auto_ontology.dal import pii
    from auto_ontology.dal.tests.builders import Ontology

    ontology = Ontology()
    name = f"profiled_{uuid.uuid4().hex[:8]}"
    schema = ontology.schema(ontology.database(name), "sales")
    table = ontology.table(
        schema, "customer", description="People who buy.", pk=["customer_id"]
    )
    ontology.column(
        table,
        "country",
        data_type="text",
        ordinal_position=1,
        sample_values=json.dumps(["SE", "DE", "FR", "NO"]),
    )
    email = ontology.column(
        table,
        "email",
        data_type="text",
        ordinal_position=2,
        sample_values=json.dumps(["a@b.se"]),
    )
    monkeypatch.setattr(pii, "pii_tagged_column_ids", lambda ids: {email})

    [profile] = semantic_suggest.table_profiles(name)

    assert profile == (
        "sales.customer: People who buy. Key: customer_id.\n"
        "  - country (text) e.g. 'SE', 'DE', 'FR'\n"
        "  - email (text)"
    )
