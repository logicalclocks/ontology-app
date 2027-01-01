# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat as a semantic query (plan D42) against a fake gateway serving the
project the generator published for wwi: the five example questions, a
listing, "no group-by for this", the repair loop, what an answer carries,
and that every call of the semantic layer runs as the member who asked. The
model is scripted: what is under test is what it is shown, how its reply is
checked, and what the gateway is sent."""

from __future__ import annotations

import json
from typing import Any

import pytest

from auto_ontology.hopsworks.semantic_project import Project, QueryRequest, TimeRange
from auto_ontology.hopsworks.tests.semantic_fakes import compiled
from auto_ontology.retrieval.semantic_chat.chat import (
    MAX_ROWS,
    REPAIRS,
    _default_held,
)
from auto_ontology.retrieval.semantic_chat.plan import SemanticPlan
from auto_ontology.retrieval.semantic_chat.tests.support import (
    MEMBER,
    TOKEN,
    FakeAsk,
    chat,
    compiled_and_run,
    events,
    executed,
    meaning,
    reply,
    result,
    wwi_system,
)

ORDERS = "sales_orders.order_count"
REVENUE_METRIC = "sales_order_lines.revenue"
CUSTOMERS = "sales_customers.customer_count"
DELIVERED = "sales_orders.status = 'Delivered'"
#: The five wwi questions, what the model replies to each, the request and
#: the MetricFlow SQL it is, and what the plan must have been shown.
FIVE: dict[str, tuple[dict[str, Any], QueryRequest, str, list[str]]] = {
    "How many orders were placed in March 2025?": (
        dict(
            metrics=[ORDERS],
            time_start="2025-03-01",
            time_end="2025-03-31",
            period="March 2025",
        ),
        QueryRequest(
            table="sales_orders",
            metrics=("order_count",),
            time_range=TimeRange("order_date", "2025-03-01", "2025-03-31"),
        ),
        "SELECT AGG(order_count) AS order_count FROM sales_orders "
        "WHERE order_date >= DATE '2025-03-01' "
        "AND order_date <= DATE '2025-03-31'",
        [ORDERS, "sales_orders (reported by: order_date): "],
    ),
    "What is the total revenue of delivered orders?": (
        dict(metrics=[REVENUE_METRIC], where=[DELIVERED]),
        QueryRequest(
            table="sales_order_lines", metrics=("revenue",), where=(DELIVERED,)
        ),
        "SELECT AGG(revenue) AS revenue FROM sales_order_lines "
        "WHERE (sales_orders.status = 'Delivered')",
        [REVENUE_METRIC, "sales_orders.status"],
    ),
    "Which state has the most customers?": (
        dict(
            metrics=[CUSTOMERS],
            group_by=["city.state_province.name"],
            order_by=[f"-{CUSTOMERS}"],
            limit=1,
        ),
        QueryRequest(
            table="sales_customers",
            metrics=("customer_count",),
            group_by=("city.state_province.name",),
            order_by=("-customer_count",),
            limit=1,
        ),
        "SELECT city.state_province.name AS state_province_name, "
        "AGG(customer_count) AS customer_count FROM sales_customers GROUP BY 1 "
        "ORDER BY 2 DESC LIMIT 1",
        [CUSTOMERS, "city.state_province.name"],
    ),
    "Which products have fewer than 20 in stock?": (
        dict(
            kind="listing",
            table="sales_products",
            group_by=["name"],
            filters=[("stock_on_hand", "<", "20")],
        ),
        QueryRequest(
            table="sales_products",
            group_by=("name",),
            filters=(("stock_on_hand", "<", 20),),
        ),
        "SELECT name AS name FROM sales_products WHERE stock_on_hand < 20 GROUP BY 1 "
        "LIMIT 1001",
        ["- sales_products: product_id, name, category, unit_price, stock_on_hand"],
    ),
    "Who is the top salesperson by revenue of delivered orders?": (
        dict(
            metrics=[REVENUE_METRIC],
            group_by=["sales_orders.salesperson"],
            where=[DELIVERED],
            order_by=["-revenue"],
            limit=1,
        ),
        QueryRequest(
            table="sales_order_lines",
            metrics=("revenue",),
            group_by=("sales_orders.salesperson",),
            where=(DELIVERED,),
            order_by=("-revenue",),
            limit=1,
        ),
        "SELECT sales_orders.salesperson AS salesperson, "
        "AGG(revenue) AS revenue FROM sales_order_lines "
        "WHERE (sales_orders.status = 'Delivered') GROUP BY 1 ORDER BY 2 DESC LIMIT 1",
        [REVENUE_METRIC, "sales_orders.salesperson", "sales_orders.status"],
    ),
}
#: Revenue is found by meaning, as the vectors would find it.
REVENUE = meaning({"revenue": [REVENUE_METRIC]})
PRODUCTS = meaning({"product": ["sales_products.product_count"]})


@pytest.mark.parametrize("question", list(FIVE))
def test_the_five_wwi_questions_send_the_gateway_their_metricflow_sql(
    question: str,
) -> None:
    fake, _ = wwi_system()
    replied, request, sql, shown = FIVE[question]
    ask = FakeAsk([reply(**replied)])

    found = events(
        chat(fake, ask, search=REVENUE if "revenue" in question else PRODUCTS), question
    )

    for name in shown:
        assert name in ask.prompt(), name
    assert executed(fake) == [sql]
    answer = result(found)
    record = answer["semantic_query"]
    assert record["request"] == request.record()
    assert record["statement"] == sql
    assert (record["project"], record["build"]) == ("sales_ontology_p3", 100)
    assert answer["sql_code"] == record["sql"] == compiled(sql)
    planned = [e for e in found if e["type"] == "sql"]
    assert [e["sql"] for e in planned] == [answer["sql_code"]]
    assert planned[0]["semantic_query"]["statement"] == sql


def test_an_answer_carries_the_rows_and_what_the_gateway_said_of_the_run() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"order_count": 14}]
    fake.answered = {"cache": "bypass"}
    ask = FakeAsk([reply(metrics=[ORDERS], explanation="Orders in March.")])

    found = events(chat(fake, ask), "How many orders were placed?")

    answer = result(found)
    assert json.loads(answer["sql_response_from_db"][0]) == [{"order_count": 14}]
    assert answer["sql_columns"] == ["order_count"]
    assert answer["response"] == "order_count: 14."
    record = answer["semantic_query"]
    assert (record["kind"], record["build"], record["rows"], record["cut"]) == (
        "metric_query",
        100,
        1,
        False,
    )
    assert (record["cache"], record["truncated"]) == ("bypass", False)
    assert "served_from" not in record
    assert record["explanation"] == "Orders in March."
    steps = [(e["node"], e["phase"]) for e in found if e["type"] == "step"]
    assert steps == [
        ("semantic_retrieve", "start"),
        ("semantic_retrieve", "end"),
        ("semantic_plan", "start"),
        ("semantic_plan", "end"),
        ("semantic_query", "start"),
        ("semantic_query", "end"),
    ]


def test_an_answer_without_rows_keeps_the_columns_its_request_names() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: []
    ask = FakeAsk([reply(metrics=[ORDERS], group_by=["status"])])

    answer = result(events(chat(fake, ask), "How many orders by status?"))

    assert answer["sql_columns"] == ["status", "order_count"]
    assert answer["response"] == "The query returned no rows."


def test_one_row_is_said_in_the_singular() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"status": "Delivered", "order_count": 930}]
    ask = FakeAsk(
        [
            reply(
                metrics=[ORDERS],
                group_by=["status"],
                filters=[("status", "=", '"Delivered"')],
            )
        ]
    )

    found = events(chat(fake, ask), "How many delivered orders are there by status?")

    assert result(found)["response"] == "Here is the result, 1 row."
    thoughts = [e["thought"] for e in found if e["type"] == "step" and e["thought"]]
    assert "1 row from build 100" in thoughts


def test_an_answer_keeps_at_most_a_thousand_rows_and_says_it_was_cut() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"name": str(i)} for i in range(1500)]
    ask = FakeAsk([reply("listing", table="sales_products", group_by=["name"])])

    answer = result(events(chat(fake, ask), "List the products"))

    assert len(json.loads(answer["sql_response_from_db"][0])) == MAX_ROWS
    assert (answer["semantic_query"]["rows"], answer["semantic_query"]["cut"]) == (
        1500,
        True,
    )
    assert "the first 1000 of more than 1000 rows" in answer["response"]


def test_a_listing_of_every_row_asks_for_one_more_row_than_it_keeps() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply(
                "listing",
                table="sales_products",
                group_by=["name"],
                filters=[("stock_on_hand", "<", "20")],
                every_row=True,
            )
        ]
    )

    answer = result(events(chat(fake, ask), "List every product with few in stock"))

    assert executed(fake) == [
        f"SELECT name AS name FROM sales_products WHERE stock_on_hand < 20 "
        f"LIMIT {MAX_ROWS + 1}"
    ]
    assert answer["semantic_query"]["request"]["apply_group_by"] is False


def test_a_query_reads_at_most_one_row_more_than_an_answer_keeps() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply(metrics=[ORDERS], group_by=["status"], limit=5000)])

    answer = result(events(chat(fake, ask), "The first 5000 order counts by status"))

    assert executed(fake) == [
        "SELECT status AS status, AGG(order_count) AS order_count FROM sales_orders "
        f"GROUP BY 1 LIMIT {MAX_ROWS + 1}"
    ]
    # The request keeps the limit it was asked with.
    assert answer["semantic_query"]["request"]["limit"] == 5000


def test_a_distinct_listing_groups_by_what_it_lists() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply("listing", table="sales_products", group_by=["category"])])

    events(chat(fake, ask), "Which product categories are there?")

    assert executed(fake) == [
        "SELECT category AS category FROM sales_products GROUP BY 1 LIMIT 1001"
    ]


def test_the_plan_is_shown_tables_with_their_group_by_sets_and_metric_names() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply(metrics=[REVENUE_METRIC])])

    events(chat(fake, ask, search=REVENUE), "What is the revenue?")

    prompt = ask.prompt()
    assert "Metrics, each <table>.<metric>:\n- sales_order_lines.revenue: Revenue." in (
        prompt
    )
    assert (
        "\n- sales_order_lines (reported by: sales_orders.order_date): "
        "order_line_id, order_id, "
    ) in prompt
    assert "sales_orders.customer.category" in prompt
    system = ask.system()
    assert "A metric is named <table>.<metric>" in system
    assert "as order_date:month" in system and "(customer.country," in system
    for v1 in (
        "{{ Dimension(",
        "semantic model",
        "semantic_model",
        "(entity)",
        "metric_time",
        "__",
    ):
        assert v1 not in prompt and v1 not in system, v1


def test_a_group_by_the_table_does_not_offer_is_refused_and_repaired() -> None:
    fake, _ = wwi_system()
    bad = reply(metrics=[CUSTOMERS], group_by=["customer.state"])
    good = reply(metrics=[CUSTOMERS], group_by=["city.state_province.name"])
    ask = FakeAsk([bad, good])

    answer = result(events(chat(fake, ask), "Customers per state?"))

    assert (
        "The semantic layer refused that: customer.state is not a group-by of "
        "sales_customers" in ask.prompt(1)
    )
    assert answer["semantic_query"]["request"]["group_by"] == [
        "city.state_province.name"
    ]
    assert compiled_and_run(fake) == ["sql", "execute"]


def test_a_group_by_reached_through_another_path_is_named_in_the_repair() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply(metrics=[CUSTOMERS], group_by=["town.state_province.name"]),
            reply(metrics=[CUSTOMERS], group_by=["city.state_province.name"]),
        ]
    )

    events(chat(fake, ask), "Customers per state?")

    assert (
        "through another path town.state_province.name is "
        "city.state_province.name, the same field"
    ) in ask.prompt(1)


def test_metrics_of_two_tables_are_refused_before_the_gateway_is_asked() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply(metrics=[ORDERS, CUSTOMERS]) for _ in range(REPAIRS + 1)])

    answer = result(events(chat(fake, ask), "Orders and customers?"))

    assert "a query reads the metrics of one table" in ask.prompt(1)
    assert answer["semantic_query"]["kind"] == "refused"
    assert compiled_and_run(fake) == []


def test_no_group_by_is_said_and_runs_nothing() -> None:
    fake, _ = wwi_system()
    unnamed = reply(
        "no_dimension",
        metrics=[REVENUE_METRIC],
        missing="a field for the supplier's name",
        explanation="Revenue exists; the supplier does not.",
    )
    ask = FakeAsk(
        [reply(metrics=[REVENUE_METRIC], group_by=["supplier.name"]), unnamed, unnamed]
    )

    answer = result(events(chat(fake, ask, search=REVENUE), "Revenue by supplier?"))

    assert "supplier.name is not a group-by of sales_order_lines" in ask.prompt(1)
    shown = ask.prompt(2)
    assert shown.startswith("Before answering no_dimension, read the full group-by")
    assert "- sales_order_lines (reported by: sales_orders.order_date): " in shown
    assert "a field for the supplier's name" in answer["response"]
    record = answer["semantic_query"]
    assert (record["kind"], record["missing"], record["request"]) == (
        "no_dimension",
        "a field for the supplier's name",
        None,
    )
    assert answer["sql_code"] == "" and answer["sql_response_from_db"] is None
    assert compiled_and_run(fake) == []


STATE = "city.state_province.name"
BY_STATE = dict(
    metrics=[CUSTOMERS], group_by=[STATE], order_by=["-customer_count"], limit=1
)
BY_STATE_SQL = (
    "SELECT city.state_province.name AS state_province_name, "
    "AGG(customer_count) AS customer_count FROM sales_customers GROUP BY 1 "
    "ORDER BY 2 DESC LIMIT 1"
)


@pytest.mark.parametrize(
    "missing",
    [
        f"{STATE} for the customers",
        "customer.city.state_province.name for customer_count",
    ],
    ids=["its own name", "another path"],
)
def test_no_group_by_for_one_the_table_offers_is_repaired(missing: str) -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [reply("no_dimension", metrics=[CUSTOMERS], missing=missing), reply(**BY_STATE)]
    )

    answer = result(events(chat(fake, ask), "Which state has the most customers?"))

    assert ask.prompt(1).startswith(
        "The semantic layer refused that: a query of sales_customers can be grouped "
        f"and filtered by {STATE}, which is what is said to be missing"
    )
    assert answer["semantic_query"]["kind"] == "metric_query"
    assert executed(fake) == [BY_STATE_SQL]


def test_no_group_by_for_one_missing_indeed_stands() -> None:
    fake, _ = wwi_system()
    missing = f"{STATE} is there, but city.supplier.name is not"
    ask = FakeAsk([reply("no_dimension", metrics=[CUSTOMERS], missing=missing)] * 2)

    answer = result(events(chat(fake, ask), "Customers per state and supplier?"))

    assert len(ask.asked) == 2
    assert (
        "- sales_customers (reported by: account_opened): customer_id, name, category"
        in ask.prompt(1)
    )
    assert answer["semantic_query"]["kind"] == "no_dimension"


@pytest.mark.parametrize("named", [[CUSTOMERS], []], ids=["named", "unnamed"])
def test_no_group_by_said_in_prose_is_shown_the_full_group_by_sets_once(
    named: list[str],
) -> None:
    fake, _ = wwi_system()
    prose = reply(
        "no_dimension",
        metrics=named,
        missing="A customer-to-state grouping path for the metric query.",
    )
    customers = meaning({"customer": [CUSTOMERS]})
    ask = FakeAsk([prose, reply(**BY_STATE)])

    answer = result(
        events(chat(fake, ask, search=customers), "Which state has the most customers?")
    )

    shown = ask.prompt(1)
    assert shown.startswith("Before answering no_dimension, read the full group-by")
    assert STATE in shown and "answer the metric_query with it" in shown
    assert answer["semantic_query"]["kind"] == "metric_query"
    assert executed(fake) == [BY_STATE_SQL]


def test_the_plan_is_told_a_time_range_is_only_for_a_period_the_question_names() -> (
    None
):
    fake, _ = wwi_system()
    ask = FakeAsk([reply(metrics=[ORDERS], filters=[("status", "=", '"Delivered"')])])

    events(chat(fake, ask), "How many orders were delivered?")

    system = ask.system()
    assert ask.prompt().startswith("Today: 2026-12-01\nQuestion: ")
    assert "only for a period the question names, relative" in system
    assert "A question that names no period has no time range and period null" in (
        system
    )
    assert "today's date is given to resolve a relative period, never to add one" in (
        system
    )


DELIVERED_ORDERS = (
    "SELECT AGG(order_count) AS order_count FROM sales_orders "
    "WHERE status = 'Delivered'"
)


@pytest.mark.parametrize("period", [None, "", "today", "the date asked"])
def test_a_time_range_for_a_question_that_names_no_period_is_dropped(
    period: str | None,
) -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply(
                metrics=[ORDERS],
                filters=[("status", "=", '"Delivered"')],
                time_start="2026-12-01",
                time_end="2026-12-01",
                period=period,
            )
        ]
    )

    answer = result(events(chat(fake, ask), "How many orders were delivered?"))

    assert executed(fake) == [DELIVERED_ORDERS]
    assert answer["semantic_query"]["request"]["time_range"] is None
    assert len(ask.asked) == 1, "dropped, not repaired"


def _orders_between(start: str, end: str) -> str:
    return (
        "SELECT AGG(order_count) AS order_count FROM sales_orders "
        f"WHERE order_date >= DATE '{start}' "
        f"AND order_date <= DATE '{end}'"
    )


@pytest.mark.parametrize(
    ("question", "period", "start", "end"),
    [
        ("How many orders were placed today?", "today", "2026-12-01", "2026-12-01"),
        (
            "How many orders were placed this month?",
            "this month",
            "2026-12-01",
            "2026-12-31",
        ),
        (
            "How many orders were placed last year?",
            "Last year",
            "2025-01-01",
            "2025-12-31",
        ),
        (
            "How many orders were placed in March, 2025?",
            "March 2025",
            "2025-03-01",
            "2025-03-31",
        ),
    ],
)
def test_a_time_range_for_a_period_the_question_names_is_kept(
    question: str, period: str, start: str, end: str
) -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [reply(metrics=[ORDERS], time_start=start, time_end=end, period=period)]
    )

    answer = result(events(chat(fake, ask), question))

    assert executed(fake) == [_orders_between(start, end)]
    assert answer["semantic_query"]["request"]["time_range"] == {
        "field": "order_date",
        "start": start,
        "end": end,
    }


def test_a_period_quoted_from_the_standalone_question_keeps_its_range() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply(
                metrics=[ORDERS],
                time_start="2025-01-01",
                time_end="2025-12-31",
                period="in 2025",
            )
        ]
    )

    events(
        chat(fake, ask),
        "and the orders?",
        processing_question="How many orders were placed in 2025?",
    )

    assert executed(fake) == [_orders_between("2025-01-01", "2025-12-31")]


def test_a_period_is_a_whole_word_of_the_question() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply(
                metrics=[ORDERS],
                time_start="2026-01-01",
                time_end="2026-12-31",
                period="year",
            )
        ]
    )

    events(chat(fake, ask), "How many orders are there per yearly contract?")

    assert executed(fake) == [
        "SELECT AGG(order_count) AS order_count FROM sales_orders"
    ]


def _backordered() -> SemanticPlan:
    return reply(
        metrics=[ORDERS],
        filters=[("status", "=", '"Backordered"')],
        counts="Order",
    )


def test_a_filter_on_a_value_no_row_has_is_repaired_and_never_answers_0() -> None:
    fake, _ = wwi_system()
    looked_up: list[str] = []

    def held(project: Project, sent: str) -> set[str]:
        assert project.bound
        looked_up.append(sent)
        return set()

    ask = FakeAsk([_backordered(), reply("no_metric_fits", draft=None)])
    answer = result(
        events(chat(fake, ask, held=held), "How many orders are backordered?")
    )

    assert looked_up == [
        "SELECT status AS status FROM sales_orders WHERE status = 'Backordered' "
        "GROUP BY 1 LIMIT 1"
    ]
    assert "no row has 'Backordered' as its status" in ask.prompt(1)
    assert answer["semantic_query"]["kind"] == "no_metric_fits"
    assert executed(fake) == []

    ask = FakeAsk([_backordered() for _ in range(REPAIRS + 1)])
    answer = result(
        events(chat(fake, ask, held=held), "How many orders are backordered?")
    )
    assert answer["semantic_query"]["kind"] == "refused"
    assert "no row has 'Backordered' as its status." in answer["response"]
    assert "never filter" not in answer["response"]


def _either(*values: str) -> SemanticPlan:
    return reply(
        metrics=[ORDERS], filters=[("status", "IN", json.dumps(values))], counts="Order"
    )


def test_every_value_of_a_filter_is_looked_up() -> None:
    """One value that rows have says nothing of the others."""
    fake, _ = wwi_system()
    looked_up: list[str] = []

    def held(project: Project, sent: str) -> set[str]:
        looked_up.append(sent)
        return {"Delivered", "Backorder"}

    ask = FakeAsk(
        [_either("Delivered", "Backordered"), _either("Delivered", "Backorder")]
    )
    answer = result(events(chat(fake, ask, held=held), "Delivered or backordered?"))

    assert looked_up[0] == (
        "SELECT status AS status FROM sales_orders WHERE status IN "
        "('Delivered', 'Backordered') GROUP BY 1 LIMIT 2"
    )
    assert "no row has 'Backordered' as its status" in ask.prompt(1)
    assert "'Delivered'" not in ask.prompt(1).split("no row has")[1].split(":")[0]
    assert len(executed(fake)) == 1
    assert "no row has" not in answer["response"].lower()


def test_a_value_the_question_names_that_no_row_has_is_said_in_the_answer() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([_either("Delivered", "Lost") for _ in range(2)])

    answer = result(
        events(
            chat(fake, ask, held=lambda project, sent: {"Delivered"}),
            "How many orders were delivered or lost?",
        )
    )

    assert answer["semantic_query"]["kind"] == "metric_query"
    assert answer["response"].endswith("\n\nNo row has 'Lost' as its status.")
    assert len(executed(fake)) == 1


def test_a_value_that_cannot_be_looked_up_is_queried() -> None:
    def held(project: Project, sent: str) -> set[str]:
        raise RuntimeError("Trino is away")

    fake, _ = wwi_system()
    events(chat(fake, FakeAsk([_backordered()]), held=held), "Backordered?")

    assert len(executed(fake)) == 1


def test_a_value_is_looked_up_as_the_member_who_asks() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"status": "Backordered"}]

    events(chat(fake, FakeAsk([_backordered()]), held=_default_held), "Backordered?")

    looked_up, asked = [c for c in fake.gateway_calls() if c[0] == "execute"]
    assert looked_up[1] == asked[1] == TOKEN
    assert looked_up[2].endswith("LIMIT 1") and "AGG(" in asked[2]


def test_a_refusal_of_the_compile_is_given_back_and_the_repair_runs() -> None:
    fake, _ = wwi_system()
    fake.sql_refusals = ["order_date cannot be truncated to the hour"]
    ask = FakeAsk(
        [
            reply(metrics=[ORDERS], group_by=["order_date:day"]),
            reply(metrics=[ORDERS], group_by=["order_date:month"]),
        ]
    )

    found = events(chat(fake, ask), "Orders per month")

    assert "order_date cannot be truncated to the hour" in ask.prompt(1)
    assert executed(fake) == [
        "SELECT DATE_TRUNC('month', order_date) AS order_date_month, "
        "AGG(order_count) AS order_count FROM sales_orders GROUP BY 1 LIMIT 1001"
    ]
    assert result(found)["semantic_query"]["kind"] == "metric_query"


def test_three_repairs_at_most_then_the_question_is_refused_in_words() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply(metrics=["sales_orders.revenue"]) for _ in range(REPAIRS + 1)])

    answer = result(events(chat(fake, ask), "What is the revenue?"))

    assert len(ask.asked) == REPAIRS + 1
    assert "sales_orders has no metric revenue" in answer["response"]
    assert answer["semantic_query"]["kind"] == "refused"
    assert compiled_and_run(fake) == []


def test_a_named_entity_is_given_as_the_group_by_of_its_field() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk(
        [
            reply(
                metrics=[REVENUE_METRIC],
                filters=[("sales_orders.salesperson", "=", '"Archer Lamble"')],
            )
        ]
    )
    anchor = {
        "phrase": "Archer",
        "kind": "entity",
        "tbl": "sales_mysql.sales_orders",
        "col": "salesperson",
        "stored_value": "Archer Lamble",
        "entity": 'Salesperson "Archer Lamble"',
    }

    events(chat(fake, ask, search=REVENUE), "Revenue of Archer", anchors=[anchor])

    prompt = ask.prompt()
    assert (
        '- "Archer": sales_orders.salesperson = "Archer Lamble" (as '
        "sales_orders.salesperson in sales_order_lines, salesperson in sales_orders)"
    ) in prompt
    assert executed(fake) == [
        "SELECT AGG(revenue) AS revenue FROM sales_order_lines "
        "WHERE sales_orders.salesperson = 'Archer Lamble'"
    ]


def test_a_question_about_the_ontology_is_answered_from_it_without_a_query() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply("information", answer="A product is an item for sale.")])

    answer = result(events(chat(fake, ask), "What is a product?"))

    assert "TERM Product" in ask.prompt()
    assert answer["response"] == "A product is an item for sale."
    assert answer["semantic_query"]["kind"] == "information"
    assert compiled_and_run(fake) == []


def test_a_project_that_serves_no_build_ends_the_question_with_an_error() -> None:
    fake, _ = wwi_system()
    fake.current_build_id = None
    found = events(chat(fake, FakeAsk([])), "How many orders?")

    assert found[-1]["type"] == "error"
    assert "serves no build" in found[-1]["message"]


def test_a_query_the_gateway_fails_ends_with_an_error_after_its_plan() -> None:
    fake, _ = wwi_system()
    fake.failing_metrics = {ORDERS: "the query failed on Trino"}
    found = events(chat(fake, FakeAsk([reply(metrics=[ORDERS])])), "Orders?")

    assert [e["type"] for e in found][-3:] == ["sql", "step", "error"]
    assert "could not run the query" in found[-1]["message"]


ANALYSIS = "Query failed (#7): line 1:52: Cannot apply operator: date = varchar(4)"


def test_a_query_trinos_analysis_refuses_is_repaired_with_its_message() -> None:
    fake, _ = wwi_system()
    fake.engine = lambda statement: ANALYSIS if "'2024'" in statement else None
    ask = FakeAsk(
        [
            reply(metrics=[ORDERS], where=["CAST(order_date AS VARCHAR) = '2024'"]),
            reply(metrics=[ORDERS], where=["YEAR(order_date) = 2024"]),
        ]
    )

    found = events(chat(fake, ask), "Orders in 2024?")

    assert f"Trino refused the query: {ANALYSIS}" in ask.prompt(1)
    assert len(executed(fake)) == 2
    assert result(found)["semantic_query"]["kind"] == "metric_query"
    steps = [(e["node"], e["phase"]) for e in found if e["type"] == "step"]
    assert steps[2:] == [
        ("semantic_plan", "start"),
        ("semantic_plan", "end"),
        ("semantic_query", "start"),
        ("semantic_query", "end"),
        ("semantic_plan", "start"),
        ("semantic_plan", "end"),
        ("semantic_query", "start"),
        ("semantic_query", "end"),
    ]


@pytest.mark.parametrize(
    "message",
    [
        "line 1:15: Failed analyzing stored view 'hive.wwi.v': line 3:8: x",
        "line 1:15: Table 'hive.wwi.gone' does not exist",
        "Access Denied: Cannot select from columns [x]",
        "Query exceeded the maximum time limit",
    ],
)
def test_a_query_that_fails_otherwise_ends_the_question(message: str) -> None:
    fake, _ = wwi_system()
    fake.engine = lambda statement: message
    ask = FakeAsk([reply(metrics=[ORDERS]) for _ in range(REPAIRS + 1)])

    found = events(chat(fake, ask), "Orders?")

    assert found[-1]["type"] == "error"
    assert len(ask.asked) == 1


# -- as the member who asked ----------------------------------------------------


def test_a_question_without_a_member_token_ends_in_an_error_and_calls_no_gateway() -> (
    None
):
    fake, _ = wwi_system()
    ask = FakeAsk([reply(metrics=[ORDERS])])

    found = events(chat(fake, ask), "How many orders?", member_token=None)

    assert found[-1]["type"] == "error"
    assert "no member token for the semantic layer" in found[-1]["message"]
    assert fake.gateway_calls() == []
    assert ask.asked == []


def test_every_gateway_call_of_a_question_carries_its_members_token() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply(metrics=[ORDERS])])

    events(chat(fake, ask), "How many orders?", asker=MEMBER)

    calls = fake.gateway_calls()
    assert [call[0] for call in calls] == ["catalog", "sql", "execute"]
    assert {call[1] for call in calls} == {TOKEN}


def test_two_members_each_query_with_their_own_token_and_catalog() -> None:
    fake, _ = wwi_system()
    ask = FakeAsk([reply(metrics=[ORDERS]), reply(metrics=[ORDERS])])
    the_chat = chat(fake, ask)

    events(the_chat, "How many orders?", asker="alice", member_token="token-a")
    events(the_chat, "How many orders?", asker="bob", member_token="token-b")
    events_of = [(call[0], call[1]) for call in fake.gateway_calls()]

    assert events_of == [
        ("catalog", "token-a"),
        ("sql", "token-a"),
        ("execute", "token-a"),
        ("catalog", "token-b"),
        ("sql", "token-b"),
        ("execute", "token-b"),
    ]


#: A definition file a build after the first adds to the generated project.
BACKLOG = """\
knowledge:
  datasets:
    - name: sales_orders
      calculations:
        - name: backlog
          label: Backlog
          expr: COUNT(order_id)
"""


def test_each_member_is_answered_from_the_build_the_gateway_serves_them() -> None:
    """After a promotion the gateway serves callers the old or the new build
    for up to a minute, each by its own view. The process's login is on the
    old one here, and not asked."""
    fake, _ = wwi_system()
    older = fake.current_build_id
    newer = fake.serve({"models/backlog.yml": BACKLOG})
    assert older is not None and newer > older
    fake.sessions = {None: older, "token-a": older, "token-b": newer}
    backlog = reply(metrics=["sales_orders.backlog"])
    ask = FakeAsk([reply(metrics=[ORDERS]), backlog, backlog, reply(metrics=[ORDERS])])
    the_chat = chat(fake, ask)

    on_older = result(
        events(the_chat, "Orders?", asker="alice", member_token="token-a")
    )
    on_newer = result(events(the_chat, "Backlog?", asker="bob", member_token="token-b"))
    # Promoted for alice since: the same member, the other build.
    fake.sessions["token-a"] = newer
    moved = result(events(the_chat, "Backlog?", asker="alice", member_token="token-a"))
    # And rolled back for bob.
    fake.sessions["token-b"] = older
    back = result(events(the_chat, "Orders?", asker="bob", member_token="token-b"))

    assert [
        (
            answer["semantic_query"]["build"],
            answer["semantic_query"]["request"]["metrics"],
        )
        for answer in (on_older, on_newer, moved, back)
    ] == [
        (older, ["order_count"]),
        (newer, ["backlog"]),
        (newer, ["backlog"]),
        (older, ["order_count"]),
    ]
    assert "sales_orders.backlog" not in ask.prompt(0)
    assert "sales_orders.backlog" not in ask.prompt(3)
    assert not [call for call in fake.calls if call[0] == "serving"]
    assert None not in {call[1] for call in fake.gateway_calls()}


def test_an_answer_without_a_query_names_the_build_the_asker_is_served() -> None:
    fake, _ = wwi_system()
    older = fake.current_build_id
    newer = fake.serve({"models/backlog.yml": BACKLOG})
    fake.sessions = {None: newer, TOKEN: older}
    ask = FakeAsk([reply("information", answer="An order is a sale.")])

    answer = result(events(chat(fake, ask), "What is an order?"))

    assert answer["semantic_query"]["build"] == older


def test_a_process_login_the_gateway_refuses_stops_no_member() -> None:
    fake, _ = wwi_system()
    fake.tokens = {TOKEN}
    fake.serving = lambda: pytest.fail("asked as the process's login")  # type: ignore[method-assign]
    ask = FakeAsk([reply(metrics=[ORDERS])])

    answer = result(events(chat(fake, ask), "How many orders?"))

    assert answer["semantic_query"]["build"] == fake.current_build_id


# -- a result that is only a part ------------------------------------------------


def test_a_result_the_gateways_row_cap_cut_is_never_told_as_the_whole() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"status": s, "order_count": 1} for s in "abc"]
    fake.answered = {"cache": "miss", "truncated": True}
    told: list[str] = []

    def write(prompt: str) -> str:
        told.append(prompt)
        return "The first three states."

    asked = reply(metrics=[ORDERS], group_by=["status"])

    plain = result(events(chat(fake, FakeAsk([asked])), "Orders by state?"))
    worded = events(chat(fake, FakeAsk([asked]), write=write), "Orders by state?")

    record = plain["semantic_query"]
    assert (record["rows"], record["truncated"], record["cut"]) == (3, True, True)
    assert plain["response"] == "Here is the result, the first 3 of more than 3 rows."
    assert result(worded)["semantic_query"]["cut"] is True
    assert "Rows (the first 3 of more than 3 rows, the first " in told[0]
    assert "The query has more rows than these." in told[0]
    assert any(
        "cut at the semantic layer's row cap" in (e.get("thought") or "")
        for e in worded
    )


def test_one_value_of_a_cut_result_is_not_told_as_the_answer() -> None:
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"status": "a"}]
    fake.answered = {"truncated": True}
    ask = FakeAsk([reply("listing", table="sales_orders", group_by=["status"])])

    answer = result(events(chat(fake, ask), "Which states are there?"))

    assert answer["response"] == "Here is the result, the first 1 of more than 1 rows."


# -- a metric over a window -------------------------------------------------------

RUNNING = """\
knowledge:
  datasets:
    - name: sales_orders
      calculations:
        - name: order_count_change
          label: Change in orders
          expr: >-
            AGG(order_count) - LAG(AGG(order_count)) OVER (
              ORDER BY DATE_TRUNC('month', order_date))
"""


def test_a_metric_over_a_window_is_offered_with_what_it_is_grouped_by() -> None:
    """The plan is told before it answers, and a query that leaves the
    group-by out is given back with it."""
    fake, _ = wwi_system()
    fake.serve({"models/change.yml": RUNNING})
    change = "sales_orders.order_count_change"
    ask = FakeAsk(
        [
            reply(metrics=[change]),
            reply(metrics=[change], group_by=["order_date:month"]),
        ]
    )

    answer = result(events(chat(fake, ask), "How does the order count change?"))

    assert "A query of it must group by order_date:month." in ask.prompt(0)
    assert (
        "order_count_change is computed over order_date:month: a query that reads "
        "it must group by that"
    ) in ask.prompt(1)
    assert answer["semantic_query"]["request"]["group_by"] == ["order_date:month"]
    assert compiled_and_run(fake) == ["sql", "execute"], "only the grouped one"


def test_a_token_the_gateway_refuses_ends_the_question_in_an_error() -> None:
    fake, _ = wwi_system()
    fake.tokens = {"token-a"}
    ask = FakeAsk([reply(metrics=[ORDERS])])

    found = events(chat(fake, ask), "How many orders?", member_token="token-x")

    assert found[-1]["type"] == "error"
    assert "the semantic layer does not answer" in found[-1]["message"]
    assert executed(fake) == []
