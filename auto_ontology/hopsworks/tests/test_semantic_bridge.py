# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the ontology and the semantic layer share: names the layer accepts,
aggregates written and read back, a certified question as a saved query, the
check that a question answers with rows, and the questions read from a
project's query history."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

import pytest

from auto_ontology.hopsworks.semantic_bridge import (
    Suggestion,
    aggregate_expr,
    aggregate_of,
    aggregated,
    asked,
    claim,
    element_name,
    fractional,
    key_noun,
    project_name,
    relationship_name,
    saved_path,
    saved_query_file,
    semantic_name,
    unanswerable,
    valid_name,
    without_filter,
    written_by,
)
from auto_ontology.hopsworks.semantic_project import Catalog, ProbeFailed, Project
from auto_ontology.hopsworks.semantic_sql import statement
from auto_ontology.hopsworks.tests.semantic_fakes import (
    FakeSemanticLayerError,
    FakeSemanticProject,
    engine_failure,
    serving_wwi,
)

LINES = "sales_order_lines"


def _catalog(project: FakeSemanticProject) -> Catalog:
    return Project(project).catalog()


# -- names --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "made"),
    [
        ("Order Date", "order_date"),
        ("2024 Sales", "f_2024_sales"),
        ("a.b", "a_b"),
        ("group", "group_value"),
        ("value", "value"),
    ],
)
def test_a_name_is_made_one_the_layer_accepts_unquoted(raw: str, made: str) -> None:
    assert element_name(raw) == made
    assert valid_name(made)


def test_a_made_name_fits_the_layers_limit() -> None:
    assert len(element_name("x" * 300)) == 100
    assert len(semantic_name("y" * 300, {"y" * 92})) <= 100


def test_a_relationship_is_named_after_what_its_key_identifies() -> None:
    assert relationship_name("customer_id", "sales_customers") == "customer"
    assert relationship_name("id", "sales_customers") == "sales_customers"
    assert relationship_name("sku", "products") == "sku"
    # `order` is a keyword a statement would have to quote.
    assert relationship_name("order_id", "sales_orders") == "sales_orders"
    assert key_noun("order_id", "sales_orders") == "order"
    assert key_noun("id", "sales_orders") == "sales_orders"


def test_a_taken_name_gets_its_owner_as_a_prefix_then_a_number() -> None:
    taken = {"revenue", "orders_revenue"}
    assert claim("revenue", "orders", lambda n: n not in taken) == "orders_revenue_2"
    assert claim("units", "orders", lambda n: n not in taken) == "units"


def test_a_system_names_its_semantic_project() -> None:
    assert project_name("sales-ontology") == "sales_ontology"


# -- aggregates -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("aggregation", "row", "expr"),
    [
        ("sum", "quantity * unit_price", "SUM(quantity * unit_price)"),
        ("average", "amount", "AVG(amount)"),
        ("count", "amount", "COUNT(amount)"),
        ("count_distinct", "order_id", "COUNT(DISTINCT order_id)"),
        ("min", "order_date", "MIN(order_date)"),
        ("max", "order_date", "MAX(order_date)"),
    ],
)
def test_an_aggregate_reads_back_as_it_was_written(
    aggregation: str, row: str, expr: str
) -> None:
    assert aggregate_expr(aggregation, row) == expr
    assert aggregate_of(f"({expr})") == (aggregation, row)


@pytest.mark.parametrize(
    "expr",
    [
        "AGG(revenue) / AGG(units)",
        "SUM(AGG(revenue))",
        "SUM(amount) FILTER (WHERE status = 'done')",
        "SUM(a) / SUM(b)",
        "SUM(SUM(a)) OVER (ORDER BY b)",
        "amount",
        "SUM(",
        None,
    ],
)
def test_anything_else_is_no_one_aggregate(expr: str | None) -> None:
    assert aggregate_of(expr) is None


@pytest.mark.parametrize(
    ("expr", "over_all"),
    [
        ("SUM(a) FILTER (WHERE b > 1)", "SUM(a)"),
        ("COUNT(*) FILTER (WHERE b > 1)", "COUNT(*)"),
        ("SUM(CASE WHEN b > 1 THEN a ELSE 0 END)", "SUM(a)"),
        ("COUNT(DISTINCT CASE WHEN b > 1 THEN a END)", "COUNT(DISTINCT a)"),
        # A share is no subset of its rows, nor is a value by case.
        ("AVG(CASE WHEN b > 1 THEN 1 ELSE 0 END)", None),
        ("SUM(CASE WHEN b > 1 THEN a WHEN b > 2 THEN c END)", None),
        ("SUM(CASE b WHEN 1 THEN a END)", None),
        ("SUM(a)", None),
        ("a", None),
        ("SUM(", None),
    ],
)
def test_the_aggregate_a_filtered_one_takes_over_all_rows(
    expr: str, over_all: str | None
) -> None:
    assert without_filter(expr) == over_all


def test_the_metrics_an_expression_reads() -> None:
    assert aggregated("AGG(revenue) / NULLIF(AGG(units), 0) + AGG(revenue)") == [
        "revenue",
        "units",
    ]
    assert aggregated("SUM(amount)") == []
    assert aggregated("AGG(") == []


@pytest.mark.parametrize(
    ("expr", "fraction"),
    [
        (
            "AGG(paid) / AGG(orders)",
            "CAST(AGG(paid) AS DOUBLE) / NULLIF(AGG(orders), 0)",
        ),
        ("(AGG(a) - AGG(b)) / 2", "CAST(AGG(a) - AGG(b) AS DOUBLE) / 2"),
        (
            "AGG(a) / AGG(b) / AGG(c)",
            "CAST(CAST(AGG(a) AS DOUBLE) / NULLIF(AGG(b), 0) AS DOUBLE) / "
            "NULLIF(AGG(c), 0)",
        ),
        (
            "SUM(q / (p - 1)) / COUNT(*)",
            "CAST(SUM(CAST(q AS DOUBLE) / NULLIF(p - 1, 0)) AS DOUBLE) / "
            "NULLIF(COUNT(*), 0)",
        ),
        ("SUM(a * b)", "SUM(a * b)"),
        ("SUM(a", "SUM(a"),
    ],
)
def test_a_division_keeps_its_fraction_and_never_divides_by_zero(
    expr: str, fraction: str
) -> None:
    assert fractional(expr) == fraction
    assert fractional(fraction) == fraction


# -- a certified question as a saved query ---------------------------------------


def _read(text: str) -> tuple[dict[str, Any], str]:
    """A saved query as the compiler reads it: its ``config(...)`` header,
    which ends at the first ``) }}``, as literals, and its statement."""
    header = re.match(r"\{\{ config\((.*?)\)\s*\}\}", text, re.DOTALL)
    assert header is not None
    call = ast.parse(f"config({header[1]})", mode="eval").body
    assert isinstance(call, ast.Call) and not call.args
    config = {
        str(k.arg): True
        if isinstance(k.value, ast.Name) and k.value.id == "true"
        else ast.literal_eval(k.value)
        for k in call.keywords
    }
    return config, text[header.end() :].strip()


def test_a_certified_question_is_a_marked_sql_file() -> None:
    question = Suggestion(
        "revenue_by_country",
        "Which country's revenue is highest?",
        ("revenue",),
        why="It ranks\n  the countries.",
        certified=True,
        table=LINES,
    )
    text = saved_query_file(question, "SELECT 1 AS one", "wwi")

    assert saved_path(question.name) == "models/saved/revenue_by_country.sql"
    assert _read(text) == (
        {
            "metricflow": True,
            "label": "Which country's revenue is highest?",
            "description": "Certified in the ontology. It ranks the countries.",
            "meta": {"ontology": {"system": "wwi"}},
        },
        "SELECT 1 AS one",
    )


def test_the_wording_never_ends_the_header_early() -> None:
    question = Suggestion(
        "q", "Is (it) }} or ('x')}}} a name? " * 40, ("revenue",), table=LINES
    )
    config, sql = _read(saved_query_file(question, "SELECT 1 AS one", "o'brien"))

    assert sql == "SELECT 1 AS one"
    assert config["label"].startswith("Is (it) } } or ('x')} } } a name?")
    assert len(config["label"]) <= 255
    assert config["meta"] == {"ontology": {"system": "o'brien"}}


def test_only_the_system_that_wrote_a_saved_query_is_its_writer() -> None:
    text = saved_query_file(Suggestion("q", "Q?", ("m",)), "SELECT 1 AS one", "wwi")
    assert written_by(text, "wwi")
    assert not written_by(text, "wwi_2")
    assert not written_by("SELECT 1 -- meta={'ontology': {'system': 'wwi'}}", "other")
    assert not written_by(None, "wwi")


# -- whether a question answers ----------------------------------------------------


def test_a_question_is_kept_only_if_the_layer_answers_it_with_rows() -> None:
    fake = serving_wwi()
    question = Suggestion(
        "revenue_by_category",
        "Which categories sell most?",
        ("revenue",),
        group_by=("product.category",),
        order_by=("-revenue",),
        limit=500,
        table=LINES,
    )
    catalog = _catalog(fake)
    fake.calls.clear()

    assert unanswerable(Project(fake), question, catalog) is None
    # As the process's login, and ten rows of it.
    assert fake.gateway_calls() == [
        (
            "execute",
            None,
            "SELECT product.category AS category, AGG(revenue) AS revenue "
            f"FROM {LINES} GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
        )
    ]
    fake.rows = lambda sql: []
    assert unanswerable(Project(fake), question, catalog) == "it returns no rows"
    refused = "line 1:8: Column 'category' cannot be resolved"
    fake.unanswered = engine_failure(refused)
    assert unanswerable(Project(fake), question, catalog) == (
        f"the semantic layer refused it: {refused}"
    )


@pytest.mark.parametrize(
    "error",
    [
        FakeSemanticLayerError(502, "Trino is down"),
        FakeSemanticLayerError(504, "the query ran longer than 300 s"),
        TimeoutError("read timed out"),
    ],
)
def test_a_run_that_fails_for_another_reason_says_nothing_of_the_question(
    error: Exception,
) -> None:
    fake = serving_wwi()
    question = Suggestion("revenue", "Revenue?", ("revenue",), table=LINES)
    fake.unanswered = error
    with pytest.raises(ProbeFailed, match=str(error)):
        unanswerable(Project(fake), question, _catalog(fake))


def test_a_question_of_what_the_build_lacks_is_never_run() -> None:
    fake = serving_wwi()
    catalog = _catalog(fake)
    fake.calls.clear()
    question = Suggestion("q", "Profit?", ("profit",), table=LINES)

    assert unanswerable(Project(fake), question, catalog) == (
        f"{LINES} has no metric profit"
    )
    assert fake.calls == []


# -- the query history --------------------------------------------------------------


def _run(user: str, request: Any, status: str = "SUCCEEDED", rows: int = 5) -> dict:
    return {"user": user, "status": status, "rows": rows, "request": request}


def _asks(catalog: Catalog, *metrics: str, **more: Any) -> dict[str, str]:
    question = Suggestion("q", "Q?", metrics, table=LINES, **more)
    return {"sql": statement(question.request(), catalog)}


def test_the_history_is_read_as_questions_by_how_many_members_ask_them() -> None:
    catalog = _catalog(serving_wwi())
    by_month = ("product.category", "sales_orders.order_date:month")
    history = [
        _run("ann", _asks(catalog, "revenue", group_by=by_month)),
        _run(
            "ann",
            _asks(
                catalog,
                "revenue",
                group_by=by_month,
                where=("product.category = 'secret'",),
            ),
        ),
        _run(
            "bob",
            json.dumps(_asks(catalog, "revenue", group_by=by_month, limit=5)),
        ),
        *[_run("ann", _asks(catalog, "units"))] * 3,
        # None of these is a question worth offering.
        _run("cat", _asks(catalog, "order_line_count"), status="FAILED"),
        _run("cat", _asks(catalog, "order_line_count"), rows=0),
        _run("cat", {"savedQuery": "revenue_by_country"}),
        _run("cat", {"sql": "SELECT status AS status FROM sales_orders"}),
        _run("cat", {"sql": f"SELECT COUNT(*) AS n FROM {LINES}"}),
        _run("cat", {"sql": f"SELECT AGG(revenue) * 2 AS twice FROM {LINES}"}),
        _run("cat", {"sql": f"SELECT AGG(gone) AS gone FROM {LINES}"}),
        _run("cat", {"sql": "SELECT"}),
        _run("cat", None),
        _run("cat", "{"),
    ]

    [first, second] = asked(history, catalog)

    assert (first.times, first.users) == (3, 2)
    assert first.suggestion.table == LINES
    assert first.suggestion.metrics == ("revenue",)
    assert first.suggestion.group_by == (
        "product.category",
        "sales_orders.order_date:month",
    )
    assert first.suggestion.question == "Revenue by category, per month"
    assert first.suggestion.why == "Asked 3 times by 2 members."
    # Nothing a member filtered on is kept.
    assert first.suggestion.where == ()
    assert "secret" not in str(first)
    assert (second.times, second.users) == (3, 1)
    assert second.suggestion.question == "Units"
    assert second.suggestion.why == "Asked 3 times by 1 member."
    assert second.suggestion.name.startswith("asked_units_")
    # The same history gives the same names, so a question is stored once.
    assert asked(history, catalog) == [first, second]
