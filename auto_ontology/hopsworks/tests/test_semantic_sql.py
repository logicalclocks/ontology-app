# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A request as one MetricFlow SQL statement of a served catalog, what is
refused before the layer is asked, and a statement read back."""

from __future__ import annotations

import datetime
import json
from typing import Any

import pytest
import sqlglot
import sqlglot.expressions as exp

from auto_ontology.hopsworks.semantic_project import Catalog, QueryRequest, TimeRange
from auto_ontology.hopsworks.semantic_sql import (
    DIALECT,
    MAX_CONDITION_NODES,
    MAX_STATEMENT_NODES,
    Unrendered,
    literal,
    probe,
    request_of,
    sent,
    statement,
)


def _field(name: str, kind: str = "column", **more: Any) -> dict[str, Any]:
    return {"name": name, "kind": kind, **more}


#: Datatypes as the gateway spells Trino's.
CATALOG = Catalog.read(
    {
        "tables": [
            {
                "name": "orders",
                "type": "dataset",
                "fields": [
                    _field("order_id", datatype="BIGINT"),
                    _field("amount", datatype="DECIMAL(10, 2)"),
                    _field("status", datatype="VARCHAR"),
                    _field("paid", datatype="BOOLEAN"),
                    _field("value", datatype="DOUBLE"),
                    _field("Odd Name", datatype="VARCHAR"),
                    _field("ordered_at", datatype="TIMESTAMP(3) WITH TIME ZONE"),
                    _field("payload", datatype="JSON"),
                    _field("ordered_on", datatype="DATE"),
                    _field("revenue", "metric", expr="SUM(amount)"),
                    _field("order_count", "metric", expr="COUNT(*)"),
                    _field("customer", "relationship", target="customers"),
                ],
            },
            {
                "name": "customers",
                "type": "dataset",
                "fields": [
                    _field("country", datatype="VARCHAR"),
                    _field("since", datatype="DATE"),
                    _field("city", "relationship", target="cities"),
                ],
            },
            {
                "name": "cities",
                "type": "dataset",
                "fields": [_field("name", datatype="VARCHAR")],
            },
        ]
    }
)


def _sql(**request: Any) -> str:
    request.setdefault("table", "orders")
    return statement(QueryRequest(**request), CATALOG)


def _refused(**request: Any) -> str:
    with pytest.raises(Unrendered) as refused:
        _sql(**request)
    return str(refused.value)


def _where(**request: Any) -> str:
    request.setdefault("metrics", ("revenue",))
    return _sql(**request).partition(" WHERE ")[2].partition(" GROUP BY ")[0]


# -- the statement --------------------------------------------------------------


def test_a_metric_over_a_window_is_read_only_by_what_it_is_computed_over() -> None:
    windowed = Catalog.read(
        {
            "tables": [
                {
                    "name": "orders",
                    "type": "dataset",
                    "fields": [
                        _field("ordered_at", datatype="TIMESTAMP(3)"),
                        _field("status", datatype="VARCHAR"),
                        _field("revenue", "metric", expr="SUM(amount)"),
                        _field(
                            "change",
                            "metric",
                            groupBy=["DATE_TRUNC('MONTH', \"ordered_at\")"],
                        ),
                        _field("odd", "metric", groupBy=['COALESCE("status", 1)']),
                    ],
                }
            ]
        }
    )

    def sql(metric: str, *group_by: str) -> str:
        request = QueryRequest("orders", ("revenue", metric), group_by)
        return statement(request, windowed)

    why = "change is computed over ordered_at:month: a query that reads it must"
    for grouped in ((), ("status",), ("ordered_at:day",), ("ordered_at",)):
        with pytest.raises(Unrendered, match=why):
            sql("change", *grouped)
    assert "GROUP BY 1, 2" in sql("change", "ordered_at:month", "status")
    with pytest.raises(Unrendered, match=r"odd is computed over COALESCE"):
        sql("odd", "status")
    assert [m.group_by for m in windowed.metrics()] == [
        (),
        ("ordered_at:month",),
        ('COALESCE("status", 1)',),
    ]


def test_a_metric_query_names_each_column_as_the_request_does() -> None:
    assert _sql(
        metrics=("revenue", "order_count"),
        group_by=("customer.city.name", "ordered_on:month"),
        order_by=("-revenue", "ordered_on:month"),
        limit=10,
    ) == (
        "SELECT customer.city.name AS city_name, "
        "DATE_TRUNC('month', ordered_on) AS ordered_on_month, "
        "AGG(revenue) AS revenue, AGG(order_count) AS order_count FROM orders "
        "GROUP BY 1, 2 ORDER BY 3 DESC, 2 LIMIT 10"
    )


def test_a_grain_truncates_a_time_over_a_relationship_too() -> None:
    assert "DATE_TRUNC('year', customer.since) AS since_year" in _sql(
        metrics=("revenue",), group_by=("customer.since:year",)
    )


def test_a_metric_alone_is_one_figure() -> None:
    assert _sql(metrics=("revenue",)) == "SELECT AGG(revenue) AS revenue FROM orders"


def test_a_listing_gives_each_combination_once_or_every_row() -> None:
    assert _sql(group_by=("status",)) == (
        "SELECT status AS status FROM orders GROUP BY 1"
    )
    assert _sql(group_by=("status",), apply_group_by=False, limit=3) == (
        "SELECT status AS status FROM orders LIMIT 3"
    )


def test_only_a_name_that_is_no_identifier_is_quoted() -> None:
    assert _sql(group_by=("value", "Odd Name")) == (
        'SELECT "value" AS "value", "Odd Name" AS odd_name FROM orders GROUP BY 1, 2'
    )


def test_a_time_range_bounds_the_date_it_names_inclusively() -> None:
    assert _where(time_range=TimeRange("ordered_on", "2024-01-01", "2024-12-31")) == (
        "ordered_on >= DATE '2024-01-01' AND ordered_on <= DATE '2024-12-31'"
    )
    assert _where(time_range=TimeRange("customer.since", None, "2024-12-31")) == (
        "customer.since <= DATE '2024-12-31'"
    )
    # Up to the end of the last day, for a field with a time of day.
    assert _where(time_range=TimeRange("ordered_at", end="2024-12-31")) == (
        "CAST(ordered_at AS DATE) <= DATE '2024-12-31'"
    )


# -- conditions -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filter_", "condition"),
    [
        (("status", "=", "it's"), "status = 'it''s'"),
        (("status", "=", 5), "status = '5'"),
        (("customer.country", "in", ["SE", "NO"]), "customer.country IN ('SE', 'NO')"),
        (("order_id", "NOT IN", "7"), "order_id NOT IN (7)"),
        (("amount", ">", "2.50"), "amount > 2.50"),
        (("amount", ">", "1e3"), "amount > 1e3"),
        (("value", "<", 1e30), '"value" < 1e+30'),
        (("paid", "=", "true"), "paid = TRUE"),
        (("paid", "!=", False), "paid != FALSE"),
        (("status", "IS NULL", None), "status IS NULL"),
        (("status", "LIKE", "Del%"), "status LIKE 'Del%'"),
        (("ordered_on", "<", "2024-02-01"), "ordered_on < DATE '2024-02-01'"),
        (
            ("ordered_on:month", "=", "2024-02-01"),
            "DATE_TRUNC('month', ordered_on) = DATE '2024-02-01'",
        ),
        (("ordered_at", ">=", "2024-02-01"), "ordered_at >= DATE '2024-02-01'"),
        (
            ("ordered_at", ">=", "2024-02-01T10:30"),
            "ordered_at >= TIMESTAMP '2024-02-01 10:30:00'",
        ),
    ],
)
def test_a_filters_value_is_a_literal_of_the_fields_type(
    filter_: tuple[str, str, Any], condition: str
) -> None:
    assert _where(filters=(filter_,)) == condition


def test_a_where_is_sql_over_the_paths_of_fields() -> None:
    assert _where(
        filters=(("status", "=", "done"),),
        where=(
            "customer.country = 'SE' OR "
            "DATE_TRUNC('year', ordered_on) > DATE '2023-01-01'",
        ),
    ) == (
        "status = 'done' AND (customer.country = 'SE' OR "
        "DATE_TRUNC('YEAR', ordered_on) > CAST('2023-01-01' AS DATE))"
    )
    assert _where(where=("paid",)) == "(paid)"
    assert _where(where=("customer.city.name = 'Umea' AND value > 1",)) == (
        "(customer.city.name = 'Umea' AND \"value\" > 1)"
    )
    assert _where(where=("orders.status = 'done'",)) == "(status = 'done')"


@pytest.mark.parametrize(
    ("filter_", "why"),
    [
        (
            ("amount", ">", "12abc"),
            "'12abc' is not a number, which a field of type DECIMAL(10, 2) is "
            "compared with",
        ),
        (("order_id", "IN", ["7", "seven"]), "'seven' is not a number"),
        (("paid", "=", "yes"), "'yes' is not true or false"),
        (("paid", "=", 1), "'1' is not true or false"),
        (("ordered_on", "=", 2024), "'2024' is not an ISO date"),
        (
            ("ordered_at", ">=", "2026-01-31T10"),
            "'2026-01-31T10' is a time without its minutes",
        ),
        (("amount", "=", True), "True is no value of a field of type DECIMAL"),
    ],
)
def test_a_value_that_is_no_value_of_its_field_is_refused_before_trino(
    filter_: tuple[str, str, Any], why: str
) -> None:
    assert why in _refused(metrics=("revenue",), filters=(filter_,))


def test_a_texts_a_condition_compares_a_typed_field_with_is_of_its_type() -> None:
    assert _where(
        where=(
            "ordered_on >= '2024-01-01' AND customer.since BETWEEN '2020-01-01' AND "
            "'2020-12-31' AND amount > '5' AND paid = 'true' AND "
            "DATE_TRUNC('month', ordered_at) = '2024-02-01T00:00' AND "
            "order_id IN ('1', '2') AND status = '5'",
        )
    ) == (
        "(ordered_on >= CAST('2024-01-01' AS DATE) AND customer.since BETWEEN "
        "CAST('2020-01-01' AS DATE) AND CAST('2020-12-31' AS DATE) AND amount > 5 "
        "AND paid = TRUE AND DATE_TRUNC('MONTH', ordered_at) = "
        "CAST('2024-02-01 00:00:00' AS TIMESTAMP(0)) AND order_id IN (1, 2) AND "
        "status = '5')"
    )
    told = _refused(metrics=("revenue",), where=("ordered_on = 'soon'",))
    assert told == "'soon' is not an ISO date"


def test_a_grain_is_written_as_sql_in_a_condition() -> None:
    told = _refused(metrics=("revenue",), where=("ordered_on:year > 2023",))
    assert "a grain is DATE_TRUNC('month', order_date)" in told


def test_a_metrics_value_is_compared_after_it_is_aggregated() -> None:
    text = _sql(
        metrics=("revenue",),
        group_by=("status",),
        having=(("revenue", ">", 100), ("revenue", "IS NOT NULL", None)),
    )
    assert text.endswith(
        "GROUP BY 1 HAVING AGG(revenue) > 100 AND AGG(revenue) IS NOT NULL"
    )
    # A number the model wrote as text is a number: a metric is one.
    assert _sql(
        metrics=("revenue",), group_by=("status",), having=(("revenue", ">=", "2.5"),)
    ).endswith("HAVING AGG(revenue) >= 2.5")


# -- what is refused -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("request_", "why"),
    [
        ({"table": None, "metrics": ("revenue",)}, "the query names no table"),
        (
            {"table": "lines", "metrics": ("revenue",)},
            "the semantic project has no table lines",
        ),
        ({"metrics": ("profit",)}, "orders has no metric profit"),
        ({"metrics": ("amount",)}, "orders has no metric amount"),
        ({}, "the query selects nothing"),
        ({"group_by": ("region",)}, "region is not a group-by of orders"),
        ({"group_by": ("status:month",)}, "status:month is not a group-by of orders"),
        (
            {"group_by": ("ordered_on:hour",)},
            "ordered_on:hour is not a group-by of orders",
        ),
        ({"group_by": ("payload",)}, "payload is not a group-by of orders"),
        ({"group_by": ("revenue",)}, "revenue is not a group-by of orders"),
        (
            {"metrics": ("revenue",), "order_by": ("-status",)},
            "it orders by status, which it does not select",
        ),
        (
            {"metrics": ("revenue",), "having": (("order_count", ">", 1),)},
            "having names order_count, which it does not select",
        ),
        (
            {"metrics": ("revenue",), "filters": (("status", "~", "x"),)},
            "'~' is not a filter operator",
        ),
        (
            {"metrics": ("revenue",), "filters": (("status", "=", ["a"]),)},
            "status = takes one value, not a list",
        ),
        (
            {"metrics": ("revenue",), "filters": (("status", "IN", []),)},
            "status IN names no value",
        ),
        (
            {"metrics": ("revenue",), "filters": (("status", "=", None),)},
            "status = names no value",
        ),
        (
            {"metrics": ("revenue",), "filters": (("ordered_on", "=", "soon"),)},
            "'soon' is not an ISO date",
        ),
        (
            {
                "metrics": ("revenue",),
                "time_range": TimeRange("ordered_on", "yesterday"),
            },
            "'yesterday' is not an ISO date",
        ),
        (
            {"metrics": ("revenue",), "time_range": TimeRange("status", "2024-01-01")},
            "status is no date of orders",
        ),
        (
            {"metrics": ("revenue",), "time_range": TimeRange("gone", "2024-01-01")},
            "gone is not a group-by of orders",
        ),
    ],
)
def test_what_the_catalog_cannot_answer_is_refused(
    request_: dict[str, Any], why: str
) -> None:
    assert _refused(**request_) == why


@pytest.mark.parametrize(
    "condition",
    [
        "order_id IN (SELECT order_id FROM orders)",
        "SUM(amount) > 5",
        "AGG(revenue) > 5",
        "ROW_NUMBER() OVER (ORDER BY amount) = 1",
        "customer.planet = 'SE'",
        "shipments.status = 'x'",
        "DROP TABLE orders",
        "SELECT 1",
        "status = ",
        "region = 'x'",
    ],
)
def test_a_where_reads_group_bys_and_nothing_else(condition: str) -> None:
    assert _refused(metrics=("revenue",), where=(condition,))


def test_a_number_that_is_not_finite_is_no_literal() -> None:
    with pytest.raises(Unrendered):
        literal(float("nan"))


def test_a_statement_stays_far_below_what_the_compiler_refuses() -> None:
    long = " OR ".join(["status = 'x'"] * MAX_CONDITION_NODES)
    assert "more than 500" in _refused(metrics=("revenue",), where=(long,))
    values = list(range(MAX_STATEMENT_NODES))
    assert "more than 5000" in _refused(
        metrics=("revenue",), filters=(("order_id", "IN", values),)
    )


# -- read back ---------------------------------------------------------------------------


def test_agg_of_a_metric_parses_as_sqlglots_aggregate() -> None:
    """A statement read back, a condition, the ratio guard and the mirror
    find ``AGG`` of a metric as ``exp.Agg``, as sqlglot parses it from
    30.38, MetricFlow's floor."""
    selected = sqlglot.parse_one(probe("orders", "revenue"), read=DIALECT)
    agg = selected.expressions[0].unalias()
    assert isinstance(agg, exp.Agg) and agg.this.name == "revenue"


def test_a_statement_reads_back_as_what_it_asks_for() -> None:
    request = QueryRequest(
        table="orders",
        metrics=("revenue",),
        group_by=("customer.country", "ordered_on:month"),
        filters=(("status", "=", "done"),),
        order_by=("-revenue",),
        limit=5,
    )
    assert request_of(statement(request, CATALOG), CATALOG) == QueryRequest(
        table="orders",
        metrics=("revenue",),
        group_by=("customer.country", "ordered_on:month"),
    )
    assert request_of(probe("orders", "revenue"), CATALOG) == QueryRequest(
        table="orders", metrics=("revenue",)
    )
    # As a person writes one, with names of their own or none.
    assert request_of(
        "SELECT customer.country AS land, AGG(revenue) FROM orders GROUP BY 1", CATALOG
    ) == QueryRequest(
        table="orders", metrics=("revenue",), group_by=("customer.country",)
    )


# -- the columns --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("group_by", "columns"),
    [
        (("status", "ordered_on:month"), ("status", "ordered_on_month")),
        (("customer.city.name",), ("city_name",)),
        (("city.state_province.name",), ("state_province_name",)),
        (("sales_orders.order_date:year",), ("order_date_year",)),
        (("sales_orders.status",), ("sales_orders_status",)),
        (("customer.category", "category"), ("customer_category", "category")),
        (
            ("product.category", "orders.customer.category"),
            ("product_category", "customer_category"),
        ),
        # One alike takes in the relationship before it.
        (("customer.city.name", "city.name"), ("customer_city_name", "city_name")),
        (
            ("ordered_on:month", "ordered_on:year"),
            ("ordered_on_month", "ordered_on_year"),
        ),
        # And a number where there is none.
        (("customer.name", "customer_name"), ("customer_name", "customer_name_2")),
        # Nor is a group-by named as a metric.
        (("order.count",), ("order_count_2",)),
        (("Odd Name",), ("odd_name",)),
    ],
)
def test_columns_have_plain_names_and_never_two_alike(
    group_by: tuple[str, ...], columns: tuple[str, ...]
) -> None:
    metrics = ("revenue", "order_count")
    request = QueryRequest("orders", metrics, group_by)
    assert request.columns() == (*columns, *metrics)
    assert list(request.asked_as().values()) == [*group_by, *metrics]


def test_an_order_names_what_the_request_does_not_its_column() -> None:
    assert _sql(
        metrics=("revenue",),
        group_by=("customer.city.name",),
        order_by=("-customer.city.name",),
    ).endswith("GROUP BY 1 ORDER BY 1 DESC")


# -- a metric no build defines ------------------------------------------------------------


def test_a_metric_is_read_by_its_expression_when_it_is_given() -> None:
    request = QueryRequest(
        "orders",
        ("paid_share", "revenue"),
        ("status",),
        having=(("paid_share", ">", 0.5),),
        order_by=("-paid_share",),
        limit=1,
    )
    expr = "AVG(CASE WHEN paid THEN 1 ELSE 0 END)"
    assert statement(request, CATALOG, {"paid_share": expr}) == (
        f"SELECT status AS status, {expr} AS paid_share, AGG(revenue) AS revenue "
        f"FROM orders GROUP BY 1 HAVING {expr} > 0.5 ORDER BY 2 DESC LIMIT 1"
    )
    with pytest.raises(Unrendered, match="orders has no metric paid_share"):
        statement(request, CATALOG)


@pytest.mark.parametrize(
    "text",
    [
        "SELECT AGG(gone) AS gone FROM orders",
        "SELECT AGG(revenue) AS revenue FROM shipments",
        "SELECT AGG(o.revenue) AS r FROM orders o JOIN customers c ON true",
        "SELECT region AS country FROM customers",
        "SELECT UPPER(country) AS country FROM customers",
        "WITH x AS (SELECT 1 AS a) SELECT a AS a FROM x",
        "DELETE FROM orders",
        "not sql (",
    ],
)
def test_a_statement_of_another_shape_reads_back_as_none(text: str) -> None:
    assert request_of(text, CATALOG) is None


def test_the_statement_of_a_history_row() -> None:
    assert sent({"sql": "SELECT 1"}) == "SELECT 1"
    assert sent(json.dumps({"sql": "SELECT 1", "cache": False})) == "SELECT 1"
    for other in ({"savedQuery": "q"}, {"sql": ""}, "{", "[]", None, 3):
        assert sent(other) is None


def test_a_date_object_is_a_literal_as_its_text_is() -> None:
    assert literal(datetime.date(2024, 2, 1), "date") == "DATE '2024-02-01'"
