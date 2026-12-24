# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The semantic project the ontology gives: the ``knowledge:`` YAML of its
datasets, what the strong model proposes and what of it is kept, the
certified questions as saved queries, and what is left out when the layer
refuses it. That the compiler accepts the file is the loadtests' business."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import yaml

from auto_ontology.hopsworks import semantic_generate as g
from auto_ontology.hopsworks.semantic_bridge import Suggestion, valid_name
from auto_ontology.hopsworks.tests.semantic_fakes import (
    FakeModel,
    build_graph,
    measure,
    wwi_generated,
    wwi_model,
    wwi_schema,
)

C = g.SourceColumn
LINES = "sales_order_lines"


def _datasets(generated: g.Generated) -> dict[str, dict[str, Any]]:
    """The datasets of the generated file as it is written, by name."""
    document = yaml.safe_load(generated.render())
    assert list(document) == ["knowledge"] and list(document["knowledge"]) == [
        "datasets"
    ]
    return {d["name"]: d for d in document["knowledge"]["datasets"]}


def _exprs(dataset: dict[str, Any]) -> dict[str, str]:
    return {c["name"]: c["expr"] for c in dataset.get("calculations") or []}


@pytest.fixture
def wwi() -> dict[str, dict[str, Any]]:
    return _datasets(g.generate(wwi_schema(), ask=wwi_model()))


def _with(table: str, schema: g.Schema, **changes: Any) -> g.Schema:
    return replace(
        schema,
        tables=tuple(
            replace(t, **changes) if t.name == table else t for t in schema.tables
        ),
    )


def _table(name: str, schema: g.Schema | None = None) -> g.SourceTable:
    return next(t for t in (schema or wwi_schema()).tables if t.name == name)


# -- what a schema gives -----------------------------------------------------------


def test_the_wwi_schema_gives_the_project_the_chat_tests_serve() -> None:
    generated = g.generate(wwi_schema(), ask=wwi_model())
    assert yaml.safe_load(generated.render()) == yaml.safe_load(wwi_generated())
    assert generated.files() == {g.GENERATED: generated.render()}


def test_a_feature_group_is_a_dataset_bound_to_its_version(
    wwi: dict[str, dict[str, Any]],
) -> None:
    assert set(wwi) == {t.name for t in wwi_schema().tables}
    lines = wwi[LINES]
    assert lines["source"] == "ref('sales_order_lines')"
    assert lines["meta"]["hopsworks"] == {
        "feature_group": "sales_order_lines",
        "version": 1,
    }
    assert lines["label"] == "Order Line"
    assert lines["primary_key"] == ["order_line_id"]
    # The layer reads a dataset's columns from its feature group.
    assert "columns" not in lines


def test_a_feature_group_of_another_store_names_it() -> None:
    schema = _with("sales_cities", wwi_schema(), feature_store="geo_featurestore")
    assert _datasets(g.generate(schema))["sales_cities"]["meta"]["hopsworks"] == {
        "feature_group": "sales_cities",
        "version": 1,
        "feature_store": "geo_featurestore",
    }


def test_a_foreign_key_is_a_relationship_to_the_dataset_it_points_at(
    wwi: dict[str, dict[str, Any]],
) -> None:
    assert wwi[LINES]["relationships"] == [
        {
            # `order`, the key's own word, is a keyword.
            "name": "sales_orders",
            "target": "sales_orders",
            "key": [{"name": "order_id", "expr": "order_id"}],
        },
        {
            "name": "product",
            "target": "sales_products",
            "key": [{"name": "product_id", "expr": "product_id"}],
        },
    ]
    assert wwi["sales_customers"]["relationships"][0]["target"] == "sales_cities"
    assert "relationships" not in wwi["sales_products"]


def test_a_relationships_key_is_named_as_its_target_has_it() -> None:
    orders = _table("sales_orders")
    schema = replace(
        _with(
            "sales_orders",
            wwi_schema(),
            columns=(*orders.columns, C("Bill To", "int")),
        ),
        joins=(
            g.Join("sales_orders", "Bill To", "sales_customers", "customer_id"),
            g.Join("sales_orders", "salesperson", "sales_customers", "name"),
            g.Join("sales_orders", "gone", "sales_customers", "customer_id"),
            g.Join("sales_orders", "order_id", "sales_orders", "order_id"),
        ),
    )
    generated = g.generate(schema)

    assert _datasets(generated)["sales_orders"]["relationships"] == [
        {
            "name": "bill_to",
            "target": "sales_customers",
            "key": [{"name": "customer_id", "expr": '"Bill To"'}],
        }
    ]
    report = "\n".join(generated.report)
    for why in (
        "join sales_orders.salesperson to sales_customers left out: "
        "sales_customers.name is not the key of sales_customers",
        "join sales_orders.gone to sales_customers left out: the column is gone",
        "join sales_orders.order_id to sales_orders left out: a table that joins "
        "itself",
    ):
        assert why in report


def test_a_metric_is_an_aggregate_calculation(wwi: dict[str, dict[str, Any]]) -> None:
    assert _exprs(wwi[LINES]) == {
        "order_line_count": "COUNT(DISTINCT order_line_id)",
        "revenue": "SUM(quantity * unit_price)",
        "units": "SUM(quantity)",
        "average_unit_price": ("CAST(AGG(revenue) AS DOUBLE) / NULLIF(AGG(units), 0)"),
    }
    # Every table with a key counts it; nothing is summed but what the model
    # proposed.
    assert _exprs(wwi["sales_orders"]) == {
        "order_count": "COUNT(DISTINCT order_id)",
    }
    assert _exprs(wwi["sales_products"]) == {
        "product_count": "COUNT(DISTINCT product_id)"
    }


def test_a_metric_says_what_it_measures(wwi: dict[str, dict[str, Any]]) -> None:
    [count] = wwi["sales_products"]["calculations"]
    assert count == {
        "name": "product_count",
        "label": "Product count",
        "description": "The number of distinct product_id values of sales_products.",
        "expr": "COUNT(DISTINCT product_id)",
    }


def test_without_a_model_the_project_still_counts_every_key() -> None:
    assert g.generate(wwi_schema()).metric_names() == [
        "sales_cities.city_count",
        "sales_crm_accounts.account_count",
        "sales_customers.customer_count",
        "sales_order_lines.order_line_count",
        "sales_orders.order_count",
        "sales_products.product_count",
        "sales_state_provinces.state_province_count",
    ]


# -- what the model proposes ----------------------------------------------------------


def test_a_proposal_that_reads_as_a_metric_made_before_is_left_out() -> None:
    model = wwi_model()
    model.tables["sales_orders"] = g.TableProposal(
        measures=[
            measure("order_count", "count", "order_id"),
            measure("orders", "count_distinct", "(sales_orders.order_id)"),
            measure("placed", "count", "ORDER_ID"),
        ],
        time=None,
        time_reason=None,
    )
    lines = model.tables[LINES]
    lines.measures.append(measure("line_amount", "sum", "(unit_price*quantity)"))
    assert model.metrics is not None
    model.metrics.metrics.append(
        model.metrics.metrics[0].model_copy(update={"name": "unit_revenue"})
    )

    generated = g.generate(wwi_schema(), ask=model)

    found = _datasets(generated)
    assert set(_exprs(found["sales_orders"])) == {"order_count"}
    assert set(_exprs(found[LINES])) == {
        "order_line_count",
        "revenue",
        "units",
        "average_unit_price",
    }
    for line in (
        "metric sales_orders.orders left out: it reads as order_count does",
        "metric sales_orders.placed left out: it reads as order_count does",
        f"metric {LINES}.line_amount left out: it reads as revenue does",
        f"metric {LINES}.unit_revenue left out: it reads as average_unit_price does",
    ):
        assert line in generated.report


def test_a_count_of_the_key_of_a_feature_group_with_an_event_time_is_kept() -> None:
    """A feature group with an event time repeats its key over time, so a
    count of the key counts each row and is no distinct count of it."""
    model = wwi_model()
    model.tables["sales_orders"] = g.TableProposal(
        measures=[
            measure("order_count", "count", "order_id"),
            measure("orders", "count_distinct", "(sales_orders.order_id)"),
            measure("placed", "count", "ORDER_ID"),
        ],
        time=None,
        time_reason=None,
    )
    timed = _with("sales_orders", wwi_schema(), event_time="order_date")

    generated = g.generate(timed, ask=model)

    assert _exprs(_datasets(generated)["sales_orders"]) == {
        "order_count": "COUNT(DISTINCT order_id)",
        "number_of_order_count": "COUNT(order_id)",
    }
    for line in (
        "metric sales_orders.orders left out: it reads as order_count does",
        "metric sales_orders.placed left out: it reads as number_of_order_count does",
    ):
        assert line in generated.report


def _cross(name: str, kind: str, **fields: Any) -> g.ProposedMetric:
    values: dict[str, Any] = {
        "name": name,
        "label": name.capitalize(),
        "description": f"The {name}.",
        "kind": kind,
        "numerator": None,
        "denominator": None,
        "expr": None,
        "metrics": [],
    }
    return g.ProposedMetric(**{**values, **fields})


def test_a_ratio_or_derived_metric_reads_metrics_of_one_dataset() -> None:
    model = wwi_model()
    reads = [f"{LINES}.revenue", f"{LINES}.units"]
    model.metrics = g.MetricProposals(
        metrics=[
            _cross("margin", "derived", expr="(revenue - units) / 2", metrics=reads),
            _cross("price", "derived", expr="100 * revenue / units", metrics=reads),
            _cross("bad", "ratio", numerator=reads[0], denominator=f"{LINES}.profit"),
            _cross(
                "per_order",
                "ratio",
                numerator=reads[0],
                denominator="sales_orders.order_count",
            ),
            _cross("sql", "derived", expr="abs(revenue)", metrics=reads[:1]),
            _cross("itself", "ratio", numerator=reads[0], denominator=reads[0]),
        ]
    )

    generated = g.generate(wwi_schema(), ask=model)

    found = _exprs(_datasets(generated)[LINES])
    assert found["margin"] == "CAST(AGG(revenue) - AGG(units) AS DOUBLE) / 2"
    assert found["price"] == (
        "CAST(100 * AGG(revenue) AS DOUBLE) / NULLIF(AGG(units), 0)"
    )
    assert set(found) & {"bad", "per_order", "sql", "itself"} == set()
    assert (
        "metric per_order left out: it is not a ratio of the metrics of one table"
        in generated.report
    )


def test_an_expression_reads_readable_columns_of_its_own_table() -> None:
    table = g.SourceTable(
        "events",
        2,
        (
            C("event_id", "bigint"),
            C("payload", "json"),
            C("happened", "timestamp(0) with time zone"),
            C("flag", "boolean"),
            C("amount", "decimal(18,4)"),
            C("value", "double"),
            C("note", "varchar(500)"),
        ),
        primary_key=("event_id",),
    )

    def made(expr: str, agg: str = "sum") -> tuple[str, tuple[str, ...]] | str:
        return g.measure_expression(expr, agg, table, keys=("event_id",))

    assert made("amount * 2") == ("amount * 2", ("amount",))
    assert made("amount / event_id", "max") == (
        "CAST(amount AS DOUBLE) / NULLIF(event_id, 0)",
        ("amount", "event_id"),
    )
    assert made("events.VALUE") == ('"value"', ("value",))
    assert made("happened", "max") == ("happened", ("happened",))
    assert made("CASE WHEN flag THEN 1 ELSE 0 END", "count") == (
        "CASE WHEN flag THEN 1 ELSE 0 END",
        ("flag",),
    )
    for expr, agg, why in (
        ("amount", "median", "no aggregation 'median'"),
        ("event_id", "sum", "a sum over the key event_id"),
        ("flag", "sum", "a sum over flag, of type boolean"),
        ("note", "average", "a average over note, of type varchar(500)"),
        ("note", "max", "a max over note, of type varchar(500)"),
        ("payload", "count", "'payload' reads payload, of type json"),
        ("gone", "sum", "'gone' reads gone, which events does not have"),
        ("orders.amount", "sum", "'orders.amount' reads another table"),
        ("(SELECT 1)", "sum", "'(SELECT 1)' is not a row-level expression"),
        ("SUM(amount)", "sum", "'SUM(amount)' is not a row-level expression"),
        ("AGG(amount)", "sum", "'AGG(amount)' is not a row-level expression"),
        ("amount +", "sum", "'amount +' does not parse"),
        ("1", "count", "a count of '1' reads no column"),
    ):
        assert made(expr, agg) == why


def test_an_expression_the_compiler_could_not_take_is_left_out() -> None:
    table = _table(LINES)
    long = " + ".join(["quantity"] * g.MAX_EXPRESSION_NODES)
    refused = g.measure_expression(long, "sum", table)
    assert isinstance(refused, str) and "more than 500" in refused
    assert g.derived_expression(long, ["quantity"]) is None


# -- the date metrics are reported by -------------------------------------------------------


def test_the_event_time_is_the_time_among_several_dates() -> None:
    orders = _table("sales_orders")
    schema = _with(
        "sales_orders",
        wwi_schema(),
        event_time="shipped",
        columns=(*orders.columns, C("shipped", "timestamp(6)", "Shipped At")),
    )
    generated = g.generate(schema, ask=FakeModel())

    found = _datasets(generated)["sales_orders"]
    assert found["meta"]["ontology"] == {
        "proposed": True,
        "time": "shipped",
        "time_reason": "it is the feature group's event time",
    }
    # It is a name, and no calculation stands for it.
    assert set(_exprs(found)) == {"order_count"}
    assert generated.reported_by() == {
        "sales_customers": "account_opened",
        # A dataset without a date of its own is reported by its parent's.
        LINES: "sales_orders.order_date",
        "sales_orders": "shipped",
    }


def test_the_model_chooses_between_dates_and_the_file_records_why() -> None:
    lines = _table(LINES)
    shipments = g.SourceTable(
        "sales_shipments",
        1,
        (C("shipment_id", "int"), C("shipped_on", "date", "Shipped On")),
        primary_key=("shipment_id",),
        term="Shipment",
    )
    schema = _with(
        LINES, wwi_schema(), columns=(*lines.columns, C("shipment_id", "int"))
    )
    schema = g.Schema(
        (*schema.tables, shipments),
        (
            *schema.joins,
            g.Join(LINES, "shipment_id", "sales_shipments", "shipment_id"),
        ),
    )
    model = wwi_model()
    reason = "Revenue is booked when a line ships."
    model.tables[LINES] = model.tables[LINES].model_copy(
        update={"time": "shipment.shipped_on", "time_reason": reason}
    )

    generated = g.generate(schema, ask=model)
    found = _datasets(generated)[LINES]

    assert found["meta"]["ontology"] == {
        "proposed": True,
        "time": "shipment.shipped_on",
        "time_reason": reason,
    }
    assert f"{LINES} is reported by shipment.shipped_on: {reason}" in generated.report

    # The choice is kept, and the model not asked for it again.
    again = FakeModel()
    kept = g.generate(schema, ask=again, previous=g.Previous.parse(generated.render()))
    assert again.asked == []
    assert kept.render() == generated.render()


# -- names ----------------------------------------------------------------------------------------


def test_names_are_ones_the_layer_accepts_and_no_one_else_has() -> None:
    tables = (
        g.SourceTable(
            "2024 Sales",
            3,
            (C("id", "int"), C("value", "double", "Value")),
            primary_key=("id",),
        ),
        g.SourceTable(
            "refunds", 1, (C("id", "int"), C("value", "double")), primary_key=("id",)
        ),
        g.SourceTable("by_day", 1, (C("id", "int"),), primary_key=("id",)),
    )
    taken = g.reserved(
        {
            "models/mine.yml": (
                "knowledge:\n  datasets:\n"
                "    - {name: refunds, source: \"ref('other')\"}\n"
                "    - name: f_2024_sales\n"
                "      calculations: [{name: f_2024_sales_count, expr: COUNT(*)}]\n"
                "  constellations: [{name: sales}]\n"
            ),
            "models/drafted/broken.yml": "knowledge: [",
            "reports/by_day.sql": "",
        }
    )

    generated = g.generate(g.Schema(tables), reserved_names=taken)
    found = _datasets(generated)

    # Another file has a dataset refunds and a saved query by_day.
    assert set(found) == {"f_2024_sales", "refunds_v1", "by_day_v1"}
    assert taken.tables == {"refunds", "sales", "by_day"}
    # A drafted metric of the dataset keeps its name.
    assert set(_exprs(found["f_2024_sales"])) == {"distinct_f_2024_sales_count"}
    for name, dataset in found.items():
        assert valid_name(name)
        assert all(valid_name(c["name"]) for c in dataset["calculations"])


def test_a_metric_never_takes_a_features_name() -> None:
    model = FakeModel(
        tables={
            "sales_products": g.TableProposal(
                measures=[measure("stock_on_hand", "sum", "stock_on_hand")],
                time=None,
                time_reason=None,
            )
        }
    )
    found = _datasets(g.generate(wwi_schema(), ask=model))["sales_products"]
    assert _exprs(found)["total_stock_on_hand"] == "SUM(stock_on_hand)"


def test_two_metrics_of_one_name_are_told_apart_without_their_tables() -> None:
    model = wwi_model()
    model.tables[LINES].measures.append(measure("revenue", "average", "unit_price"))
    model.tables[LINES].measures.append(measure("revenue", "average", "quantity"))

    found = _exprs(_datasets(g.generate(wwi_schema(), ask=model))[LINES])

    assert found["revenue"] == "SUM(quantity * unit_price)"
    assert found["average_revenue"] == "AVG(unit_price)"
    assert found["average_revenue_2"] == "AVG(quantity)"


# -- what a stored file defined ------------------------------------------------------------------------


def test_what_the_previous_file_defined_stays_and_the_model_is_not_asked_again() -> (
    None
):
    first = g.generate(wwi_schema(), ask=wwi_model())
    again = FakeModel()

    second = g.generate(
        wwi_schema(), ask=again, previous=g.Previous.parse(first.render())
    )

    assert again.asked == []
    assert second.render() == first.render()


def test_a_feature_group_added_since_takes_no_name_a_kept_dataset_had() -> None:
    first = g.generate(wwi_schema(), ask=wwi_model())
    cities = _table("sales_cities")
    # A second mount of sales_cities, without a column; it sorts first.
    renamed = replace(
        cities,
        name="cities_renamed",
        columns=tuple(c for c in cities.columns if c.name != "state_province_id"),
    )
    schema = replace(wwi_schema(), tables=(renamed, *wwi_schema().tables))

    second = g.generate(
        schema, ask=wwi_model(), previous=g.Previous.parse(first.render())
    )

    found = _datasets(second)
    assert {name: found[name] for name in _datasets(first)} == _datasets(first)
    assert set(_exprs(found["cities_renamed"])) == {"city_count"}


def test_a_stored_metric_of_a_feature_that_is_gone_is_left_out() -> None:
    first = g.generate(wwi_schema(), ask=wwi_model())
    lines = _table(LINES)
    schema = _with(
        LINES,
        wwi_schema(),
        columns=tuple(c for c in lines.columns if c.name != "unit_price"),
    )
    second = g.generate(
        schema, ask=FakeModel(), previous=g.Previous.parse(first.render())
    )
    assert set(_exprs(_datasets(second)[LINES])) == {
        "order_line_count",
        "units",
    }
    assert any(
        f"metric {LINES}.average_unit_price left out" in x for x in second.report
    )


def _versions(*versions: int) -> g.Schema:
    """``sales_orders`` in ``versions``, the last with a ``channel``, each
    joined to the customers of its own version's rows."""
    orders = _table("sales_orders")
    channel = C("channel", "string", "Channel")
    tables = [
        replace(orders, version=v, columns=(*orders.columns, channel))
        if v == versions[-1]
        else replace(orders, version=v)
        for v in versions
    ]
    joins = [j for j in wwi_schema().joins if j.table != "sales_orders"]
    joins += [
        g.Join("sales_orders", "customer_id", "sales_customers", "customer_id", v, 1)
        for v in versions
    ]
    others = [t for t in wwi_schema().tables if t.name != "sales_orders"]
    return g.Schema((*others, *tables), tuple(joins))


def _versions_of(generated: g.Generated) -> dict[str, int]:
    """The version of ``sales_orders`` each dataset over it reads, by name."""
    return {
        name: dataset["meta"]["hopsworks"]["version"]
        for name, dataset in _datasets(generated).items()
        if dataset["meta"]["hopsworks"]["feature_group"] == "sales_orders"
    }


def test_the_newest_version_takes_the_plain_name_and_each_its_own_joins() -> None:
    generated = g.generate(_versions(1, 2), ask=wwi_model())

    assert _versions_of(generated) == {"sales_orders": 2, "sales_orders_v1": 1}
    found = _datasets(generated)
    for name in ("sales_orders", "sales_orders_v1"):
        assert [r["target"] for r in found[name]["relationships"]] == [
            "sales_customers"
        ]
    # The order lines' join names no version: it reads the newest.
    assert found[LINES]["relationships"][0]["target"] == "sales_orders"


def test_a_dataset_keeps_its_name_when_another_version_comes_or_goes() -> None:
    first = g.generate(_versions(1), ask=wwi_model())
    assert _versions_of(first) == {"sales_orders": 1}

    added = g.generate(
        _versions(1, 2), ask=wwi_model(), previous=g.Previous.parse(first.render())
    )
    assert _versions_of(added) == {"sales_orders": 1, "sales_orders_v2": 2}
    assert _exprs(_datasets(added)["sales_orders"]) == _exprs(
        _datasets(first)["sales_orders"]
    )

    without_first = g.generate(
        _versions(2), ask=FakeModel(), previous=g.Previous.parse(added.render())
    )
    assert _versions_of(without_first) == {"sales_orders_v2": 2}
    assert _exprs(_datasets(without_first)["sales_orders_v2"]) == _exprs(
        _datasets(added)["sales_orders_v2"]
    )


def test_a_version_that_replaces_the_one_the_file_read_keeps_its_dataset() -> None:
    first = g.generate(_versions(1), ask=wwi_model())
    again = FakeModel()

    second = g.generate(
        _versions(3), ask=again, previous=g.Previous.parse(first.render())
    )

    assert _versions_of(second) == {"sales_orders": 3}
    assert _exprs(_datasets(second)["sales_orders"]) == _exprs(
        _datasets(first)["sales_orders"]
    )
    assert again.asked == []


def test_each_version_finds_its_own_previous_dataset() -> None:
    previous = g.Previous.parse(g.generate(_versions(1, 2), ask=wwi_model()).render())

    assert {
        key: dataset["name"]
        for key, dataset in previous.datasets.items()
        if key[1] == "sales_orders"
    } == {
        (None, "sales_orders", 1): "sales_orders_v1",
        (None, "sales_orders", 2): "sales_orders",
    }


@pytest.mark.parametrize("text", [None, "", "knowledge: [", "a: 1", "knowledge: 3"])
def test_a_file_that_is_no_generated_one_defined_nothing(text: str | None) -> None:
    assert g.Previous.parse(text).datasets == {}


# -- the certified questions ------------------------------------------------------------------------------


def _question(name: str, *metrics: str, **more: Any) -> Suggestion:
    more.setdefault("table", LINES)
    return Suggestion(name, f"{name}?", metrics, certified=True, **more)


def test_a_certified_question_is_carried_as_a_saved_query_file() -> None:
    generated = g.generate(
        wwi_schema(),
        ask=wwi_model(),
        saved_queries=[
            _question("by_category", "revenue", group_by=("product.category",)),
            _question("by_profit", "profit"),
            _question("sales_orders", "revenue"),
            _question("mine", "revenue"),
        ],
        reserved_names=g.Reserved(tables={"mine"}),
        system="wwi",
    )

    files = generated.files()
    assert list(files) == [g.GENERATED, "models/saved/by_category.sql"]
    header, sql = files["models/saved/by_category.sql"].splitlines()
    assert "label='by_category?'" in header and "'system': 'wwi'" in header
    assert sql == (
        "SELECT product.category AS category, AGG(revenue) AS revenue "
        f"FROM {LINES} GROUP BY 1"
    )
    assert [line for line in generated.report if line.startswith("saved query")] == [
        f"saved query by_profit left out: {LINES} has no metric profit",
        "saved query sales_orders left out: its name is taken",
        "saved query mine left out: its name is taken",
    ]


# -- what the layer refuses ---------------------------------------------------------------------------------


@pytest.fixture
def carried() -> g.Generated:
    return g.generate(
        wwi_schema(),
        ask=wwi_model(),
        saved_queries=[
            _question("by_status", "units", group_by=("sales_orders.status",)),
            _question("by_month", "units", group_by=("sales_orders.order_date:month",)),
            _question("price", "average_unit_price"),
            _question("by_product", "units", where=("product.category = 'A'",)),
            _question("orders", "order_count", table="sales_orders"),
        ],
    )


def _saved(generated: g.Generated) -> set[str]:
    return {question.name for question, _ in generated.saved_queries}


def test_a_refused_dataset_goes_with_what_reaches_it(carried: g.Generated) -> None:
    assert carried.drop("dataset:sales_orders", "RELATION: no feature group")

    found = _datasets(carried)
    assert "sales_orders" not in found
    assert [r["name"] for r in found[LINES]["relationships"]] == ["product"]
    # Its date was the order's.
    assert found[LINES]["meta"]["ontology"] == {"proposed": True}
    assert LINES not in carried.reported_by()
    assert _saved(carried) == {"price", "by_product"}
    assert "dataset sales_orders left out: RELATION: no feature group" in carried.report


def test_a_refused_metric_goes_with_what_reads_it(carried: g.Generated) -> None:
    assert carried.drop(f"calculation:{LINES}.revenue", "EXPR: no")
    assert set(_exprs(_datasets(carried)[LINES])) == {
        "order_line_count",
        "units",
    }
    assert "price" not in _saved(carried)
    assert f"metric {LINES}.average_unit_price left out: it reads {LINES}.revenue" in (
        carried.report
    )


def test_a_refused_relationship_goes_with_the_paths_over_it(
    carried: g.Generated,
) -> None:
    assert carried.drop(f"relationship:{LINES}.product", "REFERENCE: no")
    assert [r["name"] for r in _datasets(carried)[LINES]["relationships"]] == [
        "sales_orders"
    ]
    assert "by_product" not in _saved(carried) and "by_status" in _saved(carried)


def test_a_refused_saved_query_goes_alone(carried: g.Generated) -> None:
    before = _datasets(carried)
    assert carried.drop("saved_query:by_month", "SAVED_QUERY: no")
    assert "by_month" not in _saved(carried)
    assert "models/saved/by_month.sql" not in carried.files()
    assert _datasets(carried) == before


@pytest.mark.parametrize(
    "element",
    [
        "metric:sales.paid",
        "dataset:gone",
        "calculation:gone.revenue",
        f"calculation:{LINES}.gone",
        f"relationship:{LINES}.gone",
        "saved_query:gone",
        "entity:customer",
        "",
    ],
)
def test_an_element_the_generator_did_not_write_drops_nothing(
    carried: g.Generated, element: str
) -> None:
    before = carried.files()
    assert not carried.drop(element, "no")
    assert carried.files() == before


# -- the schema ------------------------------------------------------------------------------------------------


def test_the_schema_is_read_from_the_graph() -> None:
    from auto_ontology.dal.tests.builders import Ontology
    from auto_ontology.hopsworks.tests.fakes import STORE

    schema = wwi_schema()
    build_graph(Ontology(), schema, STORE, pii=[("sales_customers", "name")])

    read = g.read_schema(STORE, {"sales_orders": "order_date"})

    assert {(j.table_version, j.target_version) for j in read.joins} == {(1, 1)}
    assert {
        replace(j, table_version=None, target_version=None) for j in read.joins
    } == set(schema.joins)
    found = {t.name: t for t in read.tables}
    assert found["sales_orders"].event_time == "order_date"
    assert found["sales_orders"].primary_key == ("order_id",)
    assert found["sales_orders"].term == "Sales Order"
    assert found["sales_customers"].column("name") == C(
        "name", "string", "Customer Name"
    ), "a column tagged PII is read like any other"
    assert found["sales_orders"].column("status") == C(
        "status", "string", "Status", samples=("Delivered",)
    )
    assert found["sales_orders"].column("order_date") == C(
        "order_date", "date", "Order Date", "When it was ordered."
    )
    expected = g.generate(
        _with("sales_orders", schema, event_time="order_date"), ask=wwi_model()
    )
    assert g.generate(read, ask=wwi_model()).render() == expected.render()


def test_a_tagged_columns_stale_samples_never_reach_the_proposal() -> None:
    from auto_ontology.dal.tests.builders import Ontology
    from auto_ontology.hopsworks.tests.fakes import STORE

    build_graph(Ontology(), wwi_schema(), STORE, pii=[("sales_orders", "status")])

    orders = {t.name: t for t in g.read_schema(STORE).tables}["sales_orders"]
    prompt = g.table_prompt(orders, orders.columns, [])[1].content

    assert orders.column("status") == C("status", "string", "Status")
    assert "- status (string) Status" in prompt
    assert "Delivered" not in prompt


def test_a_documents_description_of_a_column_or_table_is_the_layers() -> None:
    from auto_ontology.dal import documents
    from auto_ontology.dal.tests.builders import Ontology
    from auto_ontology.documents.items import Citation, DescriptionItem, Extraction
    from auto_ontology.documents.writes import DocumentInfo, build
    from auto_ontology.hopsworks.tests.fakes import STORE
    from auto_ontology.store import cypher

    schema = wwi_schema()
    build_graph(Ontology(), schema, STORE)
    ids = {
        (row["table"], row["column"]): (row["table_id"], row["id"])
        for row in cypher.read(
            "MATCH (x:Table)-[:CONTAINS]->(c:Column)\n"
            "RETURN x.name AS table, x.id AS table_id, c.name AS column, c.id AS id"
        )
    }
    table_id, status = ids[("sales_orders", "status")]
    _, order_date = ids[("sales_orders", "order_date")]
    cypher.write(
        "MATCH (:Column {id: $id})-[:HAS_ATTRIBUTE]->(a:ColumnAttribute)\n"
        "SET a.certified = true",
        id=order_date,
    )
    cited = Citation("p", "q")
    extraction = Extraction(
        descriptions=[
            DescriptionItem(
                table_id, status, "sales_orders", "status", "From the handbook.", cited
            ),
            DescriptionItem(
                table_id, order_date, "sales_orders", "order_date", "Not this.", cited
            ),
            DescriptionItem(
                table_id, None, "sales_orders", None, "One row per order.", cited
            ),
        ]
    )
    info = DocumentInfo("d" * 32, "Resources/h.md", "h.md", ("glossary",), "h")
    documents.write_document(build(info, extraction, documents.snapshot()), 1)

    found = {t.name: t for t in g.read_schema(STORE).tables}["sales_orders"]

    assert found.column("status").description == "From the handbook."
    assert found.column("order_date").description == "When it was ordered."
    assert found.description == "One row per order."
