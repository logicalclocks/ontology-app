# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph mirrors the served build by reference (plan D41): what it
writes from one build's catalog, nothing for one it mirrors already, and
one generation of the app's graph per mirror."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import pytest
import yaml

from auto_ontology.dal import metrics as dal_metrics
from auto_ontology.dal.tests.builders import Ontology
from auto_ontology.hopsworks import semantic_mirror
from auto_ontology.hopsworks.semantic_generate import (
    GENERATED,
    Generated,
    Previous,
    Reserved,
    generate,
)
from auto_ontology.hopsworks.semantic_mirror import (
    NotServedYet,
    SemanticWatch,
    definitions,
    digest,
    mirror,
)
from auto_ontology.hopsworks.semantic_project import Catalog, Project
from auto_ontology.hopsworks.semantic_publish import Clock, publish
from auto_ontology.hopsworks.tests.fakes import STORE
from auto_ontology.hopsworks.tests.semantic_fakes import (
    FakeIssue,
    FakeSemanticLayerError,
    FakeSemanticProject,
    build_graph,
    serving_wwi,
    wwi_model,
    wwi_schema,
)
from auto_ontology.store import context, cypher, history
from auto_ontology.store.errors import LeaseHeldError

REVENUE = "sales_order_lines.revenue"


def make(names: Reserved, previous: Previous) -> Generated:
    return generate(
        wwi_schema(), reserved_names=names, previous=previous, ask=wwi_model()
    )


def _published() -> tuple[FakeSemanticProject, int]:
    fake = FakeSemanticProject("wwi")
    published = publish(
        Project(fake), make, Clock(lambda s: None, lambda: 0.0), system="wwi"
    )
    assert published.build is not None and published.build.id is not None
    return fake, published.build.id


def _semantic_models() -> dict[str, str]:
    return {
        row["name"]: row["model"]
        for row in cypher.read(
            "MATCH (t:Table) WHERE t.semantic_model IS NOT NULL\n"
            "RETURN t.name AS name, t.semantic_model AS model"
        )
    }


def _dimensions() -> dict[tuple[str, str], str]:
    return {
        (row["table"], row["column"]): row["dimension"]
        for row in cypher.read(
            "MATCH (t:Table)-[:CONTAINS]->(c:Column) WHERE c.dimension IS NOT NULL\n"
            "RETURN t.name AS table, c.name AS column, c.dimension AS dimension"
        )
    }


def _metrics() -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in dal_metrics.fetch_metrics()}


def _dataset(document: dict[str, Any], name: str) -> dict[str, Any]:
    return next(d for d in document["knowledge"]["datasets"] if d["name"] == name)


def _ids(columns: dict[tuple[str, str], str], *keys: tuple[str, str]) -> list[str]:
    return sorted(columns[key] for key in keys)


def _table_ids() -> dict[str, str]:
    return {
        row["name"]: row["id"]
        for row in cypher.read("MATCH (t:Table) RETURN t.name AS name, t.id AS id")
    }


def test_the_mirror_writes_what_the_served_build_defines() -> None:
    columns = build_graph(Ontology(), wwi_schema(), STORE)
    fake, build = _published()
    fake.calls.clear()

    [line] = mirror(Project(fake))

    assert line.startswith(f"mirrored build {build}: ")
    # As the process's login: a build's names are no member's.
    assert fake.gateway_calls() == [("catalog", None)]
    assert _semantic_models() == {
        table.name: table.name for table in wwi_schema().tables
    }
    assert dal_metrics.fetch_reporting_dates() == {
        "sales_customers": "account_opened",
        "sales_order_lines": "sales_orders.order_date",
        "sales_orders": "order_date",
    }
    # Every feature has the field its dataset gives it, keys among them.
    assert _dimensions() == {
        (table.name, column.name): f"{table.name}.{column.name}"
        for table in wwi_schema().tables
        for column in table.columns
    }
    metrics = _metrics()
    generated = yaml.safe_load(fake.files[GENERATED])["knowledge"]["datasets"]
    assert set(metrics) == {
        f"{dataset['name']}.{calculation['name']}"
        for dataset in generated
        for calculation in dataset["calculations"]
    }
    revenue = metrics[REVENUE]
    assert (revenue["label"], revenue["type"], revenue["origin"]) == (
        "Revenue",
        "aggregate",
        "generated",
    )
    assert revenue["build_id"] == build
    assert revenue["reads"] == sorted(
        [
            _table_ids()["sales_order_lines"],
            *_ids(
                columns,
                ("sales_order_lines", "quantity"),
                ("sales_order_lines", "unit_price"),
            ),
        ]
    )
    ratio = metrics["sales_order_lines.average_unit_price"]
    assert (ratio["type"], ratio["reads"]) == ("derived", revenue["reads"])
    [stamp] = cypher.read(
        "MATCH (m:Metric {name: $name}) RETURN m.src AS src, m.src_ref AS ref",
        name=REVENUE,
    )
    assert stamp == {"src": "semantic_layer", "ref": f"build {build}"}
    assert dal_metrics.semantic_mirror_state()["build_id"] == build


def test_a_build_that_defines_what_is_mirrored_already_only_records_its_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_graph(Ontology(), wwi_schema(), STORE)
    fake, build = _published()
    mirror(Project(fake))
    before = _metrics()
    # A feature group appears elsewhere in the project: a new build id that
    # defines the same.
    again = fake.compile()
    assert again.id != build and fake.current_build_id == again.id

    def refuse(**kwargs: Any) -> Any:
        raise AssertionError("the graph was written")

    monkeypatch.setattr(semantic_mirror, "replace_semantic_mirror", refuse)

    assert mirror(Project(fake)) == [
        f"build {again.id} defines what build {build} did: the graph mirrors it already"
    ]
    assert _metrics() == before
    assert dal_metrics.semantic_mirror_state()["build_id"] == again.id


def test_the_digest_follows_what_the_mirror_reads() -> None:
    fake = serving_wwi()
    catalog, artifact = Project(fake).catalog(), fake.get_artifact()
    first = digest(catalog, artifact)

    assert digest(Project(fake).catalog(), fake.get_artifact()) == first
    moved = {**artifact, "relations": {"sales_orders": {"featureGroupId": 99}}}
    assert digest(catalog, moved) != first
    assert digest(Catalog(catalog.tables[1:]), artifact) != first


def test_a_change_of_the_build_is_written_and_what_left_it_removed() -> None:
    build_graph(Ontology(), wwi_schema(), STORE)
    fake, _ = _published()
    mirror(Project(fake))
    first = _metrics()
    document = yaml.safe_load(fake.files[GENERATED])
    lines = _dataset(document, "sales_order_lines")
    for calculation in lines["calculations"]:
        if calculation["name"] == "revenue":
            calculation["expr"] = "SUM(quantity * unit_price * 0.9)"
    lines["calculations"] = [
        c
        for c in lines["calculations"]
        if c["name"] not in ("units", "average_unit_price")
    ]
    fake.files[GENERATED] = yaml.safe_dump(document, sort_keys=False)
    fake.files["models/mine.yml"] = (
        "knowledge:\n  datasets:\n    - name: sales_orders\n      calculations:\n"
        "        - {name: people, expr: COUNT(DISTINCT salesperson)}\n"
    )
    fake.files["models/drafted/sales_order_lines.units_sold.yml"] = (
        "knowledge:\n  datasets:\n    - name: sales_order_lines\n"
        "      calculations: [{name: units_sold, expr: SUM(quantity)}]\n"
    )
    build = fake.compile()

    mirror(Project(fake))
    second = _metrics()

    assert second[REVENUE]["fingerprint"] != first[REVENUE]["fingerprint"]
    assert second[REVENUE]["id"] == first[REVENUE]["id"]
    count = "sales_orders.order_count"
    assert second[count]["fingerprint"] == first[count]["fingerprint"]
    assert second[count]["build_id"] == build.id
    assert second["sales_orders.people"]["origin"] == "authored"
    drafted = second["sales_order_lines.units_sold"]
    assert drafted["origin"] == "drafted"
    assert len(drafted["reads"]) == 2
    assert "sales_order_lines.units" in first
    assert "sales_order_lines.units" not in second


def test_a_change_of_an_input_is_a_change_of_the_metric_that_reads_it() -> None:
    def derived(expr: str) -> str:
        catalog = Catalog.read(
            {
                "tables": [
                    {
                        "name": "orders",
                        "type": "dataset",
                        "fields": [
                            {"name": "revenue", "kind": "metric", "expr": expr},
                            {
                                "name": "half",
                                "kind": "metric",
                                "expr": "AGG(revenue) / 2",
                            },
                        ],
                    }
                ]
            }
        )
        artifact = {"relations": {"orders": {"featureGroupId": 1}}}
        found = {m.name: m for m in definitions(catalog, artifact).metrics}
        return found["orders.half"].fingerprint

    assert derived("SUM(a)") == derived("SUM(a)") != derived("SUM(b)")


def test_a_constellations_metric_reads_the_datasets_it_names() -> None:
    catalog = Catalog.read(
        {
            "tables": [
                {
                    "name": name,
                    "type": "dataset",
                    "fields": [{"name": "amount", "kind": "column"}],
                }
                for name in ("orders", "payments")
            ]
            + [
                {
                    "name": "sales",
                    "type": "constellation",
                    "fields": [
                        {
                            "name": "paid",
                            "kind": "metric",
                            "expr": "SUM(payments.amount)",
                        },
                        {
                            "name": "unpaid",
                            "kind": "metric",
                            "expr": "SUM(orders.amount) - AGG(paid)",
                        },
                    ],
                }
            ]
        }
    )
    artifact = {
        "relations": {
            "orders": {"featureGroupId": 1},
            "payments": {"featureGroupId": 2},
        },
        "fragments": {"models/sales.yml.json": "not json"},
    }

    found = {m.name: m for m in definitions(catalog, artifact).metrics}

    assert found["sales.paid"].reads == ((2, None), (2, "amount"))
    assert found["sales.unpaid"].reads == (
        (1, None),
        (1, "amount"),
        (2, None),
        (2, "amount"),
    )
    assert (found["sales.unpaid"].type, found["sales.paid"].origin) == (
        "derived",
        "authored",
    )


def test_the_generated_dataset_is_the_one_over_a_feature_group_two_read() -> None:
    catalog = Catalog.read(
        {
            "tables": [
                {
                    "name": name,
                    "type": "dataset",
                    "fields": [{"name": "status", "kind": "column"}],
                }
                for name in ("a_copy", "orders")
            ]
        }
    )
    artifact = {
        "relations": {
            "a_copy": {"featureGroupId": 1},
            "orders": {"featureGroupId": 1},
        },
        "fragments": {
            f"{GENERATED}.json": (
                '{"datasets": [{"name": "orders", "source": "ref(\'orders\')"}]}'
            ),
        },
    }
    found = definitions(catalog, artifact)
    assert found.semantic_models == {1: "orders"}
    assert found.dimensions == {(1, "status"): "orders.status"}


def test_a_feature_group_that_leaves_the_build_leaves_the_graph() -> None:
    build_graph(Ontology(), wwi_schema(), STORE)
    fake, _ = _published()
    mirror(Project(fake))
    document = yaml.safe_load(fake.files[GENERATED])
    document["knowledge"]["datasets"].remove(_dataset(document, "sales_crm_accounts"))
    fake.files[GENERATED] = yaml.safe_dump(document, sort_keys=False)
    fake.compile()

    mirror(Project(fake))

    assert "sales_crm_accounts" not in _semantic_models()
    assert not [key for key in _dimensions() if key[0] == "sales_crm_accounts"]
    assert "sales_crm_accounts.account_count" not in _metrics()


def test_the_catalog_of_an_older_build_is_not_mirrored_as_the_new_one() -> None:
    fake, build = _published()
    # Build ids say nothing of order: a compile can reuse an earlier build.
    for told in (build + 1, build - 1):
        with pytest.raises(NotServedYet):
            mirror(Project(fake), told)

    written: list[str] = []

    @contextmanager
    def write() -> Iterator[None]:
        written.append("write")
        yield

    watch = SemanticWatch(lambda: Project(fake), write, seconds=0)
    newer = fake.compile()
    catalog = fake.catalog
    fake.catalog = lambda **_: {**catalog(), "buildId": build}  # type: ignore[method-assign]
    assert watch.check() == []
    # The next look tries the same build again.
    fake.catalog = catalog  # type: ignore[method-assign]
    assert watch.check()[0].startswith(f"mirrored build {newer.id}")
    assert written == ["write", "write"]


def test_the_app_mirrors_a_new_served_build_in_one_generation(app_graph: Any) -> None:
    with app_graph.seed():
        build_graph(Ontology(), wwi_schema(), STORE)
    fake, build = _published()
    store = app_graph.lineage.store
    seeded = history.head(store).generation
    watch = SemanticWatch(
        lambda: Project(fake), lambda: context.writing(app_graph.service), seconds=0
    )

    [line] = watch.check()

    assert line.startswith(f"mirrored build {build}: ")
    assert history.head(store).generation == seeded + 1
    with context.reading(app_graph.service):
        assert REVENUE in _metrics()
    # The same build again is not even looked at; a new build that defines
    # the same is looked at and writes only its id.
    assert watch.check() == []
    with context.reading(app_graph.service):
        before = _metrics()
    again = fake.compile()
    assert watch.check()[0].endswith("the graph mirrors it already")
    assert history.head(store).generation == seeded + 2
    with context.reading(app_graph.service):
        assert _metrics() == before
        assert dal_metrics.semantic_mirror_state()["build_id"] == again.id


def test_the_app_tries_again_when_the_project_cannot_be_read() -> None:
    calls: list[str] = []

    def unreachable() -> Project | None:
        calls.append("open")
        raise ConnectionError("no route to the gateway")

    watch = SemanticWatch(unreachable, lambda: None, seconds=0)

    assert watch.check() == [] and watch.check() == []
    assert calls == ["open", "open"]


def _without_a_valid_build(rule: str) -> FakeSemanticProject:
    """A project whose one build is INVALID with ``rule``, which the gateway
    then refuses to serve."""
    fake = FakeSemanticProject(
        check=lambda files: [FakeIssue("ERROR", rule, "found by the compile")]
    )
    fake._build()

    def serving() -> Any:
        raise FakeSemanticLayerError(
            409, "no valid build", error_code="SEMANTIC_LAYER_NO_VALID_BUILD"
        )

    fake.serving = serving  # type: ignore[method-assign]
    return fake


def test_a_new_project_with_only_its_empty_build_is_logged_once_without_a_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Finding F6: the backend compiles a project when it is created, so its
    first build is INVALID without definitions until the first is saved."""
    fake = _without_a_valid_build("NO_DEFINITIONS")
    watch = SemanticWatch(lambda: Project(fake), lambda: None, seconds=0)

    with caplog.at_level(logging.DEBUG, logger="auto_ontology.hopsworks"):
        assert watch.check() == [] and watch.check() == []

    found = [r for r in caplog.records if r.name.endswith("semantic_mirror")]
    assert [(r.levelno, r.exc_info) for r in found] == [(logging.INFO, None)]
    assert "no valid build yet" in found[0].getMessage()


def test_any_other_build_the_gateway_will_not_serve_is_logged_as_a_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = _without_a_valid_build("EXPR")
    watch = SemanticWatch(lambda: Project(fake), lambda: None, seconds=0)

    with caplog.at_level(logging.INFO, logger="auto_ontology.hopsworks"):
        assert watch.check() == []

    [record] = [r for r in caplog.records if r.name.endswith("semantic_mirror")]
    assert record.levelno == logging.ERROR and record.exc_info is not None


def test_a_terms_metrics_and_dimensions_are_those_over_its_tables() -> None:
    """``GET /api/terms/{id}/metrics`` and the Terms list's ``metric_counts``:
    a metric counts for a Term when it reads one of the Term's tables or one
    of their columns, and a dimension is a column of them with a field."""
    build_graph(Ontology(), wwi_schema(), STORE)
    fake, _ = _published()
    mirror(Project(fake))
    [lines] = cypher.read(
        "MATCH (t:Table {name: 'sales_order_lines'})-[:REPRESENTS]->(term:Term)\n"
        "RETURN term.id AS id"
    )
    reading = sorted(
        name
        for name, metric in _metrics().items()
        if set(metric["reads"])
        & {
            _table_ids()["sales_order_lines"],
            *(
                row["id"]
                for row in cypher.read(
                    "MATCH (:Table {name: 'sales_order_lines'})-[:CONTAINS]->(c)\n"
                    "RETURN c.id AS id"
                )
            ),
        }
    )

    found = dal_metrics.fetch_term_metrics(lines["id"])

    assert REVENUE in reading
    assert [m["name"] for m in found["metrics"]] == reading
    revenue = next(m for m in found["metrics"] if m["name"] == REVENUE)
    assert (revenue["type"], revenue["origin"]) == ("aggregate", "generated")
    assert {(d["column_name"], d["dimension"]) for d in found["dimensions"]} == {
        (column, dimension)
        for (table, column), dimension in _dimensions().items()
        if table == "sales_order_lines"
    }
    assert {d["table_name"] for d in found["dimensions"]} == {"sales_order_lines"}
    assert dal_metrics.fetch_metric_counts([lines["id"], "no-such-term"]) == [
        {"term_id": lines["id"], "count": len(reading)}
    ]
    assert dal_metrics.fetch_term_metrics("no-such-term") == {
        "metrics": [],
        "dimensions": [],
    }


def test_a_build_published_while_a_job_holds_the_writer_is_logged_without_a_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The compile that published the build holds the writer until it ends
    and mirrors the build itself; the app's next look finds it mirrored."""
    fake, build = _published()

    @contextmanager
    def held() -> Iterator[None]:
        raise LeaseHeldError("pipeline", "compile#1", datetime(2026, 12, 1), 30.0)
        yield

    watch = SemanticWatch(lambda: Project(fake), held, seconds=0)

    with caplog.at_level(logging.DEBUG, logger="auto_ontology.hopsworks"):
        assert watch.check() == [] and watch.check() == []

    found = [r for r in caplog.records if r.name.endswith("semantic_mirror")]
    assert [(r.levelno, r.exc_info) for r in found] == [(logging.INFO, None)] * 2
    assert f"build {build} waits for the writer" in found[0].getMessage()


def test_what_each_metric_of_one_aggregate_computes_is_read_from_the_catalog() -> None:
    """A drafted metric is refused when a served one computes it already,
    spelled with other spaces, quotes or case; a filtered one, or one over
    other metrics, computes something else."""
    fake = serving_wwi(
        files={
            "models/mine.yml": (
                "knowledge:\n  datasets:\n    - name: sales_orders\n"
                "      calculations:\n"
                "        - {name: done, expr: \"COUNT(*) FILTER (WHERE status = 'x')\"}\n"
                "        - {name: placed, expr: COUNT(*)}\n"
            )
        }
    )
    computed = semantic_mirror.computed_metrics(Project(fake).catalog())

    of = semantic_mirror.computation
    assert {
        key: name for key, name in computed.items() if key[0].startswith("sales_order")
    } == {
        of("sales_orders", "count_distinct", "order_id"): "sales_orders.order_count",
        of("sales_orders", "count", "*"): "sales_orders.placed",
        of(
            "sales_order_lines", "count_distinct", "order_line_id"
        ): "sales_order_lines.order_line_count",
        of("sales_order_lines", "sum", "quantity * unit_price"): REVENUE,
        of("sales_order_lines", "sum", "quantity"): "sales_order_lines.units",
    }
    assert (
        computed[
            semantic_mirror.computation(
                "Sales_Order_Lines", "SUM", '(UNIT_PRICE *"quantity")'
            )
        ]
        == REVENUE
    )
