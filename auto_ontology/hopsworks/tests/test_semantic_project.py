# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The served catalog as the app reads it, a request as it is stored, and
who each call of a semantic project is sent as."""

from __future__ import annotations

from typing import Any

import pytest

from auto_ontology.hopsworks.semantic_project import (
    MAX_HOPS,
    Build,
    Catalog,
    FileChanged,
    ProbeFailed,
    Project,
    QueryRequest,
    Refusal,
    TimeRange,
)
from auto_ontology.hopsworks.semantic_sql import probe
from auto_ontology.hopsworks.tests.semantic_fakes import (
    FakeSemanticLayerError,
    engine_failure,
    refused_query,
    serving_wwi,
)

REVENUE = probe("sales_order_lines", "revenue")


def _table(name: str, *fields: dict[str, Any], type: str = "dataset") -> dict[str, Any]:
    return {"name": name, "type": type, "fields": list(fields)}


def _column(name: str, datatype: str = "VARCHAR") -> dict[str, Any]:
    return {"name": name, "kind": "column", "datatype": datatype}


def _to(name: str, target: str) -> dict[str, Any]:
    return {"name": name, "kind": "relationship", "target": target}


def _catalog(*tables: dict[str, Any]) -> Catalog:
    return Catalog.read({"tables": list(tables), "buildId": 12, "stale": False})


# -- the catalog ------------------------------------------------------------------


def test_the_catalog_is_the_gateways_answer() -> None:
    catalog = _catalog(
        {
            **_table(
                "orders",
                _column("amount", "DOUBLE"),
                {
                    "name": "revenue",
                    "kind": "metric",
                    "label": "Revenue",
                    "description": "What was charged.",
                    "expr": "SUM(amount)",
                },
                {"name": "share", "kind": "metric", "expr": "AGG(revenue) / 2"},
            ),
            "label": "Orders",
        }
    )

    assert (catalog.build_id, catalog.stale) == (12, False)
    assert catalog.table("orders").label == "Orders"
    assert catalog.table("gone") is None and catalog.table(None) is None
    assert [(m.name, m.table, m.field, m.type) for m in catalog.metrics()] == [
        ("orders.revenue", "orders", "revenue", "aggregate"),
        ("orders.share", "orders", "share", "derived"),
    ]
    assert Catalog.read(None) == Catalog()


def test_a_table_groups_by_its_fields_and_those_its_relationships_reach() -> None:
    catalog = _catalog(
        _table(
            "orders",
            _column("status"),
            _column("ordered_at", "TIMESTAMP(6)"),
            {"name": "is_large", "kind": "calculation", "datatype": "BOOLEAN"},
            {"name": "revenue", "kind": "metric", "expr": "SUM(amount)"},
            _column("payload", "JSON"),
            _column("tags", "ARRAY(VARCHAR)"),
            _to("customer", "customers"),
        ),
        _table("customers", _column("country"), _to("city", "cities")),
        _table("cities", _column("name"), _to("region", "regions")),
        _table("regions", _column("name")),
    )

    found = {g.name: g for g in catalog.group_bys("orders")}

    # A metric and a value the gateway returns no cell of group nothing, and
    # `customer.city.region.name` is past MAX_HOPS.
    assert MAX_HOPS == 2
    assert list(found) == [
        "status",
        "ordered_at",
        "is_large",
        "customer.country",
        "customer.city.name",
    ]
    assert found["customer.city.name"].field == "cities.name"
    assert found["customer.city.name"].path == ("customer", "city", "name")
    assert catalog.group_bys("gone") == []


def test_a_relationship_back_to_a_table_on_the_path_is_not_followed() -> None:
    catalog = _catalog(
        _table("employees", _column("name"), _to("manager", "employees")),
        _table("a", _column("x"), _to("b", "b")),
        _table("b", _column("y"), _to("a", "a")),
    )
    assert [g.name for g in catalog.group_bys("employees")] == ["name"]
    assert [g.name for g in catalog.group_bys("a")] == ["x", "b.y"]


def test_a_constellation_groups_by_its_roles() -> None:
    catalog = _catalog(
        _table(
            "sales",
            {"name": "order_id", "kind": "role", "datatype": "BIGINT"},
            {"name": "customer", "kind": "role", "target": "customers"},
            {"name": "revenue", "kind": "metric", "expr": "SUM(orders.amount)"},
            type="constellation",
        ),
        _table("customers", _column("country")),
    )
    assert [g.name for g in catalog.group_bys("sales")] == [
        "order_id",
        "customer.country",
    ]


@pytest.mark.parametrize(
    ("datatype", "taken", "refused"),
    [
        ("DATE", "day:month", "day:hour"),
        ("TIMESTAMP(3) WITH TIME ZONE", "day:hour", "day:second"),
        ("VARCHAR", "day", "day:month"),
    ],
)
def test_a_time_takes_the_grains_of_its_type(
    datatype: str, taken: str, refused: str
) -> None:
    [day] = _catalog(_table("t", _column("day", datatype))).group_bys("t")
    assert day.accepts("day") and day.accepts(taken)
    assert not day.accepts(refused)


# -- a request ----------------------------------------------------------------------


def test_a_request_reads_back_from_its_record() -> None:
    request = QueryRequest(
        table="orders",
        metrics=("revenue",),
        group_by=("status",),
        where=("status = 'x'",),
        filters=(("status", "IN", ["a", "b"]),),
        having=(("revenue", ">", 1),),
        order_by=("-revenue", "status"),
        limit=5,
        time_range=TimeRange("ordered_on", "2024-01-01"),
        apply_group_by=False,
    )
    assert QueryRequest.from_record(request.record()) == request
    assert request.columns() == ("status", "revenue")
    assert request.metric_names() == ("orders.revenue",)
    assert request.names() == ["status"]
    assert request.record()["time_range"] == {
        "field": "ordered_on",
        "start": "2024-01-01",
        "end": None,
    }
    assert QueryRequest.from_record({}) == QueryRequest()


def test_columns_are_labelled_as_the_build_labels_their_fields() -> None:
    catalog = Catalog.read(
        {
            "tables": [
                {
                    "name": "orders",
                    "fields": [
                        {"name": "revenue", "kind": "metric", "label": "Revenue"},
                        {"name": "plain", "kind": "metric"},
                        {"name": "day", "datatype": "DATE", "label": "Order date"},
                        {"name": "state", "datatype": "VARCHAR", "label": "State"},
                        {"name": "buyer", "kind": "relationship", "target": "buyers"},
                    ],
                },
                {
                    "name": "buyers",
                    "fields": [
                        {"name": "state", "datatype": "VARCHAR", "label": "State"},
                        {"name": "segment", "datatype": "VARCHAR", "label": "Segment"},
                    ],
                },
            ]
        }
    )
    request = QueryRequest(
        "orders", ("revenue", "plain"), ("day:month", "buyer.segment")
    )
    assert catalog.labels(request) == {
        "day_month": "Order date (month)",
        "segment": "Segment",
        "revenue": "Revenue",
    }
    # Two labelled alike keep the names that tell them apart.
    assert catalog.labels(QueryRequest("orders", (), ("state", "buyer.state"))) == {}
    assert catalog.labels(QueryRequest("gone", ("revenue",))) == {}


# -- who a call is sent as -------------------------------------------------------------


def test_every_gateway_call_of_a_bound_project_is_sent_as_its_member() -> None:
    fake = serving_wwi()
    ours = Project(fake)
    member = ours.as_member("token-a")
    fake.calls.clear()

    for project in (member, ours):
        project.catalog()
        project.plan(REVENUE)
        project.execute(REVENUE)
        project.refuses(REVENUE)

    assert [(call[0], call[1]) for call in fake.gateway_calls()] == [
        ("catalog", "token-a"),
        ("sql", "token-a"),
        ("execute", "token-a"),
        ("query", "token-a"),
        ("catalog", None),
        ("sql", None),
        ("execute", None),
        ("query", None),
    ]
    # Binding one member leaves the project it came from, and the next
    # member's, without that member's token.
    assert member.bound and not ours.bound
    assert ours.as_member("token-b").catalog() and fake.calls[-1][1] == "token-b"


def test_a_token_is_never_shown_and_never_absent() -> None:
    project = Project(serving_wwi())
    assert "secret" not in repr(project.as_member("secret"))
    for nothing in ("", None):
        with pytest.raises(ValueError, match="no member token"):
            project.as_member(nothing)  # type: ignore[arg-type]


def test_a_refused_token_is_raised_and_not_retried_as_the_login() -> None:
    fake = serving_wwi()
    fake.tokens = {"good"}
    fake.calls.clear()
    with pytest.raises(FakeSemanticLayerError) as refused:
        Project(fake).as_member("expired").execute(REVENUE)
    assert refused.value.status_code == 401
    assert [call[1] for call in fake.gateway_calls()] == ["expired"]


def test_an_execution_says_what_the_gateway_said_of_the_run() -> None:
    fake = serving_wwi()
    fake.answered = {"cache": "hit"}
    found = Project(fake).execute(REVENUE, ("revenue",))
    assert (found.rows, found.columns) == ([{"revenue": 1}], ["revenue"])
    assert (found.cache, found.stale, found.truncated) == ("hit", False, False)
    assert found.build_id == fake.current_build_id
    assert found.sql is not None and found.sql.endswith(REVENUE)

    fake.rows = lambda statement: []
    assert Project(fake).execute(REVENUE, ("revenue",)).columns == ["revenue"]


# -- what a probe's failure says of a metric ----------------------------------------------


@pytest.mark.parametrize(
    ("error", "as_written"),
    [
        (refused_query("AGG(revenue) is not a metric"), True),
        (
            engine_failure(
                "Query failed (#20261201_1): line 1:8: Column 'x' cannot be resolved"
            ),
            False,
        ),
        (engine_failure("line 3:1: Cannot apply operator: varchar + bigint"), False),
    ],
)
def test_a_metrics_own_fault_is_what_refuses_it(
    error: Exception, as_written: bool
) -> None:
    fake = serving_wwi()
    fake.unanswered = error
    assert Project(fake).refuses(REVENUE) == Refusal(str(error), as_written)


@pytest.mark.parametrize(
    "error",
    [
        FakeSemanticLayerError(403, "not yours"),
        FakeSemanticLayerError(429, "busy"),
        FakeSemanticLayerError(400, "bad request", "OTHER"),
        TimeoutError("timed out"),
        engine_failure("line 1:8: Table 'delta.x.y' does not exist"),
        engine_failure("Access Denied: Cannot select from columns [x]"),
        engine_failure(
            "line 1:8: Failed analyzing stored view 'v': line 3:8: Column 'x' cannot "
            "be resolved"
        ),
    ],
)
def test_any_other_failure_says_nothing_of_the_metric(error: Exception) -> None:
    fake = serving_wwi()
    fake.unanswered = error
    with pytest.raises(ProbeFailed):
        Project(fake).refuses(REVENUE)


# -- files and builds --------------------------------------------------------------------------


def test_a_version_that_is_no_longer_stored_is_neither_replaced_nor_deleted() -> None:
    project = Project(serving_wwi(files={"models/mine.yml": "knowledge: {}\n"}))
    stored = project.read_file("models/mine.yml")
    assert stored is not None and stored.etag is not None
    project.save_file("models/mine.yml", "knowledge: {}\n# more\n", stored.etag)

    with pytest.raises(FileChanged):
        project.save_file("models/mine.yml", "again", stored.etag)
    with pytest.raises(FileChanged):
        project.delete_file("models/mine.yml", stored.etag)
    with pytest.raises(FileChanged):
        project.save_file("models/mine.yml", "new", None)
    assert project.read_file("models/gone.yml") is None


def test_an_invalid_build_is_a_build_with_its_issues() -> None:
    from auto_ontology.hopsworks.tests.semantic_fakes import (
        FakeIssue,
        FakeSemanticProject,
    )

    issue = FakeIssue("ERROR", "EXPR", "no column x", "models/a.yml", "calculation:a.b")
    fake = FakeSemanticProject(check=lambda files: [issue])
    build = Project(fake).compile()
    assert isinstance(build, Build) and build.status == "INVALID"
    assert [str(i) for i in build.errors] == [
        "ERROR EXPR models/a.yml calculation:a.b: no column x"
    ]
