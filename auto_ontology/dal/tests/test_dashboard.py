# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The dashboard's tiles, in RonDB: what a row keeps, their order, and what
it never holds, a member's result."""

from __future__ import annotations

import os
from typing import Any

import pytest

from auto_ontology.dal import dashboard
from auto_ontology.dal.types import new_id

REVENUE = {
    "table": "sales_order_lines",
    "metrics": ["revenue"],
    "group_by": ["sales_orders.salesperson"],
    "where": [],
    "filters": [{"group_by": "sales_orders.status", "op": "=", "value": "Delivered"}],
    "having": [],
    "order_by": ["-revenue"],
    "limit": 5,
    "time_range": {"start": "2025-01-01", "end": "2025-12-31"},
    "apply_group_by": True,
}
BARS = {
    "plot_type": "hbar",
    "title": "Revenue by salesperson",
    "x": "sales_orders.salesperson",
    "y": "revenue",
    "hue": None,
    "y_format": "currency",
}


@pytest.fixture(autouse=True)
def require_store() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    store().query_write(s.dashboard_tiles.delete())


def _add(title: str = "Who sold the most in 2025?", **fields: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "tile_id": new_id(),
        "title": title,
        "kind": "metric_query",
        "query": REVENUE,
        "chart": BARS,
        "conversation_id": new_id(),
        "message_id": new_id(),
        "created_by": "scientist",
    }
    values.update(fields)
    return dashboard.insert_tile(**values)


def test_a_tile_keeps_its_query_its_chart_and_where_it_came_from() -> None:
    added = _add()

    found = dashboard.get_tile(added["id"])

    assert found is not None
    assert (found["title"], found["kind"]) == (
        "Who sold the most in 2025?",
        "metric_query",
    )
    assert (found["query"], found["chart"]) == (REVENUE, BARS)
    assert found["created_by"] == "scientist"
    assert found["created_at"].tzinfo is not None
    assert [
        found[name] for name in ("result_file", "refresh_error", "refresh_failed_at")
    ] == [None] * 3, "a result is each member's own file"
    assert dashboard.tile_of_message(added["message_id"])["id"] == added["id"]
    assert dashboard.tile_of_message(new_id()) is None
    assert dashboard.get_tile(new_id()) is None


def test_tiles_are_listed_in_the_order_they_were_added_and_counted() -> None:
    first = _add("Orders per month")
    second = _add("Products low on stock", kind="listing", chart=None)

    listed = dashboard.list_tiles()

    assert [tile["id"] for tile in listed] == [first["id"], second["id"]]
    assert listed[1]["chart"] is None
    assert dashboard.count_tiles() == 2


def test_a_long_title_is_cut_to_what_the_row_holds() -> None:
    added = _add("How many orders " * 40)

    assert len(added["title"]) == 255


def test_a_tile_is_renamed_and_deleted_and_a_missing_one_says_so() -> None:
    added = _add()
    missing = new_id()

    assert dashboard.rename_tile(added["id"], "Top sellers")["title"] == "Top sellers"
    assert dashboard.rename_tile(missing, "Top sellers") is None

    assert dashboard.delete_tile(added["id"])
    assert not dashboard.delete_tile(added["id"])
    assert dashboard.list_tiles() == []
