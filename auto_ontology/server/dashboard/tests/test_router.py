# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The dashboard's routes, through the app's identity check and route
permissions, against the session's store, chat files of the test's own and
the fake gateway serving the wwi project: which answers become tiles, that a
tile's rows are each member's own, what a refresh replaces and what it
leaves, who may do what, and the limits."""

from __future__ import annotations

import contextvars
import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.dal import dashboard as tiles
from auto_ontology.dal import schema as s
from auto_ontology.dal.tags import PII_TAG_NAME, TARGET_COLUMN, get_tag_by_name
from auto_ontology.dal.tests.builders import Ontology
from auto_ontology.hopsworks import identity
from auto_ontology.hopsworks.tests.semantic_fakes import (
    FakeSemanticLayerError,
    FakeSemanticProject,
)
from auto_ontology.infra import dashboard_files
from auto_ontology.retrieval.semantic_chat.plan import SemanticPlan
from auto_ontology.retrieval.semantic_chat.tests.support import (
    GENERATED,
    FakeAsk,
    chat,
    events,
    reply,
    result,
    wwi_system,
)
from auto_ontology.retrieval.visualization.chart_specs import build_chart_spec
from auto_ontology.retrieval.visualization.prompts import PlotRecommendation
from auto_ontology.server import authz, graph_binding
from auto_ontology.server.chat import conversation_dal
from auto_ontology.server.chat.helpers import build_result_message
from auto_ontology.server.dashboard import router as dashboard
from auto_ontology.server.dashboard import service
from auto_ontology.server.entities.tests.test_router import KEY, _signed
from auto_ontology.store.testing import AppGraph

OWNER, SCIENTIST, COLLEAGUE, OBSERVER = "owner", "scientist", "colleague", "observer"
ROLES = {
    OWNER: "admin",
    SCIENTIST: "editor",
    COLLEAGUE: "editor",
    OBSERVER: "reader",
}

BY_STATUS = "How many orders were placed in March 2025, by status?"
MARCH = [
    {"status": "Delivered", "order_count": 31},
    {"status": "Shipped", "order_count": 7},
    {"status": "Cancelled", "order_count": 4},
]
APRIL = [
    {"status": "Delivered", "order_count": 40},
    {"status": "Shipped", "order_count": 3},
]
BARS = PlotRecommendation(
    plot_type="bar", title="Orders by status", x="status", y="order_count"
)


@pytest.fixture(autouse=True)
def require_store(chat_directory: Path, dashboard_directory: Path) -> Iterator[None]:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    from auto_ontology.dal.session import store

    def clean() -> None:
        store().query_write(s.dashboard_tiles.delete())
        store().query_write(s.conversations.delete())

    clean()
    yield
    clean()


@pytest.fixture
def wwi(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[FakeSemanticProject, dict[tuple[str, str], str]]:
    """The wwi system with the ids of its columns, and the dashboard asking
    its gateway through a chat whose model would fail the test if it were
    asked."""
    fake, columns = wwi_system()
    the_chat = chat(fake, FakeAsk([]))
    monkeypatch.setattr(service, "chat", lambda: the_chat)
    return fake, columns


@pytest.fixture
def system(
    wwi: tuple[FakeSemanticProject, dict[tuple[str, str], str]],
) -> FakeSemanticProject:
    return wwi[0]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(identity.member_roles, "role", ROLES.get)
    app = FastAPI(dependencies=[Depends(authz.authorize)])
    app.add_middleware(authz.IdentityMiddleware)
    app.include_router(dashboard.router, prefix="/api")
    return TestClient(app)


def _asked(
    fake: FakeSemanticProject,
    user: str,
    question: str,
    replied: SemanticPlan,
    rows: list[dict[str, Any]],
    plot: PlotRecommendation | None = None,
) -> tuple[str, str]:
    """A conversation of ``user`` in which chat answered ``question`` with
    ``rows``, kept as the chat keeps a turn: the answer, then its chart or
    its table. Returns the conversation's id and the answer's message id."""
    fake.rows = lambda statement: rows
    answer = result(events(chat(fake, FakeAsk([replied])), question))
    conversation_id = uuid.uuid4()
    prepared = conversation_dal.prepare_conversation(
        conversation_id=conversation_id, user_id=user, question=question, source="test"
    )
    message_id = conversation_dal.persist_assistant_result(
        conversation_id=conversation_id,
        user_id=user,
        analytics_id=prepared.analytics_id,
        response=answer["response"],
        sql_code=answer["sql_code"],
        semantic_query=answer["semantic_query"],
    )
    charts = [build_chart_spec(pd.DataFrame(rows), plot)] if plot else None
    built = build_result_message(answer["sql_response_from_db"], charts)
    assert built is not None
    conversation_dal.persist_result_message(
        conversation_id=conversation_id,
        user_id=user,
        content=built[0],
        sql_response=built[1],
    )
    return str(conversation_id), message_id


def _orders_by_status(fake: FakeSemanticProject, user: str = SCIENTIST) -> tuple:
    return _asked(
        fake,
        user,
        BY_STATUS,
        reply(
            metrics=["sales_orders.order_count"],
            group_by=["status"],
            time_start="2025-03-01",
            time_end="2025-03-31",
            period="March 2025",
        ),
        MARCH,
        BARS,
    )


def _token(user: str) -> str:
    return f"token-of-{user}"


def _as(user: str) -> dict[str, str]:
    """What Hopsworks sends with a request of ``user``."""
    return {**_signed(user), authz.TOKEN_HEADER: _token(user)}


def _add(client: TestClient, source: tuple, user: str = SCIENTIST) -> Any:
    return client.post(
        "/api/dashboard/tiles",
        json={"conversation_id": source[0], "message_id": source[1]},
        headers=_as(user),
    )


def _refresh(client: TestClient, tile_id: str, user: str = SCIENTIST) -> Any:
    return client.post(f"/api/dashboard/tiles/{tile_id}/refresh", headers=_as(user))


def _listed(client: TestClient, user: str = SCIENTIST, query: str = "") -> Any:
    response = client.get(f"/api/dashboard{query}", headers=_as(user))
    assert response.status_code == 200, response.text
    return response.json()["data"]


def _executed(fake: FakeSemanticProject) -> int:
    return len([call for call in fake.calls if call[0] == "execute"])


def _files(root: Path, tile_id: str, user: str = SCIENTIST) -> list[str]:
    """The files ``user`` keeps of the tile."""
    directory = root / "dashboard" / tile_id / dashboard_files.member_key(user)
    return sorted(path.name for path in directory.glob("*"))


def _low_stock(fake: FakeSemanticProject, user: str = OWNER) -> tuple:
    return _asked(
        fake,
        user,
        "Which products have fewer than 20 in stock?",
        reply(
            "listing",
            table="sales_products",
            group_by=["name"],
            filters=[("stock_on_hand", "<", "20")],
        ),
        [{"name": "USB rocket launcher (Gray)"}],
    )


def _per_customer(fake: FakeSemanticProject, user: str = SCIENTIST) -> tuple:
    return _asked(
        fake,
        user,
        "How many orders did each customer place?",
        reply(metrics=["sales_orders.order_count"], group_by=["customer_id"]),
        [{"customer_id": 7, "order_count": 3}],
    )


def _tag_pii(column_id: str) -> None:
    """Tag the column ``column_id`` PII, as a member does on the column's
    page."""
    found = get_tag_by_name(PII_TAG_NAME)
    tag_id = found["id"] if found else Ontology().tag(PII_TAG_NAME)
    Ontology().label(tag_id, TARGET_COLUMN, column_id, by=OWNER)


def _queried(fake: FakeSemanticProject, since: int) -> list[str]:
    """The calls since ``since`` that compile or run a query."""
    return [c[0] for c in fake.calls[since:] if c[0] in ("query", "sql", "execute")]


def _without_metric(fake: FakeSemanticProject, metric: str) -> dict[str, str]:
    """Serve a build without ``metric``; returns the files served before."""
    before = dict(fake.files)
    project = yaml.safe_load(fake.files[GENERATED])
    for dataset in project["knowledge"]["datasets"]:
        dataset["calculations"] = [
            c for c in dataset["calculations"] if c["name"] != metric
        ]
    fake.serve({GENERATED: yaml.safe_dump(project)})
    return before


# ---------------------------------------------------------------------------
# Adding
# ---------------------------------------------------------------------------


def test_an_answer_with_a_chart_becomes_a_tile_with_a_result_of_its_own(
    client: TestClient, system: FakeSemanticProject, dashboard_directory: Path
) -> None:
    source = _orders_by_status(system)
    ran = _executed(system)

    added = _add(client, source)

    assert added.status_code == 201, added.text
    tile = added.json()["data"]
    assert (tile["title"], tile["kind"], tile["charted"]) == (
        BY_STATUS,
        "metric_query",
        True,
    )
    assert tile["request"]["metrics"] == ["order_count"]
    assert tile["request"]["time_range"] == {
        "field": "order_date",
        "start": "2025-03-01",
        "end": "2025-03-31",
    }
    assert tile["created_by"] == SCIENTIST
    assert tile["source"] == {
        "conversation_id": source[0],
        "message_id": source[1],
        "available": True,
    }
    assert tile["refresh_error"] is None
    found = tile["result"]
    assert (found["rows"], found["columns"]) == (
        MARCH,
        ["status", "order_count"],
    )
    assert found["build"] == 100
    assert found["chart"]["type"] == "bar"
    assert found["chart"]["data"] == MARCH
    assert found["semantic_query"]["request"] == tile["request"]
    assert found["semantic_query"]["statement"] == (
        "SELECT status AS status, AGG(order_count) AS order_count FROM sales_orders "
        "WHERE order_date >= DATE '2025-03-01' AND "
        "order_date <= DATE '2025-03-31' GROUP BY 1 LIMIT 1001"
    )
    assert found["semantic_query"]["sql"] == (
        f"/* compiled */ {found['semantic_query']['statement']}"
    )
    assert "served_from" not in found["semantic_query"]
    assert _executed(system) == ran + 1, "the tile's query ran once, for the tile"
    assert service.chat().ask.asked == [], "and no model was asked"
    row = tiles.get_tile(tile["id"])
    assert len(_files(dashboard_directory, tile["id"])) == 1
    assert row["chart"]["x"] == "status"


def test_every_member_who_may_chat_sees_the_tile_and_only_its_adder_its_source_and_rows(
    client: TestClient, system: FakeSemanticProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]

    theirs = _listed(client, COLLEAGUE)

    assert theirs["limits"] == {"tiles": 24, "rows": 1000, "refreshes": 2}
    [seen] = theirs["tiles"]
    assert (seen["id"], seen["request"]) == (tile["id"], tile["request"])
    assert (seen["result"], seen["refresh_error"]) == (None, None)
    assert seen["source"] == {
        "conversation_id": None,
        "message_id": None,
        "available": False,
    }, "a conversation is its owner's: nobody else is told which one"
    [mine] = _listed(client, SCIENTIST)["tiles"]
    assert (mine["source"], mine["result"]) == (tile["source"], tile["result"])

    def unread(*_args: Any) -> Any:
        raise AssertionError("no result file is read")

    monkeypatch.setattr(dashboard_files.files(), "kept", unread)
    [light] = _listed(client, SCIENTIST, "?results=false")["tiles"]
    assert (light["id"], light["result"]) == (tile["id"], None)
    assert light["source"]["message_id"] == tile["source"]["message_id"]


def test_an_answer_shown_as_a_table_becomes_a_table_tile(
    client: TestClient, system: FakeSemanticProject
) -> None:
    low = [{"name": "USB rocket launcher (Gray)"}]

    tile = _add(client, _low_stock(system), OWNER).json()["data"]

    assert (tile["kind"], tile["charted"]) == ("listing", False)
    assert tile["request"]["filters"] == [
        {"group_by": "stock_on_hand", "op": "<", "value": 20}
    ]
    assert (tile["result"]["rows"], tile["result"]["chart"]) == (low, None)


def _redrawn(
    source: tuple,
    refers_to: str,
    question: str,
    plot: PlotRecommendation | None,
    user: str = SCIENTIST,
) -> tuple[str, str]:
    """A next turn of ``source``'s conversation that redrew, with no query,
    the answer ``refers_to``: the answer, then its chart or table, as the
    chat keeps a redraw."""
    conversation_id = uuid.UUID(source[0])
    prepared = conversation_dal.prepare_conversation(
        conversation_id=conversation_id, user_id=user, question=question, source="test"
    )
    shown = conversation_dal.get_conversation(source[0], user)["messages"]
    original = next(m for m in shown if m["id"] == source[1])["semantic_query"]
    message_id = conversation_dal.persist_assistant_result(
        conversation_id=conversation_id,
        user_id=user,
        analytics_id=prepared.analytics_id,
        response="From the result shown: the same orders, drawn again.",
        sql_code=None,
        semantic_query={
            "project": original["project"],
            "build": original["build"],
            "kind": "redraw",
            "request": original["request"],
            "rows": len(MARCH),
            "refers_to": {"turn": 1, "message_id": refers_to, "question": BY_STATUS},
        },
    )
    charts = [build_chart_spec(pd.DataFrame(MARCH), plot)] if plot else None
    built = build_result_message([json.dumps(MARCH)], charts)
    assert built is not None
    conversation_dal.persist_result_message(
        conversation_id=conversation_id,
        user_id=user,
        content=built[0],
        sql_response=built[1],
    )
    return source[0], message_id


LINES = PlotRecommendation(
    plot_type="line", title="Orders by status", x="status", y="order_count"
)


def test_a_redrawn_answer_is_a_tile_of_the_query_it_shows_drawn_as_redrawn(
    client: TestClient, system: FakeSemanticProject
) -> None:
    source = _orders_by_status(system)
    redraw = _redrawn(source, source[1], "as a line chart", LINES)
    again = _redrawn(source, redraw[1], "as a table", None)

    drawn = _add(client, redraw)
    table = _add(client, again)

    assert drawn.status_code == 201, drawn.text
    tile = drawn.json()["data"]
    assert (tile["title"], tile["kind"], tile["charted"]) == (
        BY_STATUS,
        "metric_query",
        True,
    )
    assert tile["result"]["chart"]["type"] == "line"
    assert tile["source"]["message_id"] == redraw[1]
    assert table.status_code == 201, table.text
    assert (table.json()["data"]["kind"], table.json()["data"]["charted"]) == (
        "metric_query",
        False,
    )
    assert _add(client, source).status_code == 201, "the answer it redrew is another"


def test_a_redrawn_answer_whose_answer_is_gone_is_no_tile(
    client: TestClient, system: FakeSemanticProject
) -> None:
    source = _orders_by_status(system)
    orphan = _redrawn(source, str(uuid.uuid4()), "graph this", BARS)

    refused = _add(client, orphan)

    assert refused.status_code == 422
    assert "no longer holds" in refused.json()["detail"]


@pytest.mark.parametrize(
    ("kind", "said"),
    [
        ("document", "from the documents alone"),
        ("draft", "drafted metric"),
        ("no_dimension", "ran no query"),
        ("refused", "ran no query"),
        ("information", "ran no query"),
    ],
)
def test_an_answer_that_ran_no_query_cannot_be_a_tile(
    client: TestClient, system: FakeSemanticProject, kind: str, said: str
) -> None:
    conversation = conversation_dal.create_conversation(SCIENTIST, "Backorders")
    conversation_dal.add_message(
        conversation["id"], SCIENTIST, role="user", content="What is a backorder?"
    )
    answer = conversation_dal.add_message(
        conversation["id"],
        SCIENTIST,
        role="assistant",
        content="An order line that waits for stock [1].",
        semantic_query={"project": "sales_ontology_p3", "build": 100, "kind": kind},
    )

    refused = _add(client, (conversation["id"], answer["id"]))

    assert refused.status_code == 422, refused.text
    assert said in refused.json()["detail"]
    assert tiles.count_tiles() == 0
    assert _executed(system) == 0


def test_only_an_answer_of_the_caller_s_own_conversation_is_added_and_only_once(
    client: TestClient, system: FakeSemanticProject
) -> None:
    source = _orders_by_status(system)
    messages = conversation_dal.get_conversation(source[0], SCIENTIST)["messages"]
    question, _, chart = messages

    assert _add(client, source, COLLEAGUE).status_code == 404
    assert _add(client, (source[0], str(uuid.uuid4()))).status_code == 404
    assert _add(client, (str(uuid.uuid4()), source[1])).status_code == 404
    assert _add(client, (source[0], question["id"])).status_code == 422
    assert _add(client, (source[0], chart["id"])).status_code == 422
    assert _add(client, ("not-a-uuid", source[1])).status_code == 422
    assert tiles.count_tiles() == 0

    assert _add(client, source).status_code == 201
    again = _add(client, source)
    assert again.status_code == 409
    assert "already" in again.json()["detail"]
    assert tiles.count_tiles() == 1


def test_a_full_dashboard_takes_no_more_tiles_and_runs_nothing_for_them(
    client: TestClient, system: FakeSemanticProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "MAX_TILES", 1)
    assert _add(client, _orders_by_status(system)).status_code == 201
    another = _orders_by_status(system, OWNER)
    ran = _executed(system)

    refused = _add(client, another, OWNER)

    assert refused.status_code == 409
    assert "holds 1 tiles" in refused.json()["detail"]
    assert _executed(system) == ran
    assert tiles.count_tiles() == 1


def _at_once(
    monkeypatch: pytest.MonkeyPatch,
    adds: list[tuple[tuple, str]],
    *,
    counted: bool = False,
) -> list:
    """Run ``adds``, ``(source, caller)`` each, at once: each has made the
    checks before its query before any row is in, and each row is in before
    any add counts again; with ``counted``, each has counted again before
    any takes its row out. What each returned or raised."""
    queried = threading.Barrier(len(adds), timeout=20)
    inserted = threading.Barrier(len(adds), timeout=20)
    admitted = threading.Barrier(len(adds), timeout=20)
    rerun, insert, admission = (
        service.chat().rerun,
        tiles.insert_tile,
        service._admission,
    )

    def wait_then_rerun(*args: Any, **kwargs: Any) -> Any:
        queried.wait()
        return rerun(*args, **kwargs)

    def insert_then_wait(**row: Any) -> Any:
        found = insert(**row)
        inserted.wait()
        return found

    def count_then_wait(message_id: str) -> Any:
        refused = admission(message_id)
        admitted.wait()
        return refused

    monkeypatch.setattr(service.chat(), "rerun", wait_then_rerun)
    monkeypatch.setattr(tiles, "insert_tile", insert_then_wait)
    if counted:
        monkeypatch.setattr(service, "_admission", count_then_wait)
    outcomes: list[Any] = [None] * len(adds)

    def add(index: int, source: tuple, caller: str) -> None:
        try:
            outcomes[index] = service.add_tile(
                source[0], source[1], caller, _token(caller)
            )
        except service.DashboardError as error:
            outcomes[index] = error

    threads = [
        threading.Thread(
            target=contextvars.copy_context().run, args=(add, index, *added)
        )
        for index, added in enumerate(adds)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    monkeypatch.setattr(service.chat(), "rerun", rerun)
    monkeypatch.setattr(tiles, "insert_tile", insert)
    monkeypatch.setattr(service, "_admission", admission)
    return outcomes


def _one_short_of_full() -> None:
    for _ in range(service.MAX_TILES - 1):
        tiles.insert_tile(
            tile_id=str(uuid.uuid4()),
            title="Orders",
            kind="metric_query",
            query={"metrics": ["order_count"]},
            chart=None,
            conversation_id=None,
            message_id=str(uuid.uuid4()),
            created_by=OWNER,
        )


def _consistent(root: Path) -> None:
    """What every order of adds leaves: at most :data:`MAX_TILES` tiles, at
    most one of an answer, the result its adder ran for each tile of one,
    and no result of a tile without a row."""
    rows = tiles.list_tiles()
    assert len(rows) <= service.MAX_TILES
    answers = [row["message_id"] for row in rows]
    assert len(answers) == len(set(answers))
    ran = {
        (row["id"], dashboard_files.member_key(row["created_by"]))
        for row in rows
        if row["conversation_id"]
    }
    results = (root / "dashboard").glob("*/*/*.json")
    assert sorted((f.parent.parent.name, f.parent.name) for f in results) == sorted(ran)


def _split(outcomes: list, refusal: str) -> list[dict[str, Any]]:
    """The tiles ``outcomes`` added; every other outcome is a 409 saying
    ``refusal``."""
    refused = [o for o in outcomes if not isinstance(o, dict)]
    assert all(
        isinstance(o, service.DashboardError) and o.status == 409 for o in refused
    ), outcomes
    assert all(refusal in o.detail for o in refused), outcomes
    return [o for o in outcomes if isinstance(o, dict)]


def test_two_tiles_added_at_once_to_a_dashboard_one_short_of_full_never_overfill_it(
    system: FakeSemanticProject,
    dashboard_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Either both count with both rows in and both are refused, or one
    takes its row out before the other counts, which then stays."""
    _one_short_of_full()
    first, second = _orders_by_status(system), _orders_by_status(system, OWNER)

    outcomes = _at_once(monkeypatch, [(first, SCIENTIST), (second, OWNER)])

    added = _split(outcomes, "holds 24 tiles")
    assert len(added) <= 1
    assert tiles.count_tiles() == service.MAX_TILES - 1 + len(added)
    _consistent(dashboard_directory)


def test_one_answer_added_twice_at_once_is_one_tile_at_most(
    system: FakeSemanticProject,
    dashboard_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _orders_by_status(system)

    outcomes = _at_once(monkeypatch, [(source, SCIENTIST), (source, SCIENTIST)])

    added = _split(outcomes, "twice at once")
    assert len(added) <= 1
    assert tiles.count_tiles(source[1]) == len(added)
    _consistent(dashboard_directory)


@pytest.mark.parametrize("same_answer", [False, True])
def test_adds_that_count_before_either_takes_its_row_out_are_both_refused(
    system: FakeSemanticProject,
    dashboard_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    same_answer: bool,
) -> None:
    """Both rows are in when each counts, so each finds the dashboard over
    full, or its answer on it twice, and neither stays; the answer can be
    added again."""
    if not same_answer:
        _one_short_of_full()
    first = _orders_by_status(system)
    second = (
        (first, SCIENTIST) if same_answer else (_orders_by_status(system, OWNER), OWNER)
    )

    outcomes = _at_once(monkeypatch, [(first, SCIENTIST), second], counted=True)

    refusal = "twice at once" if same_answer else "holds 24 tiles"
    assert _split(outcomes, refusal) == []
    assert tiles.count_tiles() == (0 if same_answer else service.MAX_TILES - 1)
    _consistent(dashboard_directory)
    service.add_tile(first[0], first[1], SCIENTIST, _token(SCIENTIST))
    assert tiles.count_tiles(first[1]) == 1


def test_a_tile_whose_row_is_not_read_back_leaves_neither_row_nor_result(
    system: FakeSemanticProject,
    dashboard_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The insert committed; reading it back failed."""
    source = _orders_by_status(system)

    def unreadable(tile_id: str) -> Any:
        raise ConnectionError("RonDB went away")

    monkeypatch.setattr(tiles, "get_tile", unreadable)
    with pytest.raises(ConnectionError):
        service.add_tile(source[0], source[1], SCIENTIST, _token(SCIENTIST))
    monkeypatch.undo()

    assert tiles.count_tiles() == 0
    _consistent(dashboard_directory)


def test_a_tile_whose_recount_fails_leaves_neither_row_nor_result(
    system: FakeSemanticProject,
    dashboard_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The insert committed; counting the answer's tiles again failed."""
    source = _orders_by_status(system)
    count = tiles.count_tiles

    def uncountable(message_id: str | None = None) -> int:
        if message_id is not None:
            raise ConnectionError("RonDB went away")
        return count()

    monkeypatch.setattr(tiles, "count_tiles", uncountable)
    with pytest.raises(ConnectionError):
        service.add_tile(source[0], source[1], SCIENTIST, _token(SCIENTIST))
    monkeypatch.undo()

    assert tiles.count_tiles() == 0
    _consistent(dashboard_directory)


def test_an_answer_whose_query_no_longer_runs_is_not_added(
    client: TestClient, system: FakeSemanticProject, dashboard_directory: Path
) -> None:
    source = _orders_by_status(system)

    system.failing_metrics = {"sales_orders.order_count": "the query failed on Trino"}
    failed = _add(client, source)
    system.failing_metrics = {}
    _without_metric(system, "order_count")
    refused = _add(client, source)

    assert (failed.status_code, refused.status_code) == (502, 409)
    assert "could not be run" in failed.json()["detail"]
    assert "no longer accepts" in refused.json()["detail"]
    assert "has no metric order_count" in refused.json()["detail"]
    assert tiles.count_tiles() == 0
    assert not (dashboard_directory / "dashboard").exists()


# ---------------------------------------------------------------------------
# Refreshing
# ---------------------------------------------------------------------------


def test_a_refresh_runs_the_query_again_and_replaces_the_result(
    client: TestClient, system: FakeSemanticProject, dashboard_directory: Path
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    [first] = _files(dashboard_directory, tile["id"])
    system.rows = lambda statement: APRIL
    system.answered = {"cache": "hit"}
    ran = _executed(system)

    refreshed = _refresh(client, tile["id"])

    assert refreshed.status_code == 200, refreshed.text
    now = refreshed.json()["data"]
    assert now["refresh_error"] is None
    assert now["result"]["rows"] == APRIL
    assert now["result"]["chart"]["data"] == APRIL
    assert now["result"]["chart"]["title"] == "Orders by status"
    assert now["result"]["semantic_query"]["cache"] == "hit"
    assert now["result"]["refreshed_at"] > tile["result"]["refreshed_at"]
    assert _executed(system) == ran + 1
    assert service.chat().ask.asked == []
    [kept] = _files(dashboard_directory, tile["id"])
    assert kept != first, "a new file, the earlier one deleted"
    [listed] = _listed(client)["tiles"]
    assert listed["result"]["rows"] == APRIL


def test_a_refresh_after_the_clock_was_set_back_keeps_the_result_it_wrote(
    client: TestClient, system: FakeSemanticProject, dashboard_directory: Path
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    [first] = _files(dashboard_directory, tile["id"])
    set_back = datetime(2001, 1, 1, tzinfo=UTC)
    dashboard_files.install(
        dashboard_files.DashboardFiles(dashboard_directory, lambda: set_back)
    )
    system.rows = lambda statement: APRIL

    refreshed = _refresh(client, tile["id"]).json()["data"]

    assert refreshed["result"]["rows"] == APRIL
    [kept] = _files(dashboard_directory, tile["id"])
    assert kept != first


def test_a_tile_whose_rows_the_row_cap_cut_says_so(
    client: TestClient, system: FakeSemanticProject
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    assert tile["result"]["semantic_query"]["cut"] is False
    system.answered = {"truncated": True}

    refreshed = _refresh(client, tile["id"]).json()["data"]["result"]

    told = refreshed["semantic_query"]
    assert (told["rows"], told["cut"], told["truncated"]) == (len(MARCH), True, True)
    assert _listed(client)["tiles"][0]["result"] == refreshed


def test_a_value_that_is_no_number_is_kept_as_none(
    client: TestClient, system: FakeSemanticProject
) -> None:
    """A ratio over nothing comes back as NaN, which JSON cannot carry: the
    dashboard still answers."""
    tile = _add(client, _orders_by_status(system)).json()["data"]
    system.rows = lambda statement: [
        {"status": "Delivered", "order_count": float("nan")},
        {"status": "Shipped", "order_count": float("inf")},
        {"status": "Cancelled", "order_count": 4},
    ]

    refreshed = _refresh(client, tile["id"])

    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()["data"]["result"]["rows"] == [
        {"status": "Delivered", "order_count": None},
        {"status": "Shipped", "order_count": None},
        {"status": "Cancelled", "order_count": 4},
    ]
    [listed] = _listed(client)["tiles"]
    assert listed["result"]["rows"][0]["order_count"] is None


def test_a_query_the_served_build_no_longer_accepts_leaves_the_tile_not_current(
    client: TestClient, system: FakeSemanticProject, dashboard_directory: Path
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    kept = _files(dashboard_directory, tile["id"])
    earlier = _without_metric(system, "order_count")
    ran = _executed(system)

    refused = _refresh(client, tile["id"])

    assert refused.status_code == 200, refused.text
    stale = refused.json()["data"]
    assert stale["refresh_error"]["message"] == (
        "The semantic layer no longer accepts this query: sales_orders has no "
        "metric order_count"
    )
    assert stale["refresh_error"]["at"] > tile["result"]["refreshed_at"]
    assert stale["result"] == tile["result"], "the result it had"
    [result_file, error_file] = _files(dashboard_directory, tile["id"])
    assert [result_file] == kept and error_file.endswith(".error.json")
    assert _executed(system) == ran
    [listed] = _listed(client)["tiles"]
    assert listed["refresh_error"] == stale["refresh_error"]
    # Whose refresh it was is who is told.
    [theirs] = _listed(client, COLLEAGUE)["tiles"]
    assert theirs["refresh_error"] is None

    system.serve(earlier)
    system.rows = lambda statement: APRIL
    current = _refresh(client, tile["id"]).json()["data"]

    assert current["refresh_error"] is None
    assert (current["result"]["rows"], current["result"]["build"]) == (APRIL, 102)
    assert len(_files(dashboard_directory, tile["id"])) == 1


def test_a_tile_whose_period_was_kept_without_its_date_is_not_run_over_all_time(
    client: TestClient, system: FakeSemanticProject
) -> None:
    from auto_ontology.dal.session import store

    tile = _add(client, _orders_by_status(system)).json()["data"]
    [row] = store().query_read(
        s.dashboard_tiles.select().where(s.dashboard_tiles.c.id == tile["id"])
    )
    kept = {**row["query"], "time_range": {"start": "2025-03-01", "end": "2025-03-31"}}
    store().query_write(
        s.dashboard_tiles.update()
        .where(s.dashboard_tiles.c.id == tile["id"])
        .values(query=kept)
    )
    ran = _executed(system)

    refused = _refresh(client, tile["id"]).json()["data"]

    assert refused["refresh_error"]["message"] == (
        "The semantic layer no longer accepts this query: its period was kept "
        "without the date it bounds: ask the question again"
    )
    assert refused["result"] == tile["result"]
    assert _executed(system) == ran


def test_a_semantic_layer_that_fails_leaves_the_result_and_says_so(
    client: TestClient, system: FakeSemanticProject
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    system.failing_metrics = {"sales_orders.order_count": "the query failed on Trino"}

    failed = _refresh(client, tile["id"]).json()["data"]

    assert failed["refresh_error"]["message"].startswith(
        "The query could not be run: the semantic layer could not run the query"
    )
    assert "Trino" in failed["refresh_error"]["message"]
    assert failed["result"] == tile["result"]


def test_a_refresh_that_cannot_read_the_members_files_deletes_none(
    client: TestClient, system: FakeSemanticProject, dashboard_directory: Path
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    [name] = _files(dashboard_directory, tile["id"])
    directory = dashboard_directory / "dashboard" / tile["id"]
    kept = directory / dashboard_files.member_key(SCIENTIST) / name
    whole = kept.read_text()
    kept.write_text(whole[:20])
    system.failing_metrics = {"sales_orders.order_count": "no"}

    assert _refresh(client, tile["id"]).status_code == 200

    assert kept.exists()


# ---------------------------------------------------------------------------
# Whose rows
# ---------------------------------------------------------------------------


def test_each_member_refreshes_a_tile_as_themselves_for_themselves(
    client: TestClient, system: FakeSemanticProject, dashboard_directory: Path
) -> None:
    """The rows follow who asks, as they do where members may read different
    rows: each is shown their own, and neither refresh touches the other's."""
    tile = _add(client, _orders_by_status(system)).json()["data"]
    system.calls.clear()
    system.rows = lambda statement: APRIL

    theirs = _refresh(client, tile["id"], COLLEAGUE).json()["data"]

    assert {call[1] for call in system.gateway_calls()} == {_token(COLLEAGUE)}
    assert theirs["result"]["rows"] == APRIL
    assert theirs["source"]["available"] is False, "the colleague's view of it"
    [mine] = _listed(client)["tiles"]
    assert mine["result"] == tile["result"]
    [seen] = _listed(client, COLLEAGUE)["tiles"]
    assert seen["result"] == theirs["result"]
    [nobodys] = _listed(client, OWNER)["tiles"]
    assert nobodys["result"] is None

    # One's failed refresh marks nobody else's result.
    system.failing_metrics = {"sales_orders.order_count": "no"}
    assert _refresh(client, tile["id"], COLLEAGUE).json()["data"]["refresh_error"]
    assert _listed(client)["tiles"][0]["refresh_error"] is None
    assert len(_files(dashboard_directory, tile["id"])) == 1


def test_adding_and_refreshing_take_a_member_token_and_reading_does_not(
    client: TestClient, system: FakeSemanticProject
) -> None:
    source = _orders_by_status(system)
    body = {"conversation_id": source[0], "message_id": source[1]}
    signed = _signed(SCIENTIST)
    system.calls.clear()

    unadded = client.post("/api/dashboard/tiles", json=body, headers=signed)
    assert unadded.status_code == 401
    assert "no member token" in unadded.json()["detail"]
    assert tiles.count_tiles() == 0 and system.calls == []

    tile = _add(client, source).json()["data"]
    ran = len(system.calls)
    path = f"/api/dashboard/tiles/{tile['id']}"
    assert client.post(f"{path}/refresh", headers=signed).status_code == 401
    assert len(system.calls) == ran
    listed = client.get("/api/dashboard", headers=signed).json()["data"]["tiles"]
    assert listed[0]["result"]["rows"] == MARCH
    renamed = client.patch(path, json={"title": "Mine"}, headers=signed)
    assert renamed.status_code == 200


def test_a_token_the_semantic_layer_refuses_is_why_the_tile_is_not_current(
    client: TestClient, system: FakeSemanticProject
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    system.tokens = {_token(SCIENTIST)}

    refused = _refresh(client, tile["id"], COLLEAGUE).json()["data"]

    assert refused["result"] is None
    assert "the member token is refused" in refused["refresh_error"]["message"]
    assert _token(COLLEAGUE) not in str(refused)


@pytest.mark.parametrize(
    "refusal",
    [
        FakeSemanticLayerError(401, "the member token is refused"),
        FakeSemanticLayerError(403, "not a member of the semantic project"),
    ],
    ids=["401", "403"],
)
def test_a_refresh_the_gateway_refuses_the_member_deletes_their_rows(
    client: TestClient,
    system: FakeSemanticProject,
    dashboard_directory: Path,
    refusal: FakeSemanticLayerError,
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    system.rows = lambda statement: APRIL
    assert _refresh(client, tile["id"], COLLEAGUE).json()["data"]["result"]
    system.unanswered = refusal

    refused = _refresh(client, tile["id"]).json()["data"]

    assert refused["result"] is None
    assert refusal.args[0] in refused["refresh_error"]["message"]
    [only] = _files(dashboard_directory, tile["id"])
    assert only.endswith(".error.json")
    [listed] = _listed(client)["tiles"]
    assert (listed["result"], listed["refresh_error"]) == (
        None,
        refused["refresh_error"],
    )
    # Whose refresh it was loses their rows; the colleague keeps theirs.
    [theirs] = _listed(client, COLLEAGUE)["tiles"]
    assert theirs["result"]["rows"] == APRIL


def test_a_refresh_trino_denies_the_member_deletes_their_rows(
    client: TestClient, system: FakeSemanticProject, dashboard_directory: Path
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    system.failing_metrics = {
        "sales_orders.order_count": (
            "Query failed (#20261221_1): Access Denied: Cannot select from columns "
            "[status] in table or view delta.wwi.sales_orders"
        )
    }

    refused = _refresh(client, tile["id"]).json()["data"]

    assert refused["result"] is None
    assert "Access Denied" in refused["refresh_error"]["message"]
    [only] = _files(dashboard_directory, tile["id"])
    assert only.endswith(".error.json")

    system.failing_metrics = {}
    system.rows = lambda statement: APRIL
    again = _refresh(client, tile["id"]).json()["data"]
    assert (again["result"]["rows"], again["refresh_error"]) == (APRIL, None)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def test_a_tile_over_a_column_tagged_pii_since_keeps_and_shows_its_result(
    client: TestClient,
    wwi: tuple[FakeSemanticProject, dict[tuple[str, str], str]],
    dashboard_directory: Path,
) -> None:
    """The order's status is tagged PII after the tile was saved: the tile
    is read and refreshed like any other."""
    system, columns = wwi
    tile = _add(client, _orders_by_status(system)).json()["data"]
    _tag_pii(columns[("sales_orders", "status")])

    [listed] = _listed(client)["tiles"]
    system.rows = lambda statement: APRIL
    refreshed = _refresh(client, tile["id"]).json()["data"]

    assert (listed["result"], listed["refresh_error"]) == (tile["result"], None)
    assert (refreshed["result"]["rows"], refreshed["refresh_error"]) == (APRIL, None)


def test_a_result_is_given_while_the_semantic_layer_serves_no_build(
    client: TestClient, system: FakeSemanticProject, dashboard_directory: Path
) -> None:
    """Reading the dashboard asks the semantic layer nothing; a refresh that
    cannot run keeps the result and says why."""
    tile = _add(client, _orders_by_status(system)).json()["data"]
    kept = _files(dashboard_directory, tile["id"])
    system.current_build_id = None
    since = len(system.calls)

    [listed] = _listed(client)["tiles"]
    refreshed = _refresh(client, tile["id"]).json()["data"]

    assert (listed["result"], listed["refresh_error"]) == (tile["result"], None)
    assert refreshed["result"] == tile["result"]
    assert refreshed["refresh_error"]["message"] == (
        "The query could not be run: the semantic project serves no build yet: run "
        "the compile job, or promote a valid build in Hopsworks"
    )
    assert _queried(system, since) == []
    assert set(kept) < set(_files(dashboard_directory, tile["id"]))


def test_a_refresh_beyond_what_runs_at_once_is_told_to_retry(
    client: TestClient, system: FakeSemanticProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    monkeypatch.setattr(service, "REFRESH_WAIT_SECONDS", 0.0)
    for _ in range(service.REFRESHES):
        assert service._slots.acquire(blocking=False)
    try:
        busy = _refresh(client, tile["id"])
    finally:
        for _ in range(service.REFRESHES):
            service._slots.release()

    assert busy.status_code == 429
    assert busy.headers["Retry-After"] == str(service.RETRY_AFTER_SECONDS)
    assert _refresh(client, tile["id"]).status_code == 200


def test_a_refresh_that_waited_for_another_of_the_same_tile_runs_nothing_again(
    client: TestClient, system: FakeSemanticProject
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    ran = _executed(system)
    answers: list[dict[str, Any]] = []
    key = (tile["id"], SCIENTIST)

    with service._refreshing(*key):
        waiting = threading.Thread(
            target=contextvars.copy_context().run,
            args=(
                lambda: answers.append(
                    service.refresh_tile(tile["id"], SCIENTIST, _token(SCIENTIST))
                ),
            ),
        )
        waiting.start()
        deadline = time.monotonic() + 10
        while service._tile_locks[key].users < 2:
            assert time.monotonic() < deadline, "the refresh never reached the lock"
            time.sleep(0.01)
        # What the refresh that holds the lock leaves when it ends.
        dashboard_files.files().write_result(
            tile["id"], SCIENTIST, {**tile["result"], "rows": APRIL}
        )
    waiting.join(timeout=10)

    [answer] = answers
    assert answer["result"]["rows"] == APRIL
    assert _executed(system) == ran
    assert key not in service._tile_locks


def test_a_lock_is_kept_only_while_a_refresh_holds_or_waits_for_it(
    client: TestClient, system: FakeSemanticProject
) -> None:
    tiles = [
        _add(client, _orders_by_status(system)).json()["data"],
        _add(client, _low_stock(system, SCIENTIST)).json()["data"],
    ]
    system.failing_metrics = {"sales_orders.order_count": "no"}

    for tile in tiles:
        for member in (SCIENTIST, COLLEAGUE):
            assert _refresh(client, tile["id"], member).status_code == 200

    assert service._tile_locks == {}


def test_a_tile_outlives_its_conversation(
    client: TestClient, system: FakeSemanticProject
) -> None:
    source = _orders_by_status(system)
    tile = _add(client, source).json()["data"]

    assert conversation_dal.delete_conversation(source[0], SCIENTIST)
    system.rows = lambda statement: APRIL
    refreshed = _refresh(client, tile["id"]).json()["data"]

    assert refreshed["result"]["rows"] == APRIL
    assert refreshed["source"] == {
        "conversation_id": None,
        "message_id": None,
        "available": False,
    }
    assert tiles.get_tile(tile["id"])["message_id"] == source[1]


# ---------------------------------------------------------------------------
# Renaming and removing
# ---------------------------------------------------------------------------


def test_any_member_who_may_chat_renames_a_tile(
    client: TestClient, system: FakeSemanticProject
) -> None:
    tile = _add(client, _orders_by_status(system)).json()["data"]
    path = f"/api/dashboard/tiles/{tile['id']}"

    renamed = client.patch(
        path, json={"title": "  Orders by   status, March "}, headers=_as(COLLEAGUE)
    )

    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["data"]["title"] == "Orders by status, March"
    assert renamed.json()["data"]["result"] is None, "a rename checks no result"
    for title in ("", "   ", "x" * 201):
        refused = client.patch(path, json={"title": title}, headers=_as(SCIENTIST))
        assert refused.status_code == 422, title
    missing = client.patch(
        f"/api/dashboard/tiles/{uuid.uuid4()}",
        json={"title": "Orders"},
        headers=_as(SCIENTIST),
    )
    assert missing.status_code == 404
    [listed] = _listed(client)["tiles"]
    assert (listed["title"], listed["result"]["rows"]) == (
        "Orders by status, March",
        MARCH,
    )


def test_a_removed_tile_takes_every_result_with_it_and_leaves_the_conversation(
    client: TestClient, system: FakeSemanticProject, dashboard_directory: Path
) -> None:
    source = _orders_by_status(system)
    tile = _add(client, source).json()["data"]
    path = f"/api/dashboard/tiles/{tile['id']}"
    assert _refresh(client, tile["id"], OWNER).status_code == 200

    removed = client.delete(path, headers=_as(COLLEAGUE))

    assert removed.status_code == 204
    assert _listed(client)["tiles"] == []
    assert not (dashboard_directory / "dashboard" / tile["id"]).exists()
    assert conversation_dal.get_conversation(source[0], SCIENTIST) is not None
    assert client.delete(path, headers=_as(COLLEAGUE)).status_code == 404
    assert _refresh(client, tile["id"]).status_code == 404
    assert (
        client.delete(
            "/api/dashboard/tiles/not-a-uuid", headers=_as(SCIENTIST)
        ).status_code
        == 422
    )
    assert _add(client, source).status_code == 201, "the answer can be added again"


# ---------------------------------------------------------------------------
# Who may
# ---------------------------------------------------------------------------


def test_a_member_without_chat_reads_and_changes_nothing(
    client: TestClient, system: FakeSemanticProject
) -> None:
    source = _orders_by_status(system)
    tile = _add(client, source).json()["data"]
    path = f"/api/dashboard/tiles/{tile['id']}"
    observer = _as(OBSERVER)

    refused = [
        client.get("/api/dashboard", headers=observer),
        client.get("/api/dashboard?results=false", headers=observer),
        _add(client, source, OBSERVER),
        client.patch(path, json={"title": "Mine"}, headers=observer),
        _refresh(client, tile["id"], OBSERVER),
        client.delete(path, headers=observer),
    ]

    assert [response.status_code for response in refused] == [403] * 6
    assert all("chat:use" in response.json()["detail"] for response in refused)
    assert client.get("/api/dashboard").status_code == 401
    assert client.get("/api/dashboard", headers=_as("stranger")).status_code == 403
    assert _listed(client, OWNER)["tiles"][0]["title"] == BY_STATUS


def test_in_the_app_the_dashboard_s_routes_run_without_the_graph(
    app_graph: AppGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The routes are bound to no generation (``route_graph.json``): adding,
    refreshing and reading a tile read RonDB, the files and the semantic
    layer only. The customer's key is tagged PII, and its tile is added like
    any other."""
    with app_graph.seed():
        fake, _ = wwi_system(pii=[("sales_orders", "customer_id")])
    the_chat = chat(fake, FakeAsk([]))
    monkeypatch.setattr(service, "chat", lambda: the_chat)
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(identity.member_roles, "role", ROLES.get)
    app = FastAPI(
        dependencies=[
            Depends(authz.authorize),
            Depends(graph_binding.bind_graph, scope="function"),
        ]
    )
    app.add_middleware(authz.IdentityMiddleware)
    graph_binding.register_handlers(app)
    graph_binding.install(
        app, app_graph.service, lease_name=app_graph.lease_name, holder="app"
    )
    app.include_router(dashboard.router, prefix="/api")
    served = TestClient(app)
    added = _add(served, _per_customer(fake))

    assert added.status_code == 201, added.text
    tile = added.json()["data"]
    fake.rows = lambda statement: [{"customer_id": 7, "order_count": 4}]
    refreshed = _refresh(served, tile["id"])
    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()["data"]["result"]["rows"] == [
        {"customer_id": 7, "order_count": 4}
    ]
    [listed] = _listed(served)["tiles"]
    assert listed["result"] == refreshed.json()["data"]["result"]


def test_the_routes_are_in_both_route_tables() -> None:
    permissions = authz.route_permissions()
    kinds = graph_binding.route_graph()
    expected = {
        "GET /api/dashboard": graph_binding.NONE,
        "POST /api/dashboard/tiles": graph_binding.NONE,
        "PATCH /api/dashboard/tiles/{}": graph_binding.NONE,
        "DELETE /api/dashboard/tiles/{}": graph_binding.NONE,
        "POST /api/dashboard/tiles/{}/refresh": graph_binding.NONE,
    }

    for route, kind in expected.items():
        assert permissions[route] == {"chat:use"}, route
        assert kinds[route] == kind, route
    assert sorted(route for route in kinds if "/dashboard" in route) == sorted(expected)
    assert sorted(r for r in permissions if "/dashboard" in r) == sorted(expected)
