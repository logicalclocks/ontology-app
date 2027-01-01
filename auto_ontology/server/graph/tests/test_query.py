# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""``POST /api/graph/query`` and ``GET /api/graph/stores``: a member's
read-only Cypher on the served generation or the project's copy, through
the app's identity check, route permissions and graph binding."""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import relate
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.agent import link
from auto_ontology.graph import reader
from auto_ontology.hopsworks import identity
from auto_ontology.server import authz, graph_binding
from auto_ontology.server.agent_chat import service as agent_chat
from auto_ontology.server.agent_chat import turns
from auto_ontology.server.entities.tests.test_router import KEY, _signed
from auto_ontology.server.graph import query
from auto_ontology.server.graph import router as graph
from auto_ontology.store import context, history, project_copy
from auto_ontology.store.allowlist import ALLOWLIST
from auto_ontology.store.graph_schema import GRAPH_MODEL
from auto_ontology.store.testing import AppGraph

#: The system's owner, a Data owner who is not, an Observer and a Data
#: scientist.
OWNER, ANNA, OLLE, SARA = "owner", "anna", "olle", "sara"


def _seed(app_graph: AppGraph) -> None:
    with app_graph.seed():
        context.graph().write(
            "CREATE (:Term {id: 't-order', name: 'Order', source: 'semantic',"
            " description: 'A customer order of the wwi order desk.'})"
            "-[:RELATED_TO {id: 'r1'}]->"
            "(:Term {id: 't-line', name: 'Order line', source: 'semantic'})"
        )
        context.graph().write(
            "CREATE (:Rule {id: 'rule-1', name: 'Credit hold', tag: 'PII'})"
        )


def _copy(app_graph: AppGraph, copies: Path, scratch: Path) -> Path:
    head = history.head(app_graph.lineage.store)
    built = project_copy.publish(
        app_graph.lineage.files.root / f"checkpoint-{head.id}",
        head,
        copies,
        ALLOWLIST,
        system=app_graph.lineage.system,
        model=GRAPH_MODEL,
        accepted=project_copy.accepted_in(app_graph.lineage.store),
        scratch=scratch,
    )
    assert built is not None
    return built


@pytest.fixture
def copies(tmp_path: Path) -> Path:
    return tmp_path / "copies"


@pytest.fixture
def roles() -> dict[str, str]:
    """Each member's ontology role, which a test may change."""
    return {OWNER: "admin", ANNA: "admin", OLLE: "reader", SARA: "editor"}


@pytest.fixture
def app(
    app_graph: AppGraph,
    copies: Path,
    roles: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[FastAPI]:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.setenv(identity.HOME_ENV, f"/hopsfs/Users/{OWNER}")
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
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
    app.include_router(graph.router, prefix="/api")
    store = app_graph.lineage.store
    app.state.cypher_copies = query.CopyReaders(
        find=lambda: reader.project_copy(copies, store=store)
    )
    _seed(app_graph)
    yield app
    app.state.cypher_copies.close()


@pytest.fixture
def ask(app: FastAPI) -> Callable[..., Any]:
    client = TestClient(app)

    def asking(who: str, statement: str, **body: Any) -> Any:
        return client.post(
            "/api/graph/query", json={"query": statement, **body}, headers=_signed(who)
        )

    return asking


@pytest.fixture
def copied(app_graph: AppGraph, copies: Path, tmp_path: Path) -> Path:
    return _copy(app_graph, copies, tmp_path / "scratch")


COUNT_RULES = "MATCH (r:Rule) RETURN count(r) AS rules"


def test_the_owner_reads_the_served_generation(ask, app_graph: AppGraph) -> None:
    answer = ask(OWNER, "MATCH (t:Term) RETURN t.name, t.description ORDER BY t.name")

    assert answer.status_code == 200, answer.text
    body = answer.json()
    head = app_graph.service.head
    assert (body["store"], body["generation"], body["checkpoint_id"]) == (
        "graph",
        head.generation,
        head.id,
    )
    assert body["columns"] == ["t.name", "t.description"]
    assert body["rows"] == [
        ["Order", "A customer order of the wwi order desk."],
        ["Order line", None],
    ]
    assert body["truncated"] is False and body["ms"] >= 0
    assert ask(OWNER, COUNT_RULES).json()["rows"] == [[1]]


def test_a_data_owner_who_is_not_the_owner_reads_the_project_copy(
    ask, app_graph: AppGraph, copied: Path
) -> None:
    head = app_graph.service.head
    answer = ask(ANNA, COUNT_RULES)
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert (body["store"], body["generation"], body["rows"]) == (
        "copy",
        head.generation,
        [[0]],
    )
    assert ask(ANNA, "MATCH (t:Term) RETURN count(t) AS n").json()["rows"] == [[2]]

    refused = ask(ANNA, COUNT_RULES, store="graph")
    assert refused.status_code == 403
    assert "project's copy" in refused.json()["detail"]

    owned = ask(OWNER, COUNT_RULES, store="copy").json()
    assert (owned["store"], owned["rows"]) == ("copy", [[0]])


def test_only_a_data_owner_and_the_systems_owner_use_the_cypher_tab(
    app: FastAPI, ask, app_graph: AppGraph, copied: Path, roles: dict[str, str]
) -> None:
    """An Observer and a Data scientist neither read the stores nor run a
    statement on either; the system's owner does as a Data scientist too,
    and reads the served graph."""
    client = TestClient(app)
    for who in (OLLE, SARA):
        stores = client.get("/api/graph/stores", headers=_signed(who))
        assert stores.status_code == 403, stores.text
        assert "cypher:query" in stores.json()["detail"]
        for store in ({}, {"store": "copy"}, {"store": "graph"}):
            refused = ask(who, COUNT_RULES, **store)
            assert refused.status_code == 403, refused.text
            assert "cypher:query" in refused.json()["detail"]

    roles[OWNER] = "editor"
    owned = ask(OWNER, COUNT_RULES)
    assert owned.status_code == 200, owned.text
    assert (owned.json()["store"], owned.json()["rows"]) == ("graph", [[1]])
    assert ask(OWNER, COUNT_RULES, store="copy").json()["rows"] == [[0]]
    stores = client.get("/api/graph/stores", headers=_signed(OWNER))
    assert stores.status_code == 200, stores.text
    assert stores.json()["owner"] is True
    head = app_graph.service.head
    assert stores.json()["stores"][0]["generation"] == head.generation


def test_before_a_copy_is_built_a_member_is_told_so(ask) -> None:
    answer = ask(ANNA, COUNT_RULES)
    assert answer.status_code == 409
    assert "not built yet" in answer.json()["detail"]


@pytest.mark.parametrize(
    ("statement", "says"),
    [
        ("CREATE (:Rule {id: 'rule-2'})", "write a statement that reads"),
        (
            "MERGE (t:Term {id: 't-new', name: 'New', source: 'manual'}) RETURN t",
            "No write operations are allowed",
        ),
        (
            "MATCH (t:Term {id: 't-order'}) SET t.name = 'Purchase' RETURN t",
            "No write operations are allowed",
        ),
        (
            "MATCH (t:Term {id: 't-line'}) DETACH DELETE t",
            "write a statement that reads",
        ),
    ],
)
def test_nothing_writes_on_either_store(
    ask, app_graph: AppGraph, copied: Path, statement: str, says: str
) -> None:
    """relate refuses a write on a store opened read-only; one that does not
    end with RETURN cannot take the appended LIMIT and is not run."""
    head = history.head(app_graph.lineage.store)

    for who in (OWNER, ANNA):
        refused = ask(who, statement)
        assert refused.status_code == 400, refused.text
        assert says in refused.json()["detail"]

    assert history.head(app_graph.lineage.store) == head
    names = ask(OWNER, "MATCH (t:Term) RETURN t.name AS name ORDER BY name").json()
    assert names["rows"] == [["Order"], ["Order line"]]
    assert ask(ANNA, "MATCH (t:Term) RETURN count(t) AS n").json()["rows"] == [[2]]


@pytest.mark.parametrize(
    ("statement", "says"),
    [
        ("LOAD CSV FROM 'file:///etc/hostname' AS line RETURN line", "LOAD CSV"),
        ("load  csv from 'file:///etc/hostname' as line return line", "LOAD CSV"),
        ("CALL db.createLabel('Secret')", "CALL db.createLabel"),
        ("MATCH (t:Term) RETURN t; MATCH (r:Rule) RETURN r", "syntax error"),
        ("MATCH (t:Term RETURN t", "syntax error"),
    ],
)
def test_a_refused_statement_answers_400_with_the_reason(
    ask, statement: str, says: str
) -> None:
    refused = ask(OWNER, statement)
    assert refused.status_code == 400
    assert says in refused.json()["detail"]


@pytest.mark.parametrize(
    ("statement", "refused"),
    [
        ("LOAD/* the wwi desk */CSV FROM 'x.csv' AS line RETURN line", "LOAD CSV"),
        ("LOAD // the wwi desk\nCSV FROM 'x.csv' AS line RETURN line", "LOAD CSV"),
        ("// it's the wwi desk\nLOAD CSV FROM 'x.csv' AS l RETURN l // '", "LOAD CSV"),
        ("RETURN 'a\\\\' AS s UNION LOAD CSV FROM 'x.csv' AS s RETURN s", "LOAD CSV"),
        (
            "MATCH (t:Term) CALL (t) { LOAD CSV FROM 'x.csv' AS l RETURN l } RETURN l",
            "LOAD CSV",
        ),
        ("CALL db./* wwi */createLabel('Secret')", "db.createLabel"),
        ("CALL db . createLabel('Secret')", "db.createLabel"),
        ("CALL `db.createLabel`('Secret')", "db.createLabel"),
        ("CALL `db`.`createLabel`('Secret')", "db.createLabel"),
        ("call db.createProperty('secret')", "db.createProperty"),
        ("CALL { CALL db.createLabel('Secret') } RETURN 1 AS n", "db.createLabel"),
        ("OPTIONAL CALL tx.setMetaData({desk: 'wwi'})", "tx.setMetaData"),
        ("CALL apoc.create.addLabels([], ['Secret'])", "apoc.create.addLabels"),
        ("CALL dbms.listConfig() YIELD name RETURN name", "dbms.listConfig"),
        (
            "CALL db.labels() YIELD label CALL db.checkpoint() RETURN label",
            "db.checkpoint",
        ),
        (
            "MATCH (t:Term) WITH * CALL db.createLabel('Secret') RETURN t",
            "db.createLabel",
        ),
        ("MATCH (t:Term) with * call db.createLabel('x') RETURN t", "db.createLabel"),
        (
            "MATCH (t:Term) WITH DISTINCT * CALL db.createLabel('x') RETURN t",
            "db.createLabel",
        ),
        (
            "CALL db.labels() YIELD * CALL db.createLabel('x') RETURN label",
            "db.createLabel",
        ),
        (
            "MATCH (t:Term) WHERE t.name = 'Order' CALL db.createLabel('x') RETURN t",
            "db.createLabel",
        ),
        (
            "MATCH (t:Term) WHERE t.rank = 1 CALL db.createLabel('x') RETURN t",
            "db.createLabel",
        ),
        ("UNWIND [1] AS call CALL db.createLabel('x') RETURN call", "db.createLabel"),
        (
            "CALL () { WITH 1 AS as LOAD CSV FROM 'x.csv' AS l RETURN l } RETURN l",
            "LOAD CSV",
        ),
        (
            "WITH 1 AS as LOAD CSV FROM 'x.csv' AS l RETURN l",
            "LOAD CSV",
        ),
        (
            "MATCH (t:Term) WITH collect(t) AS terms CALL db.createLabel('x') "
            "RETURN terms",
            "db.createLabel",
        ),
    ],
)
def test_no_comment_or_quoting_hides_load_csv_or_a_procedure_call(
    statement: str, refused: str
) -> None:
    with pytest.raises(query.Refused, match=refused.replace(".", r"\.")):
        query.check(statement)


@pytest.mark.parametrize(
    "statement",
    [
        "MATCH (t:Term) WHERE coalesce(t.description, '') <> 'LOAD CSV FROM the desk' "
        "RETURN count(t) AS n",
        'RETURN "CALL db.createLabel(\\"Secret\\")" AS said, 2 AS n',
        "MATCH (t:Term) // LOAD CSV and CALL db.createLabel('x') are not run\n"
        "RETURN count(t) AS n",
        "MATCH (t:Term) /* CALL db.createLabel('x') */ RETURN count(t) AS n",
        "RETURN 'it\\'s LOAD CSV' AS said, 2 AS n",
        "UNWIND [1] AS call WITH call + 1 AS n RETURN n",
        "MATCH (t:Term) WITH count(t) AS n CALL (n) { RETURN n AS m } RETURN m AS n",
        "UNWIND [2] AS call RETURN call AS desk",
        "UNWIND [2] AS call WITH call WHERE call > 1 RETURN DISTINCT call",
        "UNWIND [1] AS call RETURN [x IN [call] | x + call][0] AS n, call AS desk, 2",
        "UNWIND [2] AS call RETURN CASE WHEN call = 2 THEN call ELSE 0 END AS n",
        "UNWIND [1] AS call RETURN 2 * call AS desk",
        "UNWIND [2] AS call WITH call, call * call AS desk RETURN desk / call AS n",
    ],
)
def test_a_read_that_only_mentions_them_runs(ask, statement: str) -> None:
    answer = ask(OWNER, statement)

    assert answer.status_code == 200, answer.text
    assert answer.json()["rows"][0][-1] == 2


def test_a_variable_named_call_is_multiplied(ask) -> None:
    answer = ask(OWNER, "UNWIND [2] AS call RETURN 2 * call AS desk")

    assert answer.status_code == 200, answer.text
    assert answer.json()["rows"] == [[4]]


def test_the_procedures_that_read_are_called_at_any_depth(ask) -> None:
    labels = ask(OWNER, "CALL db.labels() YIELD label RETURN label ORDER BY label")
    nested = ask(
        OWNER,
        "CALL { CALL `db`.`labels`() YIELD label RETURN label } "
        "RETURN label ORDER BY label",
    )

    assert labels.status_code == 200, labels.text
    assert ["Term"] in labels.json()["rows"]
    assert nested.json()["rows"] == labels.json()["rows"]


def test_relate_itself_refuses_load_csv_and_has_no_option_for_it(
    tmp_path: Path,
) -> None:
    """relate 1.7.0, without ``RELATE_LOAD_CSV_DIR``, reads no local or
    remote file; its ``connect`` takes no option for that or for
    procedures, so :func:`query.check` refuses them too. ``create`` says
    whether the open may create the store."""
    relate.connect(str(tmp_path / "store")).close()
    db = relate.connect(str(tmp_path / "store"), read_only=True)
    try:
        for source, says in (
            ("file:///etc/hostname", "LOAD CSV file unavailable"),
            ("http://127.0.0.1:9/rows.csv", "remote sources are not enabled"),
        ):
            with pytest.raises(relate.Error, match=says):
                db.execute(f"LOAD CSV FROM '{source}' AS line RETURN line")
    finally:
        db.close()
    assert set(inspect.signature(relate.connect).parameters) == {
        "database",
        "namespace",
        "read_only",
        "preview",
        "create",
    }


def test_one_trailing_semicolon_is_one_statement(ask) -> None:
    answer = ask(OWNER, "MATCH (t:Term) RETURN count(t) AS n;")
    assert answer.status_code == 200, answer.text
    assert answer.json()["rows"] == [[2]]


def test_parameters_are_passed(ask) -> None:
    answer = ask(
        OWNER,
        "MATCH (t:Term {name: $name}) RETURN t.id AS id",
        parameters={"name": "Order line"},
    )
    assert answer.json()["rows"] == [["t-line"]]


def test_the_rows_are_capped_and_the_cap_bounds_the_work(
    ask, monkeypatch: pytest.MonkeyPatch
) -> None:
    capped = ask(OWNER, "UNWIND range(1, 500) AS n RETURN n", limit=10).json()
    assert capped["rows"] == [[n] for n in range(1, 11)]
    assert capped["truncated"] is True

    own = ask(OWNER, "UNWIND range(1, 500) AS n RETURN n LIMIT 5").json()
    assert (len(own["rows"]), own["truncated"]) == (5, False)

    exact = ask(OWNER, "UNWIND range(1, 3) AS n RETURN n", limit=3).json()
    assert (len(exact["rows"]), exact["truncated"]) == (3, False)

    # Four million rows: materialised in full they run past this limit.
    monkeypatch.setattr(query, "TIMEOUT_SECONDS", 1.0)
    vast = ask(
        OWNER, "UNWIND range(1, 2000) AS a UNWIND range(1, 2000) AS b RETURN a, b"
    )
    assert vast.status_code == 200, vast.text
    assert (len(vast.json()["rows"]), vast.json()["truncated"]) == (200, True)

    for limit in (0, query.MAX_LIMIT + 1):
        assert ask(OWNER, "RETURN 1 AS n", limit=limit).status_code == 422


def test_relate_materialises_a_subquery_so_wrapping_bounds_nothing(
    tmp_path: Path,
) -> None:
    """Why the cap is a ``LIMIT`` appended and not the statement wrapped in
    ``CALL () { ... } RETURN * LIMIT n``: relate 1.7.0 builds the whole
    subquery first, and refuses one whose ``RETURN`` is not aliased."""
    relate.connect(str(tmp_path / "store")).close()
    db = relate.connect(str(tmp_path / "store"), read_only=True)
    try:
        vast = "UNWIND range(1, 2000) AS a UNWIND range(1, 2000) AS b RETURN a, b"
        with pytest.raises(relate.DataError, match="single value"):
            db.execute(f"CALL () {{ {vast} }} RETURN * LIMIT 3")
        assert len(db.execute(f"{vast}\nLIMIT 3").fetchall()) == 3
        with pytest.raises(relate.ProgrammingError, match="must be aliased"):
            db.execute("CALL () { UNWIND [1] AS n RETURN n + 1 } RETURN * LIMIT 3")
    finally:
        db.close()


def test_past_the_time_limit_the_statement_stops_and_the_reader_is_kept(
    ask, app_graph: AppGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(query, "TIMEOUT_SECONDS", 0.2)
    slow = (
        "UNWIND range(1, 2000) AS a UNWIND range(1, 2000) AS b "
        "UNWIND range(1, 50) AS c RETURN count(*) AS n"
    )

    stopped = ask(OWNER, slow)

    assert stopped.status_code == 408, stopped.text
    assert "ran past 0.2 s" in stopped.json()["detail"]
    assert ask(OWNER, "MATCH (t:Term) RETURN count(t) AS n").json()["rows"] == [[2]]
    with app_graph.service.reading() as view:
        assert view.call(lambda db: db.statement_timeout) is None


def test_a_pod_runs_two_statements_at_once_and_one_on_the_graph_store(
    ask, copied: Path
) -> None:
    assert query._graph_slots.acquire(blocking=False)
    try:
        assert ask(OWNER, COUNT_RULES).status_code == 429
        assert ask(OWNER, COUNT_RULES, store="copy").status_code == 200
    finally:
        query._graph_slots.release()
    assert query._slots.acquire(blocking=False)
    assert query._slots.acquire(blocking=False)
    try:
        busy = ask(ANNA, COUNT_RULES)
        assert busy.status_code == 429
        assert "at once" in busy.json()["detail"]
    finally:
        query._slots.release()
        query._slots.release()
    assert ask(ANNA, COUNT_RULES).status_code == 200


def test_nodes_relationships_and_paths_come_back_as_json(ask) -> None:
    body = ask(
        OWNER,
        "MATCH p = (a:Term {id: 't-order'})-[r:RELATED_TO]->(b)"
        " RETURN a, r, p, date('2026-12-05') AS day",
    ).json()

    order, related, path, day = body["rows"][0]
    assert order["labels"] == ["Term"]
    assert (order["properties"]["id"], order["properties"]["name"]) == (
        "t-order",
        "Order",
    )
    assert (related["type"], related["properties"]["id"]) == ("RELATED_TO", "r1")
    assert [node["properties"]["id"] for node in path["nodes"]] == ["t-order", "t-line"]
    assert [link["type"] for link in path["relationships"]] == ["RELATED_TO"]
    assert day == "2026-12-05"


def test_a_long_value_is_cut(ask) -> None:
    body = ask(
        OWNER, "RETURN reduce(s = '', n IN range(1, 5000) | s + 'x') AS s"
    ).json()
    (cell,) = body["rows"][0]
    assert len(cell) == query.CELL_CHARACTERS + len("...")
    assert body["truncated"] is True


def test_an_oversized_nested_value_is_cut(ask) -> None:
    body = ask(
        OWNER,
        "RETURN [n IN range(1, 100000) | {line: n, desk: 'wwi order desk'}] AS lines,"
        " 2 AS n",
    ).json()

    lines, n = body["rows"][0]
    assert lines.startswith('[{"desk":"wwi order desk","line":1},{"desk":')
    assert len(lines) == query.CELL_CHARACTERS + len("...")
    assert (n, body["truncated"]) == (2, True)


def test_the_rows_stop_at_the_answers_bytes_column_names_included(
    ask, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(query, "ANSWER_BYTES", 60_000)

    body = ask(
        OWNER,
        "UNWIND range(1, 100) AS n "
        "RETURN n AS line, reduce(s = '', x IN range(1, 1000) | s + 'å') AS note",
    ).json()

    answer = json.dumps(
        [body["columns"], body["rows"]], ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert len(answer) <= 60_000 < len(answer) + 2020
    assert len(body["rows"]) == 29 and body["truncated"] is True


def test_a_statement_with_its_own_limit_runs_under_the_deadline(
    ask, monkeypatch: pytest.MonkeyPatch
) -> None:
    own = ask(OWNER, "UNWIND range(1, 500) AS n RETURN n LIMIT 10", limit=10).json()
    assert (len(own["rows"]), own["truncated"]) == (10, False)

    above = ask(OWNER, "UNWIND range(1, 500) AS n RETURN n LIMIT 300", limit=10)
    assert above.status_code == 400, above.text
    assert "LIMIT 300 is above the 10 rows asked for" in above.json()["detail"]

    monkeypatch.setattr(query, "TIMEOUT_SECONDS", 0.2)
    slow = ask(
        OWNER,
        "UNWIND range(1, 2000) AS a UNWIND range(1, 2000) AS b "
        "UNWIND range(1, 50) AS c RETURN count(*) AS n LIMIT 1",
    )
    assert slow.status_code == 408, slow.text


class _Seen:
    """A read-only connection that keeps each statement it is given."""

    def __init__(self, db: relate.Connection) -> None:
        self._db = db
        self.statements: list[str] = []

    @property
    def statement_timeout(self) -> float | None:
        return self._db.statement_timeout

    @statement_timeout.setter
    def statement_timeout(self, seconds: float | None) -> None:
        self._db.statement_timeout = seconds

    def execute(self, statement: str, parameters: dict[str, Any]) -> relate.Cursor:
        self.statements.append(statement)
        return self._db.execute(statement, parameters)


@pytest.fixture
def seen(tmp_path: Path) -> Iterator[_Seen]:
    relate.connect(str(tmp_path / "store")).close()
    db = relate.connect(str(tmp_path / "store"), read_only=True)
    try:
        yield _Seen(db)
    finally:
        db.close()


@pytest.mark.parametrize(
    ("statement", "says"),
    [
        (
            "UNWIND range(1, 2000) AS a UNWIND range(1, 2000) AS b "
            "RETURN a, b LIMIT 4000000",
            "LIMIT 4000000 is above the 10 rows asked for",
        ),
        ("CALL db.labels()", "give a procedure call YIELD and RETURN"),
        ("MATCH (t:Term) RETURN t LIMIT $rows", "without a LIMIT of its own"),
    ],
)
def test_a_statement_that_cannot_take_the_limit_is_refused_unrun(
    seen: _Seen, statement: str, says: str
) -> None:
    """relate builds every row of a statement before the first is read:
    run as written, the first would build four million of them."""
    with pytest.raises(query.Refused, match=says):
        query.run(seen, statement, {"rows": 5}, 10)

    assert seen.statements == [
        f"EXPLAIN\n{statement}\nLIMIT 11",
        f"EXPLAIN\n{statement}",
    ]


def test_relate_refuses_a_subquery_that_answers_no_clause_after_it(
    ask, seen: _Seen
) -> None:
    statement = "CALL () { UNWIND range(1, 10) AS n RETURN n }"

    with pytest.raises(relate.ProgrammingError, match="must conclude with RETURN"):
        query.run(seen, statement, None, 10)

    assert all(s.startswith("EXPLAIN\n") for s in seen.statements)
    assert ask(OWNER, statement).status_code == 400


def test_a_statement_with_a_limit_of_its_own_within_the_rows_asked_runs_as_written(
    seen: _Seen,
) -> None:
    statement = "UNWIND range(1, 500) AS n RETURN n ORDER BY n DESC LIMIT 4"

    answer = query.run(seen, statement, None, 10)

    assert seen.statements == [
        f"EXPLAIN\n{statement}\nLIMIT 11",
        f"EXPLAIN\n{statement}",
        statement,
    ]
    assert (answer.rows, answer.truncated) == ([[500], [499], [498], [497]], False)


#: The wwi order desk's four rows as a union, each branch of one row.
FOUR_ROWS = (
    "RETURN 'order' AS desk UNION ALL RETURN 'line' AS desk "
    "UNION ALL RETURN 'pick' AS desk UNION ALL RETURN 'ship' AS desk"
)


#: Unions whose first branch ends in a name spelled as a keyword: an
#: alias, a property or a grouping key.
KEYWORD_NAMED_UNIONS = [
    "WITH 2 AS with RETURN with AS desk UNION RETURN 3 AS desk",
    "WITH {with: 2} AS m RETURN m.with AS desk UNION ALL RETURN 3 AS desk",
    "UNWIND ['order', 'line'] AS desk RETURN desk, count(*) AS limit "
    "UNION ALL RETURN 'pick' AS desk, 1 AS limit",
    "WITH {distinct: 'wwi'} AS m RETURN m.distinct AS where "
    "UNION RETURN 'order' AS where",
]


@pytest.mark.parametrize(
    "statement",
    [
        FOUR_ROWS,
        f"{FOUR_ROWS} LIMIT 1",
        "MATCH (t:Term) RETURN t.name AS n union MATCH (r:Rule) RETURN r.name AS n",
        "RETURN {desk: 'wwi'} AS m UNION RETURN {desk: 'order'} AS m",
        "RETURN count(*) AS n /* the desk */ UNION ALL RETURN 2 AS n",
        "CALL () { RETURN 1 AS n } RETURN n UNION RETURN 2 AS n",
        f"RETURN 1 AS n LIMIT 1 NEXT {FOUR_ROWS}",
        f"CALL () {{ RETURN 1 AS n }} RETURN n LIMIT 1 NEXT {FOUR_ROWS}",
        *KEYWORD_NAMED_UNIONS,
        *(f"{union} LIMIT 1" for union in KEYWORD_NAMED_UNIONS),
    ],
)
def test_a_union_of_the_statements_own_branches_is_refused(
    ask, seen: _Seen, statement: str
) -> None:
    """relate puts an appended LIMIT on the last branch alone: LIMIT 1
    after the four branches of the wwi union answers all four rows. Its
    plan shows the union, however the branches name their columns, and
    nothing is run but the plan."""
    with pytest.raises(query.Refused, match="UNION is not run here"):
        query.run(seen, query.check(statement), None, 1)
    assert seen.statements
    assert all(s.startswith("EXPLAIN\n") for s in seen.statements)

    refused = ask(OWNER, statement, limit=1)
    assert refused.status_code == 400, refused.text
    assert "caps only the last branch of a union" in refused.json()["detail"]


@pytest.mark.parametrize(
    ("statement", "rows"),
    [
        (
            "CALL () { RETURN 'order' AS desk UNION ALL RETURN 'line' AS desk } "
            "RETURN desk ORDER BY desk",
            [["line"], ["order"]],
        ),
        (
            "CALL () { CALL () { RETURN 'order' AS desk UNION RETURN 'line' AS desk } "
            "RETURN desk } RETURN desk ORDER BY desk",
            [["line"], ["order"]],
        ),
        ("UNWIND [2] AS union RETURN union AS n", [[2]]),
        ("UNWIND [2] AS union WITH union RETURN 1 + union AS n", [[3]]),
        ("WITH {union: 2} AS m RETURN m.union AS n", [[2]]),
        ("RETURN 'one UNION two' AS said // UNION ALL", [["one UNION two"]]),
    ],
)
def test_a_union_inside_a_subquery_or_a_name_union_runs(
    ask, statement: str, rows: list[list[Any]]
) -> None:
    answer = ask(OWNER, statement)

    assert answer.status_code == 200, answer.text
    assert answer.json()["rows"] == rows


@pytest.mark.parametrize(
    "statement",
    [
        "WITH {with: 2} AS desk, 3 AS call RETURN desk.with * call AS orders",
        "WITH 2 AS with, 3 AS call RETURN with * call AS orders",
        "WITH {with: 2, call: 3} AS desk RETURN desk.with * desk.call AS orders",
        "UNWIND [3] AS call WITH call AS where RETURN 2 * where AS orders",
        "WITH 2 AS union, 3 AS call RETURN union * call AS orders",
        "UNWIND [3] AS call RETURN 2 * call AS orders ORDER BY call DESC",
    ],
)
def test_a_name_spelled_as_a_keyword_before_a_multiplication_runs(
    ask, statement: str
) -> None:
    """The wwi order desk's six orders, from a property, an alias or a
    variable spelled as a clause's keyword, multiplied by one named
    ``call``."""
    answer = ask(OWNER, statement)

    assert answer.status_code == 200, answer.text
    assert answer.json()["rows"] == [[6]]


@pytest.mark.parametrize(
    ("statement", "called", "planned"),
    [
        (
            "MATCH (t:Term) WITH t.name AS with CALL db.createLabel('Secret') "
            "RETURN with",
            "db.createLabel",
            True,
        ),
        (
            "WITH {with: 2} AS desk, 3 AS call CALL db.createLabel('Secret') "
            "RETURN desk",
            "db.createLabel",
            True,
        ),
        (
            "WITH 1 AS where CALL db.createLabel('Secret') RETURN 2 * where AS desk",
            "db.createLabel",
            True,
        ),
        (
            "WITH 'wwi' AS limit CALL tx.setMetaData({desk: limit}) "
            "RETURN limit AS desk",
            "tx.setMetaData",
            True,
        ),
        (
            "WITH {with: 2} AS m WITH m.with AS return "
            "CALL apoc.create.addLabels([], ['Secret']) YIELD node RETURN node",
            "apoc.create.addLabels",
            False,
        ),
        (
            "CALL () { WITH 1 AS with CALL db.createLabel('Secret') "
            "RETURN with AS desk } RETURN desk",
            "db.createLabel",
            False,
        ),
        (
            "RETURN COUNT { WITH 1 AS limit CALL db.createLabel('Secret') "
            "RETURN limit } AS n",
            "db.createLabel",
            False,
        ),
        (
            "WITH 1 AS as CALL db.createLabel('Secret') RETURN as AS desk",
            "db.createLabel",
            True,
        ),
        (
            "CALL () { WITH 1 AS as CALL db.createLabel('Secret') "
            "RETURN as AS desk } RETURN desk",
            "db.createLabel",
            False,
        ),
        (
            "RETURN COUNT { WITH 1 AS as CALL db.createLabel('Secret') "
            "RETURN as } AS n",
            "db.createLabel",
            False,
        ),
        (
            "WITH 1 AS as CALL { CALL db.createLabel('Secret') } RETURN as AS desk",
            "db.createLabel",
            False,
        ),
        (
            "CALL () { WITH 1 AS call CALL wwiDesk('Secret') "
            "RETURN call AS desk } RETURN desk",
            "wwiDesk",
            False,
        ),
    ],
)
def test_a_call_after_a_keyword_named_alias_is_refused(
    ask, seen: _Seen, statement: str, called: str, planned: bool
) -> None:
    """A procedure that writes, called after a WITH whose last name is
    spelled as a keyword, is refused by the statement's text, and where
    relate's plan shows the call, by the plan alone too, before anything
    runs. The plan shows neither a subquery's clauses nor a call of
    ``apoc.*``."""
    says = f"CALL {called} is not run here"
    with pytest.raises(query.Refused, match=says.replace(".", r"\.")):
        query.check(statement)
    refused = ask(OWNER, statement)
    assert refused.status_code == 400, refused.text
    assert says in refused.json()["detail"]

    if planned:
        with pytest.raises(query.Refused, match=says.replace(".", r"\.")):
            query.run(seen, statement, None, 10)
        assert seen.statements == [f"EXPLAIN\n{statement}\nLIMIT 11"]


@pytest.mark.parametrize(
    ("statement", "says"),
    [
        ("LOAD CSV FROM 'file:///wwi_orders.csv' AS line RETURN line", "LOAD CSV"),
        ("CALL db.createLabel('Secret')", "CALL db.createLabel"),
        ("OPTIONAL CALL tx.setMetaData({desk: 'wwi'})", "CALL tx.setMetaData"),
        (
            "RETURN 1 AS n UNION ALL MATCH (t:Term) RETURN count(t) AS n LIMIT 1",
            "UNION",
        ),
    ],
)
def test_the_plan_refuses_what_it_shows_before_anything_runs(
    seen: _Seen, statement: str, says: str
) -> None:
    with pytest.raises(query.Refused, match=f"{says} is not run here"):
        query.run(seen, statement, None, 10)

    assert all(s.startswith("EXPLAIN\n") for s in seen.statements)


@pytest.mark.parametrize(
    "statement",
    [
        "WITH true AS call RETURN call AND (true) AS orders LIMIT 2",
        "WITH true AS call RETURN call OR (false) AS orders",
        "WITH true AS call RETURN call XOR (false) AS orders",
        "WITH 'wwi order' AS call RETURN call CONTAINS ('order') AS orders",
        "WITH 2 AS call RETURN call IN ([2]) AS orders",
        "WITH 2 AS call WITH call WHERE (call > 1) RETURN call > 1 AS orders",
    ],
)
def test_a_variable_named_call_before_an_operator_and_a_parenthesis_runs(
    ask, statement: str
) -> None:
    """Whether the wwi order desk has orders, from a variable named
    ``call`` followed by an operator or a keyword and ``(``, which no
    procedure is named."""
    answer = ask(OWNER, statement)

    assert answer.status_code == 200, answer.text
    assert answer.json()["rows"] == [[True]]


def test_only_a_limit_last_in_the_top_operators_details_caps_the_rows() -> None:
    """relate 1.7.0 lists a grouping key named ``limit`` among the
    operator's details, before ``aggregation``."""
    grouped = "3 item(s), keys: limit, skip, aggregation"
    assert not query._limited({"operator": "EagerAggregation", "details": grouped})
    capped = {"operator": "EagerAggregation", "details": f"{grouped}, limit"}
    assert query._limited(capped)


def test_a_statement_relate_cannot_read_answers_its_own_error(seen: _Seen) -> None:
    with pytest.raises(relate.ProgrammingError, match="expected RightParen") as error:
        query.run(seen, "MATCH (t:Term RETURN t", None, 10)

    assert "EXPLAIN" not in str(error.value)


class _Records:
    """A read-only connection whose one statement returns ``records``."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.statement_timeout: float | None = None
        self.columns = list(records[0])

    def execute(self, statement: str, parameters: dict[str, Any]) -> _Records:
        return self

    def fetchmany(self, size: int) -> list[dict[str, Any]]:
        return self.records[:size]

    def consume(self) -> Any:
        top = {"operator": "ProduceResults", "details": "1 item(s), limit"}
        return SimpleNamespace(plan={"root": top})


class _Shelves(list):
    """The shelves of the wwi order desk, made as they are read."""

    def __init__(self, shelves: int, seconds: float = 0.0) -> None:
        super().__init__()
        self.shelves = shelves
        self.seconds = seconds
        self.read = 0

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for shelf in range(self.shelves):
            time.sleep(self.seconds)
            self.read += 1
            yield {"shelf": shelf, "desk": "wwi"}


def test_a_value_is_converted_only_as_far_as_its_cut() -> None:
    shelves = _Shelves(1_000_000)

    answer = query.run(_Records([{"shelves": shelves}]), "RETURN 1", None, 10)

    ((cell,),) = answer.rows
    assert cell.endswith("...") and answer.truncated is True
    assert shelves.read < 500


def test_the_deadline_runs_through_the_conversion_of_the_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(query, "TIMEOUT_SECONDS", 0.2)
    shelves = _Shelves(300, seconds=0.01)
    db = _Records([{"shelves": shelves}])

    with pytest.raises(query.TimedOut):
        query.run(db, "RETURN 1", None, 10)
    assert shelves.read < 100
    assert db.statement_timeout is None


class _SlowRecord(dict):
    """A row of the wwi order desk whose values take a while to read."""

    reads = 0

    def __getitem__(self, column: str) -> Any:
        time.sleep(0.01)
        _SlowRecord.reads += 1
        return super().__getitem__(column)


def test_the_deadline_runs_through_rows_of_strings_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(query, "TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(_SlowRecord, "reads", 0)
    db = _Records([_SlowRecord(desk="wwi") for _ in range(300)])

    with pytest.raises(query.TimedOut):
        query.run(db, "RETURN 'wwi' AS desk", None, 300)
    assert _SlowRecord.reads < 100


class _Late(_Records):
    """A connection whose rows arrive after the deadline."""

    def fetchmany(self, size: int) -> list[dict[str, Any]]:
        time.sleep(0.3)
        return []


def test_rows_read_after_the_deadline_are_not_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(query, "TIMEOUT_SECONDS", 0.2)

    with pytest.raises(query.TimedOut):
        query.run(_Late([{"desk": "wwi"}]), "RETURN 'wwi' AS desk", None, 10)


def test_the_stores_say_who_reads_what(
    app: FastAPI, app_graph: AppGraph, copies: Path, tmp_path: Path
) -> None:
    client = TestClient(app)
    head = app_graph.service.head

    owned = client.get("/api/graph/stores", headers=_signed(OWNER)).json()
    assert owned == {
        "owner": True,
        "stores": [
            {"store": "graph", "generation": head.generation, "checkpoint_id": head.id},
            {"store": "copy", "generation": None, "checkpoint_id": None},
        ],
    }

    _copy(app_graph, copies, tmp_path / "scratch")
    seen = client.get("/api/graph/stores", headers=_signed(ANNA)).json()
    assert seen == {
        "owner": False,
        "stores": [
            {"store": "copy", "generation": head.generation, "checkpoint_id": head.id}
        ],
    }


def test_a_newer_copy_replaces_the_one_open(
    app_graph: AppGraph, copies: Path, tmp_path: Path
) -> None:
    store = app_graph.lineage.store
    readers = query.CopyReaders(find=lambda: reader.project_copy(copies, store=store))
    _seed(app_graph)
    _copy(app_graph, copies, tmp_path / "scratch")
    try:
        with readers.reading() as (first, snapshot):
            with app_graph.seed("later"):
                context.graph().write(
                    "CREATE (:Term {id: 't-wave', name: 'Pick wave', source: 'manual'})"
                )
            _copy(app_graph, copies, tmp_path / "scratch-2")
            with readers.reading() as (second, newer):
                assert second.head.generation == first.head.generation + 1
                count = "MATCH (t:Term) RETURN count(t) AS n"
                assert newer.read(count) == [{"n": 3}]
            assert snapshot.read(count) == [{"n": 2}]
        with pytest.raises(Exception, match="not running|has ended"):
            snapshot.read(count)
    finally:
        readers.close()


def test_the_app_owner_is_the_member_whose_home_the_app_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(identity.HOME_ENV, "/hopsfs/Users/meb10000/")
    assert identity.app_owner() == "meb10000"
    monkeypatch.delenv(identity.HOME_ENV)
    assert identity.app_owner() is None


def _by_agent(who: str, key: str) -> dict[str, str]:
    """The headers of the agent's request for ``who``, whose page is live."""
    session = turns.keep(who, f"token-of-{who}")
    return {**link.sign(who, key), link.SESSION_HEADER: session}


def test_the_chat_agent_reads_the_served_graph_for_whoever_may_chat(
    app: FastAPI, copied: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Data scientist reads it through the agent and not by themselves; an
    Observer, who may not chat, reads nothing through the agent either."""
    key = "ab" * 32
    monkeypatch.setattr(agent_chat, "key", lambda: key)
    client = TestClient(app)

    def asked(who: str, **body: Any) -> Any:
        return client.post(
            "/api/graph/query",
            json={"query": COUNT_RULES, **body},
            headers=_by_agent(who, key),
        )

    read = asked(SARA)
    assert read.status_code == 200, read.text
    assert (read.json()["store"], read.json()["rows"]) == ("graph", [[1]])
    assert asked(SARA, store="copy").json()["rows"] == [[0]]

    refused = asked(OLLE)
    assert refused.status_code == 403
    assert "cypher:query" in refused.json()["detail"]
    assert asked("stranger").status_code == 403

    no_session = client.post(
        "/api/graph/query",
        json={"query": COUNT_RULES},
        headers=link.sign(SARA, key),
    )
    assert no_session.status_code == 401

    forged = client.post(
        "/api/graph/query",
        json={"query": COUNT_RULES},
        headers=_by_agent(SARA, "cd" * 32),
    )
    assert forged.status_code == 401


def test_the_chat_agents_signature_opens_no_other_graph_route(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "ab" * 32
    monkeypatch.setattr(agent_chat, "key", lambda: key)
    client = TestClient(app)

    for method, path in (("GET", "/api/graph/stores"), ("POST", "/api/graph/restore")):
        refused = client.request(method, path, headers=_by_agent(ANNA, key))
        assert refused.status_code == 401, (path, refused.text)
