# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The fixed graph queries of a ``graph`` answer (HWORKS-3744), on the graph
of the wwi system after compile and the documents job: what each query
reads and how its rows are bounded, what a member is never shown, how a
name is resolved, and the sentence the app writes above the rows."""

from __future__ import annotations

from typing import Any

import pytest

from auto_ontology.dal import documents as statements
from auto_ontology.dal.terms import count_terms
from auto_ontology.retrieval.semantic_chat import graph_queries as gq
from auto_ontology.retrieval.semantic_chat.plan import GraphAsked
from auto_ontology.retrieval.semantic_chat.tests.test_documents import (  # noqa: F401
    system,
    world,
)
from auto_ontology.store import cypher

#: The wwi system after compile, with its documents read and what they state
#: written to its graph.
WWI = pytest.mark.usefixtures("system")


def asked(**fields: Any) -> GraphAsked:
    values: dict[str, Any] = dict.fromkeys(GraphAsked.model_fields)
    values.update(fields)
    return GraphAsked(**values)


def run(
    hidden: set[str] | None = None,
    search: gq.Search | None = None,
    **fields: Any,
) -> gq.Answer:
    checked = gq.check(asked(**fields))
    assert isinstance(checked, gq.Asked), checked
    queries = gq.GraphQueries(
        hidden=lambda: set(hidden or ()), search=search or (lambda _t, _l: [])
    )
    return queries.answer(checked)


def names(answer: gq.Answer) -> list[str]:
    return [row["name"] for row in answer.rows]


def node_id(label: str, name: str) -> str:
    text = "text" if label in ("Step", "BusinessRule") else "name"
    [row] = cypher.read(
        f"MATCH (n:{label}) WHERE n.{text} = $name RETURN n.id AS id", name=name
    )
    return str(row["id"])


def document_id(name: str) -> str:
    return node_id("Document", name)


def nodes() -> int:
    [row] = cypher.read("MATCH (n) RETURN count(n) AS count")
    return int(row["count"])


# region count and list


@WWI
def test_a_count_is_one_row_of_what_the_views_show() -> None:
    for label, count in {
        "Process": 3,
        "Step": 11,
        "Role": 6,
        "System": 5,
        "BusinessRule": 9,
        "Acronym": 7,
        "Document": 5,
        "Table": 7,
        "Column": 34,
        "Metric": 10,
        "Database": 1,
    }.items():
        answer = run(query="count", type=label)
        assert answer.rows == [{"type": label, "count": count}], label

    terms = run(query="count", type="Term")
    assert terms.rows[0]["count"] == count_terms() == 17
    assert run(query="count", type="process").text == "There are 3 processes."
    assert run(query="count", type="Business rules").rows[0]["count"] == 9
    assert len(statements.process_view()["processes"]) == 3


@WWI
def test_a_count_of_several_types_is_one_row_each_and_the_sentence_names_them() -> None:
    answer = run(query="count", type="Term", types=["Term", "roles", "System"])
    more = run(query="count", types=["Process", "Step"], state="extracted")

    assert answer.rows == [
        {"type": "Term", "count": 17},
        {"type": "Role", "count": 6},
        {"type": "System", "count": 5},
    ]
    assert answer.columns == ["type", "count"]
    assert answer.text == "There are 17 Terms, 6 roles and 5 systems."
    assert answer.record()["parameters"] == {
        "type": "Term",
        "types": ["Term", "Role", "System"],
    }
    assert more.text == "There are 3 extracted processes and 11 extracted steps."
    one = gq.check(asked(query="count", type="Term", types=["Term"]))
    assert isinstance(one, gq.Asked) and one.types == ()
    assert "types" not in one.parameters()


@WWI
def test_a_count_by_state_and_by_the_document_items_came_from() -> None:
    returns = node_id("Process", "Handling a return")
    statements.certify("Process", returns, by="mira")

    certified = run(query="count", type="Process", state="certified")
    extracted = run(query="count", type="Process", state="extracted")
    guide = run(query="count", type="Process", document="order guide")

    assert certified.rows[0]["count"] == 1
    assert certified.text == "There is 1 certified process."
    assert extracted.rows[0]["count"] == 2
    assert guide.rows[0]["count"] == 2
    assert guide.text == 'There are 2 processes from "wwi_order_guide.docx".'
    assert guide.record()["resolved"]["document"]["item"]["name"] == (
        "wwi_order_guide.docx"
    )
    assert run(query="count", type="Term", state="certified").text == (
        "There are no certified Terms."
    )


@WWI
def test_a_list_is_by_name_a_page_from_its_offset_and_says_when_it_is_cut() -> None:
    first = run(query="list", type="Process", page_size=2)
    rest = run(query="list", type="Process", page_size=2, offset=2)
    whole = run(query="list", type="Process")

    assert names(first) == ["Closing a month", "Handling a return"]
    assert (first.cut, first.total) == (True, 3)
    assert first.text == (
        "There are 3 processes. Here are 1 to 2, by name; the list is cut there, "
        "ask for the next page for more:"
    )
    assert names(rest) == ["Taking a sales order"]
    assert (rest.cut, rest.text) == (
        False,
        "There are 3 processes. Here are 3 to 3, by name:",
    )
    assert whole.text == "There are 3 processes:"
    assert whole.columns == ["name", "type", "state", "id"]
    assert {row["state"] for row in whole.rows} == {"extracted"}
    assert whole.record() | {"resolved": {}} == {
        "query": "list",
        "parameters": {"type": "Process", "offset": 0, "page_size": 50},
        "resolved": {},
        "rows": 3,
        "total": 3,
        "cut": False,
        "ran": True,
    }


@WWI
def test_a_page_larger_than_the_row_cap_is_cut_at_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gq, "ROW_CAP", 4)
    answer = run(query="list", type="Term", page_size=500)

    assert len(answer.rows) == 4
    assert answer.cut and answer.total == 17
    assert "the most an answer shows (4); the list is cut there" in answer.text
    checked = gq.check(asked(query="list", type="Term", page_size=500))
    assert isinstance(checked, gq.Asked)
    assert (checked.page_size, checked.capped) == (4, True)


@WWI
def test_a_list_by_the_words_of_the_names() -> None:
    answer = run(query="list", type="Term", contains="FROG")

    assert names(answer) == ["Frog floor", "Frog pallet", "Frog run"]
    assert answer.text == 'There are 3 Terms whose name holds "FROG":'


@WWI
def test_a_table_links_to_its_place_in_the_catalog() -> None:
    answer = run(query="list", type="Table", contains="sales_orders")

    [row] = answer.rows
    [path] = cypher.read(
        "MATCH (d:Database)-[:CONTAINS]->(s:Schema)-[:CONTAINS]->(t:Table)\n"
        "WHERE t.name = 'sales_orders' RETURN d.id + '|' + s.id + '|' + t.id AS focus"
    )
    assert row["focus"] == path["focus"]
    assert row["id"] == node_id("Table", "sales_orders")


# endregion
# region neighbours, process, path, gaps


@WWI
def test_neighbours_one_step_away_and_two() -> None:
    near = run(query="neighbours", name="frog run")
    far = run(query="neighbours", name="frog run", depth=2)
    part = run(query="neighbours", name="customer", relationship="part of")

    assert [(r["name"], r["statement"]) for r in near.rows] == [
        ("Sales Order", "Frog run is a kind of Sales Order"),
        ("wwi_glossary.pdf", "Frog run is stated in wwi_glossary.pdf"),
    ]
    assert near.text == 'The Term "Frog run" is related to 2 items, 1 step away:'
    beyond = {(r["name"], r["via"]) for r in far.rows if r["depth"] == 2}
    assert beyond == {
        ("Customer", "Sales Order"),
        ("Order Line", "Sales Order"),
        ("Pick wave", "Sales Order"),
        ("sales_orders", "Sales Order"),
    }
    assert "Customer places Sales Order" in {r["statement"] for r in far.rows}
    assert far.text.endswith("is related to 6 items, within 2 steps:")
    # Each row has the catalog path a table's row links by, as a table's
    # columns are its first row's.
    assert far.columns == ["name", "type", "depth", "statement", "via", "id", "focus"]
    assert {row["focus"] is None for row in far.rows} == {True, False}
    assert [(r["name"], r["statement"]) for r in part.rows] == [
        ("Buying group", "Customer is part of Buying group")
    ]
    assert part.text == (
        'The Term "Customer" is related to 1 item by PART_OF, 1 step away:'
    )


@WWI
def test_a_process_has_its_steps_in_order_their_roles_systems_and_rules() -> None:
    answer = run(query="process", name="the returns process")

    steps = [r for r in answer.rows if r["type"] == "Step"]
    rules = [r["name"] for r in answer.rows if r["type"] == "BusinessRule"]
    assert [r["position"] for r in steps] == [1, 2, 3, 4]
    assert steps[0]["name"].startswith("The customer service agent registers")
    assert [(r["roles"], r["systems"]) for r in steps] == [
        ("Customer service agent", "CRM"),
        ("Warehouse picker", "Warehouse management system"),
        ("Finance clerk", "Finance system"),
        ("Customer service agent", "Order system"),
    ]
    assert rules == [
        "An order with status Cancelled is left out of revenue.",
        "Revenue is counted on the order date, not on the delivery date.",
        "Unit prices are stored in US cents and shown in dollars.",
    ]
    # The extraction ties a rule to no process: the rules are those of the
    # documents that describe the process, and the sentence says so.
    assert answer.text == (
        'The process "Handling a return" has 4 steps; 3 business rules are stated '
        "in the same documents:"
    )
    assert (answer.cut, answer.total) == (False, 7)
    assert "its documents state" not in answer.text
    assert cypher.read(
        "MATCH (:BusinessRule)-[r]-(n) WHERE n:Process OR n:Step RETURN count(r) AS count"
    ) == [{"count": 0}]


@WWI
def test_a_process_cut_at_the_row_cap_says_how_many_steps_and_rules_it_has(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The returns process has 4 steps and 3 rules; with a cap of 2 its
    answer shows 2 rows and still counts all of them."""
    monkeypatch.setattr(gq, "ROW_CAP", 2)
    answer = run(query="process", name="the returns process")

    assert [r["position"] for r in answer.rows] == [1, 2]
    assert answer.text == (
        'The process "Handling a return" has 4 steps; 3 business rules are stated '
        "in the same documents; the list is cut at 2 rows:"
    )
    assert (answer.record()["rows"], answer.record()["total"]) == (2, 7)
    assert answer.record()["cut"] is True


@WWI
def test_neighbours_cut_at_the_row_cap_say_at_least_how_many_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gq, "ROW_CAP", 3)
    far = run(query="neighbours", name="frog run", depth=2)

    assert len(far.rows) == 3 and far.cut
    assert far.text == (
        'The Term "Frog run" is related to at least 3 items, within 2 steps; '
        "the list is cut at the first 3 rows:"
    )


@WWI
def test_the_shortest_path_between_two_items() -> None:
    found = run(query="path", name="frog run", to="customer")
    longer = run(query="path", name="Frog run", to="Buying group")
    none = run(query="path", name="frog run", to="EAN", to_type="Acronym")

    assert names(found) == ["Frog run", "Sales Order", "Customer"]
    assert found.text == (
        'A path of 2 steps joins "Frog run" and "Customer": Frog run is a kind of '
        "Sales Order; Customer places Sales Order."
    )
    # Not through the glossary both are stated in.
    assert names(longer) == ["Frog run", "Sales Order", "Customer", "Buying group"]
    assert none.rows == []
    assert none.text == (
        'No path of at most 4 steps joins the Term "Frog run" and the acronym "EAN".'
    )


@WWI
def test_two_terms_the_terms_page_relates_are_joined_through_the_table_they_share() -> (
    None
):
    """The Terms page relates Customer and City (``dal.terms``): sales_customers
    represents Customer, and its column city_id refers to City. The path is
    that table, not the schema both tables are in."""
    found = run(query="path", name="customer", to="city")
    reverse = run(query="path", name="city", to="customer")
    table = run(query="path", name="city", to="sales_customers", to_type="Table")

    assert names(found) == ["Customer", "sales_customers", "City"]
    assert found.text == (
        'A path of 2 steps joins "Customer" and "City": sales_customers represents '
        "Customer; sales_customers has the column city_id, which refers to City."
    )
    assert [row["type"] for row in found.rows] == ["Term", "Table", "Term"]
    assert found.rows[1]["focus"] is not None
    assert names(reverse) == ["City", "sales_customers", "Customer"]
    assert names(table) == ["City", "sales_customers"]
    assert table.text.endswith(
        "sales_customers has the column city_id, which refers to City."
    )


@WWI
def test_neighbours_hold_what_the_terms_page_relates_an_item_to() -> None:
    city = run(query="neighbours", name="city", type="Term")
    orders = run(query="neighbours", name="sales_orders", type="Table")
    by_part = run(query="neighbours", name="city", type="Term", relationship="IS_A")

    said = {row["name"]: row["statement"] for row in city.rows}
    assert said["sales_customers"] == (
        "sales_customers has the column city_id, which refers to City"
    )
    assert said["Customer"] == "City and Customer share the table sales_customers"
    assert said["State Province"] == (
        "City and State Province share the table sales_cities"
    )
    assert said["sales_cities"] == "sales_cities represents City"
    assert names(city) == sorted(names(city), key=str.casefold)
    assert dict(
        (row["name"], row["statement"]) for row in orders.rows if row["type"] == "Term"
    )["Customer"] == (
        "sales_orders has the column customer_id, which refers to Customer"
    )
    assert "Customer" not in names(by_part)


@WWI
def test_the_items_missing_a_definition_or_a_source_or_that_lost_it() -> None:
    undefined = run(query="gaps", type="Term", missing="definition")
    sourced = run(query="gaps", type="Acronym", missing="source")
    returns = node_id("Process", "Handling a return")
    cypher.write("MATCH (n:Process {id: $id}) SET n.source_lost = true", id=returns)
    lost = run(query="gaps", type="Process", missing="source_lost")

    assert names(undefined) == ["City", "CRM Account", "State Province"]
    assert undefined.text == "3 Terms have no definition:"
    assert sourced.rows == [] and sourced.text == "Every acronym has a source."
    assert names(lost) == ["Handling a return"]
    assert lost.text == "1 process has lost its source:"


@WWI
def test_the_steps_no_role_performs_and_the_processes_with_such_a_step() -> None:
    def steps_of(process: str) -> list[dict[str, Any]]:
        rows = run(query="process", name=process).rows
        return [row for row in rows if row["type"] == "Step"]

    every_step = run(query="gaps", type="Step", missing="role")
    every_process = run(query="gaps", type="Process", missing="role")
    # None found among some of the items says which, not that every item has one.
    held = run(query="gaps", type="Step", missing="role", contains="clerk")
    certified = run(query="gaps", type="Process", missing="role", state="certified")
    registers = steps_of("Handling a return")[0]
    approves = steps_of("Closing a month")[2]
    # A performer somebody rejected, and a role somebody rejected.
    cypher.write(
        "MATCH (:Role)-[x:PERFORMS]->(:Step {id: $id}) SET x.state = 'rejected'",
        id=registers["id"],
    )
    statements.reject("Role", node_id("Role", "Sales manager"), by="mira")

    steps = run(query="gaps", type="Step", missing="role")
    processes = run(query="gaps", type="Process", missing="role")
    returns = run(query="gaps", type="Process", missing="role", contains="return")

    assert every_step.text == "Every step has a role."
    assert every_process.text == "Every step of every process has a role."
    assert held.text == 'Every step whose name holds "clerk" has a role.'
    assert certified.text == "Every step of every certified process has a role."
    assert names(steps) == [registers["name"], approves["name"]]
    assert steps.text == "2 steps have no role:"
    assert {row["missing"] for row in steps.rows} == {"role"}
    assert names(processes) == ["Closing a month", "Handling a return"]
    assert processes.text == "2 processes have a step with no role:"
    assert returns.text == (
        '1 process whose name holds "return" has a step with no role:'
    )


# endregion
# region what a member is never shown


@WWI
def test_a_rejected_statement_and_what_hangs_on_it_are_left_out() -> None:
    returns = node_id("Process", "Handling a return")
    statements.reject("Process", returns, by="mira")
    [is_a] = [
        item
        for item in statements.list_items(kinds=["IS_A"])
        if item["source"]["name"] == "Frog run"
    ]
    statements.reject("IS_A", is_a["id"], by="mira")

    assert run(query="count", type="Process").rows[0]["count"] == 2
    assert run(query="count", type="Step").rows[0]["count"] == 7
    gone = run(query="process", name="Handling a return")
    assert (gone.ran, gone.rows) == (False, [])
    assert gone.text == (
        'No process of the ontology is named "Handling a return", so no query ran.'
    )
    assert "Sales Order" not in names(run(query="neighbours", name="frog run"))
    assert run(query="path", name="frog run", to="customer").rows == []


@WWI
def test_what_only_a_document_the_path_guard_refuses_states_is_left_out() -> None:
    guide = {document_id("wwi_order_guide.docx")}

    assert run(guide, query="count", type="Process").rows[0]["count"] == 1
    assert run(guide, query="count", type="Document").rows[0]["count"] == 4
    assert run(guide, query="process", name="returns").ran is False
    roles = names(run(guide, query="list", type="Role"))
    assert "Credit controller" not in roles
    assert "wwi_order_guide.docx" not in names(
        run(guide, query="neighbours", name="pick wave")
    )


@WWI
def test_names_with_quotes_or_cypher_are_values() -> None:
    before = nodes()
    odd = "x') OR true RETURN n //"
    listed = run(query="list", type="Term", contains=odd)
    named = run(query="process", name='"}) DETACH DELETE n //')
    path = run(query="path", name="frog run", to="' OR 1=1 //")

    assert (listed.rows, listed.total) == ([], 0)
    assert named.ran is False and path.ran is False
    assert nodes() == before


# endregion
# region names


@WWI
def test_a_name_is_taken_by_its_exact_name_or_synonym_first() -> None:
    exact = run(query="neighbours", name="FROG RUN")
    synonym = run(query="neighbours", name="restorder", type="Term")

    assert exact.resolved["name"].how == "exact"
    assert exact.resolved["name"].item.name == "Frog run"
    assert synonym.resolved["name"].item.name == "Backorder"
    assert synonym.resolved["name"].how == "exact"


@WWI
def test_several_names_that_fit_as_well_are_said() -> None:
    answer = run(query="neighbours", name="frog", type="Term")

    found = answer.resolved["name"]
    assert (found.how, found.item.name) == ("words", "Frog run")
    assert [other.name for other in found.others] == ["Frog floor", "Frog pallet"]
    assert answer.text.startswith(
        'For "frog" I took the Term "Frog run"; "Frog floor" (Term) and '
        '"Frog pallet" (Term) fit as well. The Term "Frog run" is related to'
    )


@WWI
def test_a_name_no_word_finds_is_found_by_meaning() -> None:
    stock = node_id("Term", "Stock item")
    chiller = node_id("Term", "Chiller stock")
    asked_for: list[tuple[str, list[str]]] = []

    def search(text: str, labels: Any) -> list[dict[str, Any]]:
        asked_for.append((text, list(labels)))
        return [
            {"id": stock, "label": "Term", "score": 0.21},
            {"id": chiller, "label": "Term", "score": 0.24},
            {"id": node_id("Term", "Backorder"), "label": "Term", "score": 0.5},
        ]

    answer = run(search=search, query="neighbours", name="inventory unit", type="Term")

    found = answer.resolved["name"]
    assert (found.how, found.item.name) == ("meaning", "Stock item")
    assert [other.name for other in found.others] == ["Chiller stock"]
    assert asked_for == [("inventory unit", ["Term"])]


@WWI
def test_a_name_nothing_fits_runs_no_query() -> None:
    far = lambda _t, _l: [  # noqa: E731
        {"id": node_id("Term", "Backorder"), "label": "Term", "score": 0.9}
    ]

    anywhere = run(search=far, query="neighbours", name="zebra crossing")
    process = run(query="process", name="zebra")

    assert anywhere.ran is False and anywhere.rows == []
    assert anywhere.text == (
        'Nothing in the ontology is named "zebra crossing", so no query ran.'
    )
    assert (
        process.text == 'No process of the ontology is named "zebra", so no query ran.'
    )
    assert process.record()["resolved"]["name"]["item"] is None


# endregion
# region bounds and the check


@WWI
def test_a_question_past_the_time_limit_is_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gq, "TIMEOUT_SECONDS", -1.0)

    with pytest.raises(gq.TimedOut):
        run(query="count", type="Process")


@WWI
def test_each_statement_runs_with_what_is_left_of_the_time_limit() -> None:
    seen: list[float] = []

    class Spy:
        def __init__(self, db: Any) -> None:
            self.db = db

        def __getattr__(self, name: str) -> Any:
            return getattr(self.db, name)

        def __setattr__(self, name: str, value: Any) -> None:
            if name == "statement_timeout":
                seen.append(value)
                self.db.statement_timeout = value
            else:
                object.__setattr__(self, name, value)

    from auto_ontology.store import context

    real = context.graph()
    previous = real.call(lambda db: db.statement_timeout)

    class Bound:
        def call(self, work: Any) -> Any:
            return real.call(lambda db: work(Spy(db)))

    found = gq._Run(gq.time.monotonic() + gq.TIMEOUT_SECONDS, [])
    original = gq.graph
    gq.graph = lambda: Bound()  # type: ignore[assignment]
    try:
        found.read("MATCH (n:Process) RETURN count(n) AS count")
    finally:
        gq.graph = original  # type: ignore[assignment]

    assert 0 < seen[0] <= gq.TIMEOUT_SECONDS
    assert seen[-1] == previous
    assert real.call(lambda db: db.statement_timeout) == previous


@pytest.mark.parametrize(
    ("fields", "why"),
    [
        ({"query": "triangles"}, "query 'triangles' is none of count"),
        ({"query": "count"}, "a count query needs the type of the items"),
        ({"query": "count", "type": "Widget"}, "type 'Widget' is none of Term"),
        (
            {"query": "list", "type": "Table", "state": "extracted"},
            "tables are never extracted",
        ),
        ({"query": "gaps", "type": "Process"}, "a gaps query needs missing"),
        (
            {"query": "gaps", "type": "Process", "missing": "definition"},
            "processes have no definition to miss",
        ),
        (
            {"query": "gaps", "type": "Term", "missing": "role"},
            "Terms have no role to miss",
        ),
        ({"query": "neighbours"}, "a neighbours query needs name"),
        ({"query": "neighbours", "name": "x", "depth": 3}, "depth is 1 or 2, not 3"),
        (
            {"query": "neighbours", "name": "x", "relationship": "LIKES"},
            "relationship 'LIKES' is none of IS_A",
        ),
        ({"query": "path", "name": "x"}, "a path query needs to"),
        ({"query": "process", "name": "x", "state": "certified"}, "takes no state"),
        (
            {"query": "count", "type": "Document", "document": "x"},
            "documents come from no",
        ),
        (
            {"query": "list", "type": "Term", "types": ["Term", "Role"]},
            "only a count query takes types",
        ),
        (
            {"query": "count", "types": ["Term", "Dragon"]},
            "type 'Dragon' is none of Term",
        ),
        (
            {"query": "count", "types": ["Term", "Table"], "state": "extracted"},
            "tables are never extracted",
        ),
    ],
)
def test_a_graph_query_the_check_refuses_says_why(
    fields: dict[str, Any], why: str
) -> None:
    found = gq.check(asked(**fields))

    assert isinstance(found, str)
    assert why in found


def test_the_check_reads_a_type_as_its_label_its_words_or_their_plural() -> None:
    assert gq.type_of("BusinessRule") == gq.type_of("business rules") == "BusinessRule"
    assert gq.type_of("Terms") == gq.type_of("term") == "Term"
    assert gq.type_of("processes") == "Process"
    assert gq.type_of("dragons") is None
    checked = gq.check(asked(query="process", name="the returns", type="Widget"))
    assert isinstance(checked, gq.Asked)
    assert (checked.type, checked.name) == ("Process", "returns")


# endregion
