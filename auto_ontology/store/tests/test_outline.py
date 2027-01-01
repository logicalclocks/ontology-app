# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The Markdown a project copy holds beside its store."""

from __future__ import annotations

from pathlib import Path

import relate

from auto_ontology.store import outline

_GRAPH = (
    "CREATE (d:Database {id: 'd', name: 'wwi'})-[:CONTAINS]->"
    "(s:Schema {id: 's', name: 'sales'})-[:CONTAINS]->"
    "(x:Table {id: 'x', name: 'orders', description: 'One row per order.'}),"
    "(x)-[:CONTAINS]->(:Column {id: 'c1', name: 'order_id', data_type: 'bigint',"
    " ordinal_position: 1}),"
    "(x)-[:CONTAINS]->(:Column {id: 'c2', name: 'status', data_type: 'string',"
    " description: 'Where | it is', ordinal_position: 2}),"
    "(o:Term {id: 't1', name: 'Order', description: 'A customer order.',"
    " synonyms: ['purchase']}),"
    "(b:Term {id: 't2', name: 'Backorder'}),"
    "(x)-[:REPRESENTS]->(o), (b)-[:IS_A]->(o),"
    "(m:Metric {id: 'm', name: 'order_count', label: 'Orders'})-[:READS]->(x),"
    "(p:Process {id: 'p', name: 'Returns'})-[:HAS_STEP]->"
    "(st:Step {id: 'st', position: 1, text: 'Receive the parcel.'}),"
    "(:Role {id: 'r', name: 'Clerk'})-[:PERFORMS]->(st),"
    "(:BusinessRule {id: 'br', text: 'Refund within 14 days.'})-[:ABOUT]->(o),"
    "(:Acronym {id: 'a', name: 'SKU', description: 'Stock keeping unit.'}),"
    "(:ContextFile {id: 'cf', path: 'policies/refunds.md',"
    " body: 'Refunds need a receipt.'}),"
    "(:Document {id: 'doc', name: 'Credit policy.pdf', kinds: ['policy']}),"
    "(:Document {id: 'hb', name: 'Handbook.md', kinds: ['guide']}),"
    "(:BusinessRule {id: 'b2', text: 'No credit above 10,000.', document_id: 'doc'}),"
    "(:BusinessRule {id: 'b3', text: 'Pick oldest first.', document_id: 'hb'})"
)


def _written(tmp_path: Path, graph: str = _GRAPH) -> Path:
    store = tmp_path / "copy"
    db = relate.connect(str(store))
    if graph:
        db.execute(graph)
    db.close()
    reader = relate.connect(str(store), read_only=True)
    try:
        outline.write_context(reader, store)
        outline.write_views(reader, store, system="shop", generation=7)
    finally:
        reader.close()
    return store


def test_the_views_say_what_the_store_holds(tmp_path: Path) -> None:
    views = _written(tmp_path) / outline.VIEWS

    index = (views / "index.md").read_text()
    assert index.startswith("# The shop ontology, generation 7")
    assert "2 terms" in index and "1 metrics" in index
    terms = (views / "terms.md").read_text()
    assert "## Order [not reviewed]\n\nA customer order.\n" in terms
    assert "- Other names: purchase" in terms
    assert "- Tables: orders" in terms
    assert "## Backorder" in terms and "- A kind of Order" in terms
    assert "- Reads: orders" in (views / "metrics.md").read_text()
    assert "1. Receive the parcel. (Clerk)" in (views / "processes.md").read_text()
    assert "Refund within 14 days. (about Order)" in (views / "rules.md").read_text()
    assert "- SKU: Stock keeping unit." in (views / "acronyms.md").read_text()


def test_tables_are_read_as_feature_groups_not_from_the_views(tmp_path: Path) -> None:
    views = _written(tmp_path) / outline.VIEWS

    assert not (views / "tables.md").exists()
    assert not (views / "tables").exists()
    assert "list_tables" in (views / "index.md").read_text()


def test_the_context_files_are_at_their_paths_with_a_default_agents_file(
    tmp_path: Path,
) -> None:
    context = _written(tmp_path) / outline.CONTEXT

    assert (context / "policies" / "refunds.md").read_text() == (
        "Refunds need a receipt."
    )
    agents = (context / "AGENTS.md").read_text()
    assert agents == outline.DEFAULT_AGENTS
    assert "list_tables" in agents and "hops " not in agents


def test_an_agents_file_written_is_the_one_the_copy_holds(tmp_path: Path) -> None:
    graph = "CREATE (:ContextFile {id: 'a', path: 'AGENTS.md', body: 'Be brief.'})"

    context = _written(tmp_path, graph) / outline.CONTEXT

    assert (context / "AGENTS.md").read_text() == "Be brief."


def test_an_empty_store_has_views_that_say_so(tmp_path: Path) -> None:
    views = _written(tmp_path, "") / outline.VIEWS

    assert "0 terms" in (views / "index.md").read_text()
    assert (views / "terms.md").read_text() == "# Terms\n"


def test_the_rules_of_policy_documents_are_a_policy_file(tmp_path: Path) -> None:
    context = _written(tmp_path) / outline.CONTEXT

    found = (context / outline.DOCUMENT_POLICIES).read_text()

    assert "## Credit policy.pdf\n\n- No credit above 10,000." in found
    assert "Pick oldest first." not in found


def test_without_a_policy_document_there_is_no_such_file(tmp_path: Path) -> None:
    graph = "CREATE (:BusinessRule {id: 'b', text: 'x', document_id: 'd'})"

    context = _written(tmp_path, graph) / outline.CONTEXT

    assert not (context / outline.DOCUMENT_POLICIES).exists()


_REVIEWS = (
    # From the data: certified by name and definition, by name alone, not at all.
    "CREATE (o:Term {id: 't1', name: 'Order', name_certified: true,"
    " description_certified: true}),"
    "(c:Term {id: 't2', name: 'Customer', name_certified: true}),"
    "(i:Term {id: 't3', name: 'Invoice'}),"
    # From a document.
    "(b:Term {id: 't4', name: 'Backorder', state: 'certified'}),"
    "(r:Term {id: 't5', name: 'Rush order', state: 'extracted'}),"
    "(b)-[:IS_A {state: 'certified'}]->(o),"
    "(b)-[:IS_A {state: 'extracted'}]->(o),"
    "(b)-[:RELATED_TO {state: 'extracted', name: 'waits for'}]->(i),"
    "(p:Process {id: 'p1', name: 'Returns', state: 'certified'}),"
    "(q:Process {id: 'p2', name: 'Shipping', state: 'extracted'}),"
    "(p)-[:HAS_STEP]->(s1:Step {id: 's1', position: 1, text: 'Receive it.',"
    " state: 'certified'}),"
    "(p)-[:HAS_STEP]->(s2:Step {id: 's2', position: 2, text: 'Refund it.',"
    " state: 'extracted'}),"
    "(clerk:Role {id: 'r1', name: 'Clerk'}), (lead:Role {id: 'r2', name: 'Lead'}),"
    "(clerk)-[:PERFORMS {state: 'certified'}]->(s1),"
    "(lead)-[:PERFORMS {state: 'extracted'}]->(s1),"
    "(clerk)-[:PERFORMS {state: 'extracted'}]->(s2),"
    "(s1)-[:USES {state: 'extracted'}]->(:System {id: 'y', name: 'WMS'}),"
    "(:BusinessRule {id: 'b1', text: 'Refund in 14 days.', state: 'certified'})"
    "-[:ABOUT {state: 'extracted'}]->(o),"
    "(:BusinessRule {id: 'b2', text: 'Ship in 2 days.', state: 'extracted'})"
    "-[:ABOUT {state: 'extracted'}]->(o),"
    "(:Acronym {id: 'a1', name: 'RMA', description: 'Return number.'}),"
    "(:Acronym {id: 'a2', name: 'SKU', description: 'Stock unit.',"
    " state: 'extracted'}),"
    "(:Acronym {id: 'a3', name: 'WMS', description: 'Warehouse system.',"
    " state: 'certified'})"
)


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line]


def test_what_nobody_certified_is_marked(tmp_path: Path) -> None:
    views = _written(tmp_path, _REVIEWS) / outline.VIEWS
    legend = outline._LEGEND.strip()

    assert _lines(views / "terms.md") == [
        "# Terms",
        legend,
        "## Backorder",
        "- Related to Invoice (waits for) [not reviewed]",
        "- A kind of Order",
        "## Customer [not reviewed]",
        "## Invoice [not reviewed]",
        "## Order",
        "## Rush order [not reviewed]",
    ]
    assert _lines(views / "processes.md") == [
        "# Processes",
        legend,
        "## Returns",
        "1. Receive it. (Clerk, Lead [not reviewed]) Uses WMS [not reviewed].",
        "2. Refund it. (Clerk) [not reviewed]",
        "## Shipping [not reviewed]",
    ]
    assert _lines(views / "rules.md") == [
        "# Business rules",
        legend,
        "- Refund in 14 days. (about Order [not reviewed])",
        "- Ship in 2 days. (about Order) [not reviewed]",
    ]
    assert _lines(views / "acronyms.md") == [
        "# Acronyms",
        legend,
        "- RMA: Return number.",
        "- SKU: Stock unit. [not reviewed]",
        "- WMS: Warehouse system.",
    ]


def test_a_page_with_everything_certified_says_nothing_of_marks(
    tmp_path: Path,
) -> None:
    graph = "CREATE (:BusinessRule {id: 'b', text: 'Be kind.', state: 'certified'})"

    views = _written(tmp_path, graph) / outline.VIEWS

    assert (views / "rules.md").read_text() == "# Business rules\n\n- Be kind.\n"


def test_the_rules_of_policy_documents_bind_unmarked(tmp_path: Path) -> None:
    graph = (
        "CREATE (:Document {id: 'd', name: 'Credit.pdf', kinds: ['policy']}),"
        "(:BusinessRule {id: 'b', text: 'No credit.', document_id: 'd',"
        " state: 'extracted'})"
    )

    written = _written(tmp_path, graph)

    policies = written / outline.CONTEXT / outline.DOCUMENT_POLICIES
    assert outline.UNREVIEWED not in policies.read_text()
    assert outline.UNREVIEWED in (written / outline.VIEWS / "rules.md").read_text()
