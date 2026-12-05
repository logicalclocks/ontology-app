# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What documents state, written to the graph and reviewed: the states
across a changed and a removed document, cycles, the additions to Terms,
tables and columns, and the glossary's document Terms."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import count

import pytest

from auto_ontology.dal import documents as graph
from auto_ontology.dal.datasources import (
    fetch_table_by_id,
    patch_catalog_node,
    store_column_descriptions,
)
from auto_ontology.dal.terms import fetch_all_terms, get_full_term_by_id, update_term
from auto_ontology.dal.tests.builders import Ontology, built
from auto_ontology.documents.items import (
    CERTIFIED,
    EXTRACTED,
    REJECTED,
    AcronymItem,
    Citation,
    DescriptionItem,
    Extraction,
    ProcessItem,
    RelationItem,
    RuleItem,
    StepItem,
    Synonym,
    TermItem,
)
from auto_ontology.documents.matching import match_terms
from auto_ontology.documents.model import document_id
from auto_ontology.documents.vocabulary import Ends
from auto_ontology.documents.writes import DocumentInfo, build
from auto_ontology.store import cypher


@pytest.fixture
def ontology() -> Iterator[Ontology]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    yield from built()


def cite(quote: str, passage: str = "p1") -> Citation:
    return Citation(passage, quote)


@dataclass
class Shop:
    """A catalog of two tables, ``orders`` represented by the Term Order."""

    ontology: Ontology
    tables: dict[str, str] = field(default_factory=dict)
    columns: dict[str, str] = field(default_factory=dict)
    order_term: str = ""

    def info(
        self, path: str = "Resources/docs/guide.md", content: str = "v1"
    ) -> DocumentInfo:
        return DocumentInfo(
            document_id(path),
            path,
            path.rsplit("/", 1)[-1],
            ("glossary", "guide"),
            content,
        )

    def write(self, extraction: Extraction, **info: str) -> graph.WriteCounts:
        snapshot = graph.snapshot()
        extraction.terms, _ = match_terms(extraction.terms, snapshot.terms)
        ends = Ends.of(snapshot, extraction.terms)
        return graph.write_document(
            build(self.info(**info), extraction, snapshot, ends), 1
        )


@pytest.fixture
def shop(ontology: Ontology) -> Shop:
    found = Shop(ontology)
    database = ontology.database(f"shop-{ontology.prefix}")
    schema = ontology.schema(database)
    for table, columns in {
        "orders": ["order_id", "status"],
        "customers": ["customer_id"],
    }.items():
        found.tables[table] = ontology.table(schema, table)
        for column in columns:
            found.columns[f"{table}.{column}"] = ontology.column(
                found.tables[table], column
            )
    found.order_term = ontology.term(
        "Order", represents=[found.tables["orders"]], description="Generated: an order."
    )
    return found


def first_version() -> Extraction:
    return Extraction(
        terms=[
            TermItem(
                "Backorder",
                "An order line that waits for stock.",
                (Synonym("restorder", "sv"),),
                cite("An order line that waits for stock."),
            ),
            TermItem(
                "Order line",
                "One product on an order.",
                (),
                cite("One product on an order."),
            ),
            TermItem(
                "Customer",
                "A business that buys from us.",
                (),
                cite("A business that buys from us."),
            ),
        ],
        acronyms=[AcronymItem("SO", "Sales order", cite("SO: Sales order."))],
        relations=[
            RelationItem(
                "IS_A",
                "Backorder",
                "Order line",
                cite("A backorder is a kind of order line."),
            ),
            RelationItem(
                "RELATED_TO",
                "Customer",
                "Order",
                cite("A customer places orders."),
                "places",
                "one to many",
            ),
        ],
        processes=[
            ProcessItem(
                "Closing a month",
                (
                    StepItem(
                        1,
                        "The clerk exports the invoices.",
                        cite("The clerk exports the invoices.", "p2"),
                        "Finance clerk",
                        ("Finance system",),
                    ),
                    StepItem(
                        2,
                        "The manager approves the report.",
                        cite("The manager approves the report.", "p2"),
                        "Sales manager",
                    ),
                ),
                cite("The clerk exports the invoices.", "p2"),
            )
        ],
        rules=[
            RuleItem(
                "A month is closed on the third working day.",
                cite("A month is closed on the third working day.", "p3"),
                ("Order", "orders.status"),
            )
        ],
    )


def items(**query) -> dict[tuple[str, str], dict]:
    return {(i["kind"], i["name"]): i for i in graph.list_items(**query)}


def test_a_document_writes_its_statements_extracted_and_cited(shop: Shop) -> None:
    counts = shop.write(first_version())

    found = items()
    assert {key for key in found} >= {
        ("Term", "Backorder"),
        ("Term", "Order line"),
        ("Term", "Customer"),
        ("Acronym", "SO"),
        ("Process", "Closing a month"),
        ("Step", "The clerk exports the invoices."),
        ("Role", "Finance clerk"),
        ("System", "Finance system"),
        ("BusinessRule", "A month is closed on the third working day."),
        ("RELATED_TO", "places"),
    }
    assert {i["state"] for i in found.values()} == {EXTRACTED}
    places = found[("RELATED_TO", "places")]
    assert (places["source"]["name"], places["target"]["name"], places["text"]) == (
        "Customer",
        "Order",
        "one to many",
    )
    assert places["target"]["id"] == shop.order_term
    assert places["citations"][0]["quote"] == "A customer places orders."
    rule = found[("BusinessRule", "A month is closed on the third working day.")]
    abouts = [
        i for i in graph.list_items(kinds=["ABOUT"]) if i["source"]["id"] == rule["id"]
    ]
    assert {(a["target"]["kind"], a["target"]["id"]) for a in abouts} == {
        ("Term", shop.order_term),
        ("Column", shop.columns["orders.status"]),
    }
    term = found[("Term", "Backorder")]
    assert (term["text"], term["synonyms"]) == (
        "An order line that waits for stock.",
        ["restorder"],
    )
    assert counts.cycles == 0 and counts.written["Process"] == 1


def test_a_changed_document_replaces_extracted_keeps_certified_and_rejected(
    shop: Shop,
) -> None:
    shop.write(first_version())
    found = items()
    graph.certify("Process", found[("Process", "Closing a month")]["id"], by="anna")
    graph.reject("Role", found[("Role", "Sales manager")]["id"], by="anna")
    graph.reject("IS_A", found[("IS_A", "Backorder IS_A Order line")]["id"], by="anna")

    changed = first_version()
    changed.processes = [
        ProcessItem(
            "Closing a month",
            (
                StepItem(
                    1,
                    "The clerk exports nothing.",
                    cite("The clerk exports nothing.", "p2"),
                    "Sales manager",
                ),
            ),
            cite("The clerk exports nothing.", "p2"),
        )
    ]
    changed.rules = [
        RuleItem(
            "Revenue is counted on the order date.",
            cite("Revenue is counted on the order date.", "p3"),
        )
    ]
    counts = shop.write(changed, content="v2")

    found = items()
    assert found[("Process", "Closing a month")]["state"] == CERTIFIED
    assert found[("Role", "Sales manager")]["state"] == REJECTED
    assert found[("IS_A", "Backorder IS_A Order line")]["state"] == REJECTED
    assert ("BusinessRule", "A month is closed on the third working day.") not in found
    assert ("BusinessRule", "Revenue is counted on the order date.") in found
    # The second step was extracted: it goes; the first is restated.
    assert ("Step", "The manager approves the report.") not in found
    assert ("Step", "The clerk exports nothing.") in found
    assert ("Role", "Finance clerk") not in found
    performs = [i for i in graph.list_items(kinds=["PERFORMS"])]
    assert performs == []
    assert counts.rejected == 2 and counts.certified == 1


def test_a_removed_document_takes_its_extracted_and_marks_its_certified(
    shop: Shop,
) -> None:
    shop.write(first_version())
    found = items()
    graph.certify(
        "BusinessRule",
        found[("BusinessRule", "A month is closed on the third working day.")]["id"],
        by="anna",
    )
    graph.certify("Term", found[("Term", "Backorder")]["id"], by="anna")

    graph.remove_documents([shop.info().id])

    found = items()
    assert set(found) == {
        ("BusinessRule", "A month is closed on the third working day."),
        ("Term", "Backorder"),
    }
    assert all(i["source_lost"] and i["state"] == CERTIFIED for i in found.values())
    assert cypher.read("MATCH (d:Document) RETURN d.id AS id") == []
    assert graph.documents() == []


def test_the_same_term_from_two_documents_is_one_node_until_both_go(shop: Shop) -> None:
    shop.write(first_version())
    shop.write(first_version(), path="Resources/docs/other.md")
    (term,) = [i for i in graph.list_items(kinds=["Term"]) if i["name"] == "Backorder"]
    assert len(term["documents"]) == 2

    graph.remove_documents([shop.info().id])
    (term,) = [i for i in graph.list_items(kinds=["Term"]) if i["name"] == "Backorder"]
    assert term["documents"] == [document_id("Resources/docs/other.md")]
    graph.remove_documents([document_id("Resources/docs/other.md")])
    assert graph.list_items(kinds=["Term", "Role", "Acronym"]) == []


def test_a_cycle_in_is_a_or_part_of_is_refused_at_write(shop: Shop) -> None:
    def defined(*names: str) -> list[TermItem]:
        return [TermItem(n, f"What {n} is.", (), cite(f"What {n} is.")) for n in names]

    shop.write(
        Extraction(
            terms=defined("Backorder", "Order line", "Shipment", "Pallet"),
            relations=[
                RelationItem(
                    "IS_A",
                    "Backorder",
                    "Order line",
                    cite("A backorder is a kind of order line."),
                ),
                RelationItem(
                    "PART_OF",
                    "Order line",
                    "Shipment",
                    cite("An order line is part of a shipment."),
                ),
            ],
        )
    )
    counts = shop.write(
        Extraction(
            relations=[
                RelationItem(
                    "IS_A",
                    "Order line",
                    "Backorder",
                    cite("An order line is a kind of backorder."),
                ),
                RelationItem(
                    "IS_A",
                    "Order line",
                    "Pallet",
                    cite("An order line is a kind of pallet."),
                ),
                RelationItem(
                    "PART_OF",
                    "Shipment",
                    "Order line",
                    cite("A shipment is part of an order line."),
                ),
                RelationItem(
                    "PART_OF", "Pallet", "Pallet", cite("A pallet is part of a pallet.")
                ),
            ]
        ),
        path="Resources/docs/other.md",
    )

    # Two close a cycle, and a Term part of itself is one.
    assert counts.cycles == 3
    names = {i["name"] for i in graph.list_items(kinds=["IS_A", "PART_OF"])}
    assert names == {
        "Backorder IS_A Order line",
        "Order line PART_OF Shipment",
        "Order line IS_A Pallet",
    }


def test_a_rejected_part_of_is_not_certified_again_while_it_closes_a_cycle(
    shop: Shop,
) -> None:
    shop.write(
        Extraction(
            terms=[
                TermItem(n, f"What {n} is.", (), cite(f"What {n} is."))
                for n in ("Order line", "Shipment")
            ],
            relations=[
                RelationItem(
                    "PART_OF",
                    "Order line",
                    "Shipment",
                    cite("An order line is part of a shipment."),
                )
            ],
        )
    )
    first = items()[("PART_OF", "Order line PART_OF Shipment")]["id"]
    graph.reject("PART_OF", first, by="anna")
    counts = shop.write(
        Extraction(
            relations=[
                RelationItem(
                    "PART_OF",
                    "Shipment",
                    "Order line",
                    cite("A shipment is part of an order line."),
                )
            ]
        ),
        path="Resources/docs/other.md",
    )
    assert counts.cycles == 0
    reverse = items()[("PART_OF", "Shipment PART_OF Order line")]["id"]

    with pytest.raises(graph.ClosesCycle, match="cycle of PART_OF"):
        graph.certify("PART_OF", first, by="anna")

    assert items()[("PART_OF", "Order line PART_OF Shipment")]["state"] == REJECTED
    graph.reject("PART_OF", reverse, by="anna")
    certified = graph.certify("PART_OF", first, by="anna")
    assert certified is not None and certified["state"] == CERTIFIED


def test_a_relation_cites_a_term_a_document_defines_and_makes_none(shop: Shop) -> None:
    """A second document relates a Term the first defines and cites it
    without defining it. A name no document defines is no end, and a Term
    an older extraction made of one is not stated to the next."""
    from auto_ontology.documents.items import term_id
    from auto_ontology.documents.writes import DocumentWrite, Node

    shop.write(
        Extraction(
            terms=[
                TermItem(
                    "Backorder",
                    "An order line that waits for stock.",
                    (),
                    cite("An order line that waits for stock."),
                )
            ]
        )
    )
    older = shop.info("Resources/docs/older.md")
    named = Node(
        "Term",
        term_id("Shipment"),
        {"name": "Shipment", "description": None},
        cite("A backorder is part of a shipment."),
    )
    graph.write_document(DocumentWrite(older, nodes=[named]), 1)
    # As an extraction wrote it before a citation said whether it defines.
    cypher.write("MATCH (:Term {name: 'Shipment'})-[c:CITES]->() REMOVE c.text")

    assert [t.name for t in graph.snapshot().stated] == ["Backorder"]

    shop.write(
        Extraction(
            relations=[
                RelationItem(
                    "RELATED_TO",
                    "Backorder",
                    "Order",
                    cite("A backorder holds up an order."),
                    "holds up",
                ),
                RelationItem(
                    "PART_OF",
                    "Backorder",
                    "Shipment",
                    cite("A backorder is part of a shipment."),
                ),
            ]
        ),
        path="Resources/docs/other.md",
    )

    found = items()
    assert ("RELATED_TO", "holds up") in found
    assert graph.list_items(kinds=["PART_OF"]) == []
    backorder = found[("Term", "Backorder")]
    assert backorder["text"] == "An order line that waits for stock."
    assert len(backorder["documents"]) == 2
    # Only the first document defines it: extracted again, it states it or
    # nobody does.
    assert graph.snapshot([shop.info().id]).stated == ()
    assert graph.drop_undefined() == 0

    shop.write(Extraction(), content="v2")

    assert ("Term", "Backorder") in items()
    assert graph.drop_undefined() == 1
    assert [i["name"] for i in graph.list_items(kinds=["Term"])] == ["Shipment"]
    assert graph.list_items(kinds=["RELATED_TO"]) == []


def test_a_term_shows_only_a_definition_its_documents_give(shop: Shop) -> None:
    """A Term's description is one a document gives it now: the last one
    written while that document gives it, then another document's, then
    none; a person's stays whatever the documents give."""

    def backorder(definition: str) -> Extraction:
        quote = definition or "Backorder"
        return Extraction(terms=[TermItem("Backorder", definition, (), cite(quote))])

    def shown() -> str | None:
        return items()[("Term", "Backorder")]["text"]

    other = "Resources/docs/other.md"
    shop.write(backorder("An order line that waits for stock."))
    shop.write(backorder("A line we could not ship."), path=other)
    assert shown() == "A line we could not ship."

    shop.write(Extraction(), path=other, content="v2")
    assert shown() == "An order line that waits for stock."

    shop.write(backorder(""), content="v2")
    assert shown() is None

    term = items()[("Term", "Backorder")]["id"]
    update_term(term, description="A person's.", modified_by="anna", touch=True)
    shop.write(backorder("The document's again."), content="v3")
    assert shown() == "A person's."


def _column_description(column_id: str) -> tuple[str | None, str | None]:
    (row,) = cypher.read(
        "MATCH (c:Column {id: $id}) RETURN c.description AS d, c.description_origin AS o",
        id=column_id,
    )
    return row["d"], row["o"]


def test_a_dictionary_description_replaces_a_generated_one_and_goes_with_its_document(
    shop: Shop,
) -> None:
    orders = shop.tables["orders"]
    store_column_descriptions(
        orders, {"order_id": "Generated id.", "status": "Generated status."}
    )
    patch_catalog_node(
        shop.columns["orders.status"], {"description": "A person's words."}
    )
    descriptions = [
        DescriptionItem(
            orders,
            shop.columns[f"orders.{c}"],
            "orders",
            c,
            f"From the document: {c}.",
            cite(f"| {c} |"),
        )
        for c in ("order_id", "status")
    ] + [
        DescriptionItem(
            orders,
            None,
            "orders",
            None,
            "One row per order.",
            cite("One row per order."),
        )
    ]

    shop.write(Extraction(descriptions=descriptions))

    assert _column_description(shop.columns["orders.order_id"]) == (
        "From the document: order_id.",
        "document",
    )
    assert _column_description(shop.columns["orders.status"]) == (
        "A person's words.",
        None,
    )
    assert fetch_table_by_id(orders)["description"] == "One row per order."

    graph.remove_documents([shop.info().id])

    assert _column_description(shop.columns["orders.order_id"]) == (
        "Generated id.",
        "generated",
    )
    assert fetch_table_by_id(orders)["description"] in (None, "")


def test_a_certified_column_description_is_never_replaced(shop: Shop) -> None:
    column = shop.columns["orders.order_id"]
    patch_catalog_node(
        column, {"description": "Certified.", "description_certified": True}
    )

    shop.write(
        Extraction(
            descriptions=[
                DescriptionItem(
                    shop.tables["orders"],
                    column,
                    "orders",
                    "order_id",
                    "From the document.",
                    cite("x"),
                )
            ]
        )
    )

    assert _column_description(column) == ("Certified.", None)
    (addition,) = graph.list_items(kinds=["addition"])
    assert addition["state"] == EXTRACTED


def test_a_term_the_system_has_gets_the_definition_and_synonyms_until_rejected(
    shop: Shop,
) -> None:
    shop.write(
        Extraction(
            terms=[
                TermItem(
                    "orders",
                    "A customer's request.",
                    (Synonym("order"), Synonym("beställning", "sv")),
                    cite("A customer's request."),
                )
            ]
        )
    )

    term = get_full_term_by_id(shop.order_term)
    assert term["description"] == "A customer's request."
    assert term["synonyms"] == ["beställning"]
    (addition,) = graph.list_items(kinds=["addition"])

    graph.reject("addition", addition["id"], by="anna")

    term = get_full_term_by_id(shop.order_term)
    assert (term["description"], term["synonyms"]) == ("Generated: an order.", [])
    shop.write(
        Extraction(
            terms=[
                TermItem(
                    "Order", "A customer's request.", (), cite("A customer's request.")
                )
            ]
        ),
        content="v2",
    )
    assert get_full_term_by_id(shop.order_term)["description"] == "Generated: an order."


def test_codes_stay_on_the_term_they_stand_for(shop: Shop) -> None:
    shop.write(
        Extraction(
            terms=[
                TermItem(
                    "Order",
                    "A customer's request.",
                    (),
                    cite("| O | Order | A customer's request. |"),
                    codes=("O",),
                ),
                TermItem(
                    "Chiller stock",
                    "Products kept cold.",
                    (),
                    cite("| CH | Chiller stock | Products kept cold. |"),
                    codes=("CH",),
                ),
            ]
        )
    )

    found = items()
    assert found[("Term", "Chiller stock")]["codes"] == ["CH"]
    assert found[("addition", "Order")]["codes"] == ["O"]
    (row,) = cypher.read(
        "MATCH (t:Term {id: $id}) RETURN t.codes AS codes", id=shop.order_term
    )
    assert row["codes"] == ["O"]


def test_a_certified_or_edited_term_keeps_its_description(shop: Shop) -> None:
    update_term(
        shop.order_term, description="A person's.", modified_by="anna", touch=True
    )

    shop.write(
        Extraction(
            terms=[
                TermItem("Order", "The document's.", (Synonym("purchase"),), cite("x"))
            ]
        )
    )

    term = get_full_term_by_id(shop.order_term)
    assert (term["description"], term["synonyms"]) == ("A person's.", ["purchase"])


def test_recompiling_keeps_a_documents_definition_and_synonyms(shop: Shop) -> None:
    from auto_ontology.dal.terms import upsert_table_term

    shop.write(
        Extraction(
            terms=[
                TermItem("Order", "The document's.", (Synonym("purchase"),), cite("x"))
            ]
        )
    )

    upsert_table_term(
        "Order", "Generated again.", shop.tables["orders"], synonyms=["po"]
    )

    term = get_full_term_by_id(shop.order_term)
    assert (term["description"], term["synonyms"]) == (
        "The document's.",
        ["po", "purchase"],
    )
    graph.remove_documents([shop.info().id])
    term = get_full_term_by_id(shop.order_term)
    assert (term["description"], term["synonyms"]) == ("Generated again.", ["po"])


def test_the_glossary_shows_a_documents_terms_but_not_a_rejected_one(
    shop: Shop,
) -> None:
    shop.write(first_version())
    names = {row["name"] for row in fetch_all_terms()}
    assert {"Order", "Backorder", "Order line", "Customer"} <= names

    backorder = items()[("Term", "Backorder")]["id"]
    graph.reject("Term", backorder, by="anna")
    assert "Backorder" not in {row["name"] for row in fetch_all_terms()}
    certified = graph.certify("Term", items()[("Term", "Customer")]["id"], by="anna")
    assert certified["state"] == CERTIFIED and certified["decided_by"] == "anna"
    customer = next(row for row in fetch_all_terms() if row["name"] == "Customer")
    assert customer["certification"] == "certified"


def test_a_decision_on_an_unknown_item_is_none_and_a_kind_must_be_known(
    shop: Shop,
) -> None:
    assert graph.certify("Process", "nope", by="anna") is None
    with pytest.raises(ValueError, match="unknown kind"):
        graph.reject("Table", "x", by="anna")
    with pytest.raises(ValueError, match="unknown state"):
        graph.list_items(states=["proposed"])


def test_a_document_lists_its_counts_by_state(shop: Shop) -> None:
    shop.write(first_version())
    (document,) = graph.documents()
    assert document["path"] == "Resources/docs/guide.md"
    assert document["items"][EXTRACTED] > 0
    assert set(document["items"]) == {EXTRACTED, CERTIFIED, REJECTED}
    assert graph.extracted() == {shop.info().id: ("v1", 1, ("glossary", "guide"))}


def test_an_acronym_a_document_states_is_listed_until_rejected(shop: Shop) -> None:
    from auto_ontology.dal.settings import create_acronym, list_acronyms

    create_acronym("AR", "Accounts receivable, as a person wrote it.")
    shop.write(
        Extraction(
            acronyms=[
                AcronymItem("SO", "Sales order", cite("SO: Sales order.")),
                AcronymItem("AR", "Something else", cite("AR: Something else.")),
            ]
        )
    )
    listed = {row["name"]: row["description"] for row in list_acronyms()}
    assert listed == {
        "AR": "Accounts receivable, as a person wrote it.",
        "SO": "Sales order",
    }
    (so,) = graph.list_items(kinds=["Acronym"])
    graph.reject("Acronym", so["id"], by="anna")
    assert [row["name"] for row in list_acronyms()] == ["AR"]


def test_search_finds_a_documents_term_but_not_a_rejected_one(shop: Shop) -> None:
    from auto_ontology.dal import search

    shop.write(first_version())
    types = set(search.SEARCH_OBJECT_TYPES)

    def found() -> list[str]:
        rows = search.fetch_global_search(
            ["backorder"], types, include_description=False
        )
        return [row["name"] for row in rows]

    assert found() == ["Backorder"]
    graph.reject("Term", items()[("Term", "Backorder")]["id"], by="anna")
    assert found() == []


def test_the_glossary_holds_what_documents_make_and_people_decided(shop: Shop) -> None:
    """A table's Term stays under Terms from data whatever a document adds
    to it, its definition on the Term; it joins the glossary when a person
    edits it, certifies it or certifies what the document added."""
    from auto_ontology.dal.exploration import fetch_semantic_exploration_graph
    from auto_ontology.dal.search import fetch_global_search
    from auto_ontology.dal.terms import GLOSSARY, DATA, count_terms
    from auto_ontology.server.terms.service import list_terms_page

    customer = shop.ontology.term(
        "Customer", represents=[shop.tables["customers"]], description="Generated."
    )
    shipment = shop.ontology.term(
        "Shipment", represents=[shop.tables["orders"]], description="Generated."
    )

    def names(view: str) -> set[str]:
        return {t["name"] for t in fetch_all_terms(view=view)}

    def found(word: str, name: str) -> bool:
        (hit,) = [
            h
            for h in fetch_global_search([word], {"Term"}, include_description=False)
            if h["name"] == name
        ]
        return hit["glossary"]

    assert {"Order", "Customer", "Shipment"} <= names(DATA)
    assert not {"Order", "Customer", "Shipment"} & names(GLOSSARY)

    shop.write(
        Extraction(
            terms=[
                TermItem("Order", "A customer's request.", (), cite("A request.")),
                TermItem("Pick wave", "Orders picked together.", (), cite("Picked.")),
            ]
        )
    )
    update_term(customer, name_certified=True)
    update_term(
        shipment,
        description="What leaves the warehouse.",
        modified_by="anna",
        touch=True,
    )

    assert {"Pick wave", "Customer", "Shipment"} <= names(GLOSSARY)
    assert "Order" in names(DATA) and "Order" not in names(GLOSSARY)
    assert get_full_term_by_id(shop.order_term)["description"] == (
        "A customer's request."
    )
    page = list_terms_page(view=GLOSSARY)
    assert page["view_totals"] == {
        GLOSSARY: count_terms(view=GLOSSARY),
        DATA: count_terms(view=DATA),
    }
    assert all(term["glossary"] for term in page["terms"])
    with pytest.raises(ValueError):
        fetch_all_terms(view="tables")

    nodes = {n["name"]: n for n in fetch_semantic_exploration_graph()["nodes"]}
    assert not nodes["Order"]["glossary"] and nodes["Customer"]["glossary"]
    stated = {
        n["name"]: n for n in graph.document_graph()["nodes"] if n["kind"] == "Term"
    }
    assert stated["Pick wave"]["glossary"] and not stated["Order"]["glossary"]
    assert found("pick", "Pick wave") is True and found("order", "Order") is False

    (addition,) = graph.list_items(kinds=["addition"])
    graph.certify("addition", addition["id"], by="anna")

    assert "Order" in names(GLOSSARY) and found("order", "Order") is True


def test_each_term_of_a_document_keeps_its_own_addition_to_a_term(shop: Shop) -> None:
    """Several terms of one document matched to one Term kept only the
    last one written; each keeps its statement now, and the Term shows the
    one that names it before one near it in meaning."""
    from auto_ontology.documents.items import addition_id

    document = shop.info().id
    named = addition_id(shop.order_term, document, "Order")
    # A name whose addition sorts before the named one's, so that only the
    # way it was matched puts it after. The Term's id is random, so no
    # fixed list of names is sure to hold one.
    near = next(
        name
        for name in (f"Purchase {n}" for n in count(1))
        if addition_id(shop.order_term, document, name) < named
    )
    terms = [
        TermItem(
            near,
            "What a customer buys in one go.",
            (),
            cite(f"{near}: what a customer buys in one go."),
            match=shop.order_term,
            matched_by="meaning",
        ),
        TermItem(
            "Order",
            "A customer's request.",
            (),
            cite("Order: a customer's request."),
            match=shop.order_term,
            matched_by="name",
        ),
    ]

    for content in ("v1", "v2"):
        graph.write_document(
            build(
                shop.info(content=content), Extraction(terms=terms), graph.snapshot()
            ),
            1,
        )

        found = graph.list_items(kinds=["addition"])
        assert sorted((a["text"], a["state"]) for a in found) == [
            ("A customer's request.", EXTRACTED),
            ("What a customer buys in one go.", EXTRACTED),
        ]
        term = get_full_term_by_id(shop.order_term)
        assert term["description"] == "A customer's request."
        assert term["synonyms"] == [near]


def test_a_certified_addition_is_what_its_term_shows(shop: Shop) -> None:
    """A Term whose addition a person certified kept showing another one,
    matched by name: the certified one comes first, through the next
    extraction too."""
    terms = [
        TermItem(
            "Purchase",
            "What a customer buys in one go.",
            (),
            cite("Purchase: what a customer buys in one go."),
            match=shop.order_term,
            matched_by="meaning",
        ),
        TermItem(
            "Order",
            "A customer's request.",
            (),
            cite("Order: a customer's request."),
            match=shop.order_term,
            matched_by="name",
        ),
    ]

    def write(content: str) -> None:
        graph.write_document(
            build(
                shop.info(content=content), Extraction(terms=terms), graph.snapshot()
            ),
            1,
        )

    write("v1")
    assert get_full_term_by_id(shop.order_term)["description"] == (
        "A customer's request."
    )
    by_text = {a["text"]: a for a in graph.list_items(kinds=["addition"])}

    graph.certify(
        "addition", by_text["What a customer buys in one go."]["id"], by="anna"
    )
    write("v2")

    term = get_full_term_by_id(shop.order_term)
    assert term["description"] == "What a customer buys in one go."
    assert term["description_certified"] is True


def test_an_addition_of_an_older_extraction_does_not_keep_itself(shop: Shop) -> None:
    """The documents being extracted again add their synonyms afresh: a
    term is not matched by a synonym that only its own older addition gave
    the Term. An addition holds only what its term gives now, so one
    written again without a definition has none."""

    def purchase(definition: str) -> Extraction:
        return Extraction(
            terms=[
                TermItem(
                    "Purchase",
                    definition,
                    (),
                    cite("Purchase: what a customer buys in one go."),
                    match=shop.order_term,
                    matched_by="meaning",
                )
            ]
        )

    def order(snapshot) -> tuple[str, ...]:
        return next(t.synonyms for t in snapshot.terms if t.id == shop.order_term)

    document = shop.info()
    graph.write_document(
        build(document, purchase("What a customer buys."), graph.snapshot()), 1
    )
    assert get_full_term_by_id(shop.order_term)["description"] == (
        "What a customer buys."
    )
    assert order(graph.snapshot()) == ("Purchase",)
    assert order(graph.snapshot([document.id])) == ()

    graph.write_document(
        build(shop.info(content="v2"), purchase(""), graph.snapshot()), 1
    )

    (addition,) = graph.list_items(kinds=["addition"])
    assert addition["text"] is None and addition["synonyms"] == ["Purchase"]
    assert get_full_term_by_id(shop.order_term)["description"] == "Generated: an order."

    graph.certify("addition", addition["id"], by="anna")
    assert order(graph.snapshot([document.id])) == ("Purchase",)


def test_a_decision_on_an_older_addition_holds_for_what_it_quotes(shop: Shop) -> None:
    """An addition written before additions were one per term has the id
    of its Term and document only: a person's decision on it stands for the
    term whose quote it is."""
    from dataclasses import replace

    from auto_ontology.documents.items import addition_id

    write = build(
        shop.info(),
        Extraction(
            terms=[
                TermItem(
                    "Order",
                    "A customer's request.",
                    (),
                    cite("Order: a customer's request."),
                    match=shop.order_term,
                    matched_by="name",
                )
            ]
        ),
        graph.snapshot(),
    )
    (addition,) = write.additions
    older = replace(addition, id=addition_id(shop.order_term, shop.info().id))
    graph.write_document(replace(write, additions=[older]), 1)
    graph.reject("addition", older.id, by="anna")

    graph.write_document(write, 2)

    found = graph.list_items(kinds=["addition"])
    assert [(a["id"], a["state"]) for a in found] == [(older.id, REJECTED)]
    assert get_full_term_by_id(shop.order_term)["description"] == "Generated: an order."
