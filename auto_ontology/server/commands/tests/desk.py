# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The wwi order desk's handbook as the documents job writes it, for the
command tests."""

from __future__ import annotations

from typing import Any

from auto_ontology.dal import commands as dal
from auto_ontology.dal import documents as graph
from auto_ontology.documents.items import (
    Citation,
    Extraction,
    ProcessItem,
    RelationItem,
    RuleItem,
    StepItem,
    Synonym,
    TermItem,
)
from auto_ontology.documents.model import document_id
from auto_ontology.documents.writes import DocumentInfo, build

PATH = "Resources/wwi_documents/wwi_handbook.md"
CITED = Citation("p1", "Backorders wait for stock; the picker picks them first.")


def handbook() -> Extraction:
    return Extraction(
        terms=[
            TermItem(
                "Backorder",
                "An order line that waits for stock.",
                (Synonym("restorder", "sv"),),
                CITED,
            ),
            TermItem("Order line", "One product on an order.", (), CITED),
            TermItem("Pick wave", "Orders picked together.", (), CITED),
            TermItem("Order", "A customer's order.", (), CITED),
        ],
        relations=[RelationItem("IS_A", "Backorder", "Order line", CITED)],
        processes=[
            ProcessItem(
                "Picking",
                (
                    StepItem(
                        1, "The picker prints the pick list.", CITED, role="Picker"
                    ),
                    StepItem(2, "The picker picks the goods.", CITED, role="Picker"),
                    StepItem(3, "The packer packs the order.", CITED, role="Packer"),
                ),
                CITED,
            )
        ],
        rules=[RuleItem("An order on credit hold is not picked.", CITED)],
    )


def write(extraction: Extraction | None = None) -> None:
    info = DocumentInfo(
        document_id(PATH), PATH, "wwi_handbook.md", ("glossary", "guide"), "v1"
    )
    graph.write_document(build(info, extraction or handbook(), graph.snapshot()), 1)


def ids() -> dict[str, Any]:
    """The handbook's objects by name: Terms, ``Picking`` and its steps by
    number (``step 1``), the roles, the rule and the IS_A."""
    found: dict[str, Any] = {term["name"]: term["id"] for term in dal.terms()}
    (picking,) = [p for p in dal.processes() if p["name"] == "Picking"]
    found["Picking"] = picking["id"]
    for step in picking["steps"]:
        found[f"step {step['position']}"] = step["id"]
    found.update({role["name"]: role["id"] for role in dal.roles()})
    found["rule"] = next(r["id"] for r in dal.rules() if "credit hold" in r["text"])
    found["IS_A"] = next(
        edge["id"]
        for edge in dal.hierarchy()
        if (edge["kind"], edge["source"], edge["target"])
        == ("IS_A", found["Backorder"], found["Order line"])
    )
    return found
