# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The plan's user message within its length: each part, and each table of
the listing, gets a share, and a part cut to fit says what it left out."""

from __future__ import annotations

from typing import Any

from auto_ontology.documents.store import PassageRow
from auto_ontology.hopsworks.semantic_project import Catalog
from auto_ontology.retrieval.semantic_chat import plan
from auto_ontology.retrieval.semantic_chat.documents import (
    Offered,
    OfferedItem,
    OfferedPassage,
    fitted_to,
    prompt_part,
)


def _table(name: str, columns: int, relationships: tuple[str, ...] = ()) -> dict:
    fields: list[dict[str, Any]] = [
        {"name": f"{name}_col_{i}", "kind": "column", "datatype": "varchar"}
        for i in range(columns)
    ]
    fields.append({"name": "created_at", "kind": "column", "datatype": "timestamp(3)"})
    fields += [
        {"name": target, "kind": "relationship", "target": target}
        for target in relationships
    ]
    fields.append({"name": f"{name}_count", "kind": "metric", "expr": "COUNT(*)"})
    return {"name": name, "type": "dataset", "fields": fields}


def _star(facts: int, dims: int, columns: int, subdims: int) -> Catalog:
    """A wide star schema, as the review's harness measured it: each fact
    table reaches every dimension and their own dimensions."""
    tables = []
    for d in range(dims):
        subs = tuple(f"sub{d}_{s}" for s in range(subdims))
        tables.append(_table(f"dim{d}", columns, subs))
        tables += [_table(sub, columns) for sub in subs]
    dimensions = tuple(f"dim{d}" for d in range(dims))
    tables += [_table(f"fact{f}", columns, dimensions) for f in range(facts)]
    return Catalog.read({"buildId": 1, "tables": tables})


def _row(number: int, text: str) -> PassageRow:
    return PassageRow(
        f"{number:032x}", "d" * 32, f"Resources/docs/doc{number}.pdf",
        f"doc{number}.pdf", number, "", "", "", 0, text, "en", "", "text", "",
        False, None,
    )  # fmt: skip


def _documents(passages: int) -> Offered:
    return Offered(
        passages=[
            OfferedPassage(n, _row(n, f"Passage {n} says revenue. " * 40), 0.1, "x")
            for n in range(1, passages + 1)
        ],
        items=[
            OfferedItem(
                f"I{n}",
                "BusinessRule",
                f"r{n}",
                f"Rule {n}",
                "Revenue rule.",
                "certified",
                (n, passages),
                "meaning",
            )  # fmt: skip
            for n in range(1, passages + 1)
        ],
    )


def _offer(catalog: Catalog, **more: Any) -> plan.Offer:
    offered = [t.name for t in catalog.tables if t.name.startswith("fact")][:8]
    return plan.Offer(
        question="How many orders per region?",
        metrics=[m for m in catalog.metrics() if m.table in offered],
        group_bys={t: catalog.group_bys(t) for t in offered},
        **more,
    )


def _text(offer: plan.Offer) -> str:
    return str(plan.messages(offer)[1].content)


def _many(**more: Any) -> dict[str, Any]:
    return {
        "saved": [
            {"question": f"Saved question {n}?", "query": {"metrics": ["x"]}}
            for n in range(40)
        ],
        "terms": [
            {"name": f"Term{n}", "description": "A business word. " * 10}
            for n in range(60)
        ],
        "tables": [
            {
                "semantic_model": f"fact{n}",
                "columns": [
                    {"name": f"c{i}", "data_type": "varchar"} for i in range(40)
                ],
            }
            for n in range(20)
        ],
        **more,
    }


def test_a_wide_star_schema_lists_every_table_and_every_part_within_the_limit() -> None:
    catalog = _star(facts=8, dims=15, columns=40, subdims=3)
    offer = _offer(catalog, documents=_documents(4), **_many())
    assert len(offer.group_bys["fact0"]) > 1_000

    text = _text(offer)

    assert len(text) <= plan.PROMPT_LIMIT
    lines = text.splitlines()
    for table in offer.group_bys:
        line = next(line for line in lines if line.startswith(f"- {table}: "))
        assert line.endswith("group-bys more, left out for length)")
        assert len(line) < plan.PROMPT_LIMIT / 8
    # The documents and the parts after the listing keep their shares.
    assert "[1] doc1.pdf" in text
    assert "Saved questions:" in text and "Ontology:" in text
    assert "Datasets and their columns:" in text
    assert "left out for length)" in text.partition("Ontology:")[2]


def test_a_table_cut_to_its_share_lists_the_fields_the_question_reaches_first() -> None:
    catalog = _star(facts=1, dims=15, columns=40, subdims=3)
    wanted = "sub14_2.sub14_2_col_39"
    offer = _offer(catalog, dimensions=[wanted], **_many())

    line = next(
        line for line in _text(offer).splitlines() if line.startswith("- fact0: ")
    )

    listed = line.removeprefix("- fact0: ").split(", ")
    assert listed[0] == "dim14.sub14_2.sub14_2_col_39"
    # Then the table's own fields, the fewest relationships away.
    assert listed[1] == "fact0_col_0"


def test_wide_described_datasets_are_each_listed_with_the_columns_that_fit() -> None:
    catalog = _star(facts=1, dims=1, columns=3, subdims=1)
    described = {"data_type": "varchar", "description": "What it holds, in words. " * 4}
    tables = [
        {
            "semantic_model": f"fact{n}",
            "columns": [{"name": f"c{i}", **described} for i in range(60)],
        }
        for n in range(8)
    ]

    text = _text(_offer(catalog, tables=tables))

    assert len(text) <= plan.PROMPT_LIMIT
    listed = text.partition("Datasets and their columns:")[2].splitlines()
    for n in range(8):
        line = next(line for line in listed if line.startswith(f"- fact{n}: "))
        assert line.startswith(f"- fact{n}: c0 (varchar): What it holds")
        assert line.endswith("more columns left out for length)")


def test_a_message_that_fits_leaves_nothing_out() -> None:
    catalog = _star(facts=1, dims=1, columns=3, subdims=1)
    text = _text(_offer(catalog, documents=_documents(2)))

    assert "left out" not in text
    assert prompt_part(_documents(2)) in text


def test_tables_of_uneven_lengths_that_fit_are_listed_whole() -> None:
    catalog = _star(facts=1, dims=3, columns=10, subdims=1)
    offer = plan.Offer(
        question="How many?",
        metrics=catalog.metrics(),
        group_bys={t: catalog.group_bys(t) for t in ("fact0", "sub0_0")},
    )

    text = _text(offer)

    assert "left out" not in text
    for table, group_bys in offer.group_bys.items():
        assert plan.table_line(table, group_bys, None) in text


def test_passages_past_the_documents_share_are_left_out_and_never_cited() -> None:
    catalog = _star(facts=8, dims=15, columns=40, subdims=3)
    offer = _offer(catalog, documents=_documents(12), **_many())

    fitted = plan.fitted(offer)

    documents = fitted.documents
    assert documents is not None and 0 < len(documents.passages) < 12
    assert documents.left_out == 12 - len(documents.passages)
    kept = {passage.number for passage in documents.passages}
    assert all(set(item.passages) <= kept for item in documents.items)
    assert len(documents.items) == len(kept)
    text = _text(offer)
    assert prompt_part(documents) in text
    assert f"({documents.left_out} more passages found, left out for length)" in text
    # Fitting again keeps what fitted.
    assert plan.fitted(fitted) == fitted


def test_one_passage_is_kept_whatever_the_room() -> None:
    fitted = fitted_to(_documents(3), 10)

    assert [passage.number for passage in fitted.passages] == [1]
    assert fitted.left_out == 2


def test_the_instructions_past_their_share_say_they_were_cut() -> None:
    catalog = _star(facts=1, dims=1, columns=3, subdims=1)
    text = _text(_offer(catalog, instructions="Always say please. " * 1_000))

    assert "(the rest of the organization's instructions left out for length)" in text
    assert text.count("Always say please.") < 1_000
