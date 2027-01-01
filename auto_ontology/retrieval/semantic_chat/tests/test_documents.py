# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Chat over the wwi system with its example documents (HWORKS-3942 plan
D8): what retrieval offers the plan and within which bounds, the exact
match of names, the ``document`` kind and the answer that composes a
query's result with the documents, the checks of their citations, the
repairs and the fallback, and the passages an answer's sources record. The
documents are read, embedded and extracted as the documents job does, with
the feature store, the embedding model and the extraction model faked; the
plan and the writer are scripted."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from langchain_core.messages import BaseMessage

from auto_ontology.dal import documents as graph
from auto_ontology.documents.store import Hit, PassageRow
from auto_ontology.documents.tests.fakes import embedding
from auto_ontology.documents.tests.support import oracle_model
from auto_ontology.documents.tests.world import ENTRIES, World
from auto_ontology.jobs.documents import extract_and_write
from auto_ontology.retrieval.semantic_chat import documents
from auto_ontology.retrieval.semantic_chat.chat import REPAIRS, Question
from auto_ontology.documents.quotes import normalised
from auto_ontology.retrieval.semantic_chat.citations import (
    QUOTE_CHARS,
    CitedAnswer,
    CitedStatement,
    check,
    compose,
    excerpt,
    link,
)
from auto_ontology.retrieval.semantic_chat.documents import (
    ITEM_CHARS,
    MAX_ITEMS,
    MAX_PASSAGES,
    NEIGHBORS,
    PASSAGE_CHARS,
    DocumentRetriever,
    GraphReads,
    Offered,
    OfferedItem,
    OfferedPassage,
)
from auto_ontology.retrieval.semantic_chat.plan import DocumentPlan, SemanticPlan
from auto_ontology.retrieval.semantic_chat.tests.support import (
    TOKEN,
    FakeAsk,
    chat,
    draft,
    events,
    meaning,
    reply,
    result,
    wwi_system,
)
from auto_ontology.server.chat.sources import build_sources
from auto_ontology.server.models import AnswerSources

PROJECT = 119
DELIVERED = "sales_orders.status = 'Delivered'"
REVENUE = meaning({"revenue": ["sales_order_lines.revenue"]})


@dataclass
class DocumentAsk(FakeAsk):
    """The strong model shown documents: the replies in order, each a reply
    or one made from the prompt, and the schema each was asked for."""

    schemas: list[type] = field(default_factory=list)

    def __call__(
        self, messages: list[BaseMessage], schema: type[SemanticPlan]
    ) -> SemanticPlan | None:
        self.schemas.append(schema)
        self.asked.append(list(messages))
        found = self.replies.pop(0)
        return found(str(messages[-1].content)) if callable(found) else found

    def system(self, index: int = 0) -> str:
        return str(self.asked[index][0].content)


@dataclass
class FakeCite:
    """The writer of an answer with the documents: each reply made from the
    prompt it is given."""

    replies: list[Callable[[str], CitedAnswer | None]]
    asked: list[list[BaseMessage]] = field(default_factory=list)

    def __call__(
        self, messages: list[BaseMessage], schema: type[CitedAnswer]
    ) -> CitedAnswer | None:
        assert schema is CitedAnswer
        self.asked.append(list(messages))
        return self.replies.pop(0)(str(messages[1].content))


def number_of(prompt: str, words: str) -> int:
    """The number the prompt gives the passage whose text holds ``words``."""
    parts = re.split(r"^\[(\d+)\] [^\n]*\n", prompt, flags=re.M)
    for index in range(1, len(parts), 2):
        if words in parts[index + 1].split("\n\n")[0]:
            return int(parts[index])
    raise AssertionError(f"no passage offered holds {words!r}")


def sentence_of(prompt: str, words: str) -> str:
    """The pointer, as 3.2, the prompt gives the sentence that holds
    ``words``."""
    marks = list(re.finditer(r"\((\d+\.\d+)\) ", prompt))
    for mark, after in zip(marks, [*marks[1:], None]):
        end = after.start() if after else len(prompt)
        if words in prompt[mark.end() : end].split("\n")[0]:
            return mark.group(1)
    raise AssertionError(f"no sentence offered holds {words!r}")


def label_of(prompt: str, kind: str, name: str) -> str:
    found = re.search(rf"^(I\d+) {kind} '{re.escape(name)}'", prompt, flags=re.M)
    assert found, f"no {kind} {name!r} offered"
    return found.group(1)


def stated(
    text: str,
    passages: list[int] | None = None,
    *,
    source: str = "document",
    items: list[str] | None = None,
    sentences: list[str] | None = None,
    stated: bool = True,
) -> CitedStatement:
    return CitedStatement(
        text=text,
        source=source,
        stated=stated,
        passages=passages or [],
        sentences=sentences or [],
        items=items or [],
    )


def plan_reply(kind: str = "document", **fields: Any) -> DocumentPlan:
    extra = {
        "with_documents": fields.pop("with_documents", False),
        "used": fields.pop("used", []),
        "statements": fields.pop("statements", []),
    }
    return DocumentPlan(**reply(kind, **fields).model_dump(), **extra)


@pytest.fixture
def world() -> World:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    made = World()
    made.run(ENTRIES)
    return made


@pytest.fixture
def system(world: World) -> tuple[Any, World]:
    """The wwi system after compile, with the five documents read and what
    they state written to its graph."""
    fake, _ = wwi_system()
    extract_and_write(world.last, oracle_model())
    return fake, world


def retriever(world: World, **options: Any) -> DocumentRetriever:
    store = world.store()
    return DocumentRetriever(
        store=lambda: store,
        embed=embedding,
        project_id=lambda: PROJECT,
        **options,
    )


def offered_for(world: World, question: str, **options: Any) -> Offered:
    return retriever(world, **options).retrieve(question)


# region Retrieval


def test_retrieval_offers_the_nearest_passages_what_they_state_and_the_taxonomy(
    system,
) -> None:
    _, world = system
    offered = offered_for(world, "What is a backorder?")

    assert (
        0 < len([p for p in offered.passages if p.found_by == "meaning"]) <= NEIGHBORS
    )
    assert len(offered.passages) <= MAX_PASSAGES
    assert [p.number for p in offered.passages] == list(
        range(1, len(offered.passages) + 1)
    )
    found = {(item.kind, item.name.casefold()): item for item in offered.items}
    assert found[("Term", "backorder")].found_by == "name"
    assert found[("IS_A", "backorder is_a order line")].found_by == "taxonomy"
    assert ("Term", "order line") in found
    numbers = {p.number for p in offered.passages}
    assert all(
        set(item.passages) <= numbers and item.passages for item in offered.items
    )
    backorder = offered.passage(found[("Term", "backorder")].passages[0])
    assert "An order line that waits for stock." in backorder.text
    assert offered.project_id == PROJECT


def test_an_identifier_the_question_names_brings_its_passages(system) -> None:
    _, world = system
    offered = offered_for(world, "What is in sales_order_lines.unit_price?")

    found = {(item.kind, item.name): item for item in offered.items}
    column = found[("Column", "sales_order_lines.unit_price")]
    assert column.found_by == "name"
    passage = offered.passage(column.passages[0])
    assert "Price of one unit in US cents" in passage.text
    assert ("Table", "sales_order_lines") not in found

    table = offered_for(world, "Describe the sales_order_lines table.")
    assert any(
        (i.kind, i.name, i.found_by) == ("Table", "sales_order_lines", "name")
        for i in table.items
    )


def test_an_acronym_and_a_swedish_synonym_are_matched_by_name(system) -> None:
    _, world = system
    acronym = offered_for(world, "What does DSO mean?")
    assert any((i.kind, i.name) == ("Acronym", "DSO") for i in acronym.items)
    lowercase = offered_for(world, "so what is it")
    assert not any(i.kind == "Acronym" and i.name == "SO" for i in lowercase.items)

    swedish = offered_for(world, "Vad betyder restorder?")
    backorder = next(i for i in swedish.items if i.name == "Backorder")
    assert backorder.found_by == "name"


def test_a_rejected_statement_and_its_passages_are_never_offered(system) -> None:
    _, world = system
    (term,) = [i for i in graph.list_items(kinds=["Term"]) if i["name"] == "Backorder"]
    before = offered_for(world, "What is a backorder?")
    cited = {c["passage_id"] for c in term["citations"]}
    assert cited & {p.row.passage_id for p in before.passages}

    graph.reject("Term", term["id"], by="anna")
    after = offered_for(world, "What is a backorder?")

    assert not any(i.name == "Backorder" for i in after.items)
    assert not cited & {p.row.passage_id for p in after.passages}


def test_a_document_the_guard_refuses_now_is_never_offered(
    system, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another member's wwi notes, read before the guard refused their
    entry, state Backorder, as the wwi glossary does, and Credit hold,
    which no other document does. Asked about both, chat offers none of
    the notes' passages, Backorder with the other documents' passages
    alone, and not Credit hold."""
    import copy

    from auto_ontology.documents import guard
    from auto_ontology.documents.guard import Guard
    from auto_ontology.documents.items import Citation, Extraction, TermItem
    from auto_ontology.documents.model import document_id
    from auto_ontology.documents.writes import DocumentInfo, build
    from auto_ontology.hopsworks import config
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT
    from auto_ontology.server.documents.tests.test_router import _Open

    _, world = system
    notes = "Users/colleague/private/wwi_notes.md"
    world.files.put(
        notes,
        b"# Desk notes\n\n**Backorder**: A backorder waits for stock.\n\n"
        b"**Credit hold**: A credit hold stops an order until it is paid.\n",
    )
    entries = [*ENTRIES, {"path": "Users/colleague/private", "kinds": ["glossary"]}]
    world.run(entries, guard=_Open(None, None))
    (passage,) = world.store().passages(document_id(notes))
    terms = [
        TermItem(name, "From the desk notes.", (), Citation(passage.passage_id, quote))
        for name, quote in (
            ("Backorder", "A backorder waits for stock."),
            ("Credit hold", "A credit hold stops an order until it is paid."),
        )
    ]
    info = DocumentInfo(document_id(notes), notes, "wwi_notes.md", ("glossary",), "h")
    graph.write_document(build(info, Extraction(terms=terms), graph.snapshot()), 1)
    question = "What are a backorder and a credit hold?"

    def offered(**options: Any) -> tuple[set[str], dict[str, OfferedItem]]:
        found = offered_for(world, question, **options)
        return (
            {p.row.document_id for p in found.passages},
            {i.name: i for i in found.items},
        )

    shown, items = offered(refused=lambda paths: set())
    assert document_id(notes) in shown and "Credit hold" in items

    configured = copy.deepcopy(DOCUMENT)
    configured["documents"] = entries
    monkeypatch.setattr(config, "current", lambda: config.parse(configured))
    monkeypatch.setattr(
        guard, "configured", lambda: Guard("Users/meb10000/sales-ontology", "meb10000")
    )
    shown, items = offered()

    assert document_id(notes) not in shown
    assert "Credit hold" not in items and "Backorder" in items


@dataclass
class ManyPassages:
    """A passage store of ``count`` passages, each found by meaning."""

    count: int
    read: list[list[str]] = field(default_factory=list)

    def row(self, index: int) -> PassageRow:
        return PassageRow(
            f"{index:032x}", "d" * 32, "Resources/docs/big.md", "big.md", 0,
            "Heading", "", "", index, "word " * 400, "en", "", "text", "", False,
            None,
        )  # fmt: skip

    def has_passages(self) -> bool:
        return True

    def find_neighbors(self, vector: Any, k: int) -> list[Hit]:
        return [Hit(self.row(i), i / 100) for i in range(min(k, self.count))]

    def passages_by_id(self, ids: Any) -> list[PassageRow]:
        self.read.append(sorted(ids))
        return [self.row(int(i, 16)) for i in ids]


def _item(index: int) -> dict[str, Any]:
    return {
        "kind": "BusinessRule",
        "id": f"r{index}",
        "name": f"Rule {index}",
        "text": "x" * 2000,
        "state": "extracted",
        "passage_ids": [f"{100 + index:032x}"],
    }


def test_what_is_offered_is_bounded_in_count_and_characters() -> None:
    store = ManyPassages(40)
    reads = GraphReads(
        items_citing=lambda ids: [],
        term_items=lambda ids: [],
        broader_and_narrower=lambda ids: [],
        named_items=lambda *words: [_item(i) for i in range(20)],
        rejected_passages=lambda ids: set(),
        document_paths=dict,
        cited_passages=lambda ids: set(),
    )
    embedded: list[str] = []
    offered = DocumentRetriever(
        store=lambda: store,  # type: ignore[arg-type, return-value]
        embed=lambda text: embedded.append(text) or [1.0],
        graph=reads,
    ).retrieve("Which rules are there?")

    assert embedded == ["Which rules are there?"]
    assert [p.found_by for p in offered.passages] == ["meaning"] * NEIGHBORS + [
        "statement"
    ] * (MAX_PASSAGES - NEIGHBORS)
    assert store.read == [[f"{100 + i:032x}" for i in range(MAX_PASSAGES - NEIGHBORS)]]
    assert [i.name for i in offered.items] == [
        f"Rule {i}" for i in range(MAX_PASSAGES - NEIGHBORS)
    ]
    assert len(offered.items) <= MAX_ITEMS
    part = documents.prompt_part(offered)
    for passage in offered.passages:
        shown = part.split(f"[{passage.number}] big.md (Heading)\n")[1].split("\n")[0]
        assert len(shown) <= PASSAGE_CHARS
    assert all(len(line) < ITEM_CHARS + 100 for line in part.splitlines()[-4:])


def test_the_nearest_passages_and_what_they_state_come_first() -> None:
    store = ManyPassages(NEIGHBORS)

    def citing(ids: Any) -> list[dict[str, Any]]:
        far, near = _item(1), _item(2)
        far["passage_ids"], near["passage_ids"] = [f"{5:032x}"], [f"{0:032x}"]
        return [far, near]

    reads = GraphReads(
        items_citing=citing,
        term_items=lambda ids: [],
        broader_and_narrower=lambda ids: [],
        named_items=lambda *words: [],
        rejected_passages=lambda ids: set(),
        document_paths=dict,
        cited_passages=lambda ids: set(),
    )
    offered = DocumentRetriever(
        store=lambda: store,  # type: ignore[arg-type, return-value]
        embed=lambda text: [1.0],
        graph=reads,
    ).retrieve("Which rules are there?")

    distances = [p.distance for p in offered.passages]
    assert distances == sorted(distances) and distances[0] == 0.0
    assert [(i.name, i.passages) for i in offered.items] == [
        ("Rule 2", (1,)),
        ("Rule 1", (6,)),
    ]


def test_a_system_without_documents_reads_none_and_is_planned_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.hopsworks import config as config_module
    from auto_ontology.hopsworks.tests.test_config import DOCUMENT

    monkeypatch.setattr(config_module, "load", lambda: config_module.parse(DOCUMENT))
    assert documents.configured() is None

    fake, _ = wwi_system()
    ask = DocumentAsk([reply(metrics=["sales_orders.order_count"])])
    events(chat(fake, ask), "How many orders were placed?")
    assert ask.schemas == [SemanticPlan]
    assert "Passages" not in ask.prompt() and "document:" not in ask.system()


def test_documents_that_offer_nothing_change_neither_the_plan_nor_the_cost() -> None:
    embedded: list[str] = []

    class Empty:
        def has_passages(self) -> bool:
            return False

    nothing = GraphReads(
        items_citing=lambda ids: [],
        term_items=lambda ids: [],
        broader_and_narrower=lambda ids: [],
        named_items=lambda *words: [],
        rejected_passages=lambda ids: set(),
        document_paths=dict,
        cited_passages=lambda ids: set(),
    )
    fake, _ = wwi_system()
    ask = DocumentAsk([reply(metrics=["sales_orders.order_count"])])
    found = events(
        chat(
            fake,
            ask,
            documents=DocumentRetriever(
                store=lambda: Empty(),  # type: ignore[arg-type, return-value]
                embed=lambda text: embedded.append(text) or [1.0],
                graph=nothing,
            ),
        ),
        "How many orders were placed?",
    )

    assert embedded == [] and ask.schemas == [SemanticPlan]
    assert "Passages" not in ask.prompt()
    assert "passages" not in result(found)


# endregion
# region The document kind


def test_a_question_the_documents_answer_gets_numbered_citations(system) -> None:
    fake, world = system
    question = "What is a backorder?"
    prompt = documents.prompt_part(offered_for(world, question))
    cited = number_of(prompt, "An order line that waits for stock.")
    sentence = sentence_of(prompt, "An order line that waits for stock.")
    label = label_of(prompt, "Term", "Backorder")
    ask = DocumentAsk(
        [
            plan_reply(
                statements=[
                    stated(
                        "A backorder is an order line that waits for stock.",
                        [cited],
                        items=[label],
                        sentences=[sentence],
                    )
                ]
            )
        ]
    )

    found = events(chat(fake, ask, documents=retriever(world)), question)

    assert ask.schemas == [DocumentPlan]
    assert "document:" in ask.system() and "Passages of the" in ask.prompt()
    assert "never a document or a graph question" in ask.system()
    answer = result(found)
    assert (
        answer["response"] == "A backorder is an order line that waits for stock [1]."
    )
    assert answer["semantic_query"]["kind"] == "document"
    assert answer["sql_code"] == "" and answer["sql_response_from_db"] is None
    (source,) = answer["passages"]
    assert source["number"] == 1
    assert source["quote"] == "- **Backorder**: An order line that waits for stock."
    assert source["name"] == "wwi_handbook.md" and source["folder"] == "Resources/wwi"
    assert source["link"] == (
        f"/p/{PROJECT}/settings/fb/path/Resources/wwi?file=wwi_handbook.md"
    )
    (item,) = source["items"]
    assert (item["kind"], item["name"], item["state"], item["used_for"]) == (
        "Term",
        "Backorder",
        "extracted",
        "answer",
    )
    thoughts = [e["thought"] for e in found if e["type"] == "step" and e["thought"]]
    assert any("statements of documents" in t for t in thoughts)
    assert "answered from the documents" in thoughts
    recorded = build_sources(
        question=question,
        started_at=_now(),
        finished_at=_now(),
        passages=answer["passages"],
    )
    assert recorded.passages[0].link == source["link"]


def test_the_values_the_data_holds_are_a_listing_though_a_document_lists_them(
    system,
) -> None:
    """The order desk's documents list the order statuses, and the data holds
    them: the plan is told that a question for them is a listing, since the
    data is the system of record and the documents describe it."""
    fake, world = system
    ask = DocumentAsk(
        [plan_reply("listing", table="sales_orders", group_by=["status"])]
    )

    found = events(
        chat(fake, ask, documents=retriever(world)),
        "Which statuses do the sales orders have?",
    )

    assert "Nor is a question for the values a group-by of a table holds" in (
        ask.system()
    )
    assert "the data is the system of record" in ask.system()
    assert result(found)["semantic_query"]["kind"] == "listing"


def test_a_citation_that_does_not_check_out_is_repaired(system) -> None:
    fake, world = system
    question = "What is a backorder?"
    prompt = documents.prompt_part(offered_for(world, question))
    cited = number_of(prompt, "An order line that waits for stock.")
    ask = DocumentAsk(
        [
            plan_reply(statements=[stated("A backorder waits.", [99])]),
            plan_reply(statements=[stated("A backorder waits for stock.", [cited])]),
        ]
    )

    answer = result(events(chat(fake, ask, documents=retriever(world)), question))

    assert len(ask.asked) == 2
    told = str(ask.asked[1][-1].content)
    assert "citations do not check out: statement 1 cites [99]" in told
    assert answer["response"] == "A backorder waits for stock [1]."


def test_after_the_repairs_a_document_answer_is_refused_not_given_unchecked(
    system,
) -> None:
    fake, world = system
    uncited = plan_reply(statements=[stated("A backorder waits for stock.")])
    ask = DocumentAsk([uncited] * (REPAIRS + 1))

    answer = result(
        events(chat(fake, ask, documents=retriever(world)), "What is a backorder?")
    )

    assert len(ask.asked) == REPAIRS + 1
    assert answer["semantic_query"]["kind"] == "refused"
    assert answer["response"].startswith(
        "The documents hold passages about this, but I could not write an answer "
        "whose citations check out: statement 1 says what a document states and "
        "cites no passage"
    )
    assert "passages" not in answer


def test_a_cited_page_is_quoted_by_the_sentences_the_answer_rests_on(system) -> None:
    """A merged answer quotes the sentences of the wwi glossary's first
    page that it rests on, not the whole page."""
    fake, world = system
    question = "What is a sales order?"
    offered = offered_for(world, question)
    cited = number_of(documents.prompt_part(offered), "taken by a salesperson")
    page = normalised(offered.passage(cited).text)
    assert len(page) > QUOTE_CHARS
    ask = DocumentAsk(
        [
            plan_reply(
                statements=[
                    stated(
                        "A sales order is a customer's request for products on one "
                        "date, taken by a salesperson.",
                        [cited],
                    )
                ]
            )
        ]
    )

    answer = result(events(chat(fake, ask, documents=retriever(world)), question))

    (source,) = answer["passages"]
    assert source["name"] == "wwi_glossary.pdf" and source["page"] == 1
    assert len(source["quote"]) <= QUOTE_CHARS and source["quote"] in page
    assert source["quote"].startswith("Sales order A customer's request for one")


NOT_STATED = {
    "en": (
        "Is there a parental leave policy?",
        "The documents do not state a parental leave policy.",
    ),
    "sv": (
        "Finns det en policy för föräldraledighet?",
        "Dokumenten säger inget om föräldraledighet.",
    ),
}


@pytest.mark.parametrize("language", sorted(NOT_STATED))
def test_an_answer_that_the_documents_do_not_state_it_cites_nothing(
    system, language: str
) -> None:
    """Such an answer cites no passage and is not given as an answer from
    the documents, in Swedish as in English: whether it is one is the plan's
    ``stated``, whatever the language."""
    fake, world = system
    question, text = NOT_STATED[language]

    def plans(prompt: str) -> DocumentPlan:
        offered = [int(n) for n in re.findall(r"^\[(\d+)\] ", prompt, flags=re.M)]
        assert len(offered) >= 2
        return plan_reply(
            statements=[stated(text, offered, items=["I1"], stated=False)]
        )

    ask = DocumentAsk([plans])
    found = events(chat(fake, ask, documents=retriever(world)), question)

    assert "with nothing on what else they state" in ask.system()
    answer = result(found)
    assert answer["response"] == text
    assert answer["semantic_query"]["kind"] == "information"
    assert "passages" not in answer
    thoughts = [e["thought"] for e in found if e["type"] == "step"]
    assert "the documents do not state it" in thoughts


def test_what_the_documents_state_is_cited_and_what_they_do_not_is_not(
    system,
) -> None:
    fake, world = system
    question = "Vad är en restorder, och hur lång är föräldraledigheten?"

    def plans(prompt: str) -> DocumentPlan:
        cited = number_of(prompt, "An order line that waits for stock.")
        return plan_reply(
            statements=[
                stated("En restorder är en orderrad som väntar på lager.", [cited]),
                stated(
                    "Dokumenten säger inget om föräldraledighet.",
                    [cited],
                    stated=False,
                ),
            ]
        )

    answer = result(
        events(chat(fake, DocumentAsk([plans]), documents=retriever(world)), question)
    )

    assert answer["response"] == (
        "En restorder är en orderrad som väntar på lager [1]. "
        "Dokumenten säger inget om föräldraledighet."
    )
    assert answer["semantic_query"]["kind"] == "document"
    assert [p["number"] for p in answer["passages"]] == [1]


# endregion
# region The checks


def _offered() -> Offered:
    rows = [
        PassageRow(
            f"{i:032x}",
            "d" * 32,
            f"Resources/docs/doc{i}.pdf",
            f"doc{i}.pdf",
            i,
            "",
            "",
            "",
            0,
            text,
            "en",
            "",
            "text",
            "",
            False,
            None,
        )  # fmt: skip
        for i, text in enumerate(
            ["Revenue is counted on the order date.", "A [email_address] wrote it."],
            start=1,
        )
    ]
    return Offered(
        passages=[
            OfferedPassage(1, rows[0], 0.9, "meaning"),
            OfferedPassage(2, rows[1], None, "statement"),
        ],
        items=[
            OfferedItem(
                "I1",
                "BusinessRule",
                "r1",
                "Rule",
                "Revenue is counted on the order date.",
                "certified",
                (1,),
                "meaning",
            ),
            OfferedItem("I2", "Term", "t1", "Writer", "", "extracted", (2,), "name"),
        ],  # fmt: skip
        project_id=PROJECT,
    )


@pytest.mark.parametrize(
    ("statements", "data", "why"),
    [
        ([], False, "it has no statement"),
        ([stated("x", [3])], False, "statement 1 cites [3], which is not one of"),
        ([stated("x", items=["I9"])], False, "statement 1 names I9, which is not"),
        ([stated("x")], False, "statement 1 says what a document states and cites"),
        (
            [stated("x", [1], source="guess")],
            False,
            "statement 1 has source 'guess'",
        ),
        ([stated("x", source="data")], False, "statement 1 is from the data"),
        (
            [stated("x", sentences=["3.1", "1.9", "one"])],
            False,
            "statement 1 says what a document states and cites no passage",
        ),
        ([stated("x", [1])], True, "it does not say what the query's result is"),
        (
            [stated("As passage 3 and I1 say [1].", [1])],
            False,
            "statement 1 writes 'passage 3' in its text",
        ),
        ([stated("Rule I1 says so.", [1])], False, "statement 1 writes 'I1'"),
    ],
)
def test_a_reply_that_does_not_check_out_says_why(statements, data, why) -> None:
    found = check(statements, _offered(), data=data)
    assert found is not None and found.startswith(why), found


def test_a_reply_that_checks_out_is_numbered_in_the_order_it_cites() -> None:
    offered = _offered()
    statements = [
        stated("Revenue was 10.", source="data"),
        stated("Someone wrote it", items=["I2"], sentences=["2.1"]),
        stated("Revenue counts on the order date.", [1, 2], items=["I1"]),
    ]
    assert check(statements, offered, data=True) is None

    composed = compose(statements, offered, used=[offered.items[0]])

    assert composed.response == (
        "Revenue was 10. Someone wrote it [1] Revenue counts on the order date [2][1]."
    )
    assert [(p["number"], p["page"]) for p in composed.passages] == [(1, 2), (2, 1)]
    assert composed.passages[0]["quote"] == "A [email_address] wrote it."
    assert composed.passages[1]["quote"] == "Revenue is counted on the order date."
    assert {(i["name"], i["used_for"]) for i in composed.passages[1]["items"]} == {
        ("Rule", "answer"),
        ("Rule", "query"),
    }


def test_a_statement_the_documents_do_not_state_cites_nothing() -> None:
    offered = _offered()
    statements = [
        stated("Revenue was 10.", source="data"),
        stated("Nothing says who approves it.", [9], items=["I1"], stated=False),
    ]

    assert check(statements, offered, data=True) is None
    composed = compose(statements, offered)
    assert composed.response == "Revenue was 10. Nothing says who approves it."
    assert composed.passages == []


#: A page of a PDF: a heading, sentences wrapped across lines, a table and
#: one sentence longer than a quote may be.
LONG_PASSAGE = (
    "Sales terms\n\n"
    "A customer pays an invoice within 30 days of\nits date. "
    "A late invoice is charged interest from the day\nafter it falls due! "
    "Discounts are agreed per customer category.\n"
    "| Category | Discount |\n| Supermarket | 5 % |\n"
    + "Every price list names its currency and the date it is valid from, "
    * 6
)


def test_an_excerpt_is_the_sentences_a_statement_rests_on_and_bounded() -> None:
    late = excerpt(LONG_PASSAGE, ["Interest is charged on a late invoice."])
    assert late == "A late invoice is charged interest from the day after it falls due!"

    both = excerpt(
        LONG_PASSAGE,
        ["A customer pays an invoice within its days; a late one is charged interest."],
    )
    assert both == (
        "A customer pays an invoice within 30 days of its date. A late invoice is "
        "charged interest from the day after it falls due!"
    )
    assert excerpt(LONG_PASSAGE, ["supermarket"]) == "| Supermarket | 5 % |"

    long = excerpt(LONG_PASSAGE, ["Which currency does a price list name?"])
    assert len(long) <= QUOTE_CHARS < len(normalised(LONG_PASSAGE))
    assert long.startswith("Every price list names its currency")
    assert not long.endswith(" ") and normalised(long) in normalised(LONG_PASSAGE)

    assert excerpt(LONG_PASSAGE, ["nothing in common"]) == "Sales terms"

    rows = (
        "| Code | Description |\n"
        "| D | The customer has it. Every line of it. |\n"
        "| S | The goods have left the warehouse. |"
    )
    shipped = excerpt(rows, ["Status S means that the goods have left."])
    assert shipped == "| S | The goods have left the warehouse. |"


def test_a_quote_in_an_answers_sources_is_bounded_and_found_in_its_passage() -> None:
    row = _offered().passages[0].row
    offered = Offered(
        passages=[OfferedPassage(1, replace(row, text=LONG_PASSAGE), 0.1, "meaning")],
        project_id=PROJECT,
    )
    statements = [
        stated("Interest runs on a late invoice.", [1]),
        stated(
            "Price lists name a currency.",
            [1],
            sentences=["1.7"],
        ),
    ]
    assert check(statements, offered, data=False) is None

    (source,) = compose(statements[:1], offered).passages
    assert source["quote"] == (
        "A late invoice is charged interest from the day after it falls due!"
    )
    (quoted,) = compose(statements[1:], offered).passages
    assert len(quoted["quote"]) <= QUOTE_CHARS
    assert quoted["quote"].startswith("Every price list names its currency")
    assert quoted["quote"] in normalised(LONG_PASSAGE)
    assert "(1.3) A late invoice is charged interest" in documents.prompt_part(offered)


# endregion
# region A question in another language than its document

ENGLISH = (
    "Returns policy\n\nGoods may be returned within 30 days of delivery. "
    "A returned order line is refunded at its unit price."
)
SWEDISH = (
    "Betalning\n\nEn kund betalar en faktura inom 30 dagar från fakturadatum. "
    "En sen faktura ger dröjsmålsränta från förfallodagen."
)
#: Per direction: the question, what the answer says, the passage and
#: sentence it points at, and the sentence the answer shows.
LANGUAGES = {
    "a Swedish question over an English document": (
        "Inom hur många dagar kan varor returneras",
        "Varor kan returneras inom 30 dagar efter leverans.",
        "1.2",
        "Goods may be returned within 30 days of delivery.",
    ),
    "an English question over a Swedish document": (
        "How long does a customer have to pay an invoice",
        "A customer pays an invoice within 30 days of its date.",
        "2.2",
        "En kund betalar en faktura inom 30 dagar från fakturadatum.",
    ),
}


def _two_languages() -> Offered:
    row = _offered().passages[0].row
    english = replace(row, passage_id="e" * 32, name="returns.md", text=ENGLISH)
    swedish = replace(row, passage_id="f" * 32, name="betalning.md", text=SWEDISH)
    return Offered(
        passages=[
            OfferedPassage(1, english, 0.1, "meaning"),
            OfferedPassage(2, swedish, 0.2, "meaning"),
        ],
        project_id=PROJECT,
    )


@dataclass
class Offering:
    """Retrieval that offers the same passages to every question."""

    offered: Offered

    def retrieve(self, question: str, term_ids: Any = ()) -> Offered:
        return self.offered


@pytest.mark.parametrize("path", ["document", "merged", "refused data"])
@pytest.mark.parametrize("direction", sorted(LANGUAGES))
def test_a_cited_sentence_is_quoted_in_its_documents_language(
    path: str, direction: str
) -> None:
    """A writer that quoted in the question's language failed the quote
    check on every repair, and a merged answer lost what the documents
    state. The answer points at sentences; the quote is the passage's."""
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    question, says, sentence, shown = LANGUAGES[direction]
    number = int(sentence.split(".")[0])
    fake, _ = wwi_system()
    fake.rows = lambda statement: [{"revenue": 1200}]
    told = stated(says, [number], sentences=[sentence])
    data = stated("1200.", source="data")
    replies = {
        "document": plan_reply(statements=[told]),
        "merged": _revenue_reply(with_documents=True),
        "refused data": plan_reply(
            "no_dimension", missing="a supplier", with_documents=True
        ),
    }
    cite = FakeCite([lambda prompt: CitedAnswer(statements=[data, told])])

    answer = result(
        events(
            chat(
                fake,
                DocumentAsk([replies[path]] * 2),
                search=REVENUE,
                documents=Offering(_two_languages()),  # type: ignore[arg-type]
                cite=cite,
            ),
            f"What is the revenue, and {question}?"
            if path != "document"
            else f"{question}?",
        )
    )

    assert says.rstrip(".") + " [1]." in answer["response"]
    [(cited, quote)] = [(p["number"], p["quote"]) for p in answer["passages"]]
    assert (cited, quote) == (1, shown)
    assert "documents_left_out" not in answer["semantic_query"]
    assert len(cite.asked) == (0 if path == "document" else 1)


def test_without_a_sentence_pointed_at_a_shared_number_or_name_picks_it() -> None:
    assert excerpt(SWEDISH, ["A customer pays within 30 days."]) == (
        "En kund betalar en faktura inom 30 dagar från fakturadatum."
    )
    assert excerpt(ENGLISH, ["Varor kan returneras inom 30 dagar."]) == (
        "Goods may be returned within 30 days of delivery."
    )


def test_a_link_opens_the_file_at_its_page_with_each_part_encoded() -> None:
    assert link(PROJECT, "Resources/wwi docs/a+b ö.pdf", 2) == (
        f"/p/{PROJECT}/settings/fb/path/Resources/wwi%20docs"
        "?file=a%2Bb%20%C3%B6.pdf&page=2"
    )
    assert link(PROJECT, "notes.md", None) == (
        f"/p/{PROJECT}/settings/fb/path/?file=notes.md"
    )
    assert link(None, "Resources/a.pdf", 1) is None


# endregion
# region An answer from the data and the documents


def _revenue_reply(**fields: Any) -> DocumentPlan:
    return plan_reply(
        "metric_query",
        metrics=["sales_order_lines.revenue"],
        where=[DELIVERED],
        **fields,
    )


def offered_items(prompt: str) -> list[tuple[str, str, str, list[int]]]:
    """The statements a prompt offers: label, kind, name and passage
    numbers."""
    return [
        (label, kind, name, [int(n) for n in re.findall(r"\[(\d+)\]", cites)])
        for label, kind, name, cites in re.findall(
            r"^(I\d+) (\w+) '(.*)' \(\w+; ([^)]*)\)", prompt, flags=re.M
        )
    ]


def test_a_query_with_documents_is_answered_once_with_both(system) -> None:
    fake, world = system
    fake.rows = lambda statement: [{"revenue": 1200}]
    chosen: dict[str, Any] = {}

    def plans(prompt: str) -> DocumentPlan:
        items = offered_items(prompt)
        rule = next(item for item in items if item[1] == "BusinessRule")
        other = next(item for item in items if not set(item[3]) & set(rule[3]))
        chosen.update(rule=rule, used=other)
        return _revenue_reply(with_documents=True, used=[other[0], "I99"])

    def writes(prompt: str) -> CitedAnswer:
        return CitedAnswer(
            statements=[
                stated("Delivered orders brought in 1,200.", source="data"),
                stated("A rule says how.", chosen["rule"][3][:1]),
            ]
        )

    ask = DocumentAsk([plans])
    cite = FakeCite([writes])

    answer = result(
        events(
            chat(fake, ask, search=REVENUE, documents=retriever(world), cite=cite),
            "What is the revenue of delivered orders?",
        )
    )

    assert (
        answer["response"] == "Delivered orders brought in 1,200. A rule says how [1]."
    )
    record = answer["semantic_query"]
    assert record["kind"] == "metric_query" and record["with_documents"] is True
    assert [i["name"] for i in record["document_items"]] == [chosen["used"][2]]
    numbered = [p for p in answer["passages"] if p["number"] is not None]
    assert [p["number"] for p in numbered] == [1]
    used = [p for p in answer["passages"] if p["number"] is None]
    assert [(i["name"], i["used_for"]) for p in used for i in p["items"]] == [
        (chosen["used"][2], "query")
    ]
    assert "Rows (1 of 1" in str(cite.asked[0][1].content)


def test_a_query_with_documents_tells_its_writer_of_a_cut_result(system) -> None:
    fake, world = system
    fake.rows = lambda statement: [{"revenue": 1200}, {"revenue": 900}]
    fake.answered = {"truncated": True}
    merged = CitedAnswer(statements=[stated("Some brought in 1,200.", source="data")])
    cite = FakeCite([lambda prompt: merged] * (REPAIRS + 1))
    ask = DocumentAsk([_revenue_reply(with_documents=True)])

    answer = result(
        events(
            chat(fake, ask, search=REVENUE, documents=retriever(world), cite=cite),
            "What is the revenue of delivered orders?",
        )
    )

    data = str(cite.asked[0][1].content)
    assert "Rows (the first 2 of more than 2 rows, the first " in data
    assert "The query has more rows than these." in data
    record = answer["semantic_query"]
    assert (record["truncated"], record["cut"]) == (True, True)


def test_a_merged_answer_is_repaired_then_given_without_the_documents(system) -> None:
    fake, world = system
    fake.rows = lambda statement: [{"revenue": 1200}]
    question = "What is the revenue of delivered orders?"
    wrong = CitedAnswer(statements=[stated("Revenue is 1,200.", source="data"),
                                    stated("Cancelled ones are not.", [99])])  # fmt: skip
    cite = FakeCite([lambda prompt: wrong] * (REPAIRS + 1))
    ask = DocumentAsk([_revenue_reply(with_documents=True)])

    answer = result(
        events(
            chat(fake, ask, search=REVENUE, documents=retriever(world), cite=cite),
            question,
        )
    )

    assert len(cite.asked) == REPAIRS + 1
    assert "citations do not check out" in str(cite.asked[1][-1].content)
    assert answer["response"] == "revenue: 1200."
    assert answer["semantic_query"]["documents_left_out"].startswith(
        "statement 2 cites [99]"
    )
    assert "passages" not in answer


BACKORDERS = "How many backorders are there, and what is a backorder?"
NO_DIMENSION_WHY = (
    "No field or relationship of the semantic project answers this, and a drafted "
    "metric cannot add one: the stock of a product. Compile or a person in "
    "Hopsworks has to add it."
)
NO_METRIC_WHY = (
    "No metric of the semantic project measures this, and none could be "
    "drafted from the datasets shown."
)
DRAFT_WHY = (
    "No metric could be drafted for this question: 'sales_backorders' is not a "
    "dataset shown."
)


def _backorders_drafted(**fields: Any) -> DocumentPlan:
    return plan_reply(
        "no_metric_fits",
        metrics=["sales_backorders.backorder_count"],
        draft=draft(name="backorder_count", dataset="sales_backorders"),
        **fields,
    )


@pytest.mark.parametrize(
    ("replies", "kind", "why"),
    [
        (
            [plan_reply("no_dimension", missing="the stock of a product")],
            "no_dimension",
            NO_DIMENSION_WHY,
        ),
        ([plan_reply("no_metric_fits")], "no_metric_fits", NO_METRIC_WHY),
        (
            [_backorders_drafted(), plan_reply("information", answer="None.")],
            "refused",
            DRAFT_WHY,
        ),
    ],
    ids=["no dimension", "no metric", "a drafted metric refused"],
)
def test_a_refused_data_half_keeps_what_the_documents_state(
    system, replies: list[DocumentPlan], kind: str, why: str
) -> None:
    """A question for data and documents whose data half is refused keeps
    what the documents state, beside the refusal."""
    fake, world = system
    replies[0] = replies[0].model_copy(update={"with_documents": True})

    def writes(prompt: str) -> CitedAnswer:
        return CitedAnswer(
            statements=[
                stated(
                    "A backorder is an order line that waits for stock.",
                    [number_of(prompt, "An order line that waits for stock.")],
                ),
                stated(
                    "The data cannot count backorders: no metric measures them.",
                    source="data",
                ),
            ]
        )

    cite = FakeCite([writes])
    ask = DocumentAsk(replies)
    answer = result(
        events(
            chat(fake, ask, documents=retriever(world), cite=cite),
            BACKORDERS,
            asker="anna",
        )
    )

    assert "Also true for no_metric_fits and no_dimension" in ask.system()
    assert answer["response"] == (
        "A backorder is an order line that waits for stock [1]. The data cannot "
        "count backorders: no metric measures them."
    )
    record = answer["semantic_query"]
    assert (record["kind"], record["with_documents"]) == (kind, True)
    assert record["refusal"] == why
    [(number, name)] = [(p["number"], p["name"]) for p in answer["passages"]]
    assert (number, name) == (1, "wwi_handbook.md")
    [asked] = cite.asked
    assert "could not answer, for the reason given" in str(asked[0].content)
    assert f"What the data could not answer, and why: {why}" in str(asked[1].content)


def test_a_refused_data_half_without_the_documents_asked_for_is_the_refusal_alone(
    system,
) -> None:
    fake, world = system
    cite = FakeCite([])
    answer = result(
        events(
            chat(
                fake,
                DocumentAsk([plan_reply("no_metric_fits")]),
                documents=retriever(world),
                cite=cite,
            ),
            "How many backorders are there?",
        )
    )

    assert cite.asked == []
    assert answer["response"] == NO_METRIC_WHY
    assert "passages" not in answer and "refusal" not in answer["semantic_query"]


def test_a_documents_part_that_does_not_check_out_leaves_the_refusal_alone(
    system,
) -> None:
    fake, world = system
    wrong = CitedAnswer(statements=[stated("A backorder waits.", [99])])
    cite = FakeCite([lambda prompt: wrong] * (REPAIRS + 1))
    answer = result(
        events(
            chat(
                fake,
                DocumentAsk([plan_reply("no_metric_fits", with_documents=True)]),
                documents=retriever(world),
                cite=cite,
            ),
            BACKORDERS,
        )
    )

    assert len(cite.asked) == REPAIRS + 1
    assert answer["response"] == NO_METRIC_WHY
    record = answer["semantic_query"]
    assert record["documents_left_out"].startswith("statement 1 cites [99]")
    assert "passages" not in answer


def test_a_query_without_documents_in_its_answer_writes_nothing_more(system) -> None:
    fake, world = system
    fake.rows = lambda statement: [{"revenue": 1200}]
    cite = FakeCite([])
    ask = DocumentAsk([_revenue_reply()])

    answer = result(
        events(
            chat(fake, ask, search=REVENUE, documents=retriever(world), cite=cite),
            "What is the revenue of delivered orders?",
        )
    )

    assert cite.asked == []
    assert answer["response"] == "revenue: 1200."
    assert answer["semantic_query"]["with_documents"] is False


# endregion
# region A question for data and documents

HALVES = {
    "en": (
        "Which state has the most customers?",
        "Which state has the most customers, and how is a sales order taken?",
    ),
    "sv": (
        "Vilken delstat har flest kunder?",
        "Vilken delstat har flest kunder, och hur tas en försäljningsorder emot?",
    ),
}


@pytest.mark.parametrize("language", sorted(HALVES))
def test_a_documents_half_takes_nothing_from_what_the_data_half_is_offered(
    system, language: str
) -> None:
    """With a documents half, what the plan is offered of the data does not
    shrink: for the wwi state question the customers keep their group-by set
    as the catalog gives it, with the state name through the customer's
    city, and every table offered stays offered."""
    fake, world = system
    search = meaning(
        {
            "customer": ["sales_customers.customer_count"],
            "kund": ["sales_customers.customer_count"],
            "order": ["sales_orders.order_count"],
        }
    )
    made = chat(fake, DocumentAsk([]), search=search, documents=retriever(world))
    data, merged = (
        made._gather(Question(question=question, member_token=TOKEN)).offer
        for question in HALVES[language]
    )

    assert merged.documents and data.documents
    assert "sales_customers.customer_count" in {m.name for m in data.metrics}
    assert "sales_customers.customer_count" in {m.name for m in merged.metrics}
    states = [g.name for g in merged.group_bys["sales_customers"]]
    assert states == [g.name for g in data.group_bys["sales_customers"]]
    assert "city.state_province.name" in states
    assert set(data.group_bys) <= set(merged.group_bys)


# endregion
# region A count answered by a metric that counts something else

NO_COUNT = plan_reply("no_metric_fits")


def _count(metric: str, counts: str, **fields: Any) -> DocumentPlan:
    return plan_reply("metric_query", metrics=[metric], counts=counts, **fields)


@pytest.mark.parametrize(
    ("question", "reply", "refused"),
    [
        (
            "How many backorders are there?",
            _count("sales_order_lines.order_line_count", "Backorder"),
            "sales_order_lines.order_line_count counts every Order Line, and "
            "Backorder is a kind of Order Line: filter it to Backorder, or answer no_metric_fits",
        ),
        (
            "How many credit notes were issued?",
            _count("sales_orders.order_count", "credit notes"),
            "sales_orders.order_count counts Sales Order (dataset "
            "sales_orders), not credit notes: a count of credit notes is a metric",
        ),
        (
            "How many returns were registered?",
            _count("sales_orders.order_count", "return"),
            "sales_orders.order_count counts Sales Order (dataset sales_orders), "
            "not return",
        ),
    ],
    ids=["a kind without its filter", "another Term", "no Term"],
)
def test_a_count_of_another_thing_is_refused_and_no_figure_given(
    system, question: str, reply: DocumentPlan, refused: str
) -> None:
    """The real-model check: "How many backorders are there?" was answered
    with the count of sales orders. A count metric counts the rows of its
    dataset, the Terms its table represents."""
    fake, world = system
    fake.rows = lambda statement: [{"n": 7}]
    ask = DocumentAsk([reply, NO_COUNT])

    answer = result(events(chat(fake, ask, documents=retriever(world)), question))

    assert str(ask.asked[1][-1].content).startswith(
        f"The semantic layer refused that: {refused}"
    )
    assert answer["semantic_query"]["kind"] == "no_metric_fits"
    assert answer["sql_response_from_db"] is None
    assert "Counts:" in ask.system() and "never an answer" in ask.system()


def test_a_count_of_a_narrower_term_is_refused(system) -> None:
    """A document that defines a kind of Customer, as the wwi documents no
    longer do: a corporate customer is a generic word no Term is."""
    from auto_ontology.documents.extract import EXTRACTION_VERSION
    from auto_ontology.documents.items import (
        Citation,
        Extraction,
        RelationItem,
        TermItem,
    )
    from auto_ontology.documents.model import document_id
    from auto_ontology.documents.writes import DocumentInfo, build

    fake, world = system
    fake.rows = lambda statement: [{"n": 7}]
    path = "Resources/wwi/kinds.md"
    statement = "A corporate customer is a kind of customer."
    graph.write_document(
        build(
            DocumentInfo(document_id(path), path, "kinds.md", ("glossary",), "h"),
            Extraction(
                terms=[
                    TermItem(
                        "Corporate customer",
                        "A customer that buys for its own staff.",
                        (),
                        Citation("p", "A customer that buys for its own staff."),
                    )
                ],
                relations=[
                    RelationItem(
                        "IS_A",
                        "Corporate customer",
                        "Customer",
                        Citation("p", statement),
                    )
                ],
            ),
            graph.snapshot(),
        ),
        EXTRACTION_VERSION,
    )
    ask = DocumentAsk(
        [_count("sales_customers.customer_count", "Corporate customer"), NO_COUNT]
    )

    result(
        events(
            chat(fake, ask, documents=retriever(world)),
            "How many corporate customers are there?",
        )
    )

    assert str(ask.asked[1][-1].content).startswith(
        "The semantic layer refused that: sales_customers.customer_count counts every Customer, "
        "and Corporate customer is a kind"
    )


def test_a_count_no_metric_answers_gets_what_the_documents_state_of_it(
    system,
) -> None:
    fake, world = system
    fake.rows = lambda statement: [{"n": 7}]

    def writes(prompt: str) -> CitedAnswer:
        defined = number_of(prompt, "An order line that waits for stock.")
        return CitedAnswer(
            statements=[
                stated("A backorder is an order line that waits for stock.", [defined]),
                stated("No metric of the data counts backorders.", source="data"),
            ]
        )

    ask = DocumentAsk(
        [_count("sales_order_lines.order_line_count", "Backorder"), NO_COUNT]
    )
    answer = result(
        events(
            chat(fake, ask, documents=retriever(world), cite=FakeCite([writes])),
            "How many backorders are there?",
        )
    )

    assert answer["response"] == (
        "A backorder is an order line that waits for stock [1]. No metric of the "
        "data counts backorders."
    )
    record = answer["semantic_query"]
    assert (record["kind"], record["with_documents"]) == ("no_metric_fits", True)
    assert record["refusal"].startswith("No metric of the semantic project measures")


@pytest.mark.parametrize(
    ("question", "reply"),
    [
        (
            "How many customers are there?",
            _count("sales_customers.customer_count", "Customer"),
        ),
        ("How many orders are there?", _count("sales_orders.order_count", "orders")),
        (
            "How many orders have status Delivered?",
            _count(
                "sales_orders.order_count",
                "Sales Order",
                filters=[("status", "=", '"Delivered"')],
            ),
        ),
        (
            "How many corporate customers are there?",
            _count(
                "sales_customers.customer_count",
                "Corporate customer",
                filters=[("category", "=", '"Corporate"')],
            ),
        ),
        ("How many orders are there?", _count("sales_orders.order_count", None)),
    ],
    ids=["its Term", "its head word", "with a filter", "a kind, filtered", "unsaid"],
)
def test_a_count_of_the_thing_a_metric_counts_is_answered(
    system, question: str, reply: DocumentPlan
) -> None:
    fake, world = system
    fake.rows = lambda statement: [{"n": 7}]
    ask = DocumentAsk([reply])

    answer = result(events(chat(fake, ask, documents=retriever(world)), question))

    assert len(ask.asked) == 1
    assert answer["semantic_query"]["kind"] == "metric_query"
    assert answer["response"] == "n: 7."


def test_a_drafted_count_of_another_thing_is_refused(system) -> None:
    fake, world = system
    drafted = plan_reply(
        "no_metric_fits",
        metrics=["sales_order_lines.pick_list_count"],
        counts="Pick list",
        draft=draft(
            name="pick_list_count",
            dataset="sales_order_lines",
            expr="COUNT(product_id)",
        ),
    )
    ask = DocumentAsk([drafted, NO_COUNT])

    lines = meaning({"pick list": ["sales_order_lines.order_line_count"]})
    answer = result(
        events(
            chat(fake, ask, search=lines, documents=retriever(world)),
            "How many pick lists are there?",
            asker="anna",
        )
    )

    assert "pick_list_count counts Order Line (dataset sales_order_lines), not" in (
        str(ask.asked[1][-1].content)
    )
    assert answer["semantic_query"]["kind"] == "refused"
    assert answer["response"].startswith(
        "No metric could be drafted for this question: "
        "sales_order_lines.pick_list_count counts Order Line"
    )


def test_a_drafted_count_equal_to_a_listed_metric_of_another_thing_is_refused_as_a_miscount(
    system,
) -> None:
    """A drafted count that equals a listed metric of another thing is a
    miscount, not that metric drafted again: for "How many returns were
    there?" a draft of the count of sales orders is refused as counting
    Sales Order, not Return, and neither the repair nor the answer says the
    listed metric "computes this already"."""
    fake, world = system
    drafted = plan_reply(
        "no_metric_fits",
        metrics=["sales_orders.returns_count"],
        counts="Return",
        draft=draft(
            name="returns_count",
            dataset="sales_orders",
            expr="COUNT(DISTINCT order_id)",
        ),
    )
    ask = DocumentAsk([drafted, NO_COUNT])

    orders = meaning({"returns": ["sales_orders.order_count"]})
    answer = result(
        events(
            chat(fake, ask, search=orders, documents=retriever(world)),
            "How many returns were there?",
            asker="anna",
        )
    )

    repair = str(ask.asked[1][-1].content)
    miscount = "returns_count counts Sales Order (dataset sales_orders), not Return"
    assert miscount in repair
    assert "computes this already" not in repair
    assert answer["semantic_query"]["kind"] == "refused"
    assert answer["response"].startswith(
        "No metric could be drafted for this question: sales_orders.returns_count "
        "counts Sales Order"
    )
    assert "computes this already" not in answer["response"]
    assert not [c for c in fake.calls if c[0] == "validate"]


def test_a_count_no_metric_counts_ends_with_the_last_replys_reason(system) -> None:
    """A count that no metric counts ends with the last reply's reason: for
    "How many backorders are there?" a draft of the count of order lines,
    then the same count of those a column no order line has selects, is not
    refused as a listed metric to query "with the question's
    filters", and the answer says that no column tells which lines wait for
    stock."""
    fake, world = system

    def drafting(expr: str) -> DocumentPlan:
        return plan_reply(
            "no_metric_fits",
            metrics=["sales_order_lines.backorder_count"],
            counts="Backorder",
            draft=draft(name="backorder_count", dataset="sales_order_lines", expr=expr),
        )

    found = "No column of the order lines says which of them wait for stock."
    ask = DocumentAsk(
        [
            drafting("COUNT(DISTINCT order_line_id)"),
            drafting("COUNT(DISTINCT order_line_id) FILTER (WHERE is_backorder)"),
            _count("sales_order_lines.order_line_count", "Backorder"),
            plan_reply("no_metric_fits", explanation=found),
        ]
    )

    lines = meaning({"backorder": ["sales_order_lines.order_line_count"]})
    answer = result(
        events(
            chat(fake, ask, search=lines, documents=retriever(world)),
            "How many backorders are there?",
            asker="anna",
        )
    )

    assert "is a kind of Order Line" in str(ask.asked[1][-1].content)
    repair = str(ask.asked[2][-1].content)
    assert "it reads is_backorder, which sales_order_lines does not have" in repair
    assert "computes this already" not in repair
    assert answer["semantic_query"]["kind"] == "refused"
    assert (
        answer["response"] == f"No metric of the semantic project counts this: {found}"
    )
    assert answer["sql_response_from_db"] is None


def test_a_count_that_ends_on_a_refused_query_says_what_the_check_found(system) -> None:
    """A count that ends on a refused query says what the count check
    found, without the repair's instruction: for "How many backorders are
    there?" a query of the count of order lines, a draft of it over a subset
    of them and the same query again end with "order_line_count counts every
    Order Line, and Backorder is a kind of Order Line"."""
    fake, world = system
    drafted = plan_reply(
        "no_metric_fits",
        metrics=["sales_order_lines.backorder_count"],
        counts="Backorder",
        draft=draft(
            name="backorder_count",
            dataset="sales_order_lines",
            expr="COUNT(DISTINCT CASE WHEN quantity > 0 THEN order_line_id END)",
        ),
    )
    query = _count("sales_order_lines.order_line_count", "Backorder")
    lines = meaning({"backorder": ["sales_order_lines.order_line_count"]})

    def asked(*replies: DocumentPlan) -> tuple[DocumentAsk, dict[str, Any]]:
        ask = DocumentAsk(list(replies))
        answer = result(
            events(
                chat(fake, ask, search=lines, documents=retriever(world)),
                "How many backorders are there?",
                asker="anna",
            )
        )
        return ask, answer

    ask, answer = asked(query, drafted, query, query)

    found = (
        "sales_order_lines.order_line_count counts every Order Line, and "
        "Backorder is a kind of Order Line"
    )
    assert f"{found}: filter it to Backorder" in str(ask.asked[1][-1].content)
    assert "computes this already: query it" in str(ask.asked[2][-1].content)
    assert answer["semantic_query"]["kind"] == "refused"
    assert (
        answer["response"] == f"No metric of the semantic project counts this: {found}."
    )
    assert answer["sql_response_from_db"] is None

    # Ending on the draft, the asker is told what it duplicates and no more.
    _, answer = asked(query, drafted, query, drafted)

    assert answer["response"] == (
        "No metric could be drafted for this question: the draft repeats the "
        "listed metric sales_order_lines.order_line_count, which does not answer "
        "the question by itself."
    )


# endregion
# region Sources


def _now() -> Any:
    from datetime import UTC, datetime

    return datetime(2026, 12, 1, tzinfo=UTC)


def test_a_turn_stored_before_documents_were_cited_reads_back_without_passages() -> (
    None
):
    stored = {
        "question": "How many orders?",
        "ontology_generation": "7",
        "semantic_query": {"project": "p", "kind": "metric_query"},
        "models": {},
        "entity_resolutions": [],
        "started_at": "2026-11-30T10:00:00Z",
        "finished_at": "2026-11-30T10:00:02Z",
    }
    read = AnswerSources.model_validate(stored)
    assert read.passages == []
    assert read.semantic_query is not None
    assert read.semantic_query.with_documents is None


# endregion
