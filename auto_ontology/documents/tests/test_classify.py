# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Samples of the wwi documents for the fast model, read in a worker that a
file cannot stall."""

from __future__ import annotations

import time
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.documents import classify as classify_module
from auto_ontology.documents.classify import (
    PARSE_BYTES,
    READY,
    SAMPLE_CHARS,
    WORKER_MEMORY,
    Parser,
    by_majority,
    classify,
    classify_entry,
    limit_memory,
    samples,
)

FIXTURES = Path(__file__).parent / "fixtures" / "wwi"


def _stalls_on_the_first(connection: Connection) -> None:
    """A worker that never answers for ``stall.pdf`` and answers the name
    of any other file."""
    connection.send(READY)
    while True:
        item = connection.recv()
        if item is None:
            return
        name, _ = item
        if name == "stall.pdf":
            time.sleep(60)
        connection.send(name)


def _allocates_past_its_cap(connection: Connection) -> None:
    """A worker capped at 64 MiB that answers whether it could allocate the
    number of MiB asked."""
    limit_memory(64 * 1024 * 1024)
    connection.send(READY)
    while True:
        item = connection.recv()
        if item is None:
            return
        try:
            held = bytearray(item[1] * 1024 * 1024)
            connection.send(f"allocated {len(held) // (1024 * 1024)}")
        except MemoryError:
            connection.send("refused")


def test_a_capped_worker_cannot_allocate_past_its_cap() -> None:
    with Parser(serve=_allocates_past_its_cap) as parser:
        assert parser.text("small", 16) == "allocated 16"
        assert parser.text("large", 512) == "refused"


class _Connection:
    def __init__(self, *items: Any) -> None:
        self.items = list(items)
        self.sent: list[Any] = []

    def send(self, item: Any) -> None:
        self.sent.append(item)

    def recv(self) -> Any:
        return self.items.pop(0)


def test_the_worker_caps_its_memory_before_it_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capped: list[tuple[int, int]] = []
    connection = _Connection(
        ("wwi_handbook.md", b"# Order desk\n\nBook the return."), None
    )
    monkeypatch.setattr(
        classify_module,
        "limit_memory",
        lambda budget: capped.append((budget, len(connection.sent))),
    )
    classify_module._serve(connection)  # type: ignore[arg-type]
    assert capped == [(WORKER_MEMORY, 0)]
    assert connection.sent == [READY, "Order desk\nBook the return."]


def test_each_format_is_sampled_by_its_text_or_left_to_its_name() -> None:
    names = ["wwi_glossary.pdf", "wwi_order_guide.docx", "wwi_codes.xlsx"]
    paths = [*names, "wwi_handbook.md", "logo.png", "gone.md"]
    read: list[tuple[str, int]] = []

    def reading(path: str, max_bytes: int) -> bytes:
        read.append((path, max_bytes))
        return (FIXTURES / path).read_bytes()

    found = samples(paths, reading)

    assert "Customer" in (found["wwi_glossary.pdf"] or "")
    assert found["wwi_order_guide.docx"] and found["wwi_codes.xlsx"]
    assert (found["wwi_handbook.md"] or "").startswith("Wide World Importers")
    assert all(len(text or "") <= SAMPLE_CHARS for text in found.values())
    assert (found["logo.png"], found["gone.md"]) == (None, None)
    assert {max_bytes for _, max_bytes in read} == {PARSE_BYTES}
    assert "logo.png" not in {path for path, _ in read}

    assert samples(paths, reading, read_text=False) == dict.fromkeys(paths)


def test_a_pptx_is_sampled_by_its_slides_in_the_worker() -> None:
    from auto_ontology.documents.tests.support import returns_deck

    deck = returns_deck()
    found = samples(["wwi_returns.pptx"], lambda path, max_bytes: deck)
    text = found["wwi_returns.pptx"] or ""
    assert text.startswith(
        "Slide 1: Wide World Importers: returns\nOrder desk training"
    )
    assert "Slide 2: Returning stock\nCheck the order line" in text
    assert "Ask the customer for the invoice number." in text
    assert "RET | Return" in text


def test_the_model_is_told_each_kind_in_the_terms_members_use() -> None:
    told: list[str] = []

    def ask(messages: list[Any], schema: Any) -> None:
        told.append(str(messages[0].content))

    assert classify({"wwi_handbook.md": None}, ask) is None
    kinds = {
        line[2:].split(":")[0]: line
        for line in told[0].splitlines()
        if line[:2] == "- "
    }
    assert list(kinds) == ["glossary", "guide", "both", "policy", "other"]
    assert "defines the organisation's terms" in kinds["glossary"]
    for word in ("processes", "procedures", "guidelines", "business rules"):
        assert word in kinds["guide"]
    for word in ("rules the organisation's work must follow", "regulation"):
        assert word in kinds["policy"]


def test_a_file_that_stalls_its_worker_is_left_and_the_next_one_read() -> None:
    with Parser(seconds=1.0, serve=_stalls_on_the_first) as parser:
        started = time.monotonic()
        assert parser.text("stall.pdf", b"%PDF") is None
        assert time.monotonic() - started < 30
        assert parser.text("next.pdf", b"%PDF") == "next.pdf"


def _answering(*kinds: str):
    """A fast model that answers the files asked, in order, as ``kinds``,
    and how many times it was asked; no answer once ``kinds`` is empty."""
    asked: list[str] = []

    def ask(messages: list[Any], schema: Any) -> Any:
        asked.append(str(messages[1].content))
        if not kinds:
            return None
        paths = [
            line.removeprefix("File: ")
            for line in asked[-1].splitlines()
            if line.startswith("File: ")
        ]
        return schema.model_validate(
            {
                "files": [
                    {"path": path, "kind": kind, "reason": f"Read as {kind}"}
                    for path, kind in zip(paths, kinds, strict=False)
                ]
            }
        )

    return ask, asked


def _reading(path: str, max_bytes: int) -> bytes:
    return (FIXTURES / path).read_bytes()


def test_an_auto_entry_is_its_files_kind_or_most_of_its_files() -> None:
    ask, asked = _answering("glossary")
    found = classify_entry(["wwi_glossary.pdf"], _reading, ask=ask)
    assert (found.kinds, found.reason) == (("glossary",), "Read as glossary")
    assert "Text:" in asked[0]

    ask, _ = _answering("glossary", "guide", "guide")
    paths = ["wwi_glossary.pdf", "wwi_order_guide.docx", "wwi_handbook.md"]
    found = classify_entry(paths, _reading, ask=ask)
    assert (found.kinds, found.reason) == (
        ("guide",),
        "2 of 3 of its files read as guide",
    )

    ask, _ = _answering("both", "other")
    found = classify_entry(paths[:2], _reading, ask=ask)
    assert found.kinds == ("glossary", "guide")


def test_an_auto_entry_without_an_answer_or_a_readable_file_has_no_kinds() -> None:
    ask, asked = _answering()
    silent = classify_entry(["wwi_handbook.md"], _reading, ask=ask)
    assert (silent.kinds, silent.read_as) == (None, ("other",))
    assert silent.reason == "the fast model did not answer"

    def unreadable(path: str, max_bytes: int) -> bytes:
        raise OSError("gone")

    asked.clear()
    gone = classify_entry(["wwi_handbook.md"], unreadable, ask=ask)
    assert (gone.kinds, gone.reason) == (None, "none of its files could be read")
    assert asked == []
    assert by_majority([]) is None


def test_each_answer_says_whether_the_file_was_judged_by_its_text() -> None:
    ask, asked = _answering("glossary", "other")

    def unreadable_contacts(path: str, max_bytes: int) -> bytes:
        if path == "wwi_returns_contacts.txt":
            raise OSError("gone")
        return _reading(path, max_bytes)

    found = samples(
        ["wwi_glossary.pdf", "wwi_returns_contacts.txt"], unreadable_contacts
    )
    answered = classify(found, ask)

    assert answered is not None
    assert [(a["path"], a["read"]) for a in answered] == [
        ("wwi_glossary.pdf", True),
        ("wwi_returns_contacts.txt", False),
    ]
    assert "(name only)" in asked[0].split("File: wwi_returns_contacts.txt")[1]
