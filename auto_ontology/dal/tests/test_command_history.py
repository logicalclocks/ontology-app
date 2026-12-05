# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The command chat's history, in RonDB: what an entry keeps, what became
of it, the bound on a thread, and that a thread is one member's view of
one system."""

from __future__ import annotations

import os
from typing import Any

import pytest

from auto_ontology.dal import command_history as history
from auto_ontology.dal import migrations
from auto_ontology.dal import schema as s

WWI = "wwi"
RENAME = [
    {
        "op": "rename_role",
        "summary": "Rename the role Picker to Order picker",
        "count": 1,
    }
]


@pytest.fixture(autouse=True)
def require_store() -> None:
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    from auto_ontology.dal.session import store

    store().query_write(s.command_history.delete())


def _record(
    command: str = "rename Picker to Order picker",
    *,
    username: str = "anna",
    tab: str = "processes",
    system: str = WWI,
    preview: str | None = "preview-1",
) -> dict[str, Any]:
    return history.record(
        username=username,
        system=system,
        tab=tab,
        command=command,
        answer="1 change, 1 object: Apply to make them.",
        operations=RENAME if preview else [],
        objects=1 if preview else 0,
        preview=preview,
    )


def _settle(preview: str, state: str, username: str = "anna", **values: Any) -> bool:
    return history.settle(
        preview, username=username, system=WWI, tab="processes", state=state, **values
    )


def test_the_create_step_holds_no_value_of_the_data() -> None:
    """A row keeps what the preview showed: no column for rows, values or
    the operations' targets."""
    create = next(
        step for step in migrations.steps() if step.id == "create:command_history"
    )
    assert create.table == s.command_history.name
    assert {column.name for column in s.command_history.columns} == {
        "id",
        "username",
        "system_slug",
        "tab",
        "command",
        "answer",
        "operations",
        "objects",
        "preview",
        "state",
        "generation",
        "outcome",
        "reason",
        "created_at",
        "decided_at",
    }


def test_a_command_with_a_preview_is_proposed_and_one_without_refused() -> None:
    proposed = _record()
    refused = _record("delete the Term Order", preview=None)

    assert proposed["state"] == history.PROPOSED
    assert proposed["preview"] == "preview-1"
    assert proposed["operations"] == RENAME
    assert proposed["objects"] == 1
    assert refused["state"] == history.REFUSED
    assert refused["operations"] is None
    assert [e["command"] for e in history.entries("anna", WWI, "processes")] == [
        "delete the Term Order",
        "rename Picker to Order picker",
    ]


def test_an_entry_is_settled_once_with_its_outcome() -> None:
    _record()
    outcome = {
        "done": ["Rename the role Picker to Order picker"],
        "skipped": [{"summary": "Certify step 2", "reason": "It is gone."}],
    }

    assert _settle("preview-1", history.APPLIED, generation=7, outcome=outcome)
    assert not _settle("preview-1", history.CANCELLED)

    (entry,) = history.entries("anna", WWI, "processes")
    assert entry["state"] == history.APPLIED
    assert entry["generation"] == 7
    assert entry["outcome"] == outcome
    assert entry["decided_at"] is not None


def test_only_the_threads_own_entry_is_settled() -> None:
    _record()

    assert not _settle("preview-1", history.STALE, username="olle")
    assert not history.settle(
        "preview-1", username="anna", system=WWI, tab="taxonomy", state=history.STALE
    )
    assert not history.settle(
        "preview-1",
        username="anna",
        system="other",
        tab="processes",
        state=history.STALE,
    )
    assert _settle("preview-1", history.STALE, reason="Picker changed")
    (entry,) = history.entries("anna", WWI, "processes")
    assert (entry["state"], entry["reason"]) == (history.STALE, "Picker changed")


def test_a_thread_keeps_its_newest_entries() -> None:
    for n in range(history.KEPT + 3):
        _record(f"command {n}", preview=None)
    _record("olle's command", username="olle", preview=None)
    _record("anna's taxonomy command", tab="taxonomy", preview=None)

    kept = history.entries("anna", WWI, "processes")
    assert len(kept) == history.KEPT
    assert kept[0]["command"] == f"command {history.KEPT + 2}"
    assert kept[-1]["command"] == "command 3"
    assert history.count_entries("anna", WWI, "processes") == history.KEPT
    assert history.count_entries("olle", WWI, "processes") == 1
    assert history.count_entries("anna", WWI, "taxonomy") == 1


def test_a_thread_is_read_by_pages_newest_first() -> None:
    for n in range(5):
        _record(f"command {n}", preview=None)

    page = history.entries("anna", WWI, "processes", skip=1, limit=2)

    assert [entry["command"] for entry in page] == ["command 3", "command 2"]


def test_a_member_reads_and_clears_only_their_own_view() -> None:
    _record("anna's")
    _record("anna's taxonomy", tab="taxonomy", preview=None)
    _record("anna's elsewhere", system="other", preview=None)
    _record("olle's", username="olle", preview="preview-2")

    assert [e["command"] for e in history.entries("olle", WWI, "processes")] == [
        "olle's"
    ]
    assert history.clear("anna", WWI, "processes") == 1

    assert history.entries("anna", WWI, "processes") == []
    assert history.count_entries("anna", WWI, "taxonomy") == 1
    assert history.count_entries("anna", "other", "processes") == 1
    assert history.count_entries("olle", WWI, "processes") == 1
