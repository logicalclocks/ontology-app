# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The path guard of the wwi order desk's system, ``sales-ontology`` in the
owner's home: what the app lists, reads and makes entries of, and which
entries the documents job reads."""

from __future__ import annotations

from pathlib import Path

import pytest

from auto_ontology.documents.guard import DATA, Guard, PathRefused, configured
from auto_ontology.hopsworks import current_files, identity, ontology_store
from auto_ontology.hopsworks.tests.system_files import system_directory
from auto_ontology.infra import chat_files, dashboard_files

OWNER = "meb10000"
SYSTEM = "Users/meb10000/sales-ontology"
GUARD = Guard(SYSTEM, OWNER)


def test_the_guard_keeps_other_homes_and_the_systems_data_out() -> None:
    assert GUARD.readable("/Resources/wwi_documents/") == "Resources/wwi_documents"
    assert GUARD.readable("Users/meb10000/handbooks/desk.md")
    assert GUARD.entry("Users/meb10000", recursive=False) == "Users/meb10000"
    for refused, match in [
        ("Users/colleague/private", "a member's home"),
        (SYSTEM, "system's own directory"),
        (f"{SYSTEM}/relate/graph", "system's own directory"),
        (f"{SYSTEM}/chats/1/message.md", "system's own directory"),
        (f"{SYSTEM}/analytics", "system's own directory"),
        (f"{SYSTEM}/dashboard/tile", "system's own directory"),
        ("Resources/../Users/colleague", "not a path in the project"),
        ("hdfs://nn/Projects/p/Resources", "not a path in the project"),
    ]:
        with pytest.raises(PathRefused, match=match):
            GUARD.readable(refused)
    with pytest.raises(PathRefused, match="holds the system's own directory"):
        GUARD.entry("Users/meb10000")
    with pytest.raises(PathRefused, match="every member's home"):
        GUARD.entry("Users", recursive=False)
    assert GUARD.browsable("") == ""
    assert GUARD.listed("Users", "Users/meb10000")
    assert not GUARD.listed("Users", "Users/colleague")
    assert not GUARD.listed("Users/meb10000", SYSTEM)
    with pytest.raises(PathRefused, match="a member's home"):
        Guard(None, None).readable("Users/meb10000/handbooks")


def test_a_directory_of_documents_in_the_system_directory_may_be_read() -> None:
    documents = f"{SYSTEM}/wwi_documents"
    assert GUARD.entry(documents) == documents
    assert GUARD.entry(f"{documents}/wwi_glossary.pdf") == (
        f"{documents}/wwi_glossary.pdf"
    )
    assert GUARD.browsable(documents) == documents
    assert GUARD.listed(SYSTEM, documents)
    assert GUARD.entry(f"{SYSTEM}/chatsroom") == f"{SYSTEM}/chatsroom"
    for path, recursive in [(SYSTEM, False), (SYSTEM, True)]:
        with pytest.raises(PathRefused, match="system's own directory"):
            GUARD.entry(path, recursive)
    with pytest.raises(PathRefused, match="system's own directory"):
        GUARD.browsable(SYSTEM)
    for name in DATA:
        assert not GUARD.listed(SYSTEM, f"{SYSTEM}/{name}")


def test_the_data_directories_are_those_the_app_writes() -> None:
    assert set(DATA) == {
        ontology_store._RELATE,
        chat_files._CHATS,
        chat_files._ANALYTICS,
        dashboard_files._DASHBOARD,
    }


@pytest.mark.parametrize(
    "path",
    [
        # Full paths, this project's or another's.
        "Projects/sales/Users/colleague/private",
        "/Projects/sales/Resources/wwi_documents",
        "Projects/other/Resources",
        # A shared dataset's alias, and a scheme the dataset API drops.
        "other::Resources/wwi_documents",
        "sales::Users/colleague/private",
        "x:/Users/colleague/private",
        "Users/meb10000/sales-ontology:x",
        # Encoded names, which a second decoding would turn into others.
        "Users/meb10000/sales-ontology%2Fchats",
        "Resources/%2E%2E/Users/colleague",
        "Users%2Fcolleague/private",
        # A backslash and control characters.
        "Users\\colleague\\private",
        "Resources/wwi\x00documents",
        "Resources/wwi\x1bdocuments",
        # Empty, . and .. parts.
        "Resources//wwi_documents",
        "Resources/./wwi_documents",
        "Users/meb10000/../colleague",
    ],
)
def test_only_the_path_as_the_projects_datasets_name_it_is_taken(path: str) -> None:
    for check in (GUARD.readable, GUARD.entry, GUARD.browsable):
        with pytest.raises(PathRefused, match="not a path in the project"):
            check(path)
    assert not GUARD.listed("Resources", path)


def test_a_recursive_entry_holding_the_system_directory_is_refused() -> None:
    nested = Guard("Users/meb10000/systems/sales-ontology", OWNER)
    for ancestor in ("Users/meb10000", "Users/meb10000/systems"):
        with pytest.raises(PathRefused, match="holds the system's own directory"):
            nested.entry(ancestor)
        assert nested.entry(ancestor, recursive=False) == ancestor
    assert nested.entry("Users/meb10000/systems/other") == (
        "Users/meb10000/systems/other"
    )


def test_the_configured_guard_opens_only_the_home_of_the_member_the_app_runs_as(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    system_directory(tmp_path / "Users" / OWNER, monkeypatch)
    monkeypatch.setattr(current_files, "HOPSFS_MOUNT", tmp_path)
    monkeypatch.setenv(identity.HOME_ENV, f"/hopsfs/Users/{OWNER}")
    guard = configured()
    assert (guard.system, guard.owner) == (SYSTEM, OWNER)
    assert guard.readable("Users/meb10000/handbooks") == "Users/meb10000/handbooks"
    with pytest.raises(PathRefused, match="a member's home"):
        guard.readable("Users/colleague/private")
    with pytest.raises(PathRefused, match="system's own directory"):
        guard.readable(f"{SYSTEM}/chats")

    monkeypatch.delenv(identity.HOME_ENV)
    with pytest.raises(PathRefused, match="a member's home"):
        configured().readable("Users/meb10000/handbooks")
