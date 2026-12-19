# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The dashboard's results in a directory: that each is one member's own,
that a file is written once, and what a refresh and a removal leave. Needs no store and
no cluster."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from auto_ontology.infra import dashboard_files
from auto_ontology.infra.dashboard_files import DashboardFiles, Kept, member_key

TILE = "0b0e7a52-6f0c-4c53-9c0a-3f1d1f6b7a11"
OTHER = "5d1f3c9e-2a44-4f0b-8a7e-9e2b6c1d4f22"
ANN, BOB = "ann", "bob"
NOON = datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC)
MARCH = {
    "refreshed_at": "2026-12-02T12:00:00+00:00",
    "build": 100,
    "columns": ["status", "order_count"],
    "rows": [{"status": "Delivered", "order_count": 31}],
    "chart": None,
}


class Clock:
    """A clock that moves a microsecond a reading."""

    def __init__(self) -> None:
        self.at = NOON

    def __call__(self) -> datetime:
        now = self.at
        self.at += timedelta(microseconds=1)
        return now


@pytest.fixture
def files(tmp_path: Path) -> DashboardFiles:
    return DashboardFiles(tmp_path / "system", now=Clock())


def _tree(root: Path) -> list[str]:
    return sorted(
        str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()
    )


def _of(files: DashboardFiles, member: str = ANN, tile: str = TILE) -> Path:
    return files.root / "dashboard" / tile / member_key(member)


def test_a_result_is_one_file_of_its_tile_and_member_named_by_its_time(
    files: DashboardFiles,
) -> None:
    name = files.write_result(TILE, ANN, MARCH)

    microseconds = int(NOON.timestamp()) * 1_000_000
    assert name.startswith(f"{microseconds:016d}-")
    assert _tree(files.root) == [f"dashboard/{TILE}/{member_key(ANN)}/{name}.json"]
    assert files.kept(TILE, ANN) == Kept(MARCH, None, (name,))
    stored = (_of(files) / f"{name}.json").read_text("utf-8")
    assert json.loads(stored) == MARCH


def test_a_members_directory_is_no_name_a_path_could_be_made_of(
    files: DashboardFiles,
) -> None:
    files.write_result(TILE, "../../chats", MARCH)

    assert re.fullmatch("[0-9a-f]{32}", member_key("../../chats"))
    assert [p.parent.parent.name for p in files.root.rglob("*.json")] == [TILE]
    assert member_key(ANN) != member_key(BOB)


def test_a_member_is_given_their_own_result_alone(files: DashboardFiles) -> None:
    files.write_result(TILE, ANN, MARCH)
    files.write_result(TILE, BOB, {**MARCH, "build": 101})
    files.write_error(TILE, BOB, "no")

    assert files.kept(TILE, ANN).result == MARCH
    assert files.kept(TILE, ANN).error is None
    assert files.kept(TILE, "cat") == Kept()


def test_a_refresh_writes_a_new_file_and_never_an_old_one_again(
    files: DashboardFiles, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = files.write_result(TILE, ANN, MARCH)
    before = (_of(files) / f"{first}.json").stat()
    renamed: list[tuple[str, str]] = []
    rename = os.rename

    def recording(source: Path, target: Path) -> None:
        renamed.append((Path(source).name, Path(target).name))
        rename(source, target)

    monkeypatch.setattr(dashboard_files.os, "rename", recording)
    second = files.write_result(TILE, ANN, {**MARCH, "build": 101})

    assert second > first, "a later result sorts after an earlier one"
    [(temporary, final)] = renamed
    assert temporary.startswith(".tmp-") and final == f"{second}.json"
    after = (_of(files) / f"{first}.json").stat()
    assert (after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size)
    newest = files.kept(TILE, ANN)
    assert newest.result is not None and newest.result["build"] == 101


def test_an_error_counts_until_a_later_result(files: DashboardFiles) -> None:
    result = files.write_result(TILE, ANN, MARCH)
    error = files.write_error(TILE, ANN, "the metric is gone")

    failed = files.kept(TILE, ANN)
    assert failed.result == MARCH, "the result it had"
    assert failed.error == {
        "message": "the metric is gone",
        "at": "2026-12-02T12:00:00.000001+00:00",
    }
    assert failed.names == (result, error)

    again = files.write_result(TILE, ANN, MARCH)
    assert files.kept(TILE, ANN) == Kept(MARCH, None, (again,))


def test_an_error_before_any_result_is_told(files: DashboardFiles) -> None:
    files.write_error(TILE, ANN, "refused")
    found = files.kept(TILE, ANN)
    assert found.result is None
    assert found.error is not None and found.error["message"] == "refused"


def test_keeping_some_deletes_the_members_others_only(files: DashboardFiles) -> None:
    files.write_result(TILE, ANN, MARCH)
    files.write_error(TILE, ANN, "no")
    second = files.write_result(TILE, ANN, MARCH)
    bobs = files.write_result(TILE, BOB, MARCH)
    other = files.write_result(OTHER, ANN, MARCH)
    under_way = _of(files) / ".tmp-0123456789abcdef"
    under_way.write_text("{")

    files.keep_only(TILE, ANN, {second})

    ann, bob = member_key(ANN), member_key(BOB)
    assert _tree(files.root) == sorted(
        [
            f"dashboard/{TILE}/{ann}/.tmp-0123456789abcdef",
            f"dashboard/{TILE}/{ann}/{second}.json",
            f"dashboard/{TILE}/{bob}/{bobs}.json",
            f"dashboard/{OTHER}/{ann}/{other}.json",
        ]
    )
    files.keep_only("9e2b6c1d-2a44-4f0b-8a7e-5d1f3c9e4f22", ANN, {second})


def test_a_removed_tile_leaves_nothing_of_anyone(files: DashboardFiles) -> None:
    files.write_result(TILE, ANN, MARCH)
    files.write_result(TILE, BOB, MARCH)
    files.write_result(OTHER, ANN, MARCH)

    files.remove_tile(TILE)
    files.remove_tile(TILE)

    assert [p.parent.parent.name for p in files.root.rglob("*.json")] == [OTHER]
    assert files.kept(TILE, ANN) == Kept()


@pytest.mark.parametrize("tile_id", ["../chats", "", "not-a-uuid", TILE.upper()])
def test_an_id_that_is_not_a_uuid_names_no_directory(
    files: DashboardFiles, tile_id: str
) -> None:
    for call in (
        lambda: files.write_result(tile_id, ANN, MARCH),
        lambda: files.write_error(tile_id, ANN, "no"),
        lambda: files.kept(tile_id, ANN),
        lambda: files.keep_only(tile_id, ANN, ()),
        lambda: files.remove_tile(tile_id),
    ):
        with pytest.raises(ValueError, match="uuid"):
            call()
    assert not files.root.exists()


def test_the_results_are_reached_only_once_installed(tmp_path: Path) -> None:
    with pytest.raises(dashboard_files.DashboardFilesNotInstalledError):
        dashboard_files.files()

    installed = DashboardFiles(tmp_path)
    dashboard_files.install(installed)
    try:
        assert dashboard_files.files() is installed
    finally:
        dashboard_files.install(None)
