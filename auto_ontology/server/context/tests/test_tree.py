# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

import shutil
from pathlib import Path

import pytest

from auto_ontology.server.context import tree


def _copy(root: Path, name: str, files: dict[str, str]) -> Path:
    copy = root / f"checkpoint-{name}"
    for path, body in files.items():
        (copy / path).parent.mkdir(parents=True, exist_ok=True)
        (copy / path).write_text(body)
    return copy


def test_the_newest_copy_lists_both_trees_and_its_generation(tmp_path: Path) -> None:
    _copy(tmp_path, "000000000006-v3-a", {"context/AGENTS.md": "old"})
    _copy(
        tmp_path,
        "000000000007-v3-b",
        {
            "graph/manifest.json": "{}",
            "views/index.md": "# Index",
            "views/tables/sales_orders.md": "# sales_orders",
            "context/AGENTS.md": "# How to answer",
            "context/policies/_documents.md": "- A rule",
        },
    )

    found = tree.listing(tmp_path)

    assert found == {
        "generation": 7,
        "files": [
            {"path": "context/AGENTS.md", "size": 15},
            {"path": "context/policies/_documents.md", "size": 8},
            {"path": "views/index.md", "size": 7},
            {"path": "views/tables/sales_orders.md", "size": 14},
        ],
    }
    assert tree.read("views/tables/sales_orders.md", tmp_path) == {
        "generation": 7,
        "body": "# sales_orders",
    }
    assert tree.read("context/AGENTS.md", tmp_path)["body"] == "# How to answer"
    assert tree.read("views/missing.md", tmp_path) is None


def test_no_copy_with_the_trees_lists_nothing(tmp_path: Path) -> None:
    _copy(tmp_path, "000000000002-v3-a", {"graph/manifest.json": "{}"})

    assert tree.listing(tmp_path) == {"generation": None, "files": []}
    assert tree.listing(tmp_path / "none") == {"generation": None, "files": []}
    assert tree.read("views/index.md", tmp_path) is None


@pytest.mark.parametrize(
    "path",
    ["graph/manifest.json", "views", "/views/index.md", "views/../graph/x", "../x.md"],
)
def test_a_path_outside_the_two_trees_is_refused(tmp_path: Path, path: str) -> None:
    _copy(tmp_path, "000000000001-v3-a", {"views/index.md": "# Index"})

    with pytest.raises(tree.Refused):
        tree.read(path, tmp_path)


def test_a_copy_replaced_as_it_is_read_is_read_from_the_newer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"views/index.md": "# Index"}
    old = _copy(tmp_path, "000000000006-v3-a", files)
    newest = tree._newest

    def replaced_after(root: Path | None) -> Path | None:
        found = newest(root)
        if old.exists():
            _copy(tmp_path, "000000000007-v3-b", files)
            shutil.rmtree(old)
        return found

    monkeypatch.setattr(tree, "_newest", replaced_after)

    assert tree.read("views/index.md", tmp_path) == {"generation": 7, "body": "# Index"}
    _copy(tmp_path, "000000000006-v3-a", files)
    assert tree.listing(tmp_path)["generation"] == 7
