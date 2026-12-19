# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The labelled wwi conversations (``fixtures/wwi_conversations.yaml``)
name only what the generated wwi project serves, and only reply kinds and
chart types chat has: a label that drifts from them would score every
reply wrong."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from auto_ontology.retrieval.semantic_chat import plan
from auto_ontology.retrieval.semantic_chat.tests.support import wwi_catalog

FIXTURE = Path(__file__).with_name("fixtures") / "wwi_conversations.yaml"
CONVERSATIONS = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))["conversations"]
TURNS = [
    (conversation["name"], number, turn)
    for conversation in CONVERSATIONS
    for number, turn in enumerate(conversation["turns"], start=1)
]


def test_there_are_about_ten_conversations_of_three_to_five_turns() -> None:
    assert 8 <= len(CONVERSATIONS) <= 12
    assert all(3 <= len(c["turns"]) <= 5 for c in CONVERSATIONS)
    assert len({c["name"] for c in CONVERSATIONS}) == len(CONVERSATIONS)


@pytest.mark.parametrize(
    ("name", "number", "turn"), TURNS, ids=[f"{n}-{i}" for n, i, _ in TURNS]
)
def test_a_label_names_what_wwi_serves(
    name: str, number: int, turn: dict[str, Any]
) -> None:
    right = turn["right"]
    assert set(right["kind"]) <= set(plan.KINDS), name
    if right.get("refers_to") is not None:
        assert 1 <= right["refers_to"] < number
    shown = right.get("shown")
    assert shown in (None, "any_chart") or set(shown) <= set(plan.REDRAW_TYPES)
    catalog = wwi_catalog()
    served = {metric.name: metric.table for metric in catalog.metrics()}
    wanted = right.get("metrics") or {}
    metrics = [*wanted.get("one_of", []), *wanted.get("has", [])]
    assert set(metrics) <= set(served)
    if "same_as" in wanted:
        assert 1 <= wanted["same_as"] < number
    filters = right.get("filters")
    named = [
        *(right.get("group_by") or {}).get("is", []),
        *(right.get("group_by") or {}).get("has", []),
        *(f["group_by"] for f in (filters if isinstance(filters, list) else ())),
    ]
    for table in {served[metric] for metric in metrics}:
        offered = catalog.group_bys(table)
        for group_by in named:
            assert any(g.accepts(group_by) for g in offered), (
                f"{table} has no group-by {group_by}"
            )
