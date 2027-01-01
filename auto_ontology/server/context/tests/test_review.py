# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What the answers members marked wrong drew on, from the agent's feedback
and traces as the Hopsworks agent SDK reads them."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from auto_ontology.agent import turn as turns
from auto_ontology.agent.app import record_used
from auto_ontology.agent.sources import GENERAL, POLICY_OR_GENERAL
from auto_ontology.server.context import review


@dataclass
class _Verdict:
    trace_id: str
    questions: list[str]
    note: str | None = None
    created_at: str | None = None


@dataclass
class _Page:
    feedback: list[_Verdict]


@dataclass
class _Trace:
    spans: list[dict[str, Any]] = field(default_factory=list)


def _span(**used: Any) -> dict[str, Any]:
    return {
        "attributes": {
            f"ontology.{key}": json.dumps(value) for key, value in used.items()
        }
    }


class _Agent:
    def __init__(self, verdicts: list[_Verdict], traces: dict[str, _Trace]) -> None:
        self.verdicts = verdicts
        self.traces = traces
        self.asked: list[dict[str, Any]] = []

    def feedback(self, *, limit: int, verdict: str) -> _Page:
        self.asked.append({"limit": limit, "verdict": verdict})
        return _Page(self.verdicts[:limit])

    def trace(self, trace_id: str) -> _Trace:
        if trace_id not in self.traces:
            raise LookupError(f"no trace {trace_id}")
        return self.traces[trace_id]


def test_the_items_wrong_answers_used_are_ranked_and_general_ones_listed() -> None:
    agent = _Agent(
        [
            _Verdict("t1", ["How many orders?"]),
            _Verdict("t2", ["Orders by region?"]),
            _Verdict("t3", ["What is churn?"], note="We define it per contract."),
            _Verdict("t4", ["Refund rules?"]),
            _Verdict("t5", ["May I refund 700?"]),
        ],
        {
            "t1": _Trace([{"attributes": {}}, _span(metrics=["order_count"])]),
            "t2": _Trace([_span(metrics=["order_count", "revenue"])]),
            "t3": _Trace([_span(source=GENERAL)]),
            "t5": _Trace([_span(source=POLICY_OR_GENERAL)]),
            "t4": _Trace([_span(context_files=["policies/refunds.md"])]),
        },
    )

    found = review.review(agent, limit=10)

    assert agent.asked == [{"limit": 10, "verdict": "negative"}]
    assert found["verdicts"] == 5
    assert [(i["kind"], i["name"], i["negative"]) for i in found["items"]] == [
        ("metric", "order_count", 2),
        ("context_file", "policies/refunds.md", 1),
        ("metric", "revenue", 1),
    ]
    assert found["items"][0]["questions"] == ["How many orders?", "Orders by region?"]
    assert [(g["question"], g["note"]) for g in found["general"]] == [
        ("What is churn?", "We define it per contract."),
        ("May I refund 700?", None),
    ]


def test_a_trace_not_read_or_past_the_time_is_counted_unread(monkeypatch) -> None:
    """Also one whose read began in time and does not end in it."""
    monkeypatch.setattr(review, "SECONDS", 0.3)
    release = threading.Event()

    class Slow(_Agent):
        def trace(self, trace_id: str) -> _Trace:
            if trace_id == "t2":
                release.wait(10)
            return super().trace(trace_id)

    agent = Slow(
        [_Verdict("gone", ["Q1"]), _Verdict("t1", ["Q2"]), _Verdict("t2", ["Q3"])],
        {
            "t1": _Trace([_span(metrics=["order_count"])]),
            "t2": _Trace([_span(metrics=["revenue"])]),
        },
    )
    began = time.monotonic()
    try:
        found = review.review(agent)
        assert time.monotonic() - began < 5
    finally:
        release.set()

    assert found["unread"] == 2
    assert [i["name"] for i in found["items"]] == ["order_count"]


def test_what_a_turn_used_is_put_on_its_span(monkeypatch) -> None:
    recorded: dict[str, Any] = {}

    class _Recording:
        def set_attribute(self, key: str, value: Any) -> None:
            recorded[key] = value

    from opentelemetry import trace

    monkeypatch.setattr(trace, "get_current_span", lambda: _Recording())
    reply = turns.Reply(
        text="x",
        citations=[],
        metadata={"ontology": {"source": "From your data.", "metrics": ["a"]}},
    )

    record_used(reply)

    assert recorded == {
        "ontology.source": '"From your data."',
        "ontology.metrics": '["a"]',
    }
    assert review._used(_Trace([{"attributes": recorded}])) == {
        "source": "From your data.",
        "metrics": ["a"],
    }
