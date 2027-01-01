# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The wwi system as chat sees it after compile: the graph with its mirror of
the served build, a fake gateway serving the generated project, a scripted
strong model and a clock that moves only when slept.

Every question is asked with :data:`TOKEN`, :data:`MEMBER`'s, unless a test
says otherwise, so each gateway call it makes is sent with that token.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage

from auto_ontology.dal.tests.builders import Ontology
from auto_ontology.hopsworks.semantic_mirror import mirror
from auto_ontology.hopsworks.semantic_project import Catalog, Project
from auto_ontology.hopsworks.tests.fakes import STORE
from auto_ontology.hopsworks.tests.semantic_fakes import (
    FakeCatalog,
    FakeSemanticProject,
    build_graph,
    feature_groups,
    serving_wwi,
    wwi_generated,
    wwi_schema,
)
from auto_ontology.retrieval.semantic_chat.chat import Question, SemanticChat
from auto_ontology.retrieval.semantic_chat.drafts import Clock
from auto_ontology.retrieval.semantic_chat.plan import (
    DraftMetric,
    PlanFilter,
    SemanticPlan,
)
from auto_ontology.retrieval.semantic_chat.retrieve import Retriever
from auto_ontology.store import cypher

MEMBER = "meb10000"
TOKEN = "token-of-meb10000"
GENERATED = "models/generated.yml"


def wwi_catalog(files: Mapping[str, str] | None = None) -> Catalog:
    """The catalog a build of ``files``, the generated wwi project by
    default, serves."""
    files = files if files is not None else {GENERATED: wwi_generated()}
    return Catalog.read(FakeCatalog(files, feature_groups(wwi_schema())).answer())


def wwi_system(
    pii: Sequence[tuple[str, str]] = (), **project: Any
) -> tuple[FakeSemanticProject, dict[tuple[str, str], str]]:
    """The bound graph as ingest, compile and the mirror leave it for the
    generated wwi project, and a project that serves that project."""
    columns = build_graph(Ontology(), wwi_schema(), STORE, pii=set(pii))
    fake = serving_wwi(**project)
    if fake.deployment_mode == "PINNED":
        fake.promote(fake.builds[-1].id)
    mirror(Project(fake))
    fake.calls.clear()
    return fake, columns


def metric_id(name: str) -> str:
    [row] = cypher.read("MATCH (m:Metric {name: $name}) RETURN m.id AS id", name=name)
    return str(row["id"])


def meaning(
    found: Mapping[str, Sequence[str]],
) -> Callable[[str], list[dict[str, Any]]]:
    """A search by meaning that finds the metrics ``found`` lists, each
    ``<table>.<metric>``, for a word the question holds, as the vectors
    would."""

    def search(question: str) -> list[dict[str, Any]]:
        hits = []
        for word, names in found.items():
            if word in question.lower():
                hits += [
                    {"label": "Metric", "id": metric_id(name), "name": name}
                    for name in names
                ]
        return hits

    return search


@dataclass
class FakeAsk:
    """The strong model: the replies in order, recording what it was asked."""

    replies: list[SemanticPlan | None]
    asked: list[list[BaseMessage]] = field(default_factory=list)

    def __call__(
        self, messages: list[BaseMessage], schema: type[SemanticPlan]
    ) -> SemanticPlan | None:
        assert schema is SemanticPlan
        self.asked.append(list(messages))
        return self.replies.pop(0)

    def prompt(self, index: int = 0) -> str:
        return str(self.asked[index][-1].content)

    def system(self, index: int = 0) -> str:
        return str(self.asked[index][0].content)


def reply(kind: str = "metric_query", **fields: Any) -> SemanticPlan:
    filters = [
        f
        if isinstance(f, PlanFilter)
        else PlanFilter(group_by=f[0], op=f[1], value=f[2])
        for f in fields.pop("filters", [])
    ]
    values: dict[str, Any] = {
        "kind": kind,
        "table": None,
        "metrics": [],
        "group_by": [],
        "filters": filters,
        "where": [],
        "having": [],
        "order_by": [],
        "limit": None,
        "time_start": None,
        "time_end": None,
        "period": None,
        "every_row": False,
        "draft": None,
        "missing": None,
        "answer": None,
        "counts": None,
        "refers_to": None,
        "chart": None,
        "graph": None,
        "explanation": "",
    }
    values.update(fields)
    return SemanticPlan(**values)


def draft(**fields: Any) -> DraftMetric:
    values: dict[str, Any] = {
        "name": "stock_value",
        "label": "Stock value",
        "description": "The value of the stock on hand at unit price.",
        "dataset": "sales_products",
        "expr": "SUM(stock_on_hand * unit_price)",
    }
    values.update(fields)
    return DraftMetric(**values)


class _Every(set[Any]):
    """The values of a column that has every one."""

    def __contains__(self, value: object) -> bool:
        return True


def chat(
    fake: FakeSemanticProject,
    ask: FakeAsk,
    *,
    search: Callable[[str], list[dict[str, Any]]] | None = None,
    clock: FakeClock | None = None,
    **options: Any,
) -> SemanticChat:
    options.setdefault("cite", None)
    options.setdefault("write", None)
    options.setdefault("held", lambda project, sent: _Every())
    return SemanticChat(
        open_project=lambda: Project(fake),
        ask=ask,
        retriever=Retriever(search=search or (lambda question: [])),
        clock=clock or FakeClock(),
        today=lambda: "2026-12-01",
        **options,
    )


class FakeClock(Clock):
    def __init__(self) -> None:
        self.time = 0.0
        self.slept: list[float] = []
        super().__init__(self._sleep, lambda: self.time)

    def _sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.time += seconds


def events(chat_: SemanticChat, text: str, **question: Any) -> list[dict[str, Any]]:
    """The events of ``text`` asked with :data:`TOKEN`, unless ``question``
    names another."""
    question.setdefault("member_token", TOKEN)
    return list(chat_.stream(Question(question=text, **question)))


def result(found: list[dict[str, Any]]) -> dict[str, Any]:
    [last] = [event for event in found if event["type"] in ("result", "error")]
    assert last["type"] == "result", last
    return last["answer"]


def executed(fake: FakeSemanticProject) -> list[str]:
    """The statements the gateway ran, oldest first."""
    return [call[2] for call in fake.gateway_calls() if call[0] == "execute"]


def compiled_and_run(fake: FakeSemanticProject) -> list[str]:
    """The gateway calls that compiled or ran a statement, by name."""
    return [call[0] for call in fake.gateway_calls() if call[0] in ("sql", "execute")]
