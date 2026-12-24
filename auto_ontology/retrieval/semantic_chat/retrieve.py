# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a question reaches in the ontology (plan D42 step 3): metrics,
Terms, column attributes and saved questions by meaning (the vectors) and
by name (the graph's names and the gateway's metric listing), widened one
hop through the mirror of the served build: a Term to its tables, an
attribute to its column's field, a table to the metrics that read it.

Everything here reads the bound graph, the vectors and the names the gateway
listed; nothing reads a source.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from auto_ontology.hopsworks.semantic_project import GatewayMetric
from auto_ontology.store import graph_schema
from auto_ontology.store.context import GraphContextError

logger = logging.getLogger(__name__)

TERM = "Term"
COLUMN_ATTRIBUTE = "ColumnAttribute"
CUSTOM_ANALYSIS = "CustomAnalysis"
METRIC = graph_schema.METRIC
#: Labels searched by meaning, with the hits kept of each.
BY_MEANING: dict[str, int] = {
    METRIC: 8,
    TERM: 4,
    COLUMN_ATTRIBUTE: 8,
    CUSTOM_ANALYSIS: 3,
}
#: Metrics the strong model is shown, at most.
MAX_METRICS = 16
#: Metrics found by name, at most, before the others.
MAX_NAMED_METRICS = 8
#: Saved questions shown as examples, at most.
MAX_SAVED = 3
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by did do does for from had has have how in is it "
    "its many much of on or per show tell that the their them there these this "
    "to was were what when where which who whom why with".split()
)

#: ``question -> hits``, each a mapping with ``label`` and ``id``, best
#: first, as :func:`~auto_ontology.retrieval.data_access.semantic_search.search_semantic_index`
#: returns them.
Search = Callable[[str], Sequence[Mapping[str, Any]]]
#: ``(words, labels) -> hits`` by name in the graph, each with ``label`` and
#: ``id``.
NameSearch = Callable[[Sequence[str], set[str]], Sequence[Mapping[str, Any]]]


@dataclass
class Retrieved:
    """What the strong model is shown of the ontology for one question."""

    #: Candidate metrics, ``<table>.<field>``, the most likely first.
    metrics: list[str] = field(default_factory=list)
    #: The fields over the columns the question reaches, from the mirror,
    #: each ``<dataset>.<column>``.
    dimensions: list[str] = field(default_factory=list)
    #: Tables reached, as :func:`~auto_ontology.dal.metrics.fetch_semantic_context` gives them.
    tables: list[dict[str, Any]] = field(default_factory=list)
    terms: list[dict[str, Any]] = field(default_factory=list)
    #: Saved questions: ``question`` and ``query``.
    saved: list[dict[str, Any]] = field(default_factory=list)
    #: Why a part of the search did not run, for the step's thought.
    skipped: list[str] = field(default_factory=list)


def words(text: str) -> list[str]:
    """The words of ``text`` worth matching names with, lowered, singular
    by a plain ``s``."""
    found = []
    for word in _WORD.findall(text.lower()):
        if word in _STOP or len(word) < 3:
            continue
        found.append(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return list(dict.fromkeys(found))


def metrics_by_name(
    question: str, metrics: Sequence[GatewayMetric], limit: int = MAX_NAMED_METRICS
) -> list[str]:
    """The listed metrics whose name or label shares the most words with
    ``question``, at least one, best first."""
    wanted = set(words(question))
    scored = []
    for position, metric in enumerate(metrics):
        own = set(words(f"{metric.name.replace('_', ' ')} {metric.label or ''}"))
        shared = len(wanted & own)
        if shared:
            scored.append((-shared, len(own), position, metric.name))
    return [name for *_, name in sorted(scored)[:limit]]


def default_search(question: str) -> list[Mapping[str, Any]]:
    """The ontology's vectors searched by meaning, per label."""
    from auto_ontology.retrieval.data_access.semantic_search import (
        search_semantic_index,
    )
    from auto_ontology.utils import get_semantic_objects_retriever

    return search_semantic_index(
        get_semantic_objects_retriever(),
        question,
        label_filter=list(BY_MEANING),
        per_label_k=dict(BY_MEANING),
    )


def default_name_search(
    found: Sequence[str], labels: set[str]
) -> list[Mapping[str, Any]]:
    """Terms and attributes whose name holds one of ``found``, a few per
    word."""
    from auto_ontology.dal.search import fetch_global_search, search_tokens

    hits: list[Mapping[str, Any]] = []
    for word in found:
        tokens = search_tokens(word)
        if tokens:
            hits += fetch_global_search(
                tokens, labels, include_description=False, limit=5
            )
    return hits


def saved_questions(ids: Sequence[str]) -> list[dict[str, Any]]:
    """The suggested or certified questions among ``ids``, with their
    semantic query."""
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.custom_analyses import get_suggestion

    found = []
    for analysis_id in ids:
        row = get_suggestion(analysis_id)
        if row is None or row["state"] == s.ANALYSIS_STATE_REJECTED:
            continue
        query = row["structured_query"] or {}
        found.append(
            {
                "question": query.get("question") or row["name"],
                "query": {
                    key: query.get(key)
                    for key in (
                        "table",
                        "metrics",
                        "group_by",
                        "where",
                        "order_by",
                        "limit",
                    )
                    if query.get(key)
                },
            }
        )
    return found


@dataclass
class Retriever:
    """``search`` by meaning and ``name_search`` default to the app's
    vectors and graph; ``context`` reads the mirror
    (:func:`~auto_ontology.dal.metrics.fetch_semantic_context`)."""

    search: Search = default_search
    name_search: NameSearch = default_name_search
    context: Callable[..., dict[str, Any]] | None = None
    saved: Callable[[Sequence[str]], list[dict[str, Any]]] = saved_questions

    def retrieve(
        self,
        question: str,
        metrics: Sequence[GatewayMetric],
        anchor_fields: Sequence[str] = (),
    ) -> Retrieved:
        """What ``question`` reaches. A failed search by meaning or by name
        is said in ``skipped`` and the other goes on; a graph that is not
        bound raises."""
        from auto_ontology.dal.metrics import fetch_semantic_context

        out = Retrieved()
        hits: list[Mapping[str, Any]] = []
        try:
            hits += list(self.search(question))
        except GraphContextError:
            raise
        except Exception as error:
            logger.warning("Chat search by meaning failed", exc_info=True)
            out.skipped.append(f"search by meaning: {type(error).__name__}: {error}")
        try:
            hits += list(self.name_search(words(question), {TERM, COLUMN_ATTRIBUTE}))
        except GraphContextError:
            raise
        except Exception as error:
            logger.warning("Chat search by name failed", exc_info=True)
            out.skipped.append(f"search by name: {type(error).__name__}: {error}")
        ids: dict[str, list[str]] = {}
        for hit in hits:
            label = str(hit.get("label") or "")
            if hit.get("id") is not None:
                ids.setdefault(label, [])
                if str(hit["id"]) not in ids[label]:
                    ids[label].append(str(hit["id"]))
        context = (self.context or fetch_semantic_context)(
            term_ids=ids.get(TERM, []),
            attribute_ids=ids.get(COLUMN_ATTRIBUTE, []),
            metric_ids=ids.get(METRIC, []),
        )
        listed = {metric.name for metric in metrics}
        by_meaning = [
            str(hit.get("name"))
            for hit in hits
            if hit.get("label") == METRIC and hit.get("name")
        ]
        ordered = [
            *metrics_by_name(question, metrics),
            *by_meaning,
            *context["metrics"],
        ]
        out.metrics = [name for name in dict.fromkeys(ordered) if name in listed][
            :MAX_METRICS
        ]
        out.tables = context["tables"]
        out.terms = context["terms"]
        dimensions = [
            *anchor_fields,
            *context["attribute_dimensions"].values(),
            *(
                column["dimension"]
                for table in context["tables"]
                for column in table["columns"]
                if column.get("dimension")
            ),
        ]
        out.dimensions = list(dict.fromkeys(dimensions))
        out.saved = self.saved(ids.get(CUSTOM_ANALYSIS, [])[:MAX_SAVED])
        return out
