# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A starting question, asked as it is written.

The ontology suggests questions, each with the semantic-layer query that
answers it (:mod:`auto_ontology.hopsworks.semantic_suggest`), and the chat
page offers them where a conversation starts. Asked in its own words, such
a question is answered by that query with no plan
(:meth:`~.chat.SemanticChat.starting`). Its answer is a turn of the
conversation like any other, so the next question can change its query or
ask about its result.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from auto_ontology.retrieval.semantic_chat import plan

#: The state of a suggestion a member rejected: its query answers nothing.
_REJECTED = "rejected"
_REQUEST_KEYS = ("table", "metrics", "group_by", "where", "order_by", "limit")


def _words(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold().rstrip("?.! ")


def find(
    question: str, suggestions: Iterable[Mapping[str, Any]]
) -> Mapping[str, Any] | None:
    """The query of the suggestion ``question`` is, word for word but for
    case, spacing and its last mark; ``None`` when it is none of
    ``suggestions`` or a member rejected it. A certified one first."""
    asked = _words(question)
    if not asked:
        return None
    matches = [
        suggestion
        for suggestion in suggestions
        if suggestion.get("state") != _REJECTED
        and isinstance(suggestion.get("structured_query"), Mapping)
        and _words(
            suggestion["structured_query"].get("question") or suggestion.get("name")
        )
        == asked
    ]
    if not matches:
        return None
    matches.sort(key=lambda suggestion: suggestion.get("state") != "certified")
    return matches[0]["structured_query"]


def request_of(query: Mapping[str, Any]) -> dict[str, Any]:
    """``query`` as the request the semantic layer runs."""
    return {key: query.get(key) for key in _REQUEST_KEYS}


def kind_of(query: Mapping[str, Any]) -> str:
    return plan.METRIC_QUERY if query.get("metrics") else plan.LISTING
