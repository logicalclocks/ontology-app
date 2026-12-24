# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``CustomAnalysis`` reads and writes on the relate store.

A CustomAnalysis is a question the ontology suggested (``origin``
suggested), which carries the semantic-layer query that answers it in
``structured_query``. A suggestion is ``suggested`` until a member certifies
or rejects it; a rejected one is kept so that it is never suggested again,
and no list of analyses shows it.

A member's decision reaches the semantic layer when the compile job
publishes the suggestions again. Until then it waits: the suggestions'
states in the graph differ from the ones the last publication that
succeeded published, whose digest the job keeps in the app's
configurations (:func:`decisions_unpublished`, :func:`record_published`).
A decision and its waiting are one write of the graph, and the waiting ends
only when a publication of that graph succeeds.

The read that feeds retrieval answers ``True`` for
:func:`custom_analysis_exists` when the store fails, as on RonDB; called with
no graph bound it still raises
:class:`~auto_ontology.store.context.GraphContextError`: that is a thread
started without ``carry()``, a programming error.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Collection, Iterable, Mapping
from typing import Any

from auto_ontology.dal.schema import (
    ANALYSIS_STATE_CERTIFIED,
    ANALYSIS_STATE_REJECTED,
    ANALYSIS_STATE_SUGGESTED,
    ANALYSIS_SUGGESTED,
)
from auto_ontology.dal.settings import get_configuration, set_configuration
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import GraphContextError, graph_transaction

logger = logging.getLogger(__name__)

_LABEL = graph_schema.CUSTOM_ANALYSIS
_MODEL = graph_schema.node(_LABEL)
_structured_query = _MODEL.property("structured_query").decode


class CustomAnalysisNameConflict(Exception):
    """Raised when a write would collide with another CustomAnalysis name."""


# ---------------------------------------------------------------------------
# Shared traversal
# ---------------------------------------------------------------------------


def listed(variable: str) -> str:
    """Cypher that holds for the CustomAnalysis bound to *variable* when a
    list of analyses shows it to every role: it has a structured query and is
    not a rejected suggestion.

    The project's copy holds the analyses it admits
    (:data:`auto_ontology.store.allowlist.ALLOWLIST`), so the copy holds what
    ``GET /api/custom-analyses`` returns to a reader: a change here bumps
    :data:`~auto_ontology.store.allowlist.POLICY_VERSION`.
    """
    return (
        f"{variable}.structured_query IS NOT NULL"
        f" AND {variable}.state <> '{ANALYSIS_STATE_REJECTED}'"
    )


def _matching(search: str | None) -> tuple[str, dict[str, Any]]:
    """The ``WHERE`` on ``ca`` of every read of the visible analysis set, and
    its parameters: what :func:`listed` admits, a name containing *search* in
    any case.

    One function, so :func:`list_custom_analyses` and
    :func:`count_custom_analyses` cannot disagree about what matches.
    """
    conditions = [listed("ca")]
    parameters: dict[str, Any] = {}
    if search and search.strip():
        # A literal substring in any case, as the escaped ILIKE was.
        conditions.append("toLower(ca.name) CONTAINS toLower($search)")
        parameters["search"] = search.strip()
    return f"WHERE {' AND '.join(conditions)}\n", parameters


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def list_custom_analyses(
    *,
    search: str | None = None,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Analyses as ``{id, name, description, origin, state,
    structured_query}``, rejected suggestions left out.

    *search* keeps the names containing it in any case. By name in lower case
    then id; *skip* and *limit* select a window of that order. Pair with
    :func:`count_custom_analyses` for the total.
    """
    where, parameters = _matching(search)
    order, paging = cypher.page(["toLower(ca.name)"], "ca.id", skip=skip, limit=limit)
    rows = cypher.read(
        f"MATCH (ca:CustomAnalysis)\n{where}RETURN {_SUGGESTION_FIELDS}\n{order}",
        **parameters,
        **paging,
    )
    return [
        {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "origin": row["origin"],
            "state": row["state"],
            "structured_query": _structured_query(row["structured_query"]),
        }
        for row in rows
    ]


def count_custom_analyses(*, search: str | None = None) -> int:
    """The unpaged size of :func:`list_custom_analyses`, from the same filter."""
    where, parameters = _matching(search)
    rows = cypher.read(
        f"MATCH (ca:CustomAnalysis)\n{where}RETURN count(ca) AS total", **parameters
    )
    return int(rows[0]["total"]) if rows else 0


def find_analysis_by_name(
    name: str,
    exclude_id: str | None,
) -> dict[str, str] | None:
    """Another analysis named exactly *name*, or ``None``."""
    rows = cypher.read(
        "MATCH (ca:CustomAnalysis {name: $name})\n"
        "WHERE $exclude_id IS NULL OR ca.id <> $exclude_id\n"
        "RETURN ca.id AS id, ca.name AS name ORDER BY id LIMIT 1",
        name=name,
        exclude_id=exclude_id,
    )
    return {"id": rows[0]["id"], "name": rows[0]["name"]} if rows else None


def custom_analysis_exists(database_name: str | None = None) -> bool:
    """Is there at least one custom analysis, optionally a certified
    suggestion asked of *database_name*? **Fails open**: a failed probe
    returns ``True``.
    """
    try:
        if not database_name:
            return bool(cypher.read("MATCH (ca:CustomAnalysis) RETURN 1 AS n LIMIT 1"))
        return bool(list_suggestions(database_name, states=[ANALYSIS_STATE_CERTIFIED]))
    except GraphContextError:
        raise
    except Exception:
        logger.warning("custom_analysis_exists: query failed", exc_info=True)
        return True


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def _semantic_query_text(query: Mapping[str, Any]) -> str:
    """A suggestion's query as text: its MetricFlow SQL, else its parts."""
    if query.get("sql"):
        return " ".join(str(query["sql"]).split())
    text = "metrics " + ", ".join(query.get("metrics") or [])
    if query.get("table"):
        text += f" of {query['table']}"
    if query.get("group_by"):
        text += " by " + ", ".join(query["group_by"])
    if query.get("where"):
        text += " where " + " and ".join(query["where"])
    if query.get("order_by"):
        text += " order by " + ", ".join(query["order_by"])
    if query.get("limit") is not None:
        text += f" limit {query['limit']}"
    return text


# ---------------------------------------------------------------------------
# Suggestions
# ---------------------------------------------------------------------------

_SUGGESTION_FIELDS = (
    "ca.id AS id, ca.name AS name, ca.description AS description,\n"
    "  ca.origin AS origin, ca.state AS state,\n"
    "  ca.structured_query AS structured_query"
)


def _suggestion(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "structured_query": _structured_query(row["structured_query"])}


def list_suggestions(
    database_name: str | None = None,
    *,
    states: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    """The suggested analyses, in every state unless *states* narrows them,
    as ``{id, name, description, origin, state, structured_query}``.

    *database_name* keeps those asked of that database, which their
    ``structured_query`` names. By name in lower case, then id.
    """
    parameters: dict[str, Any] = {"suggested": ANALYSIS_SUGGESTED}
    where = "WHERE ca.structured_query IS NOT NULL"
    if states is not None:
        where += " AND ca.state IN $states"
        parameters["states"] = list(states)
    rows = cypher.read(
        "MATCH (ca:CustomAnalysis {origin: $suggested})\n"
        f"{where}\n"
        f"RETURN {_SUGGESTION_FIELDS}\n"
        "ORDER BY toLower(name), id",
        **parameters,
    )
    return [
        found
        for found in (_suggestion(row) for row in rows)
        if database_name is None
        or (found["structured_query"] or {}).get("database") == database_name
    ]


def get_suggestion(analysis_id: str) -> dict[str, Any] | None:
    """One suggested analysis as :func:`list_suggestions` returns it, or
    ``None`` when *analysis_id* is no suggestion."""
    rows = cypher.read(
        "MATCH (ca:CustomAnalysis {id: $id})\n"
        "WHERE ca.origin = $suggested AND ca.structured_query IS NOT NULL\n"
        f"RETURN {_SUGGESTION_FIELDS}",
        id=analysis_id,
        suggested=ANALYSIS_SUGGESTED,
    )
    return _suggestion(rows[0]) if rows else None


def get_suggestions(analysis_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    """The suggested analyses among *analysis_ids*, by id, each as
    :func:`get_suggestion` returns it; an id that is no suggestion is
    absent."""
    rows = cypher.read_rows(
        "UNWIND $rows AS analysis_id\n"
        "MATCH (ca:CustomAnalysis {id: analysis_id})\n"
        "WHERE ca.origin = $suggested AND ca.structured_query IS NOT NULL\n"
        f"RETURN {_SUGGESTION_FIELDS}",
        list(dict.fromkeys(analysis_ids)),
        suggested=ANALYSIS_SUGGESTED,
    )
    return {row["id"]: _suggestion(row) for row in rows}


def insert_suggestion(
    name: str,
    description: str | None,
    structured_query: Mapping[str, Any],
) -> dict[str, Any]:
    """Store a suggested analysis in state ``suggested``; returns it as
    :func:`list_suggestions` does. Stamped as the caller's binding and source
    block say.

    Raises :class:`CustomAnalysisNameConflict` when *name* is taken, and
    ``relate.IntegrityError`` when another writer took it since the check.
    """
    if find_analysis_by_name(name, exclude_id=None) is not None:
        raise CustomAnalysisNameConflict(
            f"another CustomAnalysis already uses name {name!r}"
        )
    props = _MODEL.created(
        {
            "name": name,
            "description": description,
            "origin": ANALYSIS_SUGGESTED,
            "state": ANALYSIS_STATE_SUGGESTED,
            "structured_query": dict(structured_query),
        }
    )
    rows = cypher.write(
        f"CREATE (ca:CustomAnalysis) SET ca = $props SET ca += $prov\n"
        f"RETURN {_SUGGESTION_FIELDS}",
        props=props,
    )
    return _suggestion(rows[0])


def set_suggestion_state(analysis_id: str, state: str) -> dict[str, Any] | None:
    """Move a suggested analysis to *state* and return it, or ``None`` when
    *analysis_id* is no suggestion. Raises ``ValueError`` for a state that is
    not one of the three."""
    if state not in graph_schema.ANALYSIS_STATES:
        raise ValueError(f"no analysis state {state!r}")
    with graph_transaction():
        if get_suggestion(analysis_id) is None:
            return None
        cypher.write(
            "MATCH (ca:CustomAnalysis {id: $id})\n"
            + cypher.changing("ca", "SET ca.state = $state"),
            id=analysis_id,
            state=state,
        )
        return get_suggestion(analysis_id)


def set_suggestion_states(analysis_ids: Iterable[str], state: str) -> list[str]:
    """Move each suggested analysis of *analysis_ids* not yet in *state* to
    it, in one statement a batch, and return the ids moved; an id that is no
    suggestion, or already in *state*, is left alone. Raises ``ValueError``
    as :func:`set_suggestion_state` does."""
    if state not in graph_schema.ANALYSIS_STATES:
        raise ValueError(f"no analysis state {state!r}")
    with graph_transaction():
        rows = cypher.write_rows(
            "UNWIND $rows AS analysis_id\n"
            "MATCH (ca:CustomAnalysis {id: analysis_id})\n"
            "WHERE ca.origin = $suggested AND ca.structured_query IS NOT NULL\n"
            "  AND ca.state <> $state\n"
            + cypher.changing("ca", "SET ca.state = $state")
            + "\nRETURN ca.id AS id",
            list(dict.fromkeys(analysis_ids)),
            suggested=ANALYSIS_SUGGESTED,
            state=state,
        )
    return [row["id"] for row in rows]


#: The configuration that holds :func:`suggestion_states_digest` of the
#: suggestions the last publication that succeeded published.
PUBLISHED_KEY = "suggestions_published"


def _digest(states: list[list[str]]) -> str:
    return hashlib.sha256(json.dumps(states).encode()).hexdigest()


def suggestion_states_digest() -> str:
    """A digest of each suggested analysis's id and state in the bound
    graph: what a member's decisions change of what a publication of the
    suggestions publishes."""
    rows = cypher.read(
        "MATCH (ca:CustomAnalysis {origin: $suggested})\n"
        "WHERE ca.structured_query IS NOT NULL\n"
        "RETURN ca.id AS id, ca.state AS state\n"
        "ORDER BY id",
        suggested=ANALYSIS_SUGGESTED,
    )
    return _digest([[row["id"], row["state"]] for row in rows])


def record_published(digest: str) -> None:
    """Keep ``digest``, the :func:`suggestion_states_digest` of the graph a
    publication of the suggestions just published."""
    set_configuration(PUBLISHED_KEY, digest)


def decisions_unpublished() -> bool:
    """Whether the suggestions' states in the bound graph differ from the
    ones the last publication that succeeded published: a decision waits
    for a publication. A system that never published waits once it has a
    suggestion."""
    published = get_configuration(PUBLISHED_KEY) or _digest([])
    return suggestion_states_digest() != published
