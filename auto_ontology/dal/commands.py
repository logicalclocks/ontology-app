# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What a member's command in the Taxonomy and Processes views reads and
writes (HWORKS-3744): the Terms with their ``IS_A`` and ``PART_OF``, and the
processes with their steps, roles and business rules, as documents state
them (:mod:`auto_ontology.dal.documents`).

What a person states this way is decided as it is written: a node or a
relationship it adds, renames or rewrites is ``certified``, by the person,
so the documents job keeps it when its document is read again. A
relationship a person adds has no ``document_id``; ``decided_by`` is what
makes it a statement (``documents._STATED``). Removing what a document
states rejects it, which keeps it so its document does not state it again;
removing what a person added deletes it.

Every write here runs in the caller's transaction, which stamps who wrote
it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any

from auto_ontology.dal import terms as terms_dal
from auto_ontology.dal.types import new_id, utcnow
from auto_ontology.documents.items import CERTIFIED, REJECTED
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import graph_transaction

TERM = graph_schema.TERM
PROCESS = graph_schema.PROCESS
STEP = graph_schema.PROCESS_STEP
ROLE = graph_schema.ROLE
RULE = graph_schema.BUSINESS_RULE
IS_A = graph_schema.IS_A
PART_OF = graph_schema.PART_OF
NEXT = graph_schema.NEXT
HAS_STEP = graph_schema.HAS_STEP
HIERARCHY = (IS_A, PART_OF)
NODE_LABELS = (TERM, PROCESS, STEP, ROLE, RULE)
LINK_KINDS = (IS_A, PART_OF, NEXT)

_STATE = "coalesce({}.state, 'extracted')"


def _named(name: str, allowed: tuple[str, ...]) -> str:
    """``name``, a label or relationship type a statement here interpolates,
    when it is one of ``allowed``; raises ``ValueError`` for any other."""
    if name not in allowed:
        raise ValueError(f"{name!r} is not one of {', '.join(allowed)}")
    return name


# region Reads


def terms() -> list[dict[str, Any]]:
    """Every Term the Terms list shows: ``id``, ``name``, ``synonyms``,
    ``source`` and ``state``, by name."""
    match, parameters = terms_dal._visible_terms()
    rows = cypher.read(
        f"{match}RETURN t.id AS id, t.name AS name, t.synonyms AS synonyms,\n"
        "  t.source AS source, t.state AS state\nORDER BY name, id",
        **parameters,
    )
    return [{**row, "synonyms": list(row["synonyms"] or [])} for row in rows]


def hierarchy() -> list[dict[str, Any]]:
    """Every stated ``IS_A`` and ``PART_OF``, rejected ones included: ``id``,
    ``kind``, ``source`` and ``target`` (Term ids, the narrower first),
    ``state`` and ``document_id``, null for one a person added."""
    rows: list[dict[str, Any]] = []
    for kind in HIERARCHY:
        rows += cypher.read(
            f"MATCH (a:Term)-[r:{kind}]->(b:Term)\n"
            "WHERE r.document_id IS NOT NULL OR r.decided_by IS NOT NULL\n"
            f"RETURN r.id AS id, '{kind}' AS kind, a.id AS source, b.id AS target,\n"
            f"  {_STATE.format('r')} AS state, r.document_id AS document_id\n"
            "ORDER BY id",
        )
    return rows


def processes() -> list[dict[str, Any]]:
    """Every process: ``id``, ``name``, ``state``, ``document_id`` and its
    ``steps`` by position, each ``id``, ``position``, ``text``, ``state``,
    ``stated`` (a document states it) and the ``roles`` performing it
    (ids); by name."""
    found = cypher.read(
        "MATCH (p:Process)\nWHERE p.state IS NOT NULL\n"
        "RETURN p.id AS id, p.name AS name, p.state AS state,\n"
        "  p.document_id AS document_id\nORDER BY name, id"
    )
    steps: dict[str, list[dict[str, Any]]] = {}
    for row in cypher.read(
        "MATCH (p:Process)-[:HAS_STEP]->(s:Step)\n"
        "RETURN p.id AS process, s.id AS id, s.position AS position,\n"
        "  s.text AS text, s.state AS state,\n"
        "  EXISTS { MATCH (s)-[:CITES]->(:Document) } AS stated\n"
        "ORDER BY process, position, id"
    ):
        steps.setdefault(row.pop("process"), []).append({**row, "roles": []})
    performing: dict[str, list[str]] = {}
    for row in cypher.read(
        "MATCH (r:Role)-[v:PERFORMS]->(s:Step)\n"
        f"WHERE {_STATE.format('v')} <> $rejected\n"
        "RETURN s.id AS step, r.id AS role ORDER BY role",
        rejected=REJECTED,
    ):
        performing.setdefault(row["step"], []).append(row["role"])
    for process in found:
        process["steps"] = steps.get(process["id"], [])
        for step in process["steps"]:
            step["roles"] = performing.get(step["id"], [])
    return found


def roles() -> list[dict[str, Any]]:
    """Every role: ``id``, ``name`` and ``state``, by name."""
    return cypher.read(
        "MATCH (r:Role)\nWHERE r.state IS NOT NULL\n"
        "RETURN r.id AS id, r.name AS name, r.state AS state\nORDER BY name, id"
    )


def rules() -> list[dict[str, Any]]:
    """Every business rule: ``id``, ``text``, ``state``, ``documents`` (the
    documents it is a rule of) and ``stated`` (a document states it), by
    text."""
    rows = cypher.read(
        "MATCH (b:BusinessRule)\nWHERE b.state IS NOT NULL\n"
        "RETURN b.id AS id, b.text AS text, b.state AS state,\n"
        "  b.document_id AS document_id,\n"
        "  [(b)-[:CITES]->(d:Document) | d.id] AS cited\nORDER BY text, id"
    )
    return [
        {
            "id": row["id"],
            "text": row["text"],
            "state": row["state"],
            "documents": sorted(
                set(row["cited"])
                | ({row["document_id"]} if row["document_id"] else set())
            ),
            "stated": bool(row["cited"]),
        }
        for row in rows
    ]


def links_between(
    kind: str, source: tuple[str, str], target: tuple[str, str]
) -> list[dict[str, Any]]:
    """The ``kind`` relationships from the node ``source`` to ``target``
    (each ``(label, id)``) a document or a person states: ``id``, ``state``
    and ``document_id``."""
    start, end = _named(source[0], NODE_LABELS), _named(target[0], NODE_LABELS)
    kind = _named(kind, LINK_KINDS)
    return cypher.read(
        f"MATCH (a:{start} {{id: $source}})\n"
        f"MATCH (a)-[r:{kind}]->(b:{end} {{id: $target}})\n"
        "WHERE r.document_id IS NOT NULL OR r.decided_by IS NOT NULL\n"
        f"RETURN r.id AS id, {_STATE.format('r')} AS state,\n"
        "  r.document_id AS document_id\nORDER BY id",
        source=source[1],
        target=target[1],
    )


def fingerprints(objects: Iterable[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """``{(kind, id): fingerprint}`` of each ``(label or relationship type,
    id)`` the graph holds: a hash of what a command reads of it, so that a
    preview can tell whether it changed since. ``(HAS_STEP, process id)``
    is the process's steps, by id in their order. An object the graph does
    not hold is absent. Raises ``ValueError`` for another kind."""
    wanted: dict[str, list[str]] = {}
    for kind, object_id in objects:
        _named(kind, (*NODE_LABELS, *LINK_KINDS, HAS_STEP))
        wanted.setdefault(kind, []).append(object_id)
    found: dict[tuple[str, str], str] = {}
    for kind, ids in wanted.items():
        rows = sorted(set(ids))
        if kind == HAS_STEP:
            facts = _steps_in_order(rows)
        elif kind in NODE_LABELS:
            facts = {
                row["id"]: row["facts"]
                for row in cypher.read_rows(
                    f"UNWIND $rows AS id\nMATCH (n:{kind} {{id: id}})\n"
                    "RETURN n.id AS id, [n.state, n.name, n.text, n.position,\n"
                    "  n.name_certified, n.description_certified] AS facts",
                    rows,
                )
            }
        else:
            facts = {
                row["id"]: row["facts"]
                for row in cypher.read_rows(
                    f"UNWIND $rows AS id\nMATCH ()-[r:{kind}]->() WHERE r.id = id\n"
                    "RETURN r.id AS id, [r.state] AS facts",
                    rows,
                )
            }
        for object_id, fact in facts.items():
            text = json.dumps(fact, default=str)
            found[(kind, object_id)] = hashlib.sha256(text.encode()).hexdigest()[:16]
    return found


def _steps_in_order(process_ids: list[str]) -> dict[str, list[str]]:
    held = {
        row["id"]
        for row in cypher.read_rows(
            "UNWIND $rows AS id\nMATCH (p:Process {id: id}) RETURN p.id AS id",
            process_ids,
        )
    }
    steps: dict[str, list[str]] = {process: [] for process in held}
    for row in cypher.read_rows(
        "UNWIND $rows AS id\nMATCH (p:Process {id: id})\n"
        "MATCH (p)-[:HAS_STEP]->(s:Step)\n"
        "RETURN p.id AS process, s.id AS step, s.position AS position\n"
        "ORDER BY process, position, step",
        process_ids,
    ):
        steps[row["process"]].append(row["step"])
    return steps


# endregion
# region Writes


def _decision(state: str, by: str | None) -> dict[str, Any]:
    return {"state": state, "decided_by": by, "decided_at": utcnow()}


def decide_nodes(
    label: str, ids: Iterable[str], state: str, *, by: str | None
) -> list[str]:
    """Certify or reject each node of ``label`` among ``ids`` that is a
    statement (it has a review state), as certifying or rejecting its
    statement does; returns the ids decided. A Term is decided with
    :func:`auto_ontology.dal.documents.decide_terms` instead."""
    label = _named(label, NODE_LABELS)
    with graph_transaction():
        rows = cypher.write_rows(
            f"UNWIND $rows AS id\nMATCH (n:{label} {{id: id}})"
            " WHERE n.state IS NOT NULL\n"
            + cypher.changing("n", "SET n += $values")
            + "\nRETURN n.id AS id",
            list(dict.fromkeys(ids)),
            values=_decision(state, by),
        )
    return [row["id"] for row in rows]


def decide_links(
    kind: str, ids: Iterable[str], state: str, *, by: str | None
) -> list[str]:
    """Certify or reject each ``kind`` relationship among ``ids``; returns
    the ids decided."""
    kind = _named(kind, LINK_KINDS)
    with graph_transaction():
        rows = cypher.write_rows(
            f"UNWIND $rows AS id\nMATCH ()-[r:{kind}]->() WHERE r.id = id\n"
            + cypher.changing("r", "SET r += $values")
            + "\nRETURN r.id AS id",
            list(dict.fromkeys(ids)),
            values=_decision(state, by),
        )
    return [row["id"] for row in rows]


def add_link(
    kind: str,
    source: tuple[str, str],
    target: tuple[str, str],
    *,
    by: str | None,
) -> str | None:
    """A ``kind`` relationship a person states from the node ``source`` to
    ``target`` (each ``(label, id)``), certified; returns its id, ``None``
    when an end is not in the graph."""
    start, end = _named(source[0], NODE_LABELS), _named(target[0], NODE_LABELS)
    kind = _named(kind, (*LINK_KINDS, HAS_STEP))
    with graph_transaction():
        rows = cypher.write(
            f"MATCH (a:{start} {{id: $source}})\n"
            f"MATCH (b:{end} {{id: $target}})\n"
            f"CREATE (a)-[r:{kind}]->(b) SET r = $props SET r += $prov\n"
            "RETURN r.id AS id",
            source=source[1],
            target=target[1],
            props={"id": new_id(), **_decision(CERTIFIED, by)},
        )
    return rows[0]["id"] if rows else None


def remove_links(kind: str, ids: Iterable[str], *, by: str | None) -> dict[str, str]:
    """Take out each ``kind`` relationship among ``ids``: one a document
    states is rejected, one a person added is deleted. Returns ``{id:
    "rejected" or "deleted"}``."""
    kind = _named(kind, LINK_KINDS)
    ids = list(dict.fromkeys(ids))
    with graph_transaction():
        stated = {
            row["id"]: row["document"]
            for row in cypher.read_rows(
                f"UNWIND $rows AS id\nMATCH ()-[r:{kind}]->() WHERE r.id = id\n"
                "RETURN r.id AS id, r.document_id IS NOT NULL AS document",
                ids,
            )
        }
        rejected = [link for link, document in stated.items() if document]
        decide_links(kind, rejected, REJECTED, by=by)
        deleted = [link for link, document in stated.items() if not document]
        if deleted:
            cypher.write(
                f"MATCH ()-[r:{kind}]->() WHERE r.id IN $ids DELETE r", ids=deleted
            )
    return {
        **dict.fromkeys(rejected, "rejected"),
        **dict.fromkeys(deleted, "deleted"),
    }


def rewrite(
    label: str, node_id: str, values: dict[str, Any], *, by: str | None
) -> bool:
    """Set ``values`` on the node of ``label`` ``node_id`` as a person's
    statement, which certifies it; ``False`` when it is not in the graph."""
    label = _named(label, NODE_LABELS)
    stored = graph_schema.node(label).stored({**values, **_decision(CERTIFIED, by)})
    with graph_transaction():
        rows = cypher.write(
            f"MATCH (n:{label} {{id: $id}})\n"
            + cypher.changing("n", "SET n += $values")
            + "\nRETURN n.id AS id",
            id=node_id,
            values=stored,
        )
    return bool(rows)


def remove_node(label: str, node_id: str, *, by: str | None) -> str | None:
    """Take out the node of ``label`` ``node_id``: one a document states is
    rejected, one a person added is deleted with its relationships. Returns
    ``"rejected"`` or ``"deleted"``, ``None`` when it is not in the
    graph."""
    label = _named(label, NODE_LABELS)
    with graph_transaction():
        found = cypher.read(
            f"MATCH (n:{label} {{id: $id}})\n"
            "RETURN EXISTS { MATCH (n)-[:CITES]->(:Document) } AS stated",
            id=node_id,
        )
        if not found:
            return None
        if found[0]["stated"]:
            decide_nodes(label, [node_id], REJECTED, by=by)
            return "rejected"
        cypher.write(f"MATCH (n:{label} {{id: $id}}) DETACH DELETE n", id=node_id)
    return "deleted"


def place_steps(process_id: str, order: list[str]) -> None:
    """Number the steps ``order`` names 1, 2, ... in that order: every step
    of the process ``process_id``."""
    with graph_transaction():
        cypher.write_rows(
            "UNWIND $rows AS row\n"
            "MATCH (s:Step {id: row.id, process_id: $process})\n"
            + cypher.changing("s", "SET s.position = row.position"),
            [{"id": step_id, "position": n} for n, step_id in enumerate(order, 1)],
            process=process_id,
        )


def add_step(process: dict[str, Any], text: str, *, by: str | None) -> str:
    """A step a person adds to ``process`` (a row of :func:`processes`),
    certified, with ``text``, after the process's last step; returns its
    id. :func:`place_steps` puts it where it belongs."""
    step_id = new_id()
    last = max((step["position"] or 0 for step in process["steps"]), default=0)
    props = graph_schema.node(STEP).created(
        {
            "id": step_id,
            "process_id": process["id"],
            "position": last + 1,
            "text": text,
            "document_id": process["document_id"],
            **_decision(CERTIFIED, by),
        }
    )
    with graph_transaction():
        cypher.write("CREATE (s:Step) SET s = $props SET s += $prov", props=props)
        add_link(HAS_STEP, (PROCESS, process["id"]), (STEP, step_id), by=by)
    return step_id


def add_rule(document_id: str | None, text: str, *, by: str | None) -> str:
    """A business rule a person states for the document ``document_id``,
    certified; returns its id."""
    rule_id = new_id()
    props = graph_schema.node(RULE).created(
        {
            "id": rule_id,
            "text": text,
            "document_id": document_id,
            **_decision(CERTIFIED, by),
        }
    )
    with graph_transaction():
        cypher.write(
            "CREATE (b:BusinessRule) SET b = $props SET b += $prov", props=props
        )
    return rule_id


# endregion
