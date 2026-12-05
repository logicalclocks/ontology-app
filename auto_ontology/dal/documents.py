# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What the system's documents state, in the graph (HWORKS-3942 plan D5,
D6), and its review.

:func:`write_document` applies one document's extraction
(:class:`~auto_ontology.documents.writes.DocumentWrite`) as what changed
since its last one:

* what the document stated before and no longer states goes when it is
  ``extracted``; a ``certified`` or ``rejected`` statement stays as it is;
* a statement it states again keeps its state: a rejected one is not taken
  again, a certified one is not replaced, an extracted one takes the new
  citation;
* a Term, acronym, role or system several documents state is one node with
  a ``CITES`` from each, and goes when the last document that states it
  does, unless a person decided or edited it. A Term's description is one
  that a document citing it gives: the last written, and another's, or
  none, once no document gives that one any more (:func:`_describe`);
* a document's citation of a Term holds the definition it gives, empty
  when it only relates the Term; a Term none of its documents defines goes
  at the end of the run, with the relations to it, unless a document of
  the run a failed model call left unwritten defines it
  (:func:`drop_undefined`);
* an ``IS_A`` or ``PART_OF`` that would close a cycle is not written, nor
  certified again once rejected (:func:`closing`);
* what a document adds to a Term of the semantic layer, a table or a column
  is a ``CITES`` of its own, with a state, one per term of the document
  for a Term; the node's description is the first addition's while it has
  one and its own is not certified or a person's, and comes back when none
  is left. A Term's first addition is one a person certified, then one by
  name, then by synonym, then by meaning
  (:data:`~auto_ontology.documents.items.MATCHED_BY`), by id within each:
  a document that names the Term defines it more surely than one whose
  word is only near it in meaning, and a person's choice more surely than
  either. A table's or column's
  own description gives way when it is blank, its name, compile's, a
  document's, or, for a table, its Term's uncertified description, which
  compile writes back to the feature group (HWORKS-3744 D44).

:func:`remove_documents` takes a document out: its extracted statements go,
the ones a person decided stay, marked ``source_lost``. The review is
:func:`list_items`, :func:`certify` and :func:`reject`.

Provenance: what the job writes is the document's (``src`` ``document``,
``src_ref`` its path); a decision is the person's.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from auto_ontology.dal.types import utcnow
from auto_ontology.documents import writes as w
from auto_ontology.documents.items import (
    CERTIFIED,
    EXTRACTED,
    MATCHED_BY,
    REJECTED,
    STATES,
    CatalogColumn,
    CatalogTable,
    DataSource,
    Snapshot,
    SystemTerm,
    name_key,
)
from auto_ontology.documents.model import key
from auto_ontology.documents.taxonomy import kept
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import after_commit, graph_transaction
from auto_ontology.store.provenance import Source

#: What a person reviews: the labels of stated nodes, the types of stated
#: relationships, and ``addition``, what a document added to a node.
NODE_KINDS = (*w.SHARED, *w.OWN)
LINK_KINDS = (
    w.PERFORMS,
    w.USES,
    w.ABOUT,
    w.SAME_AS,
    graph_schema.IS_A,
    graph_schema.PART_OF,
    graph_schema.RELATED_TO,
)
ADDITION = "addition"
KINDS = (*NODE_KINDS, *LINK_KINDS, ADDITION)

_SEMANTIC = graph_schema.SEMANTIC_SOURCE
_DOCUMENT = graph_schema.node(graph_schema.DOCUMENT)
#: A label's text on a review row.
_TEXT = {w.STEP: "text", w.BUSINESS_RULE: "text"}
#: Its state as stored, ``extracted`` when a document wrote it without one.
_STATE = "coalesce({}.state, 'extracted')"
#: A relationship ``r`` a document states, or a person stated through a
#: command (:mod:`auto_ontology.dal.commands`), which no document holds.
_STATED = "(r.document_id IS NOT NULL OR r.decided_by IS NOT NULL)"
#: The kinds that may not close a cycle.
_HIERARCHY = (graph_schema.IS_A, graph_schema.PART_OF)


@dataclass
class WriteCounts:
    """What a write did: ``written`` by label or type, the statements left
    as a person decided them, those gone, the ``IS_A`` and ``PART_OF`` not
    written for a cycle, and ``skipped`` by reason."""

    written: Counter[str] = field(default_factory=Counter)
    certified: int = 0
    rejected: int = 0
    removed: int = 0
    cycles: int = 0
    skipped: Counter[str] = field(default_factory=Counter)

    def add(self, other: WriteCounts) -> None:
        self.written += other.written
        self.certified += other.certified
        self.rejected += other.rejected
        self.removed += other.removed
        self.cycles += other.cycles
        self.skipped += other.skipped


#: The citation ``c`` of the Term ``t`` by a document that made it gives
#: its definition: ``text`` holds it, empty when the document only names the
#: Term. A citation written before it held one stands for the description
#: the Term has.
_DEFINES = "coalesce(c.text, t.description, '') <> ''"


def _cites_id(node_id: str, document_id: str) -> str:
    return key("cites", node_id, document_id)


# region What extraction reads


def snapshot(extracting: Iterable[str] = ()) -> Snapshot:
    """The system's tables with their columns, its Terms of the semantic
    layer, its data sources, and the Terms documents made that nobody
    rejected: what a document is matched against. Of those, a Term that no
    document outside ``extracting`` (ids) defines, and no person certified
    or edited, is not ``stated``: the documents of ``extracting`` state it
    again by the run's rules or not at all, and one that is only named, as
    the end of a relation, is no Term to relate to. It is in
    ``pending_stated`` with the documents of ``extracting`` that define
    it, for a run that writes only some of them. Likewise a Term of the
    semantic layer has no synonym that only those documents added and no
    person certified: a term matched to it by meaning in an older
    extraction would match it by that synonym ever after.

    A table's aliases are the names of the source tables its schema's
    record lists whose feature group name it has."""
    from auto_ontology.hopsworks.mount import valid_name

    extracting = list(extracting)
    schemas = cypher.read(
        "MATCH (s:Schema)\nRETURN s.id AS id, s.name AS name, s.source AS source"
    )
    decode = graph_schema.node(graph_schema.SCHEMA).property("source").decode
    sources: list[DataSource] = []
    listed: dict[str, list[str]] = {}
    for row in schemas:
        record = decode(row["source"]) if row["source"] else None
        if not isinstance(record, dict):
            continue
        sources.append(
            DataSource(row["id"], str(record.get("data_source") or row["name"]))
        )
        listed[row["id"]] = [
            str(item.get("name") if isinstance(item, dict) else item)
            for item in record.get("tables") or ()
        ]
    columns: dict[str, list[CatalogColumn]] = {}
    for row in cypher.read(
        "MATCH (x:Table)\nMATCH (x)-[:CONTAINS]->(c:Column)\n"
        "RETURN x.id AS table_id, c.id AS id, c.name AS name,\n"
        "  c.source_column AS source_column\nORDER BY table_id, name, id"
    ):
        columns.setdefault(row["table_id"], []).append(
            CatalogColumn(row["id"], row["name"], row["source_column"])
        )
    tables = []
    for row in cypher.read(
        "MATCH (s:Schema)\nMATCH (s)-[:CONTAINS]->(x:Table)\n"
        "RETURN s.id AS schema_id, s.name AS schema, x.id AS id, x.name AS name\n"
        "ORDER BY name, id"
    ):
        aliases = tuple(
            name.rsplit(".", 1)[-1]
            for name in listed.get(row["schema_id"], ())
            if row["name"]
            in {
                valid_name(name.rsplit(".", 1)[-1]),
                valid_name(f"{row['schema']}_{name.rsplit('.', 1)[-1]}"),
            }
        )
        tables.append(
            CatalogTable(
                row["id"],
                row["name"],
                tuple(columns.get(row["id"], ())),
                tuple(a for a in aliases if a.casefold() != row["name"].casefold()),
            )
        )
    terms = [
        SystemTerm(
            row["id"],
            row["name"],
            row["description"],
            tuple(
                synonym
                for synonym in row["synonyms"] or ()
                if synonym not in (row["added"] or ())
                or any(synonym in (kept or ()) for kept in row["kept"])
            ),
            bool(row["certified"]),
            _SEMANTIC,
        )
        for row in cypher.read(
            "MATCH (t:Term {source: $semantic})\n"
            "WHERE EXISTS { MATCH (:Table)-[:REPRESENTS]->(t) }\n"
            "RETURN t.id AS id, t.name AS name, t.description AS description,\n"
            "  t.synonyms AS synonyms, t.document_synonyms AS added,\n"
            "  [(t)-[c:CITES]->(d:Document) WHERE c.state = $certified\n"
            "    OR (c.state = $extracted AND NOT d.id IN $extracting)\n"
            "    | c.synonyms] AS kept,\n"
            "  coalesce(t.description_certified, false) AS certified\n"
            "ORDER BY id",
            semantic=_SEMANTIC,
            certified=CERTIFIED,
            extracted=EXTRACTED,
            extracting=extracting,
        )
    ]
    stated = [
        SystemTerm(
            row["id"],
            row["name"],
            row["description"],
            tuple(row["synonyms"] or ()),
            source=graph_schema.DOCUMENT_SOURCE,
        )
        for row in cypher.read(
            "MATCH (t:Term {source: $document})\n"
            f"WHERE {_STATE.format('t')} <> $rejected\n"
            f"  AND ({_STATE.format('t')} = $certified\n"
            "    OR coalesce(t.name_certified, false)\n"
            "    OR coalesce(t.description_certified, false)\n"
            "    OR t.modified_by IS NOT NULL\n"
            "    OR EXISTS { MATCH (t)-[c:CITES]->(d:Document)\n"
            f"      WHERE NOT d.id IN $extracting AND {_DEFINES} }})\n"
            "RETURN t.id AS id, t.name AS name, t.description AS description,\n"
            "  t.synonyms AS synonyms\nORDER BY id",
            document=graph_schema.DOCUMENT_SOURCE,
            certified=CERTIFIED,
            extracting=extracting,
            rejected=REJECTED,
        )
    ]
    pending = [
        (
            SystemTerm(
                row["id"],
                row["name"],
                row["description"],
                tuple(row["synonyms"] or ()),
                source=graph_schema.DOCUMENT_SOURCE,
            ),
            tuple(sorted(row["definers"])),
        )
        for row in cypher.read(
            "MATCH (t:Term {source: $document})\n"
            f"WHERE {_STATE.format('t')} = $extracted\n"
            "  AND NOT coalesce(t.name_certified, false)\n"
            "  AND NOT coalesce(t.description_certified, false)\n"
            "  AND t.modified_by IS NULL\n"
            "  AND NOT EXISTS { MATCH (t)-[c:CITES]->(d:Document)\n"
            f"    WHERE NOT d.id IN $extracting AND {_DEFINES} }}\n"
            "RETURN t.id AS id, t.name AS name, t.description AS description,\n"
            "  t.synonyms AS synonyms,\n"
            "  [(t)-[c:CITES]->(d:Document)\n"
            f"    WHERE d.id IN $extracting AND {_DEFINES} | d.id] AS definers\n"
            "ORDER BY id",
            document=graph_schema.DOCUMENT_SOURCE,
            extracted=EXTRACTED,
            extracting=extracting,
        )
        if row["definers"]
    ]
    return Snapshot(
        tuple(tables), tuple(terms), tuple(sources), tuple(stated), tuple(pending)
    )


def extracted() -> dict[str, tuple[str | None, int | None, tuple[str, ...]]]:
    """Each document node's ``(extracted_hash, extraction_version, kinds)``,
    by document id: the key of the passages its statements were taken from,
    how, and as what kinds of document."""
    return {
        row["id"]: (row["hash"], row["version"], tuple(row["kinds"] or ()))
        for row in cypher.read(
            "MATCH (d:Document)\n"
            "RETURN d.id AS id, d.extracted_hash AS hash,\n"
            "  d.extraction_version AS version, d.kinds AS kinds"
        )
    }


# endregion
# region Writing a document


def write_document(
    write: w.DocumentWrite, extraction_version: int, *, held: bool = False
) -> WriteCounts:
    """Apply ``write``, one document's extraction, as what changed since
    the document's last one, and record its extraction key and
    ``extraction_version`` as extracted; a ``held`` one records neither,
    so that the next run extracts it again. One transaction."""
    document = write.document
    counts = WriteCounts()
    with graph_transaction(), provenance.source(Source.DOCUMENT, document.path):
        cited = _cited_shared(document.id)
        cypher.merge_node(
            _DOCUMENT,
            _document_values(document, None if held else extraction_version),
            on_match=_document_values(document, None if held else extraction_version),
        )
        ids = _actual_ids(write)
        _remove_stale(document.id, write, ids, counts)
        blocked = _nodes(document.id, write, ids, counts)
        _links(document.id, write, ids, blocked, counts)
        touched = _additions(document.id, write.additions, counts)
        _settle(touched)
        for node in write.nodes:
            cited.setdefault(node.label, set()).add(_id(ids, node.label, node.id))
        _describe(cited.get(w.TERM, ()))
        _refresh(cited)
    return counts


def _cited_shared(document_id: str) -> dict[str, set[str]]:
    """The ids of the shared nodes of kinds the vectors render that cite
    the document, by label."""
    found: dict[str, set[str]] = {}
    for row in cypher.read(
        "MATCH (n)-[c:CITES]->(:Document {id: $document})\n"
        "WHERE c.state IS NULL\nRETURN labels(n)[0] AS label, n.id AS id",
        document=document_id,
    ):
        found.setdefault(row["label"], set()).add(row["id"])
    return found


def _refresh(nodes: Mapping[str, Iterable[str]]) -> None:
    """Refresh the vectors of the Terms in ``nodes``, written, changed or
    gone, once the write is accepted, so a Term of a document is found by
    meaning."""
    from auto_ontology.vectors import bound as bound_vectors
    from auto_ontology.vectors import render

    kinds = {
        kind: sorted(nodes.get(kind, ()))
        for kind in render.KINDS
        if kind in w.SHARED and nodes.get(kind)
    }
    if kinds:
        after_commit(lambda: bound_vectors.refresh(kinds, dependents=True))


def _describe(term_ids: Iterable[str]) -> None:
    """Leave each of the Terms ``term_ids`` that a document made only a
    description that a document citing it gives: the one it has when one of
    them still gives it, else another's, the first by citation id, else
    none. A Term a person certified or edited keeps its own, and so does
    one cited as before citations held the definition."""
    rows = cypher.read_rows(
        "UNWIND $rows AS id\n"
        "MATCH (t:Term {id: id, source: $document})\n"
        "WHERE t.state = $extracted AND t.modified_by IS NULL\n"
        "  AND NOT coalesce(t.description_certified, false)\n"
        "RETURN t.id AS id, t.description AS description,\n"
        "  [(t)-[c:CITES]->(:Document) | [c.id, c.text]] AS given",
        sorted(set(term_ids)),
        document=graph_schema.DOCUMENT_SOURCE,
        extracted=EXTRACTED,
    )
    for row in rows:
        texts = [text for _, text in sorted(row["given"], key=lambda c: str(c[0]))]
        other = next((text for text in texts if text), None)
        if None in texts or row["description"] in (*texts, other):
            continue
        cypher.write(
            "MATCH (t:Term {id: $id})\n"
            + cypher.changing("t", "SET t.description = $text"),
            id=row["id"],
            text=other,
        )


def _document_values(document: w.DocumentInfo, version: int | None) -> dict[str, Any]:
    return {
        "id": document.id,
        "path": document.path,
        "name": document.name,
        "kinds": list(document.kinds),
        "content_hash": document.content_hash,
        "status": "read",
        "extracted_hash": (
            None
            if version is None
            else document.extraction_key or document.content_hash
        ),
        "extraction_version": version,
        "extracted_at": None if version is None else utcnow(),
    }


def _actual_ids(write: w.DocumentWrite) -> dict[tuple[str, str], str]:
    """The id each planned Term and acronym node has in the graph: an
    acronym is one per name, a Term of a document one per name, whatever id
    an earlier write gave them."""
    out: dict[tuple[str, str], str] = {}
    terms = [n for n in write.nodes if n.label == w.TERM]
    for row in cypher.read_rows(
        "UNWIND $rows AS row\n"
        "MATCH (t:Term {name: row.name, source: $document})\n"
        "RETURN row.id AS planned, t.id AS id",
        [{"id": n.id, "name": n.values["name"]} for n in terms],
        document=graph_schema.DOCUMENT_SOURCE,
    ):
        out[(w.TERM, row["planned"])] = row["id"]
    acronyms = [n for n in write.nodes if n.label == w.ACRONYM]
    for row in cypher.read_rows(
        "UNWIND $rows AS row\n"
        "MATCH (a:Acronym {name: row.name})\n"
        "RETURN row.id AS planned, a.id AS id",
        [{"id": n.id, "name": n.values["name"]} for n in acronyms],
    ):
        out[(w.ACRONYM, row["planned"])] = row["id"]
    return out


def _id(ids: Mapping[tuple[str, str], str], label: str, planned: str) -> str:
    return ids.get((label, planned), planned)


def _remove_stale(
    document_id: str,
    write: w.DocumentWrite,
    ids: Mapping[tuple[str, str], str],
    counts: WriteCounts,
) -> None:
    """Take out the extracted statements of the document's last extraction
    that this one does not make again."""
    nodes = {(n.label, _id(ids, n.label, n.id)) for n in write.nodes}
    for label in w.OWN:
        stale = [
            row["id"]
            for row in cypher.read(
                f"MATCH (n:{label} {{document_id: $document}})\n"
                f"WHERE {_STATE.format('n')} = $extracted\n"
                "RETURN n.id AS id",
                document=document_id,
                extracted=EXTRACTED,
            )
            if (label, row["id"]) not in nodes
        ]
        counts.removed += _detach(label, stale)
    links = {link.id for link in write.links}
    for kind in (*LINK_KINDS, *w.STRUCTURE):
        rows = cypher.read(
            f"MATCH ()-[r:{kind}]->()\n"
            f"WHERE r.document_id = $document AND {_STATE.format('r')} = $extracted\n"
            "RETURN r.id AS id",
            document=document_id,
            extracted=EXTRACTED,
        )
        stale = [row["id"] for row in rows if row["id"] not in links]
        if stale:
            cypher.write(
                f"MATCH ()-[r:{kind}]->() WHERE r.id IN $ids DELETE r", ids=stale
            )
            counts.removed += len(stale) * (kind not in w.STRUCTURE)
    additions = {a.id for a in write.additions}
    cited = cypher.read(
        "MATCH (d:Document {id: $document})\n"
        "MATCH (n)-[c:CITES]->(d)\n"
        "RETURN labels(n)[0] AS label, n.id AS node, n.state AS node_state,\n"
        "  c.id AS id, c.state AS state",
        document=document_id,
    )
    gone_additions, gone_cites = [], []
    for row in cited:
        if row["state"] is not None:
            if row["state"] == EXTRACTED and row["id"] not in additions:
                gone_additions.append(row)
        elif row["label"] in w.SHARED and (row["label"], row["node"]) not in nodes:
            if row["node_state"] in (None, EXTRACTED):
                gone_cites.append(row["id"])
    if gone_additions:
        cypher.write(
            "MATCH (d:Document {id: $document})\n"
            "MATCH ()-[c:CITES]->(d) WHERE c.id IN $ids DELETE c",
            document=document_id,
            ids=[row["id"] for row in gone_additions],
        )
        counts.removed += len(gone_additions)
        _settle({(row["label"], row["node"]) for row in gone_additions})
    if gone_cites:
        cypher.write(
            "MATCH (d:Document {id: $document})\n"
            "MATCH ()-[c:CITES]->(d) WHERE c.id IN $ids DELETE c",
            document=document_id,
            ids=gone_cites,
        )
    counts.removed += _orphans()


def _detach(label: str, ids: Sequence[str]) -> int:
    if not ids:
        return 0
    rows = cypher.write(
        f"UNWIND $ids AS id MATCH (n:{label} {{id: id}}) DETACH DELETE n "
        "RETURN count(*) AS n",
        ids=list(ids),
    )
    return int(rows[0]["n"]) if rows else 0


def _orphans() -> int:
    """Delete the shared nodes a document made that no document cites any
    more and nobody decided or edited; returns how many. A node a person
    edited is kept, marked ``source_lost``."""
    removed = 0
    for label in w.SHARED:
        rows = cypher.read(
            f"MATCH (n:{label})\nWHERE n.state = $extracted\n"
            "  AND NOT EXISTS { MATCH (n)-[:CITES]->() }\n"
            "RETURN n.id AS id, n.modified_by IS NOT NULL AS edited",
            extracted=EXTRACTED,
        )
        removed += _detach(label, [row["id"] for row in rows if not row["edited"]])
        _lose(label, [row["id"] for row in rows if row["edited"]])
    return removed


def drop_undefined(keep: Iterable[str] = ()) -> int:
    """Delete the Terms documents made that none of the documents citing
    them defines and no person decided or edited, with the relations that
    end at them; returns how many. For the end of a run, once each of its
    documents is written: a document may relate a Term that another one of
    the run defines, and one that no longer defines a Term leaves it to
    the documents that only relate it. A Term cited as before citations
    said whether they define is left alone, and so are the Terms of
    ``keep`` (ids): those a document of the run defines that a failed model
    call left unwritten, so that what relates to them waits for its
    definition."""
    with graph_transaction():
        rows = cypher.read(
            "MATCH (t:Term {source: $document})\n"
            "WHERE t.state = $extracted AND t.modified_by IS NULL\n"
            "  AND NOT t.id IN $keep\n"
            "  AND NOT coalesce(t.name_certified, false)\n"
            "  AND NOT coalesce(t.description_certified, false)\n"
            "  AND EXISTS { MATCH (t)-[:CITES]->(:Document) }\n"
            "  AND NOT EXISTS { MATCH (t)-[c:CITES]->(:Document)\n"
            "    WHERE c.text IS NULL OR c.text <> '' }\n"
            "RETURN t.id AS id",
            document=graph_schema.DOCUMENT_SOURCE,
            extracted=EXTRACTED,
            keep=sorted(set(keep)),
        )
        ids = [row["id"] for row in rows]
        removed = _detach(w.TERM, ids)
        _refresh({w.TERM: ids})
    return removed


def _nodes(
    document_id: str,
    write: w.DocumentWrite,
    ids: dict[tuple[str, str], str],
    counts: WriteCounts,
) -> set[tuple[str, str]]:
    """Write the nodes and their citations; returns the ``(label, id)`` of
    the ones a person rejected, which nothing is linked to."""
    blocked: set[tuple[str, str]] = set()
    for node in write.nodes:
        node_id = _id(ids, node.label, node.id)
        found = cypher.read(
            f"MATCH (n:{node.label} {{id: $id}})\n"
            "RETURN n.state AS state, n.modified_by IS NOT NULL\n"
            "  OR coalesce(n.description_certified, false) AS described",
            id=node_id,
        )
        state = found[0]["state"] if found else None
        if found and node.label == w.ACRONYM and state is None:
            counts.skipped["acronym a person wrote"] += 1
            continue
        if state == REJECTED:
            counts.rejected += 1
            blocked.add((node.label, node_id))
            continue
        if state == CERTIFIED:
            counts.certified += 1
        else:
            merged = node
            if found and found[0]["described"]:
                # A person wrote or certified the description it has.
                merged = replace(node, values={**node.values, "description": None})
            _merge_node(merged, node_id, created=not found)
            counts.written[node.label] += 1
        if state != CERTIFIED or node.label in w.SHARED:
            _cite(node, node_id, document_id)
    return blocked


def _stored(label: str, values: Mapping[str, Any]) -> dict[str, Any]:
    # Only when given: a document naming a Term without synonyms must not
    # blank the languages another document gave the shared node.
    if label == w.TERM and "synonym_languages" in values:
        values = {
            **values,
            "synonym_languages": json.dumps(values["synonym_languages"] or {}),
        }
    model = graph_schema.node(label)
    return {name: value for name, value in model.stored(values).items()}


def _merge_node(node: w.Node, node_id: str, *, created: bool) -> None:
    values = _stored(node.label, node.values)
    if created:
        extra = {"state": EXTRACTED}
        if node.label == w.TERM:
            extra["source"] = graph_schema.DOCUMENT_SOURCE
        props = graph_schema.node(node.label).created(
            {**node.values, **extra, "id": node_id}
        )
        props.update({k: v for k, v in values.items() if v is not None})
        cypher.write(
            f"CREATE (n:{node.label}) SET n = $props SET n += $prov", props=props
        )
        return
    cypher.write(
        f"MATCH (n:{node.label} {{id: $id}})\n"
        + cypher.changing("n", "SET n += $values"),
        id=node_id,
        values={k: v for k, v in values.items() if v is not None},
    )


def _cite(node: w.Node, node_id: str, document_id: str) -> None:
    props = {"passage_id": node.citation.passage_id, "quote": node.citation.quote}
    if node.label == w.TERM:
        props["text"] = node.values.get("description") or ""
    cypher.write(
        f"MATCH (n:{node.label} {{id: $id}})\n"
        "MATCH (d:Document {id: $document})\n"
        "MERGE (n)-[c:CITES {id: $cites}]->(d)\n"
        "ON CREATE SET c += $props, c += $prov\n"
        "WITH c\n" + cypher.changing("c", "SET c += $props"),
        id=node_id,
        document=document_id,
        cites=_cites_id(node_id, document_id),
        props=props,
    )


def _links(
    document_id: str,
    write: w.DocumentWrite,
    ids: Mapping[tuple[str, str], str],
    blocked: set[tuple[str, str]],
    counts: WriteCounts,
) -> None:
    states = {
        row["id"]: row["state"]
        for kind in {link.kind for link in write.links}
        for row in cypher.read(
            f"MATCH ()-[r:{kind}]->() WHERE r.document_id = $document\n"
            "RETURN r.id AS id, r.state AS state",
            document=document_id,
        )
    }
    pending: list[tuple[w.Link, tuple[str, str], tuple[str, str]]] = []
    for link in write.links:
        source = (link.source[0], _id(ids, *link.source))
        target = (link.target[0], _id(ids, *link.target))
        state = states.get(link.id)
        if state == REJECTED:
            counts.rejected += 1
        elif state == CERTIFIED:
            counts.certified += 1
        elif source in blocked or target in blocked:
            counts.skipped["an end was rejected"] += 1
        else:
            pending.append((link, source, target))
    for kind in _HIERARCHY:
        mine = [entry for entry in pending if entry[0].kind == kind]
        if not mine:
            continue
        existing = _held(kind, [link.id for link, _, _ in mine])
        allowed = kept(existing, [(s[1], t[1]) for _, s, t in mine])
        refused = {
            link.id for (link, _, _), ok in zip(mine, allowed, strict=True) if not ok
        }
        counts.cycles += len(refused)
        pending = [entry for entry in pending if entry[0].id not in refused]
    for link, source, target in pending:
        props: dict[str, Any] = {
            "id": link.id,
            "document_id": document_id,
            **{k: v for k, v in link.values.items() if v is not None},
        }
        if link.kind not in w.STRUCTURE:
            props["state"] = EXTRACTED
        if link.citation is not None:
            props["passage_id"] = link.citation.passage_id
            props["quote"] = link.citation.quote
        if link.id in states:
            cypher.write(
                f"MATCH ()-[r:{link.kind}]->() WHERE r.id = $id\n"
                + cypher.changing("r", "SET r += $props"),
                id=link.id,
                props=props,
            )
            continue
        rows = cypher.write(
            f"MATCH (a:{source[0]} {{id: $source}})\n"
            f"MATCH (b:{target[0]} {{id: $target}})\n"
            f"CREATE (a)-[r:{link.kind}]->(b) SET r = $props SET r += $prov\n"
            "RETURN r.id AS id",
            source=source[1],
            target=target[1],
            props=props,
        )
        if rows:
            counts.written[link.kind] += 1
        else:
            counts.skipped["an end is not in the graph"] += 1


def _held(kind: str, leaving: Sequence[str] = ()) -> list[tuple[str, str]]:
    """The Term ids, narrower first, of every ``kind`` the graph holds that
    is not rejected, but those of ids ``leaving``."""
    return [
        (row["a"], row["b"])
        for row in cypher.read(
            f"MATCH (a:Term)-[r:{kind}]->(b:Term)\n"
            f"WHERE {_STATE.format('r')} <> $rejected AND NOT r.id IN $leaving\n"
            "RETURN a.id AS a, b.id AS b",
            rejected=REJECTED,
            leaving=list(leaving),
        )
    ]


def closing(kind: str, ids: Iterable[str]) -> set[str]:
    """The rejected ``kind`` statements among ``ids`` that certifying would
    make stated again and that would close a cycle with what the graph
    holds, taken in the order of ``ids``; empty for a kind other than
    ``IS_A`` and ``PART_OF``."""
    if kind not in _HIERARCHY:
        return set()
    ids = list(dict.fromkeys(ids))
    found = {
        row["id"]: row
        for row in cypher.read(
            f"MATCH (a:Term)-[r:{kind}]->(b:Term)\n"
            "WHERE r.id IN $ids AND r.state = $rejected\n"
            "RETURN r.id AS id, a.id AS a, b.id AS b",
            ids=ids,
            rejected=REJECTED,
        )
    }
    again = [found[link] for link in ids if link in found]
    allowed = kept(_held(kind), [(row["a"], row["b"]) for row in again])
    return {row["id"] for row, ok in zip(again, allowed, strict=True) if not ok}


def _additions(
    document_id: str, additions: Sequence[w.Addition], counts: WriteCounts
) -> set[tuple[str, str]]:
    """Write what the document adds to nodes it did not make; returns the
    ``(label, id)`` of the nodes to settle."""
    touched: set[tuple[str, str]] = set()
    for addition in additions:
        # A person's decision on what the document added before its
        # additions were one per term stands for the addition it quotes.
        found = cypher.read(
            f"MATCH (n:{addition.label} {{id: $node}})\n"
            "OPTIONAL MATCH (n)-[c:CITES {id: $id}]->(:Document)\n"
            "RETURN c.state AS state, c IS NOT NULL AS cited,\n"
            "  [(n)-[o:CITES]->(:Document {id: $document})\n"
            "    WHERE o.id <> $id AND o.state IN $decided AND o.quote = $quote\n"
            "    | o.state] AS decided",
            node=addition.node_id,
            id=addition.id,
            document=document_id,
            decided=[CERTIFIED, REJECTED],
            quote=addition.citation.quote,
        )
        if not found:
            counts.skipped[f"{addition.label.lower()} not in the graph"] += 1
            continue
        state = found[0]["state"] if found[0]["cited"] else None
        if state is None and found[0]["decided"]:
            state = found[0]["decided"][0]
        if state == REJECTED:
            counts.rejected += 1
            continue
        if state == CERTIFIED:
            counts.certified += 1
            continue
        props = {
            "state": EXTRACTED,
            "passage_id": addition.citation.passage_id,
            "quote": addition.citation.quote,
            "text": addition.text,
            "synonyms": [s.text for s in addition.synonyms],
            "languages": json.dumps(
                {s.text: s.language for s in addition.synonyms if s.language}
            ),
            "codes": list(addition.codes),
            "matched_by": addition.matched_by,
        }
        # With its nulls: an addition written again without a definition
        # loses the one an older extraction gave it.
        cypher.write(
            f"MATCH (n:{addition.label} {{id: $node}})\n"
            "MATCH (d:Document {id: $document})\n"
            "MERGE (n)-[c:CITES {id: $id}]->(d)\n"
            "ON CREATE SET c += $props, c += $prov\n"
            "WITH c\n" + cypher.changing("c", "SET c += $props"),
            node=addition.node_id,
            document=document_id,
            id=addition.id,
            props=props,
        )
        counts.written[f"{ADDITION}:{addition.label}"] += 1
        touched.add((addition.label, addition.node_id))
    return touched


# endregion
# region Settling what additions give a node


def _settle(nodes: Iterable[tuple[str, str]]) -> None:
    """Give each node the description and synonyms its additions say, as
    the module's rules decide, and refresh the vectors of those that
    changed once the write is accepted."""
    changed: dict[str, list[str]] = {}
    for label, node_id in sorted(set(nodes)):
        if _settle_one(label, node_id):
            changed.setdefault(label, []).append(node_id)
    if changed:
        from auto_ontology.vectors import bound as bound_vectors
        from auto_ontology.vectors import render

        kinds = {
            render.TERM: changed.get(w.TERM, []),
            render.TABLE: changed.get(w.TABLE, []),
            render.COLUMN: changed.get(w.COLUMN, []),
        }
        after_commit(lambda: bound_vectors.refresh(kinds, dependents=True))


def _settle_one(label: str, node_id: str) -> bool:
    rows = cypher.read(
        f"MATCH (n:{label} {{id: $id}})\n"
        "RETURN properties(n) AS n,\n"
        "  [(n)-[c:CITES]->(:Document) WHERE c.state IN $active |\n"
        "    [c.id, c.text, c.synonyms, c.languages, c.codes, c.matched_by,\n"
        "     c.state]] AS additions,\n"
        "  [(x:Table)-[:REPRESENTS]->(n) | 0] AS represented,\n"
        "  [(n)-[:REPRESENTS]->(t:Term) WHERE NOT coalesce(t.description_certified,"
        " false) | t.description] AS generated",
        id=node_id,
        active=[EXTRACTED, CERTIFIED],
    )
    if not rows:
        return False
    node = rows[0]["n"]
    additions = sorted(rows[0]["additions"], key=_preferred)
    values: dict[str, Any] = {}
    texts = [addition[1] for addition in additions if addition[1]]
    origin = node.get("description_origin")
    if texts and (
        origin == "document" or _gives_way(label, node, rows[0]["generated"])
    ):
        if origin != "document":
            values["replaced_description"] = node.get("description")
        values["description"] = texts[0]
        values["description_origin"] = "document"
    elif not texts and origin == "document":
        restored = node.get("replaced_description")
        values["description"] = restored
        values["description_origin"] = "generated" if restored else None
        values["replaced_description"] = None
    if label == w.TERM:
        values.update(_synonyms(node, additions))
        codes = sorted({code for addition in additions for code in addition[4] or ()})
        values["codes"] = codes or None
    values = {
        k: v
        for k, v in graph_schema.node(label).stored(values).items()
        if node.get(k) != v or (v is None and k in node)
    }
    if not values:
        return False
    cypher.write(
        f"MATCH (n:{label} {{id: $id}})\n" + cypher.changing("n", "SET n += $values"),
        id=node_id,
        values=values,
    )
    return True


def _preferred(addition: Sequence[Any]) -> tuple[bool, int, str]:
    """An addition's place in the order a node's description takes them
    in: a certified one first, then by how its term was matched, then by
    id."""
    _id, _, _, _, _, how, state = addition
    rank = MATCHED_BY.index(how) if how in MATCHED_BY else len(MATCHED_BY)
    return state != CERTIFIED, rank, str(_id)


def _gives_way(label: str, node: Mapping[str, Any], generated: Sequence[str]) -> bool:
    """Whether the node's own description is one a document's replaces."""
    if node.get("description_certified"):
        return False
    if label == w.TERM:
        return not node.get("modified_by")
    current = (node.get("description") or "").strip(" ")
    return (
        current == ""
        or current.casefold() == str(node.get("name") or "").casefold()
        or node.get("description_origin") in ("generated", "document")
        or (label == w.TABLE and current in {(g or "").strip(" ") for g in generated})
    )


def _synonyms(
    node: Mapping[str, Any], additions: Sequence[list[Any]]
) -> dict[str, Any]:
    """A Term's synonyms: its own, compile's, and every addition's, each
    once; the ones documents gave, and the languages of the translations."""
    before = list(node.get("synonyms") or [])
    old = set(node.get("document_synonyms") or [])
    own = [s for s in before if s not in old]
    added: list[str] = []
    languages: dict[str, str] = {}
    seen = {name_key(s) for s in own} | {name_key(str(node.get("name") or ""))}
    for _, _, synonyms, stored, *_ in additions:
        for synonym in synonyms or []:
            if name_key(synonym) not in seen:
                seen.add(name_key(synonym))
                added.append(synonym)
        languages.update(json.loads(stored or "{}"))
    known = set(added)
    return {
        "synonyms": own + added,
        "document_synonyms": added or None,
        "synonym_languages": json.dumps(
            {s: lang for s, lang in sorted(languages.items()) if s in known}
        )
        if known
        else None,
    }


# endregion
# region Removing a document


def remove_documents(document_ids: Iterable[str]) -> WriteCounts:
    """Take the documents out of the graph: their extracted statements go,
    the ones a person decided stay, marked ``source_lost``, and so do the
    shared nodes a person decided that no document cites any more."""
    counts = WriteCounts()
    for document_id in sorted(set(document_ids)):
        with graph_transaction():
            found = cypher.read(
                "MATCH (d:Document {id: $id}) RETURN d.path AS path", id=document_id
            )
            if not found:
                continue
            with provenance.source(Source.DOCUMENT, found[0]["path"]):
                cited = _cited_shared(document_id)
                _remove_one(document_id, counts)
                _describe(cited.get(w.TERM, ()))
                _refresh(cited)
    return counts


def _remove_one(document_id: str, counts: WriteCounts) -> None:
    for label in w.OWN:
        rows = cypher.read(
            f"MATCH (n:{label} {{document_id: $document}})\n"
            f"RETURN n.id AS id, {_STATE.format('n')} AS state",
            document=document_id,
        )
        counts.removed += _detach(
            label, [row["id"] for row in rows if row["state"] == EXTRACTED]
        )
        _lose(label, [row["id"] for row in rows if row["state"] != EXTRACTED])
    for kind in (*LINK_KINDS, *w.STRUCTURE):
        cypher.write(
            f"MATCH ()-[r:{kind}]->()\n"
            f"WHERE r.document_id = $document AND {_STATE.format('r')} = $extracted\n"
            "DELETE r",
            document=document_id,
            extracted=EXTRACTED,
        )
        cypher.write(
            f"MATCH ()-[r:{kind}]->()\n"
            f"WHERE r.document_id = $document AND {_STATE.format('r')} <> $extracted\n"
            + cypher.changing("r", "SET r.source_lost = true"),
            document=document_id,
            extracted=EXTRACTED,
        )
    added = cypher.read(
        "MATCH (d:Document {id: $id})\nMATCH (n)-[c:CITES]->(d)\n"
        "WHERE c.state IS NOT NULL\nRETURN labels(n)[0] AS label, n.id AS id",
        id=document_id,
    )
    cypher.delete_nodes(graph_schema.DOCUMENT, [document_id])
    _settle({(row["label"], row["id"]) for row in added})
    counts.removed += _orphans()
    for label in w.SHARED:
        rows = cypher.read(
            f"MATCH (n:{label})\nWHERE n.state IN $decided\n"
            "  AND NOT EXISTS { MATCH (n)-[:CITES]->() }\n"
            "  AND NOT coalesce(n.source_lost, false)\nRETURN n.id AS id",
            decided=[CERTIFIED, REJECTED],
        )
        _lose(label, [row["id"] for row in rows])


def _lose(label: str, ids: Sequence[str]) -> None:
    if ids:
        cypher.write(
            f"UNWIND $ids AS id MATCH (n:{label} {{id: id}})\n"
            + cypher.changing("n", "SET n.source_lost = true"),
            ids=list(ids),
        )


def compile_inputs() -> str:
    """A digest of what a document can change that compile reads: every
    Term's name, description and synonyms, and every table's and column's
    description."""
    import hashlib

    digest = hashlib.sha256()
    for label, fields in (
        ("Term", "n.name AS name, n.description AS description, n.synonyms AS more"),
        ("Table", "n.name AS name, n.description AS description, null AS more"),
        ("Column", "n.name AS name, n.description AS description, null AS more"),
    ):
        for row in cypher.read(
            f"MATCH (n:{label})\nRETURN n.id AS id, {fields}\nORDER BY id"
        ):
            digest.update(json.dumps([label, *row.values()], default=str).encode())
    return digest.hexdigest()


# endregion
# region What chat reads (plan D8)

#: A statement's state, which a node's own citation leaves to the node.
_ITEM_STATE = "coalesce(c.state, n.state, 'extracted')"


def _item(
    kind: str,
    row: Mapping[str, Any],
    text: str | None,
    passages: Iterable[str],
) -> dict[str, Any]:
    return {
        "kind": kind,
        "id": row["id"],
        "name": row.get("name") or text or "",
        "text": text or "",
        "state": row.get("state") or EXTRACTED,
        "passage_ids": sorted({p for p in passages if p}),
    }


def rejected_passages(passage_ids: Iterable[str]) -> set[str]:
    """The passages among ``passage_ids`` that a statement a person rejected
    cites: chat never offers them."""
    ids = sorted(set(passage_ids))
    if not ids:
        return set()
    found = {
        row["passage"]
        for row in cypher.read(
            "MATCH (n)-[c:CITES]->(:Document)\n"
            f"WHERE c.passage_id IN $ids AND {_ITEM_STATE} = $rejected\n"
            "RETURN DISTINCT c.passage_id AS passage",
            ids=ids,
            rejected=REJECTED,
        )
    }
    for kind in LINK_KINDS:
        found |= {
            row["passage"]
            for row in cypher.read(
                f"MATCH ()-[r:{kind}]->()\n"
                "WHERE r.passage_id IN $ids AND r.state = $rejected\n"
                "RETURN DISTINCT r.passage_id AS passage",
                ids=ids,
                rejected=REJECTED,
            )
        }
    return found


def _terms(where: str, **parameters: Any) -> list[dict[str, Any]]:
    """What documents state of the Terms ``where`` picks among those cited
    (``n`` the Term, ``c`` the citation): a Term of a document with its
    definition, or a Term of the semantic layer with what a document adds;
    one row per Term, never a rejected one."""
    rows = cypher.read(
        "MATCH (n:Term)-[c:CITES]->(:Document)\n"
        f"WHERE {where} AND {_ITEM_STATE} <> $rejected\n"
        "RETURN n.id AS id, n.name AS name, n.description AS description,\n"
        f"  c.text AS added, c.passage_id AS passage, {_ITEM_STATE} AS state\n"
        "ORDER BY id, passage",
        rejected=REJECTED,
        **parameters,
    )
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = found.get(row["id"])
        if item is None:
            text = row["added"] or row["description"]
            found[row["id"]] = _item(w.TERM, row, text, [row["passage"]])
        else:
            item["passage_ids"] = sorted({*item["passage_ids"], row["passage"]})
    return list(found.values())


def _processes(process_ids: Iterable[str]) -> list[dict[str, Any]]:
    """The processes of ``process_ids`` that are not rejected, each with its
    steps in order (the role that performs each and the systems it uses) as
    its text, cited by its own passage and its steps'."""
    ids = sorted(set(process_ids))
    if not ids:
        return []
    ok = f"coalesce(x.state, '{EXTRACTED}') <> '{REJECTED}'"
    processes = cypher.read(
        "MATCH (n:Process) WHERE n.id IN $ids\n"
        f"  AND coalesce(n.state, '{EXTRACTED}') <> $rejected\n"
        "RETURN n.id AS id, n.name AS name, n.state AS state,\n"
        "  [(n)-[c:CITES]->(:Document) | c.passage_id] AS passages",
        ids=ids,
        rejected=REJECTED,
    )
    steps = cypher.read(
        "MATCH (n:Process)-[:HAS_STEP]->(s:Step) WHERE n.id IN $ids\n"
        f"  AND coalesce(s.state, '{EXTRACTED}') <> $rejected\n"
        "RETURN n.id AS process, s.position AS position, s.text AS text,\n"
        f"  [(r:Role)-[x:PERFORMS]->(s) WHERE {ok} | r.name] AS roles,\n"
        f"  [(s)-[x:USES]->(y:System) WHERE {ok} | y.name] AS systems,\n"
        "  [(s)-[c:CITES]->(:Document) | c.passage_id] AS passages\n"
        "ORDER BY process, position",
        ids=ids,
        rejected=REJECTED,
    )
    by_process: dict[str, list[Mapping[str, Any]]] = {}
    for step in steps:
        by_process.setdefault(step["process"], []).append(step)
    items = []
    for row in processes:
        parts = []
        passages = list(row["passages"] or [])
        for step in by_process.get(row["id"], []):
            who = ", ".join(sorted({*step["roles"], *step["systems"]}))
            parts.append(
                f"{step['position']}. {step['text']}" + (f" ({who})" if who else "")
            )
            passages += step["passages"] or []
        items.append(_item(w.PROCESS, row, " ".join(parts), passages))
    return items


def _rules(where: str, **parameters: Any) -> list[dict[str, Any]]:
    rows = cypher.read(
        "MATCH (n:BusinessRule)-[c:CITES]->(:Document)\n"
        f"WHERE {where} AND coalesce(n.state, '{EXTRACTED}') <> $rejected\n"
        "RETURN n.id AS id, n.text AS name, n.state AS state,\n"
        "  collect(c.passage_id) AS passages",
        rejected=REJECTED,
        **parameters,
    )
    return [_item(w.BUSINESS_RULE, row, row["name"], row["passages"]) for row in rows]


def items_citing(passage_ids: Iterable[str]) -> list[dict[str, Any]]:
    """What documents state in ``passage_ids``: the Terms, processes (a step
    or the process cited there) and business rules, none rejected. Each row
    has ``kind`` (``Term``, ``Process``, ``BusinessRule``), ``id``, ``name``,
    ``text`` (a definition, the steps in order, a rule), ``state`` and
    ``passage_ids`` (every passage it cites, not only these)."""
    ids = sorted(set(passage_ids))
    if not ids:
        return []
    processes = {
        row["process"]
        for row in cypher.read(
            "MATCH (s:Step)-[c:CITES]->(:Document) WHERE c.passage_id IN $ids\n"
            "RETURN DISTINCT s.process_id AS process",
            ids=ids,
        )
    } | {
        row["process"]
        for row in cypher.read(
            "MATCH (p:Process)-[c:CITES]->(:Document) WHERE c.passage_id IN $ids\n"
            "RETURN DISTINCT p.id AS process",
            ids=ids,
        )
    }
    matched_terms = {
        row["id"]
        for row in cypher.read(
            "MATCH (n:Term)-[c:CITES]->(:Document) WHERE c.passage_id IN $ids\n"
            "RETURN DISTINCT n.id AS id",
            ids=ids,
        )
    }
    return [
        *_terms("n.id IN $terms", terms=sorted(matched_terms)),
        *_processes(processes),
        *_rules("c.passage_id IN $ids", ids=ids),
    ]


def term_items(term_ids: Iterable[str]) -> list[dict[str, Any]]:
    """What documents state of the Terms ``term_ids``, in the rows of
    :func:`items_citing`; a Term no document cites is left out."""
    ids = sorted(set(term_ids))
    return _terms("n.id IN $terms", terms=ids) if ids else []


def broader_and_narrower(term_ids: Iterable[str]) -> list[dict[str, Any]]:
    """The ``IS_A`` statements one step up and down from the Terms
    ``term_ids``, none rejected, each a row of :func:`items_citing` of kind
    ``IS_A`` whose ``text`` says it, with ``source_id`` and ``target_id``."""
    ids = sorted(set(term_ids))
    if not ids:
        return []
    rows = cypher.read(
        "MATCH (a:Term)-[r:IS_A]->(b:Term)\n"
        f"WHERE (a.id IN $ids OR b.id IN $ids) AND {_STATED}\n"
        f"  AND coalesce(r.state, '{EXTRACTED}') <> $rejected\n"
        "RETURN r.id AS id, r.state AS state, r.passage_id AS passage,\n"
        "  a.id AS source_id, a.name AS source, b.id AS target_id, b.name AS target\n"
        "ORDER BY id",
        ids=ids,
        rejected=REJECTED,
    )
    return [
        {
            **_item(
                graph_schema.IS_A,
                {**row, "name": f"{row['source']} IS_A {row['target']}"},
                f"{row['source']} is a kind of {row['target']}.",
                [row["passage"]],
            ),
            "source_id": row["source_id"],
            "target_id": row["target_id"],
        }
        for row in rows
    ]


def named_items(
    words: Iterable[str], identifiers: Iterable[str], tokens: Iterable[str]
) -> list[dict[str, Any]]:
    """What documents state of the names a question holds, by exact match
    (plan section 7 item 10), in the rows of :func:`items_citing`:

    * a table whose name is one of ``identifiers`` (lower case), or ends in
      ``_`` and one of them of four characters or more, and a column whose
      ``table.column`` is one of them, or whose name is one with an
      underscore or a digit: what a document describes it as;
    * a Term whose name or a synonym is one of ``words`` (lower-case runs of
      one to four words of the question): what documents state of it;
    * an acronym that is one of ``tokens`` as written, or for a name of
      three characters or more in any case.

    None rejected."""
    wanted = set(identifiers)
    long = {name for name in wanted if len(name) >= 4}
    columns = {name.rpartition(".")[2] for name in wanted}
    tables = cypher.read(
        "MATCH (n:Table)-[c:CITES]->(:Document)\n"
        "WHERE c.state IN $active\n"
        "RETURN n.id AS id, n.name AS name, c.text AS text, c.state AS state,\n"
        "  c.passage_id AS passage",
        active=[EXTRACTED, CERTIFIED],
    )
    found: list[dict[str, Any]] = []
    for row in tables:
        name = str(row["name"] or "").lower()
        if name in wanted or any(name.endswith(f"_{part}") for part in long):
            found.append(_item(w.TABLE, row, row["text"], [row["passage"]]))
    if columns:
        for row in cypher.read(
            "MATCH (t:Table)-[:CONTAINS]->(n:Column)-[c:CITES]->(:Document)\n"
            "WHERE n.name IN $columns AND c.state IN $active\n"
            "RETURN n.id AS id, t.name AS table_name, n.name AS name,\n"
            "  c.text AS text, c.state AS state, c.passage_id AS passage",
            columns=sorted(columns),
            active=[EXTRACTED, CERTIFIED],
        ):
            name = str(row["name"]).lower()
            qualified = f"{str(row['table_name']).lower()}.{name}"
            if qualified in wanted or (
                name in wanted and any(ch == "_" or ch.isdigit() for ch in name)
            ):
                found.append(
                    _item(
                        w.COLUMN,
                        {**row, "name": f"{row['table_name']}.{row['name']}"},
                        row["text"],
                        [row["passage"]],
                    )
                )
    phrases = {word.casefold() for word in words}
    terms = cypher.read(
        "MATCH (n:Term)-[c:CITES]->(:Document)\n"
        f"WHERE {_ITEM_STATE} <> $rejected\n"
        "RETURN DISTINCT n.id AS id, n.name AS name, n.synonyms AS synonyms",
        rejected=REJECTED,
    )
    named = {
        row["id"]
        for row in terms
        if any(
            str(name).casefold() in phrases
            for name in [row["name"], *(row["synonyms"] or [])]
        )
    }
    found += term_items(named)
    given = set(tokens)
    folded = {token.casefold() for token in given}
    for row in cypher.read(
        "MATCH (n:Acronym)-[c:CITES]->(:Document)\n"
        f"WHERE {_ITEM_STATE} <> $rejected\n"
        "RETURN n.id AS id, n.name AS name, n.description AS text, n.state AS state,\n"
        "  collect(c.passage_id) AS passages",
        rejected=REJECTED,
    ):
        name = str(row["name"])
        if name in given or (len(name) >= 3 and name.casefold() in folded):
            found.append(_item(w.ACRONYM, row, row["text"], row["passages"]))
    return found


# endregion
# region The review


def documents() -> list[dict[str, Any]]:
    """The documents the graph holds, by path, each with how many of its
    statements are in each state."""
    rows = cypher.read(
        "MATCH (d:Document)\n"
        "RETURN d.id AS id, d.path AS path, d.name AS name, d.kinds AS kinds,\n"
        "  d.status AS status, d.extracted_at AS extracted_at\nORDER BY path, id"
    )
    states: dict[str, Counter[str]] = {}
    for item in list_items():
        for document_id in item["documents"]:
            states.setdefault(document_id, Counter())[item["state"]] += 1
    for row in rows:
        found = states.get(row["id"], Counter())
        row["kinds"] = list(row["kinds"] or [])
        row["items"] = {state: found.get(state, 0) for state in STATES}
    return rows


def _citations(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "document_id": row["document_id"],
            "path": row["path"],
            "passage_id": row["passage_id"],
            "quote": row["quote"],
        }
        for row in rows
    ]


def _languages(raw: Any) -> dict[str, str]:
    """A synonym's language by synonym, from the JSON text stored."""
    if not raw:
        return {}
    found = json.loads(raw) if isinstance(raw, str) else raw
    return {str(k): str(v) for k, v in (found or {}).items() if v}


def list_items(
    *,
    document_id: str | None = None,
    states: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
    node_id: str | None = None,
) -> list[dict[str, Any]]:
    """The statements documents made, of ``kinds`` (all of :data:`KINDS`),
    in ``states`` (all), cited by ``document_id`` (any), about ``node_id``
    (any: a statement whose own id, ``source`` or ``target`` it is), ordered
    by kind, then name and id.

    Each row has ``kind``, ``id``, ``name`` (the name or text), ``state``,
    ``decided_by``, ``decided_at``, ``source_lost``, ``source`` and
    ``target`` (``{kind, id, name}``, for a relationship or an addition's
    node), ``text`` (what an addition adds), ``synonyms``, ``languages``
    (the language of each synonym that is a translation), ``codes`` (a
    Term's, or what an addition gives its Term), ``documents`` (ids) and
    ``citations``. Raises ``ValueError`` for an unknown kind or state."""
    wanted = list(kinds) if kinds is not None else list(KINDS)
    allowed = list(states) if states is not None else list(STATES)
    if unknown := sorted(set(wanted) - set(KINDS)):
        raise ValueError(f"unknown kind {unknown[0]!r}")
    if unknown := sorted(set(allowed) - set(STATES)):
        raise ValueError(f"unknown state {unknown[0]!r}")
    found: list[dict[str, Any]] = []
    for kind in wanted:
        if kind in NODE_KINDS:
            found += _node_items(kind, allowed)
        elif kind == ADDITION:
            found += _addition_items(allowed)
        else:
            found += _link_items(kind, allowed)
    if document_id is not None:
        found = [item for item in found if document_id in item["documents"]]
    if node_id is not None:
        found = [
            item
            for item in found
            if node_id
            in (
                item["id"],
                (item["source"] or {}).get("id"),
                (item["target"] or {}).get("id"),
            )
        ]
    return sorted(
        found, key=lambda item: (item["kind"], item["name"] or "", item["id"])
    )


def _node_items(label: str, states: list[str]) -> list[dict[str, Any]]:
    name = _TEXT.get(label, "name")
    rows = cypher.read(
        f"MATCH (n:{label})\nWHERE n.state IN $states\n"
        f"RETURN n.id AS id, n.{name} AS name, n.state AS state,\n"
        "  n.decided_by AS decided_by, n.decided_at AS decided_at,\n"
        "  coalesce(n.source_lost, false) AS source_lost,\n"
        "  n.description AS text, n.synonyms AS synonyms, n.document_id AS document,\n"
        "  n.synonym_languages AS languages, n.codes AS codes,\n"
        "  [(n)-[c:CITES]->(d:Document) | {document_id: d.id, path: d.path,\n"
        "    passage_id: c.passage_id, quote: c.quote}] AS citations",
        states=states,
    )
    return [
        {
            "kind": label,
            "id": row["id"],
            "name": row["name"],
            "state": row["state"],
            "decided_by": row["decided_by"],
            "decided_at": row["decided_at"],
            "source_lost": row["source_lost"],
            "source": None,
            "target": None,
            "text": row["text"] if label in (w.TERM, w.ACRONYM) else None,
            "synonyms": list(row["synonyms"] or []),
            "languages": _languages(row["languages"]),
            "codes": list(row["codes"] or []) if label == w.TERM else [],
            "documents": sorted(
                {c["document_id"] for c in row["citations"]}
                | ({row["document"]} if row["document"] else set())
            ),
            "citations": _citations(row["citations"]),
        }
        for row in rows
    ]


def _end(kind: str | None, node: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": kind,
        "id": node.get("id"),
        "name": node.get("name") or node.get("text"),
    }


def _link_items(kind: str, states: list[str]) -> list[dict[str, Any]]:
    rows = cypher.read(
        f"MATCH (a)-[r:{kind}]->(b)\nWHERE {_STATE.format('r')} IN $states\n"
        f"  AND {_STATED}\n"
        "OPTIONAL MATCH (d:Document {id: r.document_id})\n"
        "RETURN labels(a)[0] AS a_kind, properties(a) AS a,\n"
        "  labels(b)[0] AS b_kind, properties(b) AS b, properties(r) AS r,\n"
        "  d.path AS path",
        states=states,
    )
    items = []
    for row in rows:
        r = row["r"]
        source, target = _end(row["a_kind"], row["a"]), _end(row["b_kind"], row["b"])
        items.append(
            {
                "kind": kind,
                "id": r["id"],
                "name": r.get("name") or f"{source['name']} {kind} {target['name']}",
                "state": r.get("state", EXTRACTED),
                "decided_by": r.get("decided_by"),
                "decided_at": r.get("decided_at"),
                "source_lost": bool(r.get("source_lost")),
                "source": source,
                "target": target,
                "text": r.get("cardinality"),
                "synonyms": [],
                "languages": {},
                "codes": [],
                "documents": [r["document_id"]] if r.get("document_id") else [],
                "citations": _citations(
                    [{**r, "path": row["path"]}] if r.get("quote") else []
                ),
            }
        )
    return items


def _addition_items(states: list[str]) -> list[dict[str, Any]]:
    rows = cypher.read(
        "MATCH (d:Document)\nMATCH (n)-[c:CITES]->(d)\nWHERE c.state IN $states\n"
        "RETURN labels(n)[0] AS kind, properties(n) AS n, properties(c) AS c,\n"
        "  d.id AS document_id, d.path AS path",
        states=states,
    )
    return [
        {
            "kind": ADDITION,
            "id": row["c"]["id"],
            "name": row["n"].get("name"),
            "state": row["c"]["state"],
            "decided_by": row["c"].get("decided_by"),
            "decided_at": row["c"].get("decided_at"),
            "source_lost": False,
            "source": None,
            "target": _end(row["kind"], row["n"]),
            "text": row["c"].get("text"),
            "synonyms": list(row["c"].get("synonyms") or []),
            "languages": _languages(row["c"].get("languages")),
            "codes": list(row["c"].get("codes") or []),
            "documents": [row["document_id"]],
            "citations": _citations(
                [{**row["c"], "document_id": row["document_id"], "path": row["path"]}]
            ),
        }
        for row in rows
    ]


class ClosesCycle(Exception):
    """Certifying a rejected ``IS_A`` or ``PART_OF`` would close a cycle of
    its kind."""

    def __init__(self, kind: str) -> None:
        super().__init__(f"It would close a cycle of {kind}.")


def certify(kind: str, item_id: str, *, by: str | None) -> dict[str, Any] | None:
    """Certify a statement as person ``by``; returns it, ``None`` when no
    statement of ``kind`` has the id. A certified Term of a document is
    certified in name and description too, and so is the description an
    addition gave its node. Raises ``ValueError`` for an unknown kind and
    :class:`ClosesCycle`, writing nothing, for a rejected ``IS_A`` or
    ``PART_OF`` that would close a cycle (:func:`closing`)."""
    return _decide(kind, item_id, CERTIFIED, by)


def reject(kind: str, item_id: str, *, by: str | None) -> dict[str, Any] | None:
    """Reject a statement as person ``by``; returns it, ``None`` when no
    statement of ``kind`` has the id. It is kept, so it is not taken from
    its document again; a rejected addition no longer gives its node a
    description or synonyms. Raises ``ValueError`` for an unknown kind."""
    return _decide(kind, item_id, REJECTED, by)


def decide_terms(term_ids: Iterable[str], state: str, *, by: str | None) -> list[str]:
    """Certify or reject, as :func:`certify` and :func:`reject` do one, each
    Term a document made among ``term_ids``, in one statement a batch;
    returns the ids decided. Raises ``ValueError`` for a state other than
    ``certified`` or ``rejected``."""
    if state not in (CERTIFIED, REJECTED):
        raise ValueError(f"cannot decide a Term {state!r}")
    with graph_transaction(), provenance.source(Source.PERSON, by):
        rows = cypher.write_rows(
            f"UNWIND $rows AS term_id\nMATCH (n:{w.TERM} {{id: term_id}})"
            " WHERE n.source = $document\n"
            + cypher.changing("n", "SET n += $values")
            + "\nRETURN n.id AS id",
            list(dict.fromkeys(term_ids)),
            values=_decision(w.TERM, state, by),
            document=graph_schema.DOCUMENT_SOURCE,
        )
    return [row["id"] for row in rows]


def _decision(kind: str, state: str, by: str | None) -> dict[str, Any]:
    decided = {"state": state, "decided_by": by, "decided_at": utcnow()}
    if state == CERTIFIED and kind == w.TERM:
        decided.update(name_certified=True, description_certified=True)
    return decided


def _decide(
    kind: str, item_id: str, state: str, by: str | None
) -> dict[str, Any] | None:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    if state == CERTIFIED and closing(kind, [item_id]):
        raise ClosesCycle(kind)
    decided = _decision(kind, state, by)
    with graph_transaction(), provenance.source(Source.PERSON, by):
        if kind in NODE_KINDS:
            rows = cypher.write(
                f"MATCH (n:{kind} {{id: $id}}) WHERE n.state IS NOT NULL\n"
                + cypher.changing("n", "SET n += $values")
                + "\nRETURN n.id AS id",
                id=item_id,
                values=decided,
            )
        elif kind == ADDITION:
            rows = cypher.write(
                "MATCH (n)-[c:CITES]->(:Document) WHERE c.id = $id AND c.state IS NOT NULL\n"
                + cypher.changing("c", "SET c += $values")
                + "\nRETURN labels(n)[0] AS label, n.id AS node, c.text AS text",
                id=item_id,
                values=decided,
            )
            if rows:
                node = (rows[0]["label"], rows[0]["node"])
                _settle({node})
                if state == CERTIFIED and rows[0]["text"]:
                    cypher.write(
                        f"MATCH (n:{node[0]} {{id: $id}}) WHERE n.description = $text\n"
                        + cypher.changing("n", "SET n.description_certified = true"),
                        id=node[1],
                        text=rows[0]["text"],
                    )
        else:
            rows = cypher.write(
                f"MATCH ()-[r:{kind}]->() WHERE r.id = $id AND r.state IS NOT NULL\n"
                + cypher.changing("r", "SET r += $values")
                + "\nRETURN r.id AS id",
                id=item_id,
                values=decided,
            )
    if not rows:
        return None
    return next(
        (item for item in list_items(kinds=[kind]) if item["id"] == item_id), None
    )


# endregion
# region What the Exploration page draws

#: The labels of stated nodes the Semantic layer draws (plan D13).
GRAPH_NODE_KINDS = (w.TERM, w.ROLE, w.SYSTEM, w.BUSINESS_RULE)
#: The stated relationships it draws between them.
GRAPH_LINK_KINDS = (
    graph_schema.IS_A,
    graph_schema.PART_OF,
    graph_schema.RELATED_TO,
    w.ABOUT,
    w.SAME_AS,
)


def _visible(items: list[dict[str, Any]], rejected: bool) -> list[dict[str, Any]]:
    """``items`` as a caller sees them: without the rejected ones and those
    about a node a person rejected, unless ``rejected``."""
    if rejected:
        return items
    gone = {
        item["id"]
        for item in items
        if item["state"] == REJECTED and item["kind"] in NODE_KINDS
    }
    return [
        item
        for item in items
        if item["state"] != REJECTED
        and (item["source"] or {}).get("id") not in gone
        and (item["target"] or {}).get("id") not in gone
    ]


def document_graph(*, rejected: bool = False) -> dict[str, list[dict[str, Any]]]:
    """What documents state, as the Exploration page's Semantic layer draws
    it (plan D13).

    ``nodes`` are the documents, the Terms, roles, systems and business
    rules they state, the Terms of the semantic layer a document adds a
    definition to, and the Terms, tables, columns and schemas a stated
    relationship ends at. Each has ``id``, ``kind`` (its label), ``name``,
    ``text`` (a Term's definition, a rule's statement, a document's path),
    ``source`` (a Term's: ``document`` when a document made it, else
    ``semantic``), ``glossary`` (a Term's: whether it is in the glossary,
    :func:`auto_ontology.dal.terms.in_glossary`), ``state`` (that of the statement that made it, null for
    a node no document made) and ``items``, the statements of
    :func:`list_items` about it: its own and what documents add to it.

    ``links`` are the stated ``IS_A``, ``PART_OF``, ``RELATED_TO``,
    ``ABOUT`` and ``SAME_AS``, each with ``id``, ``kind``, ``source``,
    ``target``, ``name`` and ``cardinality`` (a ``RELATED_TO``'s), ``state``
    and ``item``; and a ``CITES`` from each node to each document that
    states it or adds to it (``item`` null).

    Rejected statements, and what only they made, are left out unless
    ``rejected``."""
    items = _visible(
        list_items(kinds=[*GRAPH_NODE_KINDS, *GRAPH_LINK_KINDS, ADDITION]), rejected
    )
    nodes: dict[str, dict[str, Any]] = {}

    def node(kind: str | None, node_id: str, name: str | None) -> dict[str, Any]:
        found = nodes.get(node_id)
        if found is None:
            found = nodes[node_id] = {
                "id": node_id,
                "kind": kind,
                "name": name or "",
                "text": None,
                "source": _SEMANTIC if kind == w.TERM else None,
                "state": None,
                "items": [],
            }
        return found

    for row in cypher.read(
        "MATCH (d:Document) RETURN d.id AS id, d.path AS path, d.name AS name\n"
        "ORDER BY path, id"
    ):
        node(graph_schema.DOCUMENT, row["id"], row["name"] or row["path"])["text"] = (
            row["path"]
        )
    cites: dict[tuple[str, str], str | None] = {}
    for item in items:
        if item["kind"] in GRAPH_NODE_KINDS:
            found = node(item["kind"], item["id"], item["name"])
            found.update(name=item["name"] or "", state=item["state"])
            found["text"] = (
                item["name"] if item["kind"] == w.BUSINESS_RULE else item["text"]
            )
            if item["kind"] == w.TERM:
                found["source"] = graph_schema.DOCUMENT_SOURCE
            found["items"].append(item)
            for document_id in item["documents"]:
                cites[(item["id"], document_id)] = item["state"]
    links = []
    for item in items:
        if item["kind"] not in GRAPH_LINK_KINDS:
            continue
        ends = [
            node(end["kind"], end["id"], end["name"])
            for end in (item["source"], item["target"])
        ]
        fallback = f"{ends[0]['name']} {item['kind']} {ends[1]['name']}"
        related = item["kind"] == graph_schema.RELATED_TO
        links.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "source": ends[0]["id"],
                "target": ends[1]["id"],
                "name": item["name"] if related and item["name"] != fallback else None,
                "cardinality": item["text"] if related else None,
                "state": item["state"],
                "item": item,
            }
        )
    for item in items:
        target = item["target"] or {}
        if item["kind"] != ADDITION:
            continue
        if target.get("kind") == w.TERM:
            node(w.TERM, target["id"], target.get("name"))
        found = nodes.get(target.get("id") or "")
        if found is None:
            continue
        found["items"].append(item)
        if found["text"] is None and found["state"] is None:
            found["text"] = item["text"]
        for document_id in item["documents"]:
            cites.setdefault((found["id"], document_id), item["state"])
    links += [
        {
            "id": _cites_id(node_id, document_id),
            "kind": graph_schema.CITES,
            "source": node_id,
            "target": document_id,
            "name": None,
            "cardinality": None,
            "state": state,
            "item": None,
        }
        for (node_id, document_id), state in sorted(cites.items())
        if document_id in nodes
    ]
    from auto_ontology.dal.terms import glossary_ids

    glossary = glossary_ids(n["id"] for n in nodes.values() if n["kind"] == w.TERM)
    for found in nodes.values():
        found["glossary"] = found["id"] in glossary if found["kind"] == w.TERM else None
    return {
        "nodes": sorted(
            nodes.values(), key=lambda n: (n["kind"] or "", n["name"], n["id"])
        ),
        "links": links,
    }


def process_view(*, rejected: bool = False) -> dict[str, list[dict[str, Any]]]:
    """The processes documents state, as the Exploration page's Processes
    view draws them (plan D13), and the business rules of their documents.

    ``processes``, by name: ``id``, ``name``, ``state``, ``documents``,
    ``item`` (the process's statement), ``steps`` in order, each with
    ``id``, ``position``, ``text``, ``state``, ``item``, the ``roles`` that
    perform it and the ``systems`` it uses (each ``id``, ``name``, ``state``
    of the role or system, and ``via``, the ``PERFORMS`` or ``USES``
    statement), and ``next``, the ids of the steps a ``NEXT`` none rejected
    leads to. ``rules``, as :func:`list_items` orders them: each business
    rule a document of a process states, once, whatever the number of
    processes; its ``documents`` say which. Rejected statements, and what
    hangs on them, are left out unless ``rejected``."""
    items = _visible(
        list_items(
            kinds=[
                w.PROCESS,
                w.STEP,
                w.ROLE,
                w.SYSTEM,
                w.BUSINESS_RULE,
                w.PERFORMS,
                w.USES,
            ]
        ),
        rejected,
    )
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_kind.setdefault(item["kind"], []).append(item)
    actors = {
        item["id"]: item
        for kind in (w.ROLE, w.SYSTEM)
        for item in by_kind.get(kind, [])
    }
    steps = {item["id"]: item for item in by_kind.get(w.STEP, [])}

    def actor(end: Mapping[str, Any], via: dict[str, Any]) -> dict[str, Any] | None:
        found = actors.get(end["id"])
        if found is None:
            return None
        return {
            "id": end["id"],
            "name": end["name"],
            "state": found["state"],
            "via": via,
        }

    roles: dict[str, list[dict[str, Any]]] = {}
    for via in by_kind.get(w.PERFORMS, []):
        if (role := actor(via["source"], via)) is not None:
            roles.setdefault(via["target"]["id"], []).append(role)
    systems: dict[str, list[dict[str, Any]]] = {}
    for via in by_kind.get(w.USES, []):
        if (system := actor(via["target"], via)) is not None:
            systems.setdefault(via["source"]["id"], []).append(system)
    following: dict[str, list[str]] = {}
    for row in cypher.read(
        f"MATCH (a:Step)-[r:{w.NEXT}]->(b:Step)\n"
        f"WHERE {_STATE.format('r')} <> $rejected\n"
        "RETURN a.id AS step, b.id AS next ORDER BY next",
        rejected=REJECTED,
    ):
        following.setdefault(row["step"], []).append(row["next"])
    ordered: dict[str, list[dict[str, Any]]] = {}
    for row in cypher.read(
        "MATCH (p:Process)-[:HAS_STEP]->(s:Step)\n"
        "RETURN p.id AS process, s.id AS step, s.position AS position\n"
        "ORDER BY process, position, step"
    ):
        step = steps.get(row["step"])
        if step is None:
            continue
        ordered.setdefault(row["process"], []).append(
            {
                "id": step["id"],
                "position": row["position"],
                "text": step["name"],
                "state": step["state"],
                "item": step,
                "roles": sorted(roles.get(step["id"], []), key=lambda r: r["name"]),
                "systems": sorted(systems.get(step["id"], []), key=lambda s: s["name"]),
                "next": following.get(step["id"], []),
            }
        )
    processes = by_kind.get(w.PROCESS, [])
    stating = {document for process in processes for document in process["documents"]}
    return {
        "processes": sorted(
            (
                {
                    "id": process["id"],
                    "name": process["name"],
                    "state": process["state"],
                    "documents": process["documents"],
                    "item": process,
                    "steps": ordered.get(process["id"], []),
                }
                for process in processes
            ),
            key=lambda process: (process["name"], process["id"]),
        ),
        "rules": [
            rule
            for rule in by_kind.get(w.BUSINESS_RULE, [])
            if stating.intersection(rule["documents"])
        ],
    }


# endregion
