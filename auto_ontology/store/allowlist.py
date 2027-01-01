# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the project's copy of the graph may hold (plan D16).

Every member of the project can read every file of the copy, an Observer
included, so it holds only what the reader role reads through the app's
routes: 16 labels, 120 properties and 17 relationship types, with the
properties of a relationship listed in :data:`_RELATIONSHIP_PROPERTIES`. The
first 10 labels, 68 properties and 8 types are the 80 properties traced
route by route in
``HWORKS-3744_graph_schema.md`` section 4.6 less the four of Zone, which is
withheld, with the three that suggested analyses added to ``CustomAnalysis``,
which ``GET /api/custom-analyses`` returns to a reader, and what
``GET /api/terms/{id}/metrics`` returns (six of ``Metric``, its ``READS``, and
``Column.dimension``), ``Schema.source``, which ``GET /api/sources`` returns,
and without what plan revision 6 removed (``Sql``, ``SqlAttribute``,
``PqlAnalysis``, ``SQL``, ``HAS_SQL``, ``Database.connection``). The rest are
what documents give (HWORKS-3942 plan D10): the documents as nodes, their
processes, steps, roles, systems, business rules, Terms and acronyms, how
Terms relate, and what documents add to Terms, tables and columns, without
the quotes and passages, which only the members who may search the passages
read. Everything else the graph stores is withheld here by name, with the
reason, so that a label, a property or a relationship type a group adds is
neither copied nor left out silently: a test fails until it is listed in one
or the other. Of a label or a relationship type whose rows a reader sees
only some of, the copy takes those (:data:`_ROWS`,
:data:`_RELATIONSHIP_ROWS`), by the condition the route reads them with: a
statement a person rejected is kept only so that it is not taken again.
"""

from __future__ import annotations

from types import MappingProxyType

from auto_ontology.dal.custom_analyses import listed
from auto_ontology.store.project_copy import Allowlist, Condition

#: The version of what a project copy holds, in each copy's name and
#: manifest: bump it with every change below, or to :data:`_ROWS`'
#: conditions, so that the copies built before are replaced. Copies named
#: without one were built under 1.
POLICY_VERSION = 9

_AUDIT = ("created", "modified", "created_by", "modified_by")
#: What a reader sees of a statement's review (HWORKS-3942 plan D6).
_REVIEW = ("state", "decided_by", "decided_at", "source_lost")

#: Label to the properties a reader may see, each with the route that shows
#: them.
_ALLOWED: dict[str, tuple[str, ...]] = {
    # /api/datasources/dbs; description in a search hit.
    "Database": ("id", "name", "owner_id", "description"),
    # /api/schemas/{db}; source by /api/sources; description in a search hit.
    "Schema": ("id", "name", "owner_id", "source", "description"),
    # /api/tables/{schema}; description_origin by /api/documents/items
    "Table": (
        "id",
        "name",
        "description",
        "description_certified",
        "owner_id",
        "table_type",
        "description_origin",
    ),
    # /api/columns/{table}; dimension by /api/terms/{id}/metrics;
    # description_origin by /api/documents/items
    "Column": (
        "id",
        "name",
        "description",
        "description_certified",
        "data_type",
        "ordinal_position",
        "dimension",
        "description_origin",
    ),
    # /api/terms/{id}; the rest by /api/documents/items
    "Term": (
        "id",
        "name",
        "description",
        "synonyms",
        "name_certified",
        "description_certified",
        "owner_id",
        *_AUDIT,
        *_REVIEW,
        "description_origin",
        "synonym_languages",
        "codes",
    ),
    # /api/terms/{id}/column-attributes
    "ColumnAttribute": (
        "id",
        "name",
        "description",
        "datatype",
        "source_column",
        "term_name",
        "table_id",
        "certified",
        *_AUDIT,
    ),
    # /api/custom-analyses; the ones it lists (_ROWS).
    "CustomAnalysis": (
        "id",
        "name",
        "description",
        "origin",
        "state",
        "structured_query",
    ),
    # /api/terms/{id}/metrics
    "Metric": ("id", "name", "label", "description", "type", "origin"),
    # /api/tags
    "Tag": ("id", "name", *_AUDIT),
    # /api/acronyms; the review by /api/documents/items
    "Acronym": ("id", "name", "description", "created_at", "updated_at", *_REVIEW),
    # /api/documents and /api/documents/items, from here on.
    "Document": ("id", "path", "name", "kinds", "status"),
    "Process": ("id", "name", "document_id", *_REVIEW),
    "Step": ("id", "process_id", "position", "text", "document_id", *_REVIEW),
    "Role": ("id", "name", *_REVIEW),
    "System": ("id", "name", *_REVIEW),
    "BusinessRule": ("id", "text", "document_id", *_REVIEW),
    # /api/context and the copy's own context/ (HWORKS-3744).
    "ContextFile": ("id", "path", "kind", "body", *_AUDIT),
}

#: The relationship types a reader's routes walk: 8, and 9 a document gives.
_ALLOWED_RELATIONSHIPS = (
    "CONTAINS",
    "FOREIGN_KEY",
    "REPRESENTS",
    "PROPERTY_OF",
    "HAS_ATTRIBUTE",
    "SEMANTIC_FK",
    "READS",
    "TAGGED",
    "HAS_STEP",
    "NEXT",
    "PERFORMS",
    "USES",
    "ABOUT",
    "SAME_AS",
    "IS_A",
    "PART_OF",
    "RELATED_TO",
)

#: The statements of documents that are relationships, and what a reader
#: sees of each: the review, and a named relationship's name and
#: cardinality; never its quote, passage or document.
_STATED = ("PERFORMS", "USES", "ABOUT", "SAME_AS", "IS_A", "PART_OF", "RELATED_TO")
_RELATIONSHIP_PROPERTIES: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(_STATED, ("state", "source_lost")),
    "RELATED_TO": ("state", "source_lost", "name", "cardinality"),
}


def _not_rejected(variable: str) -> str:
    return f"coalesce({variable}.state, '') <> 'rejected'"


#: Label to the condition a node needs to be copied: the analyses that
#: ``GET /api/custom-analyses`` lists to a reader, so not a rejected
#: suggestion, which is kept only so that it is never suggested again; and
#: the same of what documents state.
_ROWS: dict[str, Condition] = {
    "CustomAnalysis": listed,
    **{
        label: _not_rejected
        for label in (
            "Term",
            "Acronym",
            "Process",
            "Step",
            "Role",
            "System",
            "BusinessRule",
        )
    },
}
_RELATIONSHIP_ROWS: dict[str, Condition] = dict.fromkeys(_STATED, _not_rejected)

ALLOWLIST = Allowlist(
    nodes=MappingProxyType(
        {label: frozenset(names) for label, names in _ALLOWED.items()}
    ),
    relationships=frozenset(_ALLOWED_RELATIONSHIPS),
    version=POLICY_VERSION,
    where=MappingProxyType(_ROWS),
    relationship_properties=MappingProxyType(
        {kind: frozenset(names) for kind, names in _RELATIONSHIP_PROPERTIES.items()}
    ),
    relationship_where=MappingProxyType(_RELATIONSHIP_ROWS),
)

_NO_ROUTE = "no route returns it to a reader"
_REPLACED = "the description a document's replaced, kept to put back"
_WRITTEN = "what compile last wrote to Hopsworks, to tell it from a person's text"
_BOOKKEEPING = "the documents job's record of what it read and extracted"

#: Every property of the allowed labels that the copy leaves out, with why.
WITHHELD_PROPERTIES: MappingProxyType[str, MappingProxyType[str, str]] = (
    MappingProxyType(
        {
            label: MappingProxyType(reasons)
            for label, reasons in {
                "Database": {
                    "dialect": _NO_ROUTE,
                    "description_certified": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                    "created": _NO_ROUTE,
                    "pulled": _NO_ROUTE,
                },
                "Schema": {
                    "database_id": "the CONTAINS relationship carries it",
                    "description_certified": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                },
                "Table": {
                    "replaced_description": _REPLACED,
                    "written_description": _WRITTEN,
                    "schema_id": "the CONTAINS relationship carries it",
                    "pk": _NO_ROUTE,
                    "is_junction_table": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                    "name_lower": "an index key, derived from name",
                    "feature_group": _NO_ROUTE,
                    "feature_group_version": _NO_ROUTE,
                    "feature_group_id": _NO_ROUTE,
                    "feature_store": _NO_ROUTE,
                    "semantic_model": _NO_ROUTE,
                    "reported_by": _NO_ROUTE,
                },
                "Column": {
                    "replaced_description": _REPLACED,
                    "written_description": _WRITTEN,
                    "table_id": "the CONTAINS relationship carries it",
                    "sample_values": "redacted from a reader on every route",
                    "distinct_values": "read only by compile, and holds values",
                    "source_column": _NO_ROUTE,
                    "format": _NO_ROUTE,
                    "is_unique": _NO_ROUTE,
                    "distinct_ratio": _NO_ROUTE,
                    "is_nullable": _NO_ROUTE,
                    "pii_processed": _NO_ROUTE,
                    "pii_fingerprint": _NO_ROUTE,
                    "pii_rules_version": _NO_ROUTE,
                    "pii_removed": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                },
                "Term": {
                    "source": _NO_ROUTE,
                    "generation_status": _NO_ROUTE,
                    "generation_note": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                    "replaced_description": _REPLACED,
                    "document_synonyms": "synonyms holds them",
                },
                "ColumnAttribute": {
                    "source": _NO_ROUTE,
                    "description_suggestion": "never read or written",
                    "pii_processed": _NO_ROUTE,
                    "imported_id": _NO_ROUTE,
                },
                "CustomAnalysis": {"imported_id": _NO_ROUTE},
                "Metric": {
                    "build_id": _NO_ROUTE,
                    "fingerprint": "decides whether a certification still holds",
                },
                "Tag": {"name_key": "a uniqueness key, derived from name"},
                "Acronym": {},
                "Document": {
                    "content_hash": _BOOKKEEPING,
                    "extracted_hash": _BOOKKEEPING,
                    "extraction_version": _BOOKKEEPING,
                    "extracted_at": _BOOKKEEPING,
                },
                "Process": {},
                "Step": {},
                "Role": {},
                "System": {},
                "BusinessRule": {},
                "ContextFile": {},
            }.items()
        }
    )
)

#: Labels the copy leaves out entirely, with why.
WITHHELD_LABELS: MappingProxyType[str, str] = MappingProxyType(
    {
        "Ontology": (
            "the store's own record of its schema steps and of whether its "
            "sources were seeded"
        ),
        "Rule": "rule definitions and search terms need tag:manage",
        "Group": "no route reads groups",
        "Account": "group members: no route reads groups",
        "TermFamily": "read only by compile",
        "Zone": (
            "zones are off on Hopsworks, and without ZONE_OF a zone says "
            "nothing a reader could use"
        ),
    }
)

#: Relationship types the copy leaves out, with why.
WITHHELD_RELATIONSHIPS: MappingProxyType[str, str] = MappingProxyType(
    {
        "APPLIES": "which tags a rule applies needs tag:manage",
        "HAS_MEMBER": "no route reads groups",
        "MEMBER_OF": "term families are read only by compile",
        "NAMES": (
            "its state is a relationship property, which the copy does not "
            "hold, so a rejected link would read as a certified one"
        ),
        "ZONE_OF": (
            "a reader sees the zones that cover a table, not what each zone "
            "was granted on"
        ),
        "CITES": (
            "it holds the quote and the passage, which only the members who "
            "may search the passages read (HWORKS-3942 plan D10)"
        ),
    }
)
