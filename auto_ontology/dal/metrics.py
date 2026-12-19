# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The system's semantic project in the graph (plans D40 and D41): what its
generator reads, and the mirror of the build the semantic layer serves.

The mirror is by reference: ``Table.semantic_model`` names the dataset over
a feature group and ``Table.reported_by`` the date that dataset's metrics are
reported by, ``Column.dimension`` the dataset's field over a column
(``<dataset>.<column>``), and a ``Metric`` node each metric
(``<table>.<field>``), with a ``READS`` relationship to each table and
column it reads. The digest of the build it was written from and
the build's id are on the ``Ontology`` node, so that a build whose
definitions did not change is not written again.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from auto_ontology.documents.items import EXTRACTED, REJECTED
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import graph_transaction

_TABLES = (
    "MATCH (d:Database {name: $database_name})\n"
    "MATCH (d)-[:CONTAINS]->(s:Schema)\n"
    "MATCH (s)-[:CONTAINS]->(t:Table)\n"
    "WITH t WHERE t.feature_group IS NOT NULL\n"
)
_COLUMNS = _TABLES + "MATCH (t)-[:CONTAINS]->(c:Column)\n"
_METRIC = graph_schema.node(graph_schema.METRIC)
_DIMENSION = "dimension"


def fetch_semantic_tables(database_name: str) -> list[dict[str, Any]]:
    """The feature groups of *database_name* as the semantic project's
    generator reads them, by table name.

    Each row has the table's ``id``, ``name``, ``feature_group``,
    ``feature_group_version``, ``feature_group_id``, ``feature_store``,
    ``pk``, ``description``, ``description_origin``, its Term's ``term``,
    ``term_description`` and ``term_certified`` (the lowest-id Term it
    represents), and ``columns``: ``id``, ``name``, ``data_type``,
    ``ordinal_position``, ``description``, ``description_origin``,
    ``source_column``, ``sample_values``, and ``attribute``,
    ``attribute_description`` and ``attribute_certified`` (the attribute of
    its table's Term it has, else its lowest-id one), by position, name and
    id.
    """
    tables = cypher.read(
        _TABLES
        + "RETURN t.id AS id, t.name AS name, t.feature_group AS feature_group,\n"
        "  t.feature_group_version AS feature_group_version,\n"
        "  t.feature_group_id AS feature_group_id, t.feature_store AS feature_store,\n"
        "  t.pk AS pk, t.description AS description,\n"
        "  t.description_origin AS description_origin\n"
        "ORDER BY name, id",
        database_name=database_name,
    )
    terms: dict[str, Mapping[str, Any]] = {}
    for row in cypher.read(
        _TABLES + "MATCH (t)-[:REPRESENTS]->(m:Term)\n"
        "RETURN t.id AS table_id, m.id AS id, m.name AS name,\n"
        "  m.description AS description,\n"
        "  coalesce(m.description_certified, false) AS certified\n"
        "ORDER BY id",
        database_name=database_name,
    ):
        terms.setdefault(row["table_id"], row)
    columns = cypher.read(
        _COLUMNS + "RETURN t.id AS table_id, c.id AS id, c.name AS name,\n"
        "  c.data_type AS data_type, c.ordinal_position AS ordinal_position,\n"
        "  c.description AS description, c.source_column AS source_column,\n"
        "  c.sample_values AS sample_values,\n"
        "  c.description_origin AS description_origin",
        database_name=database_name,
    )
    attributes: dict[str, list[Mapping[str, Any]]] = {}
    for row in cypher.read(
        _COLUMNS + "MATCH (c)-[:HAS_ATTRIBUTE]->(a:ColumnAttribute)\n"
        "RETURN c.id AS column_id, a.id AS id, a.name AS name,\n"
        "  a.description AS description, a.term_name AS term_name,\n"
        "  coalesce(a.certified, false) AS certified\n"
        "ORDER BY id",
        database_name=database_name,
    ):
        attributes.setdefault(row["column_id"], []).append(row)
    by_table: dict[str, list[dict[str, Any]]] = {}
    for column in columns:
        term = terms.get(column["table_id"]) or {}
        found = attributes.get(column["id"]) or []
        attribute = next(
            (a for a in found if a["term_name"] == term.get("name")),
            found[0] if found else {},
        )
        by_table.setdefault(column.pop("table_id"), []).append(
            {
                **column,
                "attribute": attribute.get("name"),
                "attribute_description": attribute.get("description"),
                "attribute_certified": bool(attribute.get("certified")),
            }
        )
    for table in tables:
        term = terms.get(table["id"]) or {}
        table["term"] = term.get("name")
        table["term_description"] = term.get("description")
        table["term_certified"] = bool(term.get("certified"))
        table["columns"] = sorted(
            by_table.get(table["id"], []),
            key=lambda c: (
                c["ordinal_position"] is None,
                c["ordinal_position"] or 0,
                c["name"],
                c["id"],
            ),
        )
    return tables


def semantic_mirror_state() -> dict[str, Any]:
    """``digest`` and ``build_id`` of the build the graph mirrors, each
    ``None`` before the first mirror."""
    found = cypher.read(
        "MATCH (o:Ontology {id: $id})\n"
        f"RETURN o.{graph_schema.SEMANTIC_DIGEST} AS digest,\n"
        f"  o.{graph_schema.SEMANTIC_BUILD} AS build_id",
        id=graph_schema.ONTOLOGY_ID,
    )
    return dict(found[0]) if found else {"digest": None, "build_id": None}


def advance_semantic_mirror(build_id: int) -> None:
    """Record ``build_id`` as the build the graph mirrors, one whose
    definitions have the digest the graph mirrors already: nothing else is
    written."""
    cypher.write(
        "MATCH (o:Ontology {id: $id})\n"
        f"SET o.{graph_schema.SEMANTIC_BUILD} = $build_id",
        id=graph_schema.ONTOLOGY_ID,
        build_id=build_id,
    )


@dataclass(frozen=True)
class MirroredMetric:
    """A metric as the mirror writes it."""

    name: str
    label: str | None
    description: str | None
    type: str
    origin: str
    fingerprint: str
    #: ``(feature group id, None)`` for each feature group it reads, and
    #: ``(feature group id, feature)`` for each feature.
    reads: tuple[tuple[int, str | None], ...] = ()


@dataclass(frozen=True)
class MirrorWrite:
    """What a mirror changed: the ids of the metrics it wrote or changed, and
    of those it removed."""

    changed: tuple[str, ...]
    removed: tuple[str, ...]


def replace_semantic_mirror(
    *,
    build_id: int,
    digest: str,
    semantic_models: Mapping[int, str],
    reported_by: Mapping[int, str],
    dimensions: Mapping[tuple[int, str], str],
    metrics: Sequence[MirroredMetric],
) -> MirrorWrite:
    """Make the graph mirror the build ``build_id`` whose definitions have
    ``digest``: ``semantic_models`` by feature group id, ``reported_by``
    the date each is reported by, by the same, ``dimensions`` by
    feature group id and feature (matched whatever the case), and
    ``metrics``. What the graph mirrored before and the build no longer
    defines is removed. A feature group or a feature the graph does not
    hold is passed over. One transaction; a property or relationship that
    does not change is not written.
    """
    with graph_transaction():
        tables = {
            int(row["feature_group_id"]): row
            for row in cypher.read(
                "MATCH (t:Table) WHERE t.feature_group_id IS NOT NULL\n"
                "RETURN t.id AS id, t.feature_group_id AS feature_group_id,\n"
                "  t.semantic_model AS semantic_model, t.reported_by AS reported_by"
            )
        }
        for name, defined in (
            ("semantic_model", semantic_models),
            ("reported_by", reported_by),
        ):
            _set_property(
                "Table",
                name,
                {
                    row["id"]: defined.get(group)
                    for group, row in tables.items()
                    if row[name] is not None or group in defined
                },
            )
        columns = _columns_of(tables)
        wanted = {
            columns[(group, feature.lower())]["id"]: name
            for (group, feature), name in dimensions.items()
            if (group, feature.lower()) in columns
        }
        _set_property(
            "Column",
            _DIMENSION,
            {
                row["id"]: wanted.get(row["id"])
                for row in columns.values()
                if row[_DIMENSION] is not None or row["id"] in wanted
            },
        )
        changed, removed = _write_metrics(build_id, metrics, tables, columns)
        cypher.write(
            "MERGE (o:Ontology {id: $id})\n"
            f"SET o.{graph_schema.SEMANTIC_DIGEST} = $digest,\n"
            f"  o.{graph_schema.SEMANTIC_BUILD} = $build_id",
            id=graph_schema.ONTOLOGY_ID,
            digest=digest,
            build_id=build_id,
        )
    return MirrorWrite(tuple(changed), tuple(removed))


def _columns_of(
    tables: Mapping[int, Mapping[str, Any]],
) -> dict[tuple[int, str], dict[str, Any]]:
    """The columns of ``tables``, by feature group id and lower-cased name."""
    group_of = {row["id"]: group for group, row in tables.items()}
    found: dict[tuple[int, str], dict[str, Any]] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS table_id\n"
        "MATCH (t:Table) WHERE t.id = table_id\n"
        "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        f"RETURN t.id AS table_id, c.id AS id, c.name AS name, c.{_DIMENSION} AS {_DIMENSION}",
        sorted(group_of),
    ):
        key = (group_of[row["table_id"]], str(row["name"]).lower())
        found.setdefault(key, row)
    return found


def _set_property(label: str, name: str, values: Mapping[str, str | None]) -> None:
    """Set ``name`` of each ``label`` node by id, or remove it for ``None``."""
    rows = [{"id": node_id, "value": value} for node_id, value in values.items()]
    cypher.write_rows(
        "UNWIND $rows AS row\n"
        f"MATCH (n:{label}) WHERE n.id = row.id\n"
        + cypher.changing("n", f"SET n.{name} = row.value"),
        rows,
    )


def _write_metrics(
    build_id: int,
    metrics: Sequence[MirroredMetric],
    tables: Mapping[int, Mapping[str, Any]],
    columns: Mapping[tuple[int, str], Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    stored = {
        row["name"]: row
        for row in cypher.read(
            "MATCH (m:Metric)\n"
            "RETURN m.id AS id, m.name AS name, m.label AS label,\n"
            "  m.description AS description, m.type AS type, m.origin AS origin,\n"
            "  m.fingerprint AS fingerprint"
        )
    }
    keep = {metric.name for metric in metrics}
    removed = [row["id"] for name, row in stored.items() if name not in keep]
    cypher.delete_nodes(graph_schema.METRIC, removed)
    changed: list[str] = []
    ids: dict[str, str] = {}
    for metric in metrics:
        values = {
            "name": metric.name,
            "label": metric.label,
            "description": metric.description,
            "type": metric.type,
            "origin": metric.origin,
            "fingerprint": metric.fingerprint,
        }
        before = stored.get(metric.name)
        ids[metric.name] = cypher.merge_node(
            _METRIC, {**values, "build_id": build_id}, {**values, "build_id": build_id}
        )
        if before is None or any(before.get(k) != v for k, v in values.items()):
            changed.append(ids[metric.name])
    wanted: set[tuple[str, str, str]] = set()
    for metric in metrics:
        for group, feature in metric.reads:
            if feature is None:
                table = tables.get(group)
                if table is not None:
                    wanted.add((ids[metric.name], "Table", table["id"]))
                continue
            column = columns.get((group, feature.lower()))
            if column is not None:
                wanted.add((ids[metric.name], "Column", column["id"]))
    existing = {
        (row["metric"], label, row["target"])
        for label in ("Table", "Column")
        for row in cypher.read(
            f"MATCH (m:Metric)-[:{graph_schema.READS}]->(x:{label})\n"
            "RETURN m.id AS metric, x.id AS target"
        )
    }
    for metric_id, label, target in sorted(existing - wanted):
        cypher.write(
            "MATCH (m:Metric) WHERE m.id = $metric\n"
            f"MATCH (m)-[r:{graph_schema.READS}]->(x:{label}) WHERE x.id = $target\n"
            "DELETE r",
            metric=metric_id,
            target=target,
        )
    for label in ("Table", "Column"):
        cypher.write_rows(
            "UNWIND $rows AS row\n"
            "MATCH (m:Metric) WHERE m.id = row.metric\n"
            f"MATCH (x:{label}) WHERE x.id = row.target\n"
            f"CREATE (m)-[r:{graph_schema.READS}]->(x) SET r += $prov",
            [
                {"metric": metric_id, "target": target}
                for metric_id, found, target in sorted(wanted - existing)
                if found == label
            ],
        )
    changed += sorted(
        {metric for metric, _, _ in (wanted ^ existing)} - set(changed) - set(removed)
    )
    return changed, removed


def fetch_metrics() -> list[dict[str, Any]]:
    """Every mirrored metric by name: ``id``, ``name``, ``label``,
    ``description``, ``type``, ``origin``, ``build_id``, ``fingerprint``,
    and what it ``reads``: the ids of its tables and columns, sorted."""
    reads: dict[str, list[str]] = {}
    for row in cypher.read(
        f"MATCH (m:Metric)-[:{graph_schema.READS}]->(x)\n"
        "RETURN m.id AS metric, x.id AS target"
    ):
        reads.setdefault(row["metric"], []).append(row["target"])
    return [
        {**row, "reads": sorted(reads.get(row["id"], []))}
        for row in cypher.read(
            "MATCH (m:Metric)\n"
            "RETURN m.id AS id, m.name AS name, m.label AS label,\n"
            "  m.description AS description, m.type AS type, m.origin AS origin,\n"
            "  m.build_id AS build_id, m.fingerprint AS fingerprint\n"
            "ORDER BY name"
        )
    ]


def fetch_semantic_context(
    *,
    term_ids: Sequence[str] = (),
    attribute_ids: Sequence[str] = (),
    metric_ids: Sequence[str] = (),
    table_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """What chat shows the strong model of the tables a question reaches
    (plan D42): the tables the Terms represent, those of the attributes'
    columns, those the metrics read, and ``table_ids``.

    ``tables`` are those reached that are feature groups, by name and id:
    ``id``, ``name``, ``semantic_model`` (the dataset over it), ``pk``,
    ``description``, ``term`` (the lowest-id Term it represents) and
    ``columns`` by position: ``id``, ``name``, ``data_type``, ``description``
    and ``dimension`` (the field over it in the served build). ``metrics``
    are the names of the mirrored metrics among ``metric_ids`` and of those
    that read a table reached, sorted. ``attribute_dimensions`` maps each
    attribute to the field over its column, when there is one. ``terms`` are the Terms of
    ``term_ids`` with ``name``, ``description`` and ``synonyms``.
    """
    terms = cypher.read_rows(
        "UNWIND $rows AS term_id\n"
        "MATCH (m:Term) WHERE m.id = term_id\n"
        "RETURN m.id AS id, m.name AS name, m.description AS description,\n"
        "  m.synonyms AS synonyms\n"
        "ORDER BY id",
        sorted(set(term_ids)),
    )
    reached = set(table_ids)
    reached |= {
        row["table_id"]
        for row in cypher.read_rows(
            "UNWIND $rows AS term_id\n"
            "MATCH (m:Term) WHERE m.id = term_id\n"
            "MATCH (t:Table)-[:REPRESENTS]->(m)\n"
            "RETURN t.id AS table_id",
            sorted(set(term_ids)),
        )
    }
    attribute_columns = cypher.read_rows(
        "UNWIND $rows AS attribute_id\n"
        "MATCH (a:ColumnAttribute) WHERE a.id = attribute_id\n"
        "MATCH (c:Column)-[:HAS_ATTRIBUTE]->(a)\n"
        "RETURN a.id AS attribute_id, c.id AS column_id, c.table_id AS table_id,\n"
        f"  c.{_DIMENSION} AS {_DIMENSION}",
        sorted(set(attribute_ids)),
    )
    reached |= {row["table_id"] for row in attribute_columns}
    hit_metrics = cypher.read_rows(
        "UNWIND $rows AS metric_id\n"
        "MATCH (m:Metric) WHERE m.id = metric_id\n"
        "RETURN m.id AS id, m.name AS name",
        sorted(set(metric_ids)),
    )
    reached |= {
        row["table_id"]
        for row in cypher.read_rows(
            "UNWIND $rows AS metric_id\n"
            "MATCH (m:Metric) WHERE m.id = metric_id\n"
            f"MATCH (m)-[:{graph_schema.READS}]->(t:Table)\n"
            "RETURN t.id AS table_id",
            sorted(set(metric_ids)),
        )
    }
    tables = [
        dict(row)
        for row in cypher.read_rows(
            "UNWIND $rows AS table_id\n"
            "MATCH (t:Table) WHERE t.id = table_id\n"
            "WITH t WHERE t.feature_group IS NOT NULL\n"
            "RETURN t.id AS id, t.name AS name, t.semantic_model AS semantic_model,\n"
            "  t.pk AS pk, t.description AS description",
            sorted(reached),
        )
    ]
    kept = sorted(table["id"] for table in tables)
    represented: dict[str, str] = {}
    for row in cypher.read_rows(
        "UNWIND $rows AS table_id\n"
        "MATCH (t:Table) WHERE t.id = table_id\n"
        "MATCH (t)-[:REPRESENTS]->(m:Term)\n"
        "RETURN t.id AS table_id, m.id AS term_id, m.name AS term\n"
        "ORDER BY term_id",
        kept,
    ):
        represented.setdefault(row["table_id"], row["term"])
    columns = cypher.read_rows(
        "UNWIND $rows AS table_id\n"
        "MATCH (t:Table) WHERE t.id = table_id\n"
        "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "RETURN t.id AS table_id, c.id AS id, c.name AS name,\n"
        "  c.data_type AS data_type, c.description AS description,\n"
        f"  c.ordinal_position AS ordinal_position, c.{_DIMENSION} AS {_DIMENSION}",
        kept,
    )
    by_table: dict[str, list[dict[str, Any]]] = {}
    for column in columns:
        by_table.setdefault(column["table_id"], []).append(
            {
                "id": column["id"],
                "name": column["name"],
                "data_type": column["data_type"],
                "description": column["description"],
                _DIMENSION: column[_DIMENSION],
                "_order": (
                    column["ordinal_position"] is None,
                    column["ordinal_position"] or 0,
                    column["name"],
                    column["id"],
                ),
            }
        )
    for table in tables:
        table["term"] = represented.get(table["id"])
        ordered = sorted(by_table.get(table["id"], []), key=lambda c: c["_order"])
        table["columns"] = [
            {k: v for k, v in column.items() if k != "_order"} for column in ordered
        ]
    readers = cypher.read_rows(
        "UNWIND $rows AS table_id\n"
        "MATCH (t:Table) WHERE t.id = table_id\n"
        f"MATCH (m:Metric)-[:{graph_schema.READS}]->(t)\n"
        "RETURN m.name AS name",
        kept,
    )
    return {
        "tables": sorted(tables, key=lambda t: (t["name"], t["id"])),
        "metrics": sorted({row["name"] for row in [*hit_metrics, *readers]}),
        "attribute_dimensions": {
            row["attribute_id"]: row[_DIMENSION]
            for row in attribute_columns
            if row[_DIMENSION] is not None
        },
        "terms": [
            {
                "id": row["id"],
                "name": row["name"],
                "description": row["description"],
                "synonyms": list(row["synonyms"] or []),
            }
            for row in terms
        ],
    }


def fetch_reporting_dates() -> dict[str, str]:
    """The date the metrics of each dataset of the served build are reported
    by, as a query of the dataset names it, for those with one."""
    return {
        row["dataset"]: row["date"]
        for row in cypher.read(
            "MATCH (t:Table)\n"
            "WHERE t.semantic_model IS NOT NULL AND t.reported_by IS NOT NULL\n"
            "RETURN t.semantic_model AS dataset, t.reported_by AS date"
        )
    }


def fetch_column_dimensions(
    columns: Sequence[tuple[str | None, str, str]],
) -> dict[tuple[str | None, str, str], str]:
    """The field over each column ``(schema, table, column)`` that has one
    in the served build, ``<dataset>.<column>``, matched by exact name; a
    ``None`` schema matches any."""
    wanted = sorted(
        {(schema or "", table, column) for schema, table, column in columns}
    )
    found: dict[tuple[str | None, str, str], str] = {}
    rows = cypher.read_rows(
        "UNWIND $rows AS row\n"
        "MATCH (t:Table) WHERE t.name = row[1]\n"
        "MATCH (t)-[:CONTAINS]->(c:Column) WHERE c.name = row[2]\n"
        "MATCH (s:Schema)-[:CONTAINS]->(t)\n"
        f"WITH row, s, c WHERE c.{_DIMENSION} IS NOT NULL\n"
        "  AND (row[0] = '' OR s.name = row[0])\n"
        f"RETURN row[0] AS schema_name, row[1] AS table_name, row[2] AS column_name,\n"
        f"  c.{_DIMENSION} AS {_DIMENSION}, c.id AS id\n"
        "ORDER BY id",
        [list(key) for key in wanted],
    )
    for row in rows:
        key = (row["schema_name"] or None, row["table_name"], row["column_name"])
        found.setdefault(key, row[_DIMENSION])
    return found


_METRIC_ROW = (
    "RETURN DISTINCT m.id AS id, m.name AS name, m.label AS label,\n"
    "  m.description AS description, m.type AS type, m.origin AS origin"
)


def fetch_term_metrics(term_id: str) -> dict[str, list[dict[str, Any]]]:
    """What the semantic project serves over the tables that represent Term
    ``term_id``: ``metrics``, each that reads one of them or one of their
    columns (``id``, ``name``, ``label``, ``description``, ``type``,
    ``origin``), by name; and ``dimensions``, each column of them with a
    field (``column_id``, ``column_name``, ``table_id``, ``table_name``,
    ``dimension``), by field. Both empty for an unknown Term."""
    table_ids = sorted(
        row["id"]
        for row in cypher.read(
            "MATCH (term:Term {id: $term_id})\n"
            "MATCH (t:Table)-[:REPRESENTS]->(term)\n"
            "RETURN t.id AS id",
            term_id=term_id,
        )
    )
    columns = cypher.read_rows(
        "UNWIND $rows AS table_id\n"
        "MATCH (t:Table) WHERE t.id = table_id\n"
        "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        "RETURN c.id AS column_id, c.name AS column_name, t.id AS table_id,\n"
        f"  t.name AS table_name, c.{_DIMENSION} AS {_DIMENSION}",
        table_ids,
    )
    metrics = {
        row["id"]: row
        for row in cypher.read_rows(
            "UNWIND $rows AS table_id\n"
            "MATCH (t:Table) WHERE t.id = table_id\n"
            f"MATCH (m:Metric)-[:{graph_schema.READS}]->(t)\n{_METRIC_ROW}",
            table_ids,
        )
    }
    metrics.update(
        (row["id"], row)
        for row in cypher.read_rows(
            "UNWIND $rows AS column_id\n"
            "MATCH (c:Column) WHERE c.id = column_id\n"
            f"MATCH (m:Metric)-[:{graph_schema.READS}]->(c)\n{_METRIC_ROW}",
            sorted(row["column_id"] for row in columns),
        )
    )
    return {
        "metrics": sorted(metrics.values(), key=lambda row: (row["name"], row["id"])),
        "dimensions": sorted(
            (row for row in columns if row[_DIMENSION] is not None),
            key=lambda row: (row[_DIMENSION], row["column_id"]),
        ),
    }


def fetch_metric_counts(term_ids: Sequence[str]) -> list[dict[str, Any]]:
    """``[{term_id, count}]`` by Term id: how many metrics read a table that
    represents the Term, or one of its columns. A Term none reads is left
    out."""
    reads = cypher.read_rows(
        "UNWIND $rows AS term_id\n"
        "MATCH (term:Term) WHERE term.id = term_id\n"
        "MATCH (t:Table)-[:REPRESENTS]->(term)\n"
        f"MATCH (m:Metric)-[:{graph_schema.READS}]->(t)\n"
        "RETURN term_id, m.id AS metric",
        list(dict.fromkeys(term_ids)),
    ) + cypher.read_rows(
        "UNWIND $rows AS term_id\n"
        "MATCH (term:Term) WHERE term.id = term_id\n"
        "MATCH (t:Table)-[:REPRESENTS]->(term)\n"
        "MATCH (t)-[:CONTAINS]->(c:Column)\n"
        f"MATCH (m:Metric)-[:{graph_schema.READS}]->(c)\n"
        "RETURN term_id, m.id AS metric",
        list(dict.fromkeys(term_ids)),
    )
    found: dict[str, set[str]] = {}
    for row in reads:
        found.setdefault(row["term_id"], set()).add(row["metric"])
    return [
        {"term_id": term_id, "count": len(metrics)}
        for term_id, metrics in sorted(found.items())
    ]


def name_forms(name: str) -> set[str]:
    """``name`` without case and with single spaces, and its singular as an
    English plural ends."""
    folded = " ".join(str(name or "").casefold().split())
    found = {folded}
    if folded.endswith("ies"):
        found.add(folded[:-3] + "y")
    elif folded.endswith("es"):
        found |= {folded[:-2], folded[:-1]}
    elif folded.endswith("s"):
        found.add(folded[:-1])
    return found - {""}


def fetch_counting(counted: str, models: Sequence[str]) -> dict[str, Any]:
    """What a count is checked by (HWORKS-3942): ``terms``, the Terms whose
    name or a synonym is ``counted`` or its singular, case aside, none a
    person rejected, each with ``id`` and ``name``; ``broader``, the ids of the Terms they are a kind
    of, by ``IS_A`` none rejected, any number of steps up; and ``models``,
    by the name of each of the semantic ``models``, the Terms its table
    represents, each with ``id``, ``name`` and ``synonyms``. A model is a
    dataset of the served build."""
    wanted = name_forms(counted)
    terms = [
        {"id": row["id"], "name": row["name"]}
        for row in cypher.read(
            "MATCH (n:Term)\n"
            f"WITH n WHERE coalesce(n.state, '{EXTRACTED}') <> $rejected\n"
            "RETURN n.id AS id, n.name AS name, n.synonyms AS synonyms\n"
            "ORDER BY id",
            rejected=REJECTED,
        )
        if any(
            wanted & name_forms(name)
            for name in [row["name"], *(row["synonyms"] or [])]
        )
    ]
    broader: set[str] = set()
    step = {term["id"] for term in terms}
    while step:
        step = {
            row["id"]
            for row in cypher.read_rows(
                "UNWIND $rows AS term_id\n"
                "MATCH (a:Term) WHERE a.id = term_id\n"
                f"MATCH (a)-[r:{graph_schema.IS_A}]->(b:Term)\n"
                f"WITH r, b WHERE coalesce(r.state, '{EXTRACTED}') <> $rejected\n"
                "RETURN b.id AS id",
                sorted(step),
                rejected=REJECTED,
            )
        } - broader
        broader |= step
    represented: dict[str, list[dict[str, Any]]] = {model: [] for model in models}
    for row in cypher.read_rows(
        "UNWIND $rows AS model\n"
        "MATCH (t:Table) WHERE t.semantic_model = model\n"
        f"MATCH (t)-[:{graph_schema.REPRESENTS}]->(m:Term)\n"
        "RETURN model, m.id AS id, m.name AS name, m.synonyms AS synonyms\n"
        "ORDER BY model, id",
        sorted(set(models)),
    ):
        represented[row["model"]].append(
            {
                "id": row["id"],
                "name": row["name"],
                "synonyms": list(row["synonyms"] or []),
            }
        )
    return {"terms": terms, "broader": broader, "models": represented}
