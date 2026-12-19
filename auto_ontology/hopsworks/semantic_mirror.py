# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph mirrors the build the semantic layer serves, by reference
(plan D41).

:func:`mirror` reads the catalog of the one build the gateway serves, and
from that build's artifact which feature group each dataset reads
(``relations``) and which file declares each field (``fragments``); it
writes from these alone, so that two builds are never mixed:
``Table.semantic_model``, the dataset over a feature group;
``Column.dimension``, the field ``<dataset>.<column>`` over a feature; and a
``Metric`` per metric, ``<table>.<field>`` of an aggregate calculation of a
dataset or a metric of a constellation, with the tables and columns it reads
(:func:`auto_ontology.dal.metrics.replace_semantic_mirror`). A build whose
catalog and relations have the digest the graph mirrors already only
becomes the build the graph records it mirrors: the build id moves whenever
any feature group of the project changes, with an identical catalog, and
chat checks a draft's values only against an answer of the recorded build.

It runs after a publication (:mod:`auto_ontology.hopsworks.semantic_publish`)
and in the app when the gateway serves another build
(:class:`SemanticWatch`), in either case as the process's Hopsworks login,
and writes one generation of the graph. Definitions a person wrote in
Hopsworks are mirrored the same way.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import sqlglot
import sqlglot.expressions as exp

from auto_ontology.dal.metrics import (
    MirroredMetric,
    advance_semantic_mirror,
    replace_semantic_mirror,
    semantic_mirror_state,
)
from auto_ontology.hopsworks.semantic_bridge import (
    aggregate_of,
    aggregated,
    canonical,
)
from auto_ontology.hopsworks.semantic_generate import GENERATED, NOTES, REPORTED_BY
from auto_ontology.hopsworks.semantic_project import (
    METRIC,
    Catalog,
    Project,
    Table,
    status_of,
)
from auto_ontology.hopsworks.semantic_sql import DIALECT
from auto_ontology.store import context, graph_schema, provenance
from auto_ontology.store.errors import LeaseHeldError
from auto_ontology.store.provenance import Source

logger = logging.getLogger(__name__)

#: Where the app keeps the definitions drafted in chat (plan D43).
DRAFTED = "models/drafted/"
#: Seconds between two of the app's looks at the served build.
WATCH_SECONDS = 60.0
#: A metric's type: one whose expression reads other metrics with ``AGG``,
#: or one that aggregates the rows.
DERIVED = "derived"
AGGREGATE = "aggregate"


def digest(catalog: Catalog, artifact: Mapping[str, Any]) -> str:
    """What the mirror reads of a build: its catalog, the feature group of
    each dataset, the date it is reported by and the file of each field."""
    document = {
        "tables": [asdict(table) for table in catalog.tables],
        "relations": artifact.get("relations") or {},
        "files": sorted(_declared(artifact).items()),
        "reported_by": _reported_by(artifact),
    }
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


@dataclass
class Definitions:
    """What one build defines, as the graph mirrors it."""

    #: Feature group id to the dataset over it.
    semantic_models: dict[int, str] = field(default_factory=dict)
    #: Feature group id to the date its dataset's metrics are reported by.
    reported_by: dict[int, str] = field(default_factory=dict)
    #: ``(feature group id, feature)`` to the field ``<dataset>.<column>``.
    dimensions: dict[tuple[int, str], str] = field(default_factory=dict)
    metrics: list[MirroredMetric] = field(default_factory=list)


def _origin(path: str | None) -> str:
    if path == GENERATED:
        return "generated"
    if (path or "").startswith(DRAFTED):
        return "drafted"
    return "authored"


def _fragments(artifact: Mapping[str, Any]) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """Each definition file of the build, by path, with what it declares."""
    fragments = artifact.get("fragments") or {}
    for fragment_path in sorted(fragments):
        try:
            fragment = json.loads(fragments[fragment_path])
        except (TypeError, ValueError):
            logger.warning("Fragment %s of the build does not parse", fragment_path)
            continue
        if isinstance(fragment, Mapping):
            yield str(fragment_path).removesuffix(".json"), fragment


def _reported_by(artifact: Mapping[str, Any]) -> dict[str, str]:
    """The date each dataset's metrics are reported by, as its ``meta``
    records it."""
    found: dict[str, str] = {}
    for _, fragment in _fragments(artifact):
        for dataset in fragment.get("datasets") or ():
            meta = dataset.get("meta") if isinstance(dataset, Mapping) else None
            notes = meta.get(NOTES) if isinstance(meta, Mapping) else None
            date = notes.get(REPORTED_BY) if isinstance(notes, Mapping) else None
            if date:
                found.setdefault(str(dataset.get("name")), str(date))
    return found


def _declared(artifact: Mapping[str, Any]) -> dict[str, str]:
    """The file each table and field is declared in, as ``<table>`` and
    ``<table>.<field>``, by the build's fragments; the first by path when
    two declare one."""
    found: dict[str, str] = {}
    for path, fragment in _fragments(artifact):
        for collection in ("datasets", "entities", "constellations"):
            for table in fragment.get(collection) or ():
                if not isinstance(table, Mapping) or not table.get("name"):
                    continue
                name = str(table["name"])
                if table.get("source") is not None or collection != "datasets":
                    found.setdefault(name, path)
                for kind in ("calculations", "metrics", "attributes"):
                    for declared in table.get(kind) or ():
                        if isinstance(declared, Mapping) and declared.get("name"):
                            found.setdefault(f"{name}.{declared['name']}", path)
    return found


def computation(table: Any, agg: Any, expr: Any) -> tuple[str, str, str]:
    """What an aggregate calculation of ``table`` computes, comparable
    across spellings of its row-level expression
    (:func:`~auto_ontology.hopsworks.semantic_bridge.canonical`)."""
    aggregation = str(agg or "").lower()
    return (
        str(table or "").lower(),
        "average" if aggregation == "avg" else aggregation,
        canonical(expr),
    )


def computed_metrics(catalog: Catalog) -> dict[tuple[str, str, str], str]:
    """Each metric of a dataset of ``catalog`` that is one aggregate over
    its rows (:func:`~auto_ontology.hopsworks.semantic_bridge.aggregate_of`),
    by its :func:`computation`, as ``<dataset>.<metric>``; the first by
    catalog order when two compute the same."""
    found: dict[tuple[str, str, str], str] = {}
    for table in catalog.tables:
        if table.type != "dataset":
            continue
        for metric in table.metrics():
            read = aggregate_of(metric.expr)
            if read is not None:
                found.setdefault(
                    computation(table.name, *read), f"{table.name}.{metric.name}"
                )
    return found


def _columns_read(expr: str | None) -> list[tuple[str | None, str]]:
    """``(qualifier, column)`` of each column ``expr`` names outside
    ``AGG``, the qualifier a relationship or a dataset of a constellation."""
    try:
        tree = sqlglot.parse_one(str(expr or ""), read=DIALECT)
    except (sqlglot.errors.SqlglotError, ValueError):
        return []
    return [
        (column.table or None, column.name)
        for column in tree.find_all(exp.Column)
        if column.find_ancestor(exp.Agg) is None
    ]


def definitions(catalog: Catalog, artifact: Mapping[str, Any]) -> Definitions:
    """What the build whose catalog is ``catalog`` and artifact
    ``artifact`` defines."""
    relations = artifact.get("relations") or {}
    declared = _declared(artifact)
    out = Definitions()
    groups: dict[str, int] = {}
    over: dict[int, list[tuple[bool, str]]] = {}
    for table in catalog.tables:
        relation = relations.get(table.name) if table.type == "dataset" else None
        group = (relation or {}).get("featureGroupId")
        if group is None:
            continue
        groups[table.name] = int(group)
        generated = declared.get(table.name) == GENERATED
        over.setdefault(int(group), []).append((not generated, table.name))
    out.semantic_models = {group: sorted(found)[0][1] for group, found in over.items()}
    dates = _reported_by(artifact)
    out.reported_by = {
        group: dates[name]
        for group, name in out.semantic_models.items()
        if name in dates
    }
    chosen = set(out.semantic_models.values())
    for table in catalog.tables:
        if table.name not in chosen:
            continue
        for column in table.fields:
            if column.kind == "column":
                out.dimensions[(groups[table.name], column.name)] = (
                    f"{table.name}.{column.name}"
                )
    resolved: dict[str, tuple[str, set[tuple[int, str | None]]]] = {}

    def resolve(
        table: Table, name: str, seen: frozenset[str] = frozenset()
    ) -> tuple[str, set[tuple[int, str | None]]]:
        """The fingerprint of the metric ``name`` of ``table`` and the
        feature groups and features it reads."""
        key = f"{table.name}.{name}"
        if key in resolved:
            return resolved[key]
        found = table.field(name)
        if found is None or key in seen:
            return hashlib.sha256(key.encode()).hexdigest(), set()
        reads: set[tuple[int, str | None]] = set()
        parts: list[Any] = [found.expr]
        own = groups.get(table.name)
        if own is not None:
            reads.add((own, None))
            parts.append({"feature_group": own})
        for qualifier, column in _columns_read(found.expr):
            group = own if qualifier is None else groups.get(qualifier)
            if group is not None:
                reads |= {(group, None), (group, column)}
                parts.append({"feature_group": group, "column": column})
        for metric in aggregated(found.expr):
            fingerprint, more = resolve(table, metric, seen | {key})
            reads |= more
            parts.append({"metric": metric, "fingerprint": fingerprint})
        fingerprint = hashlib.sha256(
            json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        resolved[key] = (fingerprint, reads)
        return resolved[key]

    for table in catalog.tables:
        if table.type not in ("dataset", "constellation"):
            continue
        for metric in table.fields:
            if metric.kind != METRIC:
                continue
            name = f"{table.name}.{metric.name}"
            fingerprint, reads = resolve(table, metric.name)
            out.metrics.append(
                MirroredMetric(
                    name=name,
                    label=metric.label or name,
                    description=metric.description,
                    type=DERIVED if aggregated(metric.expr) else AGGREGATE,
                    origin=_origin(declared.get(name)),
                    fingerprint=fingerprint,
                    reads=tuple(sorted(reads, key=lambda r: (r[0], r[1] or ""))),
                )
            )
    out.metrics.sort(key=lambda metric: metric.name)
    return out


class NotServedYet(Exception):
    """The gateway gave the catalog of another build than the one asked
    for: each of its processes keeps its view of a project for a session."""


def mirror(project: Project, build_id: int | None = None) -> list[str]:
    """Make the bound graph mirror the build ``project`` serves, as its
    caller; one report line. With ``build_id``, the build the caller was
    told is served, raises :class:`NotServedYet` for the catalog of another
    one: build ids name builds, and say nothing of their order.

    Writes nothing when no build is served, and only the build's id when
    its catalog and relations have the digest the graph mirrors already.
    Runs in the caller's binding, a job's or a write of the app, which makes
    what it writes one generation; the vectors of the metrics it changed are
    refreshed once that is accepted. Raises what the client and the graph
    raise.
    """
    catalog = project.catalog()
    build = catalog.build_id
    if build is None:
        return ["nothing to mirror: the semantic project serves no build"]
    if build_id is not None and build != build_id:
        raise NotServedYet(f"the gateway still answers from build {build}")
    artifact = project.artifact(build)
    found = digest(catalog, artifact)
    state = semantic_mirror_state()
    if state["digest"] == found:
        if state["build_id"] != build:
            advance_semantic_mirror(build)
        return [
            f"build {build} defines what build {state['build_id']} did: the graph "
            "mirrors it already"
        ]
    defined = definitions(catalog, artifact)
    with provenance.source(Source.SEMANTIC_LAYER, f"build {build}"):
        written = replace_semantic_mirror(
            build_id=build,
            digest=found,
            semantic_models=defined.semantic_models,
            reported_by=defined.reported_by,
            dimensions=defined.dimensions,
            metrics=defined.metrics,
        )
    refreshed = sorted({*written.changed, *written.removed})
    if refreshed:
        from auto_ontology.vectors import bound

        context.after_commit(lambda: bound.refresh({graph_schema.METRIC: refreshed}))
    return [
        f"mirrored build {build}: {len(defined.metrics)} metrics, "
        f"{len(defined.semantic_models)} datasets, "
        f"{len(defined.dimensions)} columns with a field; "
        f"{len(written.changed)} metrics written, {len(written.removed)} removed"
    ]


#: What the gateway answers while a project has no valid build.
NO_VALID_BUILD = "SEMANTIC_LAYER_NO_VALID_BUILD"
#: The issue of a build with no definitions, which the backend compiles when
#: a project is created, before its first file is saved.
EMPTY = "NO_DEFINITIONS"


def awaits_first_build(project: Project, error: BaseException) -> bool:
    """Whether ``error`` is the gateway's 409 for a project whose every build
    is the empty one: a project created and not yet given its models.
    ``False`` when the builds cannot be read."""
    if status_of(error) != 409 or getattr(error, "error_code", None) != NO_VALID_BUILD:
        return False
    try:
        builds = [project.build(build.id) for build in project.builds()]
    except Exception:
        logger.debug("Could not read the builds of the semantic project", exc_info=True)
        return False
    return all(
        build.status == "INVALID" and [issue.rule for issue in build.errors] == [EMPTY]
        for build in builds
    )


class SemanticWatch:
    """The app's look at the build the gateway serves, at most once every
    :data:`WATCH_SECONDS`: when it is not the one it saw last, the graph
    mirrors it in one write of ``write``. A project that has only the empty
    build it was created with (:func:`awaits_first_build`) is logged once,
    at info level, and so is a build that appears while a job holds the
    ontology's writer: the compile that published it mirrors it itself, and
    the next look finds it mirrored.

    ``open_project`` gives the system's semantic project, ``None`` before it
    exists; ``write`` binds a write of the app's graph for its block.
    """

    def __init__(
        self,
        open_project: Callable[[], Project | None],
        write: Callable[[], Any],
        *,
        seconds: float = WATCH_SECONDS,
    ) -> None:
        self._open = open_project
        self._write = write
        self._seconds = seconds
        self._seen: int | None = None
        self._project: Project | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._failing = False
        self._awaiting = False

    def check(self) -> list[str]:
        """One look; never raises: a failure is logged and the next look
        tries again."""
        try:
            if self._project is None:
                self._project = self._open()
            if self._project is None:
                return []
            build = self._project.serving_build()
            if build is None or build == self._seen:
                return []
            with self._write():
                report = mirror(self._project, build)
            self._seen = build
        except LeaseHeldError as held:
            logger.info(
                "Semantic layer: build %s waits for the writer: %s", build, held
            )
            return []
        except NotServedYet as behind:
            logger.info("Semantic layer: build %s waits: %s", build, behind)
            return []
        except Exception as error:
            if self._project is not None and awaits_first_build(self._project, error):
                if not self._awaiting:
                    logger.info(
                        "Semantic layer: the semantic project has no valid build "
                        "yet, only the empty one it was created with"
                    )
                self._awaiting = True
                return []
            # Logged once until a look succeeds: the semantic layer may be
            # off, or the project not created yet, for a long time.
            log = logger.debug if self._failing else logger.exception
            log("Could not mirror the served build of the semantic project")
            self._failing = True
            self._project = None
            return []
        self._failing = False
        self._awaiting = False
        for line in report:
            logger.info("Semantic layer: %s", line)
        return report

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name="semantic-watch", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop.wait(self._seconds):
            self.check()
