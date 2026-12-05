# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The documents, their passages and the scan ledger in the system's feature
groups (HWORKS-3942 plan D4).

Three online feature groups, version 1, named after the system's
feature-group stem (:func:`~auto_ontology.entities.aliases.group_stem`):

* ``<stem>_documents``: one row per file the job read, keyed by
  ``document_id`` (:func:`~auto_ontology.documents.model.document_id`);
* ``<stem>_passages``: one row per passage, keyed by ``passage_id``, with a
  cosine embedding index of ``ontology.yaml``'s dimension on ``embedding``;
* ``<stem>_document_pages``: the scan ledger, one row per page without a
  text layer, keyed by ``document_id`` and ``page``.

Each is created on its first write, as the entity alias groups are, and
written to the online store only (``storage="online"``), so a row removed
there is gone. A group with an embedding index keeps its online rows in the
vector database alone, where a string is analysed text: the passages are
read back with a filter on ``document_id``, a 32-hex key that is one token,
and searched with :meth:`DocumentStore.find_neighbors`; nothing filters on
another string. Passages are written in batches, each waited on until the
vector database counts it (:meth:`DocumentStore.write_passages`). The other
two groups are read with SQL on their online tables.

Takes the feature store as an object of the ``hopsworks`` client and imports
it only where a default needs it.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from typing import Any

from auto_ontology.documents.scan import PageRecord
from auto_ontology.entities.aliases import BATCH, group_stem
from auto_ontology.hopsworks.mount import DESCRIPTION_LIMIT

logger = logging.getLogger(__name__)

VERSION = 1
INGESTION_TIMEOUT_S = 600
#: Most passages written before the store waits for the vector database to
#: count them: rows sent back to back faster than OpenSearch indexes them
#: fill its memory.
PASSAGE_BATCH = 10_000
#: Seconds a batch may take to be counted before the write fails.
COUNT_TIMEOUT_S = 900
COUNT_POLL_S = 2.0
#: The backend's error code for a feature group it does not have.
_FEATURE_GROUP_NOT_FOUND = "270009"


@dataclass(frozen=True)
class DocumentRow:
    """A ``<stem>_documents`` row. ``status`` is ``read`` or ``failed``;
    ``source_hash`` is the content hash a sync's index gave for the file,
    ``""`` without one; ``split_version`` what its passages were made with
    (:func:`~auto_ontology.documents.sources.split_version`)."""

    document_id: str
    path: str
    name: str
    kinds: str
    format: str
    language: str
    content_hash: str
    source_hash: str
    size_bytes: int
    modified_at: datetime | None
    pages: int
    pages_without_text: int
    pages_scanned: int
    pages_failed: int
    passages: int
    status: str
    error: str
    split_version: int
    read_at: datetime | None


@dataclass(frozen=True)
class PassageRow:
    """A ``<stem>_passages`` row. ``page`` is 0 off a PDF, ``paragraph`` the
    offset of the block it starts in, ``content_hash`` the key of what was
    embedded, ``pii`` whether a personal identifier was taken out of
    ``text``."""

    passage_id: str
    document_id: str
    path: str
    name: str
    page: int
    heading: str
    sheet: str
    cell_range: str
    paragraph: int
    text: str
    language: str
    content_hash: str
    origin: str
    page_hash: str
    pii: bool
    embedding: tuple[float, ...] | None


@dataclass(frozen=True)
class Hit:
    """A passage a search found. ``distance`` is hsfs's: ``1 / _score - 1``
    of the vector database's score, 0 for the question's own text and the
    larger the farther (for the cosine index of these passages, ``(1 - cos)
    / (1 + cos)``)."""

    passage: PassageRow
    distance: float


#: Online ``varchar`` length of each string feature; a value is cut to it.
_STRINGS = {
    "document_id": 32,
    "passage_id": 32,
    "path": 1000,
    "name": 255,
    "kinds": 32,
    "format": 16,
    "language": 16,
    "content_hash": 64,
    "source_hash": 64,
    "status": 16,
    "error": 1000,
    "heading": 1000,
    "sheet": 255,
    "cell_range": 64,
    "text": 2000,
    "origin": 8,
    "page_hash": 64,
    "state": 16,
    "model": 255,
}
_TYPES = {
    "size_bytes": "bigint",
    "modified_at": "timestamp",
    "pages": "int",
    "pages_without_text": "int",
    "pages_scanned": "int",
    "pages_failed": "int",
    "passages": "int",
    "split_version": "int",
    "read_at": "timestamp",
    "page": "int",
    "paragraph": "int",
    "pii": "boolean",
    "embedding": "array<float>",
    "scanned_at": "timestamp",
    "characters": "int",
    "attempts": "int",
}
_INTS = {name for name, kind in _TYPES.items() if kind == "int"}
_TIMES = {name for name, kind in _TYPES.items() if kind == "timestamp"}

DOCUMENT_COLUMNS = tuple(f.name for f in fields(DocumentRow))
PASSAGE_COLUMNS = tuple(f.name for f in fields(PassageRow))
PAGE_COLUMNS = tuple(f.name for f in fields(PageRecord))


def features(feature: Callable[..., Any], names: Sequence[str]) -> list[Any]:
    """The features ``names``, built with ``feature`` (``hsfs.feature.Feature``)."""
    built = []
    for name in names:
        if name in _STRINGS:
            built.append(
                feature(name, type="string", online_type=f"varchar({_STRINGS[name]})")
            )
        else:
            built.append(feature(name, type=_TYPES[name]))
    return built


def _hsfs_feature(*args: Any, **kwargs: Any) -> Any:
    from hsfs.feature import Feature

    return Feature(*args, **kwargs)


def _hsfs_index(name: str, dimension: int) -> Any:
    from hsfs.embedding import EmbeddingIndex, SimilarityFunctionType

    index = EmbeddingIndex(index_name=name)
    index.add_embedding(
        "embedding", dimension, similarity_function_type=SimilarityFunctionType.COSINE
    )
    return index


def _hsfs_count(group: Any) -> int:
    """The rows the vector database holds for ``group``, through the client
    ``find_neighbors`` uses, which has no public count."""
    from hsfs.core.vector_db_client import VectorDbClient

    return int(VectorDbClient(group.select_all())._count(group))


def _cut(record: dict[str, Any]) -> dict[str, Any]:
    return {
        name: value[: _STRINGS[name]]
        if name in _STRINGS and isinstance(value, str)
        else value
        for name, value in record.items()
    }


def _frame(records: Sequence[dict[str, Any]], columns: Sequence[str]) -> Any:
    """``records`` as a pandas frame whose ``int`` features are ``int32``
    and timestamps timezone-aware, as the client checks them."""
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame([_cut(record) for record in records], columns=list(columns))
    for name in columns:
        if name in _INTS:
            frame[name] = frame[name].astype("int32")
        elif name in _TIMES:
            frame[name] = pd.to_datetime(frame[name], utc=True)
        elif name == "embedding":
            frame[name] = [np.asarray(v, dtype=np.float32) for v in frame[name]]
    return frame


def _records(frame: Any) -> list[dict[str, Any]]:
    if frame is None:
        return []
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def _time(value: Any) -> datetime | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    return None


def same_modified(stored: Any, listed: Any) -> bool:
    """Whether a documents row's ``modified_at`` is the modification time a
    listing gives, as the online ``timestamp`` column keeps it: whole
    seconds, the fraction cut (ClusterJ's ``packTimestamp2``), and a value
    without a zone in UTC. ``False`` when either is missing."""
    kept = _second(stored)
    return kept is not None and kept == _second(listed)


def _second(value: Any) -> datetime | None:
    moment = _time(value)
    return None if moment is None else moment.astimezone(UTC).replace(microsecond=0)


def _row(cls: type, record: dict[str, Any]) -> Any:
    values: dict[str, Any] = {}
    for item in fields(cls):
        value = record.get(item.name)
        if item.name in _TIMES:
            values[item.name] = _time(value)
        elif item.name in _INTS or item.name == "size_bytes":
            values[item.name] = int(value or 0)
        elif item.name == "pii":
            values[item.name] = bool(value)
        elif item.name == "embedding":
            values[item.name] = (
                None if value is None else tuple(float(x) for x in value) or None
            )
        else:
            values[item.name] = "" if value is None else str(value)
    return cls(**values)


def _record(row: Any) -> dict[str, Any]:
    return {item.name: getattr(row, item.name) for item in fields(row)}


def _not_found(error: Exception) -> bool:
    status = getattr(getattr(error, "response", None), "status_code", None)
    code = getattr(error, "error_code", None)
    return status in (400, 404) and str(code) == _FEATURE_GROUP_NOT_FOUND


class DocumentStore:
    """The documents, passages and scan ledger of the system whose slug is
    ``system`` and whose feature groups are named after ``prefix``, in
    ``feature_store``; ``dimension`` is the embedding's size.

    A group that does not exist reads as empty. Raises what the client
    raises for a failed read or write, and :class:`IngestionError` for rows
    Hopsworks reports failed or ignored.
    """

    def __init__(
        self,
        feature_store: Any,
        *,
        system: str,
        prefix: str,
        dimension: int,
        feature: Callable[..., Any] = _hsfs_feature,
        embedding_index: Callable[[str, int], Any] = _hsfs_index,
        passage_batch: int = PASSAGE_BATCH,
        count_vectors: Callable[[Any], int] = _hsfs_count,
        count_timeout: float = COUNT_TIMEOUT_S,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if passage_batch < 1:
            raise ValueError("passage_batch must be at least 1")
        self._feature_store = feature_store
        self._system = system
        stem = group_stem(prefix)
        self.names = {
            "documents": f"{stem}_documents",
            "passages": f"{stem}_passages",
            "pages": f"{stem}_document_pages",
        }
        self._dimension = dimension
        self._feature = feature
        self._index = embedding_index
        self._groups: dict[str, Any] = {}
        #: Kinds whose group this store made and has not inserted into yet:
        #: Hopsworks saves a group made by ``get_or_create_feature_group`` at
        #: its first insert, and until then hsfs cannot count its vectors (its
        #: embedding index has no column prefix).
        self._unsaved: set[str] = set()
        self._passage_batch = passage_batch
        self._count = count_vectors
        self._count_timeout = count_timeout
        self._sleep = sleep
        self._clock = clock
        #: Seconds spent waiting for the vector database to count the
        #: passages written.
        self.waited = 0.0

    # region Groups

    def _description(self, what: str) -> str:
        return f"{what} of ontology system {self._system}"[:DESCRIPTION_LIMIT]

    def _get(self, kind: str) -> Any | None:
        if kind in self._groups:
            return self._groups[kind]
        try:
            group = self._feature_store.get_feature_group(self.names[kind], VERSION)
        except Exception as error:
            if _not_found(error):
                return None
            raise
        if group is not None:
            self._groups[kind] = group
        return group

    def _create(self, kind: str) -> Any:
        group = self._get(kind)
        if group is not None:
            return group
        create: dict[str, Any] = {
            "documents": {
                "description": self._description(
                    "Documents: one row per file its documents job read"
                ),
                "primary_key": ["document_id"],
                "features": features(self._feature, DOCUMENT_COLUMNS),
            },
            "passages": {
                "description": self._description(
                    "Document passages: the embedded pieces of each document"
                ),
                "primary_key": ["passage_id"],
                "features": features(self._feature, PASSAGE_COLUMNS),
                "embedding_index": self._index(
                    f"{self.names['passages']}_{VERSION}", self._dimension
                ),
            },
            "pages": {
                "description": self._description(
                    "Document pages without a text layer and their scans"
                ),
                "primary_key": ["document_id", "page"],
                "features": features(self._feature, PAGE_COLUMNS),
            },
        }[kind]
        group = self._feature_store.get_or_create_feature_group(
            name=self.names[kind],
            version=VERSION,
            online_enabled=True,
            statistics_config=False,
            **create,
        )
        self._groups[kind] = group
        self._unsaved.add(kind)
        return group

    def _sql(self, kind: str, where: str = "") -> list[dict[str, Any]]:
        if self._get(kind) is None:
            return []
        columns = {
            "documents": DOCUMENT_COLUMNS,
            "pages": PAGE_COLUMNS,
        }[kind]
        frame = self._feature_store.sql(
            f"SELECT {', '.join(f'`{c}`' for c in columns)} "
            f"FROM `{self.names[kind]}_{VERSION}`{where}",
            dataframe_type="pandas",
            online=True,
        )
        return _records(frame)

    def _insert(
        self,
        kind: str,
        records: Sequence[dict[str, Any]],
        columns: Sequence[str],
        batch: int = BATCH,
        after: Callable[[Any, Sequence[dict[str, Any]]], None] | None = None,
    ) -> None:
        """Insert ``records`` online in batches of ``batch``, calling
        ``after(group, batch)`` once each is ingested."""
        if not records:
            return
        group = self._create(kind)
        for start in range(0, len(records), batch):
            part = records[start : start + batch]
            group.insert(
                _frame(part, columns),
                storage="online",
                write_options={
                    "wait_for_online_ingestion": True,
                    "online_ingestion_options": {"timeout": INGESTION_TIMEOUT_S},
                    "start_offline_materialization": False,
                },
            )
            ingestion = group.get_latest_online_ingestion()
            statuses = {result.status for result in (ingestion.results or [])}
            if statuses & {"FAILED", "IGNORED"}:
                raise IngestionError(
                    f"{group.name}: online ingestion {ingestion.id} ended "
                    f"{sorted(statuses)}"
                )
            self._unsaved.discard(kind)
            if after is not None:
                after(group, part)

    def _remove(self, kind: str, key: Sequence[str], values: Collection[Any]) -> int:
        group = self._get(kind)
        if group is None or not values:
            return 0
        listed = sorted(set(values))
        for start in range(0, len(listed), BATCH):
            batch = listed[start : start + BATCH]
            group.remove_rows(
                _frame(
                    [
                        dict(zip(key, v if len(key) > 1 else (v,), strict=True))
                        for v in batch
                    ],
                    key,
                ),
                storage="online",
                write_options={"wait_for_online_ingestion": True},
            )
        return len(listed)

    # endregion
    # region Documents

    def documents(self) -> dict[str, DocumentRow]:
        """Every documents row, by document id."""
        rows = [_row(DocumentRow, record) for record in self._sql("documents")]
        return {row.document_id: row for row in rows}

    def write_documents(self, rows: Sequence[DocumentRow]) -> None:
        self._insert("documents", [_record(row) for row in rows], DOCUMENT_COLUMNS)

    def delete_document(self, document_id: str) -> int:
        """Remove a document: its passages, its ledger rows and its row.
        Returns how many passages were removed."""
        removed = self.delete_passages(
            [row.passage_id for row in self.passages(document_id)]
        )
        self.delete_pages(document_id, [r.page for r in self.pages(document_id)])
        self._remove("documents", ("document_id",), [document_id])
        return removed

    # endregion
    # region Passages

    def passages(self, document_id: str) -> list[PassageRow]:
        """A document's passages, with their embeddings, from the vector
        database, which answers at most its result window of rows per
        document (OpenSearch's ``index.max_result_window``, 10,000 unless the
        cluster sets it)."""
        group = self._get("passages")
        if group is None:
            return []
        query = group.select_all().filter(
            group.get_feature("document_id") == document_id
        )
        frame = query.read(online=True, dataframe_type="pandas")
        return [_row(PassageRow, record) for record in _records(frame)]

    def write_passages(
        self, rows: Sequence[PassageRow], *, existing: Collection[str]
    ) -> int:
        """Upsert ``rows``, each with its embedding; returns how many.

        Writes at most ``passage_batch`` rows at a time, and after each batch
        waits until the vector database counts the rows of it whose ids are
        not in ``existing``, the ids of the rows' documents it holds already,
        which an upsert does not add; an id held and left out makes the wait
        run to its timeout. So the next batch never lands on a node still
        indexing the last. Raises :class:`IngestionError` when the count has
        not caught up within ``count_timeout`` seconds. Assumes nothing else
        writes or deletes the group's rows meanwhile, which the documents
        job's lease makes so.
        """
        missing = [row.passage_id for row in rows if not row.embedding]
        if missing:
            raise ValueError(f"passages without an embedding: {missing[:3]}")
        held = set(existing)
        group = self._create("passages") if rows else None
        counted = (
            [self._count(group)]
            if group is not None and "passages" not in self._unsaved
            else [0]
        )

        def caught_up(group: Any, part: Sequence[dict[str, Any]]) -> None:
            target = counted[0] + sum(r["passage_id"] not in held for r in part)
            held.update(r["passage_id"] for r in part)
            started = self._clock()
            have = self._count(group)
            while have < target:
                if self._clock() - started > self._count_timeout:
                    raise IngestionError(
                        f"{group.name}: the vector database counts {have} rows "
                        f"{self._count_timeout:.0f} s after a write that "
                        f"should make {target}"
                    )
                self._sleep(COUNT_POLL_S)
                have = self._count(group)
            self.waited += self._clock() - started
            counted[0] = have

        self._insert(
            "passages",
            [_record(row) for row in rows],
            PASSAGE_COLUMNS,
            batch=self._passage_batch,
            after=caught_up,
        )
        return len(rows)

    def delete_passages(self, passage_ids: Collection[str]) -> int:
        return self._remove("passages", ("passage_id",), passage_ids)

    def has_passages(self) -> bool:
        """Whether the passages group exists; a missing one is asked for
        again on the next call, since the documents job creates it."""
        return self._get("passages") is not None

    def passages_by_id(self, passage_ids: Collection[str]) -> list[PassageRow]:
        """The passages of ``passage_ids`` that are stored, in no order,
        read from the vector database with a filter on the ids, 32-hex keys
        it matches exactly."""
        group = self._get("passages")
        if group is None or not passage_ids:
            return []
        query = group.select_all().filter(
            group.get_feature("passage_id").isin(sorted(set(passage_ids)))
        )
        frame = query.read(online=True, dataframe_type="pandas")
        return [_row(PassageRow, record) for record in _records(frame)]

    def find_neighbors(
        self, vector: Sequence[float], k: int = 8, *, document_id: str | None = None
    ) -> list[Hit]:
        """The ``k`` passages nearest ``vector``, a question embedded as a
        query, nearest first (the smallest :attr:`Hit.distance`); with
        ``document_id``, only that document's. A filtered search may answer
        fewer than ``k``."""
        group = self._get("passages")
        if group is None:
            return []
        condition = (
            None
            if document_id is None
            else group.get_feature("document_id") == document_id
        )
        names = [feature.name for feature in group.features]
        hits = [
            Hit(
                _row(PassageRow, dict(zip(names, values, strict=False))),
                float(distance),
            )
            for distance, values in group.find_neighbors(
                list(vector), k=k, filter=condition
            )
        ]
        return sorted(hits, key=lambda hit: hit.distance)

    # endregion
    # region The scan ledger

    def pages(self, document_id: str | None = None) -> list[PageRecord]:
        """The ledger, or one document's, in page order."""
        if document_id is not None and not _is_key(document_id):
            raise ValueError(f"not a document id: {document_id!r}")
        where = "" if document_id is None else f" WHERE `document_id` = '{document_id}'"
        records = [_row(PageRecord, record) for record in self._sql("pages", where)]
        return sorted(records, key=lambda record: (record.document_id, record.page))

    def write_pages(self, records: Iterable[PageRecord]) -> None:
        self._insert("pages", [_record(record) for record in records], PAGE_COLUMNS)

    def delete_pages(self, document_id: str, pages: Collection[int]) -> int:
        return self._remove(
            "pages", ("document_id", "page"), [(document_id, page) for page in pages]
        )

    # endregion


def _is_key(value: str) -> bool:
    return len(value) == 32 and all(char in "0123456789abcdef" for char in value)


class IngestionError(RuntimeError):
    """Hopsworks reported rows of a batch failed or ignored."""
