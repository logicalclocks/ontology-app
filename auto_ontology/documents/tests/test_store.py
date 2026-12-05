# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The documents store's calls against the fake feature store."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from auto_ontology.documents.model import document_id, passage_id
from auto_ontology.documents.scan import SCANNED, PageRecord
from auto_ontology.documents.store import (
    DocumentRow,
    DocumentStore,
    IngestionError,
    PassageRow,
    same_modified,
)
from auto_ontology.documents.tests.fakes import (
    Feature,
    FeatureStore,
    cosine,
    embedding,
    vector_count,
)

DOC = document_id("Resources/wwi/wwi_glossary.pdf")
OTHER = document_id("Resources/wwi/wwi_handbook.md")


def _index(name: str, dimension: int) -> dict:
    return {"name": name, "dimension": dimension, "similarity": "cosine"}


def _store(features: FeatureStore | None = None, **kwargs) -> DocumentStore:
    return DocumentStore(
        features or FeatureStore(),
        system="sales-ontology",
        prefix="sales_ontology",
        dimension=16,
        feature=Feature,
        embedding_index=_index,
        **{"count_vectors": vector_count, **kwargs},
    )


def _passage(document: str, location: str, text: str, **kwargs) -> PassageRow:
    values = {
        "passage_id": passage_id(document, location),
        "document_id": document,
        "path": "Resources/wwi/x",
        "name": "x",
        "page": 1,
        "heading": "Terms",
        "sheet": "",
        "cell_range": "",
        "paragraph": 0,
        "text": text,
        "language": "",
        "content_hash": "c" * 32,
        "origin": "text",
        "page_hash": "",
        "pii": False,
        "embedding": tuple(embedding(text)),
    }
    return PassageRow(**{**values, **kwargs})


def test_the_three_groups_are_named_after_the_stem_and_made_on_first_write() -> None:
    features = FeatureStore()
    store = _store(features)
    assert store.names == {
        "documents": "sales_ontology_documents",
        "passages": "sales_ontology_passages",
        "pages": "sales_ontology_document_pages",
    }
    assert store.documents() == {} and store.passages(DOC) == []
    assert store.pages() == [] and features.created == []

    store.write_passages(
        [_passage(DOC, "p1/b0/0", "A customer buys products.")], existing=()
    )
    (created,) = features.created
    assert created["name"] == "sales_ontology_passages"
    assert created["online_enabled"] is True
    assert created["primary_key"] == ["passage_id"]
    assert created["embedding_index"] == _index("sales_ontology_passages_1", 16)
    assert created["description"].endswith("of ontology system sales-ontology")
    online = {f.name: f.online_type for f in created["features"]}
    assert online["document_id"] == "varchar(32)"
    assert online["text"] == "varchar(2000)"


def test_the_group_a_first_write_makes_is_counted_only_after_its_insert() -> None:
    counted = []

    def count(group) -> int:
        counted.append(len(group.frame))
        return vector_count(group)

    store = _store(count_vectors=count)
    store.write_passages(
        [_passage(DOC, "p1/b0/0", "A customer buys products.")], existing=()
    )
    assert counted == [1]
    store.write_passages([_passage(DOC, "p1/b1/0", "An order has lines.")], existing=())
    assert counted == [1, 1, 2]


def test_a_group_whose_first_insert_failed_is_not_counted_on_the_next_write() -> None:
    features = FeatureStore()
    store = _store(features)
    rows = [_passage(DOC, "p1/b0/0", "A customer buys products.")]
    group = store._create("passages")
    insert = group.insert
    calls = []

    def failing_once(frame, **options) -> None:
        calls.append(len(frame))
        if len(calls) == 1:
            raise ConnectionError("the ingestion did not answer")
        insert(frame, **options)

    group.insert = failing_once
    with pytest.raises(ConnectionError):
        store.write_passages(rows, existing=())
    assert features.get_feature_group("sales_ontology_passages", 1) is None

    assert store.write_passages(rows, existing=()) == 1
    assert len(store.passages(DOC)) == 1


def test_passages_are_upserted_read_by_document_and_deleted() -> None:
    store = _store()
    first = _passage(DOC, "p1/b0/0", "A customer buys products.")
    store.write_passages(
        [first, _passage(OTHER, "p0/b1/0", "A backorder waits for stock.")],
        existing=(),
    )
    store.write_passages(
        [_passage(DOC, "p1/b0/0", "A customer buys gifts.")],
        existing=[first.passage_id],
    )
    (read,) = store.passages(DOC)
    assert (read.passage_id, read.text) == (first.passage_id, "A customer buys gifts.")
    assert read.embedding == pytest.approx(embedding("A customer buys gifts."))
    assert store.delete_passages([first.passage_id]) == 1
    assert store.passages(DOC) == []
    assert len(store.passages(OTHER)) == 1


def test_a_passage_without_its_vector_is_refused() -> None:
    with pytest.raises(ValueError, match="without an embedding"):
        _store().write_passages(
            [_passage(DOC, "p1/b0/0", "text", embedding=None)], existing=()
        )


def test_the_nearest_passages_come_with_their_place() -> None:
    store = _store()
    store.write_passages(
        [
            _passage(DOC, "p1/b0/0", "A customer buys products.", page=1),
            _passage(DOC, "p2/b0/0", "WWI: Wide World Importers.", page=2),
            _passage(OTHER, "p0/b1/0", "A customer places sales orders.", page=0),
        ],
        existing=(),
    )
    hits = store.find_neighbors(embedding("customer"), k=2)
    assert len(hits) == 2
    assert hits[0].distance <= hits[1].distance
    nearest = cosine(embedding("customer"), embedding(hits[0].passage.text))
    assert hits[0].distance == pytest.approx((1 - nearest) / (1 + nearest))
    assert all("customer" in hit.passage.text for hit in hits)
    (only,) = store.find_neighbors(embedding("customer"), k=5, document_id=OTHER)
    assert (only.passage.document_id, only.passage.page) == (OTHER, 0)


def _row(document: str, **kwargs) -> DocumentRow:
    values = {
        "document_id": document,
        "path": "Resources/wwi/wwi_glossary.pdf",
        "name": "wwi_glossary.pdf",
        "kinds": "glossary",
        "format": "pdf",
        "language": "en",
        "content_hash": "a" * 64,
        "source_hash": "",
        "size_bytes": 4483,
        "modified_at": datetime(2026, 12, 1, 12, tzinfo=UTC),
        "pages": 2,
        "pages_without_text": 0,
        "pages_scanned": 0,
        "pages_failed": 0,
        "passages": 3,
        "status": "read",
        "error": "",
        "split_version": 1,
        "read_at": datetime(2026, 12, 1, 13, tzinfo=UTC),
    }
    return DocumentRow(**{**values, **kwargs})


def test_documents_rows_and_the_ledger_read_back_as_written() -> None:
    store = _store()
    row = _row(DOC)
    store.write_documents([row])
    assert store.documents() == {DOC: row}
    records = [
        PageRecord(
            DOC,
            2,
            "h" * 64,
            SCANNED,
            "openai/gpt-5.4",
            datetime(2026, 12, 1, 14, tzinfo=UTC),
            120,
            1,
            "",
        ),
        PageRecord(OTHER, 1, "g" * 64),
    ]
    store.write_pages(records)
    assert store.pages(DOC) == records[:1]
    assert store.pages() == sorted(records, key=lambda r: (r.document_id, r.page))
    with pytest.raises(ValueError, match="not a document id"):
        store.pages("x' OR '1'='1")


def test_a_modification_time_kept_to_the_second_is_the_one_listed_in_milliseconds() -> (
    None
):
    listed = datetime(2026, 12, 2, 14, 5, 30, 657000, tzinfo=UTC)
    store = _store()
    store.write_documents([_row(DOC, modified_at=listed)])
    kept = store.documents()[DOC].modified_at
    assert kept == datetime(2026, 12, 2, 14, 5, 30, tzinfo=UTC)
    assert same_modified(kept, listed)
    for stored in (
        datetime(2026, 12, 2, 14, 5, 30),
        pd.Timestamp("2026-12-02 14:05:30"),
        pd.Timestamp("2026-12-02 15:05:30", tz="Europe/Stockholm"),
        "2026-12-02 14:05:30",
    ):
        assert same_modified(stored, listed), stored
    for stored in (
        datetime(2026, 12, 2, 14, 5, 31, tzinfo=UTC),
        datetime(2026, 12, 2, 14, 5, 29),
        datetime(2026, 12, 2, 15, 5, 30, tzinfo=UTC),
        None,
    ):
        assert not same_modified(stored, listed), stored
    assert not same_modified(kept, None)


def test_deleting_a_document_takes_its_passages_ledger_and_row() -> None:
    store = _store()
    store.write_documents(
        [_row(DOC), _row(OTHER, path="Resources/wwi/wwi_handbook.md")]
    )
    store.write_passages(
        [
            _passage(DOC, "p1/b0/0", "A customer buys products."),
            _passage(DOC, "p2/b0/0", "WWI: Wide World Importers."),
            _passage(OTHER, "p0/b1/0", "A backorder waits for stock."),
        ],
        existing=(),
    )
    store.write_pages([PageRecord(DOC, 2, "h" * 64), PageRecord(OTHER, 1, "g" * 64)])
    assert store.delete_document(DOC) == 2
    assert list(store.documents()) == [OTHER]
    assert store.passages(DOC) == [] and len(store.passages(OTHER)) == 1
    assert [r.document_id for r in store.pages()] == [OTHER]


def test_the_system_record_lists_the_groups_for_teardown(tmp_path) -> None:
    import yaml

    from auto_ontology.hopsworks.system_record import SystemRecord

    (tmp_path / "system.yaml").write_text("factory: {name: ontology}\n")
    record = SystemRecord(tmp_path)
    names = list(_store().names.values())
    record.documents_groups(names, 1)
    record.documents_groups(names, 1)
    document = yaml.safe_load((tmp_path / "system.yaml").read_text())
    assert document["documents"] == {
        "writes": [{"feature_group": name, "version": 1} for name in names]
    }


class _LaggingIndex:
    """A vector count that shows each insert only after two more polls, and
    a clock that moves only when slept."""

    def __init__(self) -> None:
        self.now = 0.0
        self.polls_left = 0
        self.shown = 0
        self.inserts: list[int] = []

    def count(self, group) -> int:
        if self.polls_left > 0:
            self.polls_left -= 1
            return self.shown
        self.shown = len(group.frame)
        return self.shown

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _paced(index: _LaggingIndex, **kwargs) -> DocumentStore:
    features = FeatureStore()
    store = _store(
        features,
        passage_batch=3,
        count_vectors=index.count,
        sleep=index.sleep,
        clock=lambda: index.now,
        **kwargs,
    )
    return store


def test_passages_are_written_in_batches_each_waited_on_until_counted() -> None:
    index = _LaggingIndex()
    store = _paced(index)
    rows = [_passage(DOC, f"p1/b{n}/0", f"Passage {n} of seven.") for n in range(7)]
    store.write_passages(rows[:1], existing=())
    group = store._get("passages")
    original = group.insert

    def insert(frame, **kwargs):
        index.inserts.append(len(frame))
        original(frame, **kwargs)
        index.polls_left = 2

    group.insert = insert
    store.write_passages(rows, existing=[rows[0].passage_id])
    assert index.inserts == [3, 3, 1]
    assert len(group.frame) == 7
    assert store.waited == pytest.approx(3 * 2 * 2.0)

    index.inserts.clear()
    store.write_passages(rows[:2], existing=[r.passage_id for r in rows])
    assert index.inserts == [2]


def test_a_batch_the_index_never_counts_fails_the_write() -> None:
    index = _LaggingIndex()
    store = _paced(index, count_timeout=10)
    store.write_passages([_passage(DOC, "p1/b0/0", "First.")], existing=())
    index.polls_left = 1000
    with pytest.raises(IngestionError, match="counts 1 rows 10 s after a write"):
        store.write_passages([_passage(DOC, "p1/b1/0", "Second.")], existing=())
