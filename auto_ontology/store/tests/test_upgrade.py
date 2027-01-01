# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A system built on relate 1.4.0: its head published again by the first
writer on the installed relate, before anything opens it read-only."""

from __future__ import annotations

import dataclasses
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import pytest
import relate

from auto_ontology.store import history, manifest, upgrade
from auto_ontology.store import lease as leases
from auto_ontology.store.errors import (
    LeaseHeldError,
    OutdatedCheckpointError,
    ServiceStoppedError,
)
from auto_ontology.store.files import CHECKPOINT_PREFIX, LocalFileStore
from auto_ontology.store.history import Head
from auto_ontology.store.graph_schema import GRAPH_MODEL
from auto_ontology.store.lineage import Lineage
from auto_ontology.store.restore import restore
from auto_ontology.store.tests import support
from auto_ontology.store.writer import first_start, writer
from auto_ontology.vectors.schema import VECTORS_MODEL

GRAPH = support.RELATE_1_4 / "graph"
WWI_TERMS = ["Customer", "Product", "Sales Order", "Sales Order Line"]


def _fixture() -> manifest.Manifest:
    return manifest.read(GRAPH)[0]


@pytest.fixture
def wwi(clean_history: None, tmp_path: Path) -> Lineage:
    """The wwi order desk's graph lineage at generation 1, published by the
    installed relate; its system and model are the fixture's."""
    document = _fixture()
    lineage = Lineage(
        system=document.system,
        store="graph",
        files=LocalFileStore(tmp_path / "root"),
        model=document.model,
    )
    first_start(lineage, tmp_path / "first", support.schema, **support.QUICK)
    return lineage


@pytest.fixture
def old(wwi: Lineage, tmp_path: Path) -> Head:
    """Generation 2 of ``wwi``: the graph relate 1.4.0 wrote."""
    return support.publish_as_written(wwi, GRAPH, tmp_path / "old")


def _directory(lineage: Lineage, head: Head) -> Path:
    return lineage.files.root / f"{CHECKPOINT_PREFIX}{head.id}"


def _terms(path: Path) -> list[str]:
    db = relate.connect(str(path), read_only=True)
    try:
        return sorted(
            row["name"] for row in db.execute("MATCH (t:Term) RETURN t.name AS name")
        )
    finally:
        db.close()


def _published_again(lineage: Lineage, head: Head, source: Head) -> None:
    """``head`` is ``source`` published again by the installed relate: the
    same counts, a checkpoint that opens read-only, ``source`` untouched."""
    document = manifest.verify(_directory(lineage, head), head.manifest_digest)
    assert document.relate_version == relate.__version__
    assert document.counts == _fixture().counts
    assert _terms(_directory(lineage, head)) == WWI_TERMS
    before = manifest.verify(_directory(lineage, source), source.manifest_digest)
    assert before.relate_version == "1.4.0"
    assert not support.opens_read_only(_directory(lineage, source))


def test_a_checkpoint_a_relate_before_1_5_0_wrote_is_outdated() -> None:
    document = _fixture()
    assert document.relate_version == "1.4.0"
    assert upgrade.outdated(document)
    assert upgrade.outdated(dataclasses.replace(document, relate_version="1.4.9"))
    assert not upgrade.outdated(dataclasses.replace(document, relate_version="1.5.0"))
    with mock.patch.object(relate, "__version__", "1.4.0"):
        assert not upgrade.outdated(document)

    with pytest.raises(
        OutdatedCheckpointError, match="Never open a checkpoint writable"
    ):
        upgrade.refuse(document)


@pytest.mark.parametrize(
    ("store", "model"), [("graph", GRAPH_MODEL), ("vectors", VECTORS_MODEL)]
)
def test_a_checkpoint_relate_1_5_0_wrote_opens_read_only_as_it_is(
    tmp_path: Path, store: str, model: int
) -> None:
    """A system built on relate 1.5.0 is served by the installed relate with
    no publishing again: every reader opens a checkpoint read-only, and none
    of its files may change."""
    source = support.RELATE_1_5 / store
    document, _ = manifest.read(source)
    assert document.relate_version == "1.5.0"
    manifest.check_known(document, model)
    assert not upgrade.outdated(document)
    copy = tmp_path / store
    shutil.copytree(source, copy)

    db = relate.connect(str(copy), read_only=True)
    try:
        counts = manifest.count_open(db)
    finally:
        db.close()

    assert counts == document.counts
    assert manifest.scan(copy) == document.files


def test_adopting_a_copy_renames_the_markers_and_keeps_the_data_files(
    tmp_path: Path,
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(GRAPH, copy)
    assert not support.opens_read_only(copy)

    upgrade.adopt(copy)

    assert support.opens_read_only(copy)
    before = {entry.name: entry for entry in _fixture().files}
    after = {entry.name: entry for entry in manifest.scan(copy)}
    renamed = {".cypherlite.lock", ".cypherlite.writer"}
    assert set(before) - set(after) == renamed | {f"wal/{name}" for name in renamed}
    assert set(after) - set(before) == {
        name.replace(".cypherlite.", ".relate.") for name in set(before) - set(after)
    }
    # relate's own manifest.json is written again, its statistics rounded anew.
    for name in set(before) & set(after) - {"manifest.json"}:
        assert after[name] == before[name], name


@pytest.mark.database
def test_the_app_publishes_a_head_relate_1_4_0_wrote_again_before_serving_it(
    wwi: Lineage, old: Head, tmp_path: Path
) -> None:
    service = support.service_at(wwi, tmp_path / "app")
    head = service.start()
    try:
        assert history.head("graph") == head
        assert head.position == (old.epoch, old.generation + 1)
        assert history.row(head.id)["parent_id"] == old.id
        _published_again(wwi, head, old)
        with service.reading() as view:
            found = view.read("MATCH (t:Term) RETURN t.name AS name")
        assert sorted(row["name"] for row in found) == WWI_TERMS
    finally:
        service.stop()

    with support.service_at(wwi, tmp_path / "app") as again:
        assert again.head == head


@pytest.mark.database
def test_an_app_waiting_for_a_job_serves_the_head_the_job_published_again(
    wwi: Lineage, old: Head, tmp_path: Path
) -> None:
    service = support.service_at(wwi, tmp_path / "app")
    with (
        writer(wwi, tmp_path / "job", holder="job", **support.QUICK) as job,
        ThreadPoolExecutor(1) as pool,
    ):
        assert job.outdated
        starting = pool.submit(service.start, wait_seconds=1.0)
        # Installed: the app has found the head outdated and waits for the lease.
        support.wait_for(lambda: (tmp_path / "app" / "accepted" / old.id).is_dir())
        published = job.publish()
        assert not job.outdated
        try:
            assert starting.result() == published
        finally:
            service.stop()

    assert history.head("graph") == published
    assert history.row(published.id)["parent_id"] == old.id
    _published_again(wwi, published, old)


@pytest.mark.database
def test_an_app_does_not_start_while_a_job_holds_the_lease_over_an_outdated_head(
    wwi: Lineage, old: Head, tmp_path: Path
) -> None:
    service = support.service_at(wwi, tmp_path / "app")
    with leases.held("pipeline", "job", **support.QUICK):
        with pytest.raises(LeaseHeldError):
            service.start(wait_seconds=0.2)
        assert history.head("graph") == old
        assert not [
            thread for thread in threading.enumerate() if "serving" in thread.name
        ]
        with pytest.raises(ServiceStoppedError):
            service.head

    try:
        assert service.start(wait_seconds=0.2).generation == old.generation + 1
    finally:
        service.stop()


@pytest.mark.database
def test_the_head_check_refuses_a_generation_an_older_relate_published(
    wwi: Lineage, old: Head, tmp_path: Path
) -> None:
    with support.service_at(wwi, tmp_path / "app") as service:
        served = service.head
        support.publish_as_written(wwi, GRAPH, tmp_path / "later")

        with pytest.raises(OutdatedCheckpointError):
            service.catch_up()
        assert service.head == served


@pytest.mark.database
def test_restoring_a_checkpoint_relate_1_4_0_wrote_publishes_it_readable(
    wwi: Lineage, old: Head, tmp_path: Path
) -> None:
    with support.service_at(wwi, tmp_path / "app") as service:
        upgraded = service.head
        restored = service.restore(old.id)

    assert restored.position == (upgraded.epoch + 1, upgraded.generation + 1)
    assert history.row(restored.id)["origin"].startswith(f"checkpoint {old.id}")
    _published_again(wwi, restored, old)

    from_directory = restore(wwi, GRAPH, tmp_path / "restore", **support.QUICK)
    assert from_directory.generation == restored.generation + 1
    document = manifest.verify(
        _directory(wwi, from_directory), from_directory.manifest_digest
    )
    assert document.relate_version == relate.__version__
    assert _terms(_directory(wwi, from_directory)) == WWI_TERMS


@pytest.mark.database
def test_a_reader_is_refused_a_head_relate_1_4_0_wrote_with_a_reason(
    wwi: Lineage, old: Head
) -> None:
    from auto_ontology.graph import reader

    with pytest.raises(OutdatedCheckpointError, match="published again"):
        reader.accepted(wwi.files.root)
    manifest.verify(_directory(wwi, old), old.manifest_digest)
