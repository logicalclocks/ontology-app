# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the lineage tests and their helper processes share."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import relate

from auto_ontology.store.files import FileStore, LocalFileStore
from auto_ontology.store.lineage import Lineage

if TYPE_CHECKING:
    from auto_ontology.store.history import Head
    from auto_ontology.store.serving import GraphService

SYSTEM = "sales-ontology"
MODEL = 1

#: Lease timings for tests that never wait for an expiry.
QUICK = {"poll_seconds": 0.05}
#: A lease that is not renewed and expires soon: its holder has "stalled".
STALLED = {"ttl_seconds": 2.0, "renew_seconds": 3600.0, "poll_seconds": 0.05}
#: A head check that never comes round in a test.
NO_HEAD_CHECK = 3600.0

#: Connections as the ``opened`` fixture records them: (directory name,
#: read-only, connection).
Opened = list[tuple[str, bool, relate.Connection]]

#: The graph and the vectors of the wwi order desk as relate-db 1.4.0 wrote
#: them, each a closed store with the ``publication.json`` it was published
#: with (``dev_tools/relate_1_4_checkpoints.py``).
RELATE_1_4 = Path(__file__).parent / "fixtures" / "relate-1.4.0"
#: The same as relate 1.5.0 wrote them, which later relates open as they are.
RELATE_1_5 = Path(__file__).parent / "fixtures" / "relate-1.5.0"


def lineage_at(
    root: Path, files: FileStore | None = None, system: str = SYSTEM
) -> Lineage:
    return Lineage(
        system=system, store="graph", files=files or LocalFileStore(root), model=MODEL
    )


def service_at(lineage: Lineage, base: Path, **options: Any) -> GraphService:
    """The app's graph service as the tests run it, not started: held as
    ``app``, and with no head check unless ``follow_seconds`` says so."""
    # Here, not at the top: the helper processes import this module too.
    from auto_ontology.store.serving import GraphService

    settings = {"follow_seconds": NO_HEAD_CHECK, **QUICK, **options}
    return GraphService(lineage, base, holder="app", **settings)


def schema(db: relate.Connection) -> None:
    db.execute(
        "CREATE CONSTRAINT table_id IF NOT EXISTS FOR (n:Table) REQUIRE n.id IS UNIQUE"
    )


def add_table(context: Any, name: str) -> None:
    context.execute("CREATE (:Table {id: $name, name: $name})", {"name": name})


def tables(path: Path) -> list[str]:
    """The names of the Table nodes in the closed store at ``path``."""
    db = relate.connect(str(path), read_only=True)
    try:
        return sorted(
            row["name"] for row in db.execute("MATCH (t:Table) RETURN t.name AS name")
        )
    finally:
        db.close()


def publish_as_written(
    lineage: Lineage,
    checkpoint: Path,
    scratch: Path,
    *,
    lease_name: str = "pipeline",
) -> Head:
    """Publish the closed store of ``checkpoint`` as the next generation of
    ``lineage``, as the relate named in its ``publication.json`` published it,
    with its counts. Nothing opens the store, which the installed relate may
    refuse to open read-only."""
    from auto_ontology.store import history, manifest
    from auto_ontology.store import lease as leases
    from auto_ontology.store.files import copy_tree
    from auto_ontology.store.publish import publish

    document, _ = manifest.read(checkpoint)
    candidate = scratch / document.checkpoint_id
    copy_tree(checkpoint, candidate)
    (candidate / manifest.MANIFEST_NAME).unlink()
    try:
        with (
            leases.held(lease_name, "written-by-an-older-relate", **QUICK) as lease,
            mock.patch.object(relate, "__version__", document.relate_version),
        ):
            return publish(
                lineage,
                lease,
                candidate,
                history.head(lineage.store),
                counts=document.counts,
                scratch=scratch,
                opened=True,
            )
    finally:
        shutil.rmtree(candidate, ignore_errors=True)


def opens_read_only(path: Path) -> bool:
    """Whether the installed relate opens the closed store at ``path``
    read-only."""
    try:
        relate.connect(str(path), read_only=True).close()
    except relate.OperationalError:
        return False
    return True


def wait_for(condition: Callable[[], bool], seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("the condition did not come true")
        time.sleep(0.02)


class Hooked:
    """A file store that calls ``before`` and ``after`` around one of the
    methods of the store it wraps, with the checkpoint id."""

    def __init__(
        self,
        inner: FileStore,
        method: str,
        before: Callable[[str], None] | None = None,
        after: Callable[[str], None] | None = None,
    ) -> None:
        self._inner = inner
        self._method = method
        self._before = before
        self._after = after
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._inner, name)
        if name != self._method:
            return target

        def hooked(*args: Any) -> Any:
            checkpoint_id = next(arg for arg in args if isinstance(arg, str))
            self.calls.append(checkpoint_id)
            if self._before is not None:
                self._before(checkpoint_id)
            result = target(*args)
            if self._after is not None:
                self._after(checkpoint_id)
            return result

        return hooked
