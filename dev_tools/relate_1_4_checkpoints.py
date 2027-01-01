# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Write two checkpoints as an older relate-db left them into
``auto_ontology/store/tests/fixtures/relate-<version>/``: what the upgrade of
a system built on it is tested on (:mod:`auto_ontology.store.upgrade`), for
1.4.0, and for 1.5.0, whose checkpoints later relates read as they are.

  graph/    the wwi order desk: the graph schema, the sales tables of the
            wwi example and the four Terms its system has
            (``auto_ontology/documents/tests/fixtures/wwi/expected.yaml``)
  vectors/  their vectors, in the tests' embedding space and made by their
            fake embedder, built for graph/

Each is a closed relate store with the ``publication.json`` the app built on
that relate published it with. Run it with that relate-db in place of the
locked version; it needs no database:

    uv run --with relate-db==1.4.0 python -m dev_tools.relate_1_4_checkpoints
    uv run --with relate-db==1.5.0 python -m dev_tools.relate_1_4_checkpoints 1.5.0

Run it again when ``GRAPH_MODEL`` or ``VECTORS_MODEL`` changes: the app
refuses a checkpoint of another model.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import relate

from auto_ontology.store import context, graph_schema, manifest
from auto_ontology.store.history import Head
from auto_ontology.vectors import reconcile, schema
from auto_ontology.vectors.store import VectorsStore
from auto_ontology.vectors.tests.support import SPACE, FakeEmbedder

ROOT = Path(__file__).resolve().parents[1]
WRITTEN_BY = sys.argv[1] if len(sys.argv) > 1 else "1.4.0"
OUTPUT = (
    ROOT / "auto_ontology" / "store" / "tests" / "fixtures" / f"relate-{WRITTEN_BY}"
)

SYSTEM = "wwi-order-desk"
PUBLISHER = "ingest#1@wwi-order-desk"
PUBLISHED_AT = datetime(2026, 11, 30, 9, 0, tzinfo=UTC)
#: The ids the two checkpoints were published under, each at generation 2,
#: after its first start.
GRAPH_ID = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
VECTORS_ID = "0f9e8d7c6b5a49382716051f2e3d4c5b"

#: The tables of the wwi example's data dictionary, with their columns, and
#: the Term the system has for each.
TABLES = {
    "sales_orders": (
        ("order_id", "customer_id", "salesperson_id", "order_date", "status"),
        "Sales Order",
        "One row per sales order: who ordered, when, who sold it and its status.",
        ["Order"],
    ),
    "sales_order_lines": (
        ("order_line_id", "order_id", "product_id", "quantity", "unit_price"),
        "Sales Order Line",
        "One row per product on a sales order.",
        None,
    ),
    "sales_customers": (
        ("customer_id", "customer_name", "credit_limit"),
        "Customer",
        "One row per customer.",
        None,
    ),
    "sales_products": (
        ("product_id", "product_name", "unit_price"),
        "Product",
        "One row per product the company sells.",
        ["Stock item"],
    ),
}


class _Writer:
    """An open relate store, as a binding uses a job's writer
    (:func:`auto_ontology.store.context.job`)."""

    def __init__(self, db: relate.Connection) -> None:
        self._db = db
        self._depth = 0
        self.lease = SimpleNamespace(holder=PUBLISHER, confirm=lambda: None)
        self.operation_id = "wwi-ingest"

    def execute(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return [dict(row) for row in self._db.execute(query, parameters)]

    @contextmanager
    def transaction(self) -> Iterator[None]:
        if self._depth == 0:
            self._db.autocommit = False
        self._depth += 1
        try:
            yield
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                self._db.rollback()
                self._db.autocommit = True
            raise
        self._depth -= 1
        if self._depth == 0:
            self._db.commit()
            self._db.autocommit = True


def _order_desk() -> None:
    """The wwi order desk, written into the bound graph."""
    from auto_ontology.dal.tests.builders import Ontology

    ontology = Ontology(prefix="wwi")
    database = ontology.database("wwi")
    sales = ontology.schema(database, "sales")
    for table, (columns, term, description, synonyms) in TABLES.items():
        table_id = ontology.table(sales, table)
        for column in columns:
            ontology.column(table_id, column)
        ontology.term(
            term, represents=[table_id], description=description, synonyms=synonyms
        )


def _publication(
    directory: Path,
    store: str,
    checkpoint_id: str,
    model: int,
    counts: manifest.Counts,
) -> str:
    """Write the manifest the app published ``directory`` with; returns its
    sha256."""
    return manifest.write(
        directory,
        manifest.Manifest(
            system=SYSTEM,
            store=store,
            checkpoint_id=checkpoint_id,
            generation=2,
            epoch=0,
            parent_id=f"{store}-first-start",
            operation_id="wwi-ingest",
            published_at=PUBLISHED_AT,
            publisher=PUBLISHER,
            model=model,
            relate_version=relate.__version__,
            store_format=manifest.store_format(directory),
            counts=counts,
            files=manifest.scan(directory),
        ),
    )


def write(output: Path = OUTPUT) -> None:
    if relate.__version__ != WRITTEN_BY:
        raise SystemExit(
            f"relate-db {relate.__version__} is installed; run this with "
            f"`uv run --with relate-db=={WRITTEN_BY}`"
        )
    with tempfile.TemporaryDirectory() as scratch:
        graph = Path(scratch) / "graph"
        db = relate.connect(str(graph))
        try:
            graph_schema.initialise(db)
            with context.job(_Writer(db), "ingest"):  # type: ignore[arg-type]
                _order_desk()
        finally:
            db.close()
        digest = _publication(
            graph, "graph", GRAPH_ID, graph_schema.GRAPH_MODEL, manifest.count(graph)
        )

        vectors = Path(scratch) / "vectors"
        db = relate.connect(str(vectors))
        reader = relate.connect(str(graph), read_only=True)
        try:
            schema.initialise(db)
            store = VectorsStore.on(_Writer(db))
            store.prepare(SPACE)
            with context.job(_Writer(reader), "embed"):  # type: ignore[arg-type]
                reconcile.reconcile(
                    store, FakeEmbedder(), SPACE, graph=Head(GRAPH_ID, 2, 0, digest)
                )
        finally:
            reader.close()
            db.close()
        _publication(
            vectors,
            "vectors",
            VECTORS_ID,
            schema.VECTORS_MODEL,
            manifest.count(vectors),
        )

        shutil.rmtree(output, ignore_errors=True)
        output.mkdir(parents=True)
        shutil.copytree(graph, output / "graph")
        shutil.copytree(vectors, output / "vectors")
    print(f"Wrote {output}")


if __name__ == "__main__":
    write()
