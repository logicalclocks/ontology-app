# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The check the named cases hold a read's plan to (:func:`.support.scans`),
on plans relate draws."""

from __future__ import annotations

import pytest
import relate

from auto_ontology.dal.tests.support import plan_scans


@pytest.fixture(scope="module")
def db() -> relate.Connection:
    found = relate.connect(":memory:")
    found.execute(
        "CREATE CONSTRAINT g IF NOT EXISTS FOR (n:Group) REQUIRE n.id IS UNIQUE"
    )
    found.execute(
        "UNWIND range(1, 20) AS i "
        "CREATE (:Group {id: 'g' + toString(i)})-[:HAS_MEMBER]->(:Account {i: i})"
    )
    yield found
    found.close()


def _plan(db: relate.Connection, query: str) -> list[str]:
    return plan_scans(
        db.execute(f"EXPLAIN {query}", {"id": "g1"}).consume().plan["root"]
    )


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (g:Group {id: $id})-[:HAS_MEMBER]->(a) RETURN a.i AS i",
        "MATCH (g:Group {id: $id}) MATCH (g)-[:HAS_MEMBER]->(a) RETURN a.i AS i",
        "MATCH (g:Group {id: $id}) CALL (g) { MATCH (g)-[:HAS_MEMBER]->(a) "
        "RETURN a.i AS i } RETURN i",
    ],
)
def test_a_walk_from_a_node_found_by_its_key_is_no_scan(
    db: relate.Connection, query: str
) -> None:
    assert _plan(db, query) == []


@pytest.mark.parametrize(
    "query",
    [
        "MATCH (g)-[:HAS_MEMBER]->(a) RETURN a.i AS i",
        "CALL () { MATCH (g)-[:HAS_MEMBER]->(a) RETURN a.i AS i } RETURN i",
        "MATCH (g:Group) RETURN g.id AS id",
    ],
)
def test_a_walk_of_every_relationship_or_node_is_a_scan(
    db: relate.Connection, query: str
) -> None:
    assert _plan(db, query)
