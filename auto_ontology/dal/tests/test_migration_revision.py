# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The migration runner's steps, where their tables are stored, and that a run
is idempotent and resumable.

The steps are derived from the schema, so what can go wrong is their order and
their bookkeeping: a table created before a table it references, two steps
sharing an id (the second would never run), a run that redoes or skips work
after an interruption. The storage tests drive :class:`migrations.AppTablesDDL`
with doubles of the Hopsworks app, as a client and a cluster with and without
in-memory tables answer. The live tests drive :func:`migrations.migrate` with a
DDL double that records what it is asked to do, against the session's real
``schema_version`` table; every table already exists, so recording a create
step without running it is the truth. The prefixed tests run every step on
the database under the table prefix a Hopsworks app has, in a process of their
own (:mod:`~auto_ontology.dal.tests.prefixed_migration`).
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from auto_ontology.dal import migrations  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.schema_version import schema_state  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402


def test_step_ids_are_unique() -> None:
    ids = [step.id for step in migrations.steps()]
    assert len(ids) == len(set(ids))


def test_schema_version_comes_first() -> None:
    """Every later step is recorded in it, so it has to exist before them."""
    first = migrations.steps()[0]
    assert (first.kind, first.table) == ("create", s.schema_version.name)


def test_every_table_has_one_create_step() -> None:
    created = [step.table for step in migrations.steps() if step.kind == "create"]
    assert sorted(created) == sorted(s.METADATA.tables)


def test_a_table_is_created_after_every_table_it_references() -> None:
    """A create carries its foreign keys, which MySQL checks on the spot."""
    position = {
        step.table: index
        for index, step in enumerate(migrations.steps())
        if step.kind == "create"
    }
    for name, table in s.METADATA.tables.items():
        for foreign_key in table.foreign_keys:
            parent = foreign_key.column.table.name
            if parent != name:
                assert position[parent] < position[name], f"{name} before {parent}"


def test_every_string_column_states_its_character_set() -> None:
    """The project's online database on Hopsworks does not default to utf8mb4."""
    bare = re.compile(r"\b(VARCHAR\(\d+\)|MEDIUMTEXT|TEXT)(?! CHARACTER SET)")
    for step in migrations.steps():
        assert not bare.search(step.sql), step.id


def test_a_create_carries_the_tables_indexes() -> None:
    checkpoints = next(
        step for step in migrations.steps() if step.table == s.ontology_checkpoint.name
    )
    assert (
        "INDEX `ix_ontology_checkpoint_store_state` (`store`, `state`)"
        in checkpoints.sql
    )


def test_what_an_alteration_adds_stays_out_of_the_create() -> None:
    """A create's text is frozen: the alteration adds the column."""
    by_id = {step.id: step for step in migrations.steps()}
    create = by_id["create:job_lease"].sql
    alter = by_id["alter:job_lease:token"].sql
    assert "token" not in create
    assert "ADD COLUMN `token`" in alter


def test_the_chat_transcripts_have_no_table() -> None:
    """A conversation keeps its row; its messages and the questions'
    analytics are files (plan D50), and their steps went with the tables."""
    ids = {step.id for step in migrations.steps()}
    assert "create:conversations" in ids
    assert not ids & {
        "create:messages",
        "create:conversation_analytics",
        "alter:messages:sources",
    }
    assert not hasattr(s, "messages") and not hasattr(s, "conversation_analytics")


def test_the_sql_attribute_suggestions_have_no_table() -> None:
    """The cache of suggested SQL attribute descriptions went with the SQL
    attributes (plan revision 6), and its create step with it."""
    assert "create:sql_attribute_suggestion" not in {
        step.id for step in migrations.steps()
    }
    assert not hasattr(s, "sql_attribute_suggestion")


def test_the_dashboard_s_tiles_have_a_create_step_that_holds_no_result() -> None:
    """A tile's row is small, well under NDB's row cap: what its query
    returned is a file (:mod:`auto_ontology.infra.dashboard_files`)."""
    by_id = {step.id: step for step in migrations.steps()}
    create = by_id["create:dashboard_tiles"]
    assert (create.kind, create.table) == ("create", s.dashboard_tiles.name)
    for column in ("title", "query", "chart", "result_file", "refresh_error"):
        assert f"{column} " in create.sql, column
    assert "MEDIUMTEXT" not in create.sql
    assert "rows" not in {column.name for column in s.dashboard_tiles.columns}


def test_every_alteration_step_is_named_in_the_schema() -> None:
    """A column or constraint an alteration adds says so, or the create grows."""
    named = {
        item.info[s.ADDED_BY]
        for table in s.METADATA.tables.values()
        for item in (*table.columns, *table.constraints)
        if s.ADDED_BY in item.info
    }
    assert named == {step.id for step in migrations.ALTERATIONS}


# --------------------------------------------------------------------------
# Where a table is stored
# --------------------------------------------------------------------------


class _App:
    """The tables API of a Hopsworks app whose client takes ``in_memory``.

    ``table`` is what the cluster reports of a table once created.
    """

    def __init__(self, table: dict[str, Any] | None = None) -> None:
        self.table = {"in_memory": True, "on_disk": False} if table is None else table
        self.creates: list[tuple[str, str, bool]] = []
        self.alters: list[tuple[str, str]] = []
        self.reads: list[str] = []

    def create_table(self, name: str, definition: str, in_memory: bool = False) -> str:
        self.creates.append((name, definition, in_memory))
        return name

    def alter_table(self, name: str, alteration: str) -> None:
        self.alters.append((name, alteration))

    def get_table(self, name: str) -> dict[str, Any]:
        self.reads.append(name)
        return {"name": name, "created": True, **self.table}


class _OlderClientApp:
    """The same API in a client released before the option."""

    def __init__(self) -> None:
        self.creates: list[tuple[str, str]] = []

    def create_table(self, name: str, definition: str) -> str:
        self.creates.append((name, definition))
        return name


def _on_disk_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "on disk" in record.getMessage()
    ]


def test_the_app_asks_for_every_table_in_memory() -> None:
    app = _App()
    ddl = migrations.AppTablesDDL(app)
    creates = [step for step in migrations.steps() if step.kind == "create"]
    for step in creates:
        ddl.create_table(step.table, step.sql)
    assert app.creates == [(step.table, step.sql, True) for step in creates]


def test_no_step_names_an_engine_a_tablespace_or_a_storage() -> None:
    """The platform refuses a definition that does: the storage is asked for
    beside the definition, never in it."""
    chosen = re.compile(r"\b(ENGINE|TABLESPACE|STORAGE)\b", re.IGNORECASE)
    for step in migrations.steps():
        assert not chosen.search(step.sql), step.id


def test_an_alteration_goes_through_as_it_is() -> None:
    app = _App()
    migrations.AppTablesDDL(app).alter_table("t", "ADD COLUMN `c` INT NULL")
    assert app.alters == [("t", "ADD COLUMN `c` INT NULL")]


def test_an_older_client_gets_the_call_it_knows_and_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = _OlderClientApp()
    ddl = migrations.AppTablesDDL(app)
    with caplog.at_level(logging.WARNING, logger=migrations.logger.name):
        ddl.create_table("a", "id INT PRIMARY KEY")
        ddl.create_table("b", "id INT PRIMARY KEY")
    assert app.creates == [("a", "id INT PRIMARY KEY"), ("b", "id INT PRIMARY KEY")]
    assert len(_on_disk_warnings(caplog)) == 1


def test_an_older_cluster_is_reported_once(caplog: pytest.LogCaptureFixture) -> None:
    """It ignores the request and names no storage for the table it created."""
    app = _App(table={})
    ddl = migrations.AppTablesDDL(app)
    with caplog.at_level(logging.WARNING, logger=migrations.logger.name):
        ddl.create_table("a", "id INT PRIMARY KEY")
        ddl.create_table("b", "id INT PRIMARY KEY")
    assert [in_memory for _, _, in_memory in app.creates] == [True, True]
    assert app.reads == ["a"]
    assert len(_on_disk_warnings(caplog)) == 1


@pytest.mark.parametrize(
    "table",
    [
        {"in_memory": True, "on_disk": False},
        # Created on disk by an earlier version of the app, and left there.
        {"in_memory": False, "on_disk": True},
    ],
)
def test_a_cluster_that_names_the_storage_is_not_reported(
    table: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    ddl = migrations.AppTablesDDL(_App(table=table))
    with caplog.at_level(logging.WARNING, logger=migrations.logger.name):
        ddl.create_table("a", "id INT PRIMARY KEY")
    assert _on_disk_warnings(caplog) == []


def test_another_type_error_is_not_taken_for_an_older_client() -> None:
    class Broken(_App):
        def create_table(
            self, name: str, definition: str, in_memory: bool = False
        ) -> str:
            super().create_table(name, definition, in_memory)
            raise TypeError("unsupported operand type(s)")

    app = Broken()
    with pytest.raises(TypeError, match="unsupported operand"):
        migrations.AppTablesDDL(app).create_table("a", "id INT PRIMARY KEY")
    assert app.creates == [("a", "id INT PRIMARY KEY", True)]


def test_a_refused_create_is_not_retried_on_disk() -> None:
    """Only a client without the option falls back; an error of the cluster is
    the step's error."""

    class Refusing(_App):
        def create_table(
            self, name: str, definition: str, in_memory: bool = False
        ) -> str:
            super().create_table(name, definition, in_memory)
            raise RuntimeError("the database refused the definition")

    app = Refusing()
    with pytest.raises(RuntimeError, match="refused"):
        migrations.AppTablesDDL(app).create_table("a", "id INT PRIMARY KEY")
    assert app.creates == [("a", "id INT PRIMARY KEY", True)]


def test_a_failed_read_of_the_storage_does_not_fail_the_create(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Unreadable(_App):
        def get_table(self, name: str) -> dict[str, Any]:
            raise RuntimeError("no such endpoint")

    app = Unreadable()
    ddl = migrations.AppTablesDDL(app)
    with caplog.at_level(logging.WARNING, logger=migrations.logger.name):
        ddl.create_table("a", "id INT PRIMARY KEY")
    assert app.creates == [("a", "id INT PRIMARY KEY", True)]
    assert _on_disk_warnings(caplog) == []


def test_the_direct_ddl_creates_in_memory_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """NDB keeps a table in memory unless its statement names a tablespace."""
    statements: list[str] = []

    class _Connection:
        def execute(self, statement: Any) -> None:
            statements.append(str(statement))

    class _Engine:
        @contextmanager
        def begin(self) -> Iterator[_Connection]:
            yield _Connection()

    monkeypatch.setattr(migrations, "get_engine", lambda: _Engine())
    migrations.DirectDDL().create_table("t", "id INT PRIMARY KEY")
    assert statements == [
        "CREATE TABLE IF NOT EXISTS `t` (id INT PRIMARY KEY) "
        "ENGINE=ndbcluster DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin"
    ]


# --------------------------------------------------------------------------
# Against the session's store
# --------------------------------------------------------------------------


class RecordingDDL:
    """Records each create and alteration; refuses the one ``fail_on`` names."""

    def __init__(self, fail_on: migrations.Step | None = None) -> None:
        self.fail_on = fail_on
        self.calls: list[str] = []

    def _run(self, name: str, sql: str) -> None:
        if self.fail_on is not None and (name, sql) == (
            self.fail_on.table,
            self.fail_on.sql,
        ):
            raise RuntimeError(f"refused {self.fail_on.id}")
        self.calls.append(name)

    def create_table(self, name: str, definition: str) -> None:
        self._run(name, definition)

    def alter_table(self, name: str, alteration: str) -> None:
        self._run(name, alteration)


@pytest.fixture
def recorded_steps():
    """The session's ``schema_version``, put back whole however the test ends."""
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    yield
    migrations.migrate(RecordingDDL())
    assert schema_state().current


def _forget(steps: list[migrations.Step]) -> None:
    store().query_write(
        s.schema_version.delete().where(
            s.schema_version.c.step.in_([step.id for step in steps])
        )
    )


def test_migrate_is_idempotent(recorded_steps) -> None:
    ddl = RecordingDDL()
    assert migrations.migrate(ddl) == []
    assert ddl.calls == [s.schema_version.name]


def test_migrate_resumes_after_a_failure(recorded_steps) -> None:
    """The steps before the failure stay recorded; the next run starts at it."""
    # A step that names its columns adds none the session's tables have, so
    # it runs no DDL to refuse.
    tail = [step for step in migrations.steps() if not step.columns][-3:]
    _forget(tail)

    with pytest.raises(RuntimeError, match=tail[1].id):
        migrations.migrate(RecordingDDL(fail_on=tail[1]))
    recorded = migrations.applied_steps()
    assert tail[0].id in recorded
    assert {tail[1].id, tail[2].id}.isdisjoint(recorded)

    resumed = RecordingDDL()
    assert migrations.migrate(resumed) == [tail[1].id, tail[2].id]
    # A step that names its columns adds none the session's tables have.
    assert resumed.calls == [s.schema_version.name] + [
        step.table for step in tail[1:] if not step.columns
    ]


def test_schema_state_reports_a_step_not_yet_recorded(recorded_steps) -> None:
    last = migrations.steps()[-1]
    _forget([last])

    state = schema_state()
    assert not state.current
    assert state.missing == (last.id,)


# --------------------------------------------------------------------------
# Under a table prefix
# --------------------------------------------------------------------------

_REPOSITORY = Path(__file__).parents[3]


def _prefixed_tables() -> Iterator[str]:
    """A prefix as long as Hopsworks makes one (``app_<app>__``, 30 characters)
    that nothing else uses; its tables are dropped afterwards."""
    if not os.environ.get("MYSQL_USER"):
        pytest.skip("MYSQL_* not set")
    name = f"app_wwi_order_desk_{uuid.uuid4().hex[:9]}__"
    yield name
    tables = [
        row["name"]
        for row in store().query_read(
            "SELECT TABLE_NAME AS name FROM information_schema.TABLES "
            "WHERE TABLE_SCHEMA = DATABASE()"
        )
        if row["name"].startswith(name)
    ]
    if tables:
        store().query_write(
            f"DROP TABLE IF EXISTS {', '.join(f'`{table}`' for table in tables)}"
        )


@pytest.fixture
def prefix() -> Iterator[str]:
    yield from _prefixed_tables()


@pytest.fixture
def fresh_prefix() -> Iterator[str]:
    yield from _prefixed_tables()


def _migrate_prefixed(prefix: str, ddl: str, refused: str | None = None) -> Any:
    """:mod:`~auto_ontology.dal.tests.prefixed_migration` under ``prefix``."""
    done = subprocess.run(
        [sys.executable, "-m", "auto_ontology.dal.tests.prefixed_migration", ddl]
        + ([refused] if refused else []),
        env={**os.environ, "ONTOLOGY_TABLE_PREFIX": prefix},
        cwd=_REPOSITORY,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.parametrize("ddl", ["direct", "app"])
def test_a_new_system_runs_every_step_under_the_table_prefix(
    prefix: str, ddl: str
) -> None:
    """On Hopsworks every name holds the app's prefix, the constraints' too."""
    run = _migrate_prefixed(prefix, ddl)
    assert run["error"] is None
    assert run["applied"] == [step.id for step in migrations.steps()]
    assert "operation_id" in run["columns"]
    assert run["checks"] == [f"ck_{prefix}command_history_states"]


@pytest.mark.parametrize("ddl", ["direct", "app"])
def test_a_system_resumes_at_the_command_history_alteration_under_the_prefix(
    prefix: str, ddl: str
) -> None:
    """A system whose start created the command history's two tables and
    stopped at the alteration replaces the check its create made, and goes
    on with the steps after it."""
    stopped = _migrate_prefixed(prefix, ddl, refused=s.COMMAND_APPLYING_STEP)
    assert stopped["error"] == f"refused {s.COMMAND_APPLYING_STEP}"
    recorded = set(stopped["recorded"])
    assert {"create:command_history", "create:command_thread"} <= recorded
    assert s.COMMAND_APPLYING_STEP not in recorded
    assert stopped["checks"] == [f"ck_{prefix}command_history_state_value"]

    resumed = _migrate_prefixed(prefix, ddl)
    assert resumed["error"] is None
    ids = [step.id for step in migrations.steps()]
    assert resumed["applied"] == ids[ids.index(s.COMMAND_APPLYING_STEP) :]
    assert "operation_id" in resumed["columns"]
    assert resumed["checks"] == [f"ck_{prefix}command_history_states"]


def _from(step_id: str) -> list[str]:
    """The ids of the step ``step_id`` and of every step after it."""
    ids = [step.id for step in migrations.steps()]
    return ids[ids.index(step_id) :]


#: The columns of a pending deletion that the build before
#: :data:`~auto_ontology.dal.schema.DOCUMENT_DELETE_PENDING_STEP` lacked.
_PENDING_COLUMNS = {"delete_hold_by", "delete_hold_keeps", "delete_hold_file_id"}


def test_the_pending_deletion_columns_have_a_step_of_their_own() -> None:
    """The alteration the build before them recorded stays as it ran there."""
    steps = {step.id: step for step in migrations.ALTERATIONS}
    assert steps[s.DOCUMENT_DELETE_FILE_STEP].sql == (
        "ADD COLUMN `delete_file_id` BIGINT NULL, "
        "ADD COLUMN `delete_hold` VARCHAR(32) CHARACTER SET utf8mb4 "
        "COLLATE utf8mb4_bin NULL, "
        "ADD COLUMN `delete_held_at` DATETIME(6) NULL"
    )
    added = steps[s.DOCUMENT_DELETE_PENDING_STEP].sql
    assert all(f"ADD COLUMN `{column}`" in added for column in _PENDING_COLUMNS)
    ids = [step.id for step in migrations.ALTERATIONS]
    assert ids.index(s.DOCUMENT_DELETE_PENDING_STEP) > ids.index(
        s.DOCUMENT_DELETE_FILE_STEP
    )


@pytest.mark.parametrize("ddl", ["direct", "app"])
def test_a_system_migrated_before_the_pending_deletion_columns_gets_them(
    prefix: str, fresh_prefix: str, ddl: str
) -> None:
    """A system the build before them migrated recorded every step up to
    the one that adds the pending deletion's columns, whose requests do not
    read: the migrator applies that one step, and they read, in the shape a
    new system has."""
    before = _migrate_prefixed(prefix, ddl, refused=s.DOCUMENT_DELETE_PENDING_STEP)
    assert before["error"] == f"refused {s.DOCUMENT_DELETE_PENDING_STEP}"
    assert s.DOCUMENT_DELETE_FILE_STEP in before["recorded"]
    assert s.DOCUMENT_DELETE_PENDING_STEP not in before["recorded"]
    assert {"delete_file_id", "delete_hold", "delete_held_at"} <= set(
        before["requests_columns"]
    )
    assert not _PENDING_COLUMNS & set(before["requests_columns"])
    assert "delete_hold_by" in before["requests_error"]

    after = _migrate_prefixed(prefix, ddl)

    assert after["applied"] == _from(s.DOCUMENT_DELETE_PENDING_STEP)
    assert after["requests_error"] is None
    fresh = _migrate_prefixed(fresh_prefix, ddl)
    assert after["requests_columns"] == fresh["requests_columns"]
    assert set(fresh["requests_columns"]) == {
        column.name for column in s.document_requests.columns
    }


#: The three columns as the build pinned before added them, under
#: :data:`~auto_ontology.dal.schema.DOCUMENT_DELETE_FILE_STEP`.
_ADDED_BEFORE = (
    "ADD COLUMN `delete_hold_by` VARCHAR(64) CHARACTER SET utf8mb4 "
    "COLLATE utf8mb4_bin NULL, "
    "ADD COLUMN `delete_hold_keeps` VARCHAR(64) CHARACTER SET utf8mb4 "
    "COLLATE utf8mb4_bin NULL, "
    "ADD COLUMN `delete_hold_file_id` BIGINT NULL"
)


def _migrated_before(prefix: str, ddl: str, added: str = "") -> None:
    """A system migrated up to the step that adds the pending deletion's
    columns, the earlier one recorded, with ``added`` run on its requests'
    table as an earlier build ran it."""
    before = _migrate_prefixed(prefix, ddl, refused=s.DOCUMENT_DELETE_PENDING_STEP)
    assert before["error"] == f"refused {s.DOCUMENT_DELETE_PENDING_STEP}"
    assert s.DOCUMENT_DELETE_FILE_STEP in before["recorded"]
    if added:
        store().query_write(f"ALTER TABLE `{prefix}document_requests` {added}")


@pytest.mark.parametrize("ddl", ["direct", "app"])
def test_a_system_that_has_the_pending_deletion_columns_records_their_step(
    prefix: str, fresh_prefix: str, ddl: str
) -> None:
    """The build pinned before added the three columns under the earlier
    step: the migrator adds none, records the step, and the requests read,
    in the shape a new system has."""
    _migrated_before(prefix, ddl, _ADDED_BEFORE)

    after = _migrate_prefixed(prefix, ddl)

    assert (after["error"], after["applied"]) == (
        None,
        _from(s.DOCUMENT_DELETE_PENDING_STEP),
    )
    assert after["requests_error"] is None
    assert _migrate_prefixed(prefix, ddl)["applied"] == []
    fresh = _migrate_prefixed(fresh_prefix, ddl)
    assert after["requests_columns"] == fresh["requests_columns"]


def test_a_system_with_one_pending_deletion_column_gets_the_other_two(
    prefix: str, fresh_prefix: str
) -> None:
    _migrated_before(prefix, "direct", "ADD COLUMN `delete_hold_file_id` BIGINT NULL")

    after = _migrate_prefixed(prefix, "direct")

    assert (after["error"], after["applied"]) == (
        None,
        _from(s.DOCUMENT_DELETE_PENDING_STEP),
    )
    assert after["requests_error"] is None
    fresh = _migrate_prefixed(fresh_prefix, "direct")
    assert after["requests_columns"] == fresh["requests_columns"]


def test_a_pending_deletion_column_of_another_type_stops_the_migration(
    prefix: str,
) -> None:
    _migrated_before(prefix, "direct", "ADD COLUMN `delete_hold_by` BIGINT NULL")

    after = _migrate_prefixed(prefix, "direct")

    assert "document_requests.delete_hold_by is bigint" in after["error"]
    assert s.DOCUMENT_DELETE_PENDING_STEP not in after["recorded"]


def test_a_system_whose_draft_column_landed_unrecorded_records_its_step(
    prefix: str,
) -> None:
    """The run that added ``saved_at`` stopped before it recorded the step:
    the next one adds nothing and records it."""
    stopped = _migrate_prefixed(prefix, "direct", refused=s.METRIC_DRAFT_SAVED_STEP)
    assert stopped["error"] == f"refused {s.METRIC_DRAFT_SAVED_STEP}"
    store().query_write(
        f"ALTER TABLE `{prefix}metric_drafts` ADD COLUMN `saved_at` DATETIME(6) NULL"
    )

    after = _migrate_prefixed(prefix, "direct")

    assert (after["error"], after["applied"]) == (
        None,
        _from(s.METRIC_DRAFT_SAVED_STEP),
    )


def test_an_integer_s_display_width_is_not_another_type() -> None:
    assert migrations._type("bigint(20)") == migrations._type("BIGINT NULL")
    assert migrations._type("varchar(64)") == migrations._type(
        "VARCHAR(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NULL"
    )
