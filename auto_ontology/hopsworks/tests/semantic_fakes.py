# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fakes of the semantic layer side (plan D48): the wwi example's
schema as the ontology holds it after compile, a strong model that proposes
the wwi metrics, and a semantic project of the ``hopsworks`` client whose
gateway answers MetricFlow SQL over the served ``knowledge:`` YAML
(:class:`FakeSemanticProject`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sqlglot
import sqlglot.expressions as exp
import yaml

from auto_ontology.hopsworks import semantic_generate as g

C = g.SourceColumn


def _table(
    name: str,
    term: str,
    key: str,
    columns: list[g.SourceColumn],
    **more: Any,
) -> g.SourceTable:
    return g.SourceTable(
        name, 1, (C(key, "int"), *columns), primary_key=(key,), term=term, **more
    )


def wwi_schema() -> g.Schema:
    """The seven feature groups of the wwi example (spike S1, ``fgs.json``),
    with the column attributes compile gives them and the semantic foreign
    keys it finds."""
    return g.Schema(
        tables=(
            _table(
                "sales_orders",
                "Sales Order",
                "order_id",
                [
                    C("customer_id", "int"),
                    C("order_date", "date", "Order Date", "When it was ordered."),
                    C("salesperson", "string", "Salesperson"),
                    C("status", "string", "Status", samples=("Delivered",)),
                ],
            ),
            _table(
                "sales_order_lines",
                "Order Line",
                "order_line_id",
                [
                    C("order_id", "int"),
                    C("product_id", "int"),
                    C("quantity", "int", "Quantity"),
                    C("unit_price", "decimal(10,2)", "Unit Price"),
                ],
            ),
            _table(
                "sales_customers",
                "Customer",
                "customer_id",
                [
                    C("name", "string", "Customer Name"),
                    C("category", "string", "Category"),
                    C("city_id", "int"),
                    C("account_opened", "date", "Account Opened"),
                    C("credit_limit", "decimal(10,2)", "Credit Limit"),
                ],
            ),
            _table(
                "sales_cities",
                "City",
                "city_id",
                [
                    C("name", "string", "City Name"),
                    C("state_province_id", "int"),
                    C("population", "int", "Population"),
                ],
            ),
            _table(
                "sales_state_provinces",
                "State Province",
                "state_province_id",
                [
                    C("name", "string", "State Name"),
                    C("code", "string", "Code"),
                    C("country", "string", "Country"),
                    C("sales_territory", "string", "Sales Territory"),
                ],
            ),
            _table(
                "sales_products",
                "Product",
                "product_id",
                [
                    C("name", "string", "Product Name"),
                    C("category", "string", "Category"),
                    C("unit_price", "decimal(10,2)", "Unit Price"),
                    C("stock_on_hand", "int", "Stock On Hand"),
                ],
            ),
            _table(
                "sales_crm_accounts",
                "CRM Account",
                "account_id",
                [
                    C("company_name", "string", "Company Name"),
                    C("country", "string", "Country"),
                    C("account_manager", "string", "Account Manager"),
                ],
            ),
        ),
        joins=(
            g.Join("sales_order_lines", "order_id", "sales_orders", "order_id"),
            g.Join("sales_order_lines", "product_id", "sales_products", "product_id"),
            g.Join("sales_orders", "customer_id", "sales_customers", "customer_id"),
            g.Join("sales_customers", "city_id", "sales_cities", "city_id"),
            g.Join(
                "sales_cities",
                "state_province_id",
                "sales_state_provinces",
                "state_province_id",
            ),
        ),
    )


@dataclass
class FakeModel:
    """The strong model: a :class:`~auto_ontology.hopsworks.semantic_generate.TableProposal`
    per table by name, and one reply for the ratio and derived metrics."""

    tables: dict[str, g.TableProposal] = field(default_factory=dict)
    metrics: g.MetricProposals | None = None
    asked: list[str] = field(default_factory=list)

    def __call__(self, messages: list[Any], schema: type[Any]) -> Any:
        text = str(messages[-1].content)
        if schema is g.MetricProposals:
            self.asked.append("metrics")
            return self.metrics or g.MetricProposals(metrics=[])
        table = text.splitlines()[0].removeprefix("Table: ")
        self.asked.append(table)
        return self.tables.get(table) or g.TableProposal(
            measures=[], time=None, time_reason=None
        )


def measure(name: str, agg: str, expr: str, label: str = "") -> g.ProposedMeasure:
    return g.ProposedMeasure(
        name=name,
        label=label or name.replace("_", " ").capitalize(),
        description=f"The {agg} of {expr}.",
        agg=agg,
        expr=expr,
    )


def wwi_model() -> FakeModel:
    """What the strong model proposes for wwi: revenue and units on the
    order lines, and their average unit price."""
    return FakeModel(
        tables={
            "sales_order_lines": g.TableProposal(
                measures=[
                    measure("revenue", "sum", "quantity * unit_price", "Revenue"),
                    measure("units", "sum", "quantity", "Units"),
                ],
                time=None,
                time_reason=None,
            )
        },
        metrics=g.MetricProposals(
            metrics=[
                g.ProposedMetric(
                    name="average_unit_price",
                    label="Average unit price",
                    description="Revenue over units sold.",
                    kind="ratio",
                    numerator="sales_order_lines.revenue",
                    denominator="sales_order_lines.units",
                    expr=None,
                    metrics=[],
                )
            ]
        ),
    )


def build_graph(
    ontology: Any,
    schema: g.Schema,
    store: str,
    pii: Collection[tuple[str, str]] = (),
) -> dict[tuple[str, str], str]:
    """``schema`` in the bound graph as ingest and compile leave it, each
    table the feature group of id its position in ``schema`` and the
    ``(table, column)`` of ``pii`` tagged PII; the column ids by table and
    column."""
    from auto_ontology.dal.tags import PII_TAG_NAME, TARGET_COLUMN

    database = ontology.database(store)
    source = ontology.schema(database, "sales_mysql")
    columns: dict[tuple[str, str], str] = {}
    attributes: dict[tuple[str, str], str] = {}
    tag = None
    for position, table in enumerate(schema.tables, start=1):
        table_id = ontology.table(
            source,
            table.name,
            pk=list(table.primary_key),
            feature_group=table.name,
            feature_group_version=table.version,
            feature_group_id=position,
            feature_store=table.feature_store or store,
        )
        term = ontology.term(table.term or table.name, represents=[table_id])
        for ordinal, column in enumerate(table.columns, start=1):
            column_id = ontology.column(
                table_id,
                column.name,
                data_type=column.data_type,
                ordinal_position=ordinal,
                sample_values=json.dumps(list(column.samples))
                if column.samples
                else None,
            )
            columns[(table.name, column.name)] = column_id
            attributes[(table.name, column.name)] = ontology.attribute(
                column.label or f"{column.name} key",
                term_id=term,
                column_id=column_id,
                description=column.description,
            )
            if (table.name, column.name) in pii:
                tag = tag or ontology.tag(PII_TAG_NAME)
                ontology.label(tag, TARGET_COLUMN, column_id)
    for join in schema.joins:
        ontology.semantic_fk(
            columns[(join.table, join.column)],
            attributes[(join.target, join.target_column)],
        )
    return columns


# ---------------------------------------------------------------------------
# A semantic project of the hopsworks client
# ---------------------------------------------------------------------------


class FakeSemanticLayerError(Exception):
    """What the client raises for a refused request, with its status and the
    gateway's code."""

    def __init__(
        self,
        status_code: int,
        message: str = "",
        error_code: str | None = None,
        usr_msg: str | None = None,
    ) -> None:
        super().__init__(message or f"HTTP {status_code}")
        self.status_code = status_code
        self.error_code = error_code
        self.usr_msg = usr_msg


def engine_failure(message: str) -> FakeSemanticLayerError:
    """The gateway's answer to a query Trino failed, with Trino's
    ``message``."""
    return FakeSemanticLayerError(
        502, message, "SEMANTIC_LAYER_EXECUTION_FAILED", message
    )


def refused_query(message: str) -> FakeSemanticLayerError:
    """The gateway's answer to a statement it refuses as written."""
    return FakeSemanticLayerError(400, message, "SEMANTIC_LAYER_INVALID_QUERY")


class FakeBuildException(Exception):
    """The client's ``SemanticBuildException``: an INVALID or FAILED build."""

    def __init__(self, build: FakeBuild) -> None:
        super().__init__(f"build {build.id} is {build.status}")
        self.build = build
        self.issues = list(build.issues or [])


@dataclass
class FakeIssue:
    level: str
    rule: str
    message: str
    file: str | None = None
    element: str | None = None
    line: int | None = None
    column: int | None = None


@dataclass
class FakeBuild:
    id: int | None
    status: str
    issues: list[FakeIssue] | None = None
    error_count: int = 0
    warning_count: int = 0


@dataclass
class FakeFile:
    path: str
    etag: str | None = None
    content: str | None = None
    size: int | None = None


@dataclass
class FakeServing:
    build_id: int | None
    stale: bool = False
    session_seconds: int | None = None


@dataclass
class FakeQueryResult:
    rows: Any = None
    sql: str | None = None
    build_id: int | None = None
    stale: bool | None = None
    truncated: bool | None = None
    cache: str | None = None


def etag_of(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


#: ``files -> issues``: what the fake layer finds in a project's files.
Check = Callable[[Mapping[str, str]], list[FakeIssue]]


def no_issues(files: Mapping[str, str]) -> list[FakeIssue]:
    return []


def feature_groups(schema: g.Schema) -> dict[str, dict[str, Any]]:
    """The feature groups of ``schema`` as the fake layer reads them, by
    name: ``id``, the one :func:`build_graph` gives, and ``columns``, each
    feature's type."""
    return {
        table.name: {
            "id": position,
            "columns": {c.name: c.data_type for c in table.columns},
        }
        for position, table in enumerate(schema.tables, start=1)
    }


#: The gateway calls a member token may be sent with, which ``calls``
#: records with the token they were sent with.
GATEWAY = frozenset({"catalog", "sql", "query", "execute"})


class FakeSemanticProject:
    """A semantic project of the ``hopsworks`` client.

    It stores definition files with sha256 ETags, answers a validation and a
    compile with what its ``check`` makes of the files, keeps builds, serves
    the newest valid build in ``FOLLOW`` and the promoted one in ``PINNED``,
    and gives each valid build an artifact of format 3: the files as
    fragments and the feature group each dataset reads.

    Its gateway reads the served build's ``knowledge:`` YAML over
    ``feature_groups`` (:func:`feature_groups`) with :class:`FakeCatalog`:
    ``catalog`` lists its datasets and fields, ``sql`` compiles a MetricFlow
    SQL statement after checking each table, metric and field it names, and
    ``query`` and ``execute`` run it, answering rows from ``rows``. A call
    with ``as_member`` is refused with 401 unless the token is one of
    ``tokens`` (any, when ``tokens`` is ``None``); every gateway call is in
    ``calls`` with the token it was sent with, ``None`` for the process's
    login. Whether the semantic layer accepts a definition and what it
    compiles is the business of the compiler's tests and the loadtests.
    """

    def __init__(
        self,
        name: str = "wwi",
        *,
        check: Check = no_issues,
        mode: str = "FOLLOW",
        files: Mapping[str, str] | None = None,
        groups: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.id = 7
        self.project_id = 119
        self.name = name
        self.root_path = f"/Projects/p/Resources/ontology/{name}/semantic"
        self.deployment_mode = mode
        self.check = check
        self.files: dict[str, str] = dict(files or {})
        self.feature_groups = dict(groups or feature_groups(wwi_schema()))
        self.builds: list[FakeBuild] = []
        self.artifacts: dict[int, dict[str, Any]] = {}
        self.served: dict[int, dict[str, str]] = {}
        self.current_build_id: int | None = None
        self.calls: list[tuple[Any, ...]] = []
        #: The member tokens the gateway accepts; ``None`` accepts any.
        self.tokens: set[str] | None = None
        #: Hooks a test sets to change what the next call sees.
        self.before_save: Callable[[str], None] | None = None
        self.before_compile: Callable[[], None] | None = None
        self.compile_error: Exception | None = None
        #: Trino's message for a query of each metric it fails, by
        #: ``<table>.<metric>``.
        self.failing_metrics: dict[str, str] = {}
        #: ``statement -> Trino's message``, of one it fails as written.
        self.engine: Callable[[str], str | None] = lambda statement: None
        #: What every ``query`` and ``execute`` raises, as a gateway that
        #: does not answer.
        self.unanswered: Exception | None = None
        #: Looks at the served build that still see the one before it.
        self.served_after: int = 0
        #: How long the gateway says it keeps a caller's view of the project.
        self.session_seconds: int | None = None
        #: The build the gateway serves the caller of a token, ``None`` the
        #: process's login, when not the current one: it keeps each caller's
        #: view of the project for up to a minute.
        self.sessions: dict[str | None, int] = {}
        #: ``statement -> rows`` of a query.
        self.rows: Callable[[str], list[dict[str, Any]]] = one_row
        #: Refusals of the next ``sql`` calls, one message each, oldest first.
        self.sql_refusals: list[str] = []
        #: What ``execute`` says of a run beyond its rows: ``cache``, and
        #: ``truncated`` when the row cap cut them.
        self.answered: dict[str, Any] = {"cache": "miss"}
        #: The rows ``query_history`` gives.
        self.history: list[dict[str, Any]] = []
        #: Whether a compile of the files a kept build compiled reuses that
        #: build, as the control plane does by fingerprint: it is then
        #: listed newest under its old id.
        self.reuses = False
        self._compiled: dict[int, dict[str, str]] = {}
        self._next_build = 100

    # -- files --------------------------------------------------------------

    def list_files(self) -> list[FakeFile]:
        self.calls.append(("list_files",))
        return [
            FakeFile(path, etag_of(text), size=len(text.encode()))
            for path, text in sorted(self.files.items())
        ]

    def read_file(self, path: str) -> FakeFile:
        self.calls.append(("read_file", path))
        if path not in self.files:
            raise FakeSemanticLayerError(404, f"no file {path}")
        text = self.files[path]
        return FakeFile(path, etag_of(text), text, len(text.encode()))

    def save_file(self, path: str, content: str, etag: str | None = None) -> FakeFile:
        self.calls.append(("save_file", path, etag))
        if self.before_save is not None:
            hook, self.before_save = self.before_save, None
            hook(path)
        stored = self.files.get(path)
        if etag is None and stored is not None:
            raise FakeSemanticLayerError(412, f"{path} exists")
        if (
            etag is not None
            and etag != "*"
            and (stored is None or etag_of(stored) != etag)
        ):
            raise FakeSemanticLayerError(412, f"{path} changed")
        self.files[path] = content
        return FakeFile(path, etag_of(content), content, len(content.encode()))

    def delete_file(self, path: str, etag: str) -> None:
        self.calls.append(("delete_file", path, etag))
        stored = self.files.get(path)
        if stored is None or (etag != "*" and etag_of(stored) != etag):
            raise FakeSemanticLayerError(412, f"{path} changed")
        del self.files[path]

    def validate(self, files: Mapping[str, str | None] | None = None) -> FakeBuild:
        self.calls.append(("validate", sorted((files or {}).items())))
        laid = dict(self.files)
        for path, text in (files or {}).items():
            if text is None:
                laid.pop(path, None)
            else:
                laid[path] = text
        issues = self.check(laid)
        errors = sum(issue.level == "ERROR" for issue in issues)
        return FakeBuild(
            None,
            "INVALID" if errors else "VALID",
            issues,
            errors,
            len(issues) - errors,
        )

    # -- builds -------------------------------------------------------------

    def compile(self, wait: bool = True) -> FakeBuild:
        self.calls.append(("compile",))
        if self.before_compile is not None:
            hook, self.before_compile = self.before_compile, None
            hook()
        build = self._build()
        if self.compile_error is not None:
            error, self.compile_error = self.compile_error, None
            raise error
        if build.status != "VALID":
            raise FakeBuildException(build)
        return build

    def _build(self) -> FakeBuild:
        if self.reuses:
            same = next(
                (b for b in self.builds if self._compiled.get(b.id) == self.files),
                None,
            )
            if same is not None:
                self.builds.remove(same)
                self.builds.append(same)
                if same.status == "VALID" and self.deployment_mode == "FOLLOW":
                    self.current_build_id = same.id
                return same
        issues = self.check(self.files)
        errors = sum(issue.level == "ERROR" for issue in issues)
        build = FakeBuild(
            self._next_build, "INVALID" if errors else "VALID", issues, errors
        )
        self._next_build += 1
        self.builds.append(build)
        self._compiled[build.id] = dict(self.files)
        if build.status == "VALID":
            files = dict(self.files)
            self.served[build.id] = files
            catalog = FakeCatalog(files, self.feature_groups)
            self.artifacts[build.id] = {
                "formatVersion": 3,
                "fragments": {
                    f"{path}.json": json.dumps(knowledge)
                    for path, knowledge in catalog.knowledge.items()
                },
                "relations": catalog.relations(),
                "issues": [],
            }
            if self.deployment_mode == "FOLLOW":
                self.current_build_id = build.id
        return build

    def get_builds(self) -> list[FakeBuild]:
        self.calls.append(("get_builds",))
        return [
            FakeBuild(b.id, b.status, None, b.error_count, b.warning_count)
            for b in reversed(self.builds)
        ]

    def get_build(self, build_id: int) -> FakeBuild:
        return next(b for b in self.builds if b.id == build_id)

    def promote(self, build_id: int) -> FakeSemanticProject:
        self.calls.append(("promote", build_id))
        self.current_build_id = build_id
        return self

    def get_artifact(self, build_id: int | None = None) -> dict[str, Any]:
        self.calls.append(("get_artifact", build_id))
        found = build_id if build_id is not None else self.current_build_id
        if found not in self.artifacts:
            raise FakeSemanticLayerError(404, f"no artifact of build {found}")
        return self.artifacts[found]

    def query_history(self, limit: int = 100, **_: Any) -> list[dict[str, Any]]:
        self.calls.append(("query_history", limit))
        return list(self.history[:limit])

    # -- the gateway --------------------------------------------------------

    def serving(self) -> FakeServing:
        self.calls.append(("serving",))
        return FakeServing(self._looked_at(None), session_seconds=self.session_seconds)

    def _session(self, as_member: str | None) -> int | None:
        return self.sessions.get(as_member, self.current_build_id)

    def _looked_at(self, as_member: str | None) -> int | None:
        if self.served_after > 0:
            self.served_after -= 1
            older = [b.id for b in self.builds if b.status == "VALID"][:-1]
            return older[-1] if older else None
        return self._session(as_member)

    def fake_catalog(self, build: int | None = None) -> FakeCatalog:
        """The catalog of ``build``, or of the current one. Raises 409, as
        the gateway does, while no build is served."""
        files = self.served.get(build or self.current_build_id or -1)
        if files is None:
            raise FakeSemanticLayerError(
                409, "no valid build", "SEMANTIC_LAYER_NO_VALID_BUILD"
            )
        return FakeCatalog(files, self.feature_groups)

    def _gateway(self, call: str, as_member: str | None, *more: Any) -> None:
        self.calls.append((call, as_member, *more))
        if as_member is not None and self.tokens is not None:
            if as_member not in self.tokens:
                raise FakeSemanticLayerError(401, "the member token is refused")

    def catalog(
        self, table: str | None = None, as_member: str | None = None
    ) -> dict[str, Any]:
        self._gateway("catalog", as_member, *([table] if table else []))
        build = self._looked_at(as_member)
        answer = self.fake_catalog(build).answer()
        answer.update(buildId=build, stale=False)
        if table is not None:
            answer["tables"] = [t for t in answer["tables"] if t["name"] == table]
            if not answer["tables"]:
                raise FakeSemanticLayerError(
                    404, f"no table '{table}'", "SEMANTIC_LAYER_NOT_FOUND"
                )
        return answer

    def sql(
        self,
        sql: str | None = None,
        *,
        saved_query: str | None = None,
        as_member: str | None = None,
    ) -> str:
        self._gateway("sql", as_member, sql or saved_query)
        if self.sql_refusals:
            raise refused_query(self.sql_refusals.pop(0))
        statement = self._statement(sql, saved_query)
        refused = self.fake_catalog(self._session(as_member)).refuses(statement)
        if refused is not None:
            raise refused_query(refused)
        return compiled(statement)

    def _statement(self, sql: str | None, saved_query: str | None) -> str:
        if saved_query is None:
            return str(sql)
        files = self.served.get(self.current_build_id or -1) or {}
        text = files.get(f"models/saved/{saved_query}.sql")
        if text is None:
            raise refused_query(f"no saved query {saved_query}")
        return text.split("}}", 1)[1].strip()

    def _run(
        self, call: str, sql: str | None, saved_query: str | None, as_member: str | None
    ) -> tuple[str, list[dict[str, Any]]]:
        self._gateway(call, as_member, sql or saved_query)
        if self.unanswered is not None:
            raise self.unanswered
        statement = self._statement(sql, saved_query)
        catalog = self.fake_catalog(self._session(as_member))
        refused = catalog.refuses(statement)
        if refused is not None:
            raise refused_query(refused)
        for metric in catalog.metrics_read(statement):
            if metric in self.failing_metrics:
                raise engine_failure(self.failing_metrics[metric])
        failed = self.engine(statement)
        if failed is not None:
            raise engine_failure(failed)
        return statement, self.rows(statement)

    def query(
        self,
        sql: str | None = None,
        *,
        saved_query: str | None = None,
        cache: bool = True,
        dataframe_type: str = "default",
        as_member: str | None = None,
    ) -> list[dict[str, Any]]:
        return self._run("query", sql, saved_query, as_member)[1]

    def execute(
        self,
        sql: str | None = None,
        *,
        saved_query: str | None = None,
        cache: bool = True,
        dataframe_type: str = "default",
        as_member: str | None = None,
    ) -> FakeQueryResult:
        statement, rows = self._run("execute", sql, saved_query, as_member)
        said = {"truncated": False, **self.answered}
        return FakeQueryResult(
            rows=rows,
            sql=compiled(statement),
            build_id=self._session(as_member),
            stale=False,
            **said,
        )

    def gateway_calls(self) -> list[tuple[Any, ...]]:
        """The gateway calls made, each ``(call, token, ...)``."""
        return [call for call in self.calls if call[0] in GATEWAY]

    def serve(self, files: Mapping[str, str]) -> int:
        """Store ``files`` and compile them; the build's id, served in
        ``FOLLOW``."""
        self.files.update(files)
        build = self._build()
        assert build.id is not None and build.status == "VALID", build
        return build.id


def parsed(text: str) -> dict[str, Any]:
    return yaml.safe_load(text) or {}


def compiled(statement: str) -> str:
    """The SQL the fake gateway compiles ``statement`` to: the statement,
    marked, readable back by a test."""
    return f"/* compiled */ {statement}"


def one_row(statement: str) -> list[dict[str, Any]]:
    """One row of a statement: each column it selects, 1."""
    tree = sqlglot.parse_one(statement, read="trino")
    return [{column: 1 for column in tree.named_selects}]


# ---------------------------------------------------------------------------
# The gateway's view of a semantic project
# ---------------------------------------------------------------------------

#: The fixture of the generated wwi project the chat tests serve.
WWI_GENERATED = Path(__file__).with_name("fixtures") / "wwi_generated.yml"


def wwi_generated() -> str:
    return WWI_GENERATED.read_text(encoding="utf-8")


def _is_aggregate(expr: str) -> bool:
    try:
        tree = sqlglot.parse_one(expr, read="trino")
    except (sqlglot.errors.SqlglotError, ValueError):
        return False
    return tree.find(exp.AggFunc) is not None


def _window_orders(expr: str) -> list[str]:
    """What the windows of ``expr`` over a query's groups order by, as the
    compiler writes it; one an aggregate reads is over the table's rows."""
    return [
        ordered.this.sql(dialect="trino", identify=True)
        for window in sqlglot.parse_one(expr, read="trino").find_all(exp.Window)
        if window.args.get("order") and window.find_ancestor(exp.AggFunc) is None
        for ordered in window.args["order"].expressions
    ]


class FakeCatalog:
    """What a build of ``files``, ``knowledge:`` YAML over the feature groups
    ``groups``, serves: each dataset's columns, from its feature group,
    calculations and relationships."""

    def __init__(
        self, files: Mapping[str, str], groups: Mapping[str, Mapping[str, Any]]
    ) -> None:
        self.knowledge: dict[str, Any] = {}
        self.datasets: dict[str, dict[str, Any]] = {}
        self.groups = groups
        for path, text in sorted(files.items()):
            if not path.endswith((".yml", ".yaml")):
                continue
            document = yaml.safe_load(text) or {}
            knowledge = (
                document.get("knowledge") if isinstance(document, Mapping) else None
            )
            if not isinstance(knowledge, Mapping):
                continue
            self.knowledge[path] = knowledge
            for dataset in knowledge.get("datasets") or ():
                found = self.datasets.setdefault(
                    str(dataset["name"]),
                    {"group": None, "calculations": [], "relationships": []},
                )
                hopsworks = (dataset.get("meta") or {}).get("hopsworks") or {}
                source = str(dataset.get("source") or "")
                group = hopsworks.get("feature_group") or (
                    source.removeprefix("ref('").removesuffix("')") if source else None
                )
                if group:
                    found["group"] = group
                found["calculations"] += list(dataset.get("calculations") or ())
                found["relationships"] += list(dataset.get("relationships") or ())

    def columns(self, dataset: str) -> dict[str, str]:
        group = self.datasets.get(dataset, {}).get("group")
        return dict((self.groups.get(group) or {}).get("columns") or {})

    def _type_of(self, dataset: str, expr: str) -> str | None:
        """The type of a calculation that is one column of ``dataset``, or of
        a dataset one of its relationships reaches; ``None`` for any other,
        which MetricFlow may infer and this does not."""
        step, dot, column = expr.partition(".")
        if not dot:
            return self.columns(dataset).get(expr)
        target = next(
            (
                str(r["target"])
                for r in self.datasets[dataset]["relationships"]
                if r["name"] == step
            ),
            "",
        )
        return self.columns(target).get(column)

    def relations(self) -> dict[str, dict[str, Any]]:
        """Each dataset's feature group as an artifact names it."""
        found = {}
        for name, dataset in self.datasets.items():
            group = self.groups.get(dataset["group"] or "")
            if group is not None:
                found[name] = {
                    "catalog": "delta",
                    "schema": "ontmount_featurestore",
                    "table": f"{dataset['group']}_1",
                    "featureGroupId": group["id"],
                    "columns": dict(group["columns"]),
                }
        return found

    def answer(self) -> dict[str, Any]:
        """The gateway's ``catalog`` answer."""
        tables = []
        for name, dataset in self.datasets.items():
            columns = self.columns(name)
            fields: list[dict[str, Any]] = [
                {"name": column, "kind": "column", "datatype": datatype}
                for column, datatype in columns.items()
            ]
            for calculation in dataset["calculations"]:
                expr = str(calculation.get("expr") or "")
                aggregate = _is_aggregate(expr)
                found: dict[str, Any] = {
                    "name": calculation["name"],
                    "kind": "metric" if aggregate else "calculation",
                    "expr": expr,
                }
                datatype = None if aggregate else self._type_of(name, expr)
                if datatype is not None:
                    found["datatype"] = datatype
                for key in ("label", "description"):
                    if calculation.get(key):
                        found[key] = calculation[key]
                if ordered := _window_orders(expr):
                    found["groupBy"] = ordered
                fields.append(found)
            fields += [
                {
                    "name": relationship["name"],
                    "kind": "relationship",
                    "target": relationship["target"],
                }
                for relationship in dataset["relationships"]
            ]
            tables.append({"name": name, "type": "dataset", "fields": fields})
        return {"tables": tables}

    def _catalog(self) -> Any:
        from auto_ontology.hopsworks.semantic_project import Catalog

        return Catalog.read(self.answer())

    def metrics_read(self, statement: str) -> list[str]:
        """The metrics ``statement`` reads with ``AGG``, as
        ``<table>.<metric>``."""
        tree = sqlglot.parse_one(statement, read="trino")
        tables = [table.name for table in tree.find_all(exp.Table)]
        table = tables[0] if tables else ""
        return [f"{table}.{node.this.name}" for node in tree.find_all(exp.Agg)]

    def refuses(self, statement: str) -> str | None:
        """Why the gateway refuses ``statement``, or ``None``: it reads one
        table of the build, ``AGG`` of that table's metrics, and fields of it
        or of the tables its relationships reach."""
        try:
            tree = sqlglot.parse_one(statement, read="trino")
        except (sqlglot.errors.SqlglotError, ValueError) as error:
            return f"the statement does not parse: {error}"
        catalog = self._catalog()
        tables = [table.name for table in tree.find_all(exp.Table)]
        if len(tables) != 1 or catalog.table(tables[0]) is None:
            return f"{', '.join(tables) or 'nothing'} is not a table of this semantic project"
        table = catalog.table(tables[0])
        metrics = {found.name for found in table.metrics()}
        for node in tree.find_all(exp.Agg):
            argument = node.this
            if not isinstance(argument, exp.Column) or argument.name not in metrics:
                return f"AGG({argument}) is not a metric of {table.name}"
        paths = {tuple(g.path) for g in catalog.group_bys(table.name)}
        for column in tree.find_all(exp.Column):
            if column.find_ancestor(exp.Agg) is not None:
                continue
            path = tuple(part.name for part in column.parts)
            if path not in paths:
                return f"Column '{'.'.join(path)}' cannot be resolved"
        return None


def serving_wwi(**options: Any) -> FakeSemanticProject:
    """A project that serves the generated wwi project."""
    project = FakeSemanticProject("sales_ontology_p3", **options)
    project.serve({"models/generated.yml": wwi_generated()})
    return project
