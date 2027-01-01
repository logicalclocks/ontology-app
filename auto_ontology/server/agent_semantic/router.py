# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What the system's chat agent reads of the semantic layer for a member.

Every read is made with the member's token (:func:`~auto_ontology.server.
authz.member_token`), so the agent sees the metrics, fields and rows the
member may and no others. The agent process has no such token of its own.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, model_validator

from auto_ontology.server.authz import member_token

logger = logging.getLogger(__name__)

router = APIRouter()

#: Rows of one answer, at most.
MAX_ROWS = 1000
#: Characters of a statement, at most.
MAX_SQL_CHARS = 20_000


class SemanticRead(BaseModel):
    """``tables`` lists every table, ``metrics`` every metric, ``table`` what a
    query of ``table`` can read, and ``rows`` runs ``sql``, one MetricFlow SQL
    statement."""

    read: Literal["tables", "metrics", "table", "rows"]
    table: str | None = Field(default=None, max_length=512)
    sql: str | None = Field(default=None, max_length=MAX_SQL_CHARS)
    limit: int = Field(default=200, ge=1, le=MAX_ROWS)

    @model_validator(mode="after")
    def _names_what_it_reads(self) -> SemanticRead:
        if self.read == "table" and not (self.table or "").strip():
            raise ValueError("name the table")
        if self.read == "rows" and not (self.sql or "").strip():
            raise ValueError("give the statement in sql")
        return self


def _told(**values: Any) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value}


@router.post("/agent/semantic")
def read_semantic_layer(body: SemanticRead, request: Request) -> dict[str, Any]:
    """The tables, the metrics, a table's fields or the rows of a statement, as
    the caller may read them. ``truncated`` says that the statement has more rows
    than the answer.

    401 without a member token, 404 for a table the build has not, 502 when
    the system serves no semantic project or the semantic layer refuses or
    fails the statement, with its reason.
    """
    from auto_ontology.hopsworks.semantic_sql import metrics_read
    from auto_ontology.retrieval.semantic_chat.chat import QueryFailed
    from auto_ontology.server.dashboard.service import chat

    token = member_token(request)
    try:
        project, catalog = chat().served(token)
    except QueryFailed as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    if body.read == "tables":
        return {
            "tables": [
                _told(
                    name=table.name,
                    type=table.type,
                    label=table.label,
                    description=table.description,
                )
                for table in catalog.tables
            ]
        }
    if body.read == "metrics":
        return {
            "metrics": [
                _told(
                    name=metric.name,
                    label=metric.label,
                    description=metric.description,
                    must_group_by=list(metric.group_by),
                )
                for metric in catalog.metrics()
            ]
        }
    if body.read == "table":
        name = str(body.table).strip()
        table = catalog.table(name)
        if table is None:
            known = ", ".join(t.name for t in catalog.tables)
            raise HTTPException(
                status_code=404,
                detail=f"The semantic layer has no table {name}. Its tables: {known}",
            )
        return {
            "table": table.name,
            **_told(description=table.description),
            "metrics": [
                _told(
                    name=metric.name,
                    description=metric.description,
                    must_group_by=list(metric.group_by),
                )
                for metric in table.metrics()
            ],
            "fields": [
                _told(name=g.name, type=g.datatype, description=g.description)
                for g in catalog.group_bys(table.name)
            ],
        }
    statement = str(body.sql).strip()
    try:
        execution = project.execute(statement)
    except Exception as error:
        # The type alone: Trino's text may quote a value of the rows.
        logger.warning("The agent's statement did not run: %s", type(error).__name__)
        raise HTTPException(
            status_code=502, detail=f"The semantic layer did not answer: {error}"
        ) from error
    return {
        "metrics": metrics_read(statement, catalog),
        "columns": execution.columns,
        "rows": jsonable_encoder(execution.rows[: body.limit]),
        "truncated": bool(execution.truncated) or len(execution.rows) > body.limit,
    }
