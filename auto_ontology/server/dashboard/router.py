# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The system's dashboard: the chat answers its members saved as tiles
(:mod:`auto_ontology.server.dashboard.service`).

Every route asks for ``chat:use``: the members who may chat read the one
dashboard the system has and add, rename, refresh and remove its tiles, and
nobody else reads it. A tile's rows are each member's own: the routes that
run a tile's query run it as the caller with the member token Hopsworks
sends (``X-Hopsworks-User-Token``), and refuse with 401 without one. The
routes are plain ``def``, so FastAPI runs their RonDB, file and
semantic-layer calls on a worker thread.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator

from auto_ontology.server.authz import member_token
from auto_ontology.server.dashboard import service
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.server.responses import DashboardResponse, DashboardTileResponse

router = APIRouter()

_REFUSALS: dict[int | str, dict[str, Any]] = {
    401: {"description": "The request carries no member token"},
    404: {"description": "No such tile, conversation or answer"},
    429: {"description": "The dashboard runs its other queries; see `Retry-After`"},
}


class TileCreate(BaseModel):
    conversation_id: UUID = Field(
        ..., description="A conversation of the caller's own."
    )
    message_id: UUID = Field(
        ...,
        description=(
            "The answer to save: the message of that conversation that carries "
            "`semantic_query`."
        ),
    )


class TileUpdate(BaseModel):
    title: str = Field(..., min_length=1, max_length=service.TITLE_CHARS)

    @field_validator("title")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("a title has at least one character that is not a space")
        return value


def _refused(error: service.DashboardError) -> HTTPException:
    headers = (
        {"Retry-After": str(error.retry_after)}
        if error.retry_after is not None
        else None
    )
    return HTTPException(status_code=error.status, detail=error.detail, headers=headers)


def _caller(request: Request) -> str:
    return resolve_internal_user(request, required=True) or ""


@router.get("/dashboard", response_model=DashboardResponse)
def get_dashboard(request: Request, results: bool = True) -> dict[str, Any]:
    """The system's dashboard: its tiles, oldest first, and its limits.

    A tile is a chat answer that ran a query of the semantic layer: ``title``
    (the question), ``kind`` and ``request`` (the query), ``charted``
    (whether its rows are drawn as the answer's chart was), who added it and
    when, and ``source``, the conversation and message it came from:
    ``available`` is true, and the ids are given, only for the member who
    can still open that conversation, since a conversation is its owner's.
    ``result`` is the caller's own: what the query returned when the caller
    last ran it, as themselves: ``refreshed_at``, the ``build`` of the
    semantic project it ran on, ``columns``, ``rows`` (the first 1000 at
    most), ``chart`` (a chart spec as chat's answers carry one, or null for
    a table) and ``semantic_query`` (the request, its MetricFlow SQL, the SQL
    the semantic layer compiled, and what it said of the run). ``result`` is
    null until the caller refreshes the tile. ``refresh_error`` is set when
    the caller's last refresh was refused or failed: their result is then
    not current. No member is shown another's rows.

    With ``results=false`` every ``result`` and ``refresh_error`` is null and
    no result file is read: what the chat asks to know which answers are
    tiles.
    """
    return {"data": service.dashboard(_caller(request), results=results)}


@router.post(
    "/dashboard/tiles",
    response_model=DashboardTileResponse,
    status_code=201,
    responses={
        **_REFUSALS,
        409: {
            "description": (
                "The answer is a tile already, the dashboard is full, or the "
                "served build no longer accepts the answer's query"
            )
        },
        502: {"description": "The semantic layer failed the query"},
    },
)
def add_tile(body: TileCreate, request: Request) -> dict[str, Any]:
    """Save an answer of one of the caller's conversations as a tile.

    The answer has to have run a query of the semantic layer, a metric query
    or a listing: an answer from the documents alone, a refusal and a
    drafted metric awaiting confirmation are refused with 422. The tile takes
    the question as its title, the query's request, and the chart the answer
    was given, if any. The query runs once now as the caller, checked as a
    refresh checks it, and what it returns is the caller's first result of
    the tile; no model is asked. 401 when the request carries no member
    token.
    """
    caller = _caller(request)
    token = member_token(request)
    try:
        tile = service.add_tile(
            str(body.conversation_id), str(body.message_id), caller, token
        )
    except service.DashboardError as error:
        raise _refused(error) from error
    return {"data": tile}


@router.patch(
    "/dashboard/tiles/{tile_id}",
    response_model=DashboardTileResponse,
    responses={404: _REFUSALS[404]},
)
def rename_tile(tile_id: UUID, body: TileUpdate, request: Request) -> dict[str, Any]:
    """Give a tile another title. Any member who may chat renames any
    tile. The tile is returned without its result (``result`` null)."""
    try:
        tile = service.rename_tile(str(tile_id), body.title, _caller(request))
    except service.DashboardError as error:
        raise _refused(error) from error
    return {"data": tile}


@router.delete(
    "/dashboard/tiles/{tile_id}", status_code=204, responses={404: _REFUSALS[404]}
)
def remove_tile(tile_id: UUID) -> Response:
    """Remove a tile and every member's result of it from the dashboard. The
    conversation it came from is kept. Any member who may chat removes any
    tile."""
    try:
        service.remove_tile(str(tile_id))
    except service.DashboardError as error:
        raise _refused(error) from error
    return Response(status_code=204)


@router.post(
    "/dashboard/tiles/{tile_id}/refresh",
    response_model=DashboardTileResponse,
    responses=_REFUSALS,
)
def refresh_tile(tile_id: UUID, request: Request) -> dict[str, Any]:
    """Run a tile's query again as the caller and return the tile with the
    caller's result.

    The request the tile keeps is checked against the catalog the semantic
    project serves the caller now (its tables, metrics and group-bys),
    written as MetricFlow SQL, compiled and run by the semantic layer as the
    caller, with the member token Hopsworks sends; 401 without one. No
    model is asked: the chart is drawn again from the new rows, by the
    columns the answer's chart was drawn from.

    When the query ran, ``result`` is the new one and ``refresh_error`` is
    null. When the served build no longer accepts the query, or the semantic
    layer failed it, the answer is still 200: the caller keeps the result
    they had and ``refresh_error`` says why. At most two of the dashboard's
    queries run at once; a refresh that waited 20 s for its turn answers
    429.
    """
    caller = _caller(request)
    token = member_token(request)
    try:
        tile = service.refresh_tile(str(tile_id), caller, token)
    except service.DashboardError as error:
        raise _refused(error) from error
    return {"data": tile}
