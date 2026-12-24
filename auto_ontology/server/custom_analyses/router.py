# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The questions the ontology suggests: list them, certify or reject one or
many, run one.

A suggestion is a custom analysis whose ``structured_query`` is a question of a
database's semantic project, one MetricFlow SQL query of one table; a
certified one is published there as a saved query by the compile job.
Certifying or rejecting one changes it in the store at once and starts the
compile job with ``--publish-only``, which publishes that database's saved
queries again: the job holds the pipeline lease, so a semantic project is
never written by two writers at once, and a run already queued or running
makes the start a no-op. A decision waits for publication until a run of the
graph that holds it publishes
(:func:`~auto_ontology.dal.custom_analyses.decisions_unpublished`), so a
start that failed, or never came, is made by the next decision, a batch that
changes nothing included. Running one asks the semantic layer for the rows of
its query as the caller, with the member token Hopsworks sends with the
request. Every route that calls Hopsworks is a plain ``def`` so FastAPI runs
it on a worker thread.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field

from auto_ontology.dal import schema as s
from auto_ontology.dal.custom_analyses import (
    decisions_unpublished,
    get_suggestion,
    get_suggestions,
    list_suggestions,
    set_suggestion_state,
    set_suggestion_states,
)
from auto_ontology.dal.types import utcnow
from auto_ontology.server import graph_binding
from auto_ontology.server.authz import current_caller, member_token
from auto_ontology.vectors import bound as bound_vectors
from auto_ontology.vectors import render
from auto_ontology.server.chat.sources import build_sources
from auto_ontology.server.models import CustomAnalysis, SourceSemanticQuery
from auto_ontology.store import context
from auto_ontology.server.responses import (
    CustomAnalysisListResponse,
    SavedQueryRowsResponse,
    SuggestionDecisionResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()

STARTED = "started"
JOB_ACTIVE = "job_active"
NOT_STARTED = "not_started"

#: Questions one bulk request decides at most, as for Terms.
BULK_LIMIT = 200
NOT_A_SUGGESTION = "No such suggested question."


class SuggestionsBulk(BaseModel):
    action: Literal["certify", "reject"]
    ids: list[str] = Field(min_length=1, max_length=BULK_LIMIT)


class SuggestionSkipped(BaseModel):
    id: str
    reason: str


class SuggestionsBulkResult(BaseModel):
    done: list[CustomAnalysis]
    skipped: list[SuggestionSkipped]
    #: ``started``, ``job_active`` or ``not_started``; null when no decision
    #: waits for publication.
    publication: str | None


class SuggestionsBulkResponse(BaseModel):
    data: SuggestionsBulkResult


def republish() -> str:
    """Start the compile job's ``--publish-only`` run; returns
    :data:`STARTED`, :data:`JOB_ACTIVE` or :data:`NOT_STARTED`."""
    from auto_ontology.hopsworks.jobs import start_pipeline_job

    try:
        return (
            STARTED if start_pipeline_job("compile", "--publish-only") else JOB_ACTIVE
        )
    except Exception:
        logger.exception("Could not start the compile job to publish suggestions")
        return NOT_STARTED


def _update_vectors(analysis_ids: list[str]) -> None:
    try:
        bound_vectors.refresh({render.CUSTOM_ANALYSIS: analysis_ids})
    except Exception:
        # The decision stands without its vector: chat only loses the example.
        logger.exception("Could not update the vectors of analyses %s", analysis_ids)


def _decide(analysis_id: str, state: str, request: Request) -> dict[str, Any]:
    # A write of its own rather than the request's: the response says whether
    # the compile job started, which only a start after the acceptance knows.
    with graph_binding.writing(request):
        row = set_suggestion_state(analysis_id, state)
        if row is None:
            raise HTTPException(
                status_code=404, detail=f"No suggested analysis {analysis_id!r}"
            )
        graph_binding.after_commit(lambda: _update_vectors([analysis_id]))
    # The table has no column for who decided; the log is the record until
    # the graph store carries it (D29).
    logger.info(
        "Suggested analysis %s %s by %s",
        analysis_id,
        state,
        current_caller(request).username,
    )
    return {"data": {"analysis": row, "publication": republish()}}


@router.get("/custom-analyses/suggestions", response_model=CustomAnalysisListResponse)
def list_suggested_analyses(
    database: str | None = Query(
        default=None,
        description="Only the questions asked of this catalog database, by name.",
    ),
    state: list[str] | None = Query(
        default=None,
        description=(
            "Only these states (suggested, certified, rejected), repeated or "
            "comma-separated. Omit for all."
        ),
    ),
) -> dict:
    """The questions the ontology suggested, ordered by name.

    Each is a custom analysis with ``origin`` suggested, its ``state``, and
    in ``structured_query`` the semantic-layer query that answers it, whose
    ``name`` is its saved query in the database's semantic project.
    """
    states = (
        None
        if state is None
        else [part for value in state for part in value.split(",") if part]
    )
    rows = list_suggestions(database, states=states)
    return {"data": rows, "count": len(rows)}


@router.post(
    "/custom-analyses/{analysis_id}/certify",
    response_model=SuggestionDecisionResponse,
)
def certify_suggestion(analysis_id: str, request: Request) -> dict:
    """Certify a suggested question.

    It becomes an example the chat retrieves, and its saved query loses the
    mark of a generated one when the compile job publishes it again, which
    this starts. ``publication`` says whether that run started. 404 when the
    analysis is not a suggestion.
    """
    return _decide(analysis_id, s.ANALYSIS_STATE_CERTIFIED, request)


@router.post(
    "/custom-analyses/{analysis_id}/reject",
    response_model=SuggestionDecisionResponse,
)
def reject_suggestion(analysis_id: str, request: Request) -> dict:
    """Reject a suggested question.

    It is kept so that it is never suggested again, leaves the chat's
    examples and the analyses list, and its saved query leaves the semantic
    project when the compile job publishes it again, which this starts.
    ``publication`` says whether that run started. 404 when the analysis is
    not a suggestion.
    """
    return _decide(analysis_id, s.ANALYSIS_STATE_REJECTED, request)


@router.post("/custom-analyses/bulk", response_model=SuggestionsBulkResponse)
def decide_suggestions(request: Request, body: SuggestionsBulk) -> dict:
    """Certify or reject up to 200 suggested questions in one write of the
    ontology, each as the single certify or reject route decides one.

    The compile job's ``--publish-only`` run publishes every suggested
    question not rejected, whatever started it, so this starts it once for
    the batch; ``publication`` says whether it started, as the single routes
    do. It starts while any decision, this batch's or an earlier one's,
    waits for a publication that succeeds, so repeating a batch whose
    publication did not start starts it; ``publication`` is null when none
    waits.

    ``done`` lists the questions now in the state asked, as they stand, one
    that already was included; ``skipped`` the ids that are no suggested
    question, with the reason; each in the order asked. 422 above 200 ids or
    for another action; 423 while a job holds the ontology.
    """
    state = (
        s.ANALYSIS_STATE_CERTIFIED
        if body.action == "certify"
        else s.ANALYSIS_STATE_REJECTED
    )
    ids = list(dict.fromkeys(body.ids))
    with graph_binding.writing(request):
        moved = set_suggestion_states(ids, state)
        found = get_suggestions(ids)
        waiting = decisions_unpublished()
        if moved:
            graph_binding.after_commit(lambda: _update_vectors(moved))
    if moved:
        logger.info(
            "Suggested analyses %s %s by %s",
            ", ".join(moved),
            state,
            current_caller(request).username,
        )
    return {
        "data": {
            "done": [found[analysis_id] for analysis_id in ids if analysis_id in found],
            "skipped": [
                {"id": analysis_id, "reason": NOT_A_SUGGESTION}
                for analysis_id in ids
                if analysis_id not in found
            ],
            "publication": republish() if waiting else None,
        }
    }


@router.post(
    "/custom-analyses/{analysis_id}/run",
    response_model=SavedQueryRowsResponse,
    responses={401: {"description": "The request carries no member token"}},
)
def run_suggestion(analysis_id: str, request: Request) -> dict:
    """Run a suggested or certified question's query in the semantic layer
    as the caller, with the member token Hopsworks sends with the request,
    and return its rows, 1000 at most, with ``sources``: the
    question, the semantic project, the question's saved query name and the
    serving build, the ontology generation, and when it ran. The query is
    checked against the catalog the caller is served and written as
    MetricFlow SQL; the app asks no model for these rows, so the record
    lists none. No row is kept.

    401 without a member token, 404 when the analysis is not a suggestion,
    409 when it was rejected, 502 when the system has no served semantic
    project or the semantic layer refuses or fails the query.
    """
    from auto_ontology.retrieval.semantic_chat import starting
    from auto_ontology.retrieval.semantic_chat.chat import QueryFailed, QueryRefused
    from auto_ontology.server.dashboard.service import chat

    token = member_token(request)
    row = get_suggestion(analysis_id)
    if row is None:
        raise HTTPException(
            status_code=404, detail=f"No suggested analysis {analysis_id!r}"
        )
    if row["state"] == s.ANALYSIS_STATE_REJECTED:
        raise HTTPException(status_code=409, detail="This question was rejected")
    query = row["structured_query"]
    started_at = utcnow()
    try:
        answer = chat().rerun(
            starting.request_of(query),
            starting.kind_of(query),
            token=token,
        )
    except (QueryRefused, QueryFailed) as error:
        # The type alone: Trino's text may quote a value of the rows.
        logger.warning(
            "Suggestion %s did not run: %s", query["name"], type(error).__name__
        )
        raise HTTPException(
            status_code=502, detail=f"The semantic layer did not answer: {error}"
        ) from error
    finished_at = utcnow()
    record = answer["semantic_query"]
    rows = json.loads(answer["sql_response_from_db"][0])
    # The generation this request's binding pinned.
    head = context.bound_head()
    sources = build_sources(
        question=query.get("question") or row["name"],
        started_at=started_at,
        finished_at=finished_at,
        semantic_query=SourceSemanticQuery(
            project=record["project"],
            saved_query=query["name"],
            build=record["build"],
            request=record["request"],
            labels=record["labels"],
            statement=record["statement"],
            sql=record["sql"],
        ),
        ontology_generation=head.id if head is not None else None,
    )
    return {
        "data": {
            "semantic_project": record["project"],
            "saved_query": query["name"],
            "columns": list(answer["sql_columns"]),
            "rows": jsonable_encoder(rows),
            "truncated": bool(record["cut"]),
            "sources": sources.model_dump(mode="json"),
        }
    }
