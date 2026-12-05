# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The system's documents, what they state, and an owner's requests of
them (HWORKS-3942 plan D6, D11, D12).

Reading needs ``catalog:read``; certifying and rejecting a statement,
asking for a scan and changing a document's kinds need ``catalog:edit``
and are recorded as the caller's. A rejected statement is kept, so the
documents job does not take it from its document again; a certified one is
not replaced when its document changes; it is shown to a caller with
``catalog:edit``, who may decide again, and to nobody else. A scan or a
change of kinds is done by the documents job on its next run.

A citation says where its passage is (page, heading, sheet and cells,
read from the passages feature group), quotes it and links to the file in
the Hopsworks file browser as a chat answer's do, for a caller whose role
may read the passages feature group: a Data owner or a Data scientist
(HWORKS-3942 plan D10). Anyone else, an Observer or a feature-store-
restricted member, gets each statement with its document and a link to the
file, and no quote, passage id or place in the file.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from auto_ontology.dal import document_requests
from auto_ontology.dal import documents as graph
from auto_ontology.documents.items import REJECTED, STATES
from auto_ontology.server.authz import (
    current_caller,
    has_permission,
    may_read_values,
)
from auto_ontology.server.responses import (
    DocumentGraphResponse,
    DocumentItemListResponse,
    DocumentItemResponse,
    DocumentListResponse,
    DocumentProcessListResponse,
    DocumentResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


class KindsBody(BaseModel):
    """What a document is: a non-empty list of ``glossary`` and ``guide``,
    or ``other`` alone, or null for what its ``documents`` entry says."""

    kinds: list[str] | None


def _config() -> Any:
    """``ontology.yaml`` as it is now: an owner changes its documents
    entries and ``llm.vision_model`` while the app runs."""
    from auto_ontology.hopsworks.config import current

    return current()


def _store() -> Any:
    """The system's document store as the app's login; ``None`` when it
    cannot be made."""
    from auto_ontology.documents.store import DocumentStore
    from auto_ontology.hopsworks.client import feature_store

    try:
        config = _config()
        return DocumentStore(
            feature_store(config.feature_store),
            system=config.name,
            prefix=config.feature_group_stem,
            dimension=config.embedding.dimension,
        )
    except Exception:
        logger.warning("Cannot open the documents feature groups", exc_info=True)
        return None


def _vision_refusal() -> str | None:
    """Why no page can be scanned, as the documents job says it; ``None``
    when ``llm.vision_model`` resolves to a model the project may call."""
    from auto_ontology.documents.scan import refusal
    from auto_ontology.hopsworks.models import ModelConfigError, vision_model

    config = _config()
    try:
        vision_model(config)
    except (ModelConfigError, OSError) as error:
        return str(refusal(config.vision_model or "", f"{error}."))
    return None


def _listed(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    return [part for value in values for part in value.split(",") if part]


def _decides(request: Request) -> bool:
    """Whether the caller may certify and reject, and so sees what was
    rejected."""
    return has_permission(current_caller(request), "catalog:edit")


def _reads_passages(request: Request) -> bool:
    """Whether the caller's role may read the passages feature group, and
    so the quotes and the passages' places: the members who may read a
    source's values."""
    return may_read_values(current_caller(request))


def _project_id() -> int | None:
    from auto_ontology.hopsworks.client import login

    try:
        return int(login().id)
    except Exception:
        logger.warning("Cannot read the project's id for file links", exc_info=True)
        return None


def _citations_in(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        for key, inner in value.items():
            if key == "citations" and isinstance(inner, list):
                yield from (c for c in inner if isinstance(c, dict))
            else:
                yield from _citations_in(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _citations_in(inner)


def _located(payload: Any, store: Any, *, readable: bool) -> Any:
    """``payload`` with each citation in it given its passage's place
    (``page``, ``heading``, ``sheet``, ``cell_range``, ``origin``) and the
    ``link`` that opens its file there; a passage the feature group cannot
    give leaves its place null and links to the file. Unless the passages
    are ``readable`` to the caller, a citation keeps its document and the
    link to its file only: its quote, passage id and place are null."""
    from auto_ontology.retrieval.semantic_chat.citations import link

    found = list(_citations_in(payload))
    if not found:
        return payload
    passages: dict[str, Any] = {}
    if store is not None and readable:
        try:
            wanted = {c["passage_id"] for c in found if c.get("passage_id")}
            passages = {p.passage_id: p for p in store.passages_by_id(wanted)}
        except Exception:
            logger.warning("Cannot read the cited passages", exc_info=True)
    project_id = _project_id()
    for citation in found:
        passage = passages.get(citation.get("passage_id") or "")
        page = (passage.page or None) if passage else None
        if not readable:
            citation.update(passage_id=None, quote=None)
        citation.update(
            page=page,
            heading=(passage.heading or None) if passage else None,
            sheet=(passage.sheet or None) if passage else None,
            cell_range=(passage.cell_range or None) if passage else None,
            origin=passage.origin if passage else None,
            link=link(project_id, citation.get("path") or "", page),
        )
    return payload


def _entries() -> tuple[Any, ...]:
    """The ``documents`` entries of ``ontology.yaml`` as it is now; none
    when the app has no configuration."""
    from auto_ontology.hopsworks.config import ConfigError

    try:
        return _config().documents
    except ConfigError as error:
        logger.warning("Cannot read ontology.yaml's documents: %s", error)
        return ()


def _kinds(
    request: dict[str, Any],
    path: str,
    row: Any,
    node: dict[str, Any],
    entries: tuple[Any, ...],
) -> list[str]:
    """What the next run reads a document as: an owner's kinds, else its
    entry's, else what the last run read it as."""
    from auto_ontology.documents.sources import entry_of

    if request.get("kinds"):
        return list(request["kinds"])
    entry = entry_of(path, entries)
    if entry is not None:
        return list(entry.kinds)
    if row is not None:
        return [kind for kind in row.kinds.split(",") if kind]
    return list(node.get("kinds") or [])


def _state(
    row: Any,
    path: str,
    extracted: tuple[Any, ...] | None,
    entries: tuple[Any, ...],
) -> str:
    """Where the document is on its way into the ontology: ``removing``
    when no entry covers it any more, or its file is gone, which the next
    run takes out; ``failed`` when it could not be read; ``pending`` while
    a glossary or guide waits for its statements to be extracted from its
    passages as they are now; ``indexed`` otherwise."""
    from auto_ontology.documents.extract import EXTRACTION_VERSION
    from auto_ontology.documents.items import GLOSSARY, GUIDE
    from auto_ontology.documents.sources import entry_of
    from auto_ontology.jobs.documents import extraction_key

    if row is None or entry_of(path, entries) is None:
        return "removing"
    if row.status != "read":
        return "failed"
    kinds = tuple(kind for kind in row.kinds.split(",") if kind)
    if not {GLOSSARY, GUIDE} & set(kinds):
        return "indexed"
    if extracted == (extraction_key(row), EXTRACTION_VERSION, kinds):
        return "indexed"
    return "pending"


def _guard() -> Any:
    from auto_ontology.documents.guard import configured

    return configured()


def _summaries(store: Any) -> list[dict[str, Any]]:
    """Every document the job read or the graph holds, by path, that the
    path guard lets the app read now with the entry it belongs to
    (:func:`~auto_ontology.documents.sources.guarded`)."""
    from auto_ontology.documents.sources import guarded

    found = {row["id"]: row for row in graph.documents()}
    done = graph.extracted()
    rows: dict[str, Any] = {}
    known = False
    if store is not None:
        try:
            rows = store.documents()
            known = True
        except Exception:
            logger.warning("Cannot read the documents feature group", exc_info=True)
    asked = document_requests.requests()
    entries = _entries()
    guard = _guard()
    out = []
    for document_id in sorted(set(found) | set(rows)):
        node = found.get(document_id) or {}
        row = rows.get(document_id)
        request = asked.get(document_id) or {}
        path = row.path if row else node.get("path")
        if not path or guarded(path, entries, guard) is not None:
            continue
        extracted = done.get(document_id)
        summary: dict[str, Any] = {
            "id": document_id,
            "path": path,
            "name": row.name if row else node.get("name"),
            "kinds": _kinds(request, path, row, node, entries),
            "kinds_set_by": request.get("kinds_set_by"),
            "status": row.status if row else node.get("status"),
            "error": (row.error or None) if row else None,
            "format": (row.format or None) if row else None,
            "items": node.get("items")
            or {"extracted": 0, "certified": 0, "rejected": 0},
            "scan_requested": bool(request.get("scan")),
            "scan_requested_by": request.get("scan_requested_by")
            if request.get("scan")
            else None,
            "scan_requested_at": request.get("scan_requested_at")
            if request.get("scan")
            else None,
            "state": _state(row, path, extracted, entries) if known else None,
            "extracted_at": node.get("extracted_at"),
            "extraction_version": extracted[1] if extracted else None,
        }
        if row is not None:
            summary |= {
                "pages": row.pages,
                "pages_with_text": row.pages - row.pages_without_text,
                "pages_scanned": row.pages_scanned,
                "pages_failed": row.pages_failed,
                "pages_skipped": row.pages_without_text
                - row.pages_scanned
                - row.pages_failed,
                "passages": row.passages,
                "read_at": row.read_at,
            }
        out.append(summary)
    return sorted(out, key=lambda summary: (summary["path"], summary["id"]))


def _one(document_id: str, store: Any) -> dict[str, Any]:
    found = next((d for d in _summaries(store) if d["id"] == document_id), None)
    if found is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return found


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(request: Request) -> dict:
    """The system's documents: each one the documents job read, from the
    documents feature group, and each one the graph holds statements of,
    by path, but none the path guard refuses now, or whose entry it
    refuses, which the other routes answer 404 for. A document has its
    kinds (an owner's, ``kinds_set_by``, or its ``documents`` entry's), its
    status and error, its pages with text, scanned, skipped and failed, its
    passages, whether a scan of it is asked for, and how many of its
    statements are extracted, certified and, for a caller with
    ``catalog:edit``, rejected; its ``state`` (``indexed``, ``pending``
    extraction, ``failed``, or ``removing`` from the ontology at the next
    run), and when its statements were extracted, at which extraction
    version. The page counts and the state are null when the feature group
    cannot be read."""
    rows = _summaries(_store())
    if not _decides(request):
        for row in rows:
            row["items"].pop(REJECTED, None)
    return {"data": rows, "count": len(rows)}


@router.post("/documents/{document_id}/scan", response_model=DocumentResponse)
def ask_for_a_scan(request: Request, document_id: str) -> dict:
    """Ask, as the caller, for a scan of the document's pages without text:
    the documents job reads them with ``llm.vision_model`` on its next run,
    within its page budget, and a page it scanned is never sent again. 404
    for an unknown document; 409 with the reason when no model that reads
    images can be used, or when the document has no page left to scan."""
    store = _store()
    document = _one(document_id, store)
    refused = _vision_refusal()
    if refused is not None:
        raise HTTPException(status_code=409, detail=refused)
    if store is not None:
        from auto_ontology.documents.scan import due

        if not due(store.pages(document_id)):
            raise HTTPException(
                status_code=409,
                detail=f"{document['name']} has no page without text left to scan",
            )
    document_requests.ask_scan(
        document_id, document["path"], by=current_caller(request).username
    )
    return {"data": _one(document_id, store)}


@router.put("/documents/{document_id}/kinds", response_model=DocumentResponse)
def change_kinds(request: Request, document_id: str, body: KindsBody) -> dict:
    """Read the document, from the documents job's next run on, as
    ``kinds``, which that run extracts it as again; null gives it back its
    ``documents`` entry's. ``other`` alone has it searched and never
    extracted. The document returned has the kinds the next run reads it
    as. 404 for an unknown document, 422 for an empty list, another kind
    than ``glossary``, ``guide`` and ``other``, or ``other`` beside
    another."""
    from auto_ontology.hopsworks.config import DOCUMENT_KINDS, kinds_problem

    kinds = body.kinds
    refused = kinds_problem(kinds) if kinds is not None else None
    if refused is not None:
        raise HTTPException(status_code=422, detail=refused)
    store = _store()
    document = _one(document_id, store)
    ordered = [kind for kind in DOCUMENT_KINDS if kind in (kinds or ())]
    document_requests.set_kinds(
        document_id,
        document["path"],
        ordered if kinds is not None else None,
        by=current_caller(request).username,
    )
    return {"data": _one(document_id, store)}


@router.get("/documents/items", response_model=DocumentItemListResponse)
def list_document_items(
    request: Request,
    document_id: str | None = Query(default=None, description="Only this document's."),
    state: list[str] | None = Query(
        default=None,
        description="Only these states (extracted, certified, rejected), "
        "repeated or comma-separated.",
    ),
    kind: list[str] | None = Query(
        default=None,
        description="Only these kinds, repeated or comma-separated: a label "
        "(Term, Acronym, Role, System, Process, Step, BusinessRule), a "
        "relationship type (IS_A, PART_OF, RELATED_TO, PERFORMS, USES, ABOUT, "
        "SAME_AS) or addition.",
    ),
    node_id: str | None = Query(
        default=None,
        description="Only the statements about this node: its own, those "
        "starting or ending at it, and what documents add to it.",
    ),
) -> dict:
    """What the documents state, each with its documents and, for a caller
    who may read the passages, the quote and where its passage is, ordered
    by kind, then name. Rejected statements are listed to a caller with
    ``catalog:edit`` only. 422 for an unknown state or kind."""
    states = _listed(state)
    if not _decides(request):
        if states is not None and (unknown := set(states) - set(STATES)):
            raise HTTPException(
                status_code=422, detail=f"unknown state {sorted(unknown)[0]!r}"
            )
        states = [s for s in (states or STATES) if s != REJECTED]
    try:
        rows = (
            graph.list_items(
                document_id=document_id,
                states=states,
                kinds=_listed(kind),
                node_id=node_id,
            )
            if states != []
            else []
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    located = _located(rows, _store(), readable=_reads_passages(request))
    return {"data": located, "count": len(rows)}


@router.get("/documents/graph", response_model=DocumentGraphResponse)
def get_document_graph(request: Request) -> dict:
    """What the documents state as a graph, for the Exploration page: the
    documents, the Terms, roles, systems and business rules they state and
    what those link to, with the stated ``IS_A``, ``PART_OF``,
    ``RELATED_TO``, ``ABOUT`` and ``SAME_AS`` between them and a ``CITES``
    from each to the documents stating it. Each node and link carries its
    review state and the statements about it with their citations, quoted
    for a caller who may read the passages. Rejected statements are drawn
    for a caller with ``catalog:edit`` only. Empty when the system has no
    documents."""
    found = graph.document_graph(rejected=_decides(request))
    return {"data": _located(found, _store(), readable=_reads_passages(request))}


@router.get("/documents/processes", response_model=DocumentProcessListResponse)
def list_document_processes(request: Request) -> dict:
    """The processes the documents state, by name, each with its steps in
    order, the role performing each step and the systems it uses; and
    ``rules``, the business rules the processes' documents state, each
    once, with the documents stating it. Every one has its review state
    and citation, quoted for a caller who may read the passages. Rejected
    statements are listed for a caller with ``catalog:edit`` only."""
    found = graph.process_view(rejected=_decides(request))
    located = _located(found, _store(), readable=_reads_passages(request))
    return {
        "data": located["processes"],
        "count": len(located["processes"]),
        "rules": located["rules"],
    }


def _decided(request: Request, kind: str, item_id: str, state: str) -> dict:
    if kind not in graph.KINDS:
        raise HTTPException(status_code=422, detail=f"Unknown kind {kind!r}")
    decide = graph.certify if state == "certified" else graph.reject
    try:
        found = decide(kind, item_id, by=current_caller(request).username)
    except graph.ClosesCycle as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if found is None:
        raise HTTPException(status_code=404, detail="Statement not found")
    return {"data": _located(found, _store(), readable=_reads_passages(request))}


@router.post(
    "/documents/items/{kind}/{item_id}/certify", response_model=DocumentItemResponse
)
def certify_document_item(request: Request, kind: str, item_id: str) -> dict:
    """Certify, as the caller, a statement of a document. A certified Term of
    a document is certified in name and description; a certified addition
    certifies the description it gave. 404 when no statement of the kind
    has the id; 409 with the reason, leaving it rejected, for a rejected
    ``IS_A`` or ``PART_OF`` that would close a cycle of its kind."""
    return _decided(request, kind, item_id, "certified")


@router.post(
    "/documents/items/{kind}/{item_id}/reject", response_model=DocumentItemResponse
)
def reject_document_item(request: Request, kind: str, item_id: str) -> dict:
    """Reject, as the caller, a statement of a document. It is kept and no
    longer shown; a rejected addition no longer gives its node a description
    or synonyms. 404 when no statement of the kind has the id."""
    return _decided(request, kind, item_id, "rejected")
