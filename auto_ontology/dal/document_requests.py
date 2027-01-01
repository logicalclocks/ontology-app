# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What an owner asked of the system's documents (HWORKS-3942 plan D11,
D12), in RonDB's ``document_requests``, which the documents job reads on
its next run: a scan of one document's pages without text, and the kinds
one document is read as, in place of its ``documents`` entry's.

A scan asked for stays asked for until the job leaves the document with no
page due (:func:`scans_done`); asking again changes nothing a scan has
done, since the ledger never sends a scanned page twice. The kinds stay
the document's until an owner sets others, or none, which gives it its
entry's again.

The deletion of a document's file (HWORKS-4183) is asked for here too
(:func:`ask_delete`), with what of the document stays in the system without
it: its passages, the statements it made in the ontology, both or neither,
and the inode id of the file the owner confirmed, which alone the job
deletes. The job deletes the file on its next run (:func:`files_deleted`), under the
lease that keeps it the only writer of the index. From then on the row is
what tells every run that the document's file is gone on purpose, so that
what stays is not taken out as a missing file's is; it goes once nothing
stays (:func:`forget`), or once a file is at its path again
(:func:`undo_delete`).

The app asks for a deletion only once ``ontology.yaml`` no longer holds
the file's own entry, so a request the update refuses is never seen. Before
it updates the file it writes the deletion as pending (:func:`hold_delete`),
with everything the request needs; once the update is written it completes
it (:func:`complete_delete`), and when the update is refused it drops it
(:func:`drop_delete`). Until then no reader sees the request change, and
the job keeps a document with a pending deletion as it is, though no entry
selects it. A pending deletion the app neither completed nor dropped is
decided by ``ontology.yaml`` once it is older than :data:`HOLD_SECONDS`
(:func:`reconcile_deletes`), by the job when a run starts and by the app
when it is asked to delete one of its documents again, each document on its
own: completed for a document without an entry of its own there, which the
update took out, and dropped for one with one, which the update never took
out or someone added again.

A run of the documents job asked for after the app changed the
``documents`` entries is counted in the ``configurations`` row
:data:`RUNS_KEY`, with whether a run is open, and who holds it: a caller
that claimed the start of one, or the run itself once it started. The
app asks (:func:`ask_run`); a caller that finds no run open claims its
start and alone starts one, even while Hopsworks still reports the last
execution active, and gives the claim back when it cannot
(:func:`release`). A run opens before it reads ``ontology.yaml``
(:func:`run_started`), taking the run over from the claim, and closes
only when nothing was asked for since (:func:`run_ended`), else it runs
again. A run whose execution ended without closing it, or a claim older
than :data:`CLAIM_SECONDS` whose start never ran, is taken over by the
next caller that finds no execution active (:func:`take_over`). Each
step locks the row, so every request is read by the run open when it is
made or by the one it starts, and two callers never both start one.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from sqlalchemy import select

from auto_ontology.dal import ops
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.types import utcnow
from auto_ontology.store import _db

_TABLE = s.document_requests
#: The columns of a pending deletion (:func:`hold_delete`).
_PENDING = (
    "delete_hold",
    "delete_held_at",
    "delete_hold_by",
    "delete_hold_keeps",
    "delete_hold_file_id",
)
#: Assigned to itself, else the column's onupdate stamps it, though a
#: pending deletion changes no request.
_CLEARED = {name: None for name in _PENDING} | {"updated_at": _TABLE.c.updated_at}
#: The ``configurations`` key of the runs asked for, ``{"asked": <count>,
#: "open": <bool>, "holder": <token>, "claimed": <epoch seconds>}``:
#: ``holder`` names the claim or the run that holds the open run,
#: ``claimed`` when a caller claimed its start, ``None`` once it started.
RUNS_KEY = "documents.runs"
_NO_RUNS = {"asked": 0, "open": False, "holder": None, "claimed": None}
_CLOSED = {"open": False, "holder": None, "claimed": None}
#: Seconds a claim to start a run is its caller's alone: longer than a
#: Hopsworks job submission takes, after which the execution it made shows
#: active and keeps the run from being taken over.
CLAIM_SECONDS = 120
#: Seconds a pending deletion is taken to be still in the app's hands: far
#: longer than an update of ``ontology.yaml`` takes. An older one was left
#: by an app that stopped or failed between its writes, and is reconciled.
HOLD_SECONDS = 300
_clock = time.time


def pending_policies() -> set[str]:
    """The documents an owner asked to have read as a policy, which the
    documents job has not read so yet."""
    return {
        document_id
        for document_id, request in requests().items()
        if "policy" in (request.get("kinds") or ())
    }


def requests() -> dict[str, dict[str, Any]]:
    """Every document's requests, by document id: ``path``, ``scan`` (a
    scan is asked for), ``scan_requested_by`` and ``_at``, ``kinds`` (the
    owner's, ``None`` for its entry's), ``kinds_set_by`` and ``_at``, and
    for one whose file is to be deleted ``delete_requested_by`` and ``_at``,
    ``delete_keeps`` (what stays of it), ``delete_file_id`` (the inode id of
    the file to delete) and ``file_deleted_at`` once the job deleted it;
    ``delete_held`` while a deletion of it is pending (:func:`hold_delete`),
    whose content no reader sees."""
    rows = store().query_read(select(*_TABLE.c))
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        request = {k: v for k, v in dict(row).items() if k not in _PENDING}
        request["delete_held"] = row["delete_hold"] is not None
        found[row["document_id"]] = request
    return found


def ask_scan(document_id: str, path: str, *, by: str | None) -> dict[str, Any]:
    """Ask, as ``by``, for a scan of the document's pages without text;
    returns its requests."""
    now = utcnow()
    ops.upsert(
        _TABLE,
        {
            "document_id": document_id,
            "path": path,
            "scan": True,
            "scan_requested_by": by,
            "scan_requested_at": now,
        },
        key=["document_id"],
        set_=lambda new: {
            "path": new.path,
            "scan": True,
            "scan_requested_by": new.scan_requested_by,
            "scan_requested_at": new.scan_requested_at,
            "updated_at": now,
        },
    )
    return requests()[document_id]


def set_kinds(
    document_id: str, path: str, kinds: Sequence[str] | None, *, by: str | None
) -> dict[str, Any]:
    """Read the document, from the next run on, as ``kinds``, set by
    ``by``; ``None`` gives it its entry's kinds again. Returns its
    requests."""
    now = utcnow()
    values = {
        "document_id": document_id,
        "path": path,
        "kinds": list(kinds) if kinds is not None else None,
        "kinds_set_by": by if kinds is not None else None,
        "kinds_set_at": now if kinds is not None else None,
    }
    ops.upsert(
        _TABLE,
        values,
        key=["document_id"],
        set_=lambda new: {
            "path": new.path,
            "kinds": new.kinds,
            "kinds_set_by": new.kinds_set_by,
            "kinds_set_at": new.kinds_set_at,
            "updated_at": now,
        },
    )
    return requests()[document_id]


#: What of a document may stay when its file is deleted: its passages, with
#: its page ledger and its row, and the statements it made in the ontology.
PASSAGES = "passages"
STATEMENTS = "statements"
KEEPS = (PASSAGES, STATEMENTS)


class DeletePending(Exception):
    """A deletion of one of the documents is pending, asked by another call
    that has not completed or dropped it yet."""


def hold_delete(
    documents: Mapping[str, str],
    keeps: Iterable[str],
    *,
    by: str | None,
    file_ids: Mapping[str, int | None],
) -> str:
    """Write the deletion of the files of ``documents``, each document's
    path by its id, as pending: asked by ``by``, keeping ``keeps`` of each
    (of :data:`KEEPS`), of the files whose inode ids are ``file_ids``, by
    document id, ``None`` for a document with no file at its path. Returns
    its token, which :func:`complete_delete` or :func:`drop_delete` takes.
    Changes none of their requests. Raises :class:`DeletePending` when one
    of them has a pending deletion already."""
    hold = uuid.uuid4().hex
    wanted = [keep for keep in KEEPS if keep in set(keeps)]
    now = utcnow()
    with write_transaction():
        busy = store().query_read(
            select(_TABLE.c.document_id)
            .where(
                _TABLE.c.document_id.in_(sorted(documents)),
                _TABLE.c.delete_hold.is_not(None),
            )
            .with_for_update()
        )
        if busy:
            raise DeletePending(sorted(row["document_id"] for row in busy))
        ops.upsert(
            _TABLE,
            [
                {
                    "document_id": document_id,
                    "path": path,
                    "delete_hold": hold,
                    "delete_held_at": now,
                    "delete_hold_by": by,
                    "delete_hold_keeps": wanted,
                    "delete_hold_file_id": file_ids.get(document_id),
                }
                for document_id, path in documents.items()
            ],
            key=["document_id"],
            set_=lambda new: {name: getattr(new, name) for name in _PENDING},
        )
    return hold


def _pending(hold: str, document_ids: Iterable[str] | None) -> Any:
    """Which rows are pending under ``hold``: those of ``document_ids`` when
    given, else all."""
    held = _TABLE.c.delete_hold == hold
    if document_ids is None:
        return held
    return held & _TABLE.c.document_id.in_(sorted(set(document_ids)))


def complete_delete(
    hold: str, document_ids: Iterable[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Make the deletion pending under ``hold`` the requests of its
    documents, of ``document_ids`` when given and else of all, asked when it
    was written, and clear it of them, the others staying pending; returns
    their requests by id, none of a document no longer pending under
    ``hold``, so that completing it again changes nothing. A document whose
    file was asked to be deleted before keeps only what both requests keep,
    since what the first let go may be gone, and the id of a file already
    deleted. One pending without what it keeps, as written before those
    columns, keeps everything and names no file."""
    now = utcnow()
    with write_transaction():
        rows = store().query_read(
            select(*_TABLE.c).where(_pending(hold, document_ids)).with_for_update()
        )
        for row in rows:
            wanted = row["delete_hold_keeps"]
            file_id = row["delete_hold_file_id"]
            if wanted is None:
                wanted, file_id = list(KEEPS), None
            if row["delete_requested_at"] is not None:
                wanted = [k for k in wanted if k in (row["delete_keeps"] or [])]
            if row["file_deleted_at"] is not None:
                file_id = row["delete_file_id"]
            store().query_write(
                _TABLE.update()
                .where(
                    _TABLE.c.document_id == row["document_id"],
                    _TABLE.c.delete_hold == hold,
                )
                .values(
                    {
                        **_CLEARED,
                        "delete_requested_by": row["delete_hold_by"],
                        "delete_requested_at": row["delete_held_at"],
                        "delete_keeps": wanted,
                        "delete_file_id": file_id,
                        "updated_at": now,
                    }
                )
            )
        ids = [row["document_id"] for row in rows]
        found = requests()
    return {document_id: found[document_id] for document_id in ids}


def drop_delete(hold: str, document_ids: Iterable[str] | None = None) -> None:
    """Drop the deletion pending under ``hold`` of its documents, of
    ``document_ids`` when given and else of all, the others staying
    pending: it is not asked after all, every request of them stays as it
    was, and a row that holds no request goes."""
    pending = _pending(hold, document_ids)
    with write_transaction():
        store().query_write(
            _TABLE.delete().where(
                pending,
                _TABLE.c.scan.is_(False),
                _TABLE.c.kinds.is_(None),
                _TABLE.c.delete_requested_at.is_(None),
            )
        )
        store().query_write(_TABLE.update().where(pending).values(_CLEARED))


def reconcile_deletes(
    own_entries: Callable[[], Collection[str] | None],
    document_ids: Iterable[str] | None = None,
) -> dict[str, str]:
    """Complete or drop, document by document, each deletion pending for
    longer than :data:`HOLD_SECONDS`, of ``document_ids`` when given, by the
    paths of ``ontology.yaml``'s ``documents`` entries as it is now, which
    ``own_entries`` reads only when there is one, ``None`` while it cannot:
    dropped for a document with an entry of its own there, which the update
    it was written for took out or never did, and completed for one
    without. Returns what became of each, ``completed`` or ``dropped``, by
    document id; nothing while ``ontology.yaml`` cannot be read."""
    since = utcnow() - timedelta(seconds=HOLD_SECONDS)
    rows = store().query_read(
        select(_TABLE.c.document_id, _TABLE.c.path, _TABLE.c.delete_hold).where(
            _TABLE.c.delete_hold.is_not(None), _TABLE.c.delete_held_at <= since
        )
    )
    if document_ids is not None:
        wanted = set(document_ids)
        rows = [row for row in rows if row["document_id"] in wanted]
    if not rows:
        return {}
    entries = own_entries()
    if entries is None:
        return {}
    present = {path.strip().strip("/") for path in entries}
    done: dict[str, str] = {}
    by_hold: dict[str, tuple[list[str], list[str]]] = {}
    for row in rows:
        kept, gone = by_hold.setdefault(row["delete_hold"], ([], []))
        listed = row["path"].strip().strip("/") in present
        (kept if listed else gone).append(row["document_id"])
        done[row["document_id"]] = "dropped" if listed else "completed"
    for hold, (kept, gone) in sorted(by_hold.items()):
        if kept:
            drop_delete(hold, kept)
        if gone:
            complete_delete(hold, gone)
    return done


def ask_delete(
    documents: Mapping[str, str],
    keeps: Iterable[str],
    *,
    by: str | None,
    file_ids: Mapping[str, int | None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Ask, as ``by``, for the deletion of the files of ``documents`` at
    once, as :func:`hold_delete` writes it and :func:`complete_delete`
    completes it; returns their requests by id."""
    return complete_delete(
        hold_delete(documents, keeps, by=by, file_ids=file_ids or {})
    )


def files_deleted(document_ids: Iterable[str]) -> int:
    """Record that the files of ``document_ids`` are deleted, as asked;
    returns how many were asked for and not recorded yet."""
    ids = sorted(set(document_ids))
    if not ids:
        return 0
    now = utcnow()
    return _db.changed(
        _TABLE.update()
        .where(
            _TABLE.c.document_id.in_(ids),
            _TABLE.c.delete_requested_at.is_not(None),
            _TABLE.c.file_deleted_at.is_(None),
        )
        .values(file_deleted_at=now, updated_at=now)
    )


def files_gone() -> frozenset[str]:
    """The ids of the documents whose file the job deleted as asked and of
    which something stays in the system."""
    return frozenset(
        document_id
        for document_id, request in requests().items()
        if request.get("file_deleted_at") is not None
    )


def undo_delete(document_ids: Iterable[str]) -> int:
    """Take the deletion off the requests of ``document_ids``: a file is at
    the path again, read as any file is, or the file may not be deleted
    now. Returns how many had one."""
    ids = sorted(set(document_ids))
    if not ids:
        return 0
    return _db.changed(
        _TABLE.update()
        .where(_TABLE.c.document_id.in_(ids), _TABLE.c.delete_requested_at.is_not(None))
        .values(
            delete_requested_by=None,
            delete_requested_at=None,
            delete_keeps=None,
            delete_file_id=None,
            file_deleted_at=None,
            updated_at=utcnow(),
        )
    )


def forget(document_ids: Iterable[str]) -> int:
    """Delete the requests of ``document_ids``, documents of which nothing
    stays; returns how many had requests."""
    ids = sorted(set(document_ids))
    if not ids:
        return 0
    return _db.changed(_TABLE.delete().where(_TABLE.c.document_id.in_(ids)))


def scans_done(document_ids: Iterable[str]) -> int:
    """Mark the scans asked for of ``document_ids`` done; returns how many
    were asked for."""
    ids = sorted(set(document_ids))
    if not ids:
        return 0
    return _db.changed(
        _TABLE.update()
        .where(_TABLE.c.document_id.in_(ids), _TABLE.c.scan.is_(True))
        .values(scan=False, updated_at=utcnow())
    )


def _runs() -> dict[str, Any]:
    """The runs row, locked until the transaction ends, made first when
    there is none."""
    table = s.configurations
    ops.upsert(table, {"key": RUNS_KEY, "value": json.dumps(_NO_RUNS)}, key=["key"])
    rows = store().query_read(
        select(table.c.value).where(table.c.key == RUNS_KEY).with_for_update()
    )
    return {**_NO_RUNS, **json.loads(rows[0]["value"])}


def _write_runs(runs: dict[str, Any]) -> None:
    table = s.configurations
    store().query_write(
        table.update()
        .where(table.c.key == RUNS_KEY)
        .values(value=json.dumps(runs), updated_at=utcnow())
    )


@dataclass(frozen=True)
class Asked:
    """What :func:`ask_run` answered: ``claim``, the token of the start of
    a run the caller now holds, which they alone make, or give back
    (:func:`release`); else, when ``stale``, the open run's ``holder`` may
    be taken over (:func:`take_over`) once Hopsworks shows no execution of
    the job active. Neither while another caller's claim is fresh."""

    claim: str | None = None
    stale: bool = False
    holder: str | None = None


def _claimed(runs: dict[str, Any]) -> str:
    claim = uuid.uuid4().hex
    _write_runs({**runs, "open": True, "holder": claim, "claimed": _clock()})
    return claim


def _fresh(runs: dict[str, Any]) -> bool:
    claimed = runs["claimed"]
    return claimed is not None and _clock() - claimed < CLAIM_SECONDS


def ask_run() -> Asked:
    """Ask for a run of the documents job that reads the entries as
    ``ontology.yaml`` holds them now, written before this: the caller
    claims its start when no run is open to read them."""
    with write_transaction():
        runs = _runs()
        runs = {**runs, "asked": runs["asked"] + 1}
        if not runs["open"]:
            return Asked(claim=_claimed(runs))
        _write_runs(runs)
    if _fresh(runs):
        return Asked()
    return Asked(stale=True, holder=runs["holder"])


def take_over(holder: str | None) -> str | None:
    """Claim the start of a run in place of ``holder``, which
    :func:`ask_run` found holding a run whose execution is no longer
    active, or a claim it let lapse; the claim, or ``None`` when another
    caller or a run took the row since. Starts one too when the run
    closed since."""
    with write_transaction():
        runs = _runs()
        if runs["open"] and (runs["holder"] != holder or _fresh(runs)):
            return None
        return _claimed(runs)


def release(claim: str) -> None:
    """Give back ``claim``, whose run could not be started: the run closes,
    and the next caller to ask starts one."""
    with write_transaction():
        runs = _runs()
        if runs["holder"] == claim:
            _write_runs({**runs, **_CLOSED})


def runs_asked() -> int:
    """How many runs were asked for so far."""
    table = s.configurations
    rows = store().query_read(select(table.c.value).where(table.c.key == RUNS_KEY))
    return int(json.loads(rows[0]["value"])["asked"]) if rows else 0


def run_started() -> int:
    """Open a run of the documents job, which reads ``ontology.yaml`` after
    this, held by the run from now on; returns how many runs were asked
    for so far, which it answers."""
    with write_transaction():
        runs = _runs()
        _write_runs({**runs, "open": True, "holder": uuid.uuid4().hex, "claimed": None})
    return int(runs["asked"])


def run_ended(answered: int, *, again: bool = False) -> bool:
    """Whether a run that answered ``answered`` runs asked for must run
    again: ``again``, or another was asked for since. When not, the run
    closes, and the next asked for is started (:func:`ask_run`)."""
    with write_transaction():
        runs = _runs()
        if again or runs["asked"] != answered:
            return True
        _write_runs({**runs, **_CLOSED})
    return False


def close_runs() -> None:
    """Close the open run, so that the next asked for is started."""
    with write_transaction():
        _write_runs({**_runs(), **_CLOSED})
