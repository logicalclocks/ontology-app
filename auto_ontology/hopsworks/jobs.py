# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Starting the ontology's Hopsworks jobs from the app.

The ingest, compile, embed, reset, import, resolve and documents jobs are
named in ``ontology.yaml`` as it is now, so a job named after the app
started is found; each that writes the graph publishes it itself. A job the
app starts runs as the app's starter, with that member's credentials.
Starting a job that already has an execution queued or running does
nothing, so repeated edits collapse into one embed run and a second Compile
click does not start a second compile.

A system built without documents has no documents job. When documents are
added in the app, :func:`documents_job` creates ``<slug>-documents`` from
the ingest job's configuration (the same environment, cores, memory and
default arguments, running ``jobs/documents.py`` beside ``jobs/ingest.py``),
scheduled half an hour after ingest when ingest is scheduled, as the
ontology build schedules it, and records it in ``ontology.yaml``'s ``jobs``
and ``system.yaml``'s ``features.pipelines``. Each of those parts is done
on every request that sets the job up, unless it is done already, so a
part one request failed at is done by the next. A job found under
``<slug>-documents`` that does not run this system's documents script with
one ``--config``, the ingest job's, read as the launcher reads it at start
(:func:`~auto_ontology.hopsworks.launch.launch_arguments`), is left alone.
Nor is a documents job made, scheduled, recorded or started whose default
arguments, or the ingest job's it is made of, do not name one
``ontology.yaml`` with a ``--config`` that is not blank, nor started by
:func:`start_pipeline_job` with arguments that, after its defaults, do
not: its launcher refuses to start without one.
"""

from __future__ import annotations

import copy
import logging
import re
import shlex
from dataclasses import dataclass
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

#: Execution states that mean a run is pending or under way.
ACTIVE_STATES = frozenset(
    {
        "INITIALIZING",
        "INITIALIZATION_FAILED",
        "SUBMITTED",
        "RUNNING",
        "AGGREGATING_LOGS",
        "STARTING_APP_MASTER",
        "APP_MASTER_START_FAILED",
        "PENDING",
        "NEW",
        "NEW_SAVING",
        "ACCEPTED",
        "STOPPING",
    }
)


class UnknownJobError(KeyError):
    """``ontology.yaml`` names no job for that pipeline step."""


def _api() -> Any:
    from auto_ontology.hopsworks.client import login

    return login().get_job_api()


def _job(step: str) -> Any:
    from auto_ontology.hopsworks.config import current

    name = current().jobs.get(step)
    if not name:
        raise UnknownJobError(step)
    return _api().get_job(name)


def _latest(job: Any) -> Any | None:
    executions = job.get_executions()
    if not executions:
        return None
    return max(executions, key=lambda execution: execution.submission_time or "")


def _latest_state(job: Any) -> str | None:
    latest = _latest(job)
    return None if latest is None else str(latest.state).upper()


def is_running(step: str, *, argument: str | None = None) -> bool:
    """Whether ``step``'s job has an execution queued or running, and with
    ``argument``, one run with that argument. False on any error."""
    try:
        latest = _latest(_job(step))
        if latest is None or str(latest.state).upper() not in ACTIVE_STATES:
            return False
        return argument is None or argument in shlex.split(latest.args or "")
    except Exception:
        logger.exception("Could not read the state of the %s job", step)
        return False


def run_arguments(job: Any, args: str | None) -> str | None:
    """``args`` after the job's default arguments, which carry ``--config``.

    Hopsworks runs an execution with its own arguments *instead of* the
    defaults, so extra arguments must repeat them.
    """
    defaults = ((job.config or {}).get("defaultArgs") or "").strip()
    if not args:
        return None
    return f"{defaults} {args}".strip()


def start_pipeline_job(step: str, args: str | None = None) -> bool:
    """Start ``step``'s job unless it already has an active execution.

    Returns whether a run was started. Raises :class:`UnknownJobError` for a
    step ``ontology.yaml`` does not name, :class:`SetupError` for a step of
    :data:`~auto_ontology.hopsworks.launch.CONFIG_REQUIRED` whose run's
    arguments, its defaults or ``args`` after them, do not name one
    ``ontology.yaml`` (:func:`_config_argument`), and whatever the
    hopsworks client raises when the job cannot be started.
    """
    return _start(_job(step), step, args)


def _start(job: Any, step: str, args: str | None = None) -> bool:
    from auto_ontology.hopsworks.launch import CONFIG_REQUIRED

    arguments = run_arguments(job, args)
    if step in CONFIG_REQUIRED:
        effective = (
            arguments
            if arguments is not None
            else (job.config or {}).get("defaultArgs")
        )
        try:
            _config_argument(effective)
        except ValueError as refused:
            raise SetupError(
                f"the {step} job is not started: its arguments "
                f"{effective or 'none'!r} do not name one ontology.yaml ({refused})"
            ) from refused
    if _latest_state(job) in ACTIVE_STATES:
        logger.info("The %s job is already active; not starting another run", step)
        return False
    job.run(args=arguments, await_termination=False)
    logger.info("Started the %s job", step)
    return True


DOCUMENTS = "documents"
INGEST = "ingest"
#: Quartz's days of the week, numbered from 1.
_DAYS = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")


@dataclass(frozen=True)
class DocumentsJob:
    """The system's documents job as :func:`documents_job` left it: whether
    it ``exists``, whether the call ``created`` and ``started`` it, its
    quartz ``schedule`` and ``next_run`` (``None`` when it is not
    scheduled), and ``error``, what of making, setting up or starting it
    failed. ``conflict`` marks a job under its name that is not this
    system's, which is neither recorded nor started."""

    name: str
    exists: bool = False
    created: bool = False
    started: bool = False
    schedule: str | None = None
    next_run: datetime | None = None
    error: str | None = None
    conflict: bool = False


class SetupError(Exception):
    """A part of the documents job's setup that the app cannot do; the
    message says what to do instead."""


def _next_day(day: str) -> str | None:
    if day.isdigit() and 1 <= int(day) <= 7:
        return str(int(day) % 7 + 1)
    if day.upper() in _DAYS:
        return _DAYS[(_DAYS.index(day.upper()) + 1) % 7]
    return None


def half_an_hour_after(cron: str) -> str | None:
    """The quartz ``cron`` expression half an hour later, for one that fires
    at a fixed minute of a fixed hour; one that then passes midnight only
    when it fires every day, or on days of the week named one by one, which
    move to the next day. ``None`` for any other, such as a day of the
    month or a range of days after 23:30, or several hours."""
    fields = cron.split()
    if len(fields) not in (6, 7) or not (fields[1].isdigit() and fields[2].isdigit()):
        return None
    minutes = int(fields[2]) * 60 + int(fields[1]) + 30
    fields[1], fields[2] = str(minutes % 60), str(minutes // 60 % 24)
    if minutes < 24 * 60:
        return " ".join(fields)
    day_of_month, month, day_of_week = fields[3:6]
    if month != "*" or fields[6:] not in ([], ["*"]):
        return None
    if {day_of_month, day_of_week} == {"*", "?"}:
        return " ".join(fields)
    if day_of_month != "?":
        return None
    days = [_next_day(day) for day in day_of_week.split(",")]
    if None in days:
        return None
    fields[5] = ",".join(str(day) for day in days)
    return " ".join(fields)


def _ingest(api: Any, config: Any) -> Any | None:
    return api.get_job(config.jobs.get(INGEST) or f"{config.name}-{INGEST}")


def _script(path: Any) -> str:
    """A job's ``appPath`` without its scheme and authority."""
    return re.sub(r"^[a-z]+://[^/]*", "", str(path or ""))


def _config_argument(args: Any) -> str | None:
    """The ``--config`` of a documents job's default arguments as its
    launcher reads it at start. Raises ``ValueError`` for arguments that
    name none, a blank one or more than one, or that cannot be read."""
    from auto_ontology.hopsworks.launch import launch_arguments

    return launch_arguments(shlex.split(str(args or "")), required=True)[0]


def _unconfigured(name: str, job: Any) -> str | None:
    """Why the documents job ``job`` is neither set up nor started: its
    default arguments do not name one ``ontology.yaml``
    (:func:`_config_argument`); ``None`` when they do."""
    args = (job.config or {}).get("defaultArgs")
    try:
        _config_argument(args)
    except ValueError as refused:
        return (
            f"{name} is neither set up nor started: its arguments "
            f"{args or 'none'!r} do not name one ontology.yaml ({refused}). "
            "Give it the ingest job's --config."
        )
    return None


def _documents_settings(ingest: Any) -> dict[str, Any]:
    """The documents job's settings as the app makes them of the ingest job's:
    its own, running ``documents.py`` beside ``ingest.py``. Raises
    ``ValueError`` for an ingest job that does not run ``jobs/ingest.py``."""
    settings = copy.deepcopy(ingest.config or {})
    app = str(settings.get("appPath") or "")
    if not app.endswith("/ingest.py"):
        raise ValueError(f"the ingest job runs {app or 'nothing'}, not jobs/ingest.py")
    settings["appPath"] = app.removesuffix("ingest.py") + "documents.py"
    return settings


def _foreign(name: str, job: Any, ingest: Any | None) -> str | None:
    """Why ``job``, found under ``name`` with ``ontology.yaml`` naming no
    documents job, is not this system's: it does not run the script and the
    one ``--config`` the app gives the documents job it makes of the ingest
    job; ``None`` when it does."""
    settings = job.config or {}
    try:
        ours = _documents_settings(ingest) if ingest is not None else None
        config_path = _config_argument(settings.get("defaultArgs"))
        if ours is not None and (_script(settings.get("appPath")), config_path) == (
            _script(ours["appPath"]),
            _config_argument(ours.get("defaultArgs")),
        ):
            return None
    except ValueError:
        pass
    return (
        f"{name} is a job of the project that is not this system's documents "
        f"job: it runs {settings.get('appPath') or 'nothing'} with the arguments "
        f"{settings.get('defaultArgs') or 'none'!r}. Rename or delete it, or name "
        "this system's documents job in ontology.yaml's jobs."
    )


def _from_ingest(api: Any, ingest: Any | None, name: str) -> Any:
    """``name`` created from the ingest job's configuration. Raises
    :class:`UnknownJobError` without an ingest job, ``ValueError`` for one
    that does not run the system's ``jobs/ingest.py``, :class:`SetupError`
    for one whose default arguments do not name one ``ontology.yaml``
    (:func:`_config_argument`), and what the client raises."""
    if ingest is None:
        raise UnknownJobError(INGEST)
    settings = _documents_settings(ingest)
    args = settings.get("defaultArgs")
    try:
        _config_argument(args)
    except ValueError as refused:
        raise SetupError(
            f"the ingest job's arguments {args or 'none'!r} do not name one "
            f"ontology.yaml ({refused}), and {name} would be made with them; "
            "give the ingest job its --config"
        ) from refused
    if "appName" in settings:
        settings["appName"] = name
    return api.create_job(name, settings)


def _schedule(job: Any, ingest: Any | None, name: str) -> None:
    """Schedule ``job`` half an hour after ingest when ingest is scheduled
    and ``job`` is not. Raises :class:`SetupError` for an ingest schedule
    :func:`half_an_hour_after` cannot follow, and what the client raises."""
    found = getattr(ingest, "job_schedule", None)
    if (
        _scheduled(job)[0] is not None
        or found is None
        or not getattr(found, "enabled", True)
    ):
        return
    cron = half_an_hour_after(found.cron_expression)
    if cron is None:
        raise SetupError(
            f"ingest runs on {found.cron_expression!r}, which the documents job "
            f"cannot follow half an hour later; schedule {name} by hand"
        )
    job.schedule(cron)


def _name(name: str) -> None:
    """Name the job in ``ontology.yaml``'s ``jobs``."""
    from auto_ontology.hopsworks import ontology_yaml

    def named(document: dict[str, Any]) -> None:
        document["jobs"] = {**(document.get("jobs") or {}), DOCUMENTS: name}

    ontology_yaml.update(named)


def _record(api: Any, name: str, job: Any) -> None:
    """Record the job in ``system.yaml``'s ``features.pipelines``, with its
    schedule and its creator, whom a scheduled run runs as."""
    from auto_ontology.hopsworks.config import system_directory
    from auto_ontology.hopsworks.current_files import text
    from auto_ontology.hopsworks.system_record import SystemRecord

    # create_job's answer names no creator; the job read back does.
    creator = getattr(job, "creator", None) or getattr(
        api.get_job(name), "creator", None
    )
    if isinstance(creator, dict):
        creator = creator.get("username")
    found = {"name": name, "schedule": _scheduled(job)[0], "creator": creator}
    SystemRecord(system_directory(), text=text).record_pipeline(
        DOCUMENTS, {key: value for key, value in found.items() if value}
    )


def _set_up(
    api: Any, config: Any, name: str, job: Any, ingest: Any | None
) -> list[str]:
    """Each part of the job's setup the app owns, done unless it is done
    already, so that a part a request left undone is done by the next: its
    schedule, its name in ``ontology.yaml`` and its record in
    ``system.yaml``. Answers why each part that failed did."""
    parts = [lambda: _schedule(job, ingest, name)]
    if config.jobs.get(DOCUMENTS) != name:
        parts.append(lambda: _name(name))
    parts.append(lambda: _record(api, name, job))
    problems = []
    for part in parts:
        try:
            part()
        except Exception as error:
            logger.exception("Could not set up the documents job %s", name)
            problems.append(_reason(error))
    return problems


def _scheduled(job: Any) -> tuple[str | None, datetime | None]:
    found = getattr(job, "job_schedule", None)
    if found is None or not getattr(found, "enabled", True):
        return None, None
    return found.cron_expression, getattr(found, "next_execution_date_time", None)


def documents_job(*, create: bool = False, start: bool = False) -> DocumentsJob:
    """The system's documents job, named in ``ontology.yaml`` or else
    ``<slug>-documents``. With ``create``, made from the ingest job's
    configuration when it does not exist, and set up (:func:`_set_up`):
    scheduled half an hour after a scheduled ingest, named in
    ``ontology.yaml`` and recorded in ``system.yaml``. With ``start``,
    started unless it has an active execution. A job found under
    ``<slug>-documents`` while ``ontology.yaml`` names none, which does not
    run this system's documents script with its configuration, is neither
    recorded nor started: the answer's ``conflict`` and ``error`` say what
    it runs. Nor is a job, found or to be made, whose default arguments do
    not name one ``ontology.yaml``: ``error`` says so. Never raises: what
    failed is the answer's ``error``."""
    from auto_ontology.hopsworks.config import current

    config = current()
    named = config.jobs.get(DOCUMENTS)
    name = named or f"{config.name}-{DOCUMENTS}"
    job = None
    created = started = False
    problems: list[str] = []
    try:
        api = _api()
        job = api.get_job(name)
        ingest = None
        if create or (job is not None and not named):
            ingest = _ingest(api, config)
        if job is not None and not named:
            foreign = _foreign(name, job, ingest)
            if foreign is not None:
                return DocumentsJob(name, exists=True, error=foreign, conflict=True)
        if job is None and create:
            job = _from_ingest(api, ingest, name)
            created = True
        if job is None:
            return DocumentsJob(name)
        unconfigured = _unconfigured(name, job)
        if unconfigured is not None:
            schedule, next_run = _scheduled(job)
            return DocumentsJob(
                name, True, schedule=schedule, next_run=next_run, error=unconfigured
            )
        if create:
            problems = _set_up(api, config, name, job, ingest)
        if start:
            started = _start(job, DOCUMENTS)
    except Exception as error:
        logger.exception("Could not make or start the documents job %s", name)
        problems.append(_reason(error))
    if job is None:
        return DocumentsJob(name, error="; ".join(problems))
    schedule, next_run = _scheduled(job)
    return DocumentsJob(
        name,
        True,
        created,
        started,
        schedule,
        next_run,
        "; ".join(problems) or None,
    )


def _reason(error: Exception) -> str:
    if isinstance(error, UnknownJobError):
        return (
            "the system has no ingest job to make the documents job from; "
            "rebuild the system with the ontology factory"
        )
    if isinstance(error, SetupError):
        return str(error)
    return f"{type(error).__name__}: {error}"
