# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The system's semantic project, published from the ontology (plan D40).

One semantic project per system, rooted at ``Resources/ontology/<slug>/semantic``,
which every member can read, named as ``ontology.yaml`` says (the system's
name made valid by default) and ``FOLLOW`` unless it says ``PINNED``. It is
created on first use (:func:`ensure_project`) and recorded in
``system.yaml``. A project found under its name, or by the id
``system.yaml`` records, is the system's only while it is rooted there; one
rooted elsewhere, or a recorded id that no longer names a project, stops the
publication before anything is written or recorded
(:class:`ProjectConflict`).

An existing project the system adopted (``semantic_project.root`` in
``ontology.yaml``) is rooted where it is and keeps its own mode: it is never
created, recorded ``created: false`` so deleting the system keeps it, and
refused while its ``models/generated.yml`` was generated from another system.

Its files, and who writes them:

  models/generated.yml                    this module, replaced whole
  models/saved/<name>.sql                 this module: the certified
                                          questions, each marked with the
                                          system that wrote it
  models/drafted/<dataset>.<metric>.yml   the app, on a confirmed draft; a
                                          publication deletes one whose
                                          dataset no file declares any
                                          more, or that the layer refuses
  anything else                           people, in Hopsworks; never touched

A publication (:func:`publish`) validates every file it writes as unsaved
buffers over the stored files, leaves out what the layer refuses and says
so, saves each changed file with the ETag read (``If-None-Match: *`` for a
new one) and compiles the project. A saved query this system wrote that the
publication no longer carries, and a drafted file it leaves out, is deleted
first, then the generated file is saved, then the saved queries, so that a
compile in between reads no saved query or drafted metric of a dataset or a
metric that is gone. Its three ways of failing are handled apart:

  412 on a save       someone else wrote the file: put back the files this
                      attempt deleted, read the files again and start over,
                      and after :data:`SAVE_ATTEMPTS` restore what this run
                      wrote
  refused or raised   a later attempt the layer refuses, or a read, save or
                      validation that raises, restores what this run wrote
  INVALID build       restore what each file held, only when its ETag is
                      still the one this run saved, and compile again
  unknown outcome     a compile that timed out or failed in flight: the
                      project's builds are read before anything is decided

In ``PINNED`` nothing is served until a build is promoted, so the first valid
build is promoted once; after that only people promote. A build the project
makes current, which the gateway does not answer from, or from a build
compiled after it, within the gateway's session time and
:data:`SERVING_MARGIN_SECONDS` (:func:`serving_wait`), fails the
publication. Once the build is served, each generated metric must pass
Trino's analysis in a query of no row, and the ones it refuses are left out
by a second publication; one the gateway refuses as written is asked again
for as long, since a replica may still answer from the build before, and
stays unchecked if it is still refused (:func:`refused_metrics`); a probe
that times out, is refused access or meets a failing service checks
nothing, and the metrics stay. Then the
stored questions are checked against it
(:class:`~auto_ontology.hopsworks.semantic_suggest.Suggester`), the certified
ones that answer, and those a failure left unchecked, are carried as saved
queries, and the graph mirrors the served build
(:func:`~auto_ontology.hopsworks.semantic_mirror.mirror`). Probes and checks
run as the job's Hopsworks login and keep no row.

A system whose generated file would pass the 1 MiB a definition file may
hold stops with that message (:class:`TooLarge`).
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from auto_ontology.hopsworks.semantic_bridge import SAVED, Suggestion, written_by
from auto_ontology.hopsworks.semantic_generate import (
    DRAFTED,
    GENERATED,
    MAX_FILE_BYTES,
    Ask,
    Generated,
    Key,
    Previous,
    Reserved,
    Schema,
    generate,
    reserved,
)
from auto_ontology.hopsworks.semantic_project import (
    FINAL,
    Build,
    FileChanged,
    Issue,
    ProbeFailed,
    Project,
    StoredFile,
    status_of,
)
from auto_ontology.hopsworks.semantic_sql import probe
from auto_ontology.hopsworks.semantic_suggest import Suggester
from auto_ontology.utils.plural import plural

logger = logging.getLogger(__name__)

SKIPPED = "skipped: "
HEADER = (
    "# Generated from the ontology of system {system}. Each publication replaces\n"
    "# this file whole: write your own definitions in another file under models/.\n"
)

#: Saves tried when someone else keeps writing the files.
SAVE_ATTEMPTS = 3
#: Validations of one publication, each leaving out what the last refused.
VALIDATE_ROUNDS = 8
#: Validations refused as busy (HTTP 429) before the publication gives up.
BUSY_ATTEMPTS = 4
_BUSY = 429
#: How long a compile whose outcome is unknown is waited for, read from the
#: project's builds.
OUTCOME_WAIT_SECONDS = 180.0
#: The gateway's session time when it does not say (``sessionCacheSeconds``
#: of the chart), and what a wait for a newly served build adds to it.
SESSION_SECONDS = 60
SERVING_MARGIN_SECONDS = 30.0
POLL_SECONDS = 5.0


def serving_wait(session_seconds: int | None) -> float:
    """How long a newly served build may take to reach a caller: the
    gateway keeps each caller's view of a project, and with it the build it
    answers from, for ``session_seconds``, as the gateway advertises it."""
    return float(session_seconds or SESSION_SECONDS) + SERVING_MARGIN_SECONDS


class TooLarge(Exception):
    """The generated file would pass what one definition file may hold."""


class ProjectConflict(Exception):
    """The semantic project ``system.yaml`` records no longer exists, or the
    one found is not rooted at the system's root."""


@dataclass
class Clock:
    sleep: Callable[[float], None] = time.sleep
    now: Callable[[], float] = time.monotonic


@dataclass
class Published:
    """What a publication did: the build it made, ``None`` when it made
    none, and the definitions as it saved them."""

    build: Build | None
    generated: Generated | None = None
    report: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.build is not None and self.build.status == "VALID"


Make = Callable[[Reserved, Previous], Generated]

#: The states of a :class:`Publication`.
PUBLISHED = "published"
PUBLICATION_SKIPPED = "skipped"
PUBLICATION_FAILED = "failed"


@dataclass(frozen=True)
class Publication:
    """What became of a run's publication of the system's semantic project.

    ``published`` when each publication of the run made a valid build,
    served or waiting for a person to promote it; ``skipped`` when there was
    nothing to publish to: the semantic layer is switched off, or the
    system's feature store was not compiled; ``failed`` otherwise: an error,
    nothing published, an ``INVALID`` or ``FAILED`` build, one whose outcome
    stayed unknown, or a build the project made current that the gateway did
    not answer from within :func:`serving_wait`. ``project`` is the system's
    semantic project once it was found or created.
    """

    state: str
    project: Project | None = None
    report: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return self.state == PUBLICATION_FAILED


def _issues(build: Build, limit: int = 20) -> list[str]:
    lines = [f"  {issue}" for issue in build.issues[:limit]]
    if len(build.issues) > limit:
        lines.append(f"  and {len(build.issues) - limit} more")
    return lines


def _validate(project: Project, files: Mapping[str, str | None], clock: Clock) -> Build:
    for attempt in range(BUSY_ATTEMPTS):
        try:
            return project.validate(files)
        except Exception as error:
            if status_of(error) != _BUSY or attempt == BUSY_ATTEMPTS - 1:
                raise
            clock.sleep(2.0 * 2**attempt)
    raise AssertionError("unreachable")


@dataclass
class _Stored:
    """The project's files as one attempt read them: the text of every
    definition file the generator must not take a name of, and the version
    of each file the publication writes or may delete."""

    others: dict[str, str] = field(default_factory=dict)
    #: The generated file and this system's saved queries, by path.
    own: dict[str, StoredFile] = field(default_factory=dict)
    #: The files of confirmed drafts, by path, which are among ``others``.
    drafted: dict[str, StoredFile] = field(default_factory=dict)

    def declared(self) -> set[str]:
        """The tables the files people wrote declare."""
        return reserved(
            {
                path: text
                for path, text in self.others.items()
                if path not in self.drafted
            }
        ).tables


@dataclass(frozen=True)
class _Valid:
    """The files a publication saves, and the drafted files it deletes, with
    why."""

    files: dict[str, str]
    left: dict[str, str]


def _orphaned(
    stored: _Stored,
    generated: Generated,
    declared: set[str],
    refused: Mapping[str, str],
) -> dict[str, str]:
    """The drafted files that add to a dataset neither ``generated`` nor a
    file people wrote declares, with why: the layer's reason for a dataset it
    refused (``refused``, by name), which ``generated`` then left out."""
    found = {}
    datasets = {dataset.name for dataset in generated.datasets} | declared
    for path, read in stored.drafted.items():
        gone = sorted(set(reserved({path: read.content or ""}).fields) - datasets)
        if not gone:
            continue
        found[path] = "; ".join(
            f"the semantic layer refuses its dataset {name}: {refused[name]}"
            if name in refused
            else f"no file declares its dataset {name} any more"
            for name in gone
        )
    return found


def _drafted_path(issue: Issue, drafted: Mapping[str, StoredFile]) -> str | None:
    """The drafted file ``issue`` is about: by its file, or by the
    calculation it names, as ``<dataset>.<metric>`` names a drafted file."""
    if issue.file in drafted:
        return issue.file
    element = issue.element or ""
    if issue.file is None and element.startswith("calculation:"):
        path = f"{DRAFTED}{element.removeprefix('calculation:')}.yml"
        return path if path in drafted else None
    return None


def _validated(
    project: Project,
    generated: Generated,
    stored: _Stored,
    report: list[str],
    clock: Clock,
) -> _Valid | None:
    """The files of ``generated`` once the layer accepts them as unsaved
    buffers over the stored files, the saved queries this system wrote left
    out unless ``generated`` carries them again, its refused elements
    dropped, and the drafted files left out that add to a dataset no file
    declares any more or that the layer refuses; ``None`` when the layer
    refuses something else, which this cannot fix."""
    stale = [path for path in stored.own if path != GENERATED]
    declared = stored.declared()
    left: dict[str, str] = {}
    refused: dict[str, str] = {}
    for _ in range(VALIDATE_ROUNDS):
        files = generated.files()
        for path, why in _orphaned(stored, generated, declared, refused).items():
            left.setdefault(path, why)
        checked = _validate(project, {**dict.fromkeys([*stale, *left]), **files}, clock)
        problems = [
            issue
            for issue in checked.issues
            if issue.level == "ERROR"
            or (issue.rule == "UNSUPPORTED" and issue.file in files)
        ]
        if not problems:
            return _Valid(files, left)
        dropped = False
        foreign = []
        for issue in problems:
            why = f"{issue.rule}: {issue.message}"
            ours = issue.file in files or (issue.file is None and issue.element)
            if ours and issue.element and generated.drop(issue.element, why):
                if issue.element.startswith("dataset:"):
                    refused[issue.element.removeprefix("dataset:")] = why
                dropped = True
                continue
            drafted = _drafted_path(issue, stored.drafted)
            if drafted is not None and issue.level == "ERROR":
                dropped |= drafted not in left
                left.setdefault(drafted, why)
            elif not (ours and issue.element) and issue.level == "ERROR":
                foreign.append(issue)
        if foreign or not dropped:
            report.append(
                "nothing published: the semantic layer refuses what the generated "
                "files cannot leave out"
            )
            report += [f"  {issue}" for issue in (foreign or problems)[:20]]
            return None
    report.append(f"nothing published: still refused after {VALIDATE_ROUNDS} rounds")
    return None


def _stored(project: Project, system: str) -> _Stored:
    found = _Stored()
    for listed in project.list_files():
        path = listed.path
        if path == GENERATED or (path.startswith(SAVED) and path.endswith(".sql")):
            read = project.read_file(path)
            if read is None:
                continue
            if path == GENERATED or written_by(read.content, system):
                found.own[path] = read
                continue
            found.others[path] = read.content or ""
        elif path.endswith(".sql"):
            # A saved query takes its file's name, which is all a name needs.
            found.others[path] = ""
        elif path.endswith((".yml", ".yaml")):
            read = project.read_file(path)
            if read is not None and read.content is not None:
                found.others[path] = read.content
                if path.startswith(DRAFTED):
                    found.drafted[path] = read
    return found


def newest(project: Project) -> int | None:
    """The id of the build the project started last, the first listed;
    ``None`` before any. A compile of files an earlier build compiled
    reuses that build, which is then the newest under its old id: build ids
    name builds and say nothing of their order."""
    builds = project.builds()
    return builds[0].id if builds else None


def compiled(
    project: Project,
    before: int | None,
    clock: Clock,
    report: list[str] | None = None,
) -> Build | None:
    """The build a compile made. When its outcome is unknown, the builds are
    read until the one listed newest is final and another than ``before``,
    what :func:`newest` gave before the files were written; ``None`` when
    none is in :data:`OUTCOME_WAIT_SECONDS`. ``report`` gets a line for each
    failure."""
    said = report if report is not None else []
    try:
        return project.compile()
    except Exception as error:
        logger.warning("The compile's outcome is unknown", exc_info=True)
        said.append(f"the compile's outcome is unknown ({error}); reading the builds")
    started = clock.now()
    while True:
        try:
            head = next(iter(project.builds()), None)
        except Exception as error:
            said.append(f"cannot read the builds: {error}")
            head = None
        if head is not None and head.id != before and head.status in FINAL:
            return head if head.status == "VALID" else project.build(head.id)
        if clock.now() - started >= OUTCOME_WAIT_SECONDS:
            return None
        clock.sleep(POLL_SECONDS)


@dataclass(frozen=True)
class _Written:
    """A file the publication changed: what it held before (``None`` for a file
    it created) and the ETag of what it holds now (``None`` once deleted)."""

    path: str
    before: StoredFile | None
    etag: str | None


def _save(
    project: Project,
    valid: _Valid,
    stored: _Stored,
    written: list[_Written],
) -> None:
    """Delete the stale saved queries and the drafted files left out, then
    save the generated file, then the saved queries that changed, adding
    each to ``written``. Raises :class:`FileChanged` when someone else wrote
    one of them."""
    files = valid.files
    gone = {path: stored.own[path] for path in stored.own if path not in files}
    gone |= {path: stored.drafted[path] for path in valid.left}
    for path in sorted(gone):
        found = gone[path]
        project.delete_file(path, found.etag or "")
        written.append(_Written(path, found, None))
    for path in sorted(files, key=lambda path: (path != GENERATED, path)):
        before = stored.own.get(path)
        if before is not None and before.content == files[path]:
            continue
        saved = project.save_file(
            path, files[path], before.etag if before is not None else None
        )
        written.append(_Written(path, before, saved.etag))


def publish(
    project: Project,
    make: Make,
    clock: Clock | None = None,
    *,
    system: str,
    owner: str | None = None,
) -> Published:
    """Generate the files (``make`` of the other files' names and the stored
    generated file), validate, save and compile them, as the module says.
    ``system`` is the ontology system whose saved queries the project holds.

    ``owner`` is the system an adopted project's generated file must come
    from: each attempt checks the file it read, the version whose ETag
    guards its save, so a file another system saved in the meantime is never
    replaced.

    Raises :class:`TooLarge` for a file past :data:`MAX_FILE_BYTES`,
    :class:`ProjectConflict` for a file of another system than ``owner``, and
    what the client raises for a read, a save or a validation; never for the
    compile, whose failures are in the report.
    """
    clock = clock or Clock()
    report: list[str] = []
    written: list[_Written] = []
    before: int | None = None
    for _ in range(SAVE_ATTEMPTS):
        attempt = len(written)
        try:
            stored = _stored(project, system)
            generated_file = stored.own.get(GENERATED)
            if owner is not None:
                _refuse_foreign(project, generated_file, owner)
            generated = make(
                reserved(stored.others),
                Previous.parse(
                    generated_file.content if generated_file is not None else None
                ),
            )
            valid = _validated(project, generated, stored, report, clock)
            if valid is None:
                if written:
                    _restore(project, written, report, clock)
                return Published(None, generated, [*generated.report, *report])
            files = valid.files
            size = len(files[GENERATED].encode("utf-8"))
            if size > MAX_FILE_BYTES:
                raise TooLarge(
                    f"the generated semantic project is {size} bytes, past the "
                    f"{MAX_FILE_BYTES} bytes one definition file may hold; this "
                    "version stops here (about 155 tables of 25 columns, or 480 "
                    "narrow ones, fit)"
                )
            before = newest(project)
            _save(project, valid, stored, written)
        except FileChanged as changed:
            report.append(f"{changed}; reading the semantic project again")
            _put_back(project, written, attempt, report)
            continue
        except Exception:
            if written:
                try:
                    _restore(project, written, report, clock)
                except Exception:
                    logger.exception("Could not restore the files this run wrote")
            raise
        report += [
            f"drafted metric {path} deleted: {why}"
            for path, why in sorted(valid.left.items())
        ]
        build = compiled(project, before, clock, report)
        report = [*generated.report, *report]
        if build is None:
            report.append(
                f"no build of the published files appeared in "
                f"{OUTCOME_WAIT_SECONDS:.0f} s; the next compile decides"
            )
            return Published(None, generated, report)
        if build.status == "INVALID":
            report.append(f"build {build.id} is INVALID:")
            report += _issues(build)
            if not written:
                report.append("the files are what they were before this run")
            else:
                _restore(project, written, report, clock)
            return Published(build, generated, report)
        if build.status == "FAILED":
            report.append(
                f"build {build.id} FAILED; the files stay and the next compile "
                "tries them again:"
            )
            report += _issues(build)
            return Published(build, generated, report)
        report.append(
            f"published {GENERATED} and "
            f"{plural(len(files) - 1, 'saved query', 'saved queries')} as build "
            f"{build.id}"
        )
        if project.deployment_mode == "PINNED" and project.current_build_id is None:
            project.promote(build.id)
            report.append(
                f"build {build.id} promoted: the first valid build of a PINNED "
                "project; from now on people promote"
            )
        return Published(build, generated, report)
    report.append("nothing published: the semantic project's files kept changing")
    if written:
        _restore(project, written, report, clock)
    return Published(None, None, report)


def _put_back(
    project: Project, written: list[_Written], attempt: int, report: list[str]
) -> None:
    """Create again each file deleted since ``written[attempt]``, before the
    next attempt reads the files and decides afresh, and take it out of
    ``written``. One created again meanwhile is left as it is."""
    for change in [c for c in written[attempt:] if c.etag is None and c.before]:
        try:
            project.save_file(change.path, change.before.content or "", None)
        except FileChanged:
            report.append(f"{change.path} was created again meanwhile: left as it is")
        written.remove(change)


def _restore(
    project: Project,
    written: Sequence[_Written],
    report: list[str],
    clock: Clock,
) -> None:
    """Put back what each file this run wrote held before, last written
    first, when it still holds what this run wrote, and compile that."""
    before = newest(project)
    left: set[str] = set()
    for change in reversed(written):
        current = project.read_file(change.path)
        if (current.etag if current is not None else None) != change.etag:
            left.add(change.path)
            continue
        try:
            if change.before is None:
                project.delete_file(change.path, change.etag or "")
            else:
                project.save_file(
                    change.path,
                    change.before.content or "",
                    change.etag,
                )
        except FileChanged:
            left.add(change.path)
    if left:
        report.append(
            f"{', '.join(sorted(left))} changed since this run wrote them: left as "
            "they are; the project keeps serving its last valid build"
        )
    if left == {change.path for change in written}:
        return
    again = compiled(project, before, clock, report)
    status = f"; build {again.id} is {again.status}" if again is not None else ""
    report.append(
        f"the {'other ' if left else ''}files this run wrote are restored to what "
        f"they held before{status}"
    )


@dataclass(frozen=True)
class Awaited:
    """How a wait for a build to be served ended: ``failed``, a report line
    when it was not served; ``seconds``, how long a newly served build may
    take to reach a caller (:func:`serving_wait`)."""

    seconds: float
    failed: str | None = None


def _compiled_after(project: Project, served: int, build: Build) -> bool:
    """Whether the build ``served`` was compiled after ``build``: listed
    before it among the project's builds, newest first. Such a build
    compiled the files ``build`` did, unless someone changed them since."""
    order = [found.id for found in project.builds()]
    return (
        served in order
        and build.id in order
        and order.index(served) < order.index(build.id)
    )


def await_serving(
    project: Project, build: Build, clock: Clock, table: str | None = None
) -> Awaited:
    """Wait until ``project`` answers from ``build``, or from a build
    compiled after it, at most :func:`serving_wait` of the session time the
    gateway advertises. ``table``, a table ``build`` has, is the one table
    of the catalog each look after the first reads."""
    started = clock.now()
    try:
        first = project.serving()
    except Exception as error:
        return Awaited(serving_wait(None), f"cannot tell which build answers: {error}")
    wait = serving_wait(first.session_seconds)
    served = first.build_id
    # The builds seen served that were not compiled after ``build``: one
    # listed later as the newest again compiled the files it did before.
    before: set[int] = set()
    while True:
        try:
            if served is not None and served not in before:
                if served == build.id or _compiled_after(project, served, build):
                    return Awaited(wait)
                before.add(served)
        except Exception as error:
            return Awaited(wait, f"cannot tell which build answers: {error}")
        if clock.now() - started >= wait:
            return Awaited(
                wait,
                f"build {build.id} was not answering after {wait:.0f} s; its "
                "metrics were not checked",
            )
        clock.sleep(POLL_SECONDS)
        try:
            served = project.serving_build(table)
        except Exception as error:
            return Awaited(wait, f"cannot tell which build answers: {error}")


def refused_metrics(
    project: Project,
    generated: Generated,
    clock: Clock,
    wait: float = serving_wait(None),
) -> tuple[dict[str, str], str | None]:
    """The generated metrics, as ``<dataset>.<metric>``, that Trino's
    analysis fails on the served build in a query of no row, with why
    (:meth:`~auto_ontology.hopsworks.semantic_project.Project.refuses`), and
    a report line for the metrics left unchecked.

    A probe the gateway refuses as written is asked again every
    :data:`POLL_SECONDS`: the refusal names no build, and a replica still
    answering from the build before refuses a metric this build adds so. A
    metric still refused so after ``wait`` seconds stays unchecked. The
    checks stop at a probe that failed, since the next one would wait as
    long, and leave the metrics not yet refused as they are."""
    found: dict[str, str] = {}
    names = generated.metric_names()
    asked = list(names)
    started = clock.now()
    while True:
        as_written: dict[str, str] = {}
        for index, name in enumerate(asked):
            dataset, _, metric = name.partition(".")
            try:
                refusal = project.refuses(probe(dataset, metric))
            except ProbeFailed as failed:
                left = len(asked) - index + len(as_written)
                return found, (
                    f"the probe of metric {name} failed, so {left} of "
                    f"{plural(len(names), 'metric')} "
                    f"{'was' if left == 1 else 'were'} not checked and "
                    f"{'stays as it is' if left == 1 else 'stay as they are'}: "
                    f"{failed}"
                )
            if refusal is None:
                continue
            if refusal.as_written:
                as_written[name] = refusal.why
            else:
                found[name] = refusal.why
        if not as_written:
            return found, None
        if clock.now() - started >= wait:
            one = len(as_written) == 1
            return found, (
                f"the gateway refused {', '.join(as_written)} as written for "
                f"{wait:.0f} s, as a replica still on the build "
                f"before would, so {'it stays' if one else 'they stay'} "
                f"unchecked: {next(iter(as_written.values()))}"
            )
        clock.sleep(POLL_SECONDS)
        asked = list(as_written)


def without_refused(make: Make, refused: Mapping[str, str]) -> Make:
    """``make`` with the metrics ``refused`` left out, and what reads them,
    so that the next publication does not define them again."""

    def made(names: Reserved, previous: Previous) -> Generated:
        generated = make(names, previous)
        for name, why in refused.items():
            generated.drop_metrics({name}, f"it does not answer a query: {why}")
        return generated

    return made


# ---------------------------------------------------------------------------
# The system's semantic project
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    """Where the system's semantic project is, as objects of the
    ``hopsworks`` client and of the ontology."""

    #: The client's ``SemanticLayerApi``.
    semantic_layer: Any
    #: The system's feature store (``HopsworksFeatureStore``), for the event
    #: times, which the graph does not hold.
    feature_store: Any
    name: str
    mode: str
    #: The root as the project names it, and where this process writes it.
    root: str
    directory: Path
    record: Any
    system: str
    #: An existing project the system writes into and never creates.
    adopted: bool = False


def login_target() -> Target:
    """The system's, as ``ontology.yaml`` places it and the process's login
    reaches it. Raises what the client and the config raise."""
    from auto_ontology.hopsworks.client import login
    from auto_ontology.hopsworks.config import load
    from auto_ontology.hopsworks.feature_groups import configured_feature_store
    from auto_ontology.hopsworks.ontology_store import semantic_root
    from auto_ontology.hopsworks.system_record import configured_record

    config = load()
    assert config.semantic_project is not None
    directory, root = semantic_root(config)
    return Target(
        semantic_layer=login().get_semantic_layer_api(),
        feature_store=configured_feature_store(),
        name=config.semantic_project.name,
        mode=config.semantic_project.mode,
        root=root,
        directory=directory,
        record=configured_record(),
        system=config.name,
        adopted=config.semantic_project.adopted,
    )


def _semantic_layer_on(semantic_layer: Any) -> bool:
    """Whether the cluster serves the semantic layer, which answers every
    request with 404 while it is switched off."""
    try:
        semantic_layer.get_projects()
    except Exception as error:
        if status_of(error) == 404:
            return False
        raise
    return True


#: What a semantic project's root starts with before its path in the
#: Hopsworks project: a scheme and authority, ``/Projects/<project>/``.
_PROJECT_DIRECTORY = re.compile(r"^(?:hdfs://[^/]*)?/*(?:Projects/[^/]+/)?")


def project_relative(root: str | None) -> str:
    """``root`` as ``Target.root`` names it: relative to the Hopsworks
    project's directory, without a trailing slash; empty for none."""
    return _PROJECT_DIRECTORY.sub("", root or "").rstrip("/")


def find_project(target: Target) -> Any | None:
    """The system's semantic project as the client has it: the one
    ``system.yaml`` records, else the one of its name; ``None`` before it
    exists. Raises :class:`ProjectConflict` when the recorded one no longer
    exists, or the one found is not rooted at ``target.root``: it is then
    another project's, which nothing here may write or record."""
    recorded = target.record.semantic_project() or {}
    if recorded.get("id") is not None:
        found = next(
            (
                project
                for project in target.semantic_layer.get_projects() or ()
                if project.id == recorded["id"]
            ),
            None,
        )
        if found is None:
            raise ProjectConflict(
                f"the semantic project system.yaml records, id {recorded['id']}, no "
                "longer exists; remove semantic_project from system.yaml to publish "
                "the system's again"
            )
    else:
        found = target.semantic_layer.get_project(target.name)
        if found is None:
            return None
    root = project_relative(getattr(found, "root_path", None))
    if root != project_relative(target.root):
        raise ProjectConflict(
            f"semantic project {found.name} (id {found.id}) is rooted at "
            f"{root or 'an unknown root'}, not at the system's {target.root}"
        )
    return found


def ensure_project(target: Target, report: list[str]) -> Project:
    """The system's semantic project, created on first use under
    ``target.root``, whose directory is made first since the root has to
    exist; recorded in ``system.yaml``. Raises :class:`ProjectConflict` as
    :func:`find_project` does, and for an adopted project that does not
    exist or whose generated file another system wrote."""
    found = find_project(target)
    if target.adopted:
        return _adopted(target, found)
    created = found is None
    if found is None:
        target.directory.mkdir(parents=True, exist_ok=True)
        found = target.semantic_layer.create_project(
            target.name, target.root, deployment_mode=target.mode
        )
        report.append(
            f"created semantic project {target.name} ({target.mode}) at {target.root}"
        )
    project = Project(found)
    target.record.record_semantic_project(
        project.id, project.name, target.root, created
    )
    return project


def _adopted(target: Target, found: Any | None) -> Project:
    if found is None:
        raise ProjectConflict(
            f"the adopted semantic project {target.name} does not exist at "
            f"{target.root}"
        )
    project = Project(found)
    _refuse_foreign(project, project.read_file(GENERATED), target.system)
    target.record.record_semantic_project(project.id, project.name, target.root, False)
    return project


def _refuse_foreign(project: Project, stored: Any, system: str) -> None:
    ours = HEADER.format(system=system).splitlines()[0]
    if stored is not None and not (stored.content or "").startswith(ours):
        raise ProjectConflict(
            f"{GENERATED} of semantic project {project.name} was not generated "
            f"from system {system}: another system writes it"
        )


def _event_times(target: Target, schema: Schema) -> dict[Key, str | None]:
    times: dict[Key, str | None] = {}
    for table in schema.tables:
        try:
            info = target.feature_store.feature_group(table.name, table.version)
        except Exception:
            logger.exception(
                "Cannot read feature group %s version %s", table.name, table.version
            )
            info = None
        times[table.key] = info.event_time if info is not None else None
    return times


def _table_of(generated: Generated | None) -> str | None:
    """A dataset of ``generated``, which a look at the served build reads
    alone."""
    return generated.datasets[0].name if generated and generated.datasets else None


def publish_system(
    target: Target,
    database_name: str,
    *,
    ask: Ask | None,
    suggester: Suggester | None,
    clock: Clock | None = None,
) -> Publication:
    """Publish the system's semantic project from the bound graph's
    ``database_name``, the system's feature store.

    Skips with one report line when the semantic layer is switched off.
    Raises :class:`TooLarge`, :class:`ProjectConflict`, and what the client
    and the graph raise.
    """
    from auto_ontology.hopsworks.semantic_generate import read_schema

    clock = clock or Clock()
    if not _semantic_layer_on(target.semantic_layer):
        return Publication(
            PUBLICATION_SKIPPED,
            None,
            [f"{SKIPPED}the semantic layer is not switched on in this cluster"],
        )
    report: list[str] = []
    project = ensure_project(target, report)
    schema = read_schema(database_name)
    times = _event_times(target, schema)
    schema = Schema(
        tuple(replace(t, event_time=times.get(t.key)) for t in schema.tables),
        schema.joins,
    )
    header = HEADER.format(system=target.system)
    owner = target.system if target.adopted else None
    questions = suggester.published(database_name) if suggester is not None else []

    def make_with(saved: Sequence[Suggestion]) -> Make:
        def made(names: Reserved, previous: Previous) -> Generated:
            return generate(
                schema,
                reserved_names=names,
                previous=previous,
                ask=ask,
                saved_queries=saved,
                header=header,
                system=target.system,
            )

        return made

    def ended(state: str, *more: str) -> Publication:
        return Publication(state, project, [*report, *more])

    def published_with(make: Make) -> Published:
        return publish(project, make, clock, system=target.system, owner=owner)

    make = make_with(questions)
    published = published_with(make)
    report += published.report
    if not published.valid or published.build is None:
        return ended(PUBLICATION_FAILED)
    if (
        project.deployment_mode == "PINNED"
        and project.current_build_id != published.build.id
    ):
        return ended(
            PUBLISHED,
            f"build {published.build.id} is not served until a person promotes it; "
            "its metrics are checked once it is",
        )

    def served(made: Published) -> Awaited:
        assert made.build is not None
        return await_serving(project, made.build, clock, _table_of(made.generated))

    waited = served(published)
    if waited.failed is not None:
        return ended(PUBLICATION_FAILED, waited.failed)
    assert published.generated is not None
    refused, unchecked = refused_metrics(
        project, published.generated, clock, waited.seconds
    )
    if unchecked is not None:
        report.append(unchecked)
    if refused:
        report += [
            f"metric {name} does not answer: {why}" for name, why in refused.items()
        ]
        make = without_refused(make, refused)
        again = published_with(make)
        report += again.report
        if not again.valid or again.build is None:
            return ended(PUBLICATION_FAILED)
        published = again
        waited = served(again)
        if waited.failed is not None:
            return ended(PUBLICATION_FAILED, waited.failed)
    if suggester is None:
        return ended(PUBLISHED)
    outcome = suggester.run(project, database_name, published.generated.reported_by())
    report += outcome.report
    carried = outcome.carried()
    if carried == list(questions):
        return ended(PUBLISHED)
    last = published_with(without_refused(make_with(carried), refused))
    report += last.report
    if not last.valid or last.build is None:
        return ended(PUBLICATION_FAILED)
    report.append(
        f"published again with {plural(len(carried), 'saved query', 'saved queries')}"
    )
    waited = served(last)
    if waited.failed is not None:
        return ended(PUBLICATION_FAILED, waited.failed)
    return ended(PUBLISHED)


def publish_compiled(
    databases: Sequence[str], *, suggester: Suggester | None = None
) -> Publication:
    """Publish the system's semantic project from the bound graph with the
    process's Hopsworks login and the strong model, and log the report; the
    publication's ``project`` is for :func:`mirror_served`. ``databases``
    are the compiled ones; only the system's feature store is a source of
    the project, and without it the publication is skipped. Never raises: a
    failure is logged, and is the publication's state."""
    databases = list(databases)
    if not databases:
        return Publication(PUBLICATION_SKIPPED)
    from auto_ontology.hopsworks.semantic_generate import default_ask

    try:
        target = login_target()
        store = target.feature_store.name
    except Exception:
        logger.exception("Cannot publish to the semantic layer")
        return Publication(PUBLICATION_FAILED)
    if store not in databases:
        logger.info(
            "Semantic layer: nothing to publish, feature store %s was not compiled",
            store,
        )
        return Publication(PUBLICATION_SKIPPED)
    try:
        publication = publish_system(
            target, store, ask=default_ask, suggester=suggester
        )
    except (TooLarge, ProjectConflict) as stop:
        logger.error("Semantic layer: %s", stop)
        return Publication(PUBLICATION_FAILED)
    except Exception:
        logger.exception("Could not publish to the semantic layer")
        return Publication(PUBLICATION_FAILED)
    for line in publication.report:
        logger.info("Semantic layer: %s", line)
    if publication.failed:
        logger.error("Semantic layer: the publication failed")
    return publication


def mirror_served(project: Project) -> bool:
    """Make the bound graph mirror the build ``project`` serves
    (:func:`~auto_ontology.hopsworks.semantic_mirror.mirror`); whether it
    wrote. Never raises: a failure is logged, and the app or the next job
    mirrors the build."""
    from auto_ontology.dal.metrics import semantic_mirror_state
    from auto_ontology.hopsworks.semantic_mirror import mirror

    try:
        before = semantic_mirror_state()
        for line in mirror(project):
            logger.info("Semantic layer: %s", line)
        return semantic_mirror_state() != before
    except Exception:
        logger.exception("Could not mirror the served build")
        return False


def system_project() -> Project | None:
    """The system's semantic project with the process's login, ``None``
    before it exists; for the app's look at the served build, which reads
    ``system.yaml`` as it is now (:func:`~auto_ontology.hopsworks.
    system_record.current_record`). Raises :class:`ProjectConflict` as
    :func:`find_project` does: the app reads no other project's build."""
    from auto_ontology.hopsworks.system_record import current_record

    target = replace(login_target(), record=current_record())
    found = find_project(target)
    return Project(found) if found is not None else None
