# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The system's semantic project, published from the ontology (plan D40).

One semantic project per system, in the dbt format, rooted at
``Resources/ontology/<slug>/semantic``, which every member can read, named as
``ontology.yaml`` says (the system's name made valid by default) and
``FOLLOW`` unless it says ``PINNED``. It is created on first use
(:func:`ensure_project`), with ``dbt_project.yml`` and the day time spine's
``models:`` entry written once, and recorded in ``system.yaml``. A project
found under its name, or by the id ``system.yaml`` records, is the system's
only while it is rooted there; one rooted elsewhere, or a recorded id that no
longer names a project, stops the publication before anything is written or
recorded (:class:`ProjectConflict`).

An existing project the system adopted (``semantic_project.root`` in
``ontology.yaml``) is rooted where it is and keeps its own mode and
``dbt_project.yml``: it is never created, recorded ``created: false`` so
deleting the system keeps it, and refused while its ``models/generated.yml``
was generated from another system.

Its files, and who writes them:

  dbt_project.yml, models/time_spine.yml  this module, once
  models/generated.yml                    this module, replaced whole
  models/drafted/<metric>.yml             the app, on a confirmed draft
  anything else under models/             people, in Hopsworks; never touched

A publication (:func:`publish`) is one save, so that no background compile
can serve half of one: the generated file is validated as an unsaved buffer
over the stored files, what the layer refuses is left out and said, the file
is saved with the ETag read (``If-None-Match: *`` the first time), and the
project is compiled. Its three ways of failing are handled apart:

  412 on the save     someone else wrote the file: read it again and start
                      over
  INVALID build       restore what the file held, only when its ETag is still
                      the one this run saved, and compile again
  unknown outcome     a compile that timed out or failed in flight: the
                      project's builds are read before anything is decided

In ``PINNED`` nothing is served until a build is promoted, so the first valid
build is promoted once; after that only people promote. A build the project
makes current, which the gateway does not answer from within
:data:`SERVING_WAIT_SECONDS`, fails the publication. Once the build is
served, each generated metric must answer one query of one row, and the
ones the gateway refuses as written, or Trino's analysis refuses, are left
out by a second publication; a probe that times out, is refused access or
meets a failing service checks nothing, and the metrics stay. Then the
suggested questions are checked against it and carried as saved queries
(:class:`~auto_ontology.hopsworks.semantic_suggest.Suggester`), and the
graph mirrors the served build
(:func:`~auto_ontology.hopsworks.semantic_mirror.mirror`).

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

from auto_ontology.hopsworks.semantic_bridge import Suggestion, saved_query
from auto_ontology.hopsworks.semantic_generate import (
    GENERATED,
    MAX_FILE_BYTES,
    Ask,
    Generated,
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
    ProbeFailed,
    Project,
    status_of,
)
from auto_ontology.hopsworks.semantic_suggest import Suggester

logger = logging.getLogger(__name__)

SKIPPED = "skipped: "
DBT_PROJECT = "dbt_project.yml"
TIME_SPINE = "models/time_spine.yml"
#: The day time spine's ``models:`` entry (``DOCS/sl/time_spine.md``): a
#: cumulative or offset metric needs it (plan fact 11). The feature group
#: ``time_spine_day`` is the factory's to create.
TIME_SPINE_YML = """\
models:
  - name: time_spine_day
    time_spine:
      standard_granularity_column: date_day
    columns:
      - name: date_day
        granularity: day
"""
_DBT_PROJECT_YML = """\
name: {name}
version: "1.0.0"
config-version: 2
profile: hopsworks
model-paths: ["models"]
"""
HEADER = (
    "# Generated from the ontology of system {system}. Each publication replaces\n"
    "# this file whole: write your own definitions in another file under models/.\n"
)

#: Saves tried when someone else keeps writing the file.
SAVE_ATTEMPTS = 3
#: Validations of one publication, each leaving out what the last refused.
VALIDATE_ROUNDS = 8
#: Validations refused as busy (HTTP 429) before the publication gives up.
BUSY_ATTEMPTS = 4
_BUSY = 429
#: How long a compile whose outcome is unknown is waited for, read from the
#: project's builds.
OUTCOME_WAIT_SECONDS = 180.0
#: How long a new build may take to reach this process: the gateway keeps
#: each caller's view of a project for up to a minute.
SERVING_WAIT_SECONDS = 90.0
POLL_SECONDS = 5.0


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
    none, and the generated file as it saved it."""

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
    not answer from within :data:`SERVING_WAIT_SECONDS`. ``project`` is the
    system's semantic project once it was found or created.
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


def _validate(project: Project, text: str, clock: Clock) -> Build:
    for attempt in range(BUSY_ATTEMPTS):
        try:
            return project.validate({GENERATED: text})
        except Exception as error:
            if status_of(error) != _BUSY or attempt == BUSY_ATTEMPTS - 1:
                raise
            clock.sleep(2.0 * 2**attempt)
    raise AssertionError("unreachable")


def _validated(
    project: Project, generated: Generated, report: list[str], clock: Clock
) -> str | None:
    """The generated file once the layer accepts it as an unsaved buffer
    over the stored files, its refused elements left out; ``None`` when the
    layer refuses something outside it, which this cannot fix."""
    for _ in range(VALIDATE_ROUNDS):
        text = generated.render()
        checked = _validate(project, text, clock)
        problems = [
            issue
            for issue in checked.issues
            if issue.level == "ERROR"
            or (issue.rule == "UNSUPPORTED" and issue.file == GENERATED)
        ]
        if not problems:
            return text
        dropped = False
        foreign = []
        for issue in problems:
            ours = issue.file == GENERATED or (issue.file is None and issue.element)
            if ours and issue.element:
                dropped |= generated.drop(
                    issue.element, f"{issue.rule}: {issue.message}"
                )
            elif issue.level == "ERROR":
                foreign.append(issue)
        if foreign or not dropped:
            report.append(
                "nothing published: the semantic layer refuses what the generated "
                "file cannot leave out"
            )
            report += [f"  {issue}" for issue in (foreign or problems)[:20]]
            return None
    report.append(f"nothing published: still refused after {VALIDATE_ROUNDS} rounds")
    return None


def _others(project: Project) -> dict[str, str]:
    """The text of every definition file but the generated one."""
    found = {}
    for stored in project.list_files():
        if stored.path == GENERATED or not stored.path.endswith((".yml", ".yaml")):
            continue
        read = project.read_file(stored.path)
        if read is not None and read.content is not None:
            found[stored.path] = read.content
    return found


def _newest(project: Project) -> int | None:
    builds = [b.id for b in project.builds() if b.id is not None]
    return max(builds) if builds else None


def _compiled(
    project: Project, before: int | None, report: list[str], clock: Clock
) -> Build | None:
    """The build a compile made, or the newest build after ``before`` once it
    is final when the compile's outcome is unknown; ``None`` when none
    appears in :data:`OUTCOME_WAIT_SECONDS`."""
    try:
        return project.compile()
    except Exception as error:
        report.append(f"the compile's outcome is unknown ({error}); reading the builds")
    started = clock.now()
    while True:
        try:
            newer = [
                b
                for b in project.builds()
                if b.id is not None and (before is None or b.id > before)
            ]
        except Exception as error:
            report.append(f"cannot read the builds: {error}")
            newer = []
        if newer:
            newest = max(newer, key=lambda b: b.id or 0)
            if newest.status in FINAL:
                return project.build(newest.id) if newest.status != "VALID" else newest
        if clock.now() - started >= OUTCOME_WAIT_SECONDS:
            return None
        clock.sleep(POLL_SECONDS)


def publish(
    project: Project,
    make: Make,
    clock: Clock | None = None,
    *,
    owner: str | None = None,
) -> Published:
    """Generate the file (``make`` of the other files' names and the stored
    file), validate, save and compile it, as the module says.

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
    for _ in range(SAVE_ATTEMPTS):
        stored = project.read_file(GENERATED)
        if owner is not None:
            _refuse_foreign(project, stored, owner)
        generated = make(
            reserved(_others(project)),
            Previous.parse(stored.content if stored is not None else None),
        )
        text = _validated(project, generated, report, clock)
        if text is None:
            return Published(None, generated, [*generated.report, *report])
        size = len(text.encode("utf-8"))
        if size > MAX_FILE_BYTES:
            raise TooLarge(
                f"the generated semantic project is {size} bytes, past the "
                f"{MAX_FILE_BYTES} bytes one definition file may hold; this version "
                "stops here (about 155 tables of 25 columns, or 480 narrow ones, fit)"
            )
        before = _newest(project)
        if stored is not None and stored.content == text:
            saved = stored
        else:
            try:
                saved = project.save_file(
                    GENERATED, text, stored.etag if stored is not None else None
                )
            except FileChanged:
                report.append(
                    f"{GENERATED} changed while it was being published; reading it again"
                )
                continue
        build = _compiled(project, before, report, clock)
        report = [*generated.report, *report]
        if build is None:
            report.append(
                f"no build of {GENERATED} appeared in {OUTCOME_WAIT_SECONDS:.0f} s; "
                "the next compile decides"
            )
            return Published(None, generated, report)
        if build.status == "INVALID":
            report.append(f"build {build.id} is INVALID:")
            report += _issues(build)
            if saved is stored:
                report.append(
                    f"{GENERATED} is what it was before this run: nothing to restore"
                )
            else:
                _restore(project, stored, saved.etag, build, report, clock)
            return Published(build, generated, report)
        if build.status == "FAILED":
            report.append(
                f"build {build.id} FAILED; the file stays and the next compile "
                "tries it again:"
            )
            report += _issues(build)
            return Published(build, generated, report)
        report.append(f"published {GENERATED} as build {build.id}")
        if project.deployment_mode == "PINNED" and project.current_build_id is None:
            project.promote(build.id)
            report.append(
                f"build {build.id} promoted: the first valid build of a PINNED "
                "project; from now on people promote"
            )
        return Published(build, generated, report)
    report.append(f"nothing published: {GENERATED} kept changing")
    return Published(None, None, report)


def _restore(
    project: Project,
    stored: Any,
    saved: str | None,
    build: Build,
    report: list[str],
    clock: Clock,
) -> None:
    """Put back what the generated file held before this run saved it, when
    it still holds what this run saved, and compile that."""
    current = project.read_file(GENERATED)
    if current is None or current.etag != saved or saved is None:
        report.append(
            f"{GENERATED} changed since this run saved it: left as it is; the "
            "project keeps serving its last valid build"
        )
        return
    try:
        if stored is None:
            project.delete_file(GENERATED, saved)
        else:
            project.save_file(GENERATED, stored.content, saved)
    except FileChanged:
        report.append(f"{GENERATED} changed while it was restored: left as it is")
        return
    again = _compiled(project, build.id, report, clock)
    report.append(
        f"{GENERATED} restored to what it held before"
        + (f"; build {again.id} is {again.status}" if again is not None else "")
    )


def await_serving(project: Project, build: Build, clock: Clock) -> str | None:
    """Wait until ``project`` answers from ``build``, at most
    :data:`SERVING_WAIT_SECONDS`; a report line when it did not."""
    started = clock.now()
    while True:
        try:
            if project.serving_build() == build.id:
                return None
        except Exception as error:
            return f"cannot tell which build answers: {error}"
        if clock.now() - started >= SERVING_WAIT_SECONDS:
            return (
                f"build {build.id} was not answering after "
                f"{SERVING_WAIT_SECONDS:.0f} s; its metrics were not checked"
            )
        clock.sleep(POLL_SECONDS)


def refused_metrics(
    project: Project, generated: Generated
) -> tuple[dict[str, str], str | None]:
    """The generated metrics the served build refuses one query of, with
    why (:meth:`~auto_ontology.hopsworks.semantic_project.Project.refuses`),
    and a report line when a probe failed. The checks stop at that probe,
    since the next one would wait as long, and leave the metrics not yet
    refused as they are."""
    found: dict[str, str] = {}
    names = generated.metric_names()
    for index, name in enumerate(names):
        try:
            why = project.refuses(name)
        except ProbeFailed as failed:
            return found, (
                f"the probe of metric {name} failed, so {len(names) - index} of "
                f"{len(names)} metrics were not checked and stay as they are: {failed}"
            )
        if why is not None:
            found[name] = why
    return found, None


def without_refused(make: Make, refused: Mapping[str, str]) -> Make:
    """``make`` with the metrics ``refused`` left out, and the measure of a
    simple one, so that the next publication does not define it again."""

    def made(names: Reserved, previous: Previous) -> Generated:
        generated = make(names, previous)
        for name, why in refused.items():
            metric = next((m for m in generated.metrics if m.name == name), None)
            model = generated.model_of_measure(metric.measure or "") if metric else None
            reason = f"it does not answer a query: {why}"
            if metric is not None and model is not None:
                generated.drop(
                    f"semantic_model:{model.name}.measure:{metric.measure}", reason
                )
            else:
                generated.drop_metrics({name}, reason)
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


def _write_once(path: Path, text: str) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def ensure_project(target: Target, report: list[str]) -> Project:
    """The system's semantic project, created on first use under
    ``target.root`` in the dbt format, after its first files are written
    there, since the root has to exist; recorded in ``system.yaml``. A
    ``dbt_project.yml`` missing from it is written again: without it the
    parser reads every YAML file under the root. Raises
    :class:`ProjectConflict` as :func:`find_project` does, and for an
    adopted project that does not exist or whose generated file another
    system wrote."""
    found = find_project(target)
    if target.adopted:
        return _adopted(target, found)
    created = found is None
    if found is None:
        _write_once(
            target.directory / DBT_PROJECT, _DBT_PROJECT_YML.format(name=target.name)
        )
        _write_once(target.directory / TIME_SPINE, TIME_SPINE_YML)
        found = target.semantic_layer.create_project(
            target.name, target.root, format="DBT", deployment_mode=target.mode
        )
        report.append(
            f"created semantic project {target.name} ({target.mode}) at {target.root}"
        )
    project = Project(found)
    target.record.record_semantic_project(
        project.id, project.name, target.root, created
    )
    if not created and DBT_PROJECT not in {f.path for f in project.list_files()}:
        project.save_file(DBT_PROJECT, _DBT_PROJECT_YML.format(name=target.name), None)
        report.append(f"{DBT_PROJECT} was missing and is written again")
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


def _event_times(target: Target, schema: Schema) -> dict[str, str | None]:
    times: dict[str, str | None] = {}
    for table in schema.tables:
        try:
            info = target.feature_store.feature_group(table.name, table.version)
        except Exception:
            logger.exception("Cannot read feature group %s", table.name)
            info = None
        times[table.name] = info.event_time if info is not None else None
    return times


def _carried(
    questions: Sequence[Suggestion], generated: Generated
) -> list[dict[str, Any]]:
    metrics = set(generated.metric_names())
    return [saved_query(q) for q in questions if set(q.metrics) <= metrics]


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
        tuple(replace(t, event_time=times.get(t.name)) for t in schema.tables),
        schema.joins,
    )
    header = HEADER.format(system=target.system)
    owner = target.system if target.adopted else None
    questions = suggester.published(database_name) if suggester is not None else []

    def make_with(saved: Sequence[Suggestion]) -> Make:
        def made(names: Reserved, previous: Previous) -> Generated:
            generated = generate(
                schema, reserved_names=names, previous=previous, ask=ask, header=header
            )
            generated.saved_queries = _carried(saved, generated)
            return generated

        return made

    def ended(state: str, *more: str) -> Publication:
        return Publication(state, project, [*report, *more])

    make = make_with(questions)
    published = publish(project, make, clock, owner=owner)
    report += published.report
    if not published.valid or published.build is None:
        return ended(PUBLICATION_FAILED)
    if project.current_build_id != published.build.id:
        return ended(
            PUBLISHED,
            f"build {published.build.id} is not served until a person promotes it; "
            "its metrics are checked once it is",
        )
    waited = await_serving(project, published.build, clock)
    if waited is not None:
        return ended(PUBLICATION_FAILED, waited)
    assert published.generated is not None
    refused, unchecked = refused_metrics(project, published.generated)
    if unchecked is not None:
        report.append(unchecked)
    if refused:
        report += [
            f"metric {name} does not answer: {why}" for name, why in refused.items()
        ]
        make = without_refused(make, refused)
        again = publish(project, make, clock, owner=owner)
        report += again.report
        if not again.valid or again.build is None:
            return ended(PUBLICATION_FAILED)
        published = again
        waited = await_serving(project, again.build, clock)
        if waited is not None:
            return ended(PUBLICATION_FAILED, waited)
    if suggester is None:
        return ended(PUBLISHED)
    outcome = suggester.run(project.sdk, database_name)
    report += outcome.report
    if [saved_query(q) for q in outcome.published] == [
        saved_query(q) for q in questions
    ]:
        return ended(PUBLISHED)
    final = without_refused(make_with(outcome.published), refused)
    last = publish(project, final, clock, owner=owner)
    report += last.report
    if not last.valid or last.build is None:
        return ended(PUBLICATION_FAILED)
    report.append(f"published again with {len(outcome.published)} saved queries")
    waited = await_serving(project, last.build, clock)
    if waited is not None:
        return ended(PUBLICATION_FAILED, waited)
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
        before = semantic_mirror_state()["digest"]
        for line in mirror(project):
            logger.info("Semantic layer: %s", line)
        return semantic_mirror_state()["digest"] != before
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
