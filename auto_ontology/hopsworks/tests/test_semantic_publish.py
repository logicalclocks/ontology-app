# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publishing the system's semantic project (plan D40) against a fake
semantic project: validation of its files as unsaved buffers, the saves with
ETags, the compile, and the three ways it fails apart (a 412, an INVALID
build, an unknown outcome)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from auto_ontology.hopsworks import semantic_publish
from auto_ontology.hopsworks.semantic_bridge import Suggestion
from auto_ontology.hopsworks.semantic_generate import (
    GENERATED,
    Generated,
    Previous,
    Reserved,
    generate,
)
from auto_ontology.hopsworks.semantic_project import ProbeFailed, Project, Refusal
from auto_ontology.hopsworks.semantic_publish import (
    PUBLICATION_FAILED,
    PUBLICATION_SKIPPED,
    PUBLISHED,
    Clock,
    Target,
    TooLarge,
    publish,
    publish_system,
)
from auto_ontology.hopsworks.semantic_suggest import Outcome
from auto_ontology.hopsworks.system_record import SystemRecord
from auto_ontology.hopsworks.tests.fakes import STORE, FakeFeatureStore, cached_group
from auto_ontology.hopsworks.tests.semantic_fakes import (
    FakeIssue,
    FakeSemanticLayerError,
    FakeSemanticProject,
    build_graph,
    engine_failure,
    etag_of,
    refused_query,
    wwi_model,
    wwi_schema,
)


@dataclass
class FakeClock:
    """Time that passes only when slept."""

    time: float = 0.0
    slept: list[float] = field(default_factory=list)

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.time += seconds

    def now(self) -> float:
        return self.time


def _clock() -> Clock:
    fake = FakeClock()
    return Clock(fake.sleep, fake.now)


LINES = "sales_order_lines"
UNITS = f"{LINES}.units"
BY_STATUS = "models/saved/units_by_status.sql"
TOTAL = "models/saved/total_revenue.sql"


def make(names: Reserved, previous: Previous) -> Generated:
    return generate(
        wwi_schema(),
        reserved_names=names,
        previous=previous,
        ask=wwi_model(),
        system="wwi",
    )


def _question(name: str, metric: str, *group_by: str) -> Suggestion:
    return Suggestion(
        name, f"{name}?", (metric,), group_by=group_by, certified=True, table=LINES
    )


QUESTIONS = (
    _question("units_by_status", "units", "sales_orders.status"),
    _question("total_revenue", "revenue"),
)


def carrying(*questions: Suggestion) -> Any:
    """:func:`make` with ``questions`` as saved queries."""

    def made(names: Reserved, previous: Previous) -> Generated:
        return generate(
            wwi_schema(),
            reserved_names=names,
            previous=previous,
            ask=wwi_model(),
            saved_queries=questions,
            system="wwi",
        )

    return made


def _publish(fake: FakeSemanticProject, maker: Any = make, **more: Any) -> Any:
    more.setdefault("system", "wwi")
    return publish(Project(fake), maker, _clock(), **more)


def _metrics(text: str) -> set[str]:
    """The metrics the file defines, as ``<dataset>.<metric>``."""
    knowledge = (yaml.safe_load(text) or {}).get("knowledge") or {}
    return {
        f"{dataset['name']}.{calculation['name']}"
        for dataset in knowledge.get("datasets") or []
        for calculation in dataset.get("calculations") or []
    }


def _writes(fake: FakeSemanticProject) -> list[tuple[str, str]]:
    """Each save and delete, in order: the call and its path."""
    return [c[:2] for c in fake.calls if c[0] in ("save_file", "delete_file")]


def _saves(fake: FakeSemanticProject) -> list[tuple[Any, ...]]:
    return [call for call in fake.calls if call[0] == "save_file"]


def test_a_first_publication_validates_saves_and_compiles_the_file() -> None:
    fake = FakeSemanticProject()

    published = _publish(fake)

    assert published.valid and published.build is not None
    assert fake.files[GENERATED] == make(Reserved(), Previous()).render()
    validations = [call for call in fake.calls if call[0] == "validate"]
    assert validations == [("validate", [(GENERATED, fake.files[GENERATED])])]
    # Created only if absent: If-None-Match: *.
    assert _saves(fake) == [("save_file", GENERATED, None)]
    assert fake.current_build_id == published.build.id
    assert (
        f"published {GENERATED} and 0 saved queries as build {published.build.id}"
        in published.report
    )


def test_what_the_layer_refuses_is_left_out_and_said() -> None:
    def refuses_units(files: Mapping[str, str]) -> list[FakeIssue]:
        if UNITS in _metrics(files.get(GENERATED, "")):
            return [
                FakeIssue(
                    "ERROR", "EXPR", "units is wrong", GENERATED, f"calculation:{UNITS}"
                ),
                FakeIssue(
                    "WARNING", "UNSUPPORTED", "no", GENERATED, f"calculation:{UNITS}"
                ),
            ]
        return []

    fake = FakeSemanticProject(check=refuses_units)

    published = _publish(fake)

    assert published.valid
    found = _metrics(fake.files[GENERATED])
    assert UNITS not in found and f"{LINES}.average_unit_price" not in found
    assert f"metric {UNITS} left out: EXPR: units is wrong" in published.report


def test_a_metric_the_layer_only_warns_of_is_published() -> None:
    def warns(files: Mapping[str, str]) -> list[FakeIssue]:
        if UNITS not in _metrics(files.get(GENERATED, "")):
            return []
        return [
            FakeIssue(
                "WARNING",
                "INTEGER_DIVISION",
                "divides whole numbers by whole numbers",
                GENERATED,
                f"calculation:{UNITS}",
            )
        ]

    fake = FakeSemanticProject(check=warns)

    assert _publish(fake).valid
    assert UNITS in _metrics(fake.files[GENERATED])


def test_an_error_in_a_file_people_wrote_publishes_nothing() -> None:
    def theirs(files: Mapping[str, str]) -> list[FakeIssue]:
        return [FakeIssue("ERROR", "YAML_SYNTAX", "bad", "models/mine.yml", None)]

    fake = FakeSemanticProject(check=theirs, files={"models/mine.yml": "knowledge: ["})

    published = _publish(fake)

    assert published.build is None
    assert GENERATED not in fake.files and _saves(fake) == []
    assert published.report[-2:] == [
        "nothing published: the semantic layer refuses what the generated files "
        "cannot leave out",
        "  ERROR YAML_SYNTAX models/mine.yml: bad",
    ]


def test_names_other_files_use_are_not_taken() -> None:
    mine = (
        f"knowledge:\n  datasets:\n    - name: {LINES}\n"
        "      calculations: [{name: revenue, expr: SUM(unit_price)}]\n"
    )
    fake = FakeSemanticProject(files={"models/mine.yml": mine})

    _publish(fake)

    names = _metrics(fake.files[GENERATED])
    assert f"{LINES}.revenue" not in names
    assert f"{LINES}.total_revenue" in names
    assert fake.files["models/mine.yml"] == mine


def test_a_412_on_the_save_reads_the_file_again_and_starts_over() -> None:
    before = "knowledge: {}\n# an earlier publication\n"
    person = "knowledge: {}\n# a person's edit while this run validated\n"
    fake = FakeSemanticProject(files={GENERATED: before})

    def someone_writes(path: str) -> None:
        fake.files[GENERATED] = person

    fake.before_save = someone_writes

    published = _publish(fake)

    assert published.valid
    assert _saves(fake) == [
        ("save_file", GENERATED, etag_of(before)),
        ("save_file", GENERATED, etag_of(person)),
    ]
    assert fake.files[GENERATED] == make(Reserved(), Previous()).render()
    assert (
        f"{GENERATED} changed since it was read; reading the semantic project again"
        in published.report
    )


def _fails_once(fake: FakeSemanticProject) -> None:
    """The next compile is INVALID, the one after it is not: an error only
    the compile finds."""
    calls = {"n": 0}

    def check(files: dict[str, str]) -> list[FakeIssue]:
        calls["n"] += 1
        if calls["n"] == 1:
            return [FakeIssue("ERROR", "EXPR", "no column x", GENERATED, None)]
        return []

    def arm() -> None:
        fake.check = check

    fake.before_compile = arm


def test_an_invalid_build_restores_the_file_when_it_still_holds_what_was_saved() -> (
    None
):
    before = "# an earlier publication\n" + make(Reserved(), Previous()).render()
    fake = FakeSemanticProject(files={GENERATED: before})
    _fails_once(fake)

    published = _publish(fake)

    assert published.build is not None and published.build.status == "INVALID"
    assert fake.files[GENERATED] == before
    saved = etag_of(make(Reserved(), Previous.parse(before)).render())
    assert _saves(fake)[-1] == ("save_file", GENERATED, saved)
    assert [b.status for b in fake.builds] == ["INVALID", "VALID"]
    assert published.report[-1].startswith(
        "the files this run wrote are restored to what they held before"
    )


def test_an_invalid_build_of_an_unchanged_file_restores_nothing() -> None:
    before = make(Reserved(), Previous()).render()
    fake = FakeSemanticProject(files={GENERATED: before})
    _fails_once(fake)

    published = _publish(fake)

    assert published.build is not None and published.build.status == "INVALID"
    assert _saves(fake) == [] and fake.files[GENERATED] == before
    assert published.report[-1] == "the files are what they were before this run"


def test_an_invalid_first_publication_deletes_the_file_it_made() -> None:
    fake = FakeSemanticProject()
    _fails_once(fake)

    published = _publish(fake)

    assert published.build is not None and published.build.status == "INVALID"
    assert GENERATED not in fake.files
    assert (
        "delete_file",
        GENERATED,
        etag_of(make(Reserved(), Previous()).render()),
    ) in fake.calls


def test_an_invalid_build_leaves_a_file_someone_else_changed_since() -> None:
    fake = FakeSemanticProject(files={GENERATED: "knowledge: {}\n"})
    _fails_once(fake)
    arm = fake.before_compile

    def person_then_arm() -> None:
        fake.files[GENERATED] = "knowledge: {}\n# a person's\n"
        assert arm is not None
        arm()

    fake.before_compile = person_then_arm

    published = _publish(fake)

    assert fake.files[GENERATED] == "knowledge: {}\n# a person's\n"
    assert published.report[-1] == (
        f"{GENERATED} changed since this run wrote them: left as they are; the "
        "project keeps serving its last valid build"
    )


def test_an_unknown_outcome_is_decided_by_the_projects_builds() -> None:
    fake = FakeSemanticProject()
    fake.compile_error = TimeoutError("read timed out")

    published = _publish(fake)

    assert published.valid and published.build is not None
    assert published.build.id == fake.builds[-1].id
    assert ("get_builds",) in fake.calls
    assert "the compile's outcome is unknown (read timed out); reading the builds" in (
        published.report
    )


def test_an_unknown_outcome_that_reused_an_earlier_build_is_that_build() -> None:
    """A compile of the files an earlier build compiled reuses it: the build
    listed newest then has a lower id than the one listed newest before."""
    fake = FakeSemanticProject()
    fake.reuses = True
    first = _publish(fake).build
    assert first is not None
    fake.serve({"models/other.yml": "knowledge: {}\n"})
    del fake.files["models/other.yml"]
    fake.compile_error = TimeoutError("read timed out")

    published = _publish(fake)

    assert published.valid and published.build is not None
    assert published.build.id == first.id < fake.builds[0].id
    assert fake.current_build_id == first.id


def test_an_unknown_outcome_with_an_invalid_build_restores_the_file() -> None:
    before = "knowledge: {}\n"
    fake = FakeSemanticProject(files={GENERATED: before})
    _fails_once(fake)
    fake.compile_error = ConnectionError("reset by peer")

    published = _publish(fake)

    assert published.build is not None and published.build.status == "INVALID"
    assert fake.files[GENERATED] == before


def test_an_unknown_outcome_without_a_build_leaves_the_file_for_the_next_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeSemanticProject()

    def compile(wait: bool = True) -> Any:
        raise TimeoutError("gateway timeout")

    monkeypatch.setattr(fake, "compile", compile)

    published = _publish(fake)

    assert published.build is None
    assert fake.files[GENERATED] == make(Reserved(), Previous()).render()
    assert published.report[-1] == (
        "no build of the published files appeared in 180 s; the next compile decides"
    )


def test_pinned_promotes_the_first_valid_build_once() -> None:
    fake = FakeSemanticProject(mode="PINNED")

    first = _publish(fake)
    fake.files["models/other.yml"] = "knowledge: {}\n"
    second = _publish(fake, _without(make, UNITS))

    assert first.build is not None and second.build is not None
    assert [call for call in fake.calls if call[0] == "promote"] == [
        ("promote", first.build.id)
    ]
    assert fake.current_build_id == first.build.id


def _without(maker: Any, metric: str) -> Any:
    def made(names: Reserved, previous: Previous) -> Generated:
        generated = maker(names, previous)
        generated.drop_metrics({metric}, "test")
        return generated

    return made


def test_a_file_past_one_mebibyte_stops_with_that_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(semantic_publish, "MAX_FILE_BYTES", 1000)
    fake = FakeSemanticProject()

    with pytest.raises(TooLarge, match="past the 1000 bytes one definition file"):
        _publish(fake)

    assert _saves(fake) == []


def test_a_busy_validation_is_tried_again() -> None:
    fake = FakeSemanticProject()
    validate = fake.validate
    busy = {"left": 2}

    def sometimes_busy(files: Any = None) -> Any:
        if busy["left"]:
            busy["left"] -= 1
            raise FakeSemanticLayerError(429, "busy")
        return validate(files)

    fake.validate = sometimes_busy  # type: ignore[method-assign]
    clock = FakeClock()

    project = Project(fake)
    assert publish(project, make, Clock(clock.sleep, clock.now), system="wwi").valid
    assert clock.slept == [2.0, 4.0]


# -- the certified questions, a file each ------------------------------------------


def test_certified_questions_are_validated_and_saved_with_the_file() -> None:
    fake = FakeSemanticProject()

    published = _publish(fake, carrying(*QUESTIONS))

    assert published.valid and published.build is not None
    assert set(fake.files) == {GENERATED, BY_STATUS, TOTAL}
    [(_, buffers)] = [call for call in fake.calls if call[0] == "validate"]
    assert dict(buffers) == fake.files
    # The file first: a saved query reads what it defines.
    assert _writes(fake) == [
        ("save_file", GENERATED),
        ("save_file", TOTAL),
        ("save_file", BY_STATUS),
    ]
    assert fake.files[TOTAL].endswith(
        f"\nSELECT AGG(revenue) AS revenue FROM {LINES}\n"
    )
    assert (
        f"published {GENERATED} and 2 saved queries as build {published.build.id}"
        in published.report
    )


def test_an_unchanged_publication_saves_nothing_and_compiles() -> None:
    fake = FakeSemanticProject()
    _publish(fake, carrying(*QUESTIONS))
    fake.calls.clear()

    assert _publish(fake, carrying(*QUESTIONS)).valid
    assert _writes(fake) == [] and ("compile",) in fake.calls


def test_a_question_no_longer_certified_leaves_the_project_first() -> None:
    fake = FakeSemanticProject()
    _publish(fake, carrying(*QUESTIONS))
    fake.calls.clear()

    _publish(fake, _without(carrying(QUESTIONS[1]), UNITS))

    # Deleted before the file that no longer defines what it reads.
    assert _writes(fake) == [("delete_file", BY_STATUS), ("save_file", GENERATED)]
    [(_, buffers)] = [call for call in fake.calls if call[0] == "validate"]
    assert dict(buffers)[BY_STATUS] is None
    assert set(fake.files) == {GENERATED, TOTAL}


def test_only_the_saved_queries_the_system_wrote_are_its_own() -> None:
    """A person's saved query, another system's, and any other SQL file of
    the project stay, and their names are taken."""
    person = "{{ config(metricflow=true) }}\nSELECT 1 AS one\n"
    others = {
        "models/saved/total_revenue.sql": person,
        "models/saved/theirs.sql": (
            "{{ config(metricflow=true, meta={'ontology': {'system': 'finance'}}) }}\n"
            "SELECT 1 AS one\n"
        ),
        "reports/units_by_status.sql": "SELECT 1\n",
    }
    fake = FakeSemanticProject(files=others)

    published = _publish(fake, carrying(*QUESTIONS))

    assert {path: fake.files[path] for path in others} == others
    assert set(fake.files) == {GENERATED, *others}
    assert [line for line in published.report if line.startswith("saved query")] == [
        "saved query units_by_status left out: its name is taken",
        "saved query total_revenue left out: its name is taken",
    ]


def test_a_saved_query_the_layer_refuses_is_left_out_alone() -> None:
    def refuses(files: Mapping[str, str]) -> list[FakeIssue]:
        return [
            FakeIssue("ERROR", "SAVED_QUERY", "no", path, "saved_query:units_by_status")
            for path in files
            if path == BY_STATUS
        ]

    fake = FakeSemanticProject(check=refuses)

    published = _publish(fake, carrying(*QUESTIONS))

    assert published.valid and set(fake.files) == {GENERATED, TOTAL}
    assert "saved query units_by_status left out: SAVED_QUERY: no" in published.report


def test_an_invalid_build_restores_every_file_it_wrote() -> None:
    fake = FakeSemanticProject()
    _publish(fake, carrying(*QUESTIONS))
    before = dict(fake.files)
    _fails_once(fake)

    new = _question("average_price", "average_unit_price")
    published = _publish(
        fake,
        _without(carrying(QUESTIONS[1], new), f"{LINES}.units_gone"),
    )

    assert published.build is not None and published.build.status == "INVALID"
    assert fake.files == before
    assert [b.status for b in fake.builds] == ["VALID", "INVALID", "VALID"]


def _contended(fake: FakeSemanticProject, path: str) -> None:
    """Someone writes ``path`` right before each save of it."""
    save = fake.save_file
    edits = {"n": 0}

    def contended(saved: str, content: str, etag: str | None = None) -> Any:
        if saved == path:
            edits["n"] += 1
            fake.files[path] = f"# edit {edits['n']}\n"
        return save(saved, content, etag)

    fake.save_file = contended  # type: ignore[method-assign]


def test_a_file_a_person_saves_under_a_questions_name_is_theirs() -> None:
    fake = FakeSemanticProject()
    _contended(fake, TOTAL)

    published = _publish(fake, carrying(*QUESTIONS))

    assert published.valid
    assert fake.files[TOTAL] == "# edit 1\n"
    assert set(fake.files) == {GENERATED, BY_STATUS, TOTAL}


def test_a_run_that_gives_up_restores_what_it_wrote() -> None:
    fake = FakeSemanticProject()
    _publish(fake, carrying(*QUESTIONS))
    saved = fake.files[BY_STATUS]
    _contended(fake, GENERATED)
    fake.calls.clear()

    published = _publish(fake, _without(carrying(QUESTIONS[1]), UNITS))

    assert published.build is None and published.generated is None
    # The deletion of the question no longer certified is taken back.
    assert _writes(fake)[0] == ("delete_file", BY_STATUS)
    assert _writes(fake)[-1] == ("save_file", BY_STATUS)
    assert fake.files[BY_STATUS] == saved
    assert fake.files[GENERATED] == "# edit 3\n"
    assert "nothing published: the semantic project's files kept changing" in (
        published.report
    )


DRAFTED_GONE = "models/drafted/sales_returns.refund_total.yml"
DRAFTED_KEPT = f"models/drafted/{LINES}.line_total.yml"


def _drafted(dataset: str, metric: str, expr: str) -> str:
    """A confirmed draft's file, as the app writes it."""
    calculation = {"name": metric, "expr": expr}
    document = {
        "knowledge": {"datasets": [{"name": dataset, "calculations": [calculation]}]}
    }
    return yaml.safe_dump(document, sort_keys=False)


def _undeclared(files: Mapping[str, str]) -> list[FakeIssue]:
    """The layer's error for each file that adds to a dataset no file
    declares, and for a file that does not parse."""
    declared: set[str] = set()
    added: list[tuple[str, str]] = []
    for path, text in files.items():
        try:
            knowledge = (yaml.safe_load(text) or {}).get("knowledge") or {}
        except yaml.YAMLError:
            return [FakeIssue("ERROR", "YAML_SYNTAX", "bad", path)]
        for dataset in knowledge.get("datasets") or []:
            if dataset.get("source"):
                declared.add(dataset["name"])
            else:
                added.append((path, dataset["name"]))
    return [
        FakeIssue("ERROR", "UNKNOWN_DATASET", f"no dataset {name}", path)
        for path, name in added
        if name not in declared
    ]


def test_a_drafted_metric_whose_dataset_is_gone_is_deleted_and_said() -> None:
    gone = _drafted("sales_returns", "refund_total", "SUM(amount)")
    kept = _drafted(LINES, "line_total", "SUM(quantity)")
    fake = FakeSemanticProject(
        check=_undeclared, files={DRAFTED_GONE: gone, DRAFTED_KEPT: kept}
    )

    published = _publish(fake)

    assert published.valid
    assert DRAFTED_GONE not in fake.files and fake.files[DRAFTED_KEPT] == kept
    # With the ETag read, and before the generated file is saved.
    assert ("delete_file", DRAFTED_GONE, etag_of(gone)) in fake.calls
    assert _writes(fake) == [("delete_file", DRAFTED_GONE), ("save_file", GENERATED)]
    assert (
        f"drafted metric {DRAFTED_GONE} deleted: no file declares its dataset "
        "sales_returns any more"
    ) in published.report
    # Its metric name stays taken while its file is there.
    assert f"{LINES}.line_total" not in _metrics(fake.files[GENERATED])


def test_a_drafted_metric_over_a_dataset_a_person_declares_stays() -> None:
    theirs = (
        "knowledge:\n  datasets:\n    - name: sales_returns\n"
        "      source: ref('returns')\n"
    )
    drafted = _drafted("sales_returns", "refund_total", "SUM(amount)")
    fake = FakeSemanticProject(
        check=_undeclared,
        files={"models/returns.yml": theirs, DRAFTED_GONE: drafted},
    )

    assert _publish(fake).valid
    assert fake.files[DRAFTED_GONE] == drafted


def test_a_drafted_metric_the_layer_refuses_is_deleted_with_why() -> None:
    broken = _drafted(LINES, "line_total", "SUM(gone_column)")

    def refuses(files: Mapping[str, str]) -> list[FakeIssue]:
        if DRAFTED_KEPT not in files:
            return []
        return [
            FakeIssue(
                "ERROR",
                "EXPR",
                "gone_column cannot be resolved",
                None,
                f"calculation:{LINES}.line_total",
            )
        ]

    fake = FakeSemanticProject(check=refuses, files={DRAFTED_KEPT: broken})

    published = _publish(fake)

    assert published.valid and DRAFTED_KEPT not in fake.files
    assert (
        f"drafted metric {DRAFTED_KEPT} deleted: EXPR: gone_column cannot be resolved"
    ) in published.report


def test_an_invalid_build_puts_back_the_drafted_file_it_deleted() -> None:
    gone = _drafted("sales_returns", "refund_total", "SUM(amount)")
    fake = FakeSemanticProject(check=_undeclared, files={DRAFTED_GONE: gone})
    # A member saves a broken file between the validation and the compile.
    fake.before_compile = lambda: fake.files.update({"models/mine.yml": "knowledge: ["})

    published = _publish(fake)

    assert published.build is not None and published.build.status == "INVALID"
    assert fake.files[DRAFTED_GONE] == gone
    assert GENERATED not in fake.files


THEIRS_RETURNS = (
    "knowledge:\n  datasets:\n    - name: sales_returns\n      source: ref('returns')\n"
)


def test_a_retry_after_a_412_sees_the_drafted_file_the_attempt_deleted() -> None:
    gone = _drafted("sales_returns", "refund_total", "SUM(amount)")
    fake = FakeSemanticProject(check=_undeclared, files={DRAFTED_GONE: gone})
    # Someone saves the generated file between the read and the save.
    fake.before_save = lambda _: fake.files.update({GENERATED: "# theirs\n"})

    published = _publish(fake)

    assert published.valid and DRAFTED_GONE not in fake.files
    assert _writes(fake) == [
        ("delete_file", DRAFTED_GONE),
        ("save_file", GENERATED),
        ("save_file", DRAFTED_GONE),
        ("delete_file", DRAFTED_GONE),
        ("save_file", GENERATED),
    ]
    assert (
        f"drafted metric {DRAFTED_GONE} deleted: no file declares its dataset "
        "sales_returns any more"
    ) in published.report


def test_a_drafted_file_whose_dataset_a_concurrent_change_declares_stays() -> None:
    gone = _drafted("sales_returns", "refund_total", "SUM(amount)")
    fake = FakeSemanticProject(check=_undeclared, files={DRAFTED_GONE: gone})
    fake.before_save = lambda _: fake.files.update(
        {GENERATED: "# theirs\n", "models/returns.yml": THEIRS_RETURNS}
    )

    published = _publish(fake)

    assert published.valid and fake.files[DRAFTED_GONE] == gone
    assert not any(line.startswith("drafted metric") for line in published.report)


def test_a_retry_the_layer_refuses_leaves_the_drafted_file_where_it_was() -> None:
    gone = _drafted("sales_returns", "refund_total", "SUM(amount)")
    fake = FakeSemanticProject(check=_undeclared, files={DRAFTED_GONE: gone})
    fake.before_save = lambda _: fake.files.update(
        {GENERATED: "# theirs\n", "models/mine.yml": "knowledge: ["}
    )

    published = _publish(fake)

    assert published.build is None
    assert fake.files[DRAFTED_GONE] == gone
    assert any("nothing published" in line for line in published.report)


def test_a_save_that_fails_puts_back_the_drafted_file_and_raises() -> None:
    gone = _drafted("sales_returns", "refund_total", "SUM(amount)")
    fake = FakeSemanticProject(check=_undeclared, files={DRAFTED_GONE: gone})

    def unavailable(_: str) -> None:
        raise FakeSemanticLayerError(500, "the control plane is unavailable")

    fake.before_save = unavailable

    with pytest.raises(FakeSemanticLayerError):
        _publish(fake)

    assert fake.files[DRAFTED_GONE] == gone
    assert GENERATED not in fake.files


def _refusing(dataset: str):
    """The layer of :func:`_undeclared`, which also refuses ``dataset``'s
    feature group while the generated file declares it."""

    def check(files: Mapping[str, str]) -> list[FakeIssue]:
        issues = _undeclared(files)
        knowledge = (yaml.safe_load(files.get(GENERATED) or "") or {}).get("knowledge")
        names = {d.get("name") for d in (knowledge or {}).get("datasets") or []}
        if dataset in names:
            message = f"no feature group in wwi matches {dataset}"
            issues.append(
                FakeIssue("ERROR", "RELATION", message, GENERATED, f"dataset:{dataset}")
            )
        return issues

    return check


def test_a_drafted_metric_of_a_refused_dataset_is_deleted_with_the_layers_reason() -> (
    None
):
    kept = _drafted(LINES, "line_total", "SUM(quantity)")
    fake = FakeSemanticProject(check=_refusing(LINES), files={DRAFTED_KEPT: kept})

    published = _publish(fake)

    assert published.valid and DRAFTED_KEPT not in fake.files
    assert (
        f"drafted metric {DRAFTED_KEPT} deleted: the semantic layer refuses its "
        f"dataset {LINES}: RELATION: no feature group in wwi matches {LINES}"
    ) in published.report


# ---------------------------------------------------------------------------
# The system's semantic project
# ---------------------------------------------------------------------------


class FakeLayer:
    """The client's ``SemanticLayerApi``."""

    def __init__(self, project: FakeSemanticProject | None = None) -> None:
        self.projects: list[FakeSemanticProject] = [project] if project else []
        self.created: list[tuple[Any, ...]] = []
        self.next: FakeSemanticProject | None = None
        self.directory: Path | None = None

    def get_projects(self) -> list[FakeSemanticProject]:
        return list(self.projects)

    def get_project(self, name: str) -> FakeSemanticProject | None:
        return next((p for p in self.projects if p.name == name), None)

    def create_project(
        self, name: str, root: str, deployment_mode: str = "FOLLOW"
    ) -> FakeSemanticProject:
        self.created.append((name, root, deployment_mode))
        # The semantic layer refuses a root that is not there.
        assert self.directory is not None and self.directory.is_dir()
        project = self.next or FakeSemanticProject(name, mode=deployment_mode)
        project.root_path = f"/Projects/p/{root}"
        self.projects.append(project)
        return project


@dataclass
class FakeSuggester:
    stored: list[Suggestion] = field(default_factory=list)
    answered: list[Suggestion] = field(default_factory=list)
    runs: list[Any] = field(default_factory=list)

    def published(self, database_name: str) -> list[Suggestion]:
        return list(self.stored)

    def run(
        self, project: Any, database_name: str, reported_by: Mapping[str, str]
    ) -> Outcome:
        assert reported_by["sales_order_lines"] == "sales_orders.order_date"
        self.runs.append(project)
        return Outcome(list(self.answered), ["checked the questions"])


@pytest.fixture
def target(tmp_path: Path) -> Target:
    from auto_ontology.dal.tests.builders import Ontology

    build_graph(Ontology(), wwi_schema(), STORE)
    (tmp_path / "system.yaml").write_text("name: wwi\n")
    store = FakeFeatureStore()
    for table in wwi_schema().tables:
        store.add(cached_group(table.name))
    layer = FakeLayer()
    layer.directory = tmp_path / "semantic"
    return Target(
        semantic_layer=layer,
        feature_store=store,
        name="wwi_ontology",
        mode="FOLLOW",
        root="Resources/ontology/wwi/semantic",
        directory=tmp_path / "semantic",
        record=SystemRecord(tmp_path),
        system="wwi",
    )


def test_the_project_is_created_at_its_root_and_recorded(
    target: Target, tmp_path: Path
) -> None:
    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=None, clock=_clock()
    )
    project, report = publication.project, publication.report

    assert (publication.state, project is not None) == (PUBLISHED, True)
    assert target.semantic_layer.created == [
        ("wwi_ontology", "Resources/ontology/wwi/semantic", "FOLLOW")
    ]
    assert list(target.directory.iterdir()) == []
    assert yaml.safe_load((tmp_path / "system.yaml").read_text())[
        "semantic_project"
    ] == {
        "id": 7,
        "name": "wwi_ontology",
        "root": "Resources/ontology/wwi/semantic",
        "created": True,
    }
    generated = project.sdk.files[GENERATED]
    assert generated.startswith("# Generated from the ontology of system wwi.")
    assert set(project.sdk.files) == {GENERATED}
    assert _metrics(generated) == _metrics(make(Reserved(), Previous()).render())
    assert report[0] == (
        "created semantic project wwi_ontology (FOLLOW) at Resources/ontology/wwi/semantic"
    )


def test_a_metric_that_does_not_answer_once_served_leaves_the_project(
    target: Target,
) -> None:
    refusal = "line 1:8: Unexpected parameters (boolean) for function sum"
    fake = FakeSemanticProject("wwi_ontology")
    fake.failing_metrics = {UNITS: refusal}
    target.semantic_layer.next = fake

    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=None, clock=_clock()
    )
    project, report = publication.project, publication.report

    assert project is not None
    # One row of each metric, as the job's login.
    probes = [call for call in fake.calls if call[0] == "query"]
    # No row: Trino's analysis, which reads no data.
    assert ("query", None, f"SELECT AGG(units) AS units FROM {LINES} LIMIT 0") in probes
    assert len(probes) == len(_metrics(make(Reserved(), Previous()).render()))
    assert {call[1] for call in probes} == {None}
    # What reads it goes with it.
    left = _metrics(fake.files[GENERATED])
    assert UNITS not in left and f"{LINES}.average_unit_price" not in left
    assert f"{LINES}.revenue" in left
    assert f"metric {UNITS} does not answer: {refusal}" in report
    assert len([b for b in fake.builds if b.status == "VALID"]) == 2


def test_a_gateway_that_does_not_answer_the_probes_leaves_every_metric(
    target: Target,
) -> None:
    fake = FakeSemanticProject("wwi_ontology")
    fake.unanswered = FakeSemanticLayerError(
        504, "the query ran longer than 300 s", "SEMANTIC_LAYER_TIMEOUT"
    )
    target.semantic_layer.next = fake

    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=None, clock=_clock()
    )
    project, report = publication.project, publication.report

    assert (publication.state, project is not None) == (PUBLISHED, True)
    published = _metrics(fake.files[GENERATED])
    assert len(published) >= 4
    assert published == _metrics(make(Reserved(), Previous()).render())
    assert len([b for b in fake.builds if b.status == "VALID"]) == 1
    # The first failed probe ends the checks: the next would wait as long.
    assert len([call for call in fake.calls if call[0] == "query"]) == 1
    assert not [line for line in report if "does not answer" in line]
    assert any(
        f"so {len(published)} of {len(published)} metrics were not checked" in line
        and line.endswith("stay as they are: the query ran longer than 300 s")
        for line in report
    ), report


_STORED_VIEW_DENIED = (
    "line 1:15: Failed analyzing stored view 'hive.wwi.v_order_lines': "
    "Access Denied: Cannot select from columns [quantity] in table or view "
    "hive.wwi.sales_order_lines"
)


def test_a_stored_view_trino_cannot_analyze_leaves_every_metric(
    target: Target,
) -> None:
    fake = FakeSemanticProject("wwi_ontology")
    fake.unanswered = engine_failure(_STORED_VIEW_DENIED)
    target.semantic_layer.next = fake

    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=None, clock=_clock()
    )
    report = publication.report

    assert publication.state == PUBLISHED
    published = _metrics(fake.files[GENERATED])
    assert len(published) >= 4
    assert published == _metrics(make(Reserved(), Previous()).render())
    assert len([b for b in fake.builds if b.status == "VALID"]) == 1
    assert not [line for line in report if "does not answer" in line]
    assert any(
        f"so {len(published)} of {len(published)} metrics were not checked" in line
        and line.endswith(f"stay as they are: {_STORED_VIEW_DENIED}")
        for line in report
    ), report


def _lagging(fake: FakeSemanticProject, metric: str, times: int) -> None:
    """The next ``times`` probes of ``metric`` reach a replica of the gateway
    still on the build before, which lacks it and refuses them as
    written."""
    answer = fake.query

    def query(sql: str | None = None, **more: Any) -> Any:
        nonlocal times
        if times > 0 and f"AGG({metric})" in str(sql):
            times -= 1
            raise refused_query(f"AGG({metric}) is not a metric of {LINES}")
        return answer(sql=sql, **more)

    fake.query = query  # type: ignore[method-assign]


def test_a_metric_refused_as_written_is_asked_again_until_it_answers(
    target: Target,
) -> None:
    fake = FakeSemanticProject("wwi_ontology")
    _lagging(fake, "units", 2)
    target.semantic_layer.next = fake
    clock = FakeClock()

    publication = publish_system(
        target,
        STORE,
        ask=wwi_model(),
        suggester=None,
        clock=Clock(clock.sleep, clock.now),
    )

    assert publication.state == PUBLISHED
    assert UNITS in _metrics(fake.files[GENERATED])
    assert clock.slept == [semantic_publish.POLL_SECONDS] * 2
    assert len([b for b in fake.builds if b.status == "VALID"]) == 1
    assert not [line for line in publication.report if "does not answer" in line]


def test_a_metric_refused_as_written_for_the_whole_wait_stays_unchecked(
    target: Target,
) -> None:
    fake = FakeSemanticProject("wwi_ontology")
    _lagging(fake, "units", 1_000)
    target.semantic_layer.next = fake

    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=None, clock=_clock()
    )

    assert publication.state == PUBLISHED
    assert UNITS in _metrics(fake.files[GENERATED])
    assert len([b for b in fake.builds if b.status == "VALID"]) == 1
    assert (
        f"the gateway refused {UNITS} as written for 90 s, as a replica still on the "
        f"build before would, so it stays unchecked: AGG(units) is not a metric of "
        f"{LINES}"
    ) in publication.report


def test_the_certified_questions_come_once_they_answer(target: Target) -> None:
    fake = FakeSemanticProject("wwi_ontology")
    target.semantic_layer.next = fake
    question = _question("total_revenue", "revenue")
    suggester = FakeSuggester(answered=[question])

    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=suggester, clock=_clock()
    )

    [checked] = suggester.runs
    assert checked.sdk is fake and not checked.bound
    assert set(fake.files) == {GENERATED, TOTAL}
    assert "published again with 1 saved query" in publication.report
    assert publication.state == PUBLISHED

    # The same questions again are one publication.
    fake.calls.clear()
    suggester.stored = [question]
    publish_system(target, STORE, ask=wwi_model(), suggester=suggester, clock=_clock())
    assert [call for call in fake.calls if call[0] == "compile"] == [("compile",)]


def test_a_certified_question_that_no_longer_answers_leaves_the_project(
    target: Target,
) -> None:
    fake = FakeSemanticProject("wwi_ontology")
    target.semantic_layer.next = fake
    suggester = FakeSuggester(stored=[_question("total_revenue", "revenue")])

    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=suggester, clock=_clock()
    )

    assert publication.state == PUBLISHED
    assert set(fake.files) == {GENERATED}


def _certified(question: Suggestion) -> None:
    from auto_ontology.dal import custom_analyses
    from auto_ontology.dal import schema as s
    from auto_ontology.hopsworks.semantic_suggest import FROM_MODEL, structured_query

    stored = custom_analyses.insert_suggestion(
        question.question,
        question.why,
        structured_query(question, STORE, FROM_MODEL, "test/model-1"),
    )
    custom_analyses.set_suggestion_state(stored["id"], s.ANALYSIS_STATE_CERTIFIED)


def test_a_check_that_says_nothing_of_a_question_keeps_its_saved_query(
    target: Target,
) -> None:
    """A catalog the check cannot read, or a run that times out, says
    nothing of the certified questions: their saved queries stay until a
    check can tell."""
    from auto_ontology.hopsworks.semantic_suggest import Suggester

    fake = FakeSemanticProject("wwi_ontology")
    target.semantic_layer.next = fake
    _certified(_question("total_revenue", "revenue"))

    def publication() -> Any:
        return publish_system(
            target,
            STORE,
            ask=wwi_model(),
            suggester=Suggester(generate=False),
            clock=_clock(),
        )

    assert publication().state == PUBLISHED and TOTAL in fake.files
    catalog = fake.catalog

    def unreadable(**_: Any) -> Any:
        raise FakeSemanticLayerError(503, "the gateway is restarting")

    fake.catalog = unreadable  # type: ignore[method-assign]
    without_catalog = publication()
    assert without_catalog.state == PUBLISHED and TOTAL in fake.files
    assert (
        "cannot read the served build's catalog: the gateway is restarting; the "
        "saved queries stay as they are"
    ) in without_catalog.report

    fake.catalog = catalog  # type: ignore[method-assign]
    fake.unanswered = FakeSemanticLayerError(504, "the query ran longer than 300 s")
    timed_out = publication()
    assert timed_out.state == PUBLISHED and TOTAL in fake.files
    assert (
        "saved query total_revenue stays unchecked: its run failed: the query ran "
        "longer than 300 s"
    ) in timed_out.report

    fake.unanswered = None
    recovered = publication()
    assert recovered.state == PUBLISHED and TOTAL in fake.files
    assert not [line for line in recovered.report if "unchecked" in line]
    assert [build.id for build in fake.builds if build.status == "VALID"] == [
        100,
        101,
        102,
        103,
    ]


class _StuckGateway(FakeSemanticProject):
    """A gateway that answers from at most the first ``serves`` valid
    builds: the newer ones are current but never served."""

    def __init__(self, serves: int) -> None:
        super().__init__("wwi_ontology")
        self.serves = serves

    def _looked_at(self, as_member: str | None) -> int | None:
        valid = [b.id for b in self.builds if b.status == "VALID"][: self.serves]
        return valid[-1] if valid else None


@pytest.mark.parametrize(
    ("serves", "refused", "questions"),
    [
        (0, {}, []),
        (
            1,
            {UNITS: "line 1:8: Unexpected parameters (boolean) for function sum"},
            [],
        ),
        (1, {}, ["revenue_by_status"]),
    ],
    ids=["first", "without-refused", "with-saved-queries"],
)
def test_a_current_build_the_gateway_never_serves_fails_the_publication(
    target: Target, serves: int, refused: dict[str, str], questions: list[str]
) -> None:
    fake = _StuckGateway(serves)
    fake.failing_metrics = refused
    target.semantic_layer.next = fake
    suggester = FakeSuggester(
        answered=[_question(name, "revenue") for name in questions]
    )

    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=suggester, clock=_clock()
    )

    assert publication.state == PUBLICATION_FAILED
    valid = [b.id for b in fake.builds if b.status == "VALID"]
    assert (len(valid), fake.current_build_id) == (serves + 1, valid[-1])
    assert publication.report[-1] == (
        f"build {valid[-1]} was not answering after 90 s; its metrics were not checked"
    )


def test_the_wait_for_a_served_build_is_the_gateways_session_and_a_margin(
    target: Target,
) -> None:
    fake = _StuckGateway(0)
    fake.session_seconds = 200
    target.semantic_layer.next = fake
    clock = FakeClock()

    publication = publish_system(
        target,
        STORE,
        ask=wwi_model(),
        suggester=None,
        clock=Clock(clock.sleep, clock.now),
    )

    assert publication.state == PUBLICATION_FAILED
    assert publication.report[-1].endswith(
        "was not answering after 230 s; its metrics were not checked"
    )
    assert sum(clock.slept) == 230
    # The first look reads the whole catalog, the others one dataset of it.
    assert [call[0] for call in fake.calls].count("serving") == 1
    tables = {call[2] for call in fake.calls if call[0] == "catalog"}
    assert len(tables) == 1 and tables < {d.name for d in wwi_schema().tables}


def test_a_build_compiled_after_the_publications_is_served_in_its_place(
    target: Target,
) -> None:
    """A draft confirmed while the job publishes compiles the files the
    publication saved: the build it makes is served, and is checked."""
    fake = FakeSemanticProject("wwi_ontology")
    compile_ = fake.compile

    def and_a_draft(wait: bool = True) -> Any:
        built = compile_(wait)
        fake.compile = compile_  # type: ignore[method-assign]
        fake.serve({"models/mine.yml": "knowledge: {}\n"})
        return built

    fake.compile = and_a_draft  # type: ignore[method-assign]
    fake.failing_metrics = {
        UNITS: "line 1:8: Unexpected parameters (boolean) for function sum"
    }
    target.semantic_layer.next = fake

    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=None, clock=_clock()
    )

    assert publication.state == PUBLISHED
    assert UNITS not in _metrics(fake.files[GENERATED])
    assert [b.id for b in fake.builds if b.status == "VALID"] == [100, 101, 102]


def test_a_pinned_build_awaiting_promotion_is_published(target: Target) -> None:
    fake = FakeSemanticProject("wwi_ontology", mode="PINNED")
    promoted = fake.serve({})
    fake.promote(promoted)
    target.semantic_layer.next = fake

    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=None, clock=_clock()
    )

    newest = fake.builds[-1]
    assert (newest.status, fake.current_build_id) == ("VALID", promoted)
    assert publication.state == PUBLISHED
    assert publication.report[-1] == (
        f"build {newest.id} is not served until a person promotes it; its metrics "
        "are checked once it is"
    )
    assert not [call for call in fake.calls if call[0] == "serving"]


def _broken(files: Mapping[str, str]) -> list[FakeIssue]:
    return [
        FakeIssue("ERROR", "YAML_SYNTAX", "bad", path)
        for path, text in files.items()
        if text == "knowledge: ["
    ]


def test_a_publication_whose_build_is_invalid_failed(target: Target) -> None:
    fake = FakeSemanticProject("wwi_ontology", check=_broken)
    # A member saves a broken file between the validation and the compile.
    fake.before_compile = lambda: fake.files.update({"models/mine.yml": "knowledge: ["})
    target.semantic_layer.next = fake

    publication = publish_system(
        target, STORE, ask=wwi_model(), suggester=None, clock=_clock()
    )

    assert (publication.state, publication.project is not None) == (
        PUBLICATION_FAILED,
        True,
    )
    assert publication.failed
    assert any(line.endswith("is INVALID:") for line in publication.report)


def test_nothing_is_published_while_the_semantic_layer_is_off(target: Target) -> None:
    class Off(FakeLayer):
        def get_projects(self) -> list[FakeSemanticProject]:
            raise FakeSemanticLayerError(404, "SEMANTIC_LAYER_DISABLED")

    off = Off()
    publication = publish_system(
        Target(**{**vars(target), "semantic_layer": off}),
        STORE,
        ask=None,
        suggester=None,
    )

    assert (publication.state, publication.project, publication.report) == (
        PUBLICATION_SKIPPED,
        None,
        ["skipped: the semantic layer is not switched on in this cluster"],
    )
    assert not publication.failed


def test_a_recorded_project_is_found_by_its_id_whatever_its_name(
    target: Target,
) -> None:
    fake = FakeSemanticProject("renamed_since", files={})
    fake.root_path = f"hdfs:///Projects/p/{target.root}/"
    target.semantic_layer.projects.append(fake)
    target.record.record_semantic_project(7, "renamed_since", target.root, True)

    publication = publish_system(
        target, STORE, ask=None, suggester=None, clock=_clock()
    )
    project = publication.project

    assert project is not None and project.sdk is fake
    assert target.semantic_layer.created == []
    assert _writes(fake) == [("save_file", GENERATED)]
    assert target.record.semantic_project()["created"] is True


def _theirs(project_id: int, root: str) -> FakeSemanticProject:
    """Another team's semantic project under the system's project name."""
    theirs = FakeSemanticProject(
        "wwi_ontology",
        files={"models/finance.yml": "a: 1\n", GENERATED: "# finance's own\n"},
    )
    theirs.id = project_id
    theirs.root_path = root
    return theirs


def test_a_project_of_the_systems_name_rooted_elsewhere_is_never_written(
    target: Target, tmp_path: Path
) -> None:
    theirs = _theirs(7, "/Projects/p/Resources/team-finance/semantic")
    before = dict(theirs.files)
    target.semantic_layer.projects.append(theirs)

    with pytest.raises(
        semantic_publish.ProjectConflict,
        match="rooted at Resources/team-finance/semantic, not at the system's "
        "Resources/ontology/wwi/semantic",
    ):
        publish_system(target, STORE, ask=wwi_model(), suggester=None, clock=_clock())

    assert theirs.files == before
    assert [call[0] for call in theirs.calls] == []
    assert target.semantic_layer.created == []
    assert target.record.semantic_project() is None
    assert not (tmp_path / "semantic").exists()


@pytest.mark.parametrize(
    ("recorded", "live_root", "match"),
    [
        (99, "/Projects/p/Resources/ontology/wwi/semantic", "id 99, no longer exists"),
        (99, "/Projects/p/Resources/team-finance/semantic", "id 99, no longer exists"),
        (7, "/Projects/p/Resources/team-finance/semantic", "rooted at Resources/team"),
        (7, None, "rooted at an unknown root"),
    ],
)
def test_a_stale_recorded_project_or_a_moved_root_stops_the_publication(
    target: Target, recorded: int, live_root: str | None, match: str
) -> None:
    theirs = _theirs(7, live_root)
    before = dict(theirs.files)
    target.semantic_layer.projects.append(theirs)
    target.record.record_semantic_project(recorded, "wwi_ontology", target.root, True)

    with pytest.raises(semantic_publish.ProjectConflict, match=match):
        publish_system(target, STORE, ask=wwi_model(), suggester=None, clock=_clock())

    assert theirs.files == before
    assert [call[0] for call in theirs.calls] == []
    assert target.record.semantic_project()["id"] == recorded


ADOPTED = "Resources/semantic/orders"
PEOPLE = "models/people.yml"


def _adopting(target: Target) -> Target:
    """``target`` adopting the existing project ``orders_semantic`` at
    :data:`ADOPTED`, whose own files are definitions people wrote."""
    adopted = FakeSemanticProject(
        "orders_semantic",
        mode="PINNED",
        files={PEOPLE: "knowledge: {}\n", "models/staging.sql": "SELECT 1\n"},
    )
    adopted.id = 2052
    adopted.root_path = f"/Projects/p/{ADOPTED}"
    target.semantic_layer.projects.append(adopted)
    return Target(
        **{
            **vars(target),
            "name": "orders_semantic",
            "root": ADOPTED,
            "adopted": True,
        }
    )


def test_an_adopted_project_is_written_into_and_recorded_as_not_created(
    target: Target, tmp_path: Path
) -> None:
    adopting = _adopting(target)
    publication = publish_system(
        adopting, STORE, ask=wwi_model(), suggester=None, clock=_clock()
    )

    project = publication.project
    assert publication.state == PUBLISHED
    assert project is not None and project.sdk.id == 2052
    assert target.semantic_layer.created == []
    assert [save[1] for save in _saves(project.sdk)] == [GENERATED]
    assert project.sdk.files[PEOPLE] == "knowledge: {}\n"
    assert project.sdk.files[GENERATED].startswith(
        "# Generated from the ontology of system wwi."
    )
    assert not (tmp_path / "semantic").exists()
    assert adopting.record.semantic_project() == {
        "id": 2052,
        "name": "orders_semantic",
        "root": ADOPTED,
        "created": False,
    }

    again = publish_system(
        adopting, STORE, ask=wwi_model(), suggester=None, clock=_clock()
    )
    assert again.state == PUBLISHED
    assert adopting.record.semantic_project()["created"] is False


def test_an_adopted_project_another_system_writes_or_that_is_gone_is_refused(
    target: Target,
) -> None:
    adopting = _adopting(target)
    (theirs,) = [p for p in target.semantic_layer.projects if p.id == 2052]
    theirs.files[GENERATED] = (
        "# Generated from the ontology of system finance. Each publication\n"
    )
    before = dict(theirs.files)
    with pytest.raises(
        semantic_publish.ProjectConflict, match="not generated from system wwi"
    ):
        publish_system(adopting, STORE, ask=wwi_model(), suggester=None, clock=_clock())
    assert theirs.files == before
    assert adopting.record.semantic_project() is None

    target.semantic_layer.projects.remove(theirs)
    with pytest.raises(
        semantic_publish.ProjectConflict,
        match=f"orders_semantic does not exist at {ADOPTED}",
    ):
        publish_system(adopting, STORE, ask=wwi_model(), suggester=None, clock=_clock())
    assert target.semantic_layer.created == []


FINANCE = "# Generated from the ontology of system finance. Each publication\n"


def test_an_adopted_file_another_system_saves_first_is_left_to_it(
    target: Target,
) -> None:
    """Two systems adopting a project without a generated file both pass the
    first look; the one whose save meets the other's file stops on reading
    it again."""
    adopting = _adopting(target)
    (theirs,) = [p for p in target.semantic_layer.projects if p.id == 2052]

    def finance_publishes(path: str) -> None:
        theirs.files[GENERATED] = FINANCE

    theirs.before_save = finance_publishes

    with pytest.raises(
        semantic_publish.ProjectConflict, match="not generated from system wwi"
    ):
        publish_system(adopting, STORE, ask=wwi_model(), suggester=None, clock=_clock())

    assert theirs.files[GENERATED] == FINANCE
    assert _saves(theirs) == [("save_file", GENERATED, None)]


def test_a_later_publication_checks_the_owner_of_the_file_it_reads() -> None:
    fake = FakeSemanticProject(files={GENERATED: FINANCE})

    with pytest.raises(
        semantic_publish.ProjectConflict, match="not generated from system wwi"
    ):
        _publish(fake, owner="wwi")

    assert fake.files[GENERATED] == FINANCE and _saves(fake) == []


def test_a_probe_failed_on_the_last_metric_leaves_one_metric_in_the_singular() -> None:
    class Probed:
        def refuses(self, statement: str) -> Refusal | None:
            if "AGG(order_count)" in statement:
                raise ProbeFailed("the query ran longer than 300 s")
            return None

    class Generated:
        def metric_names(self) -> list[str]:
            return ["lines.total", "orders.order_count"]

    found, line = semantic_publish.refused_metrics(Probed(), Generated(), _clock())  # type: ignore[arg-type]

    assert found == {}
    assert line == (
        "the probe of metric orders.order_count failed, so 1 of 2 metrics was not "
        "checked and stays as it is: the query ran longer than 300 s"
    )
