# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The launchers, when a spawned worker process re-runs them."""

from __future__ import annotations

import multiprocessing
import os
import re
import sys

import pytest

from auto_ontology.hopsworks import launch
from auto_ontology.hopsworks.config import EmbeddingConfig, ModelConfig, OntologyConfig


def test_a_spawned_child_neither_starts_the_app_nor_runs_a_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The chat worker is spawned, and spawn re-runs the system's app.py, which
    # calls app() at import; a second server there fails on the port.
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("bootstrap ran in a spawned child")

    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    monkeypatch.setattr(launch, "bootstrap", refuse)
    launch.app()
    launch.job("ingest")


def test_the_systems_own_tables_are_its_app_tables_and_entity_tables() -> None:
    config = OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        embedding=EmbeddingConfig(mode="external", dimension=1024),
        llm=ModelConfig(mode="external"),
    )
    own = re.compile(launch.own_tables(config, "app_sales_ontology__"))

    for table in (
        "app_sales_ontology__term",
        "customer_entity_alias_1",
        "customer_entity_vectors_1",
    ):
        assert own.search(table), table
    for table in (
        "sales_orders",
        "sales_ontology_semantic_1",
        "my_app_sales_ontology__x",
        "customer_entity_alias_2",
    ):
        assert not own.search(table), table


def test_there_is_no_graph_step() -> None:
    # The jobs and the app publish the graph as they write it.
    assert "graph" not in launch.JOB_MODULES


def test_a_step_the_launcher_does_not_run_exits_before_logging_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bootstrap(argv: list[str], *, job: bool) -> list[str]:
        raise AssertionError("logged in for a step that does not run")

    monkeypatch.setattr(launch, "_in_spawned_child", lambda: False)
    monkeypatch.setattr(launch, "bootstrap", bootstrap)

    with pytest.raises(SystemExit, match="No pipeline step 'graph': the steps are"):
        launch.job("graph")


class _Loading:
    """A model :func:`~auto_ontology.hopsworks.embedding_cpu.start` began
    loading, whose load fails with ``error``."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.waited = False

    def wait(self) -> None:
        self.waited = True
        raise self.error


@pytest.mark.parametrize("job", [True, False])
def test_a_job_waits_for_the_embedding_model_before_its_step_and_the_app_does_not(
    monkeypatch: pytest.MonkeyPatch, job: bool
) -> None:
    from auto_ontology.hopsworks import embedding_cpu
    from auto_ontology.hopsworks.models import ModelConfigError

    loading = _Loading(ModelConfigError("answers 384 dimensions"))
    started: list[tuple[EmbeddingConfig, str]] = []

    def start(config: EmbeddingConfig, files: str, *, now: bool = True) -> _Loading:
        assert now
        started.append((config, files))
        return loading

    monkeypatch.setattr(embedding_cpu, "start", start)
    config = OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        embedding=EmbeddingConfig(
            mode="cpu", model="e5", model_version=1, dimension=768
        ),
        llm=ModelConfig(mode="external"),
    )

    if job:
        with pytest.raises(ModelConfigError, match="384 dimensions"):
            launch.load_embedding_model(config, "/hopsfs/Models/e5/1/Files", job=True)
    else:
        launch.load_embedding_model(config, "/hopsfs/Models/e5/1/Files", job=False)

    assert started == [(config.embedding, "/hopsfs/Models/e5/1/Files")]
    assert loading.waited is job


@pytest.mark.parametrize(
    ("step", "at_start"), [("documents", False), ("compile", True), ("ingest", True)]
)
def test_the_documents_job_loads_the_embedding_model_only_when_it_embeds(
    monkeypatch: pytest.MonkeyPatch, step: str, at_start: bool
) -> None:
    from types import SimpleNamespace

    asked: list[bool] = []

    def bootstrap(
        argv: list[str], *, job: bool, embed_at_start: bool, config_required: bool
    ) -> list[str]:
        asked.append(embed_at_start)
        return []

    monkeypatch.setattr(launch, "_in_spawned_child", lambda: False)
    monkeypatch.setattr(launch, "bootstrap", bootstrap)
    monkeypatch.setattr(
        launch, "import_module", lambda name: SimpleNamespace(main=lambda rest: 0)
    )

    with pytest.raises(SystemExit) as ended:
        launch.job(step)

    assert (ended.value.code, asked) == (0, [at_start])


def test_a_model_loaded_when_needed_is_installed_and_not_loaded_until_then(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.hopsworks import embedding_cpu
    from auto_ontology.hopsworks.tests.test_embedding_cpu import FakeModel

    loads: list[str] = []
    fake = FakeModel(dimension=768)
    monkeypatch.setattr(
        embedding_cpu, "_load", lambda config, files: loads.append(files) or fake
    )
    config = OntologyConfig(
        name="sales-ontology",
        app="sales-ontology",
        feature_store=None,
        embedding=EmbeddingConfig(
            mode="cpu", model="e5", model_version=1, dimension=768
        ),
        llm=ModelConfig(mode="external"),
    )
    try:
        launch.load_embedding_model(config, "files", job=True, now=False)
        assert loads == []

        assert len(embedding_cpu.encode(["a"], "passage", timeout=10)) == 1
        assert loads == ["files"]
    finally:
        embedding_cpu.install(None)


@pytest.mark.parametrize(
    ("argv", "config", "rest"),
    [
        (["--config", "wwi/ontology.yaml"], "wwi/ontology.yaml", []),
        (
            ["--scan-pages", "50", "--config=wwi/ontology.yaml", "-start_time", "t"],
            "wwi/ontology.yaml",
            ["--scan-pages", "50"],
        ),
        (["--source", "wwi_orders"], None, ["--source", "wwi_orders"]),
    ],
)
def test_a_launcher_reads_one_config_and_leaves_the_rest_to_the_step(
    argv: list[str], config: str | None, rest: list[str]
) -> None:
    assert launch.launch_arguments(argv) == (config, rest)


@pytest.mark.parametrize(
    "argv",
    [
        ["--config", "wwi/ontology.yaml", "--config", "other/ontology.yaml"],
        ["--config=wwi/ontology.yaml", "--conf", "other/ontology.yaml"],
        ["--config"],
    ],
)
def test_a_launcher_refuses_arguments_that_name_no_single_config(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """argparse keeps the last of two, and the app's check of a documents
    job read the first."""
    monkeypatch.delenv("ONTOLOGY_CONFIG", raising=False)
    with pytest.raises(launch.ArgumentsRefused):
        launch.launch_arguments(argv)
    with pytest.raises(SystemExit, match="Not started"):
        launch.bootstrap(argv, job=True)
    assert "ONTOLOGY_CONFIG" not in os.environ


CONFIG = "Users/meb10000/sales-ontology/ontology.yaml"
#: Arguments that do not name one ontology.yaml with a --config that is not
#: blank: none, an empty or blank one, and two, one of them abbreviated.
UNNAMED = [
    [],
    ["--scan-pages", "50"],
    ["--config", ""],
    ["--config="],
    ["--config", "  "],
    ["--config", CONFIG, "--config", CONFIG],
    ["--config", CONFIG, "--conf", CONFIG],
]
#: What Hopsworks appends to the arguments of a scheduled run.
SCHEDULED = ["-start_time", "2026-12-06T02:30", "-end_time", "2026-12-06T02:30"]


class _Loaded(Exception):
    """Raised where bootstrap loads ontology.yaml, with the path it loads."""


@pytest.fixture
def loading(monkeypatch: pytest.MonkeyPatch) -> None:
    from auto_ontology.hopsworks import config

    def load() -> None:
        raise _Loaded(os.environ.get("ONTOLOGY_CONFIG"))

    monkeypatch.setattr(config, "load", load)
    monkeypatch.setattr(launch, "_in_spawned_child", lambda: False)
    monkeypatch.setenv("ONTOLOGY_CONFIG", "Users/colleague/other/ontology.yaml")


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("argv", UNNAMED)
def test_the_documents_step_starts_only_from_one_config(
    loading: None, monkeypatch: pytest.MonkeyPatch, argv: list[str], scheduled: bool
) -> None:
    """A direct or scheduled documents run whose arguments do not name the
    wwi system's ontology.yaml once never falls back to ONTOLOGY_CONFIG or
    ./ontology.yaml, whose entries it would read as its runner."""
    monkeypatch.setattr(
        sys, "argv", ["documents.py", *argv, *(SCHEDULED if scheduled else [])]
    )
    with pytest.raises(SystemExit, match="Not started: --config"):
        launch.job("documents")
    assert os.environ["ONTOLOGY_CONFIG"] == "Users/colleague/other/ontology.yaml"


@pytest.mark.parametrize("scheduled", [False, True])
def test_the_documents_step_loads_its_one_config(
    loading: None, monkeypatch: pytest.MonkeyPatch, scheduled: bool
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["documents.py", "--config", CONFIG, *(SCHEDULED if scheduled else [])],
    )
    with pytest.raises(_Loaded, match=CONFIG):
        launch.job("documents")


@pytest.mark.parametrize("argv", [[], ["--config", ""], ["--config="]])
def test_other_steps_keep_the_fallback_to_the_environment(
    loading: None, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["ingest.py", *argv, *SCHEDULED])
    with pytest.raises(_Loaded, match="Users/colleague/other/ontology.yaml"):
        launch.job("ingest")
