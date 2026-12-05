# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A system directory on local disk with its ``ontology.yaml`` and
``system.yaml``, made the process's, and the Hopsworks jobs API faked, for
the tests of what the running app changes in them."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from auto_ontology.hopsworks import config, jobs
from auto_ontology.hopsworks.tests.test_config import DOCUMENT

NEXT_RUN = datetime(2026, 12, 6, 2, 30, tzinfo=UTC)


def system_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **changes: Any
) -> Path:
    """``tmp_path``/``sales-ontology`` holding the contract example of
    ``ontology.yaml`` with ``changes``, and a ``system.yaml``, as the
    process's configuration, read as it is now."""
    directory = tmp_path / "sales-ontology"
    directory.mkdir(parents=True)
    document = {**copy.deepcopy(DOCUMENT), **changes}
    (directory / "ontology.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    (directory / "system.yaml").write_text("name: sales-ontology\n")
    monkeypatch.setenv("ONTOLOGY_CONFIG", str(directory / "ontology.yaml"))
    monkeypatch.setattr(config, "_started", None)
    monkeypatch.setattr(config, "_current", None)
    monkeypatch.setattr(config, "_installed", False)
    return directory


@dataclass
class FakeJob:
    """A Hopsworks job: its configuration, schedule and executions."""

    name: str
    config: dict[str, Any]
    job_schedule: Any = None
    creator: dict[str, str] | None = None
    executions: list[Any] = field(default_factory=list)

    def get_executions(self) -> list[Any]:
        return list(self.executions)

    def run(self, args: str | None = None, await_termination: bool = True) -> None:
        self.executions.append(
            SimpleNamespace(
                state="SUBMITTED",
                submission_time=str(len(self.executions)),
                args=args,
            )
        )

    def schedule(self, cron_expression: str) -> Any:
        self.job_schedule = SimpleNamespace(
            cron_expression=cron_expression,
            enabled=True,
            next_execution_date_time=NEXT_RUN,
        )
        return self.job_schedule


@dataclass
class FakeJobApi:
    """The project's jobs; ``get_job`` names the creator, as the client's
    read does and its ``create_job`` answer does not."""

    jobs: dict[str, FakeJob] = field(default_factory=dict)
    created: list[str] = field(default_factory=list)
    creator: str = "meb10000"

    def get_job(self, name: str) -> FakeJob | None:
        found = self.jobs.get(name)
        if found is not None:
            found.creator = {"username": self.creator}
        return found

    def create_job(self, name: str, settings: dict[str, Any]) -> FakeJob:
        self.created.append(name)
        self.jobs[name] = FakeJob(name, settings)
        return self.jobs[name]


def ingest_job(cron: str | None = "0 0 2 * * ?") -> FakeJob:
    """The system's ingest job as the ontology build creates it."""
    job = FakeJob(
        "sales-ontology-ingest",
        {
            "type": "pythonJobConfiguration",
            "appName": "sales-ontology-ingest",
            "appPath": "/Projects/sales/Users/meb10000/sales-ontology/jobs/ingest.py",
            "environmentName": "python-feature-pipeline",
            "defaultArgs": "--config Users/meb10000/sales-ontology/ontology.yaml",
            "resourceConfig": {"cores": 2.0, "memory": 4096, "gpus": 0},
        },
    )
    if cron is not None:
        job.schedule(cron)
    return job


def job_api(monkeypatch: pytest.MonkeyPatch, *found: FakeJob) -> FakeJobApi:
    """The jobs API of the process's login, over ``found``."""
    api = FakeJobApi({job.name: job for job in found})
    monkeypatch.setattr(jobs, "_api", lambda: api)
    return api
