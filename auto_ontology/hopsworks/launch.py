# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entry points for the ontology app and jobs on Hopsworks.

The factory copies two-line launchers into the system directory; each calls
:func:`app` or :func:`job`. Both bootstrap the process before importing the
rest of Auto Ontology, because the schema and the model clients read their
environment at import time:

1. find and load ``ontology.yaml`` (``--config``, ``ONTOLOGY_CONFIG``, or
   ``./ontology.yaml``); arguments that name ``--config`` more than once are
   refused (:func:`launch_arguments`), and a step of :data:`CONFIG_REQUIRED`
   starts only from one ``--config`` that is not blank, as the app refuses
   a documents job whose default arguments do otherwise;
2. log in to Hopsworks and set ``ONTOLOGY_TABLE_PREFIX`` from the app's table prefix;
3. for a job, set ``MYSQL_*`` from the member's online storage connector (the
   app gets them from the platform);
4. set the model environment (:mod:`auto_ontology.hopsworks.models`);
5. with ``embedding.mode: cpu``, start loading the embedding model
   (:mod:`auto_ontology.hopsworks.embedding_cpu`): the app is served once it
   has loaded, and a job waits for it here, before its step takes the lease;
   a step of :data:`EMBED_WHEN_NEEDED` loads it when it first embeds.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import re
import sys
from collections.abc import Sequence
from importlib import import_module
from typing import TYPE_CHECKING, Any, NoReturn
from urllib.parse import urlparse

if TYPE_CHECKING:
    from auto_ontology.hopsworks.config import OntologyConfig

logger = logging.getLogger(__name__)

_app_handle: Any = None

#: Job step names to their modules under auto_ontology.jobs.
JOB_MODULES = {
    "ingest": "ingest",
    "compile": "compile",
    "embed": "embed",
    "reset": "reset",
    "resolve": "resolve",
    "documents": "documents",
}
#: Steps whose cpu-mode embedding model loads on the first text they embed,
#: not at start: a documents run that finds nothing changed embeds nothing.
EMBED_WHEN_NEEDED = frozenset({"documents"})
#: Steps that never fall back to ``ONTOLOGY_CONFIG`` or ``./ontology.yaml``:
#: a documents run reads the files its entries name as the member who runs
#: it, so it reads only the entries of the system its job was made for.
CONFIG_REQUIRED = frozenset({"documents"})


def _arguments(value: Any) -> dict[str, str]:
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items()}
    if isinstance(value, list):
        return {
            str(item["name"]): str(item["value"])
            for item in value
            if isinstance(item, dict)
        }
    if isinstance(value, str):
        pairs = (part.split("=", 1) for part in value.split(",") if "=" in part)
        return {key.strip(): val.strip() for key, val in pairs}
    return {}


def job_database_env(feature_store: Any) -> None:
    """Set ``MYSQL_*`` to the member's own user of the project's online
    database, from ``feature_store``'s online storage connector.

    Raises ``KeyError`` when the connector carries no user or no password.
    """
    connector = feature_store.get_online_storage_connector()
    parsed = urlparse(connector.connection_string.removeprefix("jdbc:"))
    arguments = _arguments(connector.arguments)
    os.environ["MYSQL_HOST"] = parsed.hostname or ""
    os.environ["MYSQL_PORT"] = str(parsed.port or 3306)
    os.environ["MYSQL_DB"] = parsed.path.lstrip("/")
    os.environ["MYSQL_USER"] = arguments["user"]
    os.environ["MYSQL_PASSWORD"] = arguments["password"]


def own_tables(config: OntologyConfig, table_prefix: str) -> str:
    """A pattern for the tables the system keeps in the project's online
    database: the app's, under ``table_prefix``, and the online tables of the
    entity alias and vector feature groups,
    ``<stem>_<term>_<key>_entity_alias_<version>`` and
    ``<stem>_<term>_<key>_entity_vectors_<version>``, any system's.

    A source over that database ingests them as data otherwise, as the
    example's ``^sales_`` did with the online table of a feature group.
    """
    from auto_ontology.entities.aliases import VERSION as ALIAS_VERSION

    alternatives = [rf"[a-z0-9_]*_entity_(?:alias|vectors)_{ALIAS_VERSION}$"]
    if table_prefix:
        alternatives.append(re.escape(table_prefix))
    return f"^(?:{'|'.join(alternatives)})"


class ArgumentsRefused(ValueError):
    """A launcher's arguments that do not name one ``ontology.yaml``."""


class _Parser(argparse.ArgumentParser):
    # argparse exits the process on an error; the app reads a job's
    # arguments in a request.
    def error(self, message: str) -> NoReturn:
        raise ArgumentsRefused(message)


def launch_arguments(
    argv: Sequence[str], *, required: bool = False
) -> tuple[str | None, list[str]]:
    """The ``--config`` of a launcher's arguments, ``None`` when they name
    none, and the arguments left for the step, as :func:`bootstrap` reads
    them at start. Raises :class:`ArgumentsRefused` for more than one
    ``--config`` (an abbreviation such as ``--conf`` is one), for arguments
    it cannot read, such as a ``--config`` without a value, and, when
    ``required``, for none or one that is blank."""
    parser = _Parser(add_help=False)
    parser.add_argument("--config", action="append")
    # Appended by Hopsworks to every scheduled run; no step uses them.
    parser.add_argument("-start_time")
    parser.add_argument("-end_time")
    known, rest = parser.parse_known_args(list(argv))
    found = known.config or []
    if len(found) > 1:
        raise ArgumentsRefused(
            f"--config is given {len(found)} times ({', '.join(found)}); "
            "name one ontology.yaml"
        )
    if required and not found:
        raise ArgumentsRefused("--config is not given; name the system's ontology.yaml")
    if required and not found[0].strip():
        raise ArgumentsRefused("--config is blank; name the system's ontology.yaml")
    return (found[0] if found else None), rest


def bootstrap(
    argv: list[str],
    *,
    job: bool,
    embed_at_start: bool = True,
    config_required: bool = False,
) -> list[str]:
    """Prepare the process environment; returns the arguments left for the
    step. Without ``embed_at_start`` the cpu mode's model loads when the
    step first embeds. Exits with the reason for arguments
    :func:`launch_arguments` refuses, ``required`` as
    ``config_required`` says."""
    try:
        config_path, rest = launch_arguments(argv, required=config_required)
    except ArgumentsRefused as refused:
        sys.exit(f"Not started: {refused}")
    if config_path:
        os.environ["ONTOLOGY_CONFIG"] = config_path

    from auto_ontology.hopsworks import models
    from auto_ontology.hopsworks.client import feature_store, login
    from auto_ontology.hopsworks.config import load

    global _app_handle
    config = load()
    project = login()
    _app_handle = project.get_app_api().get_app(config.app)
    if _app_handle is None:
        raise RuntimeError(f"app {config.app!r} does not exist in this project")
    os.environ["ONTOLOGY_TABLE_PREFIX"] = _app_handle.table_prefix or ""
    os.environ["ONTOLOGY_OWN_TABLES"] = own_tables(
        config, _app_handle.table_prefix or ""
    )
    if job:
        job_database_env(feature_store(config.feature_store))
    chosen = models.configure(config)
    logger.info("Ontology %s: models %s", config.name, chosen)
    if config.embedding.mode == "cpu":
        load_embedding_model(
            config, chosen["embedding"]["endpoint"], job=job, now=embed_at_start
        )
    return rest


def load_embedding_model(
    config: OntologyConfig, files: str, *, job: bool, now: bool = True
) -> None:
    """Start loading the cpu mode's model, whose files are at ``files``; a
    job waits for it, and so meets a model that does not fit the system
    before it takes the lease. Raises what the load raises, for a job.
    Without ``now`` the model is the process's but loads on the first text
    embedded, which then meets that error instead."""
    from auto_ontology.hopsworks import embedding_cpu

    model = embedding_cpu.start(config.embedding, files, now=now)
    if job and now:
        model.wait()


def app_handle() -> Any:
    """The Hopsworks app object, once :func:`bootstrap` has run; otherwise ``None``."""
    return _app_handle


def _in_spawned_child() -> bool:
    # A spawned process (the chat worker) re-runs the launcher file that called app()
    # or job() before it runs its own target; there, starting a second server or job
    # would fail on the port or rerun the step instead of answering the question.
    return multiprocessing.parent_process() is not None


def app() -> None:
    """Run the ontology app (API and UI) on ``APP_PORT``. Does nothing in a spawned child process."""
    if _in_spawned_child():
        return
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    bootstrap(sys.argv[1:], job=False)
    from auto_ontology.server.__main__ import main

    main(port=int(os.environ.get("APP_PORT", "8080")))


def job(step: str) -> None:
    """Run one pipeline step of :data:`JOB_MODULES`. Does nothing in a spawned
    child process. Exits with a message for a step it does not run."""
    if _in_spawned_child():
        return
    if step not in JOB_MODULES:
        sys.exit(
            f"No pipeline step {step!r}: the steps are {', '.join(sorted(JOB_MODULES))}"
        )
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    rest = bootstrap(
        sys.argv[1:],
        job=True,
        embed_at_start=step not in EMBED_WHEN_NEEDED,
        config_required=step in CONFIG_REQUIRED,
    )
    module = import_module(f"auto_ontology.jobs.{JOB_MODULES[step]}")
    sys.exit(module.main(rest))
