# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The running app's changes to ``ontology.yaml``: its ``documents`` entries
and the name of its documents job.

A change is made as every writer of ``system.yaml`` makes one
(:func:`~auto_ontology.hopsworks.system_record.update_file`), under its own lock
file ``.ontology.yaml.lock`` beside it: the file as HopsFS holds it now,
read through the dataset API, since the app's mount keeps the size of a
file it read before (:mod:`~auto_ontology.hopsworks.current_files`);
changed; parsed as the app and the jobs parse it, so a change they would
refuse is never written; written to a temporary file and renamed over it
only while it is still the version read. The ontology build writes the file
from a template and edits it without the lock, so a write that meets its
edit fails instead of losing it. Comments in the file are lost on the
first write.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from auto_ontology.hopsworks import config as configuration
from auto_ontology.hopsworks.config import OntologyConfig, parse
from auto_ontology.hopsworks.current_files import text
from auto_ontology.hopsworks.system_record import KeptChanging, update_file

LOCK = ".ontology.yaml.lock"

__all__ = ["LOCK", "KeptChanging", "entry_document", "update"]


def update(
    change: Callable[[dict[str, Any]], None], path: Path | None = None
) -> OntologyConfig:
    """Apply ``change`` to ``ontology.yaml`` (``path``, by default the
    process's) and return the configuration written. Raises
    :class:`~auto_ontology.hopsworks.config.ConfigError` for a change the
    file's contract refuses, and :class:`KeptChanging` when the file kept
    changing or another writer held the lock; nothing is written then."""
    target = path or configuration.config_file()
    written: list[OntologyConfig] = []

    def checked(document: dict[str, Any]) -> None:
        change(document)
        written.append(parse(document))

    update_file(target, checked, lock=LOCK, read=text)
    if path is None:
        configuration.reread()
    return written[-1]


def entry_document(entry: configuration.DocumentsEntry) -> dict[str, Any]:
    """``entry`` as ``ontology.yaml`` writes it, without the keys at their
    defaults."""
    document: dict[str, Any] = {"path": entry.path, "kinds": list(entry.kinds)}
    if entry.include:
        document["include"] = list(entry.include)
    if entry.exclude:
        document["exclude"] = list(entry.exclude)
    if not entry.recursive:
        document["recursive"] = False
    if entry.language:
        document["language"] = entry.language
    if entry.scan:
        document["scan"] = True
    if entry.role_addresses:
        document["role_addresses"] = list(entry.role_addresses)
    return document
