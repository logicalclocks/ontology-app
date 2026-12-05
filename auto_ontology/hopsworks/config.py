# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``ontology.yaml``: one ontology system's configuration.

The ontology factory writes the file next to the app's launcher; its shape is
the contract in HWORKS-3744_api.md section 3, at schema version 2 (plan D35):
a system's sources are feature groups, either the tables of a SQL data source,
which the ingest job mounts, or feature groups picked by name and version, or
every feature group of the feature store (``feature_groups: all``).
``tables: all`` and ``feature_groups: all`` take an ``exclude`` list of
shell-style patterns (``*``, ``?``, ``[...]``, as :func:`fnmatch.fnmatchcase`
matches them): names come in families, a staging or backup set, and an exact
name is a pattern too. :func:`load` finds it, validates it and keeps it for
the process; :func:`current` reads it as it is now, for the app, which runs
while it is replaced.

``documents`` lists the files the documents job reads (HWORKS-3942 plan D2,
D11, D12), each entry a project directory or a file::

    documents:
      - path: Resources/handbooks       # a directory, read with its subdirectories
        kinds: [glossary, guide]        # required: glossary, guide, both, or other
        include: ["*.pdf", "*.docx"]    # optional; every file when absent
        exclude: ["drafts/*"]           # optional
        recursive: false                # optional, default true
        language: sv                    # optional, the documents' language
        scan: true                      # optional, default false
        role_addresses: [planering]     # optional, more role words
      - path: Resources/handbooks/codes.xlsx
        kinds: [glossary]
      - path: Resources/notices
        kinds: [other]                  # indexed for search only

``other`` stands alone: such a document's passages are searched and cited,
and nothing is extracted from it. ``recursive: false`` reads the files of
the directory itself and none of its subdirectories.

``language`` at the top level names the system's language, as an ISO
639-1 code such as ``sv``: what compile writes for the glossary is written
in it. Without it the system's language is the one most of its glossary
and guide passages are in, which the documents job records once
(:mod:`auto_ontology.documents.language`).

``include`` and ``exclude`` are shell-style patterns matched against a file's
path below the entry's directory, where ``*`` also matches ``/``. A file two
entries cover belongs to the more specific one, the one whose path is longer:
a file named on its own wins over its directory, a subdirectory over its
parent. ``scan`` lets the job read the pages of a PDF that have no text layer
with ``llm.vision_model``, the model of the strong role's endpoint that reads
images, by default ``llm.model`` (plan D12).

The job replaces the personal identifiers in a passage before it stores it
(:mod:`auto_ontology.pii_detection.text`), every e-mail address among them
but one that names a function, such as ``registrator@`` or
``kundtjanst.lgr@``. ``role_addresses`` adds words to the ones such an
address may be made of, compared without case and with å, ä and ö as a, a
and o; it applies to the files of its entry from their next read. Nothing
turns the replacement of personal addresses off.
"""

from __future__ import annotations

import os
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from auto_ontology.hopsworks.current_files import CurrentFile, FileState
from auto_ontology.hopsworks.current_files import read as read_current

_HOPSFS_MOUNT = Path("/hopsfs")

SCHEMA_VERSION = 2

#: The catalog schema the feature groups picked by name are filed under; a
#: data source's tables are filed under the data source's name.
FEATURE_GROUPS_SCHEMA = "feature_groups"

SEMANTIC_MODES = ("FOLLOW", "PINNED")

#: What the user says a document is (plan D11): a glossary, a guide (a
#: how-to or handbook), both, or other, a document only searched.
DOCUMENT_KINDS = ("glossary", "guide", "other")
OTHER = "other"

#: Keys of schema version 1 that version 2 does not have.
_RETIRED_KEYS = ("mount_tables", "schemas", "table_regex")


@dataclass(frozen=True)
class DataSourceEntry:
    """Tables of a SQL data source, mounted as external feature groups.

    ``tables`` is ``None`` for every table the data source lists in
    ``database``, less those ``exclude`` matches, by name or as
    ``<schema>.<table>``. A table is named as the data source lists it, or as
    ``<schema or database>.<table>`` where the name alone fits several.
    ``database`` is the database to list; without it, the only one the data
    source lists, or the one holding each named table.
    """

    data_source: str
    tables: tuple[str, ...] | None
    database: str | None = None
    exclude: tuple[str, ...] = ()

    @property
    def schema(self) -> str:
        return self.data_source


@dataclass(frozen=True)
class FeatureGroupRef:
    name: str
    version: int


@dataclass(frozen=True)
class FeatureGroupsEntry:
    """Feature groups picked by name and version, or with ``feature_groups``
    ``None`` every feature group of the feature store whose name ``exclude``
    does not match.

    ``implied_by`` names the ``data_source`` entry over the project's own
    online database whose ``tables: all`` stands for ``feature_groups: all``
    where ``ontology.yaml`` has no ``feature_groups`` entry
    (:class:`~auto_ontology.hopsworks.sources_stage.SourcesStage`).
    """

    feature_groups: tuple[FeatureGroupRef, ...] | None
    exclude: tuple[str, ...] = ()
    implied_by: str | None = None

    @property
    def schema(self) -> str:
        return FEATURE_GROUPS_SCHEMA


SourceEntry = DataSourceEntry | FeatureGroupsEntry


@dataclass(frozen=True)
class DocumentsEntry:
    """Files the documents job reads: the directory or file ``path``
    (project-relative, without a leading or trailing ``/``) and what they
    are."""

    path: str
    kinds: tuple[str, ...]
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    language: str | None = None
    scan: bool = False
    #: Words a role e-mail address of these files may be made of, beside
    #: :data:`~auto_ontology.pii_detection.text.ROLE_WORDS`.
    role_addresses: tuple[str, ...] = ()
    #: Whether the files of the directory's subdirectories are read too.
    recursive: bool = True


@dataclass(frozen=True)
class SemanticProjectConfig:
    """``root`` is set for an existing project the system adopted
    (``adopted: true``), which compile writes into and deleting the system
    keeps; ``None`` for the project the system creates at its own root."""

    name: str
    mode: str = "FOLLOW"
    root: str | None = None

    @property
    def adopted(self) -> bool:
        return self.root is not None


@dataclass(frozen=True)
class ModelConfig:
    mode: str
    deployment: str | None = None
    model: str | None = None


#: The texts the e5 models were trained to read before a question and before a
#: stored text, which ``embedding.mode: cpu`` writes when ``ontology.yaml``
#: names none, as the CPU deployment's predictor does.
E5_PREFIXES = {"query": "query: ", "passage": "passage: "}


@dataclass(frozen=True)
class EmbeddingConfig(ModelConfig):
    dimension: int = 2048
    request: str = "v1-prefix"
    #: ``cpu``: the version of the Model Registry model ``model`` names.
    model_version: int | None = None
    #: ``cpu``: the text before a question and before a stored text.
    query_prefix: str = E5_PREFIXES["query"]
    passage_prefix: str = E5_PREFIXES["passage"]


@dataclass(frozen=True)
class OntologyConfig:
    name: str
    app: str
    feature_store: str | None
    embedding: EmbeddingConfig
    #: The strong role (``REASONING``): SQL generation and compilation.
    llm: ModelConfig
    #: The cheap role (``NON_REASONING``); ``None`` gives it ``llm``.
    llm_fast: ModelConfig | None = None
    #: One entry per data source, and at most one of picked feature groups.
    sources: tuple[SourceEntry, ...] = ()
    semantic_project: SemanticProjectConfig | None = None
    jobs: dict[str, str] = field(default_factory=dict)
    pii_detection: bool = False
    distinct_value_probing: bool = True
    semantic_compilation: bool = True
    #: The cluster's Platform Intelligence model describes the features of a
    #: table when it is mounted. It is sent sample rows of the table, before
    #: personal data has been detected in it. On unless ``ontology.yaml``
    #: says ``false``, as the factory's form defaults it.
    describe_tables: bool = True
    #: Entity resolution may resolve columns tagged as personal data.
    entity_resolution_pii: bool = False
    #: What every feature group of this system is named after: the slug with
    #: ``_`` for ``-`` unless given.
    feature_group_stem: str = ""
    documents: tuple[DocumentsEntry, ...] = ()
    #: ``llm.vision_model``: the model on the strong role's endpoint that
    #: reads a rendered page; ``None`` gives it ``llm``'s model.
    vision_model: str | None = None
    #: The system's language, an ISO 639-1 code; ``None`` leaves it to the
    #: documents (:func:`auto_ontology.documents.language.system_language`).
    language: str | None = None

    def __post_init__(self) -> None:
        if not self.feature_group_stem:
            object.__setattr__(self, "feature_group_stem", self.name.replace("-", "_"))
        if self.semantic_project is None:
            object.__setattr__(
                self,
                "semantic_project",
                SemanticProjectConfig(name=_valid_project_name(self.name)),
            )


class ConfigError(ValueError):
    """``ontology.yaml`` is missing, unreadable or does not match the contract."""


def _valid_project_name(name: str) -> str:
    valid = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
    return valid if valid[:1].isalpha() else f"s_{valid}"


def _source_entries(raw: Any) -> tuple[SourceEntry, ...]:
    """``sources`` as entries: one per data source, the picked feature groups
    of every ``feature_groups`` item in one."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError("sources must be a list")
    entries: list[SourceEntry] = []
    picked: list[FeatureGroupRef] = []
    every: tuple[str, ...] | None = None
    for item in raw:
        if not isinstance(item, dict):
            raise ConfigError(f"a source must be a mapping, not {item!r}")
        retired = sorted(set(item) & set(_RETIRED_KEYS))
        if retired:
            raise ConfigError(f"sources[].{retired[0]} is not in schema version 2")
        if ("data_source" in item) == ("feature_groups" in item):
            raise ConfigError(
                "a source names either a data_source or feature_groups, not "
                f"{sorted(item)}"
            )
        if "feature_groups" in item:
            if item["feature_groups"] == "all":
                if every is not None:
                    raise ConfigError("feature_groups: all is listed twice")
                every = _exclude(item, "feature_groups: all")
                continue
            if "exclude" in item:
                raise ConfigError("exclude goes with feature_groups: all")
            if not isinstance(item["feature_groups"], list | None):
                raise ConfigError("feature_groups must be a list or 'all'")
            for group in item["feature_groups"] or ():
                if not isinstance(group, dict) or "name" not in group:
                    raise ConfigError(f"a picked feature group needs a name: {group!r}")
                picked.append(
                    FeatureGroupRef(str(group["name"]), int(group.get("version", 1)))
                )
            continue
        name = str(item["data_source"]).strip()
        tables = item.get("tables")
        if tables == "all":
            selected = None
        elif isinstance(tables, list) and all(isinstance(t, str) for t in tables):
            selected = tuple(tables)
            if "exclude" in item:
                raise ConfigError(f"data source {name}: exclude goes with tables: all")
        else:
            raise ConfigError(f"data source {name}: tables must be a list or 'all'")
        if name == FEATURE_GROUPS_SCHEMA:
            raise ConfigError(
                f"a data source may not be called {FEATURE_GROUPS_SCHEMA!r}: "
                "the picked feature groups are filed under that name"
            )
        if any(e.schema == name for e in entries):
            raise ConfigError(f"data source {name} is listed twice")
        entries.append(
            DataSourceEntry(
                name,
                selected,
                item.get("database") or None,
                _exclude(item, f"data source {name}") if selected is None else (),
            )
        )
    if every is not None:
        if picked:
            raise ConfigError(
                "feature_groups: all takes every feature group: pick none beside it"
            )
        entries.append(FeatureGroupsEntry(None, every))
    elif picked:
        if len(set(picked)) != len(picked):
            raise ConfigError("a feature group is picked twice")
        entries.append(FeatureGroupsEntry(tuple(picked)))
    return tuple(entries)


def _exclude(item: dict[str, Any], what: str) -> tuple[str, ...]:
    found = item.get("exclude")
    if found is None:
        return ()
    if not isinstance(found, list) or not all(
        isinstance(name, str) and name.strip() for name in found
    ):
        raise ConfigError(f"{what}: exclude must be a list of names or patterns")
    return tuple(name.strip() for name in found)


#: The longest ``include`` or ``exclude`` pattern, as hopsworks-ee's
#: ``Glob.MAX_LENGTH`` counts the factory's.
MAX_PATTERN_LENGTH = 200


def pattern_problem(pattern: str) -> str | None:
    """Why ``pattern``, as written, cannot be one of a documents entry's
    ``include`` or ``exclude``, by the rules hopsworks-ee's
    ``Glob.problem``, the factory form and the CLI check each of a list
    by; ``None`` when it can. It is empty or whitespace alone, starts or
    ends with whitespace, which is what :meth:`str.isspace` counts (a
    no-break space too), is longer than :data:`MAX_PATTERN_LENGTH`
    characters, holds a control character, starts with ``/`` or has a
    ``..`` part."""
    if not pattern.strip():
        return "A pattern is empty."
    if pattern[0].isspace() or pattern[-1].isspace():
        return "A pattern starts or ends with a space."
    if len(pattern) > MAX_PATTERN_LENGTH:
        return f"A pattern is longer than {MAX_PATTERN_LENGTH} characters."
    if any(unicodedata.category(char) == "Cc" for char in pattern):
        return f"The pattern {pattern!r} holds a control character."
    if pattern.startswith("/"):
        return (
            f"The pattern {pattern} is absolute; patterns match the path below "
            "the directory."
        )
    if ".." in pattern.split("/"):
        return f"The pattern {pattern} leaves the directory with .."
    return None


def _patterns(item: dict[str, Any], key: str, what: str) -> tuple[str, ...]:
    """``item``'s ``key`` list, each pattern stripped of whitespace at its
    ends and then checked; none when it is absent or empty, which restricts
    nothing. No client saves a pattern with whitespace at an end
    (:func:`pattern_problem`), and the loader stripped one before it
    checked patterns as written, so an older file's keeps selecting what it
    did."""
    found = item.get(key)
    if found is None:
        return ()
    if not isinstance(found, list) or not all(
        isinstance(pattern, str) for pattern in found
    ):
        raise ConfigError(f"{what}: {key} must be a list of patterns")
    stripped = tuple(pattern.strip() for pattern in found)
    for pattern in stripped:
        problem = pattern_problem(pattern)
        if problem is not None:
            raise ConfigError(f"{what}: {key}: {problem}")
    return stripped


def _documents_entries(raw: Any) -> tuple[DocumentsEntry, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError("documents must be a list")
    entries: list[DocumentsEntry] = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ConfigError(f"a documents entry needs a path: {item!r}")
        path = item["path"].strip().strip("/")
        what = f"documents entry {path or item['path']!r}"
        if not path:
            raise ConfigError(f"{what}: the path is empty")
        unknown = sorted(
            set(item)
            - {
                "path",
                "kinds",
                "include",
                "exclude",
                "recursive",
                "language",
                "scan",
                "role_addresses",
            }
        )
        if unknown:
            raise ConfigError(f"{what}: unknown key {unknown[0]}")
        kinds = item.get("kinds")
        refused = kinds_problem(kinds)
        if refused:
            raise ConfigError(f"{what}: {refused}")
        language = item.get("language")
        if language is not None and not (
            isinstance(language, str) and language.strip()
        ):
            raise ConfigError(f"{what}: language must be text, such as sv or en")
        scan = item.get("scan", False)
        if not isinstance(scan, bool):
            raise ConfigError(f"{what}: scan must be true or false")
        recursive = item.get("recursive", True)
        if not isinstance(recursive, bool):
            raise ConfigError(f"{what}: recursive must be true or false")
        if any(entry.path == path for entry in entries):
            raise ConfigError(f"{what} is listed twice")
        entries.append(
            DocumentsEntry(
                path=path,
                kinds=tuple(kind for kind in DOCUMENT_KINDS if kind in kinds),
                include=_patterns(item, "include", what),
                exclude=_patterns(item, "exclude", what),
                language=language.strip() if language else None,
                scan=scan,
                role_addresses=_role_words(item, what),
                recursive=recursive,
            )
        )
    return tuple(entries)


def kinds_problem(kinds: Any) -> str | None:
    """Why ``kinds`` does not say what a document is; ``None`` when it does:
    a non-empty list of ``glossary`` and ``guide``, or ``other`` alone."""
    if (
        not isinstance(kinds, list)
        or not kinds
        or not set(kinds) <= set(DOCUMENT_KINDS)
    ):
        return (
            "kinds must name what the documents are, glossary, guide, both or "
            "other, as in kinds: [glossary, guide]"
        )
    if OTHER in kinds and len(set(kinds)) > 1:
        return "other stands alone: a document is read for terms or only searched"
    return None


#: A role word: letters, digits, ``-`` and ``_``, as an address's local part
#: holds them, and å, ä and ö.
_ROLE_WORD = re.compile(r"[a-z0-9åäö][a-z0-9åäö_-]+")


def _role_words(item: dict[str, Any], what: str) -> tuple[str, ...]:
    found = item.get("role_addresses", [])
    if not isinstance(found, list) or not all(
        isinstance(word, str) and _ROLE_WORD.fullmatch(word.strip().lower())
        for word in found
    ):
        raise ConfigError(
            f"{what}: role_addresses must be a list of words a role e-mail "
            "address is made of, such as [planering, lager]"
        )
    return tuple(word.strip().lower() for word in found)


def _vision_model(llm: dict[str, Any]) -> str | None:
    value = llm.get("vision_model")
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("llm.vision_model must name a model")
    return value.strip()


def _language(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z]{2,3}", value.strip()):
        raise ConfigError("language must be an ISO 639-1 code, such as sv or en")
    return value.strip().lower()


def _semantic_project(raw: Any, system: str) -> SemanticProjectConfig:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ConfigError("semantic_project must be a mapping")
    mode = str(raw.get("mode") or "FOLLOW").upper()
    if mode not in SEMANTIC_MODES:
        raise ConfigError(f"semantic_project.mode must be FOLLOW or PINNED, not {mode}")
    adopted = raw.get("adopted", False)
    if not isinstance(adopted, bool):
        raise ConfigError("semantic_project.adopted must be true or false")
    root = raw.get("root")
    if adopted != (root is not None):
        raise ConfigError(
            "semantic_project.root and adopted: true go together: they name an "
            "existing semantic project the system writes into"
        )
    if adopted:
        root = _adopted_root(root)
        if not raw.get("name"):
            raise ConfigError("semantic_project.name must name the adopted project")
    return SemanticProjectConfig(
        name=str(raw.get("name") or _valid_project_name(system)), mode=mode, root=root
    )


#: What a semantic project's root path starts with before its path in the
#: Hopsworks project, as the semantic layer names it: a scheme and
#: authority, ``/Projects/<project>/``.
_PROJECT_DIRECTORY = re.compile(r"^(?:hdfs://[^/]*)?/*(?:Projects/[^/]+/)?")


def _adopted_root(root: Any) -> str:
    """``root`` of an adopted semantic project, made project-relative from
    the root path the semantic layer gives too. Raises :class:`ConfigError`
    for one that is not in the project, and for one in a member's home,
    which the other members cannot read."""
    if not isinstance(root, str):
        raise ConfigError("semantic_project.root must be the project's root path")
    relative = _PROJECT_DIRECTORY.sub("", root.strip()).strip("/")
    if not relative:
        raise ConfigError("semantic_project.root must be the project's root path")
    parts = relative.split("/")
    if "://" in relative or any(part in ("", ".", "..") for part in parts):
        raise ConfigError(
            f"semantic_project.root {root!r} must be a path in the project, such "
            "as Resources/semantic/sales"
        )
    if parts[0] == "Users":
        raise ConfigError(
            f"semantic_project.root {root!r} is in a member's home, which the "
            "other members cannot read"
        )
    return relative


def _resolve(path: str) -> Path | None:
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        mounted = _HOPSFS_MOUNT / candidate
        if mounted.is_file():
            return mounted
    return None


def _download(path: str) -> Path:
    from auto_ontology.hopsworks.client import login

    project = login()
    target = Path(os.environ.get("TMPDIR", "/tmp")) / "ontology-config"
    target.mkdir(parents=True, exist_ok=True)
    local = project.get_dataset_api().download(path, str(target), overwrite=True)
    return Path(local)


def config_path() -> str:
    """Where the config lives: ``--config`` (via ``ONTOLOGY_CONFIG``) or ``./ontology.yaml``."""
    return os.environ.get("ONTOLOGY_CONFIG", "ontology.yaml")


def config_file() -> Path:
    """``ontology.yaml``, absolute: where it is found locally or under
    ``/hopsfs``, else :func:`config_path` as given."""
    path = config_path()
    return (_resolve(path) or Path(path)).absolute()


def system_directory() -> Path:
    """The absolute directory of ``ontology.yaml``. The app reads
    ``./ontology.yaml`` in the system directory and a job names it by its
    project-relative path, so both resolve to the same directory under
    ``/hopsfs``."""
    path = config_path()
    located = _resolve(path) or Path(path)
    return located.resolve().parent


def graph_path() -> Path:
    """Where the earlier layout's graph job published its projection of the
    ontology in RonDB: ``relate.db`` beside ``ontology.yaml``, absolute.

    Nothing writes it any more. A system directory that holds one was built
    with the earlier layout, which the app and the jobs refuse
    (:class:`~auto_ontology.store.errors.LegacyStoreError`).
    """
    return system_directory() / "relate.db"


def store_root() -> Path:
    """The root of the system's graph store, which holds its checkpoints:
    ``relate/graph`` beside ``ontology.yaml``, absolute (plan D11)."""
    return system_directory() / "relate" / "graph"


_LLM_MODES = ("gateway", "external", "local")
#: ``deployment`` is a Python predictor deployment of the project, which
#: answers KServe ``:predict`` rather than the OpenAI API; ``cpu`` a Model
#: Registry model the app and the jobs load themselves.
_EMBEDDING_MODES = (*_LLM_MODES, "deployment", "cpu")


def _mode(block: dict[str, Any], key: str, modes: tuple[str, ...] = _LLM_MODES) -> str:
    mode = block["mode"]
    if mode not in modes:
        raise ConfigError(
            f"{key}.mode must be {', '.join(modes[:-1])} or {modes[-1]}, not {mode!r}"
        )
    if mode == "gateway" and not block.get("model"):
        raise ConfigError(f"{key}.model must name the model in gateway mode")
    if mode == "deployment" and not block.get("deployment"):
        raise ConfigError(
            f"{key}.deployment must name the deployment in deployment mode"
        )
    if mode == "deployment" and not block.get("dimension"):
        raise ConfigError(
            f"{key}.dimension must be the size of the deployment's vectors in "
            "deployment mode"
        )
    if mode == "cpu":
        if not block.get("model"):
            raise ConfigError(
                f"{key}.model must name the Model Registry model in cpu mode"
            )
        version = block.get("model_version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ConfigError(
                f"{key}.model_version must be the model's version in cpu mode"
            )
        if not block.get("dimension"):
            raise ConfigError(
                f"{key}.dimension must be the size of the model's vectors in cpu mode"
            )
    return mode


def _prefix(block: dict[str, Any], key: str, input_type: str) -> str:
    """``block``'s prefix for ``input_type``: e5's when it names none, no
    prefix when it is null."""
    if f"{input_type}_prefix" not in block:
        return E5_PREFIXES[input_type]
    value = block[f"{input_type}_prefix"]
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ConfigError(f"{key}.{input_type}_prefix must be text, not {value!r}")
    return value


def _model(document: dict[str, Any], key: str) -> ModelConfig:
    block = document[key]
    if not isinstance(block, dict):
        raise ConfigError(f"{key} must be a mapping")
    return ModelConfig(
        mode=_mode(block, key),
        deployment=block.get("deployment"),
        model=block.get("model"),
    )


def parse(document: dict[str, Any]) -> OntologyConfig:
    """Validate a loaded ``ontology.yaml``. Raises :class:`ConfigError` on any mismatch."""
    try:
        if document.get("schema_version") == 1:
            raise ConfigError(
                "ontology.yaml is at schema version 1, whose sources the "
                "ontology read through its own connections; this version reads "
                "them as Hopsworks feature groups. Rebuild the system with the "
                "ontology factory."
            )
        if document.get("schema_version") != SCHEMA_VERSION:
            raise ConfigError(
                f"unsupported schema_version {document.get('schema_version')!r}"
            )
        if "mount_tables" in document:
            raise ConfigError(
                "mount_tables is not in schema version 2: every table is mounted"
            )
        # A system built while the vectors were feature groups names them
        # here; its stem is still what its entity feature groups are named
        # after.
        groups = document.get("feature_groups") or {}
        embedding = document["embedding"]
        embedding_mode = _mode(embedding, "embedding", _EMBEDDING_MODES)
        llm = _model(document, "llm")
        llm_fast = (
            _model(document, "llm_fast")
            if document.get("llm_fast") is not None
            else None
        )
        if embedding.get("request", "v1-prefix") not in ("v1-prefix", "v2-embed"):
            raise ConfigError(
                f"embedding.request {embedding['request']!r} is not v1-prefix or v2-embed"
            )
        return OntologyConfig(
            name=document["name"],
            app=document["app"],
            feature_store=document.get("feature_store"),
            embedding=EmbeddingConfig(
                mode=embedding_mode,
                deployment=embedding.get("deployment"),
                model=embedding.get("model"),
                dimension=int(embedding.get("dimension", 2048)),
                request=embedding.get("request", "v1-prefix"),
                model_version=embedding.get("model_version"),
                query_prefix=_prefix(embedding, "embedding", "query"),
                passage_prefix=_prefix(embedding, "embedding", "passage"),
            ),
            llm=llm,
            llm_fast=llm_fast,
            sources=_source_entries(document.get("sources")),
            semantic_project=_semantic_project(
                document.get("semantic_project"), document["name"]
            ),
            jobs=dict(document.get("jobs") or {}),
            pii_detection=bool(document.get("pii_detection", False)),
            distinct_value_probing=bool(document.get("distinct_value_probing", True)),
            semantic_compilation=bool(document.get("semantic_compilation", True)),
            describe_tables=bool(document.get("describe_tables", True)),
            entity_resolution_pii=bool(document.get("entity_resolution_pii", False)),
            feature_group_stem=str(groups.get("data_objects") or "").removesuffix(
                "_data_objects"
            ),
            documents=_documents_entries(document.get("documents")),
            vision_model=_vision_model(document["llm"]),
            language=_language(document.get("language")),
        )
    except KeyError as missing:
        raise ConfigError(f"ontology.yaml is missing {missing}") from None


def parse_file(data: bytes, where: object = "ontology.yaml") -> OntologyConfig:
    """Validate the bytes of an ``ontology.yaml`` read from ``where``.
    Raises :class:`ConfigError` for text that is not YAML, not a mapping or
    does not match the contract, as a file cut short is."""
    try:
        document = yaml.safe_load(data.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {where}: {exc}") from exc
    if not isinstance(document, dict):
        raise ConfigError(f"{where} does not hold a mapping")
    return parse(document)


_lock = threading.RLock()
_started: OntologyConfig | None = None
_installed = False
_current: CurrentFile[OntologyConfig] | None = None


def load() -> OntologyConfig:
    """The configuration the process started with, read on first use and
    kept: what a job runs with, and what the app's stores, models and
    identity are made from. Raises :class:`ConfigError` when it cannot be
    found or parsed."""
    global _started
    with _lock:
        if _started is None:
            _started = _read_started()
        return _started


def _read_started() -> OntologyConfig:
    path = config_path()
    local = _resolve(path)
    if local is None:
        try:
            local = _download(path)
        except Exception as exc:
            raise ConfigError(
                f"cannot find {path} locally, under /hopsfs, or through the dataset API: {exc}"
            ) from exc
    try:
        data = local.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read {local}: {exc}") from exc
    return parse_file(data, local)


def current() -> OntologyConfig:
    """The configuration as ``ontology.yaml`` holds it now, for what the
    running app takes from it while it runs: the ``documents`` entries and
    ``llm.vision_model``.

    The app's HopsFS mount reads a replaced file cut to its old size, so
    the file is read through the dataset API
    (:mod:`~auto_ontology.hopsworks.current_files`), at most every few
    seconds. A read that fails or does not parse leaves the last
    configuration that parsed in use, at first the one the process started
    with (:func:`load`), and :func:`current_state` says so. Raises
    :class:`ConfigError` as :func:`load` does.
    """
    global _current
    with _lock:
        if _installed:
            return load()
        if _current is None:
            _current = CurrentFile(
                config_file(),
                parse_file,
                started=lambda: load(),
                reader=partial(read_current, mount=_HOPSFS_MOUNT),
            )
        found = _current
    return found.get()


def reread() -> None:
    """Have the next :func:`current` read ``ontology.yaml``, which this
    process just replaced."""
    with _lock:
        found = _current
    if found is not None:
        found.expire()


def current_state() -> FileState | None:
    """How :func:`current` last read ``ontology.yaml``; ``None`` before it
    first did, and in a process given its configuration (:func:`install`)."""
    with _lock:
        found = _current
    return found.state() if found is not None else None


def install(config: OntologyConfig) -> None:
    """Make ``config`` the process's: :func:`load` and :func:`current` return
    it, and nothing reads ``ontology.yaml``. A chat worker is given the
    app's this way, since its own read through the mount would be cut short
    after a replacement."""
    global _started, _installed, _current
    with _lock:
        _started, _installed, _current = config, True, None
