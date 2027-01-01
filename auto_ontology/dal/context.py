# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The context files of the system's chat agent (HWORKS-3744).

A context file is Markdown the agent reads beside the graph: ``AGENTS.md``,
which it reads on every turn, a skill (``skills/<name>/SKILL.md`` and its
``references/``), a policy (``policies/*.md``) or a guide (``guides/*.md``).
Each is a ``ContextFile`` of the graph, so it has the graph's generations,
restore and provenance; every project copy holds them as files
(:mod:`auto_ontology.store.outline`), which is where the agent reads them.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import yaml

from auto_ontology.dal.types import utcnow
from auto_ontology.store import cypher, graph_schema
from auto_ontology.store.context import graph_transaction

_FILE = graph_schema.node(graph_schema.CONTEXT_FILE)

AGENTS = "AGENTS.md"
SKILL = "skill"
POLICY = "policy"
GUIDE = "guide"
#: The kinds every member's later answers follow; a guide is only read.
FOLLOWED = frozenset({"agents", SKILL, POLICY})
#: Characters a file holds at most: the store loads every body on each open.
MAX_CHARS = 100_000

_NAME = r"[a-z0-9][a-z0-9_-]{0,63}"
_PATH = re.compile(
    rf"(?P<agents>AGENTS\.md)"
    rf"|(?P<policy>policies/{_NAME}\.md)"
    rf"|(?P<guide>guides/{_NAME}\.md)"
    rf"|skills/(?P<skill>[a-z0-9][a-z0-9-]{{0,63}})/"
    rf"(?:SKILL\.md|references/{_NAME}\.md)"
)
#: A skill's front matter, as Agent Skills have it.
_FRONT = re.compile(r"\A---\n(?P<head>.*?)\n---\n", re.DOTALL)

_FIELDS = (
    "c.id AS id, c.path AS path, c.kind AS kind, c.created AS created,\n"
    "  c.modified AS modified, c.created_by AS created_by,\n"
    "  c.modified_by AS modified_by, size(c.body) AS size"
)


class Refused(ValueError):
    """A path no context file can have, or a body its kind does not take."""


class Changed(Exception):
    """The file is not the one the writer read."""


def kind_of(path: str) -> str:
    """The kind of the file at ``path``. Raises :class:`Refused` for a path
    that is none of a context file's."""
    found = _PATH.fullmatch(path)
    if found is None:
        raise Refused(
            f"{path!r} is not a context file's path: AGENTS.md, "
            "skills/<name>/SKILL.md, skills/<name>/references/<file>.md, "
            "policies/<file>.md or guides/<file>.md, in lower case"
        )
    if found["agents"]:
        return "agents"
    if found["policy"]:
        return POLICY
    if found["guide"]:
        return GUIDE
    return SKILL


def check(path: str, body: str) -> str:
    """The kind of ``path``, once ``body`` is one it takes: at most
    :data:`MAX_CHARS`, and for a skill's ``SKILL.md`` front matter whose
    ``name`` is the skill's directory and that has a ``description``.
    Raises :class:`Refused`."""
    kind = kind_of(path)
    if len(body) > MAX_CHARS:
        raise Refused(f"{path} has {len(body)} characters, above {MAX_CHARS}")
    if path.endswith("/SKILL.md"):
        name = path.split("/")[1]
        front = _FRONT.match(body.replace("\r\n", "\n"))
        try:
            # As deepagents reads it: a skill it cannot parse is left out.
            fields = yaml.safe_load(front["head"]) if front else None
        except yaml.YAMLError:
            fields = None
        if (
            not isinstance(fields, dict)
            or str(fields.get("name") or "").strip() != name
            or not str(fields.get("description") or "").strip()
        ):
            raise Refused(
                f"{path} must start with front matter between --- lines naming "
                f"the skill (name: {name}) and saying when it is used "
                "(description: ...)"
            )
    return kind


def files() -> list[dict[str, Any]]:
    """Every context file without its body, by path: ``id``, ``path``,
    ``kind``, the audit fields and ``size`` in characters."""
    return cypher.read(f"MATCH (c:ContextFile)\nRETURN {_FIELDS}\nORDER BY path")


def read(path: str) -> dict[str, Any] | None:
    """The file at ``path`` with its ``body``; ``None`` when there is none."""
    rows = cypher.read(
        f"MATCH (c:ContextFile {{path: $path}})\nRETURN {_FIELDS}, c.body AS body",
        path=path,
    )
    return rows[0] if rows else None


def write(
    path: str,
    body: str,
    *,
    by: str | None,
    create: bool = False,
    base: datetime | None = None,
) -> dict[str, Any]:
    """Make ``body`` the file at ``path``, created when there is none.
    Returns the file without its body. Raises :class:`Refused` as
    :func:`check` does, and :class:`Changed` when a file is at ``path`` and
    ``create`` says there is none, or when it is gone or was written after
    ``base``, the time the file the writer read was last written."""
    kind = check(path, body)
    with graph_transaction():
        refuse_changed(path, create=create, base=base)
        rows = cypher.write(
            "MATCH (c:ContextFile {path: $path})\n"
            + cypher.changing("c", "SET c += $values")
            + f"\nRETURN {_FIELDS}",
            path=path,
            values=_FILE.stored(
                {"body": body, "kind": kind, "modified": utcnow(), "modified_by": by}
            ),
        )
        if rows:
            return rows[0]
        return cypher.write(
            f"CREATE (c:ContextFile) SET c = $props SET c += $prov\nRETURN {_FIELDS}",
            props=_FILE.created(
                {"path": path, "kind": kind, "body": body, "created_by": by}
            ),
        )[0]


def refuse_changed(
    path: str, *, create: bool = False, base: datetime | None = None
) -> None:
    """Raise :class:`Changed` when a file is at ``path`` and ``create`` says
    there is none, or when it is gone or was written after ``base``."""
    if create and read(path) is not None:
        raise Changed(f"There is a file {path} already: open it to change it")
    if base is not None and _written(path) != base:
        raise Changed(
            f"{path} was changed or deleted since you opened it: copy your "
            "text, open the file again and make your change there"
        )


def _written(path: str) -> datetime | None:
    """When the file at ``path`` was last written; ``None`` when there is none."""
    found = read(path)
    return None if found is None else found["modified"] or found["created"]


def delete(path: str, *, base: datetime | None = None) -> bool:
    """Delete the file at ``path``; whether there was one. Raises
    :class:`Changed` when it was written after ``base``."""
    with graph_transaction():
        if base is not None and _written(path) not in (None, base):
            raise Changed(
                f"{path} was changed since you opened it: open the file again "
                "before you delete it"
            )
        return bool(
            cypher.write(
                "MATCH (c:ContextFile {path: $path})\n"
                "WITH c, c.id AS id DETACH DELETE c RETURN id",
                path=path,
            )
        )
