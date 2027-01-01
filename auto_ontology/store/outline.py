# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The Markdown a project copy holds beside its store (HWORKS-3744).

Read from a copy's own store, which holds only what the allowlist lets a
reader see, and written into the copy's directory before its manifest lists
the files, by :func:`write_views` and :func:`write_context`:

``views/``    the ontology as Markdown, for an agent to read a little at a
              time: ``index.md``, then ``terms.md``, ``metrics.md``,
              ``processes.md``, ``rules.md`` and ``acronyms.md``; no page
              of tables, which the agent reads from the semantic layer as
              the member who asks. What nobody has certified is marked
              :data:`UNREVIEWED`
``context/``  the ``ContextFile`` nodes at their paths, a default
              ``AGENTS.md`` when none was written, and
              ``policies/_documents.md``, the business rules of the documents
              read as policies

A copy is never written again, so neither is a file of it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import relate

VIEWS = "views"
CONTEXT = "context"

DEFAULT_AGENTS = """\
# How to answer from this ontology

- Numbers, trends, lists of records and charts: ask_data, which runs the
  semantic layer's metrics. Never state a figure about the organisation that a
  tool did not give.
- What a term means, how items relate, a process's steps, a business rule:
  /views/ (start at /views/index.md), or cypher for anything the views do not
  answer.
- Policies in /context/policies/ bind every answer they apply to: say which
  one you followed. policies/_documents.md holds the rules of the documents
  read as policies.
- Guides in /context/guides/ describe how the organisation works.
- Skills in /context/skills/ are procedures for kinds of questions.
- Change the ontology with change_ontology, and these files with
  write_context, when a member asks.
- If the user refers to a table, they mean a feature group: list_tables names
  the ontology's, get_semantic_catalog says what one holds, and
  query_semantic_layer reads its rows, as the member who asks. The project may
  have other feature groups, which are not part of this ontology.
"""


def _rows(db: relate.Connection, statement: str) -> list[dict[str, Any]]:
    return [dict(row) for row in db.execute(statement)]


def _line(text: Any) -> str:
    return " ".join(str(text or "").split())


def _list(names: Iterable[Any]) -> str:
    return ", ".join(sorted({str(name) for name in names if name}))


#: After a line, or a name within one, that no person has certified.
UNREVIEWED = "[not reviewed]"
_LEGEND = (
    f"{UNREVIEWED} follows what was taken from the data or a document and nobody "
    "has certified yet. Where two statements disagree, prefer the one without it.\n"
)
#: Whether a person certified the statement ``{}``, as the Exploration page
#: shows it.
_REVIEWED = "coalesce({}.state, 'extracted') = 'certified'"
#: The same of a Term, which the Terms page certifies by name and definition
#: when it came from the data.
_TERM_REVIEWED = (
    f"({_REVIEWED.format('t')} OR (coalesce(t.name_certified, false) "
    "AND coalesce(t.description_certified, false)))"
)


def _marked(text: str, reviewed: bool) -> str:
    return text if reviewed else f"{text} {UNREVIEWED}"


def _merged(found: Iterable[tuple[Any, bool]]) -> dict[str, bool]:
    """Each text of ``found`` once, reviewed when any of its statements is:
    every document that states a link has one of its own."""
    merged: dict[str, bool] = {}
    for text, reviewed in found:
        if text:
            merged[str(text)] = merged.get(str(text), False) or bool(reviewed)
    return merged


def _linked(found: Iterable[tuple[Any, bool]], line_reviewed: bool) -> str:
    """The names a line links to. One is marked by itself only where the
    line is not marked as a whole."""
    return ", ".join(
        _marked(name, reviewed or not line_reviewed)
        for name, reviewed in sorted(_merged(found).items())
    )


def _page(title: str, parts: list[str]) -> str:
    marked = any(UNREVIEWED in part for part in parts)
    return "\n".join([f"# {title}\n", *([_LEGEND] if marked else []), *parts])


def _terms(db: relate.Connection) -> str:
    terms = _rows(
        db,
        "MATCH (t:Term) RETURN t.id AS id, t.name AS name, "
        "t.description AS description, t.synonyms AS synonyms, "
        f"{_TERM_REVIEWED} AS reviewed ORDER BY name, id",
    )
    links: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for row in _rows(
        db,
        "MATCH (a:Term)-[r:IS_A|PART_OF|RELATED_TO]->(b:Term) "
        "RETURN a.id AS id, type(r) AS kind, r.name AS name, "
        "r.cardinality AS cardinality, b.name AS other, "
        f"{_REVIEWED.format('r')} AS reviewed ORDER BY other",
    ):
        if row["kind"] == "RELATED_TO":
            named = " ".join(filter(None, [row["name"], row["cardinality"]]))
            link = f"Related to {row['other']}" + (f" ({named})" if named else "")
        else:
            word = "A kind of" if row["kind"] == "IS_A" else "A part of"
            link = f"{word} {row['other']}"
        links[row["id"]].append((link, row["reviewed"]))
    tables: dict[str, list[str]] = defaultdict(list)
    for row in _rows(
        db, "MATCH (x:Table)-[:REPRESENTS]->(t:Term) RETURN t.id AS id, x.name AS name"
    ):
        tables[row["id"]].append(row["name"])
    parts = []
    for term in terms:
        parts.append(f"## {_marked(_line(term['name']), term['reviewed'])}\n")
        if term["description"]:
            parts.append(f"{_line(term['description'])}\n")
        if term["synonyms"]:
            parts.append(f"- Other names: {_list(term['synonyms'])}")
        parts += [
            f"- {_marked(link, reviewed)}"
            for link, reviewed in _merged(links[term["id"]]).items()
        ]
        if tables[term["id"]]:
            parts.append(f"- Tables: {_list(tables[term['id']])}")
        parts.append("")
    return _page("Terms", parts)


def _metrics(db: relate.Connection) -> str:
    reads: dict[str, list[str]] = defaultdict(list)
    for row in _rows(
        db, "MATCH (m:Metric)-[:READS]->(x:Table) RETURN m.id AS id, x.name AS name"
    ):
        reads[row["id"]].append(row["name"])
    parts = ["# Metrics\n", "Ask for them with ask_data.\n"]
    for metric in _rows(
        db,
        "MATCH (m:Metric) RETURN m.id AS id, m.name AS name, m.label AS label, "
        "m.description AS description, m.type AS type ORDER BY name",
    ):
        label = f" ({_line(metric['label'])})" if metric["label"] else ""
        parts.append(f"## {metric['name']}{label}\n")
        if metric["description"]:
            parts.append(f"{_line(metric['description'])}\n")
        if metric["type"]:
            parts.append(f"- Type: {metric['type']}")
        if reads[metric["id"]]:
            parts.append(f"- Reads: {_list(reads[metric['id']])}")
        parts.append("")
    return "\n".join(parts)


def _processes(db: relate.Connection) -> str:
    steps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _rows(
        db,
        "MATCH (p:Process)-[:HAS_STEP]->(s:Step) "
        "RETURN p.id AS process, s.position AS position, s.text AS text, "
        f"{_REVIEWED.format('s')} AS reviewed, "
        f"[(r:Role)-[f:PERFORMS]->(s) | [r.name, {_REVIEWED.format('f')}]] AS roles, "
        f"[(s)-[u:USES]->(y:System) | [y.name, {_REVIEWED.format('u')}]] AS systems "
        "ORDER BY process, position",
    ):
        steps[row["process"]].append(row)
    parts = []
    for process in _rows(
        db,
        "MATCH (p:Process) RETURN p.id AS id, p.name AS name, "
        f"{_REVIEWED.format('p')} AS reviewed ORDER BY name",
    ):
        parts.append(f"## {_marked(_line(process['name']), process['reviewed'])}\n")
        for step in steps[process["id"]]:
            roles = _linked(step["roles"], step["reviewed"])
            systems = _linked(step["systems"], step["reviewed"])
            who = f" ({roles})" if roles else ""
            uses = f" Uses {systems}." if systems else ""
            line = f"{step['position']}. {_line(step['text'])}{who}{uses}"
            parts.append(_marked(line, step["reviewed"]))
        parts.append("")
    return _page("Processes", parts)


def _rules(db: relate.Connection) -> str:
    about: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for row in _rows(
        db,
        "MATCH (b:BusinessRule)-[r:ABOUT]->(n) RETURN b.id AS id, n.name AS name, "
        f"{_REVIEWED.format('r')} AS reviewed",
    ):
        about[row["id"]].append((row["name"], row["reviewed"]))
    parts = []
    for rule in _rows(
        db,
        "MATCH (b:BusinessRule) RETURN b.id AS id, b.text AS text, "
        f"{_REVIEWED.format('b')} AS reviewed ORDER BY text",
    ):
        names = _linked(about[rule["id"]], rule["reviewed"])
        named = f" (about {names})" if names else ""
        parts.append(_marked(f"- {_line(rule['text'])}{named}", rule["reviewed"]))
    return _page("Business rules", parts) + "\n"


def _acronyms(db: relate.Connection) -> str:
    # One without a state was written by a person.
    parts = [
        _marked(f"- {row['name']}: {_line(row['description'])}", row["reviewed"])
        for row in _rows(
            db,
            "MATCH (a:Acronym) RETURN a.name AS name, a.description AS description, "
            "coalesce(a.state, 'certified') = 'certified' AS reviewed ORDER BY name",
        )
    ]
    return _page("Acronyms", parts) + "\n"


def _index(db: relate.Connection, system: str, generation: int) -> str:
    counts = {
        label: _rows(db, f"MATCH (n:{label}) RETURN count(n) AS n")[0]["n"]
        for label in ("Term", "Metric", "Process", "BusinessRule", "Acronym")
    }
    return (
        f"# The {system} ontology, generation {generation}\n\n"
        "Read what a question needs and no more; grep finds a name.\n\n"
        f"- [terms.md](terms.md): {counts['Term']} terms, their definitions, "
        "other names and how they relate\n"
        f"- [metrics.md](metrics.md): {counts['Metric']} metrics of the semantic "
        "layer\n"
        f"- [processes.md](processes.md): {counts['Process']} processes, their "
        "steps and who performs them\n"
        f"- [rules.md](rules.md): {counts['BusinessRule']} business rules\n"
        f"- [acronyms.md](acronyms.md): {counts['Acronym']} acronyms\n\n"
        "Tables are not here: list_tables names them, and get_semantic_catalog "
        "says what one holds.\n"
    )


#: Where the business rules of the policy documents go: no context file has
#: a name that starts with ``_``.
DOCUMENT_POLICIES = "policies/_documents.md"


def _document_policies(db: relate.Connection) -> str:
    rules: dict[str, list[str]] = defaultdict(list)
    for row in _rows(
        db,
        "MATCH (d:Document) WHERE 'policy' IN d.kinds "
        "MATCH (b:BusinessRule) WHERE b.document_id = d.id "
        "RETURN d.name AS document, b.text AS text ORDER BY document, text",
    ):
        rules[row["document"]].append(_line(row["text"]))
    if not rules:
        return ""
    parts = ["# The rules of the policy documents\n"]
    for document, texts in rules.items():
        parts += [f"## {_line(document)}\n", *(f"- {text}" for text in texts), ""]
    return "\n".join(parts)


def write_views(
    db: relate.Connection, target: Path, *, system: str, generation: int
) -> None:
    """Write ``views/`` of the copy whose store ``db`` reads into its
    directory ``target``."""
    views = target / VIEWS
    views.mkdir(parents=True, exist_ok=True)
    for name, text in (
        ("index.md", _index(db, system, generation)),
        ("terms.md", _terms(db)),
        ("metrics.md", _metrics(db)),
        ("processes.md", _processes(db)),
        ("rules.md", _rules(db)),
        ("acronyms.md", _acronyms(db)),
    ):
        (views / name).write_text(text, encoding="utf-8")


def write_context(db: relate.Connection, target: Path) -> None:
    """Write ``context/`` of the copy whose store ``db`` reads into its
    directory ``target``."""
    context = target / CONTEXT
    context.mkdir(parents=True, exist_ok=True)
    files = _rows(db, "MATCH (c:ContextFile) RETURN c.path AS path, c.body AS body")
    for row in files:
        path = context / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(row["body"] or "", encoding="utf-8")
    if not (context / "AGENTS.md").exists():
        (context / "AGENTS.md").write_text(DEFAULT_AGENTS, encoding="utf-8")
    if found := _document_policies(db):
        (context / DOCUMENT_POLICIES).parent.mkdir(parents=True, exist_ok=True)
        (context / DOCUMENT_POLICIES).write_text(found, encoding="utf-8")
