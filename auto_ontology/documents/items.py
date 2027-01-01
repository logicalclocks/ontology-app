# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What the documents job takes out of a document for the graph, and the
system it matches it against (HWORKS-3942 plan D5, D6).

Every item carries its :class:`Citation`: the passage it is stated in and
the words of that passage that state it. Ids are keys of what an item is, so
the same statement read again gets the same id, which is how a person's
decision on it (plan D6) outlives a new version of its document.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from auto_ontology.documents.model import key
from auto_ontology.pii_detection.text import fold

GLOSSARY = "glossary"
GUIDE = "guide"
#: Read as a guide is; its business rules bind every answer of the chat
#: agent, which reads them in each project copy's policies (HWORKS-3744).
POLICY = "policy"
#: The kinds something is extracted from; ``other`` is only searched.
EXTRACTED_KINDS = frozenset({GLOSSARY, GUIDE, POLICY})


def reads_as_guide(kinds: Iterable[str]) -> bool:
    """Whether a document of ``kinds`` gives processes and business rules."""
    return bool({GUIDE, POLICY} & set(kinds))


#: How a document's term was found to be a Term of the system, in the order
#: a Term's description prefers its additions (:mod:`.matching`).
BY_NAME = "name"
BY_SYNONYM = "synonym"
BY_MEANING = "meaning"
MATCHED_BY = (BY_NAME, BY_SYNONYM, BY_MEANING)

#: The review states of an extracted node or relationship (plan D6).
EXTRACTED = "extracted"
CERTIFIED = "certified"
REJECTED = "rejected"
STATES = (EXTRACTED, CERTIFIED, REJECTED)

#: How two Terms relate: a kind of, a part of, a relationship with a name.
IS_A = "IS_A"
PART_OF = "PART_OF"
RELATED_TO = "RELATED_TO"
TERM_RELATIONS = (IS_A, PART_OF, RELATED_TO)

CARDINALITIES = ("one to one", "one to many", "many to one", "many to many")

_SPACES = re.compile(r"\s+")
_EDGES = re.compile(r"^[\W_]+|[\W_]+$")


def name_key(name: str) -> str:
    """What two names of one thing share: folded, single-spaced, without
    punctuation at either end, and the last word without a plural ``s``
    (``Sales orders`` and ``sales order``)."""
    words = _SPACES.sub(" ", _EDGES.sub("", fold(name))).split(" ")
    last = words[-1]
    if len(last) > 3 and last.endswith("s") and not last.endswith("ss"):
        words[-1] = last[:-1]
    return " ".join(words)


@dataclass(frozen=True)
class Citation:
    passage_id: str
    quote: str


@dataclass(frozen=True)
class Synonym:
    """Another name of a Term; a translation has its ``language``."""

    text: str
    language: str | None = None


@dataclass(frozen=True)
class TermItem:
    """A term a document defines. ``match`` is the id of the system's Term
    it is (:mod:`auto_ontology.documents.matching`), ``None`` for a Term of
    its own with source ``document``, and ``matched_by`` how it was found:
    ``name``, ``synonym`` or ``meaning``. ``codes`` are the values that
    stand for it in a list of codes (``D`` for Delivered); ``generic`` is
    the model's judgment that any reader knows the word without the
    document, and ``reason`` its why
    (:mod:`auto_ontology.documents.vocabulary`)."""

    name: str
    definition: str
    synonyms: tuple[Synonym, ...]
    citation: Citation
    match: str | None = None
    codes: tuple[str, ...] = ()
    generic: bool = False
    reason: str = ""
    matched_by: str | None = None


_PARTS = re.compile(r"[,;/]")
#: Backticks and the "=" of a code row, ``CO = Courier``.
_CODE_MARKUP = re.compile(r"[`=]")
#: An abbreviation in brackets after a name: ``Net sales value (NSV)``.
_BRACKETED = re.compile(r"\(\s*[A-Z0-9&/-]{2,8}s?\s*\)")


def defined(term: TermItem) -> bool:
    """Whether ``term``'s definition says more than its own name, one of
    its synonyms or a translation of it, alone or listed, with or without
    one of its codes (`` `CO` = Courier ``) or its abbreviation in brackets
    (``Net sales value (NSV)``): one that does not is no definition
    (HWORKS-3744)."""
    names = {
        name_key(part)
        for text in (term.name, *(s.text for s in term.synonyms))
        for part in (text, *_PARTS.split(text))
    }
    text = _BRACKETED.sub(" ", _CODE_MARKUP.sub(" ", term.definition))
    for code in term.codes:
        text = re.sub(rf"(?<!\w){re.escape(code)}(?!\w)", " ", text)
    parts = [part for part in _PARTS.split(text) if part.strip()]
    return bool(parts) and not all(name_key(part) in names for part in parts)


@dataclass(frozen=True)
class AcronymItem:
    name: str
    expansion: str
    citation: Citation


@dataclass(frozen=True)
class RelationItem:
    """``source`` is a kind of (``IS_A``), part of (``PART_OF``) or
    ``name`` (``RELATED_TO``) ``target``, both Term names; ``generic_ends``
    are those of the two the model judged generic words."""

    kind: str
    source: str
    target: str
    citation: Citation
    name: str | None = None
    cardinality: str | None = None
    generic_ends: tuple[str, ...] = ()


@dataclass(frozen=True)
class StepItem:
    """A step of a process; the role and each system cite a line that names
    them where the document has one."""

    position: int
    text: str
    citation: Citation
    role: str | None = None
    systems: tuple[str, ...] = ()
    role_citation: Citation | None = None
    system_citations: tuple[Citation, ...] = ()


@dataclass(frozen=True)
class ProcessItem:
    name: str
    steps: tuple[StepItem, ...]
    citation: Citation


@dataclass(frozen=True)
class RuleItem:
    """A business rule; ``about`` names the Terms, tables and columns it is
    about as the document writes them."""

    text: str
    citation: Citation
    about: tuple[str, ...] = ()


@dataclass(frozen=True)
class DescriptionItem:
    """A data dictionary's description of a table or one of its columns
    (``column`` ``None`` for the table)."""

    table_id: str
    column_id: str | None
    table: str
    column: str | None
    text: str
    citation: Citation


@dataclass
class Extraction:
    """Everything taken out of one document."""

    terms: list[TermItem] = field(default_factory=list)
    acronyms: list[AcronymItem] = field(default_factory=list)
    relations: list[RelationItem] = field(default_factory=list)
    processes: list[ProcessItem] = field(default_factory=list)
    rules: list[RuleItem] = field(default_factory=list)
    descriptions: list[DescriptionItem] = field(default_factory=list)

    def extend(self, other: Extraction) -> None:
        self.terms += other.terms
        self.acronyms += other.acronyms
        self.relations += other.relations
        self.processes += other.processes
        self.rules += other.rules
        self.descriptions += other.descriptions


# region The system


@dataclass(frozen=True)
class CatalogColumn:
    id: str
    name: str
    #: The column's name in the source, when it differs from the feature's.
    source_column: str | None = None


@dataclass(frozen=True)
class CatalogTable:
    """A table of the system. ``aliases`` are the other names a document
    may call it by: its source table's name, which the feature group was
    named after."""

    id: str
    name: str
    columns: tuple[CatalogColumn, ...] = ()
    aliases: tuple[str, ...] = ()

    def column(self, name: str) -> CatalogColumn | None:
        """The column named ``name``, ignoring case, by its feature's name
        or its source column's."""
        wanted = name.casefold()
        for column in self.columns:
            if wanted in {
                column.name.casefold(),
                (column.source_column or "").casefold(),
            }:
                return column
        return None


@dataclass(frozen=True)
class SystemTerm:
    id: str
    name: str
    description: str | None = None
    synonyms: tuple[str, ...] = ()
    description_certified: bool = False
    source: str = "semantic"


@dataclass(frozen=True)
class DataSource:
    """A data source of the system: a catalog schema and its name."""

    schema_id: str
    name: str


@dataclass(frozen=True)
class Snapshot:
    """The part of the graph extraction reads: the tables and columns, the
    Terms of the semantic layer, the data sources, and ``stated``, the
    Terms documents made that nobody rejected and that a document not
    extracted again in the run defines or a person decided or edited.
    ``pending_stated`` are the other Terms documents made that nobody
    rejected, each with the ids of the documents to extract that define
    them: stated still unless the run writes each of those."""

    tables: tuple[CatalogTable, ...] = ()
    terms: tuple[SystemTerm, ...] = ()
    sources: tuple[DataSource, ...] = ()
    stated: tuple[SystemTerm, ...] = ()
    pending_stated: tuple[tuple[SystemTerm, tuple[str, ...]], ...] = ()

    def table_named(self, name: str) -> CatalogTable | None:
        """The table whose name or alias is ``name``, ignoring case; a
        name two tables share names neither."""
        wanted = name.casefold()
        found = {
            table.id: table
            for table in self.tables
            if wanted in {table.name.casefold(), *(a.casefold() for a in table.aliases)}
        }
        return next(iter(found.values())) if len(found) == 1 else None


# endregion
# region Ids


def term_id(name: str) -> str:
    """The id of the Term with source ``document`` named ``name``."""
    return key("term", "document", name_key(name))


def role_id(name: str) -> str:
    return key("role", name_key(name))


def system_id(name: str) -> str:
    return key("system", name_key(name))


def acronym_id(name: str) -> str:
    return key("acronym", name.strip())


def process_id(document_id: str, name: str) -> str:
    return key("process", document_id, name_key(name))


def step_id(process: str, position: int) -> str:
    return key("step", process, str(position))


def rule_id(document_id: str, text: str) -> str:
    return key("rule", document_id, _SPACES.sub(" ", fold(text)))


def relation_id(kind: str, source: str, target: str, document_id: str) -> str:
    """The id of a relationship the documents job writes, from the ids of
    its two ends."""
    return key(kind, source, target, document_id)


def addition_id(node_id: str, document_id: str, name: str = "") -> str:
    """The id of what a document adds to a node it did not make: a table's
    or a column's description, or what one term ``name`` of the document
    adds to a Term, its definition, synonyms and codes, so that each term of
    a document matched to one Term keeps its own."""
    if not name:
        return key("addition", node_id, document_id)
    return key("addition", node_id, document_id, name_key(name))


# endregion
