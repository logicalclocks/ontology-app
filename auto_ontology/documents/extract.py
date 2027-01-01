# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Extraction by kind (HWORKS-3942 plan D5, D7, D11): what the strong model
reads in the passages of a document that are not a data dictionary's.

A document's passages are taken in order and packed into sections of up to
:data:`SECTION_CHARS` characters, a heading's passages kept together where
they fit, and the model is called once per section in structured output.
What it is asked for follows the document's kinds: a glossary gives terms
(definitions, synonyms, translations as synonyms with their language) and
acronyms, a guide or a policy processes (ordered steps, who performs each,
the systems it uses) and business rules, and either gives the relations between terms
(``IS_A``, ``PART_OF``, ``RELATED_TO`` with its name and cardinality).

Everything is written in the document's own language and words, which the
model is told when it is known; a translation the document gives is a
synonym with its language.

A term also carries the codes that stand for it in a list of codes and the
model's judgment, with its reason, of whether it is a generic word; a
relation, which of its ends are. What becomes a Term of all that is decided
in :mod:`.vocabulary`.

Every item names the passage it is stated in and quotes it. An item whose
quote is in no passage of its section, or holds a personal identifier, is
dropped and counted (:mod:`.quotes`); one quoted from another passage of the
section than the one it names cites the passage the quote is in. A role or
system a step names cites a line of the section that names it, else the
step's quote.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, Field

from auto_ontology.documents import quotes
from auto_ontology.documents.language import name as language_name
from auto_ontology.documents.items import (
    CARDINALITIES,
    GLOSSARY,
    RELATED_TO,
    AcronymItem,
    Citation,
    Extraction,
    ProcessItem,
    RelationItem,
    RuleItem,
    StepItem,
    Synonym,
    TermItem,
    defined,
    name_key,
    reads_as_guide,
)
from auto_ontology.documents.store import PassageRow
from auto_ontology.utils.llm_invoke import StrictLLMOutputModel

logger = logging.getLogger(__name__)

#: Most characters of passage text in one call. A heading's passages are
#: packed with the ones around them, so one call sees a process's steps and
#: the table of roles below them.
SECTION_CHARS = 6000
#: The version of the prompts, of what the model is sent and of what is kept
#: of an answer; a document extracted under another is extracted again. 2
#: sends the model no dictionary section of a table the system lacks; 3
#: makes Terms only of what :mod:`.vocabulary` allows, in the document's
#: language; 4 matches against no Term only the documents extracted again
#: state, keeps a generic word only as a Term it names, writes one addition
#: per term and makes no Term of a definition that repeats a name, a row
#: of a code list or a table that names columns; 5 keeps a relation only
#: between Terms that are defined, holds every match by meaning to the
#: words of the Term's name, reads a code row's markup as no definition
#: and records on a Term's citation the definition its document gives; 6
#: matches against no synonym only the documents extracted again gave a
#: Term, and an addition loses a definition its term no longer gives; 7
#: makes no Term of a name that holds an identifier, a label of the
#: document's own notation, a value listed in a sentence or a phrase that
#: describes a column, takes no identifier or abbreviation for a code and
#: no name with its abbreviation for a definition, keeps the whole sentence
#: that defines a term, and asks the model with temperature 0 and a seed; 8
#: takes no sentence that lists several terms for the definition of each; 9
#: writes nothing of a document a model call failed on, where 8 wrote the
#: sections that had an answer, and makes a term that matched no Term the
#: one a term of the run that matched lists among its names; 10 reads in
#: code a glossary's entry the model left out that such a term names; 11
#: reads no such entry whose lines below may hold a name on a line of its
#: own, and reads past a colon that labels nothing, a time's or a web
#: address's; 12 ends a definition at a label of up to eight words, where
#: 11 read on past one of five or more, and reads no entry whose lines
#: below hold a label in lowercase, which may be a sentence going on past a
#: colon; 13 reads no entry whose lines below hold, on a line that starts
#: with no lowercase letter, a colon that labels after any words, where 12
#: read on past the label of a name that starts with a digit or has more
#: than eight words; 14 reads no entry whose name stands alone with its
#: definition not started when the next line holds a colon that labels,
#: whatever its case, punctuation or words, where 13 read a lowercase or
#: punctuated label there as the definition.
EXTRACTION_VERSION = 14

T = TypeVar("T", bound=BaseModel)


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    failed: int = 0


class Model(Protocol):
    """A structured call to the strong model, counted in ``usage``: ``None``
    when the call failed, which ``usage.failed`` counts."""

    usage: Usage

    def ask(self, system: str, user: str, schema: type[T]) -> T | None: ...


class LangchainModel:
    """:class:`Model` over a langchain chat client, made on the first call,
    counting the tokens the provider reports.

    The client is made by ``client(repeatable=True)``, which asks with
    temperature 0 and a fixed seed so that a document read twice gives
    items as alike as the model allows, and by ``client()`` from the call
    on which the provider refuses those settings."""

    def __init__(self, client: Callable[..., object]) -> None:
        self._make = client
        self._client: object | None = None
        self._repeatable = True
        self.usage = Usage()

    def _invoke(self, messages: list[object], schema: type[T]) -> T:
        from auto_ontology.utils.llm_invoke import (
            refuses_sampling,
            safe_invoke_with_structured_output,
        )

        if self._client is None:
            self._client = self._make(repeatable=True)
        try:
            return safe_invoke_with_structured_output(
                self._client,  # type: ignore[arg-type]
                messages,  # type: ignore[arg-type]
                schema,
            )
        except Exception as refused:
            if not (self._repeatable and refuses_sampling(refused)):
                raise
        logger.warning("The model takes no temperature or seed: asking without them")
        self._repeatable = False
        self._client = self._make()
        return safe_invoke_with_structured_output(
            self._client,  # type: ignore[arg-type]
            messages,  # type: ignore[arg-type]
            schema,
        )

    def ask(self, system: str, user: str, schema: type[T]) -> T | None:
        from langchain_core.callbacks import get_usage_metadata_callback
        from langchain_core.messages import HumanMessage, SystemMessage

        self.usage.calls += 1
        answer: T | None = None
        with get_usage_metadata_callback() as counted:
            try:
                answer = self._invoke(
                    [SystemMessage(content=system), HumanMessage(content=user)],
                    schema,
                )
            except Exception:
                logger.exception("The model failed on a %s", schema.__name__)
            finally:
                for used in counted.usage_metadata.values():
                    self.usage.input_tokens += int(used.get("input_tokens", 0))
                    self.usage.output_tokens += int(used.get("output_tokens", 0))
        # The structured call returns None, raising nothing, when every one
        # of its attempts gave no answer.
        if answer is None:
            self.usage.failed += 1
        return answer


# region Sections


@dataclass(frozen=True)
class Section:
    passages: tuple[PassageRow, ...]

    @property
    def labelled(self) -> dict[str, PassageRow]:
        return {f"P{n}": passage for n, passage in enumerate(self.passages, 1)}

    @property
    def texts(self) -> dict[str, str]:
        return {passage.passage_id: passage.text for passage in self.passages}


def sections(
    passages: Sequence[PassageRow],
    skip: Iterable[str] = (),
    limit: int = SECTION_CHARS,
) -> list[Section]:
    """The sections of ``passages``, in reading order, less those in
    ``skip``: runs of passages under one heading packed together up to
    ``limit`` characters, a run longer than that cut between passages."""
    skipped = set(skip)
    runs: list[list[PassageRow]] = []
    for passage in passages:
        if passage.passage_id in skipped:
            continue
        if runs and runs[-1][-1].heading == passage.heading:
            runs[-1].append(passage)
        else:
            runs.append([passage])
    pieces: list[list[PassageRow]] = []
    for run in runs:
        piece: list[PassageRow] = []
        for passage in run:
            if piece and _size(piece) + len(passage.text) > limit:
                pieces.append(piece)
                piece = []
            piece.append(passage)
        pieces.append(piece)
    packed: list[list[PassageRow]] = []
    for piece in pieces:
        if packed and _size(packed[-1]) + _size(piece) <= limit:
            packed[-1] += piece
        else:
            packed.append(list(piece))
    return [Section(tuple(piece)) for piece in packed]


def _size(passages: Sequence[PassageRow]) -> int:
    return sum(len(passage.text) for passage in passages)


def reading_order(passages: Iterable[PassageRow]) -> list[PassageRow]:
    """Passages read back from the store in the order of the document: by
    page, then the block they start in, scanned ones after a page's text."""
    return sorted(
        passages,
        key=lambda p: (p.page, p.origin != "text", p.paragraph, p.cell_range),
    )


# endregion
# region What the model answers


class _Quoted(StrictLLMOutputModel):
    passage: str = Field(description="The label of the passage, such as P2.")
    quote: str = Field(
        description="The words of that passage that state it, copied exactly."
    )


class _Synonym(StrictLLMOutputModel):
    text: str
    language: str | None = Field(
        description=(
            "ISO 639-1 code of a translation into another language than the "
            "text's, such as sv; null in the text's own language."
        )
    )


class _Term(_Quoted):
    name: str
    definition: str
    synonyms: list[_Synonym]
    codes: list[str]
    reason: str
    generic: bool


class _Acronym(_Quoted):
    name: str
    expansion: str


class _Relation(_Quoted):
    kind: Literal["IS_A", "PART_OF", "RELATED_TO"]
    source: str
    target: str
    name: str | None
    cardinality: str | None
    generic_ends: list[str]


class _Step(_Quoted):
    position: int
    text: str
    role: str | None
    systems: list[str]


class _Process(_Quoted):
    name: str
    steps: list[_Step]


class _Rule(_Quoted):
    text: str
    about: list[str]


class GlossaryAnswer(StrictLLMOutputModel):
    terms: list[_Term]
    acronyms: list[_Acronym]
    relations: list[_Relation]


class GuideAnswer(StrictLLMOutputModel):
    processes: list[_Process]
    rules: list[_Rule]
    relations: list[_Relation]


class BothAnswer(StrictLLMOutputModel):
    terms: list[_Term]
    acronyms: list[_Acronym]
    processes: list[_Process]
    rules: list[_Rule]
    relations: list[_Relation]


# endregion
# region The prompt

_SYSTEM = """\
You read part of a document of an organisation and list what it states, for \
the organisation's ontology: its own vocabulary and how its terms \
relate{guide}.

The part is a list of passages, each starting with its label in brackets, \
such as [P1], and the heading it is under.

For every item:
- Take only what the text states. Add nothing from general knowledge and \
infer nothing it does not say. Leave a list empty when the text states none.
- `passage` is the label of the passage that states the item.
- `quote` is the words of that passage that state the item, copied exactly, \
character for character: a sentence, a list item or a table row as the \
passage writes it. Never shorten, reword or join it from two places.
- Write a name as the text writes it, in the singular of the text's \
language, with a capital first letter: "Sales order".
- Write every name, definition, synonym, step, role, system and rule in the \
language of the text and in its own words: never translate it, and never \
paraphrase it in another language, whatever the language of these \
instructions.

A term is a word or phrase of the organisation's own vocabulary, or of the \
jargon of a specialist field, that a reader from outside would have to look \
up: a name the organisation coined or gave a thing of its own, or a \
specialist's word such as a tariff code or a bill of lading. None of these is \
a term:
- a code: a value of a coded column or of a list of codes, such as a status \
letter or a type code, and any name of one or two characters;
- an identifier: the name of a table or a column, in any letter case, such \
as sales_orders, ORDERS or order_id;
- an abbreviation by itself: what it stands for is the term.
Nor is any of these a term, and none of them is listed:
- a label of the text's own notation: a mark, status or category that the \
text uses to annotate its own tables, rows or columns, such as checked, \
assumed or derived, also where the text says what the label means;
- a value listed inside a sentence: when the text says that a thing can be \
A, B or C, these are its values, not terms;
- a phrase that describes a column or a quantity: what a column or a table \
holds, its unit or how it is counted, such as amounts in cents. A sentence \
about a column, such as "`delivery_day` is the promised day of delivery", \
describes the column and defines no term, also where words of it are in bold.
A generic word is one a reader who works in business or software, but has \
never seen this organisation, knows without this document: the everyday \
words of business, sales, finance, stock, logistics and software, such as \
project, key, user, date, table, account, supplier, payment, discount, \
warehouse or due date; everyday names of statuses, kinds and places, such \
as open, closed, approved or north; and a compound of everyday words, such \
as supplier rating, delivery address or sales report. Judge the word, not \
the text's definition of it: a generic word stays generic when the text \
defines it for the organisation, and a word of sales, finance or stock is \
not a specialist's word for being one.
{kinds}
relations: each statement of how two terms relate.
- IS_A: "an X is a kind of Y": source X, target Y.
- PART_OF: "an X is part of Y": source X, target Y.
- RELATED_TO: another relationship named by a verb, "a customer places \
sales orders": source Customer, target Sales order, name the verb as \
written ("places"), cardinality one of {cardinalities} when the text says \
how many on each side, else null. For the other two kinds, name and \
cardinality are null.
- source and target are terms, never a code, an identifier or an \
abbreviation by itself; generic_ends lists those of the two that are generic \
words by the same test as a term's, as you wrote them, and is empty when \
neither is.
"""

_GLOSSARY = """
terms: each term the text defines, in a glossary, a list of definitions or a \
table of codes and their meanings, generic words among them.
- name: the term. For a code, what the code stands for; for an abbreviation \
the text expands, what it stands for.
- definition: its definition, in the text's words. Where a sentence of \
running text defines the term, as "A pick wave is a batch of orders picked \
together." does, the definition is that whole sentence, not only the words \
after the name.
- synonyms: each other name the text gives the same thing, an abbreviation \
of it among them. A translation the text gives into another language is a \
synonym with language, that language's ISO 639-1 code (sv for Swedish, en \
for English); language is null for a synonym in the text's own language.
- codes: each value of a list of codes that stands for the term, such as a \
status letter; empty when none does. An abbreviation is a synonym, never a \
code.
- reason: in a few words, whether that reader would know the word without \
the text, and why.
- generic: true when the term is a generic word; false only for the \
organisation's own name for a thing of its own or a specialist's word that \
reader would have to look up.
acronyms: each abbreviation the text expands: name the abbreviation, \
expansion what it stands for.
"""

_GUIDE = """
processes: each procedure the text describes as steps in an order.
- name: its name, as the heading above it or the text names it.
- quote: the sentence that introduces it, or its first step.
- steps, in order: position from 1; text the step as written; role the job \
title of who performs the step when the text names one for it, in the step \
or in a list or table of roles, else null; systems the named systems or \
software the step uses when the text names them for it.
rules: each business rule: a statement of what is always or never done, \
counted, allowed or required, including how data is counted, filtered or \
joined. text as written; about the business terms, tables or columns it is \
about, as written. A step of a process is not also a rule. Code, such as \
SQL, is never quoted as a rule: a rule is a sentence. A rule the text \
repeats in another language is listed once.
"""


def prompt(kinds: Sequence[str]) -> tuple[str, type[StrictLLMOutputModel]]:
    """The system prompt and the answer's schema for a document of
    ``kinds``."""
    glossary, guide = GLOSSARY in kinds, reads_as_guide(kinds)
    parts = (_GLOSSARY if glossary else "") + (_GUIDE if guide else "")
    schema: type[StrictLLMOutputModel] = (
        BothAnswer if glossary and guide else GuideAnswer if guide else GlossaryAnswer
    )
    system = _SYSTEM.format(
        guide=", its processes and its rules" if guide else "",
        kinds=parts,
        cardinalities=", ".join(f'"{c}"' for c in CARDINALITIES),
    )
    return system, schema


def user_message(document: str, section: Section, language: str | None = None) -> str:
    """The section's passages, under the document's name and, when it is
    known, its language."""
    lines = [f"Document: {document}"]
    if language:
        lines.append(f"Language: {language_name(language)} ({language})")
    lines.append("")
    for label, passage in section.labelled.items():
        heading = f" ({passage.heading})" if passage.heading else ""
        lines += [f"[{label}]{heading}", passage.text, ""]
    return "\n".join(lines).rstrip()


# endregion
# region Reading an answer


@dataclass
class SectionResult:
    items: Extraction = field(default_factory=Extraction)
    dropped: Counter[str] = field(default_factory=Counter)
    #: Items whose quote was found in another passage than the one named.
    relocated: int = 0


class _Checker:
    """Turns a quoted item into its citation, or counts why it cannot."""

    def __init__(
        self, section: Section, result: SectionResult, role_words: Sequence[str]
    ) -> None:
        self._labelled = section.labelled
        self._texts = section.texts
        self._result = result
        self._role_words = role_words

    def cite(self, item: _Quoted, what: str) -> Citation | None:
        named = self._labelled.get(item.passage.strip().strip("[]"))
        passage_id = named.passage_id if named is not None else ""
        quote = _MARKER.sub("", quotes.normalised(item.quote))
        why = quotes.problem(quote, passage_id, self._texts, self._role_words)
        if why in (quotes.NO_PASSAGE, quotes.NOT_IN_PASSAGE):
            found = quotes.locate(quote, self._texts)
            if found is not None:
                self._result.relocated += 1
                passage_id = found
                why = quotes.problem(quote, passage_id, self._texts, self._role_words)
        if why is not None:
            self._result.dropped[f"{what}: {why}"] += 1
            return None
        return Citation(passage_id, quote)

    def codes(self, codes: Sequence[str], passage_id: str) -> tuple[str, ...]:
        """The ``codes`` that stand as a word of their own in the passage
        ``passage_id``; the others are dropped and counted."""
        text = self._texts.get(passage_id, "")
        kept: list[str] = []
        for code in dict.fromkeys(_clean(code) for code in codes if _clean(code)):
            if re.search(rf"(?<!\w){re.escape(code)}(?!\w)", text):
                kept.append(code)
            else:
                self._result.dropped["code: not in its passage"] += 1
        return tuple(kept)

    def naming(self, name: str, fallback: Citation) -> Citation:
        """A line of the section that names ``name``, else ``fallback``."""
        wanted = name.casefold()
        for passage_id, text in self._texts.items():
            for line in text.split("\n"):
                if wanted in line.casefold() and not quotes.problem(
                    line, passage_id, self._texts, self._role_words
                ):
                    return Citation(passage_id, quotes.normalised(line))
        return fallback


#: A list item's marker, which a quote of the item leaves out.
_MARKER = re.compile(r"^(?:[-*+•]|\d{1,3}[.)])\s+")


def _clean(text: str | None) -> str:
    return _MARKER.sub("", quotes.normalised(text or ""))


_EMPHASIS = re.compile(r"\*+")
_CLAUSE_START = re.compile(r"[.!?;]\s+|\n")
_WORD = re.compile(r"\w+")


def _same_word(one: str, other: str) -> bool:
    """Whether two folded words are one word in two forms, ``lane`` and
    ``lanes``, ``pall`` and ``pallar``."""
    if one == other:
        return True
    short, long = sorted((one, other), key=len)
    return len(short) > 3 and long.startswith(short) and len(long) - len(short) <= 3


def _leads_with(lead: str, name: str) -> bool:
    """Whether ``lead``, the words of a sentence before a definition, is
    the term's name with at most two words before it, an article, and three
    after it, a verb or an abbreviation in brackets."""
    said = _WORD.findall(lead.casefold())
    named = _WORD.findall(name.casefold())
    for before in range(min(3, len(said) - len(named) + 1)):
        rest = said[before:]
        if all(_same_word(a, b) for a, b in zip(rest, named)):
            return len(rest) - len(named) <= 3
    return False


def whole(name: str, definition: str, quote: str) -> str:
    """``definition`` as the whole sentence of ``quote`` that gives it, when
    it is only the words of that sentence after the term's name: of the
    quote ``A pick wave is a batch of orders.``, both ``is a batch of
    orders.`` and ``A batch of orders.`` become the sentence. Emphasis marks
    are dropped, and so is the entry's label where the definition repeats
    it: ``Backorder`` of ``Backorder: An order line that waits.`` and, the
    label on a line of its own in the document, of ``Backorder An order
    line that waits.`` A definition that begins a sentence of the quote,
    follows a label and a colon or is a table's cell is whole already, and
    so is one whose sentence does not lead with the name."""
    plain = _EMPHASIS.sub("", quote)
    given = _EMPHASIS.sub("", definition).strip()
    label, colon, rest = given.partition(":")
    if colon and rest.strip() and name_key(label) == name_key(name):
        given = rest.strip()
    elif given[: len(name)].casefold() == name.casefold():
        rest = given[len(name) :]
        if rest[:1].isspace() and (
            rest.lstrip()[:1].isupper() or rest.lstrip()[:1].isdigit()
        ):
            given = rest.lstrip()
    body = given.rstrip(".;, ")
    found = re.search(re.escape(body), plain, re.IGNORECASE) if body else None
    if found is None or not plain[found.start()].islower():
        return given
    lead = _CLAUSE_START.split(plain[: found.start()])[-1]
    said = lead.strip()
    if not said or "|" in said or said[-1] in ":=-" or not _leads_with(said, name):
        return given
    sentence = plain[found.start() - len(lead) : found.end()].lstrip()
    return sentence + ("." if given != body else "")


def read_answer(
    answer: StrictLLMOutputModel,
    section: Section,
    kinds: Sequence[str],
    role_words: Sequence[str] = (),
) -> SectionResult:
    """The items of ``answer`` whose quotes stand, of the lists ``kinds``
    asks for."""
    result = SectionResult()
    check = _Checker(section, result, role_words)
    items = result.items
    if GLOSSARY in kinds:
        for term in getattr(answer, "terms", []):
            if not _clean(term.name) or not _clean(term.definition):
                result.dropped["term: no name or definition"] += 1
                continue
            citation = check.cite(term, "term")
            if citation is None:
                continue
            synonyms = tuple(
                Synonym(_clean(s.text), _clean(s.language).lower() or None)
                for s in term.synonyms
                if _clean(s.text) and name_key(s.text) != name_key(term.name)
            )
            items.terms.append(
                TermItem(
                    _clean(term.name),
                    whole(_clean(term.name), _clean(term.definition), citation.quote),
                    synonyms,
                    citation,
                    codes=check.codes(term.codes, citation.passage_id),
                    generic=term.generic,
                    reason=_clean(term.reason),
                )
            )
        for acronym in getattr(answer, "acronyms", []):
            if not _clean(acronym.name) or not _clean(acronym.expansion):
                result.dropped["acronym: no name or expansion"] += 1
                continue
            citation = check.cite(acronym, "acronym")
            if citation is not None:
                items.acronyms.append(
                    AcronymItem(
                        _clean(acronym.name), _clean(acronym.expansion), citation
                    )
                )
    if reads_as_guide(kinds):
        for process in getattr(answer, "processes", []):
            _process(process, check, result)
        for rule in getattr(answer, "rules", []):
            if not _clean(rule.text):
                result.dropped["rule: no text"] += 1
                continue
            citation = check.cite(rule, "rule")
            if citation is not None:
                items.rules.append(
                    RuleItem(
                        _clean(rule.text),
                        citation,
                        tuple(_clean(a) for a in rule.about if _clean(a)),
                    )
                )
    for relation in getattr(answer, "relations", []):
        _relation(relation, check, result)
    return result


def _process(process: _Process, check: _Checker, result: SectionResult) -> None:
    name = _clean(process.name)
    steps: list[StepItem] = []
    for step in sorted(process.steps, key=lambda step: step.position):
        citation = check.cite(step, "step")
        if citation is None or not _clean(step.text):
            continue
        role = _clean(step.role) or None
        systems = tuple(dict.fromkeys(_clean(s) for s in step.systems if _clean(s)))
        steps.append(
            StepItem(
                len(steps) + 1,
                _clean(step.text),
                citation,
                role,
                systems,
                check.naming(role, citation) if role else None,
                tuple(check.naming(system, citation) for system in systems),
            )
        )
    if not name or not steps:
        result.dropped["process: no name or no step"] += 1
        return
    citation = check.cite(process, "process") or steps[0].citation
    result.items.processes.append(ProcessItem(name, tuple(steps), citation))


def _relation(relation: _Relation, check: _Checker, result: SectionResult) -> None:
    source, target = _clean(relation.source), _clean(relation.target)
    if not source or not target or name_key(source) == name_key(target):
        result.dropped["relation: missing or equal ends"] += 1
        return
    named = _clean(relation.name) or None
    if relation.kind == RELATED_TO and named is None:
        result.dropped["relation: RELATED_TO without a name"] += 1
        return
    cardinality = _clean(relation.cardinality).lower() or None
    if cardinality not in (None, *CARDINALITIES):
        cardinality = None
    citation = check.cite(relation, "relation")
    if citation is None:
        return
    is_named = relation.kind == RELATED_TO
    generic = {name_key(end) for end in relation.generic_ends}
    result.items.relations.append(
        RelationItem(
            relation.kind,
            source,
            target,
            citation,
            named if is_named else None,
            cardinality if is_named else None,
            tuple(end for end in (source, target) if name_key(end) in generic),
        )
    )


def merged(results: Iterable[Extraction]) -> Extraction:
    """One document's sections' items, each once: a term, acronym,
    process, rule or relation stated again in a later section is left out,
    a term's synonyms and codes from both kept and its definition the first
    that is one (:func:`~.items.defined`), and a rule that quotes what a
    step quotes is the step's, not a rule."""
    out = Extraction()
    terms: dict[str, int] = {}
    seen: set[tuple[str, ...]] = set()
    for part in results:
        for term in part.terms:
            found = terms.get(name_key(term.name))
            if found is None:
                terms[name_key(term.name)] = len(out.terms)
                out.terms.append(term)
                continue
            first = out.terms[found]
            if not defined(first) and defined(term):
                first = replace(
                    first, definition=term.definition, citation=term.citation
                )
            extra = tuple(s for s in term.synonyms if s not in first.synonyms)
            out.terms[found] = replace(
                first,
                synonyms=first.synonyms + extra,
                codes=tuple(dict.fromkeys(first.codes + term.codes)),
            )
        for acronym in part.acronyms:
            if _first(seen, ("acronym", acronym.name)):
                out.acronyms.append(acronym)
        for process in part.processes:
            if _first(seen, ("process", name_key(process.name))):
                out.processes.append(process)
        for rule in part.rules:
            if _first(seen, ("rule", quotes.normalised(rule.text).casefold())):
                out.rules.append(rule)
        for relation in part.relations:
            ends = (relation.kind, name_key(relation.source), name_key(relation.target))
            if _first(seen, ("relation", *ends, relation.name or "")):
                out.relations.append(relation)
        out.descriptions += part.descriptions
    steps = {step.citation.quote for process in out.processes for step in process.steps}
    out.rules = [rule for rule in out.rules if rule.citation.quote not in steps]
    return out


def _first(seen: set[tuple[str, ...]], identity: tuple[str, ...]) -> bool:
    if identity in seen:
        return False
    seen.add(identity)
    return True


# endregion
# region A document


@dataclass
class DocumentResult:
    items: Extraction
    dropped: Counter[str]
    relocated: int
    calls: int


def extract(
    model: Model,
    document: str,
    kinds: Sequence[str],
    parts: Sequence[Section],
    role_words: Sequence[str] = (),
    language: str | None = None,
) -> DocumentResult:
    """The items the model finds in the sections ``parts`` of the document
    named ``document``, in ``language`` when known, one call each. A call
    that fails gives nothing and is counted."""
    system, schema = prompt(kinds)
    found: list[Extraction] = []
    dropped: Counter[str] = Counter()
    relocated = calls = 0
    for section in parts:
        calls += 1
        answer = model.ask(system, user_message(document, section, language), schema)
        if answer is None:
            dropped["section: the model gave no answer"] += 1
            continue
        result = read_answer(answer, section, kinds, role_words)
        found.append(result.items)
        dropped += result.dropped
        relocated += result.relocated
    items = merged(found)
    return DocumentResult(items, dropped, relocated, calls)


# endregion
# region An entry the model left out

#: Most lines of a definition below its name, or that continue one after it.
ENTRY_LINES = 4
#: Most words of a name a glossary sets apart on a line of its own.
NAME_WORDS = 4
#: Most words of a name a glossary sets apart before a colon, a label.
LABEL_WORDS = 8
_SENTENCE_END = re.compile(r"[.!?]$")


def _name(words: int) -> str:
    """Up to ``words`` words, the first starting with a letter, with no
    colon and no punctuation that ends or splits a sentence."""
    return rf"[^\W\d_][^\s:.!?,;]*(?: [^\s:.!?,;]+){{0,{words - 1}}}"


_LABEL = re.compile(rf"{_name(LABEL_WORDS)}:(?:\s|$)")
_BARE_NAME = re.compile(_name(NAME_WORDS))
#: A colon before a space or the line's end, ahead of the line's first
#: sentence end, after any words. The colon of a time, a web address or a
#: ratio has no space after it.
_ANY_LABEL = re.compile(r"(?:[^.!?:]|[.!?:](?=\S))*:(?:\s|$)")


def _starts_entry(line: str) -> bool:
    """Whether ``line`` starts an entry of its own: a list item, a name in
    emphasis, or a label, a name and a colon at the end of the line or
    before a space, starting with a capital or a letter that has no case.
    The colon of a time, a web address or a ratio labels nothing."""
    text = quotes.normalised(line)
    return bool(
        _MARKER.match(text)
        or text.startswith("*")
        or (_LABEL.match(text) and not text[0].islower())
    )


def _may_be_name(line: str) -> bool:
    """Whether ``line`` may hold a name of another entry: as short as a
    name and ending no sentence, which may also be the first words of a
    wrapped definition; a label in lowercase, which may also be a sentence
    going on past a colon; or, starting with no lowercase letter, words of
    any number before a colon that labels (:data:`_ANY_LABEL`), which may
    be a label :func:`_starts_entry` does not read as one, of a name that
    starts with a digit or has more words than a label has."""
    text = quotes.normalised(line)
    if _BARE_NAME.fullmatch(text):
        return True
    if text[:1].islower():
        return bool(_LABEL.match(text))
    return bool(_ANY_LABEL.match(text))


def _below(lines: Sequence[str]) -> list[str] | None:
    """The rest of a definition in ``lines``: those up to the first that
    ends a sentence. Empty when an empty line or one that starts an entry
    (:func:`_starts_entry`) comes first, or none ends a sentence; ``None``
    when one may hold another entry's name (:func:`_may_be_name`), whose
    definition the lines after it or the rest of it may be."""
    below: list[str] = []
    for line in lines:
        if not line or _starts_entry(line):
            return []
        if _may_be_name(line):
            return None
        below.append(line)
        if _SENTENCE_END.search(line):
            return below
    return []


def entries(
    passages: Iterable[PassageRow],
    wanted: Collection[str],
    role_words: Sequence[str] = (),
) -> list[TermItem]:
    """The entries of a glossary's ``passages`` named by one of ``wanted``
    (name keys), the first of each name, read in code: a line that is the
    name, after a list item's marker, in emphasis or not, and its
    definition, after a colon, on the lines below it up to the end of a
    sentence, or both (:func:`_below`). A name with no definition of its
    own before the next entry is none, and so is one whose lines below
    reach, before a sentence ends, a line that may hold another entry's
    name (:func:`_may_be_name`).
    Each cites its lines, the name's among them; one whose quote cannot
    stand (:func:`.quotes.problem`) is none."""
    found: dict[str, TermItem] = {}
    for passage in passages:
        texts = {passage.passage_id: passage.text}
        lines = [line.strip() for line in passage.text.split("\n")]
        for index, line in enumerate(lines):
            head, _, rest = _EMPHASIS.sub("", _clean(line)).partition(":")
            key = name_key(head)
            # A line that ends a sentence is the end of another's
            # definition, wrapped: "... for one\norder."
            if key not in wanted or key in found or _SENTENCE_END.search(head):
                continue
            inline = rest.strip()
            # A name whose definition has not started, above a line with a
            # colon that labels, may be one entry's name above another's
            # label in any case or punctuation: whose the lines are cannot be
            # told.
            if (
                not inline
                and index + 1 < len(lines)
                and _ANY_LABEL.match(quotes.normalised(lines[index + 1]))
            ):
                continue
            below: list[str] | None = []
            if not _SENTENCE_END.search(inline):
                below = _below(lines[index + 1 : index + 1 + ENTRY_LINES])
            if below is None or (not inline and not below):
                continue
            quote = _MARKER.sub("", quotes.normalised("\n".join([line, *below])))
            if quotes.problem(quote, passage.passage_id, texts, role_words):
                continue
            definition = " ".join(part for part in (inline, *below) if part)
            found[key] = TermItem(
                _clean(head),
                _EMPHASIS.sub("", quotes.normalised(definition)),
                (),
                Citation(passage.passage_id, quote),
            )
    return list(found.values())


# endregion
# region Header roles


class _HeaderRoles(StrictLLMOutputModel):
    name: int | None = Field(
        description="0-based index of the column holding column names, or null."
    )
    description: int | None = Field(
        description="0-based index of the column describing each column, or null."
    )
    table: int | None = Field(
        description="0-based index of a column holding table names, or null."
    )


_ROLES_SYSTEM = """\
A table of a document may be a data dictionary: each row describes one column \
of a database table. Given its header and a few rows, say which column, by its \
0-based index, holds the column names, which holds their descriptions, and \
which holds table names if one does. Answer null for any the table does not \
have."""


def ask_roles(
    model: Model,
) -> Callable[[tuple[str, ...], tuple[tuple[str, ...], ...]], object]:
    """The dictionary reader's question about a header it cannot read, put
    to ``model``."""
    from auto_ontology.documents.dictionary import HeaderRoles

    def ask(
        header: tuple[str, ...], rows: tuple[tuple[str, ...], ...]
    ) -> HeaderRoles | None:
        lines = [" | ".join(header), *(" | ".join(row) for row in rows)]
        answer = model.ask(_ROLES_SYSTEM, "\n".join(lines), _HeaderRoles)
        if answer is None:
            return None
        width = len(header)

        def index(value: int | None) -> int | None:
            return value if value is not None and 0 <= value < width else None

        return HeaderRoles(
            index(answer.name), index(answer.description), index(answer.table)
        )

    return ask


# endregion
