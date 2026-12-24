# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What the system's documents offer a question before it is planned
(HWORKS-3942 plan D8, section 7 item 10).

For a system whose ``ontology.yaml`` names documents (:func:`configured`
gives ``None`` otherwise, and chat then runs and costs as without them), a
question is offered, as the member who runs the app:

* the :data:`NEIGHBORS` passages nearest it (``find_neighbors`` on the
  passages feature group, the question embedded once as a query);
* what documents state in those passages: Terms, processes and business
  rules, those of the nearest passage first, and of the Terms the ontology's
  retrieval found by meaning and by name;
* the ``IS_A`` statements one step up and down from a Term matched;
* by exact match, the tables, columns, Terms (by name or synonym) and
  acronyms the question names, with what documents state of them, which a
  search by meaning misses for an identifier.

Every offered statement cites an offered passage: the passages a statement
cites that are not among the nearest are read by id, at most up to
:data:`MAX_PASSAGES` in all, and a statement none of whose passages is
offered is left out. A statement a person rejected is never offered, nor is
a passage one cites. Nor is a passage of a document the path guard refuses
now, or whose entry it refuses, or one its statements cite, so a statement
only such documents make is left out. What is offered is bounded: at most
:data:`MAX_PASSAGES` passages, each shown up to :data:`PASSAGE_CHARS`
characters, and :data:`MAX_ITEMS` statements, each up to :data:`ITEM_CHARS`;
a prompt with less room keeps the first passages that fit (:func:`fitted_to`).
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from auto_ontology.documents.sources import refused_now
from auto_ontology.documents.store import DocumentStore, PassageRow
from auto_ontology.store.context import GraphContextError
from auto_ontology.utils.plural import plural

logger = logging.getLogger(__name__)

#: Passages found by meaning (plan D8).
NEIGHBORS = 8
#: Passages offered in all: the nearest, then those the named and
#: retrieved statements cite.
MAX_PASSAGES = 12
#: Statements offered, at most.
MAX_ITEMS = 12
#: Characters of a passage's text the prompt shows; a passage is cut to
#: 1,000 characters by the splitter, more only where redaction lengthened it.
PASSAGE_CHARS = 1_200
#: Characters of a statement's text the prompt shows: a process of six
#: steps with their roles.
ITEM_CHARS = 600

MEANING = "meaning"
NAME = "name"
STATEMENT = "statement"
BROADER_NARROWER = "taxonomy"

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.]+")
_TOKEN = re.compile(r"[\w.&/-]+", re.UNICODE)


@dataclass(frozen=True)
class OfferedPassage:
    """A passage offered, numbered as the prompt shows it and an answer
    cites it. ``distance`` is the search's (:class:`~auto_ontology.documents.
    store.Hit`) for a passage found by meaning, ``None`` for one a statement
    brought."""

    number: int
    row: PassageRow
    distance: float | None
    found_by: str

    @property
    def text(self) -> str:
        return self.row.text


@dataclass(frozen=True)
class OfferedItem:
    """A statement of a document offered, labelled ``I<n>``, with the
    numbers of the offered passages that state it."""

    label: str
    kind: str
    id: str
    name: str
    text: str
    state: str
    passages: tuple[int, ...]
    found_by: str


@dataclass
class Offered:
    """What the documents offer one question; false when no passage is."""

    passages: list[OfferedPassage] = field(default_factory=list)
    items: list[OfferedItem] = field(default_factory=list)
    project_id: int | None = None
    #: Why a part of the retrieval did not run, for the step's thought.
    skipped: list[str] = field(default_factory=list)
    #: The passages found that a prompt had no room for (:func:`fitted_to`).
    left_out: int = 0

    def __bool__(self) -> bool:
        return bool(self.passages)

    def passage(self, number: int) -> OfferedPassage | None:
        return next((p for p in self.passages if p.number == number), None)

    def item(self, label: str) -> OfferedItem | None:
        return next((i for i in self.items if i.label == label.strip()), None)


def phrases(question: str) -> list[str]:
    """The runs of one to four words of ``question``, lower-cased: what a
    Term's name or synonym is compared with."""
    found = [word.casefold() for word in _WORD.findall(question)]
    runs = []
    for size in range(1, 5):
        runs += [" ".join(found[i : i + size]) for i in range(len(found) - size + 1)]
    return list(dict.fromkeys(runs))


def identifiers(question: str) -> list[str]:
    """The words of ``question`` a table or column could be named, lower
    case: runs of letters, digits, ``_`` and ``.``, without a trailing
    ``.``."""
    found = [token.strip(".").lower() for token in _IDENTIFIER.findall(question)]
    return list(dict.fromkeys(token for token in found if token))


def tokens(question: str) -> list[str]:
    """The words of ``question`` as written, which an acronym is compared
    with."""
    return list(dict.fromkeys(t.strip(".") for t in _TOKEN.findall(question)))


@dataclass
class GraphReads:
    """The graph reads retrieval makes, :mod:`auto_ontology.dal.documents`
    by default."""

    items_citing: Callable[[Iterable[str]], list[dict[str, Any]]]
    term_items: Callable[[Iterable[str]], list[dict[str, Any]]]
    broader_and_narrower: Callable[[Iterable[str]], list[dict[str, Any]]]
    named_items: Callable[
        [Iterable[str], Iterable[str], Iterable[str]], list[dict[str, Any]]
    ]
    rejected_passages: Callable[[Iterable[str]], set[str]]
    document_paths: Callable[[], Mapping[str, str | None]]
    cited_passages: Callable[[Iterable[str]], set[str]]

    @classmethod
    def dal(cls) -> GraphReads:
        from auto_ontology.dal import documents as graph

        return cls(
            graph.items_citing,
            graph.term_items,
            graph.broader_and_narrower,
            graph.named_items,
            graph.rejected_passages,
            graph.document_paths,
            graph.cited_passages,
        )


def _embed_query(text: str) -> Sequence[float] | None:
    from auto_ontology.utils.retriever import embed_query

    return embed_query(text)


@dataclass
class DocumentRetriever:
    """Retrieval of one system's documents. ``store`` gives the passage
    store (made on the first question, ``None`` when it cannot be), ``embed``
    embeds a question as a query, ``project_id`` names the Hopsworks project
    the citations link into, ``refused`` gives the documents of a question
    that may not be shown, from their paths by id."""

    store: Callable[[], DocumentStore | None]
    embed: Callable[[str], Sequence[float] | None] = _embed_query
    graph: GraphReads = field(default_factory=GraphReads.dal)
    project_id: Callable[[], int | None] = lambda: None
    refused: Callable[[Mapping[str, str | None]], set[str]] = refused_now
    _store: DocumentStore | None = field(default=None, init=False, repr=False)

    def _passages(self) -> DocumentStore | None:
        if self._store is None:
            self._store = self.store()
        return self._store

    def retrieve(self, question: str, term_ids: Sequence[str] = ()) -> Offered:
        """What the documents offer ``question``, given the Terms the
        ontology's retrieval found for it. A failed search or read is said in
        ``skipped`` and the rest goes on; a graph that is not bound raises."""
        offered = Offered()
        hits = []
        store = None
        try:
            store = self._passages()
            if store is not None and store.has_passages():
                vector = self.embed(question)
                if vector:
                    hits = store.find_neighbors(vector, k=NEIGHBORS)
        except GraphContextError:
            raise
        except Exception as error:
            logger.warning("Searching the passages failed", exc_info=True)
            offered.skipped.append(f"passages: {type(error).__name__}: {error}")
        hidden = self.refused(
            {
                **self.graph.document_paths(),
                **{hit.passage.document_id: hit.passage.path for hit in hits},
            }
        )
        hits = [hit for hit in hits if hit.passage.document_id not in hidden]
        named = self.graph.named_items(
            phrases(question), identifiers(question), tokens(question)
        )
        of_terms = self.graph.term_items(term_ids)
        near = self.graph.items_citing([hit.passage.passage_id for hit in hits])
        distance = {hit.passage.passage_id: hit.distance for hit in hits}
        near.sort(
            key=lambda item: min(distance.get(p, math.inf) for p in item["passage_ids"])
        )
        matched = [
            item["id"] for item in [*named, *of_terms, *near] if item["kind"] == "Term"
        ]
        taxonomy = self.graph.broader_and_narrower(matched)
        links: dict[str, list[Mapping[str, Any]]] = {}
        for found in taxonomy:
            links.setdefault(found["source_id"], []).append(found)
            links.setdefault(found["target_id"], []).append(found)
        neighbours = {
            item["id"]: item
            for item in self.graph.term_items(
                sorted({end for found in taxonomy for end in _ends(found)})
            )
        }
        ranked: list[tuple[Mapping[str, Any], str]] = []
        for items, found_by in ((named, NAME), (of_terms, MEANING), (near, MEANING)):
            for item in items:
                if found_by == MEANING and not item["text"]:
                    continue
                ranked.append((item, found_by))
                # A Term's broader and narrower Terms follow it, before
                # anything ranked lower.
                for found in (
                    links.get(item["id"], []) if item["kind"] == "Term" else ()
                ):
                    ranked.append((found, BROADER_NARROWER))
                    for end in _ends(found):
                        if end != item["id"] and end in neighbours:
                            ranked.append((neighbours[end], BROADER_NARROWER))
        cited = {p for item, _ in ranked for p in item["passage_ids"]}
        rejected = self.graph.rejected_passages(
            cited | {hit.passage.passage_id for hit in hits}
        ) | self.graph.cited_passages(hidden)
        for hit in hits:
            if hit.passage.passage_id not in rejected:
                offered.passages.append(
                    OfferedPassage(
                        len(offered.passages) + 1, hit.passage, hit.distance, MEANING
                    )
                )
        self._items(offered, ranked, rejected, store)
        if store is not None:
            try:
                offered.project_id = self.project_id()
            except Exception:
                logger.warning("Cannot tell the project's id", exc_info=True)
        return offered

    def _items(
        self,
        offered: Offered,
        ranked: Sequence[tuple[Mapping[str, Any], str]],
        rejected: set[str],
        store: DocumentStore | None,
    ) -> None:
        """Offer the statements of ``ranked`` in order, each with its
        passages, reading the passages not offered yet while there is room."""
        chosen: list[tuple[Mapping[str, Any], str, list[str]]] = []
        seen: set[tuple[str, str]] = set()
        for item, found_by in ranked:
            key = (str(item["kind"]), str(item["id"]))
            passages = [p for p in item["passage_ids"] if p not in rejected]
            if key in seen or not passages:
                continue
            seen.add(key)
            chosen.append((item, found_by, passages))
        have = {p.row.passage_id for p in offered.passages}
        wanted: list[str] = []
        for _, _, passages in chosen:
            if not have.intersection(passages) and not set(wanted).intersection(
                passages
            ):
                wanted.append(passages[0])
        room = MAX_PASSAGES - len(offered.passages)
        read: dict[str, PassageRow] = {}
        if wanted and room > 0 and store is not None:
            try:
                read = {
                    row.passage_id: row for row in store.passages_by_id(wanted[:room])
                }
            except Exception as error:
                logger.warning("Reading cited passages failed", exc_info=True)
                offered.skipped.append(
                    f"cited passages: {type(error).__name__}: {error}"
                )
        for passage_id in wanted[:room]:
            if passage_id in read:
                offered.passages.append(
                    OfferedPassage(
                        len(offered.passages) + 1, read[passage_id], None, STATEMENT
                    )
                )
        number = {p.row.passage_id: p.number for p in offered.passages}
        for item, found_by, passages in chosen:
            if len(offered.items) >= MAX_ITEMS:
                break
            numbers = tuple(sorted({number[p] for p in passages if p in number}))
            if not numbers:
                continue
            offered.items.append(
                OfferedItem(
                    label=f"I{len(offered.items) + 1}",
                    kind=str(item["kind"]),
                    id=str(item["id"]),
                    name=str(item["name"]),
                    text=str(item["text"]),
                    state=str(item["state"]),
                    passages=numbers,
                    found_by=found_by,
                )
            )


def _ends(link: Mapping[str, Any]) -> tuple[str, str]:
    return str(link["source_id"]), str(link["target_id"])


def clip(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


#: A line that starts a list item.
_ITEM = re.compile(r"[ \t]*(?:[-*•]|\d+[.)])[ \t]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str) -> list[tuple[int, int]]:
    """Where the sentences of ``text`` start and end. A table row is one
    whatever its full stops, a list item starts one and a blank line ends
    one; any other line break is a PDF's wrap inside a sentence."""
    paragraphs: list[tuple[int, int, bool]] = []
    joining = False
    offset = 0
    for line in text.splitlines(keepends=True):
        begin, end = offset, offset + len(line.rstrip())
        offset += len(line)
        if not line.strip():
            joining = False
            continue
        row = line.lstrip().startswith("|")
        if joining and not row and not _ITEM.match(line):
            paragraphs[-1] = (paragraphs[-1][0], end, False)
        else:
            paragraphs.append((begin, end, row))
        joining = not row
    spans = []
    for begin, end, row in paragraphs:
        start = begin
        for found in () if row else _SENTENCE_END.finditer(text, begin, end):
            spans.append((start, found.start()))
            start = found.end()
        spans.append((start, end))
    return [(begin, end) for begin, end in spans if text[begin:end].strip()]


def _numbered(passage: OfferedPassage, limit: int) -> str:
    """The passage's text with each sentence after its number, as
    ``(3.2)``, the sentences that start within ``limit`` characters shown,
    the last one cut to it."""
    shown: list[str] = []
    used = 0
    for index, (begin, end) in enumerate(sentences(passage.text), start=1):
        mark = f"({passage.number}.{index}) "
        room = limit - used - len(mark)
        if room <= 0:
            break
        part = mark + clip(passage.text[begin:end], room)
        shown.append(part)
        used += len(part) + 1
    return " ".join(shown)


def place(row: PassageRow) -> str:
    """Where a passage is, in words: the file, its page or sheet and range."""
    where = row.name or row.path
    if row.page:
        where += f", page {row.page}"
    if row.sheet:
        where += f", sheet {row.sheet}"
        if row.cell_range:
            where += f" {row.cell_range}"
    return where


def prompt_part(offered: Offered) -> str:
    """The passages and statements of ``offered`` as a section of a
    prompt."""
    lines = [
        "Passages of the organization's documents, numbered for citing, each "
        "sentence numbered within its passage:"
    ]
    for passage in offered.passages:
        head = f"[{passage.number}] {place(passage.row)}"
        if passage.row.heading:
            head += f" ({clip(passage.row.heading, 200)})"
        lines += [head, _numbered(passage, PASSAGE_CHARS)]
    if offered.items:
        lines += [
            "",
            "Statements taken from those documents, with their review state "
            "and the passages that state them:",
        ]
        for item in offered.items:
            cites = ", ".join(f"[{n}]" for n in item.passages)
            text = clip(item.text, ITEM_CHARS)
            lines.append(
                f"{item.label} {item.kind} {clip(item.name, 200)!r} "
                f"({item.state}; {cites})" + (f": {text}" if text else "")
            )
    if offered.left_out:
        lines.append(
            f"({plural(offered.left_out, 'more passage')} found, left out for length)"
        )
    return "\n".join(lines)


def fitted_to(offered: Offered, budget: int) -> Offered:
    """``offered`` with the passages, in order, whose part of a prompt
    (:func:`prompt_part`) fits ``budget`` characters, and the statements of
    those passages, each citing only them; the others counted in
    ``left_out``. At least one passage is kept."""
    kept: list[OfferedPassage] = []
    for passage in offered.passages:
        trial = _with(offered, [*kept, passage])
        if kept and len(prompt_part(trial)) > budget:
            break
        kept.append(passage)
    return _with(offered, kept)


def _with(offered: Offered, passages: list[OfferedPassage]) -> Offered:
    numbers = {passage.number for passage in passages}
    items = [
        replace(item, passages=tuple(n for n in item.passages if n in numbers))
        for item in offered.items
        if numbers.intersection(item.passages)
    ]
    return replace(
        offered,
        passages=passages,
        items=items,
        left_out=offered.left_out + len(offered.passages) - len(passages),
    )


def configured() -> DocumentRetriever | None:
    """The retriever of the documents ``ontology.yaml`` names now, as the
    process's Hopsworks login; ``None`` when it names none or the process
    has no configuration, and chat then reads no document. A chat worker
    is given the app's configuration (:func:`~auto_ontology.hopsworks.
    config.install`), which keeps its last good version when a read of the
    file fails."""
    from auto_ontology.hopsworks.config import current

    try:
        config = current()
    except Exception:
        logger.warning("Cannot read ontology.yaml; chat reads no documents")
        return None
    if not config.documents:
        return None

    def store() -> DocumentStore:
        from auto_ontology.hopsworks.client import feature_store

        return DocumentStore(
            feature_store(config.feature_store),
            system=config.name,
            prefix=config.feature_group_stem,
            dimension=config.embedding.dimension,
        )

    def project_id() -> int | None:
        from auto_ontology.hopsworks.client import login

        return int(login().id)

    return DocumentRetriever(store=store, project_id=project_id)


__all__ = [
    "DocumentRetriever",
    "Offered",
    "OfferedItem",
    "OfferedPassage",
    "configured",
    "fitted_to",
    "prompt_part",
]
