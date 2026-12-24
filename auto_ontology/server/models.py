# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Item models carried inside the response envelopes.

``auto_ontology/server/responses.py`` owns the envelopes (``{"data": ...}``); this
module owns what goes *inside* them, so the generated OpenAPI spec names the
fields a caller actually receives instead of an opaque object.

The shapes mirror what the DAL reads return from
``auto_ontology/dal/`` plus whatever the DAL/service layer adds in Python afterwards.
The DAL returns plain dicts, so the rule here is: a field is
required only when the row is anchored on it (an ``id`` matched by the query,
or a value the Python layer writes unconditionally). Everything else is
optional and nullable — a missing value comes back as ``null``, and a
required-but-null field would turn a documentation change into a 500.

Item shapes are shared across routers on purpose: a Zone chip is rendered by
the zones, terms, sql-attributes and exploration endpoints alike, so it is
modelled once here rather than four times in four router packages.

Every model allows extra keys — see :class:`ApiModel`.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from auto_ontology.documents.model import EntryKinds

__all__ = [
    "AnswerSources",
    "ApiModel",
    "ColumnAttribute",
    "ColumnRef",
    "ColumnSummary",
    "CustomAnalysis",
    "Dashboard",
    "DashboardLimits",
    "DashboardRefreshError",
    "DashboardTile",
    "DashboardTileResult",
    "DashboardTileSource",
    "MetricDraft",
    "MetricDraftAnswer",
    "MetricDraftState",
    "SavedQueryRows",
    "SourceEntityResolution",
    "SourceEntitySpelling",
    "SourceModels",
    "SourcePassage",
    "SourcePassageItem",
    "SourceSemanticQuery",
    "SuggestionDecision",
    "DataExplorationGraph",
    "DataGraphNode",
    "DatabaseSummary",
    "EntityColumn",
    "EntityCoverageCandidate",
    "EntityCoverageResult",
    "EntitySpelling",
    "ExplorationEdge",
    "ExplorationRelatedNode",
    "ExplorationRelatedNodes",
    "ForeignKeyRef",
    "GlobalSearchBreadcrumb",
    "GlobalSearchItem",
    "GraphLink",
    "IdRef",
    "NodeUpdateResult",
    "ResolvedEntity",
    "Rule",
    "RuleFilters",
    "SchemaSummary",
    "SemanticCompilationRun",
    "SemanticExplorationGraph",
    "SemanticGraphNode",
    "TableColumns",
    "TableExplorationDetails",
    "TableExplorationTerm",
    "TableSummary",
    "Tag",
    "TagChip",
    "TagItem",
    "TagTargetType",
    "Term",
    "TermCountEntry",
    "TermDetail",
    "TermExplorationDetails",
    "TermExplorationTable",
    "TermListItem",
    "TermSummary",
    "TermTable",
    "Group",
    "GroupRole",
    "GroupUser",
    "Zone",
    "ZoneChip",
    "ZoneItem",
]


class ApiModel(BaseModel):
    """Base for every response model.

    ``extra="allow"`` is mandatory: FastAPI *drops* any field a handler
    returns that the declared ``response_model`` does not know about, so a
    strict model would silently truncate live responses instead of merely
    documenting them.
    """

    model_config = ConfigDict(extra="allow")


# ---------------------------------------------------------------------------
# Generic
# ---------------------------------------------------------------------------


class IdRef(ApiModel):
    """``{"id": ...}`` — echoed by the delete endpoints to confirm the target."""

    id: str


class TagChip(ApiModel):
    """A tag as rendered beside the object it labels.

    Deliberately narrower than :class:`Tag`: a chip needs the name to show and
    the id to remove itself by, and the timestamps describe the tag rather than
    the labelling, so carrying them on every chip of every row would say
    nothing the tag's own page does not say better.

    Here rather than with the tag models below because every taggable thing
    carries it, and the catalog ones are modelled before the tags themselves.
    """

    id: str
    name: str


class NodeUpdateResult(ApiModel):
    """Echo of a catalog node patch: ``{id, ...the properties you sent}``.

    ``update_node_properties`` builds the body as ``{"id": ..., **{k: props[k]
    for k in patch}}``, so only the keys the request actually patched come
    back — every one of them is optional here for that reason, and each may be
    null when the node has no value for it. The route as a whole answers null
    when the patch was empty or the node does not exist.
    """

    id: str
    description: str | None = None
    sample_values: list[str] | None = None
    description_certified: bool | None = None
    owner_id: str | None = None


class GlobalSearchBreadcrumb(ApiModel):
    """One hop in a global-search hit's catalog/semantic path."""

    name: str
    type: str
    id: str | None = None


class GlobalSearchItem(ApiModel):
    """One global-search hit: identity plus optional certified/parent path.

    ``type`` is the entity's label (``Term``, ``Table``, ``ColumnAttribute``, …).
    ``table_type`` is set on ``Table`` nodes so the client can tell views apart.
    """

    id: str
    name: str | None = None
    type: str
    table_type: str | None = None
    description: str | None = None
    certified: bool | str | None = None
    parent_id: str | None = None
    breadcrumbs: list[GlobalSearchBreadcrumb] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    #: A Term's: in the organisation's glossary, or from data only.
    glossary: bool | None = None


# ---------------------------------------------------------------------------
# Zones
# ---------------------------------------------------------------------------


class ZoneChip(ApiModel):
    """A zone as rendered next to something else it grants access to.

    ``enabled`` is false for a zone whose ``Zone`` label was swapped for
    ``disableZone``; those are returned to admins only.
    """

    id: str
    name: str | None = None
    color: str | None = None
    enabled: bool | None = None


class ZoneItem(ApiModel):
    """A catalog node a zone grants access to (a database, schema or table)."""

    id: str
    name: str | None = None
    label: str | None = None


class Zone(ApiModel):
    """A zone with its catalog data items.

    ``items`` is absent on the list endpoint, a list of ``ZoneItem`` on the
    detail/update endpoints, and a plain list of the ids that were linked on
    create.
    """

    id: str
    name: str | None = None
    description: str | None = None
    color: str | None = None
    label: str | None = None
    enabled: bool | None = None
    items: list[ZoneItem | str] | None = None


# ---------------------------------------------------------------------------
# Users and groups
# ---------------------------------------------------------------------------


class GroupRole(ApiModel):
    """One role on a group.

    A group carries a single role, ``admin`` or ``viewer``. ``id`` and
    ``name`` are that same value: there is no separate role catalog.
    """

    id: str
    name: str


class GroupUser(ApiModel):
    """An account as a member of a group.

    ``name`` and ``email`` are empty when the account has been deleted and
    the membership remains. ``role`` is the account's own role, not the
    group's.
    """

    id: str
    name: str
    email: str
    role: str | None = None


class Group(ApiModel):
    """A group, its members, its role, and the permissions that role grants.

    ``role`` is the stored value. ``roles`` is that same role as a one-element
    list, and ``permissions`` is ``resource:action`` strings expanded from it.
    Membership does not change an account's own role.
    """

    id: str
    name: str
    description: str
    color: str
    role: str
    roles: list[GroupRole]
    users: list[GroupUser]
    permissions: list[str]
    created: datetime


class Owner(ApiModel):
    """A user or a group that can be chosen as an owner.

    ``permissions`` is the ``resource:action`` list the account's role, or the
    group's role, grants. ``member_ids`` is empty for a user. For a group it
    is the caller when they belong to that group, and empty otherwise.
    ``color`` is only set for a group.
    """

    id: str
    name: str
    kind: str
    color: str | None = None
    permissions: list[str]
    member_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Catalog (databases / schemas / tables / columns)
# ---------------------------------------------------------------------------


class SchemaSummary(ApiModel):
    """One schema of a database, with how many tables it holds."""

    id: str
    schema_name: str | None = None
    description: str | None = None
    tables_count: int | None = None
    owner_id: str | None = None


class DatabaseSummary(ApiModel):
    """One catalog database. ``schemas`` is always empty — the tree is lazy."""

    id: str
    name: str | None = None
    description: str | None = None
    num_of_schemas: int | None = None
    owner_id: str | None = None
    schemas: list[SchemaSummary] = Field(default_factory=list)


class TableSummary(ApiModel):
    """One table of a schema, with its column and Term counts."""

    id: str
    name: str | None = None
    table_type: str | None = None
    database_name: str | None = None
    schema_name: str | None = None
    description: str | None = None
    description_certified: bool | None = None
    columns_count: int | None = None
    terms_count: int | None = None
    owner_id: str | None = None
    #: The catalog has no table detail read -- a table's page is built from the
    #: schema's list -- so its chips travel with the row.
    tags: list[TagChip] = Field(default_factory=list)


class ColumnSummary(ApiModel):
    """One column of a table, ordered by ``ordinal_position``."""

    id: str
    ordinal_position: int | None = None
    column_name: str | None = None
    data_type: str | None = None
    description: str | None = None
    description_certified: bool | None = None
    sample_values: list[str] | None = None
    tags: list[TagChip] = Field(default_factory=list)


class TableColumns(ApiModel):
    """A table with one page of its columns.

    Every field but ``columns`` is absent from the empty fallback the route
    returns when the table (or its schema/database path) is missing.
    """

    table_name: str | None = None
    table_type: str | None = None
    schema_name: str | None = None
    database_name: str | None = None
    columns: list[ColumnSummary] = Field(default_factory=list)
    columns_count: int | None = None


# ---------------------------------------------------------------------------
# Tags
# ---------------------------------------------------------------------------


class Tag(ApiModel):
    """A tag, as both the list and the create endpoint return it.

    The four columns describing *when* are required, unlike most of this
    module: each is ``NOT NULL`` and ``auto_ontology.dal.tags`` selects them on every
    path.

    ``created`` and ``modified`` are the first timestamps this module carries,
    so they set the convention: a timezone-aware ``datetime``, which Pydantic
    serialises as ISO 8601 and the client parses directly. They are read from
    the database rather than the application clock, so a client comparing two
    tags is comparing one clock.

    The two describing *who* are nullable, and each null says something
    different. ``created_by`` is null for a tag made by a caller that reached
    FastAPI without the gateway's identity header. ``modified_by`` is
    additionally null for a tag nobody has renamed, which is the same fact
    ``modified == created`` states.

    Both are opaque Better Auth user ids. Resolving one to a name is the
    gateway's job -- the accounts live in a schema this service does not own --
    so this API deliberately answers with the id it stored.
    """

    id: str
    name: str
    created: datetime
    modified: datetime
    created_by: str | None = None
    modified_by: str | None = None


class TagTargetType(StrEnum):
    """Which of the four things a tag points at.

    Used on both sides of tagging: it is the ``type`` of a :class:`TagItem` a
    tag's page reads, and the ``type`` the attach and detach routes validate
    against — which is what makes an unknown kind a 422 from FastAPI's own
    validation, listing the four it does accept.

    The four strings are also the keys ``auto_ontology.dal.tags`` resolves to a
    ``tag_target`` column, and they are spelled out here rather than imported
    from it: this module is the shape of the API, and pulling a four-string
    vocabulary out of the DAL made every importer of it load SQLAlchemy and the
    whole table metadata too. ``auto_ontology/server/tests/test_tag_target_type.py`` is
    what keeps the two spellings identical, since a kind the DAL has no column
    for would answer 500 rather than the 422 this enum exists to produce.
    """

    TERM = "term"
    TABLE = "table"
    COLUMN = "column"
    COLUMN_ATTRIBUTE = "column_attribute"


class TagItemRule(ApiModel):
    """The rule that applied a label, named so a reader can recognise it.

    The id as well as the name because a rule can be renamed: the name is what
    to print, and the id is what still refers to the same rule afterwards.
    """

    id: str
    name: str


class TagItem(ApiModel):
    """One object carrying a tag, whichever of the four kinds it is.

    ``type`` is what tells them apart, as :class:`TagTargetType` spells the four.

    ``path`` says where the object sits — ``database.schema`` for a Table,
    ``database.schema.table`` for a Column, and the owning Term for either kind
    of attribute, which are properties of one in the same sense and so are
    described the same way. Null only for a Term, which is a glossary entry
    rather than a catalog object and sits under nothing.

    ``tagged_by`` and ``rule`` are where the label came from, for the page's
    "Tagged By" column: the account that applied it by hand, or the rule that
    matched. At most one is set — a label has one source — and both null is an
    answer rather than a gap: it is what an attach carrying no identity records,
    so the page reads it as "Auto Generated", the deployment having labelled
    this itself. A row written before either column existed reads the same way,
    since a label nobody claimed is a label nobody claimed.

    ``tagged_by`` is an opaque Better Auth user id, resolved to a name by the
    gateway for the reason :class:`Tag`'s authors are: the accounts live in a
    schema this service does not own. An id that resolves to nothing reads as
    "Auto Generated" as well — these are not foreign keys, so an account can be
    deleted and leave the label behind, and the column names a person or a rule
    or neither rather than spelling out which kind of nobody this is.

    The four id fields are the same relationships as ids, which is what a link
    to the object's own page is built from: a Table and a Column are addressed
    by their whole catalog chain, an attribute by the Term whose page lists it,
    and a Term by its own id alone. Each kind fills only the ones it has.
    """

    id: str
    name: str
    type: TagTargetType
    path: str | None = None
    tagged: datetime
    tagged_by: str | None = None
    rule: TagItemRule | None = None
    database_id: str | None = None
    schema_id: str | None = None
    table_id: str | None = None
    term_id: str | None = None


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


class RuleFilters(ApiModel):
    """The global-search filters a rule replays.

    The same fields ``GlobalSearchFilters`` in ``auto_ontology/server/search/router.py``
    accepts, and deliberately no others: a rule *is* a saved search, so a
    filter stored here that the search cannot honour would be a rule that never
    reproduces the results it was created from.

    ``synonyms`` defaults on for the reason it does there — it is what the
    search did before the flag existed — and ``objects`` records which tab the
    rule was saved from, since that is what the count it promises to tag was
    scoped to.
    """

    description: bool = False
    synonyms: bool = True
    objects: list[str] | None = None


class Rule(ApiModel):
    """A saved search, and the tags to apply to everything it matches.

    ``search_term``, ``text_match_option`` and ``filters`` are the global-search
    request the rule replays; together they are what the rule *is*, which is why
    they are required rather than optional like most of this module — a rule
    missing any of the three matches nothing.

    ``tags`` carry the name to show and the id to act by, both read from the tag
    table on every read rather than from what the write that saved them sent —
    so a renamed tag reads back renamed here, and a caller posting whole tag
    objects is answered with the tags as they are rather than as it sent them.
    See ``RuleTagRef`` in ``auto_ontology/server/rules/router.py``. The ids are checked
    against that table, so a rule cannot apply a tag that does not exist.

    ``created_by`` is the id of the user who saved it, read from the trusted
    gateway header rather than from the request body — see
    ``auto_ontology/server/chat/identity.py``. ``modified_by`` is the same for whoever
    last renamed it, and null until somebody has — which is the same fact as
    ``modified`` still equalling ``created``, and null again for a rename whose
    request carried no identity to record.

    ``created`` and ``modified`` follow the convention :class:`Tag` sets: a
    timezone-aware ``datetime`` serialised as ISO 8601, from one clock.
    """

    id: str
    name: str
    search_term: str
    text_match_option: str
    filters: RuleFilters
    tags: list[TagChip] = Field(default_factory=list)
    created_by: str
    modified_by: str | None = None
    created: datetime
    modified: datetime


# ---------------------------------------------------------------------------
# Terms and attributes
# ---------------------------------------------------------------------------


class TermSummary(ApiModel):
    """The three fields every Term projection carries."""

    id: str
    name: str | None = None
    description: str | None = None


class Term(TermSummary):
    """A Term with its certification rollup and resolved zone chips."""

    synonyms: list[str] | None = None
    name_certified: bool | None = None
    description_certified: bool | None = None
    certification: str | None = None
    owner_id: str | None = None
    zones: list[ZoneChip] | None = None


class TermTable(ApiModel):
    """A table that REPRESENTS a Term, with its catalog path ids."""

    id: str
    name: str | None = None
    schema_id: str | None = None
    db_id: str | None = None


class TermDetail(Term):
    """One Term with the tables that represent it and its related terms.

    ``tags`` is resolved here and on the paged list. The list reads them once
    for the page, which is what its cards draw.
    """

    table_count: int | None = None
    tables: list[TermTable] = Field(default_factory=list)
    related_terms: list[TermSummary] = Field(default_factory=list)
    tags: list[TagChip] = Field(default_factory=list)
    # Null until a person saves an edit. ``modified_by`` null with a timestamp
    # is an edit that carried no identity, shown as Auto Generated.
    created: datetime | None = None
    modified: datetime | None = None
    created_by: str | None = None
    modified_by: str | None = None


class TermListItem(Term):
    """A Term as it appears in the paged ``/terms`` list.

    ``tags`` travels with the page so a card can show its chips without a
    second read. An untagged term is an empty list, not a missing field.
    """

    schema_names: list[str] | None = None
    tags: list[TagChip] = Field(default_factory=list)
    #: In the organisation's glossary: a document made or defines it, or a
    #: person edited or certified it; otherwise it only stands for a table.
    glossary: bool | None = None
    #: ``document`` for a Term a document made, ``semantic`` for one compile
    #: made for a table.
    source: str | None = None
    #: A document's Term's review state: ``extracted`` or ``certified``.
    state: str | None = None
    #: Whether a document's Term outlived its document, which was removed.
    source_lost: bool | None = None


class TermCountEntry(ApiModel):
    """``{term_id, count}`` — one per-term breakdown row. Zeroes are omitted."""

    term_id: str
    count: int


class TermMetric(ApiModel):
    """A metric of the served build that reads a Term's tables (plan D41),
    named ``<table>.<field>``. ``type`` is ``aggregate``, or ``derived`` for
    one whose expression reads other metrics; ``origin`` generated, drafted
    or authored."""

    id: str
    name: str
    label: str | None = None
    description: str | None = None
    type: str | None = None
    origin: str | None = None


class TermDimension(ApiModel):
    """A column of a Term's tables and the served build's field over it,
    ``<dataset>.<column>``, such as ``sales_orders.status``."""

    column_id: str
    column_name: str
    table_id: str
    table_name: str
    dimension: str


class TermMetrics(ApiModel):
    """What the semantic project serves over a Term's tables."""

    metrics: list[TermMetric]
    dimensions: list[TermDimension]


class ColumnRef(ApiModel):
    """A column with the catalog path ids needed to navigate to it."""

    id: str
    column_name: str | None = None
    table_id: str | None = None
    table_name: str | None = None
    schema_id: str | None = None
    db_id: str | None = None


class ColumnAttribute(ApiModel):
    """A ColumnAttribute of a Term.

    ``primary_column`` is the HAS_ATTRIBUTE owner and ``referenced_columns``
    the SEMANTIC_FK sources; both are absent from the patch response, which
    echoes only the fields it wrote.
    """

    id: str
    name: str | None = None
    description: str | None = None
    term_name: str | None = None
    source_column: str | None = None
    datatype: str | None = None
    table_id: str | None = None
    sample_values: list[str] | None = None
    certified: bool | None = None
    zones: list[ZoneChip] | None = None
    tags: list[TagChip] | None = None
    primary_column: ColumnRef | None = None
    referenced_columns: list[ColumnRef] | None = None
    created: datetime | None = None
    modified: datetime | None = None
    created_by: str | None = None
    modified_by: str | None = None


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------


class CustomAnalysis(ApiModel):
    """A question the ontology suggested, with the semantic-layer query that
    answers it."""

    id: str
    name: str | None = None
    description: str | None = None
    #: ``suggested``.
    origin: str | None = None
    #: ``suggested``, ``certified`` or ``rejected``.
    state: str | None = None
    #: A suggestion's query: ``database``, ``name`` (its saved query once
    #: certified), ``question``, ``table``, ``metrics`` (of that table),
    #: ``group_by``, ``where``, ``order_by``, ``limit``, ``sql`` (the
    #: MetricFlow SQL statement), ``why``, ``source`` and ``model``.
    structured_query: dict[str, Any] | None = None


class SuggestionDecision(ApiModel):
    """A suggestion after a certify or a reject, and whether the compile job
    that publishes it to the semantic layer started: ``started``,
    ``job_active`` (a run already queued or running publishes it only if it
    has not reached its database yet) or ``not_started``."""

    analysis: CustomAnalysis
    publication: str


# ---------------------------------------------------------------------------
# Where an answer came from
# ---------------------------------------------------------------------------


class SourceSemanticQuery(ApiModel):
    """What an answer asked of the system's semantic project: a saved query, or
    the query chat wrote. ``build`` is the build that answered, null when it
    could not be read.

    For chat, ``kind`` is ``metric_query``, ``listing``, ``draft`` (no
    metric fits; a metric was drafted), ``no_metric_fits``, ``no_dimension``
    (no field or relationship for this; ``missing`` says what),
    ``information`` (an answer from the ontology itself), ``document`` (an
    answer from the system's documents alone, HWORKS-3942), ``redraw`` (an
    earlier result shown again another way, from its rows), ``about_result``
    (an answer about an earlier result, from its rows), ``no_earlier_turn``
    (nothing earlier to refer to), ``graph`` (an answer from one of the
    app's fixed graph queries of the ontology; ``graph`` says which) or
    ``refused``; ``request`` the query (its table, metrics, group-bys,
    filters, time range); ``labels`` what the semantic layer calls the
    answer's columns, by column, of those it labels; ``statement`` the
    MetricFlow SQL sent for it; ``sql`` what the semantic layer compiled
    that to, the statement Trino ran; ``rows`` how many it returned,
    ``truncated`` whether the gateway's row cap cut them, ``cut`` whether
    the answer holds only a part of what the query has, for that cap or the
    app's own, ``cache`` ``hit``, ``miss`` or ``bypass``, and ``draft`` the
    drafted metric of a ``draft``."""

    project: str
    saved_query: str | None = None
    build: int | None = None
    kind: str | None = None
    request: dict[str, Any] | None = None
    labels: dict[str, str] | None = None
    statement: str | None = None
    sql: str | None = None
    rows: int | None = None
    cut: bool | None = None
    truncated: bool | None = None
    cache: str | None = None
    stale: bool | None = None
    missing: str | None = None
    explanation: str | None = None
    #: The metric drafted for the question, as chat offered it.
    draft: dict[str, Any] | None = None
    #: Whether the query's answer also says what the documents state; null
    #: for a system without documents.
    with_documents: bool | None = None
    #: The statements of documents that decided the query: ``kind``, ``id``,
    #: ``name``, ``state``.
    document_items: list[dict[str, Any]] | None = None
    #: Why the answer was given without what the documents state, when its
    #: citations did not check out after the repairs.
    documents_left_out: str | None = None
    #: What the refusal of the question's data half said, when the answer
    #: says what the documents state beside why the data could not answer.
    refusal: str | None = None
    #: The earlier turn of the conversation the answer is about or its
    #: query was built from: ``turn`` (its number among the turns the plan
    #: was shown), ``message_id`` and ``question``, the question its rows
    #: answer.
    refers_to: dict[str, Any] | None = None
    #: A graph answer's query: ``query`` (count, list, neighbours, process,
    #: path or gaps), its ``parameters``, ``resolved``, what each name it
    #: gives was taken for (``asked``, ``item``, ``how`` and the ``others``
    #: that fit as well), ``rows``, ``total`` (of a list or the gaps),
    #: ``cut`` and ``ran``, false when a name fit nothing and no query ran.
    graph: dict[str, Any] | None = None


class SourceModels(ApiModel):
    """The models of the runtime configuration, by role; null when unset."""

    reasoning_llm: str | None = None
    non_reasoning_llm: str | None = None
    embedding: str | None = None


class SourceEntitySpelling(ApiModel):
    """The spellings of an entity one column stores, as the agent was given
    them."""

    database: str
    schema_name: str | None = None
    table: str
    column: str
    values: list[str]


class SourceEntityResolution(ApiModel):
    """A name in the question resolved to an entity before the agent ran.

    ``method`` is ``normalised`` when a stored spelling has the mention's
    normalised form and ``embedding`` when the nearest stored name was close
    enough, ``score`` its cosine similarity. ``canonical_name`` is null for
    an entity with no name. ``spellings`` are those given to the agent as
    value anchors: only those of the database the question was asked of,
    when it names one; ``omitted`` counts the ones left out over the limit.
    """

    mention: str
    term_id: str
    term: str
    entity_id: str
    canonical_name: str | None = None
    method: str
    score: float
    spellings: list[SourceEntitySpelling] = Field(default_factory=list)
    omitted: int = 0


class SourcePassageItem(ApiModel):
    """A statement of a document an answer rests on: ``used_for`` is
    ``answer`` when the answer's text names it, ``query`` when the query was
    planned with it; ``state`` its review state."""

    kind: str
    id: str
    name: str | None = None
    state: str
    used_for: Literal["answer", "query"]


class SourcePassage(ApiModel):
    """A passage of a document an answer rests on (HWORKS-3942 plan D8).

    ``number`` is the citation's number in the answer's text, null for a
    passage only the query was planned with. ``quote`` is what the answer
    rests on, at most 300 characters, always the passage's own words as
    stored (with personal identifiers replaced), whatever the language of
    the answer: the sentences of the passage the answer points at, or else
    the sentence or two that share the most words with its statement; a
    turn stored before quotes were bounded has the passage's whole text. ``page`` is a PDF's 1-based page,
    ``sheet`` and ``cell_range`` a workbook's; ``origin`` ``text`` or
    ``scan`` (read by a vision model from a page without text).
    ``distance`` is the search's distance to the question for a passage
    found by meaning (``found_by`` ``meaning``): 0 for the question's own
    text and the larger the farther; null for one a statement of a document
    brought (``statement``).
    ``folder`` and ``name`` are the file's project-relative folder and name,
    and ``link`` the Hopsworks file browser's address of the file at its
    page (``/p/<project_id>/settings/fb/path/<folder>?file=<name>&page=<n>``),
    null when the project is not known.
    """

    number: int | None = None
    passage_id: str
    document_id: str
    name: str
    path: str
    folder: str
    page: int | None = None
    heading: str | None = None
    sheet: str | None = None
    cell_range: str | None = None
    quote: str
    distance: float | None = None
    origin: str
    found_by: str
    items: list[SourcePassageItem] = Field(default_factory=list)
    project_id: int | None = None
    link: str | None = None


class AnswerSources(ApiModel):
    """Where one answer came from and when.

    ``ontology_generation`` names the ontology the answer was read from: with
    the ontology in the graph store, the checkpoint id of the accepted
    generation the answering chat worker read; otherwise the graph checkpoint
    published when the question was asked; null when none is published.
    ``entity_resolutions`` are the names in the question resolved to entities
    before the agent ran; ``entity_resolution_skipped`` says why that lookup,
    or its part by embedding, did not run, null when it ran or had nothing to
    look up. ``passages`` are the passages of the system's documents the
    answer cites, in the order of their numbers, then those the query was
    planned with; empty for an answer that rests on no document and for a
    turn stored before documents were cited.
    """

    question: str
    ontology_generation: str | None = None
    semantic_query: SourceSemanticQuery | None = None
    models: SourceModels = Field(default_factory=SourceModels)
    entity_resolutions: list[SourceEntityResolution] = Field(default_factory=list)
    entity_resolution_skipped: str | None = None
    passages: list[SourcePassage] = Field(default_factory=list)
    started_at: datetime
    finished_at: datetime


# ---------------------------------------------------------------------------
# Entity resolution
# ---------------------------------------------------------------------------


class DocumentItemEnd(ApiModel):
    """A node a statement of a document is about: its label, id and name or
    text."""

    kind: str | None = None
    id: str | None = None
    name: str | None = None


class DocumentCitation(ApiModel):
    """Where a document states something: the document, the passage and the
    words of the passage that state it. ``page`` (a PDF's, 1-based),
    ``heading``, ``sheet``, ``cell_range`` and ``origin`` (``text`` or
    ``scan``) are the passage's, null when the passages feature group
    cannot give it; ``link`` opens the file in the Hopsworks file browser,
    at the page when it is known, as :class:`SourcePassage`'s does. For a
    caller whose role may not read the passages feature group (an
    Observer), ``passage_id``, ``quote`` and the passage's place are null
    and ``link`` opens the file."""

    document_id: str
    path: str | None = None
    passage_id: str | None = None
    quote: str | None = None
    page: int | None = None
    heading: str | None = None
    sheet: str | None = None
    cell_range: str | None = None
    origin: str | None = None
    link: str | None = None


class DocumentItem(ApiModel):
    """A statement a document made (HWORKS-3942): a node (``Term``,
    ``Acronym``, ``Role``, ``System``, ``Process``, ``Step``,
    ``BusinessRule``), a relationship (``IS_A``, ``PART_OF``,
    ``RELATED_TO``, ``PERFORMS``, ``USES``, ``ABOUT``, ``SAME_AS``) from
    ``source`` to ``target``, or an ``addition``: a definition and synonyms
    for a Term of the semantic layer, or a description for a table or a
    column, the ``target``. ``state`` is ``extracted`` until a person
    certifies or rejects it; ``source_lost`` says its document is gone.
    ``text`` is a Term's or acronym's description, an addition's text, or a
    relationship's cardinality. ``languages`` gives the language of each
    synonym that is a translation; ``codes`` the values that stand for a
    Term in a list of codes (``D`` for Delivered)."""

    kind: str
    id: str
    name: str | None = None
    state: Literal["extracted", "certified", "rejected"]
    decided_by: str | None = None
    decided_at: datetime | None = None
    source_lost: bool = False
    source: DocumentItemEnd | None = None
    target: DocumentItemEnd | None = None
    text: str | None = None
    synonyms: list[str] = Field(default_factory=list)
    languages: dict[str, str] = Field(default_factory=dict)
    codes: list[str] = Field(default_factory=list)
    documents: list[str] = Field(default_factory=list)
    citations: list[DocumentCitation] = Field(default_factory=list)


class DocumentGraphNode(ApiModel):
    """A node of what documents state (HWORKS-3942 plan D13): a
    ``Document``; a ``Term``, ``Role``, ``System`` or ``BusinessRule`` a
    document states; or a ``Term``, ``Table``, ``Column`` or ``Schema`` a
    statement adds to or ends at. ``source`` is a Term's, ``document`` when
    a document made it and ``semantic`` otherwise; ``state`` is that of the
    statement that made the node, null for one no document made; ``text`` a
    Term's definition, a rule's statement or a document's path; ``items``
    the statements about it, its own and what documents add to it."""

    id: str
    kind: str | None = None
    name: str
    text: str | None = None
    source: str | None = None
    #: A Term's: in the organisation's glossary (see :class:`TermListItem`).
    glossary: bool | None = None
    state: Literal["extracted", "certified", "rejected"] | None = None
    items: list[DocumentItem] = Field(default_factory=list)


class DocumentGraphLink(ApiModel):
    """A stated ``IS_A``, ``PART_OF``, ``RELATED_TO`` (with its ``name`` and
    ``cardinality`` when the document gives them), ``ABOUT`` or
    ``SAME_AS``, its statement as ``item``; or a ``CITES`` from a node to a
    document stating it or adding to it, ``item`` null."""

    id: str
    kind: str
    source: str
    target: str
    name: str | None = None
    cardinality: str | None = None
    state: Literal["extracted", "certified", "rejected"] | None = None
    item: DocumentItem | None = None


class DocumentGraph(ApiModel):
    """What documents state as a graph; empty without documents."""

    nodes: list[DocumentGraphNode] = Field(default_factory=list)
    links: list[DocumentGraphLink] = Field(default_factory=list)


class DocumentProcessActor(ApiModel):
    """A role that performs a step, or a system a step uses: its ``state``
    and the ``PERFORMS`` or ``USES`` statement that says so, ``via``."""

    id: str
    name: str | None = None
    state: Literal["extracted", "certified", "rejected"]
    via: DocumentItem


class DocumentProcessStep(ApiModel):
    """A step of a process, at its 1-based ``position``."""

    id: str
    position: int
    text: str | None = None
    state: Literal["extracted", "certified", "rejected"]
    item: DocumentItem
    roles: list[DocumentProcessActor] = Field(default_factory=list)
    systems: list[DocumentProcessActor] = Field(default_factory=list)
    #: The steps a ``NEXT`` leads to, none rejected.
    next: list[str] = Field(default_factory=list)


class DocumentProcess(ApiModel):
    """A process a document states, and its steps in order."""

    id: str
    name: str | None = None
    state: Literal["extracted", "certified", "rejected"]
    documents: list[str] = Field(default_factory=list)
    item: DocumentItem
    steps: list[DocumentProcessStep] = Field(default_factory=list)


class AppClassification(ApiModel):
    """What the app made of a documents entry whose kinds say ``auto``:
    ``waiting`` until a documents run lists a file under it and classifies
    it; ``classified`` with the system's fast model's ``kinds`` and
    ``reason``; ``unclassified`` when the model gave none, or no file could
    be read, with why in ``reason``: its files are read as ``other`` until
    an owner chooses their kinds. ``classified_at`` is when the run
    classified it. The model's own reason for one file may quote its text,
    so a caller who may not read the passages gets ``reason`` only when it
    counts the files read as each kind, or says why there are no kinds,
    and null otherwise."""

    state: str
    kinds: list[str] = Field(default_factory=list)
    reason: str | None = None
    classified_at: datetime | None = None

    @staticmethod
    def of(found: EntryKinds | None, *, reads_passages: bool) -> dict[str, Any]:
        """``found``, what an entry was classified as, ``None`` while it
        waits, as the app shows it to a caller who may, or may not, read
        the passages."""
        from auto_ontology.documents.classify import content_free_reason

        if found is None:
            return {"state": "waiting", "kinds": []}
        return {
            "state": "classified" if found.kinds else "unclassified",
            "kinds": list(found.read_as),
            "reason": found.reason if reads_passages else content_free_reason(found),
            "classified_at": found.classified_at,
        }


class DocumentSummary(ApiModel):
    """A document of the system: one the documents job read, or one the
    graph holds statements of (HWORKS-3942).

    ``kinds`` are what the next run reads it as: an owner's
    (``kinds_set_by`` names who), or its ``documents`` entry's as
    ``ontology.yaml`` has it now, or what the app classified an entry whose
    kinds say ``auto`` as (``app_classification``, set when no owner chose
    its kinds), or, when no entry covers it any more, what the last run
    read it as. ``status`` is ``read`` or
    ``failed`` with ``error``. ``pages`` is a PDF's page count (0 for other
    formats), of which ``pages_with_text`` have a text layer and the rest
    are ``pages_scanned``, ``pages_failed`` (a scan that failed) or
    ``pages_skipped``; the page counts, ``passages`` and ``read_at`` are
    null when the documents feature group cannot be read or the job has
    not read the document. ``scan_requested`` says a scan was asked for
    that the next run does. ``items`` counts its statements by state.
    ``state`` is ``indexed``, ``pending`` (its statements wait for a run
    to extract them), ``failed``, ``removing`` (the next run takes it
    out), ``deleting`` (an owner asked for its file to be deleted, which
    the next run does) or ``deleted`` (its file is deleted, and ``kept``
    says what stays of it: ``passages``, ``statements`` or both), null when
    the feature group cannot be read; ``delete_requested_by`` and ``_at``
    say who asked for the deletion and when, ``file_deleted_at`` when the
    file went; ``extracted_at`` and
    ``extraction_version`` say when and how its statements were extracted.
    ``link`` opens the file in the Hopsworks file browser, as a citation's
    does; null when the project is not known or the file is deleted.
    """

    id: str
    path: str
    name: str | None = None
    kinds: list[str] = Field(default_factory=list)
    kinds_set_by: str | None = None
    app_classification: AppClassification | None = None
    status: str | None = None
    error: str | None = None
    format: str | None = None
    pages: int | None = None
    pages_with_text: int | None = None
    pages_scanned: int | None = None
    pages_skipped: int | None = None
    pages_failed: int | None = None
    passages: int | None = None
    read_at: datetime | None = None
    scan_requested: bool = False
    scan_requested_by: str | None = None
    scan_requested_at: datetime | None = None
    items: dict[str, int] = Field(default_factory=dict)
    state: str | None = None
    delete_requested_by: str | None = None
    delete_requested_at: datetime | None = None
    file_deleted_at: datetime | None = None
    kept: list[str] | None = None
    extracted_at: datetime | None = None
    extraction_version: int | None = None
    link: str | None = None


class EntityColumn(ApiModel):
    """A catalog column whose values name entities of a Term.

    ``state`` is ``proposed``, ``certified`` or ``rejected``. ``proposed_by``
    is ``model`` or ``person``, and ``proposer`` the model's name or the
    member's username. ``decided_by`` and ``decided_at`` name the member who
    certified or rejected the link and when; for a link a person proposed
    they stay null until it is decided. ``pii`` is whether the column is
    tagged ``PII``: its values are resolved only while entity resolution of
    personal data is switched on.
    """

    column_id: str
    column_name: str
    data_type: str | None = None
    table_id: str
    table_name: str
    schema_name: str | None = None
    database_name: str
    term_id: str
    term_name: str
    state: Literal["proposed", "certified", "rejected"]
    proposed_by: Literal["model", "person"]
    proposer: str | None = None
    reason: str | None = None
    proposed_at: datetime | None = None
    decided_by: str | None = None
    decided_at: datetime | None = None
    pii: bool = False


class EntitySpelling(ApiModel):
    """One spelling of an entity in one column.

    ``source`` and ``source_version`` name where it is stored (the feature
    group the table is mounted as, or ``database.schema.table`` at version
    0) and, with ``column_name`` and ``raw_value``, are the key a split
    names. ``method`` is how it was matched: ``normalised``, ``rule``,
    ``embedding``, ``model`` or ``person``. ``decided_by`` is the member, or
    the resolve job's run, that decided it at ``decided_at``.
    """

    source: str
    source_version: int
    database_name: str
    schema_name: str | None = None
    table_name: str
    column_name: str
    raw_value: str
    method: str
    score: float
    pii: bool
    decided_by: str
    decided_at: datetime


class ResolvedEntity(ApiModel):
    """An entity of a Term with the spellings the caller may read.

    ``spellings`` are empty for a reader, who may not read a column's values,
    and so is ``name``, which is one of them or was given by a person.
    ``withheld`` counts the spellings left out, ``spelling_count`` all of
    them. A spelling of a column tagged ``PII`` is given like any other.
    """

    id: str
    name: str | None = None
    spellings: list[EntitySpelling] = Field(default_factory=list)
    spelling_count: int
    withheld: int


class SavedQueryRows(ApiModel):
    """The rows a suggestion's query returned when the caller ran it, and
    where they came from. ``saved_query`` is the name the question has as a
    saved query once certified."""

    semantic_project: str
    saved_query: str
    columns: list[str]
    rows: list[dict[str, Any]]
    #: The query has more rows than the response carries.
    truncated: bool
    sources: AnswerSources


class MetricDraft(ApiModel):
    """A metric drafted in chat for a question no metric answered (plan D43),
    as its asker sees it.

    ``state`` is ``pending_confirmation`` until the asker confirms with
    ``hash``, ``confirming`` while the definition is saved and compiled,
    then ``completed`` (served, the question answered), ``pending_promotion``
    (valid in a ``PINNED`` project, for a Data owner to promote) or
    ``failed`` with the semantic layer's ``message``. ``name`` is
    ``<dataset>.<metric>``, ``definition`` the ``knowledge:`` YAML that adds
    the metric to its dataset, which ``models/drafted/<name>.yml`` holds once
    confirmed, ``words`` the same in a sentence.
    """

    id: str
    name: str
    label: str
    hash: str
    words: str
    definition: str
    state: str
    message: str | None = None
    build_id: int | None = None


class MetricDraftAnswer(ApiModel):
    """A question answered through the semantic layer, as chat answers it:
    ``response`` in words, ``sql_code`` the SQL the semantic layer compiled, the rows
    as one JSON text in ``sql_response_from_db``, and ``semantic_query``;
    ``error`` instead when the question did not run."""

    response: str | None = None
    sql_code: str | None = None
    sql_columns: list[str] = Field(default_factory=list)
    sql_response_from_db: list[str] | None = None
    semantic_query: SourceSemanticQuery | None = None
    error: str | None = None


class MetricDraftState(ApiModel):
    """A drafted metric and, once it is served, the answer to its
    question."""

    draft: MetricDraft
    answer: MetricDraftAnswer | None = None


# ---------------------------------------------------------------------------
# The dashboard
# ---------------------------------------------------------------------------


class DashboardTileSource(ApiModel):
    """The chat answer a tile was saved from. ``available`` is true for the
    member who can still open the conversation: the one who owns it, while
    it exists. Only that member is given its ids; they are null to anyone
    else."""

    conversation_id: str | None = None
    message_id: str | None = None
    available: bool


class DashboardRefreshError(ApiModel):
    """Why the calling member's last refresh of a tile left their result as
    it was, and when."""

    message: str
    at: datetime


class DashboardTileResult(ApiModel):
    """What a tile's query returned when the calling member last ran it, as
    themselves: when, on which build of the semantic project, the rows (the
    first 1000 at most), their chart as a chat answer carries one (a chart
    or KPI spec of ``frontend/components/ResultChart``; null for a table),
    and the semantic query with its MetricFlow SQL, the SQL the semantic
    layer compiled and what it said of the run. No member is shown
    another's."""

    refreshed_at: datetime
    build: int | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    chart: dict[str, Any] | None = None
    semantic_query: SourceSemanticQuery


class DashboardTile(ApiModel):
    """A chat answer saved on the system's dashboard.

    ``kind`` is ``metric_query`` or ``listing`` and ``request`` the query a
    refresh runs again (``QueryRequest.record()``); ``charted`` says whether
    its rows are drawn as the answer's chart was. A tile is shared; its
    ``result`` is the calling member's own, null until they refresh it, in a
    listing asked for without results, and in the answer to a rename.
    ``refresh_error`` is set while that result is not current: the member's
    last refresh was refused by the served build, or failed.
    """

    id: str
    title: str
    kind: str
    request: dict[str, Any]
    charted: bool
    created_by: str
    created_at: datetime
    source: DashboardTileSource | None = None
    result: DashboardTileResult | None = None
    refresh_error: DashboardRefreshError | None = None


class DashboardLimits(ApiModel):
    """The most tiles the dashboard holds, the most rows a tile keeps, and
    how many of the dashboard's queries the app runs at once."""

    tiles: int
    rows: int
    refreshes: int


class Dashboard(ApiModel):
    """The system's one dashboard, its tiles oldest first."""

    tiles: list[DashboardTile]
    limits: DashboardLimits


# ---------------------------------------------------------------------------
# Exploration
# ---------------------------------------------------------------------------


class ForeignKeyRef(ApiModel):
    """One foreign-key column pair behind an exploration edge.

    ``source_column`` always names a column on the edge's ``source``. The
    sample values are rendered through ``stringify_sample_values`` before
    reaching this model, so the types a column stores arrive here as a plain
    string list.
    """

    source_column: str | None = None
    target_column: str | None = None
    source_sample_values: list[str] | None = None
    target_sample_values: list[str] | None = None


class ExplorationEdge(ApiModel):
    """Two tables connected by a foreign key. ``relationship_types`` names
    the relationship kind behind the edge (``FOREIGN_KEY``), for labeling
    the connection in the graph.
    """

    source: str
    target: str
    via_foreign_key: bool = False
    foreign_keys: list[ForeignKeyRef] = Field(default_factory=list)
    relationship_types: list[str] = Field(default_factory=list)


class DataGraphNode(ApiModel):
    """A table on the data-layer exploration graph.

    ``relationship_count`` is the table's degree over the whole accessible
    edge set, so it does not shrink when ``limit`` truncates the payload.
    """

    id: str
    name: str | None = None
    table_type: str | None = None
    database_id: str | None = None
    database_name: str | None = None
    schema_id: str | None = None
    schema_name: str | None = None
    description: str | None = None
    columns_count: int | None = None
    terms_count: int | None = None
    zones: list[ZoneChip] = Field(default_factory=list)
    relationship_count: int | None = None


class DataExplorationGraph(ApiModel):
    """``{nodes, links}`` for the data layer, in one response."""

    nodes: list[DataGraphNode] = Field(default_factory=list)
    links: list[ExplorationEdge] = Field(default_factory=list)


class GraphLink(ApiModel):
    """An undirected term↔term link (two terms sharing at least one table).

    ``relationship_types`` names the relationship kind(s)
    (``REPRESENTS``, ``HAS_ATTRIBUTE``, ``SEMANTIC_FK``) connecting either
    term to a table they share, for labeling the connection in the graph.
    """

    source: str
    target: str
    relationship_types: list[str] = Field(default_factory=list)


class SemanticGraphNode(ApiModel):
    """A term on the semantic-layer exploration graph."""

    id: str
    name: str | None = None
    description: str | None = None
    synonyms: list[str] = Field(default_factory=list)
    zones: list[ZoneChip] = Field(default_factory=list)
    relationship_count: int | None = None
    column_attributes_count: int | None = None
    #: In the organisation's glossary (see :class:`TermListItem`).
    glossary: bool | None = None


class SemanticExplorationGraph(ApiModel):
    """``{nodes, links}`` for the semantic layer, in one response."""

    nodes: list[SemanticGraphNode] = Field(default_factory=list)
    links: list[GraphLink] = Field(default_factory=list)


class TableExplorationTerm(TermSummary):
    """A Term linked to a table, with the relationship kind(s) reaching it.

    ``relationship_types`` names how this term connects to the table —
    ``REPRESENTS`` directly, and/or ``HAS_ATTRIBUTE``/``SEMANTIC_FK`` via one
    of its columns — the same way ``ExplorationEdge``/``GraphLink`` name
    theirs, so a client can label the connection the same way it would read
    in the graph itself.
    """

    relationship_types: list[str] = Field(default_factory=list)


class TableExplorationDetails(ApiModel):
    """The table-detail modal: one page of its Terms."""

    terms: list[TableExplorationTerm] = Field(default_factory=list)
    terms_total: int | None = None


class TermExplorationTable(ApiModel):
    """A Table linked to a term, with the relationship kind(s) reaching it.

    The reverse of ``TableExplorationTerm``: ``relationship_types`` names how
    this table connects to the term — ``REPRESENTS`` directly, and/or
    ``HAS_ATTRIBUTE``/``SEMANTIC_FK`` via one of its columns — so a client can
    label an expansion edge from either end the same way.
    """

    id: str
    name: str | None = None
    table_type: str | None = None
    database_id: str | None = None
    database_name: str | None = None
    schema_id: str | None = None
    schema_name: str | None = None
    relationship_types: list[str] = Field(default_factory=list)


class TermExplorationDetails(ApiModel):
    """One ordered page of Tables linked to a Term, for expanding it on the graph."""

    tables: list[TermExplorationTable] = Field(default_factory=list)
    tables_total: int | None = None


class ColumnExplorationAttribute(ApiModel):
    """The ColumnAttribute HAS_ATTRIBUTE/SEMANTIC_FK-linked to a Column, if any.

    `relationship_type` names the relationship kind
    (``HAS_ATTRIBUTE`` or ``SEMANTIC_FK``) actually connecting the Column
    to this ColumnAttribute — same rationale as `relationship_types` on
    `TermExplorationTable`/`ExplorationLink` — so a client can label the
    edge the same way it would read in the graph itself, distinguishing a
    plain attribute from an FK-shaped one (like `user_id`).
    """

    id: str
    name: str | None = None
    description: str | None = None
    relationship_type: str | None = None


class ColumnExplorationForeignKeyColumn(ApiModel):
    """The Column a Column's own outgoing FOREIGN_KEY edge points at, if any.

    Carries the target Column's own owning Table/Schema/Database ids/names
    (like `ExplorationLinkPathNode` does for a link-path hop) so a client
    can graft it onto the graph as a fully expandable Column node — see
    `expandColumnNode` in `ExplorationView.tsx`.
    """

    id: str
    name: str | None = None
    description: str | None = None
    data_type: str | None = None
    table_id: str | None = None
    table_name: str | None = None
    database_id: str | None = None
    database_name: str | None = None
    schema_id: str | None = None
    schema_name: str | None = None


class ColumnExplorationDetails(ApiModel):
    """A Column's own ColumnAttribute, outgoing FOREIGN_KEY target Column
    and incoming FOREIGN_KEY source Columns, for expanding it on the graph.

    `column_attribute`/`foreign_key_column` are `None` for a column with no
    ColumnAttribute/no outgoing FK; `referencing_columns` is empty when no
    other Column's own FK points at this one (the reverse of
    `foreign_key_column`); see `fetch_column_exploration_details`.
    """

    column_attribute: ColumnExplorationAttribute | None = None
    foreign_key_column: ColumnExplorationForeignKeyColumn | None = None
    referencing_columns: list[ColumnExplorationForeignKeyColumn] = Field(
        default_factory=list
    )


class ColumnAttributeExplorationColumn(ApiModel):
    """One Column HAS_ATTRIBUTE/SEMANTIC_FK-linked to a ColumnAttribute.

    Same shape as `ColumnExplorationForeignKeyColumn` — enough for a
    client to graft it on as a fully expandable Column node.
    `relationship_types` mirrors `TermExplorationTable.relationship_types`:
    a Column reaching the same attribute via more than one edge type
    collects both once grouped.
    """

    id: str
    name: str | None = None
    description: str | None = None
    data_type: str | None = None
    table_id: str | None = None
    table_name: str | None = None
    database_id: str | None = None
    database_name: str | None = None
    schema_id: str | None = None
    schema_name: str | None = None
    relationship_types: list[str] = Field(default_factory=list)


class ColumnAttributeExplorationDetails(ApiModel):
    """A ColumnAttribute's own owning Term and every linked Column, for
    expanding it on the graph.

    `term` is `None` only when the attribute has no owning Term (or it's
    out of scope). `columns` is one ordered page of *every* Column
    HAS_ATTRIBUTE/SEMANTIC_FK-linked to this attribute — not just the
    "primary" one whichever expansion grafted this attribute on already
    knew about — since a shared attribute (e.g. a common `user_id`-shaped
    one) can be linked from many Columns across many Tables at once. See
    `fetch_column_attribute_exploration_details`.
    """

    term: TermSummary | None = None
    columns: list[ColumnAttributeExplorationColumn] = Field(default_factory=list)
    columns_total: int = 0


class ExplorationLinkPathNode(ApiModel):
    """One Term/Table/Column/ColumnAttribute node along an `ExplorationLinkPathHop` chain.

    ``type`` matches the Exploration graph's own node kinds (``term``,
    ``table``, ``column``, ``columnAttribute``) so a client can graft/style
    this node exactly like any other of that type — see
    `fetch_semantic_link_path`. The catalog fields are only ever set for a
    ``table``/``column`` type node (see ``_enrich_catalog_path_nodes`` in
    ``auto_ontology/dal/attributes.py``) — the same ids a client needs to expand
    either one further, exactly like a Table/Column node grafted anywhere
    else in the app, so neither is a dead end just because it came from a
    link path instead. ``table_id``/``table_name`` are a ``column`` node's
    own owning Table, additionally.
    """

    id: str
    name: str | None = None
    type: str
    database_id: str | None = None
    database_name: str | None = None
    schema_id: str | None = None
    schema_name: str | None = None
    table_id: str | None = None
    table_name: str | None = None


class ExplorationLinkPathHop(ApiModel):
    """One relationship traversed along a term↔term path.

    ``relationship`` is the underlying type (``REPRESENTS``, ``CONTAINS``,
    ``HAS_ATTRIBUTE``, ``SEMANTIC_FK`` or ``PROPERTY_OF``).
    """

    relationship: str
    source: ExplorationLinkPathNode
    target: ExplorationLinkPathNode


class ExplorationLinkPath(ApiModel):
    """The real ordered hop chain connecting two Terms, e.g. Term1
    <-REPRESENTS- Table -CONTAINS-> Column -SEMANTIC_FK-> ColumnAttribute
    -PROPERTY_OF-> Term2 — see `fetch_semantic_link_path`. ``hops`` is
    ordered from the first term to the second; empty only for a stale/
    hand-crafted request naming two terms with no path connecting them.
    """

    hops: list[ExplorationLinkPathHop] = Field(default_factory=list)


class ExplorationRelatedNode(ApiModel):
    """One related node. The catalog path fields are data-layer only."""

    id: str
    name: str | None = None
    table_type: str | None = None
    database_id: str | None = None
    schema_id: str | None = None
    relationship_count: int | None = None


class ExplorationRelatedNodes(ApiModel):
    """One page of related nodes; ``total`` counts every related node."""

    nodes: list[ExplorationRelatedNode] = Field(default_factory=list)
    total: int | None = None


# ---------------------------------------------------------------------------
# Entity coverage
# ---------------------------------------------------------------------------


class EntityCoverageCandidate(ApiModel):
    """One retrieved semantic candidate, ranked by vector distance."""

    label: str | None = None
    attribute: str | None = None
    term: str | None = None
    id: str | None = None


class EntityCoverageResult(ApiModel):
    """A 0–1 coverage grade with the candidates it was graded from.

    ``uncovered_entities`` is only present when the flow was asked for it.
    """

    coverage: float
    candidates: list[EntityCoverageCandidate] = Field(default_factory=list)
    uncovered_entities: list[str] | None = None


# ---------------------------------------------------------------------------
# Semantic compilation
# ---------------------------------------------------------------------------


class SemanticCompilationRun(ApiModel):
    """A semantic compilation pass as the compile job records it.

    ``tables_done`` and ``tables_total`` count the tables of the database
    named in ``stage`` while it compiles, and are ``null`` in the stages that
    are not per table. ``outcome`` and ``finished_at`` are ``null`` until the
    pass ends, and stay so for a pass that was stopped or killed.
    """

    started_at: str
    stage: str | None = None
    tables_done: int | None = None
    tables_total: int | None = None
    outcome: Literal["succeeded", "failed"] | None = None
    finished_at: str | None = None


class SystemFileState(ApiModel):
    """How the app reads a file of the system directory that is replaced
    while it runs, ``ontology.yaml`` or ``system.yaml``, through the dataset
    API. ``current`` is false when the latest read failed or did not parse,
    ``error`` says why, and the app goes on with the version it read at
    ``read_at``, null for the one it read when it started."""

    path: str
    current: bool
    read_at: datetime | None = None
    error: str | None = None
