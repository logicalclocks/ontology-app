# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The relational schema of the operational tables: SQLAlchemy Core table
metadata, no ORM.

The ontology itself is in the relate store (:mod:`auto_ontology.store`, its
labels and steps in :mod:`auto_ontology.store.graph_schema`). RonDB keeps what
any member or job writes at any moment, outside the ontology's generations:
configurations, prompts, one row per chat conversation, the job lease, the
accepted history of the graph and of its vectors (``ontology_checkpoint``),
the description-suggestion cache, the compile history, the metrics drafted
in chat, an owner's requests of the documents, the dashboard's tiles, the
command chat's history, the schema steps, and the conversation transcript tables, which the fork does not
offer (plan D30) and keeps as they were. A chat's messages and the questions'
analytics are files (:mod:`auto_ontology.infra.chat_files`, plan D50), and so
is what a tile's query returned (:mod:`auto_ontology.infra.dashboard_files`).

The store is RonDB through the MySQL protocol. On Hopsworks the tables belong
to the ontology app and are created through the platform's app-tables API by
:mod:`auto_ontology.dal.migrations`, which reads :data:`METADATA`; this file is
the single source of truth for the schema.

**Table names carry the app's prefix.** Hopsworks requires every app table to
start with the app's table prefix (``app_<app>__``), so :func:`_name` prepends
``ONTOLOGY_TABLE_PREFIX``, read once at import. The Python names stay the
upstream ones: ``s.prompts`` is the table, ``s.prompts.name`` its prefixed
name, and raw SQL must use the latter.

**NDB shapes the column types.** A table that is the child of an ``ON DELETE
CASCADE`` foreign key cannot hold TEXT or BLOB columns (NDB error 21034), so on
those tables free text is a bounded ``VARCHAR`` that :class:`Bounded` truncates
on write. Rows stay under about 14,000 bytes counted from declared sizes, and
names are ``VARCHAR(191)`` so composite unique keys fit NDB's key length.
Tables use ``utf8mb4_bin``, so equality and ``LIKE`` are case-sensitive.

**Ids are string uuids**, generated in Python by :func:`new_id` because MySQL
has no ``RETURNING`` to hand a server-generated id back.
"""

from __future__ import annotations

import json
import os
from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Computed,
    Date,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.mysql import MEDIUMTEXT

from auto_ontology.dal.types import (
    Bounded,
    JSONList,
    JSONValue,
    UTCDateTime,
    new_id,
    utcnow,
)


#: The two terminal outcomes of a semantic compilation pass, for the check
#: constraint on :data:`semantic_compilation_history` below.
#:
#: Defined here rather than in ``auto_ontology.ingestion_service.history``, which writes
#: them: they are part of the column's definition, and the module that writes
#: the values importing them from the constraint that permits them is the only
#: arrangement in which the two cannot disagree.
RUN_SUCCEEDED = "succeeded"
RUN_FAILED = "failed"

#: Naming convention so constraints get stable, readable names that the
#: migration runner can find again. SQLAlchemy shortens a name past MySQL's 64
#: characters with a hash, which the table prefix makes common.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

METADATA = MetaData(naming_convention=NAMING_CONVENTION)

#: Hopsworks' table prefix for the ontology app, e.g. ``app_sales_ontology__``.
#: Empty in tests and local runs.
TABLE_PREFIX = os.environ.get("ONTOLOGY_TABLE_PREFIX", "")

#: String uuids, and the ids other tables store without a foreign key.
ID = String(64)
#: Names that sit in unique keys: 191 utf8mb4 characters keeps a three-name
#: composite key within NDB's key length.
NAME = String(191)
#: Short enumerations and type names.
SHORT = String(128)
#: Server-side default for creation timestamps.
_NOW = text("CURRENT_TIMESTAMP(6)")
#: ``info`` key naming the alteration step that adds a column or a constraint.
#: Such an item is declared here like any other, and left out of its table's
#: create step, whose text was recorded before it existed.
ADDED_BY = "added_by"
#: ``info`` key naming the alteration step that drops a constraint its table's
#: create step made. Such a constraint stays declared, since the create's text
#: keeps it.
DROPPED_BY = "dropped_by"


def _name(table: str) -> str:
    return TABLE_PREFIX + table


def _table(name: str, *items: object) -> Table:
    return Table(
        _name(name),
        METADATA,
        *items,
        mysql_engine="ndbcluster",
        mysql_charset="utf8mb4",
        mysql_collate="utf8mb4_bin",
    )


def _id() -> Column:
    return Column("id", ID, primary_key=True, default=new_id)


def _edited() -> tuple[Column, Column, Column, Column]:
    """When the row was inserted and when someone last edited it in the app.

    ``created`` is the database clock on insert. The migration adds the column
    without backfilling, so a row that already existed stays null rather than
    claiming it was created the day the column appeared.

    ``modified`` and ``modified_by`` stay null until a person saves an edit.
    Compilation rewrites descriptions on its own and does not count: the panel's
    Last Modified is that save. ``modified_by`` is a Hopsworks username, null
    when the request carried no identity, which the page reads as Auto Generated.
    """
    return (
        Column("created", UTCDateTime, nullable=True, server_default=_NOW),
        Column("modified", UTCDateTime, nullable=True),
        Column("created_by", ID, nullable=True),
        Column("modified_by", ID, nullable=True),
    )


# ---------------------------------------------------------------------------
# Conversation tier — Database -> Conversation turn
# ---------------------------------------------------------------------------

#: One question/answer exchange from a chat transcript.
#:
#: The grain is the *pair*, not the message, because the pair is the unit that
#: answers a question on its own: an assistant turn read without its prompt is
#: a paragraph with no subject, and retrieving one without the other puts the
#: model in exactly that position.
#:
#: Scoped by the id of the catalog database the transcript was ingested as,
#: which named a ``catalog_database`` row while the catalog was in RonDB. The
#: catalog moved to the relate store and this tier did not (plan D30): the fork
#: refuses it (:mod:`auto_ontology.conversations`), and the tables stay as
#: they were, empty on a new system.
#:
#: Two levels of ordering are kept rather than one. ``turn_index`` is unique
#: within the conversation and is what "the next thing said" means; a BEAM
#: transcript is split into sessions held days apart, and the gap between
#: ``session_index`` 1 and 2 is the difference between a correction and a
#: change of mind.
conversation = _table(
    "conversation",
    _id(),
    # The catalog database's id, with no foreign key: the turns hold long
    # text, which NDB refuses on the child of a cascading foreign key, and the
    # catalog is a graph now.
    Column("database_id", ID, nullable=False),
    # The transcript this pair came from. Not a foreign key: a conversation has
    # no attributes of its own that a row here does not already carry, and a
    # parent table holding only a name would be a join for nothing.
    Column("conversation_id", NAME, nullable=False),
    Column("turn_index", Integer, nullable=False),
    Column("session_index", Integer, nullable=True),
    Column("question", MEDIUMTEXT, nullable=False),
    Column("answer", MEDIUMTEXT, nullable=False),
    # What the speaker treated as "now". BEAM states it per turn, and without
    # it "next Tuesday" cannot be resolved to a date -- the transcript's own
    # ordering gives the sequence but never the calendar.
    Column("time_anchor", Bounded(255), nullable=True),
    # Also the index for reading a conversation back in order, the common
    # query: the semantic pass walks a transcript start to finish, and
    # retrieval widens a hit to its neighbours. The constraint is backed by a
    # unique index on these columns, so a second index would only double the
    # cost of every write.
    UniqueConstraint(
        "database_id",
        "conversation_id",
        "turn_index",
        name="uq_conversation_database_conversation_turn",
    ),
)

# ---------------------------------------------------------------------------
# Conversation semantic tier — one transcript's graph
# ---------------------------------------------------------------------------

#: What a node *is*, on the axis the benchmark's abilities run along.
#:
#: Multi-valued on the row, because a node is honestly more than one of these at
#: once: a deadline is an ``event`` (it has a date) and a ``state`` (it moved),
#: and forcing a single label means picking which question it is allowed to
#: answer. The ``type`` column carries the other axis -- ``Person``,
#: ``Technology``, ``Timestamp`` -- which is open vocabulary and names the
#: domain rather than the use.
#:
#: ``object`` is the kind of a thing that asserts nothing. ``Redis`` is not a
#: fact; "the project is built with Redis" is the fact, and that is an edge.
#: Having an explicit kind for things rather than an empty list keeps the column
#: non-empty, which makes "every node of this sort" a containment test instead
#: of a null check.
#:
#: The rest are reverse-engineered from what a transcript gets asked:
#:
#: ``fact``
#:     Asserted once and stable. The endpoint a project targets.
#: ``preference``
#:     A standing constraint on how the speaker wants things done, which should
#:     still apply to a question asked later.
#: ``event``
#:     Something that happened, with a date. Ordering and interval questions are
#:     answered from these and they are useless undated.
#: ``state``
#:     The current value of something that moves, with the previous value still
#:     in the transcript. That is the difference between retrieving a quota and
#:     retrieving the wrong quota.
#: ``request``
#:     Something the speaker asked for help with, as against something the
#:     project has. Without it the only box "I want to display friendly
#:     messages for 404 and 400" fits is ``fact``, which stores it as a
#:     description of the app and drops the wanting; a question counting what
#:     the speaker raised then has every feature to choose from and no set to
#:     count. Distinct from ``preference``, which is standing and applies to a
#:     later answer, and from ``target``, which wants a value rather than work.
CONVERSATION_NODE_KINDS = (
    "object",
    "fact",
    "preference",
    "event",
    "state",
    "target",
    "proposed",
    "request",
)

#: The node type of a bare date. A leaf by construction: a date is something
#: other nodes point at and never something that points. Keeping dates as nodes
#: rather than as strings inside a sentence is what turns "how many days between
#: X and Y" from reading comprehension into subtraction.
CONVERSATION_NODE_TIMESTAMP = "Timestamp"

#: The node type of the transcript's own root subject, one per conversation.
CONVERSATION_NODE_SUBJECT = "Subject"

#: The two layers of the graph, carried on every edge.
#:
#: ``knowledge`` is the domain relation an entity-relationship extraction
#: produces: ``builds``, ``built_with``, ``has_component``, ``ends_at``. Its
#: ``role`` is open vocabulary, and has to be -- the relation name *is* the
#: content of the edge, and collapsing ``built_with`` and ``deployed_to`` into
#: ``related_to`` throws away exactly what made it worth extracting.
#:
#: ``semantic`` is the layer above it: not how two things stand in the world,
#: but how two *statements* stand to each other. Its ``role`` is closed, because
#: that is a question with four answers rather than as many as the domain has
#: verbs.
CONVERSATION_EDGE_TYPES = ("knowledge", "semantic")

#: The closed half of ``role``: how two statements of one transcript relate.
#:
#: Chosen against what the questions need rather than what a transcript
#: contains. A plain "related" edge is cheap to extract and answers nothing: the
#: costly failures are reading a superseded value as current and reading two
#: statements of one thing as a contradiction, and those need the direction.
#:
#: ``supersedes`` and ``contradicts`` both join two statements that disagree and
#: are kept apart because the right answer differs. A superseded value has one
#: answer, the later one. A contradiction has no later one -- the speaker said
#: both and never resolved it -- and the answer is to say so.
#:
#: ``unrelated`` is a verdict, not a relation. Candidates come from vector
#: proximity, which cannot tell a superseded value from an unrelated one --
#: "the cap is 3,000" and "the cap is 4,800" embed about as close as "coverage
#: is 71%" and "coverage is 84%" -- so it is reached often, and storing it is what
#: stops the next pass paying to reach it again.
CONVERSATION_SEMANTIC_ROLES = (
    "supersedes",
    "contradicts",
    "precedes",
    "refines",
    "unrelated",
)

#: Nodes of one transcript's graph: things, and the statements made about them.
#:
#: One table rather than an entity table and a statement table, because the
#: edges have to join across the two and SQL cannot point one foreign key at
#: two tables. That constraint turned out to be a feature: a ``semantic`` edge
#: between a thing and a statement about a different thing is expressible here
#: and is not in the split schema.
#:
#: Identity is the normalised name, not the id the extractor made up. A model
#: reading window 3 and window 40 writes "Shipping Rates API" both times when asked
#: to, and ``uq_conversation_node_name`` is what makes the second one land on
#: the first one's row instead of beside it.
#:
#: ``turn_indexes`` holds the provenance: the chunks a model read and cited for
#: this node. An array on the row rather than a link table, which is what makes
#: retrieval one indexed lookup -- node vectors come back from pgvector and the
#: turns they point at are already on the row. Turn *indexes*, not row ids,
#: because the index is what the extractor cites, what the time anchors are
#: expressed in, and what ``conversation.store.fetch_turns`` takes as a span.
conversation_node = _table(
    "conversation_node",
    _id(),
    # Not a foreign key, for the reason `conversation.database_id` is not.
    Column("database_id", ID, nullable=False),
    # Which transcript. Matches `conversation.conversation_id` and is not a
    # foreign key for the same reason that column is not: there is no
    # conversation entity table, only turns carrying the id.
    Column("conversation_id", NAME, nullable=False),
    Column("name", Text, nullable=False),
    # Lowercased, punctuation-stripped `name`. Stored rather than computed in
    # the unique index because the normalisation is Python's, not the
    # database's, and the two must not be allowed to disagree.
    Column("normalized_name", Text, nullable=False),
    # A name has no length limit and a key does, so uniqueness is enforced on
    # a stored md5 of the normalised name, as `sql_query` does for its text.
    Column(
        "name_hash",
        String(32),
        Computed("md5(normalized_name)", persisted=True),
        nullable=False,
    ),
    # Open vocabulary, the extractor's own word: Person, Project, Technology,
    # Metric, Timestamp, Platform.
    Column("type", Bounded(191), nullable=False),
    Column("kinds", JSONList(255), nullable=False),
    Column("description", Text, nullable=True),
    # The property this node states, normalised, and the value it states.
    #
    # These are what make `supersedes` and `contradicts` derivable instead of
    # adjudicated. Two nodes attached to one subject with one `attribute_key`
    # and different `value`s are, by construction, two readings of one quantity
    # -- no model has to be asked whether "the cap is 3,000" and "the cap is
    # 4,800" are about the same thing. Which is current is then a question about
    # their turn numbers, which is also not a judgement call.
    #
    # Separate from `name` because `name` is what a reader sees and drifts
    # between windows ("Daily cap" / "API daily label cap"); the key is
    # machine-facing and normalised so the two collapse.
    Column("attribute_key", Text, nullable=True),
    Column("value", Text, nullable=True),
    Column("turn_indexes", JSONList(), nullable=True),
    # A quote the extractor copied from one of those turns, kept because it is
    # the one piece of attribution that cannot be wrong -- a cited turn index
    # can be a hallucination, a verbatim string that appears in the turn cannot.
    Column("evidence", Text, nullable=True),
    # What the speaker treated as "now" when this was said, copied from the
    # earliest turn cited.
    Column("time_anchor", Bounded(255), nullable=True),
    # When the event this node describes actually *happened*.
    #
    # Distinct from `time_anchor`, and the distinction cost a wrong answer
    # before it existed: the anchor is when the speaker was talking, so an April
    # turn recalling a March event anchors to April. Ordering by the anchor
    # orders the telling, not the events. This column is parsed out of what the
    # extractor read in the sentence itself, and ordering by it is a sort rather
    # than a model call.
    Column("occurred_on", Date, nullable=True),
    *_edited(),
    CheckConstraint(
        "JSON_LENGTH(kinds) >= 1 AND JSON_CONTAINS('{}', kinds)".format(
            json.dumps(list(CONVERSATION_NODE_KINDS))
        ),
        name="kinds_value",
    ),
    # Its leading columns are also the index for "the nodes of one transcript".
    # Reaching every node of one kind is a scan of those: NDB has no index
    # over the members of a JSON list.
    UniqueConstraint(
        "database_id",
        "conversation_id",
        "name_hash",
        name="uq_conversation_node_name",
    ),
)

#: Every edge of the graph, both layers, in one table.
#:
#: ``type`` says which layer and ``role`` says which relation within it. One
#: table because the layers share endpoints and a reader wants them together:
#: the knowledge edges say what the things are to each other, the semantic edges
#: say which of the statements about them still holds, and answering a question
#: usually needs both.
#:
#: Directed, and the direction is load-bearing: ``supersedes`` means source
#: replaces target, ``precedes`` means source happened first, ``builds`` means
#: source is the builder. A reader that ignores it inverts the answer.
conversation_edge = _table(
    "conversation_edge",
    # Neither end is a foreign key: the edge holds long text, which NDB refuses
    # on the child of a cascading foreign key. Whatever deletes a node deletes
    # its edges first (`auto_ontology.conversations.semantic.store`).
    Column("source_id", ID, primary_key=True),
    Column("target_id", ID, primary_key=True),
    Column("type", String(32), nullable=False, primary_key=True),
    Column("role", Bounded(191), nullable=False, primary_key=True),
    # The edge as a sentence. Rendered once, at write time, so that every
    # reader of this row gets the same wording -- the document pipeline learned
    # this the expensive way, by having three callers render relations
    # separately until one of them printed the role raw and told the model
    # nothing.
    Column("statement", Text, nullable=True),
    # Which turns asserted the edge, and a quote from one of them. An
    # entity-relationship extraction normally keeps neither, and then a reader
    # that doubts an edge has nothing to check it against.
    Column("turn_indexes", JSONList(), nullable=True),
    Column("evidence", Text, nullable=True),
    Column("reason", Text, nullable=True),
    # Whether this came from comparing fields or from a model call. Kept
    # because the two have different failure modes and a reader auditing a
    # surprising edge needs to know which one to doubt.
    Column("derived", Boolean, nullable=False, server_default=text("false")),
    # What proposed the pair, not what decided it. Kept so the candidate
    # threshold can be re-tuned against its own recall.
    Column("distance", SHORT, nullable=True),
    CheckConstraint(
        f"type IN ({', '.join(repr(t) for t in CONVERSATION_EDGE_TYPES)})",
        name="type_value",
    ),
    # Only the semantic half is closed. A knowledge role is whatever verb the
    # transcript used, and constraining it would mean rejecting a correct edge
    # for using a word this file had not thought of.
    CheckConstraint(
        "type <> 'semantic' OR `role` IN "
        f"({', '.join(repr(r) for r in CONVERSATION_SEMANTIC_ROLES)})",
        name="semantic_role_value",
    ),
    # Reading every edge of the nodes a search matched is the query-time
    # question, and it asks from both sides. The primary key leads with
    # `source_id`.
    Index("ix_conversation_edge_target", "target_id"),
    Index("ix_conversation_edge_type", "type"),
)


# ---------------------------------------------------------------------------
# Values of the ontology's properties
# ---------------------------------------------------------------------------
#
# The ontology is in the relate store (auto_ontology.store.graph_schema); these
# are the values some of its properties take, kept here where the RonDB tables
# that held them declared them, for the modules that write and read them.

#: Where a NAMES link stands. Compilation's model proposes one; only a person
#: certifies or rejects it, and entity resolution reads certified links only.
NAMES_PROPOSED = "proposed"
NAMES_CERTIFIED = "certified"
NAMES_REJECTED = "rejected"
NAMES_STATES = (NAMES_PROPOSED, NAMES_CERTIFIED, NAMES_REJECTED)
#: Who proposed a NAMES link.
NAMES_BY_MODEL = "model"
NAMES_BY_PERSON = "person"


#: Who wrote a custom analysis: a person, or the ontology's suggestion step,
#: which writes the question as a semantic-layer query (``structured_query``)
#: and no SQL.
ANALYSIS_BY_PERSON = "person"
ANALYSIS_SUGGESTED = "suggested"
#: Where a custom analysis stands. A person's analysis is ``certified``; a
#: suggested one starts ``suggested`` and a member certifies or rejects it.
ANALYSIS_STATE_SUGGESTED = "suggested"
ANALYSIS_STATE_CERTIFIED = "certified"
ANALYSIS_STATE_REJECTED = "rejected"


class GroupRole(StrEnum):
    """The two roles an account and a group share. A group does not invent a third."""

    ADMIN = "admin"
    VIEWER = "viewer"


#: The only roles a group can carry.
GROUP_ROLE_ADMIN = GroupRole.ADMIN
GROUP_ROLE_VIEWER = GroupRole.VIEWER


# ---------------------------------------------------------------------------
# Service bookkeeping
# ---------------------------------------------------------------------------

# One row per semantic compilation pass, written by the ingestion service (see
# `auto_ontology.ingestion_service.history`) and read back by the settings page.

semantic_compilation_history = _table(
    "semantic_compilation_history",
    # An auto-increment integer, unlike the string uuids everywhere else here: rows are appended
    # in time order by one writer and read back "most recent first", which an
    # ascending integer answers directly.
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("started_at", UTCDateTime, nullable=False),
    # NULL until the pass reaches a terminal outcome -- which it never does if
    # it was stopped, disabled mid-run, or killed. See `history.py` on why an
    # unfinished pass is left this way rather than given an "aborted" status.
    Column("finished_at", UTCDateTime, nullable=True),
    Column("status", SHORT, nullable=True),
    # Where a running pass is, for the settings page: Hopsworks reports a job's
    # progress from its pod state only, so the job writes its own here.
    Column("stage", SHORT, nullable=True),
    Column("tables_done", Integer, nullable=True),
    Column("tables_total", Integer, nullable=True),
    CheckConstraint(
        f"status IS NULL OR status IN ('{RUN_SUCCEEDED}', '{RUN_FAILED}')",
        name="status_value",
    ),
)


# ---------------------------------------------------------------------------
# Chat and settings (owned by Prisma upstream)
# ---------------------------------------------------------------------------

# One small row per conversation: who owns it, its title and its times, which
# answers the conversation list and the ownership check. Its messages are
# files, and so are the questions' analytics (auto_ontology.infra.chat_files,
# plan D50): they grow with use and an answer keeps its result rows.
conversations = _table(
    "conversations",
    _id(),
    # A Hopsworks username: a conversation belongs to the member who started it.
    Column("user_id", ID, nullable=False),
    Column("title", String(255), nullable=False, server_default=""),
    Column("created_at", UTCDateTime, nullable=False, server_default=_NOW),
    Column(
        "updated_at", UTCDateTime, nullable=False, server_default=_NOW, onupdate=utcnow
    ),
)

prompts = _table(
    "prompts",
    _id(),
    Column("content", Text, nullable=False, default=""),
)

configurations = _table(
    "configurations",
    Column("key", NAME, primary_key=True),
    Column("value", Text, nullable=False),
    Column(
        "updated_at", UTCDateTime, nullable=False, server_default=_NOW, onupdate=utcnow
    ),
)

# Pipeline jobs take a lease before they touch the catalog, so a scheduled run
# and one started from the app never overlap. A lease nobody renews expires.
# `expires_at` is written and compared with the database's UTC clock only
# (auto_ontology.store.lease), never a pod's.
job_lease = _table(
    "job_lease",
    Column("name", SHORT, primary_key=True),
    Column("holder", String(255), nullable=False),
    Column("expires_at", UTCDateTime, nullable=False),
    # New on every acquisition, so two acquisitions under one holder
    # description are still two leases. Null on a row an older build wrote.
    Column("token", ID, nullable=True, info={ADDED_BY: "alter:job_lease:token"}),
)

# The accepted history of the relate stores (auto_ontology.store.history): one
# row per checkpoint id, which outlives the checkpoint's directory. The head of
# a store is its accepted row with the highest (epoch, generation). The unique
# key is the last line of defence behind the lease: two writers can never both
# hold the same generation.
CHECKPOINT_STATES = ("uploading", "accepted", "abandoned", "retired", "lost")

ontology_checkpoint = _table(
    "ontology_checkpoint",
    Column("id", ID, primary_key=True),
    Column("store", SHORT, nullable=False),
    Column("state", SHORT, nullable=False),
    # Raised by a restore, so a reader can tell a restored generation from a
    # later one of the lineage it replaced.
    Column("epoch", Integer, nullable=False),
    # Null until accepted. Generation 0 is the "not initialised" row.
    Column("generation", BigInteger, nullable=True),
    Column("parent_id", ID, nullable=True),
    Column("operation_id", Bounded(255), nullable=True),
    Column("publisher", Bounded(255), nullable=True),
    Column("lease_token", ID, nullable=True),
    Column("registered_at", UTCDateTime, nullable=False),
    Column("accepted_at", UTCDateTime, nullable=True),
    Column("node_count", BigInteger, nullable=True),
    Column("relationship_count", BigInteger, nullable=True),
    Column("counts", JSONValue(), nullable=True),
    # sha256 of the checkpoint's publication manifest, in hex.
    Column("manifest_digest", String(64), nullable=True),
    # Where a restored generation came from.
    Column("origin", Bounded(1024), nullable=True),
    CheckConstraint(
        "state IN ({})".format(", ".join(f"'{state}'" for state in CHECKPOINT_STATES)),
        name="state_value",
    ),
    UniqueConstraint("store", "generation", name="uq_ontology_checkpoint_generation"),
)

# A metric drafted in chat for a question no metric answers (plan D43): what
# the asker is shown and confirms, and where its confirmation stands. Who
# asked and the question stay here, out of the graph and out of the semantic
# project, which every member reads (plan D41). `definition_hash` is the
# sha256 of `definition`, which is also the ETag of the definition file once
# saved.
METRIC_DRAFT_PENDING = "pending_confirmation"
METRIC_DRAFT_CONFIRMING = "confirming"
METRIC_DRAFT_COMPLETED = "completed"
METRIC_DRAFT_PROMOTION = "pending_promotion"
METRIC_DRAFT_FAILED = "failed"
METRIC_DRAFT_STATES = (
    METRIC_DRAFT_PENDING,
    METRIC_DRAFT_CONFIRMING,
    METRIC_DRAFT_COMPLETED,
    METRIC_DRAFT_PROMOTION,
    METRIC_DRAFT_FAILED,
)
#: The alteration that adds ``saved_at`` to ``metric_drafts``.
METRIC_DRAFT_SAVED_STEP = "alter:metric_drafts:saved_at"

metric_drafts = _table(
    "metric_drafts",
    _id(),
    # A Hopsworks username: only the asker confirms.
    Column("asker", ID, nullable=False),
    Column("conversation_id", ID, nullable=True),
    Column("name", NAME, nullable=False),
    Column("definition", Text, nullable=False),
    Column("definition_hash", String(64), nullable=False),
    Column("words", Text, nullable=False),
    Column("question", Text, nullable=False),
    # The semantic query the draft is for, run once the metric is served.
    Column("query", JSONValue(), nullable=False),
    Column("state", SHORT, nullable=False),
    # Why the confirmation failed, or what it waits for.
    Column("message", Text, nullable=True),
    Column("build_id", BigInteger, nullable=True),
    # When a confirmation of the draft saved its definition file. Another
    # draft of the same name and definition saves the same file, so only a
    # confirmation that recorded its save deletes it again.
    Column(
        "saved_at", UTCDateTime, nullable=True, info={ADDED_BY: METRIC_DRAFT_SAVED_STEP}
    ),
    Column("created_at", UTCDateTime, nullable=False, server_default=_NOW),
    Column(
        "updated_at", UTCDateTime, nullable=False, server_default=_NOW, onupdate=utcnow
    ),
    CheckConstraint(
        "state IN ({})".format(
            ", ".join(f"'{state}'" for state in METRIC_DRAFT_STATES)
        ),
        name="state_value",
    ),
)

#: The alteration that adds the columns of a file's deletion to
#: ``document_requests``.
DOCUMENT_DELETE_STEP = "alter:document_requests:delete"
#: The alteration that adds the confirmed file's inode id and the hold of a
#: deletion being asked to ``document_requests``.
DOCUMENT_DELETE_FILE_STEP = "alter:document_requests:delete_file"
#: The alteration that adds what a pending deletion asks to
#: ``document_requests``.
DOCUMENT_DELETE_PENDING_STEP = "alter:document_requests:delete_pending"

# What an owner asked of one document of the system (HWORKS-3942 plan D11,
# D12), which its documents job reads on its next run: a scan of its pages
# without text, kept until no page is due, and the kinds it is read as,
# which replace its entry's until changed again. Keyed by the document id,
# the 32-hex key of its project-relative path.
#
# And the deletion of its file (HWORKS-4183): who asked for it and when,
# what of the document stays in the system without its file
# (``delete_keeps``, of ``passages`` and ``statements``), the HopsFS inode id
# of the file at the path when it was asked (``delete_file_id``, null when
# no file was there and in a row written before the column), which alone
# the job deletes, and when the job deleted the file. A row whose file is
# deleted is what keeps the later runs from taking out what stays, so it
# lasts while anything does. ``delete_hold`` (its token), ``delete_held_at``,
# ``delete_hold_by``, ``delete_hold_keeps`` and ``delete_hold_file_id`` are a
# deletion the app is asking, written before it updates ontology.yaml: what
# the request becomes once completed, which the job does not see until
# then. The keep list is a short VARCHAR, as no column added here is TEXT.
document_requests = _table(
    "document_requests",
    Column("document_id", String(32), primary_key=True),
    Column("path", Text, nullable=False),
    Column("scan", Boolean, nullable=False, server_default=text("false")),
    Column("scan_requested_by", ID, nullable=True),
    Column("scan_requested_at", UTCDateTime, nullable=True),
    Column("kinds", JSONList(), nullable=True),
    Column("kinds_set_by", ID, nullable=True),
    Column("kinds_set_at", UTCDateTime, nullable=True),
    Column(
        "updated_at", UTCDateTime, nullable=False, server_default=_NOW, onupdate=utcnow
    ),
    Column(
        "delete_requested_by", ID, nullable=True, info={ADDED_BY: DOCUMENT_DELETE_STEP}
    ),
    Column(
        "delete_requested_at",
        UTCDateTime,
        nullable=True,
        info={ADDED_BY: DOCUMENT_DELETE_STEP},
    ),
    Column(
        "delete_keeps", JSONList(), nullable=True, info={ADDED_BY: DOCUMENT_DELETE_STEP}
    ),
    Column(
        "file_deleted_at",
        UTCDateTime,
        nullable=True,
        info={ADDED_BY: DOCUMENT_DELETE_STEP},
    ),
    Column(
        "delete_file_id",
        BigInteger,
        nullable=True,
        info={ADDED_BY: DOCUMENT_DELETE_FILE_STEP},
    ),
    Column(
        "delete_hold",
        String(32),
        nullable=True,
        info={ADDED_BY: DOCUMENT_DELETE_FILE_STEP},
    ),
    Column(
        "delete_held_at",
        UTCDateTime,
        nullable=True,
        info={ADDED_BY: DOCUMENT_DELETE_FILE_STEP},
    ),
    Column(
        "delete_hold_by",
        ID,
        nullable=True,
        info={ADDED_BY: DOCUMENT_DELETE_PENDING_STEP},
    ),
    Column(
        "delete_hold_keeps",
        JSONList(64),
        nullable=True,
        info={ADDED_BY: DOCUMENT_DELETE_PENDING_STEP},
    ),
    Column(
        "delete_hold_file_id",
        BigInteger,
        nullable=True,
        info={ADDED_BY: DOCUMENT_DELETE_PENDING_STEP},
    ),
)

# What the app made of a documents entry whose kinds say ``auto``: the kinds
# the system's fast model answered for it on the first documents run that
# listed a file under it, with the model's reason, or no kinds and why when
# it gave none, which has the entry read as ``other``. Written once, so a
# later run asks no model again. Keyed by the 32-hex key of the entry's
# project-relative path, which ontology.yaml lists once.
document_entry_kinds = _table(
    "document_entry_kinds",
    Column("entry_id", String(32), primary_key=True),
    Column("path", Text, nullable=False),
    Column("kinds", JSONList(), nullable=True),
    Column("reason", Bounded(255), nullable=False),
    Column("classified_at", UTCDateTime, nullable=False),
)

# The tiles of the system's one dashboard: chat answers that ran a query of
# the semantic layer, saved by the members who may chat and shared between
# them. A row is what a tile is; what its query returned is each member's
# own file (auto_ontology.infra.dashboard_files), since a result holds data
# that member may read.
dashboard_tiles = _table(
    "dashboard_tiles",
    _id(),
    # The question the answer was given to, until a member renames the tile.
    Column("title", Bounded(255), nullable=False),
    # `metric_query` or `listing`, as the answer's semantic query was.
    Column("kind", SHORT, nullable=False),
    # The request of the answer's semantic query (QueryRequest.record()),
    # which a refresh runs again.
    Column("query", JSONValue(), nullable=False),
    # How the rows are charted: the fields of a PlotRecommendation
    # (auto_ontology.retrieval.visualization), null for a table.
    Column("chart", JSONValue(), nullable=True),
    # The conversation and the answer's message it was saved from. No foreign
    # key: a conversation is deleted without its tiles.
    Column("conversation_id", ID, nullable=True),
    Column("message_id", ID, nullable=True),
    # A Hopsworks username.
    Column("created_by", ID, nullable=False),
    Column("created_at", UTCDateTime, nullable=False, server_default=_NOW),
    # Null in every row the app writes, and never read: a result and why a
    # refresh kept it are each member's own, in the dashboard files.
    Column("result_file", ID, nullable=True),
    Column("refresh_error", Text, nullable=True),
    Column("refresh_failed_at", UTCDateTime, nullable=True),
)

#: What became of a command of the Taxonomy and Processes views' chat:
#: ``proposed`` while its preview waits for Apply or Cancel, ``applying``
#: from the moment its write is made until it is accepted or fails,
#: ``refused`` when it planned nothing or an apply refused it, ``stale`` when
#: an object it read changed before the apply, ``expired`` when its preview
#: was no longer held.
COMMAND_STATES = (
    "proposed",
    "applied",
    "cancelled",
    "refused",
    "stale",
    "expired",
    "applying",
)
#: The alteration that added ``applying`` and the apply's operation id.
COMMAND_APPLYING_STEP = "alter:command_history:applying"


def _state_in(states: tuple[str, ...]) -> str:
    return "state IN ({})".format(", ".join(f"'{state}'" for state in states))


# The command chat of the Taxonomy and Processes views
# (auto_ontology.dal.command_history): one row per command a member gave in
# one view of one system, with the chat's answer, the summaries of the
# operations its preview showed and what became of it. Only what a preview
# shows, names, counts, states and the text the member gave, never a value
# of the data. A member's view keeps its newest 200 rows. No foreign key, so
# the long text is TEXT, stored beside the row.
command_history = _table(
    "command_history",
    _id(),
    # A Hopsworks username. `member` and `system` are reserved words in MySQL 8.
    Column("username", ID, nullable=False),
    Column("system_slug", SHORT, nullable=False),
    Column("tab", String(16), nullable=False),
    Column("command", Text, nullable=False),
    Column("answer", MEDIUMTEXT, nullable=False),
    # [{op, summary, count}] of the preview; null when it planned nothing.
    Column("operations", JSONValue(medium=True), nullable=True),
    Column("objects", Integer, nullable=False, server_default=text("0")),
    # The id the app holds the preview under while it is proposed
    # (auto_ontology.server.commands.previews), which Apply and Cancel name.
    Column("preview", ID, nullable=True),
    Column("state", SHORT, nullable=False),
    # The generation of the graph the apply was published in.
    Column("generation", BigInteger, nullable=True),
    # {done, skipped} of an apply.
    Column("outcome", JSONValue(medium=True), nullable=True),
    # Why it was refused, stale or expired, as the member was told.
    Column("reason", Text, nullable=True),
    # Written by the app, to the microsecond, which orders a thread.
    Column("created_at", UTCDateTime, nullable=False),
    Column("decided_at", UTCDateTime, nullable=True),
    # The graph write of the apply, from the moment it is applying: the
    # operation id the history of the graph accepts a generation with
    # (ontology_checkpoint.operation_id).
    Column("operation_id", ID, nullable=True, info={ADDED_BY: COMMAND_APPLYING_STEP}),
    # The create step's check, without applying.
    CheckConstraint(
        _state_in(COMMAND_STATES[:-1]),
        name="state_value",
        info={DROPPED_BY: COMMAND_APPLYING_STEP},
    ),
    CheckConstraint(
        _state_in(COMMAND_STATES),
        name="states",
        info={ADDED_BY: COMMAND_APPLYING_STEP},
    ),
    Index("ix_command_history_thread", "username", "system_slug", "tab", "created_at"),
    Index("ix_command_history_preview", "preview"),
)

# One row per thread of command_history, a member's view of a system, which
# every transaction that adds entries to the thread or deletes them locks
# first (SELECT ... FOR UPDATE): two commands recorded at once would each
# count the thread without the other's entry, and keep 201.
command_thread = _table(
    "command_thread",
    Column("username", ID, primary_key=True),
    Column("system_slug", SHORT, primary_key=True),
    Column("tab", String(16), primary_key=True),
)

# The source of truth for which migration steps have landed; see
# auto_ontology.dal.migrations.
schema_version = _table(
    "schema_version",
    Column("step", NAME, primary_key=True),
    Column("applied_at", UTCDateTime, nullable=False, server_default=_NOW),
)

# ---------------------------------------------------------------------------
# Indexes for the read paths
# ---------------------------------------------------------------------------

Index("ix_conversations_user_id", conversations.c.user_id)
Index(
    "ix_ontology_checkpoint_store_state",
    ontology_checkpoint.c.store,
    ontology_checkpoint.c.state,
)

__all__ = [
    "ADDED_BY",
    "ANALYSIS_BY_PERSON",
    "ANALYSIS_STATE_CERTIFIED",
    "ANALYSIS_STATE_REJECTED",
    "ANALYSIS_STATE_SUGGESTED",
    "ANALYSIS_SUGGESTED",
    "CHECKPOINT_STATES",
    "COMMAND_APPLYING_STEP",
    "COMMAND_STATES",
    "CONVERSATION_EDGE_TYPES",
    "CONVERSATION_NODE_KINDS",
    "CONVERSATION_NODE_SUBJECT",
    "CONVERSATION_NODE_TIMESTAMP",
    "CONVERSATION_SEMANTIC_ROLES",
    "DOCUMENT_DELETE_STEP",
    "DROPPED_BY",
    "GROUP_ROLE_ADMIN",
    "GROUP_ROLE_VIEWER",
    "GroupRole",
    "METADATA",
    "METRIC_DRAFT_COMPLETED",
    "METRIC_DRAFT_CONFIRMING",
    "METRIC_DRAFT_FAILED",
    "METRIC_DRAFT_PENDING",
    "METRIC_DRAFT_PROMOTION",
    "METRIC_DRAFT_SAVED_STEP",
    "METRIC_DRAFT_STATES",
    "NAMES_BY_MODEL",
    "NAMES_BY_PERSON",
    "NAMES_CERTIFIED",
    "NAMES_PROPOSED",
    "NAMES_REJECTED",
    "NAMES_STATES",
    "RUN_FAILED",
    "RUN_SUCCEEDED",
    "TABLE_PREFIX",
    "command_history",
    "configurations",
    "conversation",
    "conversation_edge",
    "conversation_node",
    "conversations",
    "dashboard_tiles",
    "job_lease",
    "metric_drafts",
    "ontology_checkpoint",
    "prompts",
    "schema_version",
    "semantic_compilation_history",
]
