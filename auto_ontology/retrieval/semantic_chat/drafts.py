# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A metric drafted for a question no metric answers (plan D43).

A drafted metric is an aggregate calculation of a dataset, kept in its own
file ``models/drafted/<dataset>.<metric>.yml`` as ``knowledge:`` YAML that
adds the calculation to the dataset another file declares. In the chat
turn, the draft is checked, the values it compares a column with against the
ones the column holds (:func:`corrected`), validated as that unsaved file
over the stored ones, and tried: the question's query runs once as the
asker with the expression written into it. Nothing is saved, since a saved
file is compiled by the next background check. A draft the layer accepts
only with an ``UNSUPPORTED`` warning is refused, since its queries would be.
The accepted draft is stored in RonDB for its asker, named
``<dataset>.<metric>``.

Its confirmation (:meth:`Confirmer.confirm`) saves the file with
``If-None-Match: *`` and compiles, as the app's Hopsworks login. ``INVALID``
deletes the file again when its ETag is still the one saved, compiles once
more and fails with the layer's message; ``VALID`` in ``FOLLOW`` waits, for
the gateway's session time and a margin, until the gateway serves the asker
a build that holds the metric, this one or a later one, and answers the
question as the asker, with the asker's member token, and takes the file out
again when Trino fails a query of the metric alone; in ``PINNED`` the draft
waits for a Data owner to promote the build in Hopsworks. A confirmation
that cannot tell whether the metric's query runs once the build is valid
(the asker's catalog cannot be read, such as when the token the asker
confirmed with expired during the compile, or no served build held the
metric and answered within the wait) leaves the draft
``pending_confirmation`` with why, and the asker's next confirmation checks
the served build again, with its own token. A confirmation can be
repeated after a lost connection: a draft confirmed already answers as it
ended, and one whose confirmation stopped half way resumes from the stored
file. Only a confirmation that recorded its save deletes the file: one that
finds it saved with the same definition by another draft of the name saves
nothing and deletes nothing.

One draft is validated or confirmed at a time per system, under the
``metric_draft`` lease; a validation the layer turns away as busy (HTTP 429)
is tried again after a growing pause.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import sqlglot
import sqlglot.expressions as exp
import yaml

from auto_ontology.dal import schema as s
from auto_ontology.hopsworks.semantic_bridge import (
    aggregate_of,
    aggregated,
    canonical,
    valid_name,
    without_filter,
)
from auto_ontology.hopsworks.semantic_generate import DRAFTED
from auto_ontology.hopsworks.semantic_mirror import computation
from auto_ontology.hopsworks.semantic_project import (
    METRIC,
    Build,
    Catalog,
    FileChanged,
    ProbeFailed,
    Project,
    QueryRequest,
    fails_the_definition,
    refused_as_written,
    status_of,
)
from auto_ontology.hopsworks.semantic_publish import (
    OUTCOME_WAIT_SECONDS,
    POLL_SECONDS,
    Clock,
    compiled,
    newest,
    serving_wait,
)
from auto_ontology.hopsworks.semantic_sql import DIALECT, Unrendered, statement
from auto_ontology.retrieval.semantic_chat.plan import DraftMetric

logger = logging.getLogger(__name__)

#: The lease that lets one draft at a time be validated or confirmed.
LEASE = "metric_draft"
#: Seconds a validation waits for another draft's turn.
VALIDATE_WAIT_SECONDS = 30.0
#: Seconds a confirmation waits for another draft's turn.
CONFIRM_WAIT_SECONDS = 20.0
#: Validations turned away as busy before the draft is given up.
BUSY_ATTEMPTS = 4
_BUSY = 429
_NOT_FOUND = 404
#: A column a draft compares with a value is checked against its values only
#: when it has at most this many.
KNOWN_VALUES = 100
#: The values of a column a repair or a draft names, at most, each clipped
#: to so many characters.
_NAMED_VALUES = 30
_VALUE_CHARS = 60
#: The longest name a draft is kept under (``metric_drafts.name``).
MAX_NAME = 191


def name_of(draft: DraftMetric) -> str:
    """What ``draft`` is named across the project: ``<dataset>.<metric>``."""
    return f"{draft.dataset}.{draft.name}"


def path_of(name: str) -> str:
    """The file of the draft ``name``, ``<dataset>.<metric>``."""
    return f"{DRAFTED}{name}.yml"


def digest(text: str) -> str:
    """The sha256 of ``text``'s bytes, which is the ETag the semantic layer
    gives the file once saved."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render(draft: DraftMetric) -> str:
    """The definition file of ``draft``: the calculation, added to its
    dataset."""
    calculation = {
        "name": draft.name,
        "label": draft.label,
        "description": draft.description,
        "expr": draft.expr,
    }
    document = {
        "knowledge": {
            "datasets": [{"name": draft.dataset, "calculations": [calculation]}]
        }
    }
    return yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=1000)


@dataclass(frozen=True)
class Missing:
    """A value a draft compares a column of ``dataset`` with that no row
    has; ``values`` are the ones it has, read as the asker, which only the
    model's repair is told (:meth:`told`): the draft's words are stored and
    shown to whoever reads the analytics."""

    dataset: str
    column: str
    value: str
    values: tuple[str, ...]

    def __str__(self) -> str:
        return f"no row of {self.dataset} has {self.column} {self.value!r}"

    def told(self) -> str:
        """It, with the values the column has."""
        shown = [repr(value[:_VALUE_CHARS]) for value in self.values[:_NAMED_VALUES]]
        more = len(self.values) - len(shown)
        held = ", ".join(shown) + (f" and {more} more" if more > 0 else "")
        return f"{self}; it has {held or 'no value'}"


def words(draft: DraftMetric, missing: Sequence[Missing] = ()) -> str:
    """``draft`` in a sentence, and one for each value of ``missing``."""
    said = [f"{draft.label} ({name_of(draft)}): {draft.expr} over {draft.dataset}."]
    said += [f"{str(value)[:1].upper()}{str(value)[1:]}." for value in missing]
    return " ".join(said)


def _compared(tree: exp.Expression) -> Iterator[tuple[str, exp.Literal]]:
    """``(column, literal)`` of each string literal ``tree`` compares a
    column with for equality."""
    for node in tree.find_all(exp.EQ, exp.NEQ, exp.In, exp.Case):
        pairs: list[tuple[Any, Any]] = []
        if isinstance(node, exp.In):
            pairs = [(node.this, value) for value in node.expressions]
        elif isinstance(node, exp.Case):
            pairs = [(node.this, branch.this) for branch in node.args["ifs"]]
        else:
            pairs = [(node.left, node.right), (node.right, node.left)]
        for column, value in pairs:
            if isinstance(column, exp.Column) and (
                isinstance(value, exp.Literal) and value.is_string
            ):
                yield column.name, value


def compared_columns(expr: str) -> list[str]:
    """The columns ``expr`` compares with a string literal."""
    tree = _parsed(expr)
    return list(dict.fromkeys(c for c, _ in _compared(tree))) if tree else []


def corrected(
    draft: DraftMetric, known: Mapping[str, Sequence[str]]
) -> tuple[DraftMetric, list[Missing]]:
    """``draft`` with each string literal it compares a column with written
    as the one value of ``known``, all the column's values by column, that
    equals it but for case; and those none equals. A literal compared with a
    column ``known`` lacks stays as it is."""
    tree = _parsed(draft.expr)
    if tree is None:
        return draft, []
    missing = []
    changed = False
    for column, literal in list(_compared(tree)):
        values = known.get(column)
        if values is None or literal.this in values:
            continue
        same = [v for v in values if v.casefold() == literal.this.casefold()]
        if len(same) == 1:
            literal.replace(exp.Literal.string(same[0]))
            changed = True
        else:
            missing.append(Missing(draft.dataset, column, literal.this, tuple(values)))
    if changed:
        draft = draft.model_copy(update={"expr": tree.sql(dialect=DIALECT)})
    return draft, list(dict.fromkeys(missing))


def windowed_arguments(expr: str) -> list[str]:
    """Each argument of an aggregate of ``expr`` that holds a window, such
    as ``DATE_DIFF('day', LAG(d) OVER (...), d)`` of ``AVG(...)`` or the
    second of ``MAX_BY(amount, LAG(d) OVER (...))``: a build computes the
    window over the rows first and aggregates it after, but written into a
    statement it reaches Trino inside the aggregate, which Trino refuses.
    Empty for an expression without one."""
    tree = _parsed(expr)
    if tree is None:
        return []
    return [
        argument.sql(dialect=DIALECT)
        for node in tree.find_all(exp.AggFunc)
        for argument in node.iter_expressions()
        if argument.find(exp.Window) is not None
    ]


def _parsed(expr: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(expr, read=DIALECT)
    except (sqlglot.errors.SqlglotError, ValueError):
        return None


#: What to do with a draft a listed metric computes already. The asker of
#: a count is not told it: that metric counts more than was asked for.
QUERY_IT = "query it, with the question's filters, instead of drafting one"
ALREADY = "computes this already"


def refusal(
    draft: DraftMetric,
    *,
    tables: Sequence[Mapping[str, Any]],
    catalog: Catalog,
    computed: Mapping[tuple[str, str, str], str] | None = None,
    reported_by: Mapping[str, str] | None = None,
) -> str | None:
    """Why ``draft`` cannot be offered, before the layer is asked: its
    name, its dataset, an expression with an SQL comment or that is no
    aggregate of that dataset's columns or metrics, or a served metric that
    computes it already. Worded for the model's repair and for the asker
    alike. ``tables`` are the datasets it may read
    (:func:`~auto_ontology.dal.metrics.fetch_semantic_context`), ``catalog``
    the served build's, ``computed`` its one-aggregate metrics by
    :func:`~auto_ontology.hopsworks.semantic_mirror.computation`,
    ``reported_by`` the date each dataset is reported by.
    """
    if not valid_name(draft.name) or draft.name != draft.name.lower():
        return f"{draft.name!r} is not a name the semantic layer accepts"
    if len(name_of(draft)) > MAX_NAME:
        return f"{name_of(draft)} is longer than {MAX_NAME} characters"
    shown = next((t for t in tables if t.get("semantic_model") == draft.dataset), None)
    served = catalog.table(draft.dataset)
    if shown is None or served is None or served.type != "dataset":
        return f"{draft.dataset!r} is not a dataset shown"
    if served.field(draft.name) is not None:
        return f"{draft.dataset} has a field named {draft.name} already"
    tree = _parsed(draft.expr or "")
    if tree is None:
        return f"{draft.expr!r} does not parse"
    # The expression is written into statements as it is: a trailing `--`
    # comment would comment out the rest of the statement.
    if any(token.comments for token in sqlglot.tokenize(draft.expr, read=DIALECT)):
        return "it holds an SQL comment: write the expression without comments"
    metrics = {found.name for found in served.metrics()}
    inputs = aggregated(draft.expr)
    missing = [name for name in inputs if name not in metrics]
    if missing:
        return f"it reads {', '.join(missing)}, which {draft.dataset} has no metric of"
    # Without inputs, any AGG here reads no metric by its name.
    if not inputs and all(isinstance(n, exp.Agg) for n in tree.find_all(exp.AggFunc)):
        return (
            f"{draft.expr!r} aggregates nothing: a metric is an aggregate such as "
            "SUM(...) or COUNT(...), or an expression over AGG(<metric>)"
        )
    columns = {str(c["name"]).lower() for c in shown.get("columns") or ()}
    key = [str(k).lower() for k in shown.get("pk") or ()]
    read = [
        c.name
        for c in tree.find_all(exp.Column)
        if c.name.lower() not in columns and c.name not in metrics
    ]
    if read:
        return f"it reads {', '.join(dict.fromkeys(read))}, which {draft.dataset} does not have"
    # A dataset reported by a date may be reported by its feature group's
    # event time, whose rows repeat a key over time: only without one is a
    # count of the key its distinct count.
    unique = key if draft.dataset not in (reported_by or {}) else None
    # A listed metric over a subset of its rows is that metric with a filter.
    for expr in (draft.expr, without_filter(draft.expr)):
        one = aggregate_of(expr)
        if one is not None and one[0] == "count" and [one[1].lower()] == unique:
            one = ("count_distinct", one[1])
        same = (computed or {}).get(computation(draft.dataset, *one)) if one else None
        if same is not None:
            return f"the listed metric {same} {ALREADY}: {QUERY_IT}"
    for division in tree.find_all(exp.Div):
        top, bottom = (
            _computes(side, draft.dataset, computed, unique)
            for side in (division.this, division.expression)
        )
        if top is not None and top == bottom:
            return (
                "its numerator and denominator compute the same, so it is 1 wherever "
                "it is defined: a share divides an aggregate over the rows it counts "
                "by one over all of them"
            )
    return None


def _computes(
    side: exp.Expression,
    dataset: str,
    computed: Mapping[tuple[str, str, str], str] | None,
    unique: list[str] | None,
) -> Any:
    """What one side of a division computes, comparable with the other's: a
    metric by its name, the listed metric an aggregate computes, or what the
    aggregate computes; ``None`` for anything else. Of the casts and guards,
    only those :func:`~auto_ontology.hopsworks.semantic_bridge.fractional`
    adds are looked through: ``CAST(... AS DOUBLE)`` and ``NULLIF(..., 0)``."""
    while (
        isinstance(side, exp.Paren)
        or (isinstance(side, exp.Cast) and side.is_type(exp.DataType.Type.DOUBLE))
        or (isinstance(side, exp.Nullif) and side.expression.sql() == "0")
    ):
        side = side.this
    if isinstance(side, exp.Agg) and isinstance(side.this, exp.Column):
        return f"{dataset}.{side.this.name}".lower()
    one = aggregate_of(side.sql(dialect=DIALECT))
    if one is None:
        return None
    if one[0] == "count" and [one[1].lower()] == unique:
        one = ("count_distinct", one[1])
    found = computation(dataset, *one)
    named = (computed or {}).get(found)
    return named.lower() if named else found


def layer_refusal(build: Build, name: str) -> str | None:
    """Why the layer refuses the draft ``name``, ``<dataset>.<metric>``, it
    validated as ``build``: any error, or an ``UNSUPPORTED`` warning on the
    draft, whose queries would be refused."""
    path = path_of(name)
    problems = [
        issue
        for issue in build.issues
        if issue.level == "ERROR"
        or (
            issue.rule == "UNSUPPORTED"
            and (issue.file == path or issue.element == f"calculation:{name}")
        )
    ]
    if not problems:
        return None
    return "; ".join(str(issue) for issue in problems[:8])


def validate(project: Project, name: str, text: str, clock: Clock) -> Build:
    """The layer's verdict on ``text`` as the unsaved draft ``name``, tried
    again after a pause while the layer is busy. Raises what the client
    raises otherwise."""
    for attempt in range(BUSY_ATTEMPTS):
        try:
            return project.validate({path_of(name): text})
        except Exception as error:
            if status_of(error) != _BUSY or attempt == BUSY_ATTEMPTS - 1:
                raise
            clock.sleep(2.0 * 2**attempt)
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Confirmation
# ---------------------------------------------------------------------------


class DraftNotFound(Exception):
    """No draft of that id is the caller's."""


class DraftChanged(Exception):
    """The confirmation names a hash that is not the draft's."""


class DraftBusy(Exception):
    """Another draft is being validated or confirmed."""

    def __init__(self, retry_after: float | None = None) -> None:
        super().__init__("another drafted metric is being added; try again shortly")
        self.retry_after = retry_after


@dataclass
class Confirmed:
    """Where a confirmation left the draft, and the answer to its question
    when it is served."""

    draft: dict[str, Any]
    answer: dict[str, Any] | None = None
    #: Whether this call moved the draft to where it is.
    moved: bool = False


#: ``(project, catalog, request record) -> answer``: the question written
#: for ``catalog``, the one the asker is given, and run as the chat answers
#: it, ``project`` bound to the asker.
Answer = Callable[[Project, Catalog, Mapping[str, Any]], dict[str, Any]]
#: ``(project, build) -> None``: make the graph mirror that build.
Mirror = Callable[[Project, int], None]


@dataclass
class Confirmer:
    """``open_project`` gives the system's semantic project as the app's
    login, which writes and compiles the draft; ``answer`` runs the draft's
    question once it is served, as the asker; ``mirror`` records the served
    build in the graph, best effort."""

    open_project: Callable[[], Project | None]
    answer: Answer
    #: What ``answer`` raises for a question it cannot write for the
    #: catalog it is given, such as one grouped by a field it lacks.
    refusal: tuple[type[Exception], ...] = ()
    mirror: Mirror | None = None
    clock: Clock = field(default_factory=Clock)
    wait_seconds: float = CONFIRM_WAIT_SECONDS

    def confirm(
        self, draft_id: str, definition_hash: str, asker: str, token: str
    ) -> Confirmed:
        """Confirm the draft as the module says; ``token`` is the asker's
        member token, which its question runs with and nothing keeps.
        Raises :class:`DraftNotFound`, :class:`DraftChanged`,
        :class:`DraftBusy`, and what the client and RonDB raise outside the
        steps it records."""
        from auto_ontology.dal.metric_drafts import get_draft
        from auto_ontology.store import lease
        from auto_ontology.store.errors import LeaseHeldError

        row = self._owned(get_draft(draft_id), asker, definition_hash)
        if row["state"] not in (s.METRIC_DRAFT_PENDING, s.METRIC_DRAFT_CONFIRMING):
            return self._as_it_ended(row, token)
        try:
            with lease.held(LEASE, wait_seconds=self.wait_seconds):
                row = self._owned(get_draft(draft_id), asker, definition_hash)
                if row["state"] not in (
                    s.METRIC_DRAFT_PENDING,
                    s.METRIC_DRAFT_CONFIRMING,
                ):
                    return self._as_it_ended(row, token)
                return self._confirm(row, token)
        except LeaseHeldError as busy:
            raise DraftBusy(busy.retry_after) from busy

    @staticmethod
    def _owned(
        row: dict[str, Any] | None, asker: str, definition_hash: str
    ) -> dict[str, Any]:
        if row is None or row["asker"] != asker:
            raise DraftNotFound()
        if row["definition_hash"] != definition_hash:
            raise DraftChanged()
        return row

    def _as_it_ended(self, row: dict[str, Any], token: str) -> Confirmed:
        if row["state"] != s.METRIC_DRAFT_COMPLETED:
            return Confirmed(row)
        project = self.open_project()
        if project is None:
            return Confirmed(row)
        return Confirmed(row, self._answer(project.as_member(token), row))

    def _answer(
        self, project: Project, row: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        try:
            return self.answer(project, project.catalog(), row["query"])
        except Exception as error:
            # The type alone: Trino's text may quote a value of the rows.
            logger.warning(
                "The drafted metric's question failed: %s", type(error).__name__
            )
            return {"error": f"the question did not run: {error}"}

    def _end(
        self,
        row: Mapping[str, Any],
        state: str,
        message: str | None = None,
        build_id: int | None = None,
    ) -> dict[str, Any]:
        from auto_ontology.dal.metric_drafts import get_draft, move_draft

        move_draft(
            row["id"],
            from_states=(s.METRIC_DRAFT_CONFIRMING,),
            state=state,
            message=message,
            build_id=build_id,
        )
        found = get_draft(row["id"])
        assert found is not None
        return found

    def _confirm(self, row: dict[str, Any], token: str) -> Confirmed:
        from auto_ontology.dal.metric_drafts import mark_saved, move_draft

        move_draft(
            row["id"],
            from_states=(s.METRIC_DRAFT_PENDING, s.METRIC_DRAFT_CONFIRMING),
            state=s.METRIC_DRAFT_CONFIRMING,
        )
        project = self.open_project()
        if project is None:
            return Confirmed(
                self._end(
                    row, s.METRIC_DRAFT_FAILED, "the system has no semantic project"
                ),
                moved=True,
            )
        path = path_of(row["name"])
        stored = project.read_file(path)
        if stored is not None and stored.etag != row["definition_hash"]:
            return Confirmed(
                self._end(
                    row,
                    s.METRIC_DRAFT_FAILED,
                    f"{path} exists with another definition; ask again for a new draft",
                ),
                moved=True,
            )
        before = newest(project)
        # A file found with this definition and no save of this draft
        # recorded may be another draft's of the same name: it is added
        # already, and never this draft's to delete.
        saved = row.get("saved_at") is not None
        if stored is None:
            try:
                project.save_file(path, row["definition"], None)
            except FileChanged:
                return Confirmed(
                    self._end(
                        row,
                        s.METRIC_DRAFT_FAILED,
                        f"{path} was written by someone else while it was saved",
                    ),
                    moved=True,
                )
            saved = mark_saved(row["id"])
        build = compiled(project, before, self.clock)
        if build is None or build.status != "VALID":
            message = _failure(build)
            message += self._withdrawn(project, path, row, saved, build)
            return Confirmed(self._end(row, s.METRIC_DRAFT_FAILED, message), moved=True)
        if project.deployment_mode == "PINNED":
            return Confirmed(
                self._end(
                    row,
                    s.METRIC_DRAFT_PROMOTION,
                    f"build {build.id} holds the metric; a Data owner promotes it in "
                    "Hopsworks, since the semantic project is PINNED",
                    build.id,
                ),
                moved=True,
            )
        served = self._served_answer(project, project.as_member(token), build, row)
        if served.unread is not None:
            return Confirmed(
                self._end(
                    row,
                    s.METRIC_DRAFT_PENDING,
                    f"build {build.id} holds the metric, but whether its query runs "
                    f"is not known: {served.unread}; confirm again to check it",
                    build.id,
                ),
                moved=True,
            )
        if served.refused is not None:
            message = (
                f"build {served.build} serves the metric, but its query cannot run: "
                f"{served.refused}"
            )
            message += self._withdrawn(project, path, row, saved, build)
            return Confirmed(self._end(row, s.METRIC_DRAFT_FAILED, message), moved=True)
        ended = self._end(row, s.METRIC_DRAFT_COMPLETED, None, served.build)
        if self.mirror is not None:
            try:
                self.mirror(project, served.build)
            except Exception:
                # The app's watch mirrors the served build within a minute.
                logger.exception(
                    "Could not mirror build %s after a draft", served.build
                )
        return Confirmed(ended, served.answer, moved=True)

    def _withdrawn(
        self,
        project: Project,
        path: str,
        row: Mapping[str, Any],
        saved: bool,
        build: Build | None,
    ) -> str:
        if not saved:
            return f"; {path} was there before this confirmation and is left as it is"
        if build is None:
            return f"; {path} stays, and the next compile decides whether it is added"
        return _withdraw(project, path, row["definition_hash"], self.clock)

    def _served_answer(
        self, project: Project, member: Project, build: Build, row: Mapping[str, Any]
    ) -> _Served:
        """The answer to the draft's question as ``member`` once a build the
        gateway serves ``member`` holds the metric, ``build`` or another
        one, asked every :data:`POLL_SECONDS`; or why Trino fails
        the metric's own SQL (``refused``), or the error the question ended
        with, or why whether it runs is not known (``unread``): the catalog
        could not be read, or no served build held the metric and answered
        its question within the wait. The wait is the gateway's session
        time, as ``project``, the app's login, is told it, and
        :data:`~auto_ontology.hopsworks.semantic_publish.SERVING_MARGIN_SECONDS`.

        A question Trino's analysis fails, or that the catalog has no
        statement of, may fail for its filters or grouping, or may not have
        run the metric at all: the metric is then queried alone
        (:func:`_alone`), and only that query's failure is the metric's.

        The gateway keeps each caller's view of a project, and with it the
        build it answers from, for a session, and its replicas each keep
        their own, so the query may reach a build before the catalog's. That
        build refuses the statement as written, as a build that cannot run
        the question would: such a refusal is asked again until the wait is
        over. Each look reads the draft's dataset alone, and the whole
        catalog once that holds the metric."""
        dataset, _, metric = str(row["name"]).partition(".")
        expr = _expr_of(row["definition"])
        started = self.clock.now()
        wait = _serving_wait(project)
        refused: str | None = None
        while True:
            try:
                catalog = _holding(member, dataset, metric, expr)
            except Exception as error:
                logger.warning("Could not read the served build", exc_info=True)
                return _Served(
                    build.id,
                    None,
                    unread=f"the asker's catalog cannot be read ({error})",
                )
            if catalog is not None:
                try:
                    answer = self.answer(member, catalog, row["query"])
                except self.refusal as error:
                    return _question_failed(member, catalog, dataset, metric, error)
                except Exception as error:
                    logger.warning(
                        "The drafted metric's question failed: %s",
                        type(error).__name__,
                    )
                    if fails_the_definition(error):
                        return _question_failed(member, catalog, dataset, metric, error)
                    if not refused_as_written(error):
                        return _Served(
                            catalog.build_id,
                            {"error": f"the question did not run: {error}"},
                        )
                    refused = str(error)
                else:
                    # The question reads the metric, so the build that ran it
                    # holds it.
                    served = answer["semantic_query"]["build"]
                    if served is not None:
                        return _Served(served, answer)
            if self.clock.now() - started >= wait:
                why = (
                    f"the gateway refused its query as written for {wait:.0f} s: "
                    f"{refused}"
                    if refused is not None
                    else f"no build the gateway served held it within {wait:.0f} s"
                )
                return _Served(build.id, None, unread=why)
            self.clock.sleep(POLL_SECONDS)


@dataclass(frozen=True)
class _Served:
    """What the draft's question got from the served ``build``: its answer,
    why its query cannot run, or why it was not asked."""

    build: int | None
    answer: dict[str, Any] | None
    refused: str | None = None
    unread: str | None = None


def _alone(member: Project, catalog: Catalog, dataset: str, metric: str) -> str | None:
    """Why Trino's analysis fails a query of the metric ``metric`` of
    ``dataset`` alone, grouped by what ``catalog`` says a query of it must
    be, as ``member`` on the build of ``catalog``; ``None`` when it answers,
    or when the query says nothing of the metric."""
    table = catalog.table(dataset)
    declared = table.field(metric) if table is not None else None
    # No row: Trino's analysis is what is asked, and it reads no data then.
    request = QueryRequest(
        table=dataset,
        metrics=(metric,),
        group_by=declared.group_by if declared is not None else (),
        limit=0,
    )
    try:
        refusal = member.refuses(statement(request, catalog))
    except (Unrendered, ProbeFailed):
        return None
    return refusal.why if refusal is not None and not refusal.as_written else None


def _question_failed(
    member: Project, catalog: Catalog, dataset: str, metric: str, error: Exception
) -> _Served:
    refused = _alone(member, catalog, dataset, metric)
    if refused is not None:
        return _Served(catalog.build_id, None, refused)
    return _Served(catalog.build_id, {"error": f"the question did not run: {error}"})


def _expr_of(definition: str) -> str | None:
    """The expression of the calculation a draft's definition file adds;
    ``None`` when it holds none."""
    try:
        knowledge = (yaml.safe_load(definition) or {}).get("knowledge") or {}
        return str(knowledge["datasets"][0]["calculations"][0]["expr"])
    except (yaml.YAMLError, AttributeError, KeyError, IndexError, TypeError):
        return None


def _serves(catalog: Catalog, dataset: str, metric: str, expr: str | None) -> bool:
    """Whether ``catalog`` holds the metric ``metric`` of ``dataset`` with
    the expression ``expr``, when the catalog and ``expr`` both give one: a
    build compiled before the draft may hold another metric of the name,
    one removed and then drafted again."""
    table = catalog.table(dataset)
    found = table.field(metric) if table is not None else None
    if found is None or found.kind != METRIC:
        return False
    return (
        expr is None or found.expr is None or canonical(found.expr) == canonical(expr)
    )


def _holding(
    member: Project, dataset: str, metric: str, expr: str | None
) -> Catalog | None:
    """The catalog the gateway gives ``member`` when it holds the metric
    ``metric`` of ``dataset`` with the expression ``expr`` (:func:`_serves`),
    else ``None``; read whole only once ``dataset`` alone holds it. Raises
    what the client raises, but for a build without ``dataset`` (404)."""
    try:
        alone = member.catalog(table=dataset)
    except Exception as error:
        if status_of(error) == _NOT_FOUND:
            return None
        raise
    if not _serves(alone, dataset, metric, expr):
        return None
    catalog = member.catalog()
    return catalog if _serves(catalog, dataset, metric, expr) else None


def _serving_wait(project: Project) -> float:
    """:func:`~auto_ontology.hopsworks.semantic_publish.serving_wait` of the
    session time the gateway tells ``project``; of its default when it
    cannot be asked."""
    try:
        seconds = project.serving().session_seconds
    except Exception:
        logger.warning("Could not ask the gateway its session time", exc_info=True)
        seconds = None
    return serving_wait(seconds)


def _failure(build: Build | None) -> str:
    if build is None:
        return f"no build appeared in {OUTCOME_WAIT_SECONDS:.0f} s"
    issues = "; ".join(str(issue) for issue in build.errors[:8]) or "no issue given"
    return f"build {build.id} is {build.status}: {issues}"


def _withdraw(project: Project, path: str, etag: str, clock: Clock) -> str:
    """Delete the draft's file when it still holds what was saved, and
    compile once more; what happened, for the message."""
    try:
        before = newest(project)
        current = project.read_file(path)
        if current is None:
            return f"; {path} is gone"
        if current.etag != etag:
            return f"; {path} changed since it was saved and is left as it is"
        project.delete_file(path, etag)
    except FileChanged:
        return f"; {path} changed since it was saved and is left as it is"
    except Exception as error:
        logger.warning("Could not delete %s", path, exc_info=True)
        return f"; {path} could not be deleted: {error}"
    again = compiled(project, before, clock)
    status = f", build {again.id} is {again.status}" if again is not None else ""
    return f"; {path} was deleted again{status}"
