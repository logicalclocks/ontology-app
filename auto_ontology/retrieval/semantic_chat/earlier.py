# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Replies about what an earlier turn of the conversation showed, with no
query: the turns as the plan is shown them, a result drawn again from the
rows it showed (``redraw``), and the prompt and figure check of an answer
about it (``about_result``).

A turn's rows are those of the chart or table the member was shown
(:mod:`auto_ontology.server.chat.conversation_dal`), never a query run
again.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

from auto_ontology.hopsworks.semantic_project import (
    Catalog,
    QueryRequest,
    split_grain,
)
from auto_ontology.retrieval.semantic_chat import graph_queries, plan
from auto_ontology.retrieval.visualization.chart_specs import build_chart_spec
from auto_ontology.retrieval.visualization.helpers import (
    clean_and_convert,
    map_column,
    parse_sql_response_to_dataframe,
)
from auto_ontology.retrieval.visualization.prompts import PlotRecommendation
from auto_ontology.utils.plural import plural

#: The answer to a question that refers to an earlier turn of a
#: conversation that has none.
NOTHING_EARLIER = (
    "This conversation has nothing earlier to refer to yet. Ask a question of "
    "the data first; then you can ask to see its result as a chart or a table, "
    "or ask about it."
)
#: Rows of the result an answer about it is written from, at most, and the
#: characters they take.
ABOUT_ROWS = 200
ABOUT_CHARS = 20_000
#: Characters of a chart's title made from a question, at most.
TITLE_CHARS = 80
#: Chart types that split a second group-by into series when none is named.
_SPLIT = frozenset({"bar", "grouped-bar", "line", "area"})
#: A date as a result writes it.
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]|\Z)")
#: A figure a text states: a number not inside a word, with what scales it.
_FIGURE = re.compile(
    r"(?<![\w.])(-?\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(\s*%|\s*percent\b|\s*(?:thousand|million|billion)\b|(?:k|K|M|bn)\b)?"
)
_SCALE = {
    "thousand": 1e3,
    "k": 1e3,
    "million": 1e6,
    "m": 1e6,
    "billion": 1e9,
    "bn": 1e9,
}


def turns(history: Sequence[Mapping[str, Any]]) -> list[plan.Earlier]:
    """The earlier turns of ``history``, oldest first, as the router hands
    them to the chat (``question``, ``response``, ``semantic_query`` with its
    ``kind`` and ``request``, or ``graph`` for a graph answer, and ``cut``;
    ``message_id`` and ``shown``), each numbered from 1."""
    found = []
    for number, turn in enumerate(history, start=1):
        semantic = turn.get("semantic_query") or {}
        record = semantic.get("request")
        request = (
            QueryRequest.from_record(record) if isinstance(record, Mapping) else None
        )
        shown = turn.get("shown") or {}
        columns = tuple(str(column) for column in shown.get("columns") or ())
        source = (
            semantic.get("refers_to") if semantic.get("kind") == plan.REDRAW else None
        )
        graph = semantic.get("graph")
        found.append(
            plan.Earlier(
                number=number,
                question=str(turn.get("question") or ""),
                answer=str(turn.get("response") or ""),
                kind=semantic.get("kind"),
                request=request,
                shown=shown.get("shown"),
                columns=columns,
                rows=tuple(shown.get("rows") or ()),
                title=shown.get("title"),
                message_id=turn.get("message_id"),
                answers=str(source["question"])
                if isinstance(source, Mapping)
                else None,
                graph=graph if isinstance(graph, Mapping) else None,
                cut=semantic.get("cut"),
            )
        )
    return found


#: What a graph answer asked for as a chart says when its rows hold no
#: quantity (:data:`~.graph_queries.NUMBERS`).
NOTHING_TO_CHART = "There is nothing to chart: these rows hold no number to draw."


def drawn(turn: plan.Earlier, shown: str) -> str:
    """The text of a redraw of ``turn`` as ``shown``."""
    return (
        f'Here is the result of "{turn.subject}" again, as {plan.shown_as(shown)}, '
        f"drawn from the {plural(len(turn.rows), 'row')} it showed"
        + (", a part of what its query has" if turn.cut else "")
        + "; no query was run."
    )


def nothing_to_chart(turn: plan.Earlier) -> str:
    """The text of a redraw as a chart of a graph answer whose rows hold no
    quantity: its rows again as a table."""
    return (
        f'There is nothing to chart in the result of "{turn.subject}", which holds '
        "no number, so here it is again as a table; no query was run."
    )


def charted(turn: plan.Earlier) -> bool:
    """Whether a chart of ``turn``'s rows has a number to draw: always for
    a query's result, for a graph answer only a quantity
    (:data:`~.graph_queries.NUMBERS`), not a position or a depth."""
    return turn.graph is None or any(c in graph_queries.NUMBERS for c in turn.columns)


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def _time(values: Iterable[Any]) -> bool:
    """Whether ``values`` are dates, as a result writes them."""
    known = [str(value) for value in values if value is not None and value == value]
    return bool(known) and all(_DATE.match(value) for value in known)


def chart(turn: plan.Earlier, asked: plan.ChartAsked) -> dict[str, Any] | str:
    """The chart spec of ``turn``'s rows drawn as ``asked``, under the title
    of the chart it showed or its question, or why it cannot be, worded to
    end a sentence. A column ``asked`` leaves out is chosen: a time
    group-by, else the first group-by, for x; the first metric for y; and,
    for a chart that splits series, the one group-by left as hue."""
    frame = parse_sql_response_to_dataframe([dict(row) for row in turn.rows])
    if frame is None or frame.empty:
        return "it showed no rows"
    columns = [str(column) for column in frame.columns]
    metrics = [
        m for m in (turn.request.metrics if turn.request else ()) if m in columns
    ]
    numeric = [
        c
        for c in columns
        if not _time(frame[c])
        and bool(pd.to_numeric(frame[c], errors="coerce").notna().all())
    ]
    measures = metrics or numeric[-1:]
    if turn.graph is not None:
        measures = [c for c in columns if c in graph_queries.NUMBERS]
        if not measures:
            return "its rows hold no number to draw"
    dimensions = [c for c in columns if c not in measures]

    def named(name: str | None, role: str) -> str | None:
        if not name:
            return None
        found = map_column(name, columns)
        if found is None:
            raise _NotThere(
                f"its result has the columns {', '.join(columns)}, and {role} {name} "
                "is not one of them"
            )
        return found

    try:
        x = named(asked.x, "x")
        y = named(asked.y, "y")
        hue = named(asked.hue, "hue")
    except _NotThere as missing:
        return str(missing)
    if x is not None and x in measures and y is not None and y not in measures:
        # The model may name the axes as a horizontal chart is drawn; the
        # chart's x is its categories whichever way it is drawn.
        x, y = y, x
    if x is None:
        x = next(
            (c for c in dimensions if _time(frame[c])),
            dimensions[0] if dimensions else None,
        )
    if y is None:
        y = measures[0] if measures else None
    if hue is None and asked.type in _SPLIT:
        others = [c for c in dimensions if c != x]
        hue = others[0] if len(others) == 1 else None
    if asked.type != "kpi" and (x is None or y is None):
        return "its result has no group-by and no number to draw on two axes"
    try:
        plot = PlotRecommendation(
            plot_type=asked.type,
            title=turn.title or _clip(turn.subject, TITLE_CHARS),
            x=x,
            y=y,
            hue=hue,
        )
    except ValueError:
        return f"{asked.type} is not a chart type"
    spec = build_chart_spec(frame, plot)
    if spec is None:
        return (
            f"its rows give {plan.shown_as(asked.type)} nothing to draw: a value the "
            "same on every row, or no number"
        )
    return spec


class _NotThere(Exception):
    pass


def definitions(
    request: QueryRequest | None,
    columns: Sequence[str],
    catalog: Catalog,
) -> list[str]:
    """The definitions of the metrics and group-bys of ``request`` behind
    ``columns`` and its own, as ``catalog``, the served build's, lists them:
    the column, the field it reads, and that field's label and
    description."""
    asked = request.asked_as() if request is not None else {}
    table = catalog.table(request.table if request else None)
    if table is None:
        return []
    fields = {g.name: g for g in catalog.group_bys(table.name)}
    lines = []
    for column in dict.fromkeys([*asked, *columns]):
        name = asked.get(column)
        if name is None:
            continue
        path, grain = split_grain(name)
        found: Any = table.field(name) if name in request.metrics else fields.get(path)
        if found is None:
            continue
        what = "metric" if name in request.metrics else f"group-by {path}"
        if grain:
            what += f", by {grain}"
        text = ". ".join(
            part.strip().rstrip(".")
            for part in (found.label, found.description)
            if part and part.strip() and part.strip() != name
        )
        lines.append(f"- {column} ({what})" + (f": {text}." if text else ""))
    return lines


def _rows_text(turn: plan.Earlier) -> str:
    kept: list[str] = []
    used = 0
    for row in turn.rows[:ABOUT_ROWS]:
        line = json.dumps(dict(row), default=str, ensure_ascii=False)
        if used + len(line) > ABOUT_CHARS:
            break
        kept.append(line)
        used += len(line) + 1
    head = f"Rows ({len(turn.rows)}"
    if len(kept) < len(turn.rows):
        head += f", the first {len(kept)} shown here"
    if turn.cut:
        head += ", only a part of what the query has: say so when it matters"
    return f"{head}):\n" + "\n".join(kept)


def explanation_prompt(
    asked: str,
    standalone: str,
    turn: plan.Earlier,
    defined: Sequence[str],
    conversation: Sequence[plan.Earlier],
) -> str:
    """What the model that words answers is asked for an answer about
    ``turn``'s result."""
    question = f"Question: {asked}"
    if standalone and standalone != asked:
        question += f"\nAs a standalone question: {standalone}"
    query = (
        f"Its query ({turn.kind}): {plan.request_text(turn.request)}\n"
        if turn.request is not None
        else f"Its graph query: {graph_queries.prompt_text(turn.graph)}\n"
        if turn.graph is not None
        else ""
    )
    return (
        "You answer a question about a result this conversation already showed, "
        "from that result and the definitions below, with no new query. Begin by "
        "saying that you answer from the result shown. At most four sentences, "
        "in the question's own language. State no figure that is not a value of "
        "the rows or of the definitions, as it is written there or rounded, even "
        "one the question or an earlier answer states: never "
        "compute a difference, a share, a ratio, a total or an average of them. "
        "When the question asks why and neither the rows nor the definitions say, "
        "say that they do not, and say what the rows do show. Say what a value "
        "counts or measures in words; name a column or metric only when the "
        "question does.\n\n"
        f"{plan.conversation_part(conversation)}\n\n"
        f"{question}\n\n"
        f'The result it is about, turn {turn.number}: asked "{turn.subject}", shown '
        f"as {plan.shown_as(turn.shown or 'table')}.\n"
        f"{query}"
        f"Columns: {', '.join(turn.columns)}\n"
        f"{_rows_text(turn)}\n\n"
        "Definitions:\n" + ("\n".join(defined) or "(none)")
    )


def _figures(text: str) -> list[tuple[str, float, int, float, bool]]:
    """Each figure of ``text``: as written, its value, its decimals, its
    scale and whether it is a percentage."""
    found = []
    for match in _FIGURE.finditer(text):
        written, suffix = match.group(1), (match.group(2) or "").strip()
        digits = written.replace(",", "")
        decimals = len(digits.partition(".")[2])
        scale = _SCALE.get(suffix.lower(), 1.0)
        percent = suffix in ("%", "percent")
        found.append((match.group(0).strip(), float(digits), decimals, scale, percent))
    return found


def _values(rows: Iterable[Mapping[str, Any]], texts: Iterable[str]) -> set[float]:
    values: set[float] = set()
    for row in rows:
        for value in row.values():
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, (int, float)):
                values.add(float(value))
                continue
            converted = clean_and_convert(str(value))
            if isinstance(converted, (int, float)):
                values.add(float(converted))
            values |= {figure[1] for figure in _figures(str(value))}
    for text in texts:
        values |= {figure[1] * figure[3] for figure in _figures(text)}
    return values


def unstated(
    text: str, rows: Sequence[Mapping[str, Any]], texts: Iterable[str]
) -> list[str]:
    """The figures ``text`` states that are none of the values of ``rows``
    or the figures of ``texts``, the served definitions, as written or
    rounded to the figure's own decimals and scale; a percentage may also be
    a share. The count of rows and of their columns are values too."""
    values = _values(rows, texts)
    values |= {float(len(rows)), float(len(rows[0]) if rows else 0)}
    missing = []
    for written, figure, decimals, scale, percent in _figures(text):
        tolerance = 0.5 * 10**-decimals + 1e-9
        candidates = values | ({value * 100 for value in values} if percent else set())
        if not any(abs(value / scale - figure) <= tolerance for value in candidates):
            missing.append(written)
    return list(dict.fromkeys(missing))
