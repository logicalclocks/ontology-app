# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The agent's own tools, for one turn of one member.

Each asks the app for the member who is chatting (:mod:`.engine`), so what it
may do is what the app lets them do. A tool the app refuses answers the model
with the app's reason, which it can act on.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool, ToolException

from auto_ontology.agent import turn as turns
from auto_ontology.agent.engine import Engine, EngineError
from auto_ontology.agent.sources import Sources

#: Asks the app's planner one question and returns its whole reply.
Plan = Callable[[str], Awaitable[turns.Reply]]

#: Characters of a planned answer's rows the model is shown.
_ROWS_CHARS = 20_000
_LIMIT = 200
#: The tools for changing what every member shares. ``read_context`` is one: what
#: it returns is what the next write replaces.
CHANGING = frozenset(
    {"change_ontology", "read_context", "write_context", "delete_context"}
)
#: The app's routes of one context file: to read it, and to change it.
_FILE = "/api/context/file"
_CHANGED_FILE = "/api/agent/context"
#: What the model is told of a change the app holds.
_WAITS = (
    "Nothing has changed yet. The member confirms or discards the change in a "
    "dialog that opens with your answer: say that it waits for them, and never "
    "that it is made."
)
_READ_FIRST = (
    "Nothing was changed. Read the file with read_context, and make the change in "
    "what it returns."
)
#: Said once of lines a change leaves out: the model may have made it from its
#: prompt or ``/context/``, which are of a project copy and lag the file.
_LEFT_OUT = (
    "Nothing was changed. The file holds these lines now, and your text does "
    "not:\n{lines}\nYour instructions and /context/ may hold an older file. "
    "Call write_context again now, with the member's change made in what "
    "read_context returned; or with the same text, if the member asked for "
    "these lines to go."
)


class _Refused(ToolException):
    """The app's refusal, told to the model."""

    def __init__(self, error: EngineError) -> None:
        super().__init__(str(error))
        self.status = error.status
        self.unsettled = error.unsettled


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def build(
    chat: Engine, member: str, session: str, sources: Sources, *, plan: Plan
) -> list[BaseTool]:
    """The tools of a turn ``member`` asked with ``session``, recording in
    ``sources`` what the planner's answers drew on.

    The semantic layer's are the app's and not the agent SDK's, which read as
    the user the deployment runs as: the app asks with the member's token."""
    # The app takes one question of a conversation at a time.
    asking = asyncio.Lock()
    # Each proposal names the one before, which it takes the place of.
    proposing = asyncio.Lock()

    async def call(
        method: str,
        path: str,
        body: Any = None,
        params: dict[str, str] | None = None,
        changes: bool = False,
    ) -> Any:
        try:
            return await chat.call(
                method,
                path,
                member=member,
                session=session,
                body=body,
                params=params,
                changes=changes,
            )
        except EngineError as error:
            raise _Refused(error) from error

    async def change(what: str, method: str, path: str, **sent: Any) -> Any:
        """Send the app a change. The turn's answer says ``what`` may have
        been made, unless the app says it did or refused it: a turn that ends
        while it waits here has no answer of the app."""
        sources.sending(what)
        try:
            return await call(method, path, **sent, changes=True)
        except _Refused as refused:
            if not refused.unsettled:
                sources.settled(what)
            if refused.status == 409 and path == _CHANGED_FILE:
                raise ToolException(f"{refused} {_READ_FIRST}") from refused
            raise

    async def proposed(what: str, path: str, body: Any) -> tuple[Any, str]:
        """Send the app a change it may hold for the member to confirm, with
        the one it holds already for this turn. Returns what the app said,
        and that for the model."""
        async with proposing:
            after = {"after": sources.waiting} if sources.waiting else None
            found = (await change(what, "POST", path, body=body, params=after))["data"]
            if waiting := found.get("waiting"):
                sources.waits(what, waiting, found["changes"])
                return found, _json({"waiting": sources.proposed, "note": _WAITS})
        sources.settled(what, found)
        return found, _json(found)

    async def ask_data(question: str) -> str:
        async with asking:
            reply = await plan(question)
        if reply.failed:
            raise ToolException(reply.text)
        link = turns.REFERENCE.search(reply.text)
        text = reply.text[: link.start()] if link else reply.text
        if link:
            sources.links.append(link.group(0).strip())
        kept = reply.metadata.get("ontology", {})
        text = sources.planned(kept, reply.citations, text)
        found = {
            "answer": text,
            **{
                key: kept[key]
                for key in (
                    "kind",
                    "table",
                    "metrics",
                    "group_by",
                    "statement",
                    "sql",
                    "draft",
                    "state",
                )
                if key in kept
            },
        }
        if reply.rows:
            found["rows"] = reply.rows[:_ROWS_CHARS]
            found["rows_cut"] = bool(kept.get("cut")) or len(reply.rows) > _ROWS_CHARS
        return _json(found)

    async def cypher(
        query: str, parameters: dict[str, Any] | None = None, limit: int = _LIMIT
    ) -> str:
        found = await call(
            "POST",
            "/api/graph/query",
            {
                "query": query,
                "parameters": parameters or {},
                "store": "graph",
                "limit": limit,
            },
        )
        return _json({key: found[key] for key in ("columns", "rows", "truncated")})

    async def change_ontology(**asked: Any) -> str:
        operations = Change.model_validate(asked)
        what = f"Change the ontology ({operations.reason})"
        _, said = await proposed(
            what,
            "/api/agent/operations",
            operations.model_dump(mode="json", exclude_none=True),
        )
        return said

    #: When each context file the turn read or wrote was last written, by
    #: path: the app refuses to replace or delete one written since.
    written_at: dict[str, str] = {}
    #: The lines of each context file the turn read which a change of it keeps,
    #: or else the model is told of them first.
    to_keep: dict[str, list[str]] = {}

    async def read_context(path: str) -> str:
        written_at.pop(path, None)
        to_keep.pop(path, None)
        found = (await call("GET", _FILE, params={"path": path}))["data"]
        if at := found["modified"] or found["created"]:
            written_at[path] = at
        read = {"path": path, "body": found["body"] or None}
        if "waiting" in found:
            read["waiting_for_the_member"] = found["waiting"]["body"]
        newest = read.get("waiting_for_the_member") or found["body"] or ""
        to_keep[path] = [line for line in newest.splitlines() if line.strip()]
        return _json(read)

    async def write_context(path: str, body: str) -> str:
        gone = [line for line in to_keep.get(path, []) if line.strip() not in body]
        if gone:
            to_keep[path] = [line for line in to_keep[path] if line not in gone]
            raise ToolException(_LEFT_OUT.format(lines="\n".join(gone)))
        found, said = await proposed(
            f"Write the context file {path}",
            _CHANGED_FILE,
            {"path": path, "body": body, "base": written_at.get(path)},
        )
        if found.get("modified"):
            written_at[path] = found["modified"]
        return said

    async def delete_context(path: str) -> str:
        if path not in written_at:
            raise ToolException(_READ_FIRST)
        found, said = await proposed(
            f"Delete the context file {path}",
            _CHANGED_FILE,
            {"path": path, "body": None, "base": written_at[path]},
        )
        if "waiting" not in found:
            del written_at[path]
        return said

    async def search_ontology(words: str) -> str:
        found = await call(
            "POST",
            "/api/search/global-search",
            {"search_term": words, "filters": {"description": True}},
        )
        return _json(found)

    async def semantic(**asked: Any) -> str:
        return _json(await call("POST", "/api/agent/semantic", asked))

    async def list_tables() -> str:
        return await semantic(read="tables")

    async def list_metrics() -> str:
        return await semantic(read="metrics")

    async def get_semantic_catalog(table: str) -> str:
        return await semantic(read="table", table=table)

    async def query_semantic_layer(sql: str, limit: int = _LIMIT) -> str:
        return await semantic(read="rows", sql=sql, limit=limit)

    # Imported here: the operations' models load the model settings, which
    # Brain.load sets before the first turn.
    from auto_ontology.server.agent_operations.router import AgentOperations as Change
    from auto_ontology.server.commands.interpret import fields
    from auto_ontology.server.commands.operations import PROCESSES, TAXONOMY

    def tool(
        function: Callable[..., Awaitable[str]],
        description: str,
        schema: type[Any] | None = None,
    ) -> BaseTool:
        return StructuredTool.from_function(
            coroutine=function,
            name=function.__name__,
            description=description,
            args_schema=schema,
            handle_tool_error=True,
        )

    return [
        tool(
            ask_data,
            "Answer one question from the organisation's data or documents: a "
            "number, a ranking, a trend, a chart, a list of records, or what a "
            "document says. It picks the metrics and runs the query. Pass the "
            "member's question word for word when it is complete by itself; "
            "otherwise ask one complete question, naming the period and "
            "filters. Copy a citation mark such as [1] from its answer with "
            "what it cites, and never write one that its answer does not have.",
        ),
        tool(
            list_tables,
            "List the ontology's tables that the member may read: each one's "
            "name and description.",
        ),
        tool(
            list_metrics,
            "List the metrics of the semantic layer: each one's name, "
            "<table>.<metric>, its label and description, and what a query "
            "of it must group by.",
        ),
        tool(
            get_semantic_catalog,
            "List what a query of one table of the semantic layer can read: "
            "its metrics, and the fields it can select, group and filter by, "
            "a related table's by its path, as customer.country.",
        ),
        tool(
            query_semantic_layer,
            "Run one MetricFlow SQL statement and return its rows, those the "
            "member may read. It is SQL over one table of "
            "get_semantic_catalog: read a metric with AGG(<metric>) and a "
            "related table's field by its path, with no JOIN, as SELECT "
            "customer.country, DATE_TRUNC('month', ordered_at) AS month, "
            "AGG(revenue) AS revenue FROM orders GROUP BY 1, 2 ORDER BY 3 "
            "DESC LIMIT 20. To look at a table's rows, name its fields: SELECT "
            "order_id, status FROM orders LIMIT 10. A count, a total or an "
            "average is a metric, read with AGG: never count or add up listed "
            "rows, which stop at the limit. ask_data comes first: its answer "
            "is kept for the member to open.",
        ),
        tool(
            cypher,
            "Run one read-only Cypher statement on the ontology graph: terms, "
            "tables, columns, metrics, processes, business rules and how they "
            "relate. Not for the rows of the data.",
        ),
        tool(
            change_ontology,
            "Change the ontology for the member, at once and in one change "
            "that can be undone: add, rename, define or remove Terms, IS_A "
            "and PART_OF between them, certify or reject what documents "
            "stated (terms); processes, their steps, roles, systems and "
            "business rules (processes); other names added to a Term or taken "
            "from it (synonyms), which keeps the rest; new "
            "acronyms. Name things as the ontology names them; a change cannot "
            "name what another change of the same call adds. Say what you "
            "changed in your answer. A call that changes a business rule of a "
            "policy document waits for the member to confirm it, all of it.\n\n"
            "The operations of terms, and their "
            f"fields:\n{fields(TAXONOMY)}\n\nThe operations of processes, and "
            f"their fields:\n{fields(PROCESSES)}",
            Change,
        ),
        tool(
            read_context,
            "Read a context file as it is now, by its path, such as "
            "guides/returns.md: what to change it from. /context/ is a copy "
            "that may be a minute older. waiting_for_the_member is the file as "
            "you last proposed it, which nobody has confirmed: go on from it "
            "when the member asks for more of that change.",
        ),
        tool(
            write_context,
            "Write a context file, a new one or one you have read with "
            "read_context in this turn, which it replaces. A guide is written "
            "at once; any other file waits for the member to confirm it, so "
            "keep every part of it that the member did not ask to change: "
            "AGENTS.md "
            "(read on every turn), skills/<name>/SKILL.md and its "
            "skills/<name>/references/<file>.md (procedures for kinds of "
            "questions), policies/<file>.md (rules every answer follows; a "
            "Data owner's alone) or guides/<file>.md (how the organisation "
            "works). Paths are lower case. A SKILL.md starts with front matter "
            "between --- lines: name: <the skill's directory> and description: "
            "when to use it. /context/ shows the change once the next copy of "
            "the ontology is built, in about a minute. Write the whole file.",
        ),
        tool(
            delete_context,
            "Delete the context file at the path, once you have read it with "
            "read_context in this turn. A guide is deleted at once; any other "
            "file once the member confirms it.",
        ),
        tool(
            search_ontology,
            "Find terms, tables, columns and suggested questions by words in "
            "their name, synonyms or description. It does not look at metrics, "
            "processes, steps, roles, systems or business rules: use cypher "
            "for those.",
        ),
    ]
