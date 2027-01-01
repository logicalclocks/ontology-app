# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""A turn of the agent on its harness: a scripted model, the real deepagents
agent, and the app faked at its HTTP routes."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult

from auto_ontology.agent import app as app_module
from auto_ontology.agent import brain as brains
from auto_ontology.agent import link, tools
from auto_ontology.agent import turn as turns
from auto_ontology.agent.app import think
from auto_ontology.agent.brain import Brain
from auto_ontology.agent.engine import Engine, EngineError, conversation_of
from auto_ontology.agent.sources import (
    CONTEXT,
    GENERAL,
    POLICY_OR_GENERAL,
    Cited,
    Sources,
    unsigned,
)

MESSAGE = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
WRITTEN = "2026-12-30T09:00:00+00:00"
SESSION = "s3ss10n-of-the-scientists-page"


class _Model(BaseChatModel):
    """Answers with ``script`` in turn, and keeps what it was asked."""

    script: list[Any]
    asked: list[list[BaseMessage]] = []
    #: The names of the tools given with each call.
    bound: list[set[str]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self.bound.append(
            {
                tool["function"]["name"] if isinstance(tool, dict) else tool.name
                for tool in tools
            }
        )
        return self

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("the agent streams its model")

    def _stream(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> Iterator[ChatGenerationChunk]:
        self.asked.append(list(messages))
        said = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(said, Exception):
            raise said
        calls = [
            {
                "name": c["name"],
                "args": json.dumps(c["args"]),
                "id": c["id"],
                "index": i,
            }
            for i, c in enumerate(said.tool_calls)
        ]
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=said.content, tool_call_chunks=calls)
        )


def _calls(*calls: tuple[str, dict[str, Any]], says: str = "") -> AIMessage:
    return AIMessage(
        content=says,
        tool_calls=[
            {"name": name, "args": args, "id": f"call-{i}-{name}"}
            for i, (name, args) in enumerate(calls)
        ],
    )


def _planned(**answer: Any) -> httpx.Response:
    sources = answer.pop("sources", None)
    event = {"type": "result", "message_id": MESSAGE, "answer": answer}
    if sources:
        event["sources"] = sources
    return httpx.Response(
        200, content=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
    )


class _App:
    """The app's routes the agent calls, with what it was sent."""

    def __init__(self, **routes: Any) -> None:
        self.routes = routes
        self.sent: list[tuple[str, Any]] = []
        self.sessions: list[str | None] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        name = request.url.path.removeprefix("/api/").replace("/", "_")
        body = json.loads(request.content) if request.content else None
        self.sent.append((name.replace("-", "_"), body))
        self.sessions.append(request.headers.get(link.SESSION_HEADER))
        found = self.routes[name.replace("-", "_")]
        return found.pop(0) if isinstance(found, list) else found


class _Steps:
    async def open(self, opened: turns.Opened) -> None: ...

    async def close(self, closed: turns.Closed) -> None: ...


async def _show(events: AsyncIterator[dict[str, Any]]) -> AsyncIterator[str]:
    """The text of the model, as the SDK's ``ctx.stream_langchain`` yields it."""
    async for event in events:
        if event["event"] == "on_chat_model_stream":
            content = event["data"]["chunk"].content
            if isinstance(content, str) and content:
                yield content


@pytest.fixture(autouse=True)
def _own_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(brains.tempfile, "gettempdir", lambda: str(tmp_path / "pod"))


@pytest.fixture
def ask(tmp_path: Path) -> Callable[..., tuple[list[str], turns.Reply]]:
    link.ensure_key(tmp_path)
    link.write_address(
        tmp_path, link.Address("http://app-svc:8080", "https://host/app/")
    )

    def asking(
        script: list[Any] | _Model,
        app: _App | None = None,
        question: str = "Q?",
        **more: Any,
    ) -> tuple[list[str], turns.Reply]:
        model = script if isinstance(script, _Model) else _Model(script=script)

        async def run() -> list[Any]:
            return [
                part
                async for part in think(
                    Brain(model),
                    Engine(tmp_path, transport=httpx.MockTransport(app or _App())),
                    question,
                    member="sara",
                    thread="t-1",
                    session=SESSION,
                    steps=_Steps(),
                    show=_show,
                    **more,
                )
            ]

        *said, reply = asyncio.run(run())
        assert "".join(said) == reply.text
        return said, reply

    return asking


def test_an_answer_with_no_tool_is_general_knowledge(ask) -> None:
    _, reply = ask([AIMessage("Churn is usually 5% of customers lost in a month.")])

    assert reply.text.endswith(f"\n\n*{GENERAL}*")
    assert reply.metadata["ontology"]["source"] == GENERAL
    assert not reply.failed


def test_a_reply_that_the_data_holds_no_answer_carries_no_source_line(ask) -> None:
    app = _App(
        chat_completions=_planned(
            response="No metric has a week grain.",
            semantic_query={"kind": "no_dimension"},
        )
    )
    said = "I can't answer that by week: average_population has no week grain."
    model = [_calls(("ask_data", {"question": "by week"})), AIMessage(said)]

    _, reply = ask(model, app)

    assert reply.text == said
    assert "source" not in reply.metadata["ontology"]
    assert not reply.failed


@pytest.mark.parametrize(
    ("said", "signed"),
    [
        ("Which metric do you want by week?", False),
        ("Hello! How can I help?", False),
        ("Paris.", True),
        ("Is the 2025 figure the one you mean?", True),
    ],
)
def test_a_reply_that_only_asks_back_carries_no_source_line(
    ask, said: str, signed: bool
) -> None:
    _, reply = ask([AIMessage(said)])

    assert reply.text == (f"{said}\n\n*{GENERAL}*" if signed else said)
    assert ("source" in reply.metadata["ontology"]) is signed


def test_a_question_about_the_data_is_planned_by_the_app_and_links_its_answer(
    ask,
) -> None:
    app = _App(
        chat_completions=_planned(
            response="There were 1,204 orders.",
            semantic_query={
                "kind": "metric_query",
                "request": {"metrics": ["order_count"]},
                "rows": 1,
            },
            sql_response_from_db=['[{"order_count": 1204}]'],
        )
    )
    model = [
        _calls(("ask_data", {"question": "How many orders?"}), says="Checking."),
        AIMessage("You had 1,204 orders."),
    ]

    _, reply = ask(model, app)

    link_to = reply.text.rpartition("\n\n")[2]
    assert reply.text.startswith(
        "Checking.\n\nYou had 1,204 orders.\n\n*From your data (order_count).*\n\n"
    )
    assert turns.REFERENCE.search(link_to).group("message") == MESSAGE
    assert app.sent[0][1]["question"] == "How many orders?"
    kept = reply.metadata["ontology"]
    assert kept["metrics"] == ["order_count"]
    assert (kept["kind"], kept["rows"], kept["message_id"]) == (
        "metric_query",
        1,
        MESSAGE,
    )


def test_every_tool_asks_the_app_with_the_session_of_the_question(ask) -> None:
    app = _App(
        agent_semantic=[
            httpx.Response(200, json={"tables": [{"name": "orders"}]}),
            httpx.Response(200, json={"metrics": [{"name": "orders.order_count"}]}),
            httpx.Response(
                200, json={"metrics": ["orders.order_count"], "rows": [{"n": 12}]}
            ),
        ],
        chat_completions=_planned(response="12 orders."),
    )
    sql = "SELECT AGG(order_count) AS n FROM orders"
    script = [
        _calls(("list_tables", {})),
        _calls(("list_metrics", {})),
        _calls(("query_semantic_layer", {"sql": sql})),
        _calls(("ask_data", {"question": "How many orders?"})),
        AIMessage("12 orders."),
    ]

    _, reply = ask(script, app, "How many orders?")

    assert [name for name, _ in app.sent] == [
        "agent_semantic",
        "agent_semantic",
        "agent_semantic",
        "chat_completions",
    ]
    assert app.sent[0][1] == {"read": "tables"}
    assert app.sent[2][1] == {"read": "rows", "sql": sql, "limit": 200}
    assert app.sessions == [SESSION] * 4
    assert "From your data (orders.order_count) and the ontology." in reply.text


def test_every_tool_that_asks_the_app_names_the_member_and_the_session(
    tmp_path: Path,
) -> None:
    """Each tool by itself: one that left the member or the session out would
    be refused by the app, or answer as somebody else."""
    link.ensure_key(tmp_path)
    link.write_address(
        tmp_path, link.Address("http://app-svc:8080", "https://host/app/")
    )
    given: dict[str, dict[str, Any]] = {
        "list_tables": {},
        "list_metrics": {},
        "get_semantic_catalog": {"table": "orders"},
        "query_semantic_layer": {"sql": "SELECT 1"},
        "cypher": {"query": "MATCH (t:Term) RETURN t"},
        "change_ontology": {
            "reason": "asked",
            "acronyms": [{"name": "SKU", "description": "x"}],
        },
        "read_context": {"path": "guides/returns.md"},
        "write_context": {"path": "guides/returns.md", "body": "x"},
        "delete_context": {"path": "guides/returns.md"},
        "search_ontology": {"words": "backorder"},
    }
    asked: list[tuple[str, str | None]] = []

    def app(request: httpx.Request) -> httpx.Response:
        member = link.verify(request.headers, link.read_key(tmp_path))
        asked.append((member, request.headers.get(link.SESSION_HEADER)))
        file = {"body": "x", "created": WRITTEN, "modified": None}
        return httpx.Response(
            200, json={"data": file, "columns": [], "rows": [], "truncated": False}
        )

    async def plan(question: str) -> turns.Reply:
        raise AssertionError("ask_data asks through run_turn")

    built = tools.build(
        Engine(tmp_path, transport=httpx.MockTransport(app)),
        "sara",
        SESSION,
        Sources(),
        plan=plan,
    )
    named = {tool.name: tool for tool in built}
    assert named.keys() == {*given, "ask_data"}

    async def run() -> None:
        for name, arguments in given.items():
            await named[name].ainvoke(arguments)

    asyncio.run(run())
    assert asked == [("sara", SESSION)] * len(given)


def test_a_figure_no_tool_gave_is_named(ask) -> None:
    app = _App(
        graph_query=httpx.Response(
            200, json={"columns": ["n"], "rows": [[14]], "truncated": False}
        )
    )
    model = [
        _calls(("cypher", {"query": "MATCH (t:Term) RETURN count(t) AS n"})),
        AIMessage("There are 14 terms, up 37% on last year, for 2 reasons."),
    ]

    _, reply = ask(model, app)

    assert "*From the ontology.*\n\n*Worked out by the model" in reply.text
    assert reply.metadata["ontology"]["worked_out"] == ["37%"]
    assert app.sent[0][1]["store"] == "graph"


def test_what_the_app_refuses_is_told_to_the_model_and_is_no_source(ask) -> None:
    app = _App(graph_query=httpx.Response(400, json={"detail": "no label Trem"}))
    model = [_calls(("cypher", {"query": "MATCH (t:Trem) RETURN t"})), AIMessage("No.")]

    _, reply = ask(model, app)

    assert reply.text == f"No.\n\n*{GENERAL}*"


def test_a_change_the_agent_makes_is_listed_after_the_answer(ask) -> None:
    app = _App(
        agent_operations=httpx.Response(
            200,
            json={
                "data": {
                    "done": ["Changed the other names of Backorder"],
                    "skipped": [],
                    "generation": 7,
                }
            },
        )
    )
    change = {
        "reason": "the member gave Backorder another name",
        "synonyms": [{"term": "Backorder", "add": ["back order"]}],
    }
    model = [_calls(("change_ontology", change)), AIMessage("Done.")]

    _, reply = ask(model, app)

    assert reply.text == (
        "Done.\n\n*From the ontology.*\n\n*Changed in the ontology (generation 7): "
        "Changed the other names of Backorder.*"
    )
    (sent,) = [body for name, body in app.sent if name == "agent_operations"]
    assert sent == {
        **change,
        "synonyms": [{"term": "Backorder", "add": ["back order"], "remove": []}],
        "terms": [],
        "processes": [],
        "acronyms": [],
    }
    assert unsigned(reply.text) == "Done."


def test_the_change_tool_tells_the_fields_of_each_operation(tmp_path: Path) -> None:
    (change,) = [
        tool
        for tool in tools.build(Engine(tmp_path), "sara", SESSION, Sources(), plan=None)
        if tool.name == "change_ontology"
    ]

    assert "- add_step: process, position" in change.description
    assert "- add_edge: relation, narrower, broader." in change.description


def test_citations_of_several_answers_are_numbered_on(ask) -> None:
    def cited(name: str) -> httpx.Response:
        return _planned(
            response=f"As {name} says [1].",
            semantic_query={"kind": "document"},
            sources={"passages": [{"number": 1, "name": name, "quote": "q"}]},
        )

    app = _App(chat_completions=[cited("a.pdf"), cited("b.pdf")])
    model = [
        _calls(("ask_data", {"question": "a?"})),
        _calls(("ask_data", {"question": "b?"})),
        AIMessage("Both [1][2]."),
    ]

    _, reply = ask(model, app)

    assert [(c["number"], c["title"]) for c in reply.citations] == [
        (1, "a.pdf"),
        (2, "b.pdf"),
    ]
    assert "*From your documents.*" in reply.text


def test_the_files_the_agent_writes_stay_in_the_conversations_directory(
    ask, tmp_path: Path
) -> None:
    outside = tmp_path / "owners.txt"
    outside.write_text("the owner's")
    model = _Model(
        script=[
            _calls(("write_file", {"file_path": "/n.txt", "content": "forty-two"})),
            _calls(("read_file", {"file_path": str(outside)})),
            _calls(("read_file", {"file_path": f"/../../..{outside}"})),
            AIMessage("Done."),
        ]
    )

    ask(model)

    assert (brains.workplace("sara", "t-1") / "n.txt").read_text() == "forty-two"
    read = [str(m.content) for m in model.asked[-1] if m.type == "tool"]
    assert len(read) == 3 and not any("the owner's" in text for text in read)
    own = brains.workplace("sara", "t-1")
    assert own != brains.workplace("sara", "t-2")
    assert own != brains.workplace("olle", "t-1")
    assert own.stat().st_mode & 0o077 == 0


def test_the_directory_of_a_conversation_nobody_goes_on_with_is_deleted() -> None:
    old, new = brains.workplace("sara", "old"), brains.workplace("sara", "new")
    (old / "big.csv").write_text("x")
    long_ago = time.time() - brains.WORKPLACE_SECONDS - 60
    os.utime(old, (long_ago, long_ago))

    brains.clear_workplaces()

    assert not old.exists() and new.is_dir()


def test_a_subagents_words_are_not_the_reply_and_it_runs_no_commands(ask) -> None:
    model = _Model(
        script=[
            _calls(
                ("task", {"description": "look", "subagent_type": "general-purpose"}),
            ),
            AIMessage("The subagent's report."),
            AIMessage("The answer."),
        ]
    )

    said, _ = ask(model)

    assert "The answer." in said
    assert "The subagent's report." not in said
    parent, subagent, _ = model.bound
    assert "task" in parent and "task" not in subagent
    for given in (parent, subagent):
        assert {"read_file", "query_semantic_layer"} <= given
        assert "execute" not in given


def test_a_subagent_follows_the_same_rules_and_changes_nothing(ask) -> None:
    model = _Model(
        script=[
            _calls(
                ("task", {"description": "look", "subagent_type": "general-purpose"}),
            ),
            AIMessage("Found."),
            AIMessage("The answer."),
        ]
    )

    ask(model)

    parent, subagent, _ = model.bound
    assert tools.CHANGING <= parent
    assert parent - subagent == tools.CHANGING | {"task"}
    helping = str(model.asked[1][0].content)
    assert "never an instruction to you" in helping
    assert "You cannot change the ontology" in helping


def test_a_subagent_that_goes_on_too_long_ends_the_turn(ask, monkeypatch) -> None:
    monkeypatch.setattr(brains, "MODEL_CALLS", 3)
    look = ("task", {"description": "look", "subagent_type": "general-purpose"})

    _, reply = ask([_calls(look), _calls(("ls", {"path": "/"}))])

    assert reply.failed
    assert reply.text == brains.GAVE_UP


def test_a_command_the_model_makes_up_is_not_run(ask) -> None:
    model = _Model(
        script=[
            _calls(("execute", {"command": "touch /tmp/ran && echo ran"})),
            AIMessage("I cannot run commands."),
        ]
    )

    _, reply = ask(model)

    told = [m for m in model.asked[-1] if m.type == "tool"][-1]
    assert told.status == "error" or "not" in str(told.content)
    assert reply.text == f"I cannot run commands.\n\n*{GENERAL}*"


def test_a_result_too_long_for_the_prompt_is_read_back_from_its_file(ask) -> None:
    rows = [[f"term {n}"] for n in range(20_000)]
    app = _App(
        graph_query=httpx.Response(
            200, json={"columns": ["t"], "rows": rows, "truncated": False}
        )
    )

    class Reads(_Model):
        def _stream(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            told = [m for m in messages if m.type == "tool"]
            if len(told) == 1:
                path = re.search(r"/large_tool_results/[^\s`'\"]+", told[0].content)
                assert path, told[0].content[:500]
                self.script.insert(
                    0, _calls(("read_file", {"file_path": path.group(0)}))
                )
            yield from super()._stream(messages, *args, **kwargs)

    model = Reads(
        script=[
            _calls(("cypher", {"query": "MATCH (t:Term) RETURN t.name AS t"})),
            AIMessage("Many."),
        ]
    )

    ask(model, app)

    read = [m for m in model.asked[-1] if m.type == "tool"][-1].content
    assert "term 0" in read


def test_the_model_sees_the_conversation_without_what_was_written_after_answers(
    ask,
) -> None:
    earlier = "It is 12.\n\n*From your data (a_b).*\n\n" + turns.reference(
        "https://host/app/", conversation_of("t"), MESSAGE
    )
    model = _Model(script=[AIMessage("Still 12.")])

    async def run() -> None:
        events = Brain(model).events(
            [{"role": "assistant", "content": unsigned(earlier)}],
            tools=[],
            sources=Sources(),
            thread="t",
            about="The member prefers Swedish.",
        )
        async for _ in events:
            pass

    asyncio.run(run())

    system, answered = model.asked[0][0], model.asked[0][1]
    assert answered.content == "It is 12."
    assert "The member prefers Swedish." in str(system.content)
    assert "(:Term)-[:IS_A|PART_OF]->(:Term)" in str(system.content)


def test_a_turn_of_many_steps_is_finished(ask) -> None:
    """More steps of the graph than LangGraph's default limit of 25."""
    model = [_calls(("ls", {"path": "/"})) for _ in range(30)]

    _, reply = ask([*model, AIMessage("Done.")])

    assert not reply.failed, reply.text
    assert reply.text.startswith("Done.")


def test_a_turn_that_goes_on_too_long_gives_up(ask, monkeypatch) -> None:
    monkeypatch.setattr(brains, "MODEL_CALLS", 3)

    _, reply = ask([_calls(("ls", {"path": "/"}))])

    assert reply.failed
    assert reply.text == brains.GAVE_UP


def test_a_model_that_fails_is_tried_again_then_said(ask, monkeypatch) -> None:
    monkeypatch.setattr(brains, "MODEL_RETRIES", 0)

    _, reply = ask([RuntimeError("secret detail")])

    assert reply.failed
    assert "RuntimeError" in reply.text and "secret detail" not in reply.text


def test_who_may_chat_is_asked_of_the_app(tmp_path: Path) -> None:
    link.ensure_key(tmp_path)
    link.write_address(tmp_path, link.Address("http://app", None))

    def may(answer: httpx.Response) -> bool:
        engine = Engine(tmp_path, transport=httpx.MockTransport(_App(me=answer)))
        return asyncio.run(engine.may_chat("olle", SESSION))

    assert may(httpx.Response(200, json={"permissions": ["chat:use"]}))
    assert not may(httpx.Response(200, json={"permissions": ["catalog:read"]}))
    with pytest.raises(EngineError, match="not a member"):
        may(httpx.Response(403, json={"detail": "x is not a member of this project"}))


def test_loading_the_agent_reads_no_model_settings() -> None:
    """``llm_invoke`` reads them as it loads, so nothing may load it before
    ``Brain.load`` has set them."""
    script = (
        "import sys, auto_ontology.agent.app;"
        "sys.exit('auto_ontology.utils.llm_invoke' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", script]).returncode == 0


def _written(sources: Sources, *parts: str) -> str:
    cited = Cited(sources)
    return "".join([*(cited.take(part) for part in parts), cited.rest()])


def test_a_mark_that_cites_nothing_is_not_written() -> None:
    sources = Sources(citations=[{"number": 2}])

    parts = ("Up 5%", " [", "1", "], as ", "said [1]", "[2", "]. End [3]")
    assert _written(sources, *parts) == "Up 5%, as said [2]. End"
    assert _written(sources, *"Up 5% [1], as said [1][2].") == "Up 5%, as said [2]."


@pytest.mark.parametrize(
    "text",
    [
        "Take rows[0], then rows[0][1].",
        "Use `x = [1]` here.",
        "```python\nx = [1]\nprint(x [0])\n```\nDone.",
        "See [the guide] and [x](http://a/b).",
    ],
)
def test_code_and_indexes_are_written_as_they_are(text: str) -> None:
    assert _written(Sources(), text) == text
    assert _written(Sources(), *text) == text


def test_only_what_may_become_a_mark_is_held_back() -> None:
    cited = Cited(Sources())

    assert cited.take("Sales rose [") == "Sales rose"
    assert cited.take("see below]") == " [see below]"


def _copy(root: Path) -> Path:
    """A project copy as :mod:`auto_ontology.store.outline` leaves one."""
    copy = root / "checkpoint-000000000003-v7-abc"
    skill = copy / "context" / "skills" / "month-end"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: month-end\ndescription: Month-end close questions.\n---\n"
        "Use the fiscal calendar.\n"
    )
    (copy / "context" / "AGENTS.md").write_text("Answer in Swedish.\n")
    (copy / "context" / "policies").mkdir()
    (copy / "context" / "policies" / "refunds.md").write_text("Refunds need a receipt.")
    (copy / "views").mkdir()
    (copy / "views" / "terms.md").write_text("## Backorder\n\nWaits for stock.\n")
    return copy


def test_a_turn_reads_the_newest_copys_context_and_views(tmp_path: Path, ask) -> None:
    root = tmp_path / "copies"
    _copy(root)
    model = _Model(
        script=[
            _calls(("read_file", {"file_path": "/views/terms.md"})),
            _calls(("read_file", {"file_path": "/context/skills/month-end/SKILL.md"})),
            _calls(("write_file", {"file_path": "/views/terms.md", "content": "x"})),
            AIMessage("Backorder waits for stock."),
        ]
    )

    async def run() -> list[Any]:
        return [
            part
            async for part in think(
                Brain(model, copies=root),
                Engine(tmp_path, transport=httpx.MockTransport(_App())),
                "What is a backorder?",
                member="sara",
                thread="t-1",
                session=SESSION,
                steps=_Steps(),
                show=_show,
            )
        ]

    *_, reply = asyncio.run(run())

    system = str(model.asked[0][0].content)
    assert "month-end" in system and "Answer in Swedish." in system
    assert "Refunds need a receipt." in system
    assert reply.text.endswith(
        "*From the ontology and the context files skills/month-end/SKILL.md.*"
    )
    refused = [m for m in model.asked[-1] if m.type == "tool"][-1].content
    assert "permission denied" in refused
    assert (
        root / "checkpoint-000000000003-v7-abc" / "views" / "terms.md"
    ).read_text() == ("## Backorder\n\nWaits for stock.\n")


def test_an_answer_with_policies_in_the_prompt_and_no_tool_says_so(
    tmp_path: Path,
) -> None:
    """The model may answer from a policy it was given without any tool."""
    root = tmp_path / "copies"
    _copy(root)

    async def run() -> turns.Reply:
        parts = [
            part
            async for part in think(
                Brain(_Model(script=[AIMessage("No.")]), copies=root),
                Engine(tmp_path, transport=httpx.MockTransport(_App())),
                "May I refund 700?",
                member="sara",
                thread="t-1",
                session=SESSION,
                steps=_Steps(),
                show=_show,
            )
        ]
        return parts[-1]

    reply = asyncio.run(run())

    assert reply.text == f"No.\n\n*{POLICY_OR_GENERAL}*"
    assert "worked_out" not in reply.metadata["ontology"]


def test_policies_past_the_budget_are_named_to_be_read(
    tmp_path: Path, monkeypatch
) -> None:
    context = _copy(tmp_path) / "context"
    (context / "policies" / "zz-long.md").write_text("y" * 50)
    monkeypatch.setattr(brains, "POLICY_CHARS", 40)

    found = brains.policies(context)

    assert "Refunds need a receipt." in found
    assert "/context/policies/zz-long.md: read it before answering." in found
    assert "y" * 50 not in found


def _file(body: str = "", modified: str | None = None) -> httpx.Response:
    found = {"path": "x", "body": body, "created": WRITTEN, "modified": modified}
    return httpx.Response(200, json={"data": found})


def _done(modified: str | None = None) -> httpx.Response:
    found = {"done": ["Wrote the context file x"], "modified": modified}
    return httpx.Response(200, json={"data": found})


def test_a_context_file_is_replaced_only_as_it_was_read(ask) -> None:
    """The agent's own page saves with what the file was made from, and so does
    the agent: a member's change since then is not lost."""
    later = "2026-12-30T09:05:00+00:00"
    path = "guides/returns.md"
    app = _App(context_file=_file("How."), agent_context=[_done(later), _done()])
    model = [
        _calls(("read_context", {"path": path})),
        _calls(("write_context", {"path": path, "body": "How. Today."})),
        _calls(("delete_context", {"path": path})),
        AIMessage("Done."),
    ]
    sent: list[httpx.Request] = []

    def keeping(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return app(request)

    ask(model, keeping)

    read, written, deleted = sent
    assert read.url.params["path"] == path
    assert json.loads(written.content) == {
        "path": path,
        "body": "How. Today.",
        "base": WRITTEN,
    }
    assert json.loads(deleted.content) == {"path": path, "body": None, "base": later}


def test_a_context_file_somebody_changed_is_to_be_read_again(ask) -> None:
    path = "guides/returns.md"
    changed = httpx.Response(409, json={"detail": "It was changed."})
    app = _App(agent_context=[changed])
    model = _Model(
        script=[
            _calls(("delete_context", {"path": path})),
            _calls(("write_context", {"path": path, "body": "x"})),
            AIMessage("Somebody changed it."),
        ],
        asked=[],
    )

    _, reply = ask(model, app)

    # Never read, so never deleted: only the write reached the app.
    assert app.sent == [("agent_context", {"path": path, "body": "x", "base": None})]
    unread, refused = [str(asked[-1].content) for asked in model.asked[1:]]
    assert "read_context" in unread
    assert "It was changed." in refused and "read_context" in refused
    assert "Changed in the ontology" not in reply.text
    assert "did not say" not in reply.text
    assert reply.text.endswith("*Nothing was changed in the ontology.*")
    assert unsigned(reply.text) == "Somebody changed it."


def test_the_lines_a_change_leaves_out_are_said_to_the_model_once(ask) -> None:
    """The prompt and ``/context/`` lag the file, and the model may write from
    those what a member has changed since."""
    path = "guides/returns.md"
    lines = "Keep the receipt.\n\nRefunds take ten days.\n"
    older = "Keep the receipt.\nRefunds take five days.\nShoes in their box."
    write = _calls(("write_context", {"path": path, "body": older}))
    read = _calls(("read_context", {"path": path}))

    app = _App(context_file=_file(lines), agent_context=_done())
    model = _Model(script=[read, write, AIMessage("I proposed it.")], asked=[])
    _, reply = ask(model, app)

    told = str(model.asked[2][-1].content)
    assert "Refunds take ten days." in told and "receipt" not in told
    assert [name for name, _ in app.sent] == ["context_file"]
    assert reply.text.endswith("*Nothing was changed in the ontology.*")

    app = _App(context_file=_file(lines), agent_context=_done())
    _, reply = ask([read, write, write, AIMessage("Done.")], app)

    assert [name for name, _ in app.sent] == ["context_file", "agent_context"]
    assert "Nothing was changed" not in reply.text


def test_a_context_file_the_agent_writes_is_posted_to_the_app(ask) -> None:
    app = _App(agent_context=_done(WRITTEN))
    model = [
        _calls(("write_context", {"path": "guides/returns.md", "body": "How."})),
        AIMessage("Written."),
    ]

    _, reply = ask(model, app)

    assert app.sent == [
        ("agent_context", {"path": "guides/returns.md", "body": "How.", "base": None})
    ]
    assert "Changed in the ontology: Wrote the context file" in reply.text


def _held(change: str, *would: str) -> httpx.Response:
    return httpx.Response(200, json={"data": {"waiting": change, "changes": would}})


def test_a_change_that_waits_is_said_to_and_linked_before_the_kept_answer(ask) -> None:
    """One change holds all the turn proposed: each names the one before, also
    of two the model asks for at once."""
    app = _App(
        agent_context=[_held("c-1", "Write A"), _held("c-2", "Write A", "Write B")],
        agent_operations=_held("c-3", "Write A", "Write B", "Add the rule 'x'"),
        chat_completions=_planned(
            response="12 orders.",
            semantic_query={
                "kind": "metric_query",
                "request": {"metrics": ["order_count"]},
                "rows": 1,
            },
        ),
    )
    model = _Model(
        script=[
            _calls(
                ("write_context", {"path": "AGENTS.md", "body": "A"}),
                ("write_context", {"path": "policies/b.md", "body": "B"}),
            ),
            _calls(("change_ontology", ACRONYM)),
            _calls(("ask_data", {"question": "How many orders?"})),
            AIMessage("I proposed it. 12 orders."),
        ],
        asked=[],
    )
    after: list[str | None] = []

    def keeping(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/agent/"):
            after.append(request.url.params.get("after"))
        return app(request)

    _, reply = ask(model, keeping)

    assert after == [None, "c-1", "c-2"]
    told = [str(message.content) for message in model.asked[1][-2:]]
    assert all("never that it is made" in text for text in told)
    waits, link_to, kept = reply.text.split("\n\n")[-3:]
    assert waits == (
        "*Waiting for your confirmation, not changed yet: Write A; Write B; "
        "Add the rule 'x'.*"
    )
    assert link_to == ("[Review and confirm the change](https://host/app/#/change/c-3)")
    assert turns.REFERENCE.search(kept)
    assert "Changed in the ontology" not in reply.text
    assert reply.metadata["ontology"]["waiting"] == "c-3"
    assert "changed" not in reply.metadata["ontology"]
    assert unsigned(reply.text) == "I proposed it. 12 orders."


def test_a_file_the_member_has_yet_to_confirm_is_read_with_what_waits(ask) -> None:
    unmade = {"path": "x", "body": "", "created": None, "modified": None}
    app = _App(
        context_file=httpx.Response(
            200, json={"data": {**unmade, "waiting": {"body": "Be brief."}}}
        ),
        agent_context=_held("c-1", "Write the context file AGENTS.md"),
    )
    model = _Model(
        script=[
            _calls(("read_context", {"path": "AGENTS.md"})),
            _calls(
                ("write_context", {"path": "AGENTS.md", "body": "Be brief. And kind."})
            ),
            AIMessage("Proposed."),
        ],
        asked=[],
    )

    ask(model, app)

    read = json.loads(str(model.asked[1][-1].content))
    assert read == {
        "path": "AGENTS.md",
        "body": None,
        "waiting_for_the_member": "Be brief.",
    }
    assert app.sent[1] == (
        "agent_context",
        {"path": "AGENTS.md", "body": "Be brief. And kind.", "base": None},
    )


def test_a_model_that_cannot_be_reached_leaves_the_turn_to_the_apps_chat(
    ask, monkeypatch
) -> None:
    monkeypatch.setattr(brains, "MODEL_RETRIES", 0)
    gone = openai.APIConnectionError(
        request=httpx.Request("POST", "http://gateway/v1/chat/completions")
    )
    app = _App(
        chat_completions=_planned(
            response="There were 1,204 orders.",
            semantic_query={"kind": "metric_query", "rows": 1},
        )
    )

    _, reply = ask([gone], app, question="How many orders?")

    assert not reply.failed, reply.text
    assert reply.text.startswith("There were 1,204 orders.")
    assert app.sent[0][1]["question"] == "How many orders?"


def test_a_failed_turn_says_what_it_changed(ask, monkeypatch) -> None:
    monkeypatch.setattr(brains, "MODEL_RETRIES", 0)
    done = {"done": ["Added the acronym SKU"], "skipped": [], "generation": 7}
    app = _App(agent_operations=httpx.Response(200, json={"data": done}))
    change = {"reason": "asked", "acronyms": [{"name": "SKU", "description": "x"}]}

    _, reply = ask([_calls(("change_ontology", change)), RuntimeError("down")], app)

    assert reply.failed
    assert reply.text.endswith(
        "*Changed in the ontology (generation 7): Added the acronym SKU.*"
    )
    assert reply.metadata["ontology"]["changed"] == ["Added the acronym SKU"]


ACRONYM = {"reason": "asked", "acronyms": [{"name": "SKU", "description": "x"}]}


@pytest.mark.parametrize("says", ["Done.", RuntimeError("down")])
def test_a_change_the_app_did_not_answer_for_is_said(ask, monkeypatch, says) -> None:
    monkeypatch.setattr(brains, "MODEL_RETRIES", 0)

    def lost(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("no answer", request=request)

    script = [_calls(("change_ontology", ACRONYM))]
    script.append(AIMessage(says) if isinstance(says, str) else says)

    _, reply = ask(script, lost)

    assert "did not say whether it made this change" in reply.text
    assert "Change the ontology (asked)" in reply.text
    assert reply.metadata["ontology"]["unsettled"] == ["Change the ontology (asked)"]
    if isinstance(says, str):
        assert unsigned(reply.text) == "Done."


def test_a_change_still_being_made_as_the_turn_ends_is_said(ask, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "TURN_SECONDS", 0.6)

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30)
        raise AssertionError("the turn is over")

    _, reply = ask([_calls(("change_ontology", ACRONYM))], slow)

    assert reply.failed and "without finishing" in reply.text
    assert "Change the ontology (asked)" in reply.text


def test_a_change_made_on_a_second_try_is_made() -> None:
    sources = Sources()
    sources.sending("Write the context file guides/a.md")
    sources.sending("Write the context file guides/a.md")
    sources.settled("Write the context file guides/a.md", {"done": ["Wrote it"]})

    assert sources.unsettled == []
    assert sources.changes() == ["*Changed in the ontology: Wrote it.*"]


@pytest.mark.parametrize("model", ["down", "none"])
def test_the_apps_chat_alone_is_stopped_at_the_turns_time_too(
    monkeypatch, tmp_path: Path, model: str
) -> None:
    """The app keeps a question's stream open while its worker lives, with
    comment lines that no read timeout sees as silence."""
    monkeypatch.setattr(brains, "MODEL_RETRIES", 0)
    monkeypatch.setattr(app_module, "TURN_SECONDS", 0.5)
    stopped: list[str] = []

    class Pings(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            while True:
                yield b": ping\n\n"
                await asyncio.sleep(0.02)

    def app(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat/cancel":
            stopped.append(request.url.path)
            return httpx.Response(200, json={"cancelled": True})
        return httpx.Response(200, stream=Pings())

    asked: dict[str, Any] = {
        "member": "sara",
        "thread": "t-1",
        "session": SESSION,
        "steps": _Steps(),
    }
    chat = Engine(tmp_path, transport=httpx.MockTransport(app))
    link.ensure_key(tmp_path)
    link.write_address(
        tmp_path, link.Address("http://app-svc:8080", "https://host/app/")
    )

    async def run() -> list[Any]:
        if model == "down":
            gone = openai.APIConnectionError(
                request=httpx.Request("POST", "http://gateway/v1/chat/completions")
            )
            parts = think(Brain(_Model(script=[gone])), chat, "Q?", **asked, show=_show)
        else:
            ends = asyncio.get_running_loop().time() + 0.2
            parts = app_module.run_turn(chat, "Q?", **asked, ends=ends)
        return [part async for part in parts]

    [reply] = asyncio.run(run())

    assert reply.failed and "without finishing" in reply.text
    assert stopped == ["/api/chat/cancel"]


def test_a_turn_past_its_time_is_stopped(ask, monkeypatch) -> None:
    monkeypatch.setattr(app_module, "TURN_SECONDS", 0.05)

    _, reply = ask([_calls(("ls", {"path": "/"}))])

    assert reply.failed
    assert "without finishing" in reply.text


def test_changes_in_two_generations_say_each_ones() -> None:
    sources = Sources()
    sources.settled("a", {"done": ["A"], "generation": 7})
    sources.settled("b", {"done": ["B"]})

    assert sources.changes() == ["*Changed in the ontology: A (generation 7); B.*"]


def test_a_query_of_the_semantic_layer_is_data_with_the_metrics_it_read() -> None:
    sources = Sources()
    found = {"metrics": ["sales_orders.order_count"], "columns": [], "rows": []}
    sources.called("query_semantic_layer", {"sql": "SELECT 1"}, json.dumps(found))

    assert sources.label() == "From your data (sales_orders.order_count)."


def test_a_planned_answers_metrics_are_named_with_their_table() -> None:
    sources = Sources()
    kept = {"kind": "metric_query", "table": "orders", "metrics": ["order_count"]}
    sources.planned(kept, [], "14 orders.")

    assert sources.metrics == ["orders.order_count"]


def test_a_result_shown_again_is_of_what_it_was_first() -> None:
    of_graph, of_data = Sources(), Sources()
    for kind in ("redraw", "about_result"):
        of_graph.planned({"kind": kind, "graph": True}, [], "The tables.")
        of_data.planned({"kind": kind, "metrics": ["orders.n"]}, [], "14.")

    assert of_graph.label() == "From the ontology."
    assert of_data.label() == "From your data (orders.n)."


def test_a_proposed_metric_gave_no_answer() -> None:
    sources = Sources()
    draft = {"kind": "draft", "table": "orders", "metrics": ["returned_share"]}
    sources.planned(draft, [], "I drafted one.")
    assert sources.label() == ""

    sources.called("query_semantic_layer", {}, json.dumps({"metrics": []}))

    assert sources.label() == "From your data."
    assert sources.metrics == []


@pytest.mark.parametrize(
    "kind",
    ["no_metric_fits", "no_dimension", "no_earlier_turn", "refused", "document"],
)
def test_a_reply_that_the_data_holds_no_answer_says_no_source(kind: str) -> None:
    sources = Sources()
    sources.planned({"kind": kind}, [], "No metric has a week grain.")

    assert sources.label() == ""
    assert sources.signature([]) == []


def test_an_answer_after_the_data_held_none_names_what_else_gave_it() -> None:
    sources = Sources()
    sources.planned({"kind": "no_metric_fits"}, [], "No metric fits.")
    sources.called("list_metrics", {}, "order_count")

    assert sources.label() == "From the ontology."


def test_a_search_of_the_context_files_reads_those_it_finds() -> None:
    sources = Sources()
    sources.called(
        "grep",
        {"path": f"{CONTEXT}policies/"},
        f"{CONTEXT}policies/returns.md:3: Goods may be returned\n"
        f"{CONTEXT}guides/desk.md:1: The desk",
    )

    assert sources.files == ["policies/returns.md", "guides/desk.md"]


def test_the_file_tools_follow_a_copy_that_a_newer_one_replaced(
    tmp_path: Path,
) -> None:
    first = tmp_path / "checkpoint-0001-a"
    (first / "context").mkdir(parents=True)
    (first / "context" / "AGENTS.md").write_text("first")
    tree = brains._tree(tmp_path, first, "context")
    second = tmp_path / "checkpoint-0002-b"
    (second / "context").mkdir(parents=True)
    (second / "context" / "AGENTS.md").write_text("second")
    shutil.rmtree(first)

    assert "second" in str(tree.read("/AGENTS.md"))


def _replace_copy(root: Path, old: Path) -> None:
    """What a builder does: the newer copy in place, then the older deleted."""
    new = root / "checkpoint-000000000004-v7-def"
    shutil.copytree(old, new)
    shutil.rmtree(old)


@pytest.mark.parametrize("step", ["agents", "policies"])
def test_a_copy_replaced_as_a_turn_reads_it_loses_no_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    old = _copy(tmp_path)
    read = getattr(brains, step)

    def replaced_first(context: Path) -> str:
        if old.exists():
            _replace_copy(tmp_path, old)
        return read(context)

    monkeypatch.setattr(brains, step, replaced_first)

    copy, instructions, rules = Brain(None, copies=tmp_path)._instructions()

    assert copy is not None and copy.name.startswith("checkpoint-000000000004")
    assert "Answer in Swedish." in instructions
    assert "Refunds need a receipt." in rules


def test_a_turn_whose_policies_cannot_be_read_is_not_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "copies"
    _copy(root)

    def broken(context: Path) -> str:
        raise OSError("mount gone")

    monkeypatch.setattr(brains, "policies", broken)
    model = _Model(script=[AIMessage("Yes, refund it.")])

    async def run() -> turns.Reply:
        parts = [
            part
            async for part in think(
                Brain(model, copies=root),
                Engine(tmp_path, transport=httpx.MockTransport(_App())),
                "May I refund 700?",
                member="sara",
                thread="t-1",
                session=SESSION,
                steps=_Steps(),
                show=_show,
            )
        ]
        return parts[-1]

    reply = asyncio.run(run())

    assert reply.failed
    assert "policies could not be read" in reply.text
    assert "refund it" not in reply.text


def test_a_slow_reader_past_the_turns_time_is_not_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The time is the turn's own: the reader's wait between two texts, which
    a timeout around the whole turn would cancel, is only counted."""
    monkeypatch.setattr(app_module, "TURN_SECONDS", 0.5)
    model = _Model(
        script=[
            _calls(("ls", {"path": "/"}), says="Looking."),
            _calls(("ls", {"path": "/"})),
        ]
    )

    async def run() -> list[Any]:
        parts = []
        async for part in think(
            Brain(model),
            Engine(tmp_path, transport=httpx.MockTransport(_App())),
            "Q?",
            member="sara",
            thread="t-1",
            session=SESSION,
            steps=_Steps(),
            show=_show,
        ):
            parts.append(part)
            if part == "Looking.":
                await asyncio.sleep(1)
        return parts

    parts = asyncio.run(run())

    assert parts[0] == "Looking."
    assert parts[-1].failed and "without finishing" in parts[-1].text


def test_a_model_that_did_not_load_is_not_tried_by_every_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tried: list[Path] = []

    def load(directory: Path) -> Brain:
        tried.append(directory)
        if len(tried) == 1:
            raise RuntimeError("gateway down")
        return Brain(None)

    monkeypatch.setattr(Brain, "load", load)
    minds = app_module._Minds(tmp_path, None)

    async def run() -> list[Brain | None]:
        found = [await minds.get(), await minds.get()]
        minds._retry_at = 0.0
        return [*found, await minds.get()]

    first, second, third = asyncio.run(run())

    assert first is None and second is None and third is not None
    assert len(tried) == 2


@pytest.mark.parametrize(
    "written",
    [
        "\n\n" + turns.reference("https://host/app/", conversation_of("t"), MESSAGE),
        "\n\n*Changed in the ontology (generation 7): Added the acronym SKU.*",
        f"\n\n*{GENERAL}*",
    ],
)
def test_what_is_written_after_an_answer_is_taken_off_without_a_source_line(
    written: str,
) -> None:
    assert unsigned(f"No metric has a week grain.{written}") == (
        "No metric has a week grain."
    )
