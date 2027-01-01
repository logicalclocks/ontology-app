# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What the chat agent proposes and its member confirms, through the app's
identity check, route permissions and graph binding."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.agent import link
from auto_ontology.dal import commands as commands_dal
from auto_ontology.dal import context as context_dal
from auto_ontology.hopsworks import identity
from auto_ontology.server import authz, graph_binding
from auto_ontology.server.agent_changes import held, router as changes
from auto_ontology.server.agent_chat import service as agent_chat
from auto_ontology.server.agent_chat import turns
from auto_ontology.server.agent_operations import router as operations
from auto_ontology.server.commands.tests import desk
from auto_ontology.server.context import router as context_routes
from auto_ontology.server.entities.tests.test_router import KEY, _signed
from auto_ontology.store import context, cypher, history, outline
from auto_ontology.store.testing import AppGraph

AGENT_KEY = "ab" * 32
OWNER, EDITOR, READER = "ann", "sara", "olle"
SKILL = "---\nname: close\ndescription: The month-end close.\n---\nUse the calendar.\n"


@pytest.fixture
def roles() -> dict[str, str]:
    return {OWNER: "admin", EDITOR: "editor", READER: "reader"}


@pytest.fixture
def client(
    app_graph: AppGraph, roles: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
    monkeypatch.setattr(agent_chat, "key", lambda: AGENT_KEY)
    monkeypatch.setattr(held, "changes", held.Changes())
    app = FastAPI(
        dependencies=[
            Depends(authz.authorize),
            Depends(graph_binding.bind_graph, scope="function"),
        ]
    )
    app.add_middleware(authz.IdentityMiddleware)
    graph_binding.register_handlers(app)
    graph_binding.install(
        app, app_graph.service, lease_name=app_graph.lease_name, holder="app"
    )
    for routes in (changes, operations, context_routes):
        app.include_router(routes.router, prefix="/api")
    return TestClient(app)


def _by_agent(who: str) -> dict[str, str]:
    session = turns.keep(who, f"token-of-{who}")
    return {**link.sign(who, AGENT_KEY), link.SESSION_HEADER: session}


def _proposed(
    client: TestClient,
    path: str = "AGENTS.md",
    body: str | None = "Be brief.",
    base: str | None = None,
    who: str = EDITOR,
    after: str | None = None,
) -> Any:
    return client.post(
        "/api/agent/context",
        json={"path": path, "body": body, "base": base},
        params={"after": after} if after else None,
        headers=_by_agent(who),
    )


def _waiting(found: Any) -> str:
    assert found.status_code == 200, found.text
    return found.json()["data"]["waiting"]


def _change(client: TestClient, change: str, who: str = EDITOR) -> dict[str, Any]:
    found = client.get(f"/api/agent/changes/{change}", headers=_signed(who))
    assert found.status_code == 200, found.text
    return found.json()["data"]


def _confirm(client: TestClient, change: str, who: str = EDITOR) -> Any:
    return client.post(f"/api/agent/changes/{change}/confirm", headers=_signed(who))


def _saved(client: TestClient, path: str, body: str, **over: Any) -> str:
    """The file written on the Settings page; when it was."""
    found = client.post(
        "/api/context/file",
        json={"path": path, "body": body, **over},
        headers=_signed(OWNER),
    )
    assert found.status_code == 200, found.text
    return found.json()["data"]["modified"] or found.json()["data"]["created"]


def _generation(app_graph: AppGraph) -> int:
    return history.head(app_graph.lineage.store).generation


def _files(app_graph: AppGraph) -> dict[str, str]:
    with context.reading(app_graph.service):
        return {f["path"]: context_dal.read(f["path"])["body"] for f in _listed()}


def _listed() -> list[dict[str, Any]]:
    return context_dal.files()


@pytest.mark.parametrize(
    ("path", "body", "who"),
    [
        ("skills/close/SKILL.md", SKILL, EDITOR),
        ("skills/close/references/dates.md", "The 5th.", EDITOR),
        ("policies/refunds.md", "Receipts.", OWNER),
    ],
)
def test_what_every_answer_follows_waits_for_the_member(
    client: TestClient, app_graph: AppGraph, path: str, body: str, who: str
) -> None:
    before = _generation(app_graph)

    change = _waiting(_proposed(client, path, body, who=who))

    assert _generation(app_graph) == before and _files(app_graph) == {}
    shown = _change(client, change, who)
    assert shown["state"] == "waiting"
    ((file,),) = (shown["files"],)
    assert (file["path"], file["action"], file["changed"]) == (path, "create", False)
    assert [line["text"] for line in file["lines"]] == body.splitlines()

    made = _confirm(client, change, who)

    assert made.status_code == 200, made.text
    data = made.json()["data"]
    assert (data["state"], data["done"]) == (
        "applied",
        [f"Wrote the context file {path}"],
    )
    assert data["generation"] == before + 1 == _generation(app_graph)
    assert _files(app_graph) == {path: body}
    assert _confirm(client, change, who).status_code == 409


def test_the_first_agents_file_is_shown_against_the_default_it_replaces(
    client: TestClient, app_graph: AppGraph
) -> None:
    """The agent follows the default while nobody wrote one, so a file with
    the one new line drops all of that."""
    default = outline.DEFAULT_AGENTS.splitlines()
    kept = _waiting(_proposed(client, body=f"{outline.DEFAULT_AGENTS}\nBe brief."))
    alone = _waiting(_proposed(client))

    (file,) = _change(client, kept)["files"]
    assert (file["action"], file["changed"]) == ("replace", False)
    assert not [line for line in file["lines"] if line["op"] == "removed"]
    assert file["lines"][-1] == {"op": "added", "text": "Be brief."}
    (file,) = _change(client, alone)["files"]
    removed = [line["text"] for line in file["lines"] if line["op"] == "removed"]
    assert removed == default

    assert _confirm(client, kept).status_code == 200
    assert _files(app_graph)["AGENTS.md"].endswith("Be brief.")


def test_the_agent_cannot_confirm_read_or_discard_what_it_proposed(
    client: TestClient, app_graph: AppGraph
) -> None:
    change = _waiting(_proposed(client))

    for method, path in (
        ("POST", f"/api/agent/changes/{change}/confirm"),
        ("GET", f"/api/agent/changes/{change}"),
        ("DELETE", f"/api/agent/changes/{change}"),
    ):
        refused = client.request(method, path, headers=_by_agent(EDITOR))
        assert refused.status_code == 401, refused.text
    assert _change(client, change)["state"] == "waiting"
    assert _files(app_graph) == {}


@pytest.mark.parametrize("path", ["AGENTS.md", "guides/returns.md"])
def test_the_agent_writes_no_file_on_the_members_own_route(
    client: TestClient, app_graph: AppGraph, path: str
) -> None:
    at = _saved(client, path, "One.")

    written = client.post(
        "/api/context/file",
        json={"path": path, "body": "Two.", "base": at},
        headers=_by_agent(EDITOR),
    )
    deleted = client.delete(
        "/api/context/file", params={"path": path}, headers=_by_agent(EDITOR)
    )

    assert (written.status_code, deleted.status_code) == (403, 403)
    assert _files(app_graph) == {path: "One."}


def test_a_change_is_seen_and_decided_by_its_member_alone(client: TestClient) -> None:
    change = _waiting(_proposed(client))

    for who, status in ((OWNER, 404), (READER, 403)):
        assert _confirm(client, change, who).status_code == status
        for method in ("GET", "DELETE"):
            found = client.request(
                method, f"/api/agent/changes/{change}", headers=_signed(who)
            )
            assert found.status_code == status, found.text


def test_a_guide_is_written_and_deleted_at_once(
    client: TestClient, app_graph: AppGraph
) -> None:
    path = "guides/returns.md"
    written = _proposed(client, path, "How.")
    assert written.status_code == 200, written.text
    data = written.json()["data"]
    assert data["done"] == [f"Wrote the context file {path}"]
    assert _files(app_graph) == {path: "How."}
    with context.reading(app_graph.service):
        ((by, ref),) = [
            (row["by"], row["ref"])
            for row in cypher.read(
                "MATCH (c:ContextFile) RETURN c.by AS by, c.src_ref AS ref"
            )
        ]
    assert (by, ref) == (EDITOR, graph_binding.AGENT_REF)

    assert _proposed(client, path, None, data["modified"]).status_code == 200
    assert _files(app_graph) == {}


def test_a_confirmed_file_says_that_it_came_through_the_agent(
    client: TestClient, app_graph: AppGraph
) -> None:
    assert _confirm(client, _waiting(_proposed(client))).status_code == 200

    with context.reading(app_graph.service):
        (row,) = cypher.read(
            "MATCH (c:ContextFile) RETURN c.by AS by, c.src_ref AS ref"
        )
    assert (row["by"], row["ref"]) == (EDITOR, graph_binding.AGENT_REF)


def test_the_member_is_shown_a_paragraph_the_rewrite_drops(client: TestClient) -> None:
    lines = [f"Line {n}." for n in range(1, 13)]
    at = _saved(client, "AGENTS.md", "\n".join(lines))
    after = [*lines[:5], "Line six.", *lines[6:]]

    change = _waiting(_proposed(client, body="\n".join(after), base=at))

    (file,) = _change(client, change)["files"]
    assert file["action"] == "replace"
    assert file["lines"] == [
        {"op": "skipped", "text": "", "count": 2},
        *({"op": "same", "text": f"Line {n}."} for n in (3, 4, 5)),
        {"op": "removed", "text": "Line 6."},
        {"op": "added", "text": "Line six."},
        *({"op": "same", "text": f"Line {n}."} for n in (7, 8, 9)),
        {"op": "skipped", "text": "", "count": 3},
    ]


def test_a_file_changed_since_the_agent_read_it_is_not_replaced(
    client: TestClient, app_graph: AppGraph
) -> None:
    at = _saved(client, "AGENTS.md", "One.")
    change = _waiting(_proposed(client, body="Two.", base=at))
    policy = _waiting(_proposed(client, "policies/a.md", "P.", who=OWNER))
    both = _waiting(_proposed(client, body="Two.", base=at, who=OWNER, after=policy))
    _saved(client, "AGENTS.md", "Three.", base=at)

    assert _change(client, change)["files"][0]["changed"] is True
    refused = _confirm(client, change)

    assert refused.status_code == 409, refused.text
    assert "ask the agent again" in refused.json()["detail"]
    assert _change(client, change)["state"] == "waiting"
    # Of a change of several files, none is written.
    assert _confirm(client, both, OWNER).status_code == 409
    assert _files(app_graph) == {"AGENTS.md": "Three."}


def test_a_file_is_deleted_once_confirmed(
    client: TestClient, app_graph: AppGraph
) -> None:
    at = _saved(client, "AGENTS.md", "One.\nTwo.")
    assert _proposed(client, body=None).status_code == 422
    change = _waiting(_proposed(client, body=None, base=at))

    (file,) = _change(client, change)["files"]
    assert file["action"] == "delete"
    assert [line["text"] for line in file["lines"] if line["op"] == "removed"] == [
        "One.",
        "Two.",
    ]
    added = [line["text"] for line in file["lines"] if line["op"] == "added"]
    assert added == outline.DEFAULT_AGENTS.splitlines()
    assert _confirm(client, change).status_code == 200
    assert _files(app_graph) == {}


def test_a_discarded_change_is_never_made(
    client: TestClient, app_graph: AppGraph
) -> None:
    change = _waiting(_proposed(client))

    dropped = client.delete(f"/api/agent/changes/{change}", headers=_signed(EDITOR))

    assert dropped.status_code == 200, dropped.text
    assert dropped.json()["data"]["state"] == "discarded"
    assert _confirm(client, change).status_code == 409
    assert _files(app_graph) == {}


def test_what_no_file_takes_is_refused_before_it_waits(client: TestClient) -> None:
    at = _saved(client, "AGENTS.md", "One.")

    assert _proposed(client, "notes.md", "x").status_code == 422
    assert _proposed(client, "skills/close/SKILL.md", "No head.").status_code == 422
    assert _proposed(client, "policies/a.md", "x").status_code == 403
    assert _proposed(client, who=READER).status_code == 403
    assert _proposed(client, body="Two.").status_code == 409
    same = _proposed(client, body="One.", base=at)
    assert same.status_code == 422 and "holds that already" in same.text


def test_a_policy_is_confirmed_with_the_role_the_member_has_then(
    client: TestClient, app_graph: AppGraph, roles: dict[str, str]
) -> None:
    change = _waiting(_proposed(client, "policies/a.md", "P.", who=OWNER))
    roles[OWNER] = "editor"

    assert _confirm(client, change, OWNER).status_code == 403
    assert _files(app_graph) == {}


def test_the_agent_reads_what_waits_and_goes_on_from_it(client: TestClient) -> None:
    def read(who: str, agent: bool = True) -> Any:
        return client.get(
            "/api/context/file",
            params={"path": "AGENTS.md"},
            headers=_by_agent(who) if agent else _signed(who),
        )

    found = read(EDITOR).json()["data"]
    assert (found["body"], found["created"]) == (outline.DEFAULT_AGENTS, None)
    _waiting(_proposed(client))
    found = read(EDITOR).json()["data"]
    assert (found["created"], found["waiting"]) == (None, {"body": "Be brief."})
    assert "waiting" not in read(OWNER).json()["data"]
    assert read(EDITOR, agent=False).status_code == 404

    _saved(client, "AGENTS.md", "One.")
    found = read(EDITOR).json()["data"]
    assert (found["body"], found["waiting"]) == ("One.", {"body": "Be brief."})


# region Rules of policy documents


@pytest.fixture
def policy(client: TestClient, app_graph: AppGraph) -> None:
    with app_graph.seed():
        desk.write()
        cypher.write("MATCH (d:Document) SET d.kinds = ['policy']")


def _asked(client: TestClient, after: str | None = None, **body: Any) -> Any:
    return client.post(
        "/api/agent/operations",
        json={"reason": "the member asked", **body},
        params={"after": after} if after else None,
        headers=_by_agent(OWNER),
    )


def _rules(app_graph: AppGraph) -> set[str]:
    with context.reading(app_graph.service):
        return {r["text"] for r in commands_dal.rules() if r["state"] != "rejected"}


HELD_RULE = "An order on credit hold is not picked."
LONG = (
    "Weigh every pallet on the scale beside the dock before it is loaded, and "
    "write the weight on the label."
)


@pytest.mark.usefixtures("policy")
def test_a_rule_of_a_policy_document_waits_and_is_shown_whole(
    client: TestClient, app_graph: AppGraph
) -> None:
    before = _generation(app_graph)
    change = _waiting(
        _asked(
            client,
            processes=[
                {"op": "add_rule", "process": "Picking", "text": LONG},
                {"op": "edit_rule", "rule": "credit hold", "text": "Pick it last."},
            ],
            acronyms=[{"name": "SKU", "description": "Stock keeping unit."}],
        )
    )

    assert _generation(app_graph) == before
    shown = _change(client, change, OWNER)
    assert shown["files"] == []
    assert [operation["lines"] for operation in shown["operations"]] == [
        [{"op": "added", "text": LONG}],
        [
            {"op": "removed", "text": HELD_RULE},
            {"op": "added", "text": "Pick it last."},
        ],
        [{"op": "added", "text": "Stock keeping unit."}],
    ]
    assert [(o["documents"], o["restores"]) for o in shown["operations"]] == [
        ([desk.PATH], False),
        ([desk.PATH], False),
        ([], False),
    ]

    made = _confirm(client, change, OWNER)

    assert made.status_code == 200, made.text
    assert made.json()["data"]["generation"] == before + 1
    assert _rules(app_graph) == {LONG, "Pick it last."}


@pytest.mark.usefixtures("policy")
def test_rules_and_files_of_one_answer_are_one_change(
    client: TestClient, app_graph: AppGraph
) -> None:
    def rule(text: str) -> dict[str, str]:
        return {"op": "add_rule", "process": "Picking", "text": text}

    before = _generation(app_graph)
    first = _waiting(_asked(client, processes=[rule("Weigh it.")]))
    second = _waiting(_proposed(client, "policies/a.md", "P.", who=OWNER, after=first))
    again = _asked(client, processes=[rule("Seal it.")], after=second)
    assert len(again.json()["data"]["changes"]) == 3

    made = _confirm(client, _waiting(again), OWNER)

    assert made.status_code == 200, made.text
    assert _generation(app_graph) == before + 1
    assert _files(app_graph) == {"policies/a.md": "P."}
    assert {"Weigh it.", "Seal it."} <= _rules(app_graph)
    assert _confirm(client, first, OWNER).status_code == 404


@pytest.mark.usefixtures("policy")
def test_the_member_is_told_that_a_rejected_rule_comes_back(
    client: TestClient, app_graph: AppGraph
) -> None:
    with app_graph.seed():
        cypher.write("MATCH (b:BusinessRule) SET b.state = 'rejected'")
    assert _rules(app_graph) == set()
    edit = {"op": "edit_rule", "rule": "credit hold", "text": "Pick it last."}
    change = _waiting(_asked(client, processes=[edit]))

    (shown,) = _change(client, change, OWNER)["operations"]

    assert shown["restores"] is True
    assert _confirm(client, change, OWNER).status_code == 200
    assert _rules(app_graph) == {"Pick it last."}


@pytest.mark.usefixtures("policy")
def test_a_change_changes_a_rule_once(client: TestClient, app_graph: AppGraph) -> None:
    """Two changes of one rule are made one on the other, which their lines
    side by side do not show."""
    edit = {"op": "edit_rule", "rule": "credit hold", "text": "Pick it last."}
    reject = {"op": "reject", "rule": "credit hold"}

    together = _asked(client, processes=[edit, reject])
    first = _waiting(_asked(client, processes=[edit]))
    added = _asked(client, processes=[reject], after=first)

    for refused in (together, added):
        assert refused.status_code == 422, refused.text
        assert "changed twice" in refused.json()["detail"]
    assert _confirm(client, first, OWNER).status_code == 200
    assert _rules(app_graph) == {"Pick it last."}


@pytest.mark.usefixtures("policy")
def test_objects_two_additions_share_count_once(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def asked(text: str, moved: int, after: str | None = None) -> str:
        rule = {"op": "add_rule", "process": "Picking", "text": text}
        move = {"op": "move_step", "process": "Picking", "to_position": 1}
        both = [rule, {**move, "position": moved}]
        return _waiting(_asked(client, processes=both, after=after))

    # The two rules, and the three steps, whose numbers either move changes.
    monkeypatch.setattr(operations, "MAX_OBJECTS", 5)

    change = asked("Seal it.", 2, after=asked("Weigh it.", 3))

    assert _confirm(client, change, OWNER).status_code == 200


@pytest.mark.usefixtures("policy")
def test_the_member_is_shown_the_names_a_term_is_left_with(client: TestClient) -> None:
    rule = {"op": "add_rule", "process": "Picking", "text": "Weigh it."}
    edit = {"term": "Backorder", "remove": ["RESTORDER"], "add": ["Restorder", "bo"]}
    change = _waiting(_asked(client, processes=[rule], synonyms=[edit]))

    lines = _change(client, change, OWNER)["operations"][1]["lines"]

    assert [(line["op"], line["text"]) for line in lines] == [
        ("removed", "restorder"),
        ("added", "Restorder"),
        ("added", "bo"),
    ]


@pytest.mark.usefixtures("policy")
def test_what_a_change_holds_already_is_not_added_twice(client: TestClient) -> None:
    """As when the answer to an addition was lost and the agent asks again."""
    asked = {
        "processes": [{"op": "add_rule", "process": "Picking", "text": "Weigh it."}],
        "synonyms": [{"term": "Backorder", "add": ["back order"]}],
        "acronyms": [{"name": "SKU", "description": "Stock keeping unit."}],
    }
    first = _waiting(_proposed(client, "policies/a.md", "P.", who=OWNER))
    lost = _asked(client, after=first, **asked)

    again = _asked(client, after=first, **asked)

    assert again.json()["data"]["changes"] == lost.json()["data"]["changes"]
    assert len(again.json()["data"]["changes"]) == 4
    assert _confirm(client, _waiting(again), OWNER).status_code == 200


@pytest.mark.usefixtures("policy")
def test_other_names_go_to_the_term_they_were_proposed_for(
    client: TestClient, app_graph: AppGraph
) -> None:
    """And to none once that is renamed: the page names it as it was, a name
    another Term may have by the time the member confirms."""
    asked = _asked(
        client,
        processes=[{"op": "add_rule", "process": "Picking", "text": "Weigh it."}],
        synonyms=[{"term": "restorder", "add": ["owed line"]}],
    )
    change = _waiting(asked)
    renaming = _change(client, change, OWNER)["operations"][1]
    assert renaming["summary"] == "Change the other names of Backorder"
    assert renaming["changed"] is False
    with app_graph.seed():
        cypher.write("MATCH (t:Term {name: 'Backorder'}) SET t.name = 'Owed'")
        cypher.write("MATCH (t:Term {name: 'Pick wave'}) SET t.name = 'Backorder'")

    refused = _confirm(client, change, OWNER)

    assert refused.status_code == 422, refused.text
    assert "renamed or removed" in refused.json()["detail"]
    assert _change(client, change, OWNER)["operations"][1]["changed"] is True
    with context.reading(app_graph.service):
        names = [name for t in commands_dal.terms() for name in t["synonyms"]]
    assert "owed line" not in names
    assert _rules(app_graph) == {HELD_RULE}


@pytest.mark.usefixtures("policy")
def test_a_confirmed_change_the_ontology_has_already_is_unchanged(
    client: TestClient, app_graph: AppGraph
) -> None:
    rule = {"op": "add_rule", "process": "Picking", "text": "Weigh it."}
    first, second = (_waiting(_asked(client, processes=[rule])) for _ in range(2))
    assert _confirm(client, first, OWNER).json()["data"]["state"] == "applied"
    before = _generation(app_graph)

    found = _confirm(client, second, OWNER).json()["data"]

    assert (found["state"], found["done"], found["generation"]) == (
        "unchanged",
        [],
        None,
    )
    assert found["skipped"]
    assert _generation(app_graph) == before


@pytest.mark.usefixtures("policy")
def test_a_rule_somebody_changed_meanwhile_is_not_overwritten(
    client: TestClient, app_graph: AppGraph
) -> None:
    edit = {"op": "edit_rule", "rule": "credit hold", "text": "Pick it last."}
    change = _waiting(_asked(client, processes=[edit]))
    with app_graph.seed():
        cypher.write("MATCH (b:BusinessRule) SET b.text = 'Ask first.'")

    (shown,) = _change(client, change, OWNER)["operations"]
    assert shown["changed"] is True

    refused = _confirm(client, change, OWNER)

    assert refused.status_code == 422, refused.text
    assert _rules(app_graph) == {"Ask first."}
    assert _change(client, change, OWNER)["state"] == "waiting"


# endregion
