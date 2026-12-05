# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""``POST /api/commands/interpret`` and ``/apply`` through the app's
identity check, route permissions and graph binding, on a graph service of
the test's own."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.dal import command_history
from auto_ontology.dal import commands as dal
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.hopsworks import identity
from auto_ontology.server import authz, graph_binding
from auto_ontology.server.commands import apply as applying
from auto_ontology.server.commands import interpret
from auto_ontology.server.commands import router as commands
from auto_ontology.server.commands.previews import TTL_SECONDS, Gone, Preview, Previews
from auto_ontology.server.commands.tests import desk
from auto_ontology.server.commands.tests.test_commands_interpret import (
    processes,
    taxonomy,
)
from auto_ontology.server.entities.tests.test_router import KEY, _signed
from auto_ontology.store import history
from auto_ontology.store import lease as leases
from auto_ontology.store.testing import AppGraph

EDITOR, OTHER, READER = "editor", "other", "reader"


@pytest.fixture
def client(app_graph: AppGraph, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(identity.KEY_ENV, KEY)
    monkeypatch.delenv("ONTOLOGY_DEV_USER", raising=False)
    roles = {EDITOR: "editor", OTHER: "editor", READER: "reader"}
    monkeypatch.setattr(identity.member_roles, "role", roles.get)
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
    app.include_router(commands.router, prefix="/api")
    with app_graph.seed():
        desk.write()
    store().query_write(s.command_history.delete())
    return TestClient(app)


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> Callable[[Any], None]:
    def answer(model: Any) -> None:
        monkeypatch.setattr(interpret, "_strong_model", model)

    return answer


def _generation(app_graph: AppGraph) -> int:
    return history.head(app_graph.lineage.store).generation


def _preview(client: TestClient, tab: str, command: str, who: str = EDITOR) -> Any:
    return client.post(
        "/api/commands/interpret",
        json={"tab": tab, "command": command},
        headers=_signed(who),
    )


def _apply(client: TestClient, tab: str, preview: str, who: str = EDITOR) -> Any:
    return client.post(
        "/api/commands/apply",
        json={"tab": tab, "preview": preview},
        headers=_signed(who),
    )


def test_a_preview_applied_is_one_generation(
    client: TestClient, app_graph: AppGraph, answers: Callable[[Any], None]
) -> None:
    answers(
        processes(
            {"op": "rename_role", "name": "Picker", "text": "Order picker"},
            {"op": "add_step", "process": "Picking", "text": "Seal the box."},
            {"op": "certify_all", "scope": "tab"},
        )
    )
    before = _generation(app_graph)

    preview = _preview(client, "processes", "rename picker, add a step, certify all")
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert [op["op"] for op in body["operations"]] == [
        "rename_role",
        "add_step",
        "certify_all",
    ]
    assert "checks" not in body["operations"][0]
    every = {target["id"] for target in body["operations"][2]["targets"]}
    renamed = body["operations"][0]["targets"][0]["id"]
    assert renamed in every
    assert body["count"] == 1 + len(every)
    assert _generation(app_graph) == before

    applied = _apply(client, "processes", body["preview"])

    assert applied.status_code == 200, applied.text
    assert len(applied.json()["data"]["done"]) == 3
    assert _generation(app_graph) == before + 1
    with app_graph.service.reading() as view:
        (row,) = view.read(
            "MATCH (r:Role {name: 'Order picker'}) RETURN r.state AS state"
        )
    assert row["state"] == "certified"
    again = _apply(client, "processes", body["preview"])
    assert again.status_code == 409
    assert _generation(app_graph) == before + 1


def test_a_command_outside_the_set_answers_and_plans_nothing(
    client: TestClient, answers: Callable[[Any], None]
) -> None:
    answers(taxonomy(not_understood="deleting a Term"))

    body = _preview(client, "taxonomy", "delete the Term Order").json()

    assert {key: body[key] for key in ("answer", "preview", "operations", "count")} == {
        "answer": "I cannot do that: deleting a Term. Nothing was changed.",
        "preview": None,
        "operations": [],
        "count": 0,
    }
    assert body["entry"]["state"] == "refused"


def test_a_reader_may_neither_preview_nor_apply(
    client: TestClient, answers: Callable[[Any], None]
) -> None:
    answers(taxonomy({"op": "certify_all"}))
    preview = _preview(client, "taxonomy", "certify all").json()

    assert _preview(client, "taxonomy", "certify all", who=READER).status_code == 403
    refused = _apply(client, "taxonomy", preview["preview"], who=READER)
    assert refused.status_code == 403


def test_only_a_preview_the_app_holds_for_the_member_and_view_is_applied(
    client: TestClient, app_graph: AppGraph, answers: Callable[[Any], None]
) -> None:
    answers(taxonomy({"op": "certify", "target": "term", "name": "Backorder"}))
    preview = _preview(client, "taxonomy", "certify Backorder").json()
    before = _generation(app_graph)

    for tab, held, who in (
        ("taxonomy", "never-made-by-this-app", EDITOR),
        ("taxonomy", preview["preview"], OTHER),
        ("processes", preview["preview"], EDITOR),
    ):
        refused = _apply(client, tab, held, who=who)
        assert refused.status_code == 409, (tab, who)
        assert "ask again" in refused.json()["detail"]
    forged = client.post(
        "/api/commands/apply",
        json={
            "tab": "taxonomy",
            "preview": preview["preview"],
            "operations": preview["operations"],
        },
        headers=_signed(EDITOR),
    )
    assert forged.status_code == 422
    assert _generation(app_graph) == before

    assert _apply(client, "taxonomy", preview["preview"]).status_code == 200


def test_a_preview_expires(client: TestClient, answers: Callable[[Any], None]) -> None:
    now = [1000.0]
    client.app.state.command_previews = Previews(clock=lambda: now[0])
    answers(taxonomy({"op": "certify", "target": "term", "name": "Backorder"}))
    preview = _preview(client, "taxonomy", "certify Backorder").json()["preview"]

    now[0] += TTL_SECONDS

    expired = _apply(client, "taxonomy", preview)
    assert expired.status_code == 409
    assert "15 minutes" in expired.json()["detail"]


def test_a_stale_preview_is_refused_and_dropped(
    client: TestClient, app_graph: AppGraph, answers: Callable[[Any], None]
) -> None:
    answers(taxonomy({"op": "certify", "target": "term", "name": "Backorder"}))
    preview = _preview(client, "taxonomy", "certify Backorder").json()["preview"]
    with app_graph.seed("meanwhile"):
        backorder = next(t["id"] for t in dal.terms() if t["name"] == "Backorder")
        dal.decide_nodes(dal.TERM, [backorder], "rejected", by="olle")
    before = _generation(app_graph)

    stale = _apply(client, "taxonomy", preview)

    assert stale.status_code == 409
    assert "Backorder changed since the preview" in stale.json()["detail"]
    assert _generation(app_graph) == before
    assert "not held any more" in _apply(client, "taxonomy", preview).json()["detail"]


def test_a_jobs_lease_refuses_the_apply_and_keeps_the_preview(
    client: TestClient, app_graph: AppGraph, answers: Callable[[Any], None]
) -> None:
    answers(taxonomy({"op": "certify_all"}))
    preview = _preview(client, "taxonomy", "certify all").json()["preview"]
    before = _generation(app_graph)

    with leases.held(app_graph.lease_name, "documents#4@job", poll_seconds=0.05):
        refused = _apply(client, "taxonomy", preview)

    assert refused.status_code == 423
    assert _generation(app_graph) == before
    assert _apply(client, "taxonomy", preview).status_code == 200


def test_the_previews_held_are_bounded_oldest_first() -> None:
    previews = Previews(held=2)
    made = [
        previews.keep(Preview("anna", "wwi", "taxonomy", f"command {n}", ()))
        for n in range(3)
    ]

    with pytest.raises(Gone):
        previews.get(made[0], member="anna", system="wwi", tab="taxonomy")
    assert previews.get(made[2], member="anna", system="wwi", tab="taxonomy")
    with pytest.raises(Gone):
        previews.get(made[2], member="anna", system="other", tab="taxonomy")


# region History


def _history(client: TestClient, tab: str, who: str = EDITOR, **page: int) -> Any:
    return client.get(
        "/api/commands/history", params={"tab": tab, **page}, headers=_signed(who)
    )


def _thread(client: TestClient, tab: str, who: str = EDITOR) -> list[dict[str, Any]]:
    response = _history(client, tab, who)
    assert response.status_code == 200, response.text
    return response.json()["data"]


def _cancel(client: TestClient, tab: str, preview: str, who: str = EDITOR) -> Any:
    return client.post(
        "/api/commands/cancel",
        json={"tab": tab, "preview": preview},
        headers=_signed(who),
    )


def _certify(
    client: TestClient,
    answers: Callable[[Any], None],
    who: str = EDITOR,
    term: str = "Backorder",
) -> dict[str, Any]:
    answers(taxonomy({"op": "certify", "target": "term", "name": term}))
    preview = _preview(client, "taxonomy", f"certify {term}", who)
    assert preview.status_code == 200, preview.text
    return preview.json()


def test_a_command_is_kept_in_the_callers_history_with_its_answer(
    client: TestClient, answers: Callable[[Any], None]
) -> None:
    body = _certify(client, answers)
    answers(taxonomy(not_understood="deleting a Term"))
    _preview(client, "taxonomy", "delete the Term Order")

    assert body["entry"]["state"] == "proposed"
    assert body["entry"]["preview"] == body["preview"]
    newest, oldest = _thread(client, "taxonomy")
    assert (newest["command"], newest["state"], newest["preview"]) == (
        "delete the Term Order",
        "refused",
        None,
    )
    assert newest["answer"] == "I cannot do that: deleting a Term. Nothing was changed."
    assert oldest == body["entry"]
    assert oldest["operations"] == [
        {"op": "certify", "summary": "Certify the Term Backorder", "count": 1}
    ]
    assert oldest["count"] == 1
    assert _thread(client, "processes") == []


def test_an_applied_command_is_kept_with_the_generation_it_wrote(
    client: TestClient, app_graph: AppGraph, answers: Callable[[Any], None]
) -> None:
    body = _certify(client, answers)

    applied = _apply(client, "taxonomy", body["preview"])

    assert applied.status_code == 200, applied.text
    (entry,) = _thread(client, "taxonomy")
    assert entry["state"] == "applied"
    assert entry["generation"] == _generation(app_graph)
    assert (
        entry["done"]
        == applied.json()["data"]["done"]
        == ["Certify the Term Backorder"]
    )
    assert entry["skipped"] == []
    assert entry["preview"] is None
    assert entry["decided_at"] is not None


def test_a_stale_an_expired_and_a_refused_apply_are_kept_as_such(
    client: TestClient,
    app_graph: AppGraph,
    answers: Callable[[Any], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [1000.0]
    client.app.state.command_previews = Previews(clock=lambda: now[0])
    stale = _certify(client, answers)["preview"]
    with app_graph.seed("meanwhile"):
        backorder = next(t["id"] for t in dal.terms() if t["name"] == "Backorder")
        dal.decide_nodes(dal.TERM, [backorder], "rejected", by="olle")
    assert _apply(client, "taxonomy", stale).status_code == 409

    expired = _certify(client, answers, term="Order line")["preview"]
    now[0] += TTL_SECONDS
    assert _apply(client, "taxonomy", expired).status_code == 409

    def refuse(*_: Any, **__: Any) -> None:
        raise applying.Refused("the operations change 201 objects, more than 200")

    monkeypatch.setattr(applying, "apply", refuse)
    refused = _certify(client, answers, term="Pick wave")["preview"]
    assert _apply(client, "taxonomy", refused).status_code == 422

    states = [(e["state"], e["reason"]) for e in _thread(client, "taxonomy")]
    assert states[0] == (
        "refused",
        "the operations change 201 objects, more than 200",
    )
    assert states[1][0] == "expired" and "15 minutes" in states[1][1]
    assert states[2][0] == "stale" and "Backorder changed" in states[2][1]
    assert [e["command"] for e in _thread(client, "taxonomy")] == [
        "certify Pick wave",
        "certify Order line",
        "certify Backorder",
    ]


def test_a_jobs_lease_leaves_the_command_proposed(
    client: TestClient, app_graph: AppGraph, answers: Callable[[Any], None]
) -> None:
    body = _certify(client, answers)

    with leases.held(app_graph.lease_name, "documents#4@job", poll_seconds=0.05):
        assert _apply(client, "taxonomy", body["preview"]).status_code == 423

    (entry,) = _thread(client, "taxonomy")
    assert (entry["state"], entry["preview"]) == ("proposed", body["preview"])


def test_a_cancelled_preview_is_kept_cancelled_and_cannot_be_applied(
    client: TestClient, app_graph: AppGraph, answers: Callable[[Any], None]
) -> None:
    body = _certify(client, answers)
    before = _generation(app_graph)

    assert _cancel(client, "taxonomy", body["preview"], who=OTHER).status_code == 409
    cancelled = _cancel(client, "taxonomy", body["preview"])

    assert cancelled.status_code == 200, cancelled.text
    assert _apply(client, "taxonomy", body["preview"]).status_code == 409
    (entry,) = _thread(client, "taxonomy")
    assert (entry["state"], entry["preview"]) == ("cancelled", None)
    assert _generation(app_graph) == before


def test_a_proposed_command_whose_preview_is_not_held_reads_expired(
    client: TestClient, answers: Callable[[Any], None]
) -> None:
    _certify(client, answers)

    client.app.state.command_previews = Previews()

    (entry,) = _thread(client, "taxonomy")
    assert (entry["state"], entry["preview"]) == ("expired", None)
    assert "not held any more" in entry["reason"]


def test_a_member_reads_and_clears_only_their_own_history(
    client: TestClient, answers: Callable[[Any], None]
) -> None:
    mine = _certify(client, answers)
    theirs = _certify(client, answers, who=OTHER)

    assert [e["id"] for e in _thread(client, "taxonomy")] == [mine["entry"]["id"]]
    assert [e["id"] for e in _thread(client, "taxonomy", OTHER)] == [
        theirs["entry"]["id"]
    ]
    cleared = client.delete(
        "/api/commands/history", params={"tab": "taxonomy"}, headers=_signed(EDITOR)
    )

    assert cleared.status_code == 200, cleared.text
    assert cleared.json() == {"data": {"deleted": 1}}
    assert _thread(client, "taxonomy") == []
    assert _apply(client, "taxonomy", mine["preview"]).status_code == 409
    assert [e["state"] for e in _thread(client, "taxonomy", OTHER)] == ["proposed"]
    assert _apply(client, "taxonomy", theirs["preview"], who=OTHER).status_code == 200


def test_a_reader_has_no_history(
    client: TestClient, answers: Callable[[Any], None]
) -> None:
    body = _certify(client, answers)

    assert _history(client, "taxonomy", READER).status_code == 403
    assert (
        client.delete(
            "/api/commands/history",
            params={"tab": "taxonomy"},
            headers=_signed(READER),
        ).status_code
        == 403
    )
    assert _cancel(client, "taxonomy", body["preview"], who=READER).status_code == 403
    assert [e["state"] for e in _thread(client, "taxonomy")] == ["proposed"]


def test_the_history_is_read_by_pages_per_system(
    client: TestClient, app_graph: AppGraph, answers: Callable[[Any], None]
) -> None:
    answers(taxonomy(not_understood="deleting a Term"))
    for n in range(3):
        _preview(client, "taxonomy", f"delete the Term {n}")

    page = _history(client, "taxonomy", skip=1, limit=1).json()

    assert [e["command"] for e in page["data"]] == ["delete the Term 1"]
    assert (page["count"], page["total"]) == (1, 3)
    system = app_graph.service.lineage.system
    assert command_history.count_entries(EDITOR, system, "taxonomy") == 3


# endregion
