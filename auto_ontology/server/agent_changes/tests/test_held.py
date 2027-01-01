# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The changes held for a member to confirm: whose they are, what one holds
and when it goes."""

from __future__ import annotations

import pytest

from auto_ontology.server.agent_changes import held
from auto_ontology.server.agent_changes.held import Changes, FileChange


def _file(path: str = "AGENTS.md", body: str = "Be brief.") -> FileChange:
    return FileChange(path, body, None)


def test_what_a_turn_adds_makes_a_new_change_in_place_of_the_one_before() -> None:
    changes = Changes()
    first = changes.propose("sara", file=_file())
    second = changes.propose("sara", file=_file("policies/a.md"), after=first.id)
    third = changes.propose("sara", file=_file(body="Be kind."), after=second.id)

    assert [(f.path, f.body) for f in third.files] == [
        ("policies/a.md", "Be brief."),
        ("AGENTS.md", "Be kind."),
    ]
    for gone in (first, second):
        with pytest.raises(held.Gone):
            changes.get(gone.id, "sara")


def test_a_change_is_the_members_it_was_proposed_for() -> None:
    changes = Changes()
    change = changes.propose("sara", file=_file())

    for take in (changes.get, changes.claim, changes.discard):
        with pytest.raises(held.Gone):
            take(change.id, "olle")
    assert changes.waiting_file("AGENTS.md", "olle") is None
    added = changes.propose("olle", file=_file("policies/a.md"), after=change.id)
    assert [f.path for f in added.files] == ["policies/a.md"]
    assert changes.get(change.id, "sara") == change


def test_a_change_is_decided_once() -> None:
    changes = Changes()
    change = changes.propose("sara", file=_file())
    claimed = changes.claim(change.id, "sara")
    for take in (changes.claim, changes.discard):
        with pytest.raises(held.Decided):
            take(change.id, "sara")

    changes.release(claimed)
    changes.claim(change.id, "sara")
    applied = changes.applied(claimed, done=["Wrote it"], skipped=[], generation=7)

    assert (applied.state, applied.files, applied.generation) == ("applied", (), 7)
    for take in (changes.claim, changes.discard):
        with pytest.raises(held.Decided):
            take(change.id, "sara")


def test_an_addition_whose_answer_was_lost_is_made_again_in_the_same_change() -> None:
    changes = Changes()
    first = changes.propose("sara", file=_file())
    lost = changes.propose("sara", file=_file("policies/a.md"), after=first.id)

    again = changes.propose("sara", file=_file("policies/a.md"), after=first.id)

    assert [f.path for f in again.files] == ["AGENTS.md", "policies/a.md"]
    with pytest.raises(held.Gone):
        changes.get(lost.id, "sara")


def test_a_change_the_graph_allowed_none_of_is_not_said_to_be_made() -> None:
    changes = Changes()
    change = changes.propose("sara", file=_file())
    skipped = [{"summary": "Add the rule", "reason": "it is there"}]
    found = changes.applied(
        changes.claim(change.id, "sara"), done=[], skipped=skipped, generation=None
    )

    assert (found.state, found.skipped) == ("unchanged", tuple(skipped))
    with pytest.raises(held.Decided, match="changed nothing"):
        changes.claim(change.id, "sara")


def test_nothing_is_added_to_a_change_the_member_decided() -> None:
    changes = Changes()
    change = changes.propose("sara", file=_file())
    changes.discard(change.id, "sara")

    after = changes.propose("sara", file=_file("policies/a.md"), after=change.id)

    assert [f.path for f in after.files] == ["policies/a.md"]
    assert changes.get(change.id, "sara").state == "discarded"
    assert changes.waiting_file("AGENTS.md", "sara") is None


def test_a_change_goes_after_a_day_and_the_oldest_goes_first() -> None:
    now = [0.0]
    changes = Changes(ttl_seconds=10, held=2, clock=lambda: now[0])
    first = changes.propose("sara", file=_file())
    now[0] = 5
    second = changes.propose("sara", file=_file())
    third = changes.propose("sara", file=_file())
    with pytest.raises(held.Gone):
        changes.get(first.id, "sara")
    changes.claim(second.id, "sara")

    now[0] = 20

    with pytest.raises(held.Gone):
        changes.get(third.id, "sara")
    assert changes.get(second.id, "sara").state == "applying"


def test_room_is_made_of_what_is_decided_and_never_of_what_is_being_made() -> None:
    changes = Changes(held=3)
    applying, waiting, decided = (
        changes.propose("sara", file=_file()) for _ in range(3)
    )
    changes.claim(applying.id, "sara")
    changes.discard(decided.id, "sara")

    changes.propose("sara", file=_file())
    assert changes.get(waiting.id, "sara").state == "waiting"
    with pytest.raises(held.Gone):
        changes.get(decided.id, "sara")

    changes.propose("sara", file=_file())
    assert changes.get(applying.id, "sara").state == "applying"
    with pytest.raises(held.Gone):
        changes.get(waiting.id, "sara")


def test_a_change_holds_so_many_files() -> None:
    changes = Changes()
    after = None
    for n in range(held.MAX_FILES):
        change = changes.propose("sara", file=_file(f"policies/{n}.md"), after=after)
        after = change.id

    with pytest.raises(held.TooMany):
        changes.propose("sara", file=_file(), after=after)
    assert len(changes.get(after, "sara").files) == held.MAX_FILES
