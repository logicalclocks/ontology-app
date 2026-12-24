# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The member tokens the app keeps for the chat agent's questions: under
whose session, and for how long."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from auto_ontology.server.agent_chat import turns


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Clock]:
    made = Clock()
    monkeypatch.setattr(turns, "_now", made)
    turns.forget()
    yield made
    turns.forget()


def test_a_session_is_one_members_and_its_last_kept_token_is_used(
    clock: Clock,
) -> None:
    ann = turns.keep("ann", "t-1")
    assert turns.keep("ann", "t-2", ann) == ann
    bob = turns.keep("bob", "t-bob")

    assert ann != bob
    assert (turns.token("ann", ann), turns.token("bob", bob)) == ("t-2", "t-bob")
    assert turns.token("bob", ann) is None and turns.token("ann", bob) is None
    assert turns.token("ann", None) is None
    assert turns.token("ann", "no-such-session") is None


def test_each_page_of_a_member_has_a_session_of_its_own(clock: Clock) -> None:
    first = turns.keep("ann", "t-1")
    second = turns.keep("ann", "t-2")

    assert first != second
    assert (turns.token("ann", first), turns.token("ann", second)) == ("t-1", "t-2")


def test_a_session_given_by_another_member_is_not_theirs_to_keep_under(
    clock: Clock,
) -> None:
    ann = turns.keep("ann", "t-ann")

    bobs = turns.keep("bob", "t-bob", ann)

    assert bobs != ann
    assert turns.token("ann", ann) == "t-ann"
    assert turns.token("bob", bobs) == "t-bob"


def test_a_token_is_kept_for_less_than_it_lives(clock: Clock) -> None:
    # The proxy mints one for five minutes.
    assert turns.KEEP_SECONDS < 300
    ann = turns.keep("ann", "t-1")
    clock.now += turns.KEEP_SECONDS - 1
    assert turns.token("ann", ann) == "t-1"
    clock.now += 1
    assert turns.token("ann", ann) is None
    # What has expired is not held on to, and is never kept under again.
    renewed = turns.keep("ann", "t-2", ann)
    assert renewed != ann
    assert list(turns._kept) == [renewed]


def test_a_new_session_past_a_members_limit_ends_the_one_kept_least_recently(
    clock: Clock,
) -> None:
    sessions = [turns.keep("ann", f"t-{n}") for n in range(turns.MEMBER_SESSIONS)]
    bob = turns.keep("bob", "t-bob")
    # Renewed, the first is now the one kept most recently.
    assert turns.keep("ann", "t-0", sessions[0]) == sessions[0]

    newest = turns.keep("ann", "t-new")

    assert turns.token("ann", sessions[1]) is None
    assert turns.token("ann", sessions[0]) == "t-0"
    assert turns.token("ann", newest) == "t-new"
    assert turns.token("bob", bob) == "t-bob"
    assert len([s for s in turns._kept.values() if s.member == "ann"]) == (
        turns.MEMBER_SESSIONS
    )


def test_what_has_expired_goes_at_the_next_keep_of_any_member(clock: Clock) -> None:
    turns.keep("ann", "t-ann")
    turns.keep("bob", "t-bob")
    clock.now += turns.KEEP_SECONDS

    carl = turns.keep("carl", "t-carl")

    assert list(turns._kept) == [carl]
    assert list(turns._members) == ["carl"]


def test_nothing_is_kept_once_the_app_stops(clock: Clock) -> None:
    from auto_ontology.server.agent_chat import service

    ann = turns.keep("ann", "t-1")
    service.stop()
    assert turns.token("ann", ann) is None
