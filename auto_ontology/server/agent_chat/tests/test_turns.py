# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The member tokens the app keeps for the chat agent's questions: whose,
for which conversation, and for how long."""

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


def test_a_token_is_one_members_and_the_last_kept_is_used(clock: Clock) -> None:
    assert turns.token("ann") is None
    turns.keep("ann", "t-1")
    turns.keep("ann", "t-2")
    turns.keep("bob", "t-bob")
    assert (turns.token("ann"), turns.token("ann", "c1")) == ("t-2", "t-2")
    assert turns.token("bob") == "t-bob"
    assert turns.token("cat") is None


def test_a_conversations_own_token_comes_first(clock: Clock) -> None:
    turns.keep("ann", "t-c1", "c1")
    assert turns.token("ann", "c1") == "t-c1"
    assert turns.token("ann", "c2") is None and turns.token("ann") is None
    turns.keep("ann", "t-any")
    assert turns.token("ann", "c1") == "t-c1"
    assert turns.token("ann", "c2") == "t-any"


def test_a_token_is_kept_for_less_than_it_lives(clock: Clock) -> None:
    # The proxy mints one for five minutes.
    assert turns.KEEP_SECONDS < 300
    turns.keep("ann", "t-1")
    clock.now += turns.KEEP_SECONDS - 1
    assert turns.token("ann") == "t-1"
    clock.now += 1
    assert turns.token("ann") is None
    # What has expired is not held on to.
    turns.keep("bob", "t-bob")
    assert list(turns._kept) == [("bob", None)]


def test_nothing_is_kept_once_the_app_stops(clock: Clock) -> None:
    from auto_ontology.server.agent_chat import service

    turns.keep("ann", "t-1")
    service.stop()
    assert turns.token("ann") is None
