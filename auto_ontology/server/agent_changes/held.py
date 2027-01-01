# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The changes the chat agent proposed, held for their member to confirm
(HWORKS-3744).

What every member's later answers follow, ``AGENTS.md``, the skills, the
policies and the rules of policy documents, the agent only proposes: the app
holds the change and writes it when the member it was proposed for confirms
it, on a route the agent may not call (``authz.AGENT_PATHS``).

One answer proposes one change. What the agent adds to it makes a new change
in place of the earlier one, so an id always names what its member was shown.

They are held in the memory of the app, which runs as one replica: a restart
forgets them, which changes nothing.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from auto_ontology.server.agent_operations.router import Asked

TTL_SECONDS = 24 * 3600
HELD = 100
#: Files one change holds: a skill and its references, or a few policies.
MAX_FILES = 10

GONE = (
    "This change is not held any more: a change the chat agent proposes is kept "
    "for a day, for the member who asked, and not across a restart of the app. "
    "Look at the file or the rule to see whether it was made, or ask again."
)
BEING_APPLIED = "This change is being made."

#: ``unchanged`` is one that was confirmed and of which the graph allowed
#: nothing.
State = Literal["waiting", "applying", "applied", "unchanged", "discarded"]


class Gone(LookupError):
    """No change of this member has the id, or it expired."""


class Decided(LookupError):
    """The change is confirmed or discarded, or is being made."""


class TooMany(ValueError):
    """The change holds as many files as one may."""


@dataclass(frozen=True)
class FileChange:
    """The file at ``path`` made ``body``, or deleted when it is ``None``.
    ``base`` is when the file it was made from was last written, ``None`` for
    a file there was none of."""

    path: str
    body: str | None
    base: datetime | None


@dataclass(frozen=True)
class Change:
    """``earlier`` are the ids of the changes it took the place of. ``done``
    and ``skipped`` are what a confirmed one wrote, in ``generation``, and
    what the graph did not allow."""

    id: str
    member: str
    made: float
    earlier: frozenset[str] = frozenset()
    files: tuple[FileChange, ...] = ()
    operations: Asked | None = None
    state: State = "waiting"
    done: tuple[str, ...] = ()
    skipped: tuple[dict[str, str], ...] = ()
    generation: int | None = None

    def would(self) -> list[str]:
        """What confirming it does, a line for each."""
        files = [
            f"{'Delete' if file.body is None else 'Write'} the context file {file.path}"
            for file in self.files
        ]
        return files + (self.operations.summaries() if self.operations else [])


class Changes:
    """The changes held, by a random id; safe to share between threads."""

    def __init__(
        self,
        *,
        ttl_seconds: float = TTL_SECONDS,
        held: int = HELD,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_seconds
        self._most = held
        self._clock = clock
        self._lock = threading.Lock()
        self._held: OrderedDict[str, Change] = OrderedDict()

    def propose(
        self,
        member: str,
        *,
        file: FileChange | None = None,
        operations: Asked | None = None,
        after: str | None = None,
        valid: Callable[[Asked], object] | None = None,
    ) -> Change:
        """Hold ``file`` or ``operations`` for ``member``, together with what
        the change ``after`` holds while that one, or the one in its place,
        waits for them: a file takes the place of one at its path, and what
        the change holds already is not added twice. An agent that lost the
        answer to an addition so goes on from what that made. Raises
        :class:`TooMany`, and what ``valid`` raises of the operations the
        change would hold; nothing is held then."""
        with self._lock:
            now = self._clock()
            self._expire(now)
            earlier = next(
                (
                    change
                    for change in self._held.values()
                    if change.member == member
                    and change.state == "waiting"
                    and after in {change.id, *change.earlier}
                ),
                None,
            )
            files = earlier.files if earlier else ()
            asked = earlier.operations if earlier else None
            if file is not None:
                files = (*(f for f in files if f.path != file.path), file)
                if len(files) > MAX_FILES:
                    raise TooMany(
                        f"One change holds {MAX_FILES} files at most. Nothing was "
                        "added to it: the member confirms it before you go on."
                    )
            if operations is not None:
                asked = operations if asked is None else asked.with_more(operations)
                if valid is not None:
                    valid(asked)
            if earlier:
                del self._held[earlier.id]
            self._make_room()
            change = Change(
                id=secrets.token_urlsafe(16),
                member=member,
                made=now,
                earlier=earlier.earlier | {earlier.id} if earlier else frozenset(),
                files=files,
                operations=asked,
            )
            self._held[change.id] = change
            return change

    def get(self, change_id: str, member: str) -> Change:
        """The change ``change_id`` proposed for ``member``. Raises
        :class:`Gone` for one never made, dropped, or another member's."""
        with self._lock:
            return self._one(change_id, member)

    def waiting_file(self, path: str, member: str) -> FileChange | None:
        """What the newest change waiting for ``member`` makes of ``path``."""
        with self._lock:
            self._expire(self._clock())
            for change in reversed(self._held.values()):
                if change.member == member and change.state == "waiting":
                    for file in change.files:
                        if file.path == path:
                            return file
        return None

    def claim(self, change_id: str, member: str) -> Change:
        """Take the change to make it: nobody else decides it until
        :meth:`release` or :meth:`applied`. Raises as :meth:`get` does, and
        :class:`Decided`."""
        with self._lock:
            change = self._waiting(change_id, member)
            self._held[change_id] = replace(change, state="applying")
            return change

    def release(self, change: Change) -> None:
        """Have the claimed ``change`` wait again: it could not be made."""
        with self._lock:
            self._held[change.id] = change

    def applied(
        self,
        change: Change,
        *,
        done: Sequence[str],
        skipped: Sequence[dict[str, str]],
        generation: int | None,
    ) -> Change:
        """Keep what became of the claimed ``change``, without its texts."""
        with self._lock:
            return self._decide(
                replace(
                    change,
                    state="applied" if done else "unchanged",
                    done=tuple(done),
                    skipped=tuple(skipped),
                    generation=generation,
                )
            )

    def discard(self, change_id: str, member: str) -> Change:
        """Drop what the change would have done. Raises as :meth:`claim`."""
        with self._lock:
            change = self._waiting(change_id, member)
            return self._decide(replace(change, state="discarded"))

    def clear(self) -> None:
        """Forget every change: they are of the graph the app served."""
        with self._lock:
            self._held.clear()

    def _make_room(self) -> None:
        """Drop the oldest changes for one more, those decided first and
        never one that is being made."""
        others = [c for c in self._held.values() if c.state != "applying"]
        others.sort(key=lambda change: change.state == "waiting")
        for change in others[: max(0, len(self._held) + 1 - self._most)]:
            del self._held[change.id]

    def _decide(self, change: Change) -> Change:
        self._held[change.id] = replace(change, files=(), operations=None)
        return self._held[change.id]

    def _one(self, change_id: str, member: str) -> Change:
        self._expire(self._clock())
        change = self._held.get(change_id)
        if change is None or change.member != member:
            raise Gone(GONE)
        return change

    def _waiting(self, change_id: str, member: str) -> Change:
        change = self._one(change_id, member)
        if change.state == "applying":
            raise Decided(BEING_APPLIED)
        if change.state == "unchanged":
            raise Decided("This change was confirmed already, and changed nothing.")
        if change.state != "waiting":
            raise Decided(f"This change was {change.state} already.")
        return change

    def _expire(self, now: float) -> None:
        for change_id, change in list(self._held.items()):
            if now - change.made >= self._ttl and change.state != "applying":
                del self._held[change_id]


#: The app's.
changes = Changes()
