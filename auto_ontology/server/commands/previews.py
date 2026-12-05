# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The previews of commands the app made, held for their Apply
(HWORKS-3744): an apply writes only the operations of a preview this
process made, for the same member, in the same view of the same system.

They are held in the process's memory, at most :data:`HELD` of them, the
oldest dropped first, each for :data:`TTL_SECONDS`: the app runs as one
replica, and a restart forgets them, so the member asks again.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from auto_ontology.server.commands.operations import Planned

TTL_SECONDS = 15 * 60
HELD = 200

GONE = (
    "This preview is not held any more: a preview is kept for 15 minutes, for "
    "the member who asked and the view it was asked in, and not across a "
    "restart of the app. Nothing was changed: ask again to see what the "
    "command would do now."
)


class Gone(LookupError):
    """No preview of this member and view has the id, or it expired."""


@dataclass(frozen=True)
class Preview:
    member: str | None
    system: str
    tab: str
    command: str
    operations: tuple[Planned, ...]


class Previews:
    """The previews held, by a random id; safe to share between threads."""

    def __init__(
        self,
        *,
        ttl_seconds: float = TTL_SECONDS,
        held: int = HELD,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_seconds
        self._held = held
        self._clock = clock
        self._lock = threading.Lock()
        self._previews: OrderedDict[str, tuple[float, Preview]] = OrderedDict()

    def keep(self, preview: Preview) -> str:
        """Hold ``preview``; returns its id."""
        preview_id = secrets.token_urlsafe(16)
        with self._lock:
            now = self._clock()
            self._expire(now)
            while len(self._previews) >= self._held:
                self._previews.popitem(last=False)
            self._previews[preview_id] = (now, preview)
        return preview_id

    def get(
        self, preview_id: str, *, member: str | None, system: str, tab: str
    ) -> Preview:
        """The preview ``preview_id`` made for ``member`` in the view ``tab``
        of ``system``. Raises :class:`Gone` for one never made, expired,
        dropped, or made for another member, view or system."""
        with self._lock:
            self._expire(self._clock())
            _, preview = self._previews.get(preview_id, (0.0, None))
        if preview is None or (preview.member, preview.system, preview.tab) != (
            member,
            system,
            tab,
        ):
            raise Gone(GONE)
        return preview

    def drop(self, preview_id: str) -> None:
        with self._lock:
            self._previews.pop(preview_id, None)

    def held(self, *, member: str | None, system: str, tab: str) -> set[str]:
        """The ids of the previews held for ``member`` in the view ``tab`` of
        ``system``."""
        with self._lock:
            self._expire(self._clock())
            return {
                preview_id
                for preview_id, (_, preview) in self._previews.items()
                if (preview.member, preview.system, preview.tab)
                == (member, system, tab)
            }

    def drop_thread(self, *, member: str | None, system: str, tab: str) -> None:
        """Drop every preview held for ``member`` in the view ``tab`` of
        ``system``."""
        for preview_id in self.held(member=member, system=system, tab=tab):
            self.drop(preview_id)

    def _expire(self, now: float) -> None:
        while self._previews:
            made, _ = next(iter(self._previews.values()))
            if now - made < self._ttl:
                return
            self._previews.popitem(last=False)
