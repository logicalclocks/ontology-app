# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What the answers a member marked wrong drew on (HWORKS-3744).

The chat agent puts on each turn's span what the turn used
(:func:`auto_ontology.agent.app.record_used`): its source, the metrics and
the context files. :func:`review` reads the agent's negative verdicts, finds
each one's turn, and ranks the metrics and context files by how many such
turns used them. A turn answered from the model's general knowledge is
listed apart: the ontology lacked what it was asked, or the model did not
look.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Protocol

from auto_ontology.agent.sources import is_general

#: Verdicts read at most, newest first: each costs a read of its trace.
LIMIT = 50
#: Questions kept per item, as examples.
EXAMPLES = 3
#: Seconds one review takes at most, whatever Hopsworks takes to answer: the
#: traces not read by then are left.
SECONDS = 20.0
#: Traces read at a time.
READERS = 4

logger = logging.getLogger(__name__)


class Agent(Protocol):
    """The agent deployment as the Hopsworks agent SDK reads it."""

    def feedback(self, *, limit: int, verdict: str) -> Any: ...

    def trace(self, trace_id: str) -> Any: ...


def _used(trace: Any) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for span in trace.spans:
        for key, value in (span.get("attributes") or {}).items():
            if key.startswith("ontology."):
                try:
                    found[key.removeprefix("ontology.")] = json.loads(value)
                except (TypeError, ValueError):
                    found[key.removeprefix("ontology.")] = value
    return found


def review(agent: Agent, *, limit: int = LIMIT) -> dict[str, Any]:
    """The items the newest ``limit`` negative verdicts' turns used, the
    most used first, each with up to :data:`EXAMPLES` of the questions; the
    turns answered from general knowledge; and ``unread``, the verdicts
    whose trace could not be read, or was not within :data:`SECONDS`. Raises
    ``TimeoutError`` when the verdicts themselves were not."""
    ends = time.monotonic() + SECONDS
    # On threads left behind when the time is up: a request of the agent SDK
    # has a minute of its own, and is tried again.
    readers = ThreadPoolExecutor(READERS, thread_name_prefix="review")
    try:
        asked = readers.submit(agent.feedback, limit=limit, verdict="negative")
        verdicts = asked.result(timeout=SECONDS).feedback
        reads = [readers.submit(agent.trace, v.trace_id) for v in verdicts]
        wait(reads, timeout=max(0.0, ends - time.monotonic()))
    finally:
        readers.shutdown(wait=False, cancel_futures=True)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    examples: dict[tuple[str, str], list[str]] = defaultdict(list)
    general: list[dict[str, Any]] = []
    unread = 0
    for verdict, read in zip(verdicts, reads):
        try:
            used = _used(read.result(timeout=0))
        except Exception:
            # Not read in time, past the trace store's retention, or not
            # readable now.
            logger.warning("Trace %s of a verdict is not read", verdict.trace_id)
            unread += 1
            continue
        question = (verdict.questions or [""])[-1]
        if is_general(str(used.get("source") or "")):
            general.append(
                {"question": question, "note": verdict.note, "at": verdict.created_at}
            )
        for kind, key in (("metric", "metrics"), ("context_file", "context_files")):
            for name in used.get(key) or ():
                counts[(kind, name)] += 1
                if question and len(examples[(kind, name)]) < EXAMPLES:
                    examples[(kind, name)].append(question)
    items = [
        {
            "kind": kind,
            "name": name,
            "negative": count,
            "questions": examples[(kind, name)],
        }
        for (kind, name), count in sorted(counts.items(), key=lambda c: (-c[1], c[0]))
    ]
    return {
        "verdicts": len(verdicts),
        "items": items,
        "general": general,
        "unread": unread,
    }
