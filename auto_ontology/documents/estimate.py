# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""What a selection of documents makes before the documents job reads it:
its files, the readable ones, and the passages a first run embeds, from the
files' sizes alone, as the ontology skill's README estimates them; and how
fast each embedding mode embeds passages.

A file the reader does not take makes no passage, nor does one larger than
the largest file it reads (:data:`~auto_ontology.documents.reader.MAX_BYTES`),
which the documents job refuses before downloading it. A PDF makes one per
:data:`PDF_BYTES`, the median over a large set of PDFs, whose pages hold
images and fonts beside their text; Markdown and text one per
:data:`TEXT_BYTES`, as the splitter cuts long text; a Word or Excel file one
per :data:`OFFICE_BYTES`, coarser, since the text is compressed inside it.
Every readable file makes at least one.
"""

from __future__ import annotations

import math
import posixpath
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from auto_ontology.documents.reader import MAX_BYTES, format_of
from auto_ontology.documents.sources import FileInfo, selects
from auto_ontology.hopsworks.config import DocumentsEntry

TEXT_BYTES = 720
PDF_BYTES = 24_000
#: The wwi order guide, 37,591 bytes of DOCX, makes 5 passages by the
#: README's count of its text.
OFFICE_BYTES = 7_500
_BYTES = {"pdf": PDF_BYTES, "docx": OFFICE_BYTES, "xlsx": OFFICE_BYTES}

#: Passages of about 800 characters embedded a second, by embedding mode
#: (plan section 7 item 9): an endpoint of the OpenAI API, the gateway's or
#: an external one, 100 (OpenAI's text-embedding-3-small answered 128 and
#: 395 a second through this client, HWORKS-3942 P3); a deployment of the
#: project as one of two CPU cores, a hypothesis until a cluster measures it.
EMBED_RATES = {"gateway": 100.0, "external": 100.0, "deployment": 1.5, "local": 1.5}
#: Passages a second a CPU core embeds in the job's own process: 1.5 on a
#: job's two cores (HWORKS-3942 P0).
CPU_RATE_PER_CORE = 0.75
#: The cores of a documents job as the ontology build creates it.
JOB_CORES = 2

#: Files listed at most for one count; a larger directory is cut there.
MAX_FILES = 10_000
#: Paths a count names of what it takes and of what it leaves out.
SAMPLE = 20


def passages(path: str, size: int) -> int:
    """The passages the file at ``path`` of ``size`` bytes makes; 0 for one
    the reader does not take."""
    found = format_of(path)
    if found is None:
        return 0
    return max(1, math.ceil(size / _BYTES.get(found, TEXT_BYTES)))


def embed_rate(mode: str, cores: float = JOB_CORES) -> float:
    """Passages a second the embedding ``mode`` embeds, on ``cores`` CPU
    cores in ``cpu`` mode."""
    if mode == "cpu":
        return CPU_RATE_PER_CORE * cores
    return EMBED_RATES.get(mode, EMBED_RATES["deployment"])


@dataclass(frozen=True)
class Count:
    """What ``entry`` takes of a directory or file listing: ``files``
    listed, ``matched`` by its recursion and patterns, ``readable`` of those
    the reader takes, of a format it reads and at most
    :data:`~auto_ontology.documents.reader.MAX_BYTES`, with their
    ``bytes``, extensions and passages; up to
    :data:`SAMPLE` paths below the entry's path of what it reads and of
    what it leaves out. ``truncated`` when the listing was cut at
    :data:`MAX_FILES`."""

    path: str
    files: int
    matched: int
    readable: int
    bytes: int
    passages_estimate: int
    by_extension: dict[str, int] = field(default_factory=dict)
    matched_sample: list[str] = field(default_factory=list)
    left_out_sample: list[str] = field(default_factory=list)
    truncated: bool = False


def _below(entry: DocumentsEntry, path: str) -> str:
    if path == entry.path:
        return posixpath.basename(path)
    return path[len(entry.path) + 1 :]


def count(
    entry: DocumentsEntry, listed: Sequence[FileInfo], limit: int = MAX_FILES
) -> Count:
    """:class:`Count` of ``listed``, ``entry.path``'s listing with at most
    one file more than ``limit``, which cuts it."""
    truncated = len(listed) > limit
    files = list(listed[:limit])
    matched = [info for info in files if selects(entry, info.path)]
    readable = [
        info
        for info in matched
        if format_of(info.path) is not None and info.size <= MAX_BYTES
    ]
    taken = {info.path for info in readable}
    return Count(
        path=entry.path,
        files=len(files),
        matched=len(matched),
        readable=len(readable),
        bytes=sum(info.size for info in readable),
        passages_estimate=sum(passages(info.path, info.size) for info in readable),
        by_extension=dict(
            Counter(
                posixpath.splitext(info.path)[1].lstrip(".").lower()
                for info in readable
            )
        ),
        matched_sample=[_below(entry, info.path) for info in readable[:SAMPLE]],
        left_out_sample=[
            _below(entry, info.path) for info in files if info.path not in taken
        ][:SAMPLE],
        truncated=truncated,
    )
