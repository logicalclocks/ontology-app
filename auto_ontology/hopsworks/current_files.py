# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The files of the system directory that are replaced while the app runs,
read as HopsFS holds them now.

The factory, the skill and an owner replace ``ontology.yaml`` through the
dataset API, and the jobs and the skill replace ``system.yaml``, while the
app runs. A long-lived pod's HopsFS mount keeps the size of a file it has
read, so after a replacement a read through it returns the new content cut
to the old size. The app therefore reads these files through the dataset
API as the member who runs it (:func:`read`), as the documents job reads
documents; a job starts in a fresh pod and reads them through the mount.

:class:`CurrentFile` keeps what a read last parsed: a read that fails or
does not parse never replaces it. It is logged when it starts failing and
when it reads again, and :meth:`CurrentFile.state` says it, for the app's
status.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Generic, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

HOPSFS_MOUNT = Path("/hopsfs")
#: Seconds a read is reused, so that one request's reads of a file cost one
#: download.
MAX_AGE = 5.0


def project_path(path: Path, mount: Path | None = None) -> str | None:
    """``path`` relative to the project, as the dataset API names it, when it
    is on the HopsFS ``mount`` (:data:`HOPSFS_MOUNT` by default); ``None``
    otherwise."""
    mount = mount or HOPSFS_MOUNT
    absolute = Path(path).absolute()
    if not absolute.is_relative_to(mount):
        return None
    return absolute.relative_to(mount).as_posix()


def read(path: Path, mount: Path | None = None) -> bytes:
    """The bytes of ``path`` as HopsFS holds them now: through the dataset
    API as the process's login for a file on the ``mount``
    (:data:`HOPSFS_MOUNT` by default), from the local file otherwise.
    Raises what the client or the file system raises."""
    relative = project_path(path, mount)
    if relative is None:
        return Path(path).read_bytes()
    from auto_ontology.hopsworks.client import download

    return download(relative)


def text(path: Path, mount: Path | None = None) -> str:
    """The UTF-8 text of ``path`` as HopsFS holds it now (:func:`read`)."""
    return read(path, mount).decode("utf-8")


@dataclass(frozen=True)
class FileState:
    """Whether the process uses a file as HopsFS holds it now. ``current``
    is false when the latest read failed or did not parse, ``error`` says
    why, and the process goes on with what it read at ``read_at`` (null:
    what it read when it started)."""

    path: str
    current: bool
    read_at: datetime | None
    error: str | None


class CurrentFile(Generic[T]):
    """``path`` parsed by ``parse`` as HopsFS holds it now, read at most once
    every ``max_age`` seconds. ``started`` gives what the process read when
    it started, used until a read parses. Thread-safe."""

    def __init__(
        self,
        path: Path,
        parse: Callable[[bytes], T],
        *,
        started: Callable[[], T] | None = None,
        reader: Callable[[Path], bytes] = read,
        max_age: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = path
        self._parse = parse
        self._started = started
        self._read = reader
        self._max_age = MAX_AGE if max_age is None else max_age
        self._clock = clock
        self._lock = threading.Lock()
        self._value: T | None = None
        self._read_at: datetime | None = None
        self._checked: float | None = None
        self._error: str | None = None

    def get(self) -> T:
        """The file as it is now, or, when it cannot be read or parsed, what
        was last parsed, or before anything was, what the process started
        with. Raises what the read or ``parse`` raised when there is neither,
        and what ``started`` raises."""
        with self._lock:
            now = self._clock()
            fresh = self._checked is not None and now - self._checked < self._max_age
            if fresh and self._error is None and self._value is not None:
                return self._value
            if not fresh:
                self._checked = now
                try:
                    value = self._parse(self._read(self._path))
                except Exception as error:
                    self._failed(f"{type(error).__name__}: {error}")
                    if self._value is None and self._started is None:
                        raise
                else:
                    if self._error is not None:
                        logger.info("%s is read as it is now again", self._path)
                    self._value, self._error = value, None
                    self._read_at = datetime.now(UTC)
            if self._value is not None:
                return self._value
            if self._started is None:
                raise RuntimeError(f"{self._path} could not be read: {self._error}")
            return self._started()

    def expire(self) -> None:
        """Have the next :meth:`get` read the file, as after this process
        replaced it."""
        with self._lock:
            self._checked = None

    def _failed(self, reason: str) -> None:
        if reason == self._error:
            return
        if self._value is not None:
            kept = f"the version read at {self._read_at.isoformat()}"
        elif self._started is not None:
            kept = "the version read when the process started"
        else:
            kept = "nothing read before"
        logger.warning(
            "Cannot read %s as it is now (%s); going on with %s",
            self._path,
            reason,
            kept,
        )
        self._error = reason

    def state(self) -> FileState:
        with self._lock:
            return FileState(
                str(self._path), self._error is None, self._read_at, self._error
            )


__all__ = ["MAX_AGE", "CurrentFile", "FileState", "project_path", "read", "text"]
