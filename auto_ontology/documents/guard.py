# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Which project paths the app lists, reads and makes documents entries of,
and which entries the documents job reads.

The app lists and reads the project's files as its login, the system's
owner, and the documents job reads an entry's files as the member who runs
it, so a member who may add documents could otherwise have private files
indexed and then read their passages. A path is refused when:

- it is not written as the dataset API names one path of the project
  (:func:`normalised`): with an empty, ``.`` or ``..`` component, a first
  component ``Projects`` (a full path, which may name another project), a
  ``:`` (a shared dataset's ``<project>::<dataset>`` alias, or a scheme),
  a ``%`` (an encoded name), a backslash or a control character, each of
  which the dataset API may resolve to another path than the one checked;
- it is in a member's home other than the owner's;
- it is the system directory, or at or under one of its directories that
  hold what the app serves (:data:`DATA`): the graph and the vectors, the
  chats, the questions' analytics and the dashboard's results.

Another directory of the system directory, such as ``wwi_documents``, may
be read and made an entry of. A directory entry read with its
subdirectories is refused as well when it holds one of :data:`DATA`, and
``Users`` always, which holds every member's home. Each file and directory
a listing finds below an entry is refused by the same rules
(:meth:`Guard.refusal`), so a name the picker hides is not read through
the directory that holds it.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from auto_ontology.hopsworks.identity import app_owner

USERS = "Users"
#: The first component of a full path, ``Projects/<project>/...``.
PROJECTS = "Projects"
#: The directories of the system directory that hold what the app serves:
#: the graph and vectors stores (``hopsworks/ontology_store.py``), the
#: chats and the analytics (``infra/chat_files.py``), the dashboard's
#: results (``infra/dashboard_files.py``).
DATA = ("relate", "chats", "analytics", "dashboard")
#: Characters the dataset API may read as more than a name's: ``:`` starts a
#: scheme or a shared dataset's alias, ``%`` an encoded character.
_REFUSED = frozenset(":%\\")


class PathRefused(ValueError):
    """The path is not one the app may list, read or index."""


@dataclass(frozen=True)
class Guard:
    """The guard of a system whose directory is ``system`` in the project,
    such as ``Users/meb10000/sales-ontology``, and whose owner is the
    member ``owner``; either ``None`` when it is not known, which leaves
    no member's home open."""

    system: str | None
    owner: str | None

    @property
    def owner_home(self) -> str | None:
        """``Users/<owner>``."""
        return f"{USERS}/{self.owner}" if self.owner else None

    def browsable(self, path: str) -> str:
        """``path`` normalised, a directory the app may list, the project's
        root as ``""`` and ``Users``, which it lists as the owner's home
        alone. Raises :class:`PathRefused`."""
        found = normalised(path, root=True)
        if found in ("", USERS):
            return found
        return self.readable(found)

    def readable(self, path: str) -> str:
        """``path`` normalised, a file or directory the app may read.
        Raises :class:`PathRefused`."""
        found = normalised(path)
        parts = found.split("/")
        if parts[0] == USERS:
            home = "/".join(parts[:2])
            if len(parts) < 2 or home != self.owner_home:
                raise PathRefused(
                    f"{found} is in a member's home; only the system owner's "
                    "home is read"
                )
        if self.system and (
            found == self.system
            or any(_at_or_under(found, f"{self.system}/{name}") for name in DATA)
        ):
            raise PathRefused(
                f"{found} is the system's own directory, or in its graph, "
                "chats, analytics or dashboard"
            )
        return found

    def entry(self, path: str, recursive: bool = True) -> str:
        """``path`` normalised, one the app may make a documents entry of,
        and the documents job may read, with its subdirectories when
        ``recursive``. Raises :class:`PathRefused`."""
        found = normalised(path)
        if found == USERS:
            raise PathRefused("Users holds every member's home")
        found = self.readable(found)
        if recursive and self.system and _at_or_under(self.system, found):
            raise PathRefused(
                f"{found} holds the system's own directory; choose its "
                "subdirectories, or leave out its subdirectories"
            )
        return found

    def refusal(self, path: str) -> str | None:
        """Why ``path``, a file or directory a listing found, may not be
        read (:meth:`readable`); ``None`` when it may."""
        try:
            self.readable(path)
        except PathRefused as refused:
            return str(refused)
        return None

    def listed(self, parent: str, path: str) -> bool:
        """Whether ``path``, an item of the listing of ``parent``, is shown:
        of ``Users`` only the owner's home, and nothing refused."""
        if parent == USERS:
            return path == self.owner_home
        return path == USERS or self.refusal(path) is None


def _at_or_under(path: str, directory: str) -> bool:
    return path == directory or path.startswith(directory + "/")


def normalised(path: str, *, root: bool = False) -> str:
    """``path`` relative to the project, without a leading or trailing
    ``/``; ``""`` for the project's root when ``root``. Raises
    :class:`PathRefused` for an empty path and one not written as the
    dataset API names one path of the project, as the module says."""
    found = (path or "").strip().strip("/")
    if not found and root:
        return ""
    parts = found.split("/")
    if (
        any(part in ("", ".", "..") for part in parts)
        or parts[0] == PROJECTS
        or not _REFUSED.isdisjoint(found)
        or any(unicodedata.category(char) == "Cc" for char in found)
    ):
        raise PathRefused(
            f"{path!r} is not a path in the project as its datasets name it, "
            "such as Resources/handbooks, without :, %, a backslash, a control "
            "character or a . or .. part"
        )
    return found


def configured() -> Guard:
    """The guard of the system the process runs for, whose owner is the
    member the process runs as (:func:`~auto_ontology.hopsworks.identity.app_owner`):
    the app's login, and in a job the member who started the run."""
    from auto_ontology.hopsworks.config import system_directory
    from auto_ontology.hopsworks.current_files import project_path

    return Guard(project_path(system_directory()), app_owner())
