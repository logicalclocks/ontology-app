# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""Checkpoints an older relate wrote, which the installed one opens read-only
only once they are published again.

relate 1.5.0 renamed the ownership markers of a store directory,
``.cypherlite.lock`` and ``.cypherlite.writer``, to ``.relate.lock`` and
``.relate.writer`` (relate PR 1056). It refuses a read-only open of a store
with the old markers until a writable open has renamed them, which leaves the
data files as they were and writes relate's own ``manifest.json`` again, and
relate 1.4.0 then refuses a read-only open of the store. relate 1.7.0 opens
what 1.5.0 wrote read-only as it is, so nothing is published again for it.
Every reader of an accepted generation opens it read-only, and a checkpoint is
never written again under its name, so the writer that finds the head written
by an older relate publishes it again: a copy, opened writable once and
closed, as the next generation, with the same content. The app does it before
it serves (:meth:`GraphService.start
<auto_ontology.store.serving.GraphService.start>`), a job right after its
check-out (:func:`~auto_ontology.jobs.runtime.pipeline_writer`), the app's
vectors at their next publication (:class:`~auto_ontology.vectors.serving.VectorsService`),
and a restore for the checkpoint it publishes again
(:func:`~auto_ontology.store.restore.restore`). The project's copy is built
from the new generation as from any other.

A checkpoint's ``publication.json`` names the relate that wrote it, so a
reader tells one from the other without opening the store.
"""

from __future__ import annotations

from pathlib import Path

import relate
from packaging.version import Version

from auto_ontology.store.errors import OutdatedCheckpointError
from auto_ontology.store.manifest import Manifest

#: The first relate whose checkpoints the installed relate opens read-only.
READ_ONLY_SINCE = Version("1.5.0")


def outdated(document: Manifest) -> bool:
    """Whether the installed relate opens the checkpoint ``document``
    describes read-only only after it was published again. ``document`` has
    passed :func:`~auto_ontology.store.manifest.check_known`."""
    written_by = Version(document.relate_version)
    return written_by < READ_ONLY_SINCE <= Version(relate.__version__)


def adopt(directory: Path) -> None:
    """Open the closed store in ``directory`` writable and close it, on the
    calling thread, so that relate renames the markers an older relate left.
    ``directory`` must be a copy nobody else reads: its file set changes.
    Raises ``relate.Error``."""
    relate.connect(str(directory)).close()


def refuse(document: Manifest) -> None:
    """Raise :class:`OutdatedCheckpointError` for a checkpoint that is
    :func:`outdated`, before a read-only open meets relate's own refusal,
    whose remedy, a writable open, would change a checkpoint that is never
    written again."""
    if outdated(document):
        raise OutdatedCheckpointError(
            f"checkpoint {document.checkpoint_id} (generation "
            f"{document.generation}) was written by relate "
            f"{document.relate_version}, which relate {relate.__version__} "
            "opens read-only only after it is published again: the app does "
            "it as it starts and a job as it checks the store out, and the "
            "project's copy is then built from the new generation. Never open "
            "a checkpoint writable"
        )
