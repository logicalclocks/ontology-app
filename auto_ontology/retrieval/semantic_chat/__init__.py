# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat as a query of the system's semantic project (plans D42, D43).

A question, once the follow-up rewrite, the custom prompts, the acronyms and
the entity phase have run as before, is answered in these steps, each call
of the semantic layer made as the member who asked:

1. Retrieval (:mod:`.retrieve`): metrics, Terms, column attributes and saved
   questions by meaning and by name, and from them the tables, their
   columns' fields and the metrics that read them, from the graph's mirror
   of the served build. A named entity's column gives its field.
2. Names: the catalog of the build the gateway serves the member, asked for
   each question, since the gateway may serve another caller another build:
   each table's metrics and what a query of it can group by, over its
   relationships too. Names are the catalog's, never composed.
3. One structured-output call on the strong model (:mod:`.plan`): a query of
   one table, a listing, "no metric fits" with a drafted metric, "no
   group-by for this", or an answer about the ontology itself.
4. The query is checked against the catalog, written as MetricFlow SQL
   (:mod:`auto_ontology.hopsworks.semantic_sql`) and compiled with
   ``sql()``; a refusal is given back to the model for at most three
   repairs. A drafted metric the app or the layer refuses is repaired too;
   when the repair gives neither a query nor a draft, the answer is
   ``refused`` and says why no metric could be drafted.
5. ``execute()`` as the member; the rows, the compiled SQL, the build,
   whether the row cap cut the rows and whether they came from the cache are
   the gateway's own answer.

A drafted metric (:mod:`.drafts`) is validated as an unsaved file, stored in
RonDB and confirmed by its asker through the app's draft routes. Nothing
here reads a source but through the semantic layer.
"""

from auto_ontology.retrieval.semantic_chat.chat import (
    Question,
    SemanticChat,
    configured,
)

__all__ = ["Question", "SemanticChat", "configured"]
