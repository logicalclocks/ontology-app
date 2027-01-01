# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write auto_ontology/server/route_permissions.json from the public API spec.

Upstream checked permissions in its Next.js gateway, one ``withPermission`` per
route, and recorded each in the spec as ``x-auto-ontology-permissions``. On
Hopsworks the FastAPI app checks them itself, from the table this writes. Path
parameters are normalised to ``{}`` because the gateway and FastAPI name them
differently. Routes the spec never had are added from :data:`EXTRA`.

Run: uv run python -m dev_tools.generate_route_permissions
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "docs" / "openapi" / "auto-ontology-api.json"
OUTPUT = ROOT / "auto_ontology" / "server" / "route_permissions.json"

#: Routes added on Hopsworks, or that only the backend served upstream.
EXTRA: dict[str, list[str]] = {
    "GET /api/me": [],
    # The UI's own text, which every member's UI reads before it renders.
    "GET /api/ui/messages": ["catalog:read"],
    "GET /api/sources": ["connection:read"],
    # Changing the sources has the owner's ingest job mount tables and
    # delete from the catalog: a Data owner's, as connection:manage.
    "GET /api/sources/available/tables": ["connection:manage"],
    "GET /api/sources/available/feature-groups": ["connection:manage"],
    "POST /api/sources": ["connection:manage"],
    "PUT /api/sources": ["connection:manage"],
    "DELETE /api/sources": ["connection:manage"],
    "POST /api/sources/ingest": ["connection:manage"],
    "POST /api/semantic-compilation/trigger": ["semanticCompilation:manage"],
    "GET /api/graph": ["catalog:read"],
    "GET /api/graph/history": ["checkpoint:read"],
    "POST /api/graph/restore": ["checkpoint:restore"],
    # Data owners and the system's owner: relate 1.7.0 cannot bound a statement's
    # memory. The chat agent's statements are taken for any member who may chat
    # (server/authz.py, permissions_for), which HWORKS-3744 accepts.
    "GET /api/graph/stores": ["cypher:query"],
    "POST /api/graph/query": ["cypher:query"],
    "POST /api/terms/bulk": ["catalog:edit"],
    "POST /api/commands/interpret": ["catalog:edit"],
    "POST /api/commands/apply": ["catalog:edit"],
    # The chat agent's context files: a policy takes a Data owner, in the route.
    "GET /api/context": ["catalog:read"],
    "GET /api/context/file": ["catalog:read"],
    "GET /api/context/tree": ["catalog:read"],
    "GET /api/context/tree/file": ["catalog:read"],
    "POST /api/context/file": ["catalog:edit"],
    "DELETE /api/context/file": ["catalog:edit"],
    "GET /api/context/review": ["catalog:edit"],
    # What a command's Apply writes, which the chat agent writes for a member.
    "POST /api/agent/operations": ["catalog:edit"],
    "POST /api/agent/context": ["catalog:edit"],
    # The member's word on a change the agent proposed, never the agent's.
    "GET /api/agent/changes/{}": ["catalog:edit"],
    "POST /api/agent/changes/{}/confirm": ["catalog:edit"],
    "DELETE /api/agent/changes/{}": ["catalog:edit"],
    # What the chat agent reads of the semantic layer, with the member's token.
    "POST /api/agent/semantic": ["chat:use"],
    "POST /api/commands/cancel": ["catalog:edit"],
    "POST /api/commands/stop": ["catalog:edit"],
    # A member's own commands only: the routes read and clear the caller's.
    "GET /api/commands/history": ["catalog:edit"],
    "DELETE /api/commands/history": ["catalog:edit"],
    "GET /api/custom-analyses/suggestions": ["chat:use"],
    # Whether the app serves the chat of the system's agent deployment.
    "GET /api/agent-chat": ["chat:use"],
    # Keeps the caller's member token for the questions the agent asks.
    "POST /api/agent-chat/turn": ["chat:use"],
    "POST /api/custom-analyses/{}/run": ["chat:use"],
    "POST /api/custom-analyses/{}/certify": ["analysis:manage"],
    "POST /api/custom-analyses/{}/reject": ["analysis:manage"],
    "POST /api/custom-analyses/bulk": ["analysis:manage"],
    # A member deletes their own conversations; the route lets a holder of
    # conversation:delete delete anyone's.
    "DELETE /api/conversations/{}": ["conversation:write"],
    # Chat drafts a metric for its asker, who alone reads and confirms it.
    "GET /api/metric-drafts/{}": ["chat:use"],
    "POST /api/metric-drafts/{}/confirm": ["chat:use"],
    # The dashboard's tiles show data, as chat answers do: the members who
    # may chat read and change the one dashboard, and nobody else reads it.
    "GET /api/dashboard": ["chat:use"],
    "POST /api/dashboard/tiles": ["chat:use"],
    "PATCH /api/dashboard/tiles/{}": ["chat:use"],
    "DELETE /api/dashboard/tiles/{}": ["chat:use"],
    "POST /api/dashboard/tiles/{}/refresh": ["chat:use"],
    "GET /api/configurations/entity-resolution-pii": ["pii:read"],
    "PUT /api/configurations/entity-resolution-pii": ["pii:manage"],
    # Writes check the Term's edit rule (catalog:edit or its owner) in the
    # route, as PATCH /api/terms/{} does.
    "GET /api/terms/{}/entity-columns": ["catalog:read"],
    "POST /api/terms/{}/entity-columns": ["catalog:read"],
    "POST /api/terms/{}/entity-columns/{}/certify": ["catalog:read"],
    "POST /api/terms/{}/entity-columns/{}/reject": ["catalog:read"],
    "GET /api/terms/{}/entities": ["catalog:read"],
    "GET /api/terms/{}/metrics": ["catalog:read"],
    "POST /api/terms/{}/entities/merge": ["catalog:read"],
    "POST /api/terms/{}/entities/{}/split": ["catalog:read"],
    "GET /api/documents": ["catalog:read"],
    "GET /api/documents/count": ["catalog:read"],
    "GET /api/documents/items": ["catalog:read"],
    "GET /api/documents/graph": ["catalog:read"],
    "GET /api/documents/processes": ["catalog:read"],
    "POST /api/documents/items/{}/{}/certify": ["catalog:edit"],
    "POST /api/documents/items/{}/{}/reject": ["catalog:edit"],
    "POST /api/documents/{}/scan": ["catalog:edit"],
    "PUT /api/documents/{}/kinds": ["catalog:edit"],
    # Adding documents has the owner's job read and index them, with the
    # system's models: a Data owner's, as document:manage.
    "GET /api/documents/entries": ["catalog:read"],
    "POST /api/documents/entries": ["document:manage"],
    "DELETE /api/documents/entries": ["document:manage"],
    "POST /api/documents/run": ["document:manage"],
    "POST /api/documents/remove": ["document:manage"],
    # The route itself answers 403 for a member other than the system's owner,
    # who alone holds document:delete, with what to do instead.
    "POST /api/documents/delete": ["document:manage"],
    "POST /api/documents/files/count": ["document:manage"],
    "POST /api/documents/classify": ["document:manage"],
    "POST /api/documents/patterns": ["document:manage"],
    "GET /api/project-files": ["document:manage"],
}

#: Routes upstream had that the Hopsworks app does not serve.
DROPPED = re.compile(
    r"^/api/(auth|api-tokens|invitations|sso-discovery|sso-providers|zones|groups|connections"
    r"|pql-analyses|model|sql-attributes|exploration/sql-attributes|exploration/sql"
    r"|configurations/sql-query-timeout|terms/\{[^}]+\}/sql-attributes)(/|$)"
)
#: Methods of routes the app keeps that it no longer serves: an analysis is
#: suggested, never written by a person.
DROPPED_METHODS = frozenset(
    {
        "POST /api/custom-analyses",
        "PUT /api/custom-analyses/{}",
        "DELETE /api/custom-analyses/{}",
        "POST /api/custom-analyses/validate",
    }
)


def key(method: str, path: str) -> str:
    return f"{method.upper()} {re.sub(r'\{[^}]+\}', '{}', path)}"


def build() -> dict[str, list[str]]:
    spec = json.loads(SPEC.read_text())
    table: dict[str, list[str]] = {}
    for path, operations in spec["paths"].items():
        if DROPPED.match(path):
            continue
        for method, operation in operations.items():
            if not isinstance(operation, dict) or key(method, path) in DROPPED_METHODS:
                continue
            permissions = operation.get("x-auto-ontology-permissions") or {}
            if permissions == "public":
                table[key(method, path)] = []
                continue
            table[key(method, path)] = sorted(
                f"{resource}:{action}"
                for resource, actions in permissions.items()
                for action in actions
            )
    table.update(EXTRA)
    return dict(sorted(table.items()))


def main() -> None:
    OUTPUT.write_text(json.dumps(build(), indent=2) + "\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
