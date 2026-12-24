# SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
# SPDX-License-Identifier: Apache-2.0

"""The link between a system's chat agent and its app.

Both run as the system's owner, so both read ``<system dir>/agent/`` in the
owner's home, which no other member reads:

``key``       a random key the app writes once, readable by its owner only.
              The agent signs the member it asks for with it, as the app
              proxy signs a member for a browser, and the app accepts that
              signature on its chat routes only
              (:mod:`auto_ontology.server.authz`).
``app-*.json`` where the app is: its address inside the cluster, and the
              address members open it at. Written under a new name when it
              changes, never again under one a mount has read; the newest
              name is the one that holds.
``agent-*.json`` which agent deployment the agent is, written by the agent
              the same way.

Without the key file the app accepts no agent signature.

A question the agent asks for a member also carries the session the
member's chat page had the app keep their token under, in
:data:`SESSION_HEADER` (:mod:`auto_ontology.server.agent_chat.turns`): the
app takes a signed request only with a live session of the member it names.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from auto_ontology.hopsworks.identity import MAX_SIGNATURE_AGE_SECONDS, IdentityError

DIRECTORY = "agent"
KEY_FILE = "key"
_KEY = re.compile(r"[0-9a-fA-F]{64}")
ADDRESS_PREFIX = "app-"
AGENT_PREFIX = "agent-"
_SUFFIX = ".json"

USER_HEADER = "x-ontology-agent-user"
TIME_HEADER = "x-ontology-agent-time"
SIGNATURE_HEADER = "x-ontology-agent-signature"
SESSION_HEADER = "x-ontology-agent-session"
#: Signed with the member and the time, so that no signature the app proxy
#: made for a browser is one of the agent's, whatever the keys.
_CONTEXT = "ontology-agent-v1"

#: The app's port inside the cluster, and the suffixes of its pod's name
#: after its Service's: the Deployment's ReplicaSet and pod hashes.
APP_PORT_ENV = "APP_PORT"
_POD_SUFFIXES = 2


@dataclass(frozen=True)
class Address:
    """Where the app is: ``internal`` for the agent, inside the cluster, and
    ``public`` for a member's browser, ``None`` when the app does not know it."""

    internal: str
    public: str | None = None


def directory(system: Path) -> Path:
    return system / DIRECTORY


def ensure_key(system: Path) -> str:
    """The link's key, written first when the system has none, and anew over
    a file that holds no key. It is written whole under a temporary name and
    renamed."""
    target = directory(system) / KEY_FILE
    found = read_key(system)
    if found:
        return found
    target.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(32)
    staged = target.with_name(f".{KEY_FILE}.{secrets.token_hex(4)}")
    descriptor = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        # Set again: a HopsFS mount creates a file with the mount's own mode.
        os.fchmod(descriptor, 0o600)
        file.write(key)
    # Another start of the app may have written it since the read above.
    found = read_key(system)
    if found:
        staged.unlink()
        return found
    os.replace(staged, target)
    return key


def read_key(system: Path) -> str | None:
    """The link's key, or ``None`` when the file is missing or holds anything
    but a key: 64 hexadecimal characters."""
    try:
        key = (directory(system) / KEY_FILE).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    return key if _KEY.fullmatch(key) else None


def _digest(key: str, member: str, signed_at: int) -> str:
    message = f"{_CONTEXT}\n{member}\n{signed_at}".encode()
    return hmac.new(key.encode("utf-8"), message, hashlib.sha256).hexdigest()


def sign(member: str, key: str, *, now: float | None = None) -> dict[str, str]:
    """The headers of a request the agent makes for ``member``."""
    signed_at = int(time.time() if now is None else now)
    return {
        USER_HEADER: member,
        TIME_HEADER: str(signed_at),
        SIGNATURE_HEADER: _digest(key, member, signed_at),
    }


def signed(headers: Mapping[str, str]) -> bool:
    """Whether a request claims to be the agent's."""
    return headers.get(SIGNATURE_HEADER) is not None


def verify(
    headers: Mapping[str, str], key: str | None, *, now: float | None = None
) -> str:
    """The member the agent asks for. Raises :class:`IdentityError` when the
    system has no key, or the signature is missing, wrong or older than
    :data:`~auto_ontology.hopsworks.identity.MAX_SIGNATURE_AGE_SECONDS`."""
    if not key:
        raise IdentityError("this system has no chat agent")
    member = headers.get(USER_HEADER)
    stamp = headers.get(TIME_HEADER)
    signature = headers.get(SIGNATURE_HEADER)
    if not member or not stamp or not signature:
        raise IdentityError("request was not signed by the chat agent")
    try:
        signed_at = int(stamp)
    except ValueError:
        raise IdentityError("malformed signature time") from None
    current = time.time() if now is None else now
    if abs(current - signed_at) > MAX_SIGNATURE_AGE_SECONDS:
        raise IdentityError("stale signature")
    if not hmac.compare_digest(_digest(key, member, signed_at), signature.lower()):
        raise IdentityError("bad signature")
    return member


def own_address(environ: Mapping[str, str] | None = None) -> Address:
    """The address of the app this process is, from what Hopsworks gives its
    pod: the Service its pod is behind, or the pod itself where its name is
    not a Deployment's."""
    env = os.environ if environ is None else environ
    port = env.get(APP_PORT_ENV) or "8080"
    pod = env.get("HOSTNAME") or socket.gethostname()
    parts = pod.split("-")
    if pod.startswith("pythonapp-") and len(parts) > _POD_SUFFIXES + 1:
        host = "-".join(parts[:-_POD_SUFFIXES]) + "-svc"
    else:
        host = socket.gethostbyname(socket.gethostname())
    public_host = env.get("HOPSWORKS_PUBLIC_HOST")
    path = env.get("APP_PUBLIC_PATH")
    public = None
    if public_host and path:
        origin = public_host if "://" in public_host else f"https://{public_host}"
        public = f"{origin.rstrip('/')}/{path.strip('/')}/"
    return Address(internal=f"http://{host}:{port}", public=public)


def _records(system: Path, prefix: str) -> list[Path]:
    """The records named ``prefix``, oldest first: their names sort by when
    they were written."""
    try:
        names = os.listdir(directory(system))
    except OSError:
        return []
    return [
        directory(system) / name
        for name in sorted(names)
        if name.startswith(prefix) and name.endswith(_SUFFIX)
    ]


def _newest(system: Path, prefix: str) -> dict[str, Any] | None:
    for path in reversed(_records(system, prefix)):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict):
            return record
    return None


def _write(system: Path, prefix: str, record: dict[str, Any]) -> None:
    """Record ``record`` under a new name, unless the newest one says so already."""
    if _newest(system, prefix) == record:
        return
    earlier = _records(system, prefix)
    folder = directory(system)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}{time.time_ns() // 1000:020d}{_SUFFIX}"
    staged = folder / f".{name}.{secrets.token_hex(4)}"
    staged.write_text(json.dumps(record), encoding="utf-8")
    os.replace(staged, folder / name)
    for path in earlier:
        try:
            path.unlink()
        except OSError:
            pass


def write_address(system: Path, address: Address) -> None:
    """Record where the app is."""
    _write(
        system, ADDRESS_PREFIX, {"internal": address.internal, "public": address.public}
    )


def read_address(system: Path) -> Address | None:
    """Where the app last said it is, or ``None`` when it never started."""
    record = _newest(system, ADDRESS_PREFIX) or {}
    internal = record.get("internal")
    if not isinstance(internal, str) or not internal:
        return None
    public = record.get("public")
    return Address(
        internal=internal, public=public if isinstance(public, str) else None
    )


def write_agent(system: Path, deployment: str) -> None:
    """Record which agent deployment the system's agent is."""
    _write(system, AGENT_PREFIX, {"deployment": deployment})


def read_agent(system: Path) -> str | None:
    """The agent deployment the agent last said it is, or ``None`` when no
    agent of the system ever started."""
    deployment = (_newest(system, AGENT_PREFIX) or {}).get("deployment")
    return deployment if isinstance(deployment, str) and deployment else None
