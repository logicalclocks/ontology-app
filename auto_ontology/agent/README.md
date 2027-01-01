<!--
SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
SPDX-License-Identifier: Apache-2.0
-->

# The chat agent

The rules are in the root `CLAUDE.md` ("The chat agent"). This file is how the agent, the app and the agent's chat page work together.

## The agent

An agent deployment built on the Hopsworks agent SDK (`app.py`, an `AgentApp`). It holds each member's conversations in the SDK's memory, traces every turn and records the feedback given on a reply. For each question it asks this app's chat (`POST /api/chat/completions`, `engine.py`) for the member who is chatting, in the app's conversation named by a UUID made from the agent's, and turns the app's events into the turn (`turn.py`): each step a span of the trace, the answer's text, and a closing link to the kept answer, `<app>#/chat?focus=<conversation>&message=<message>`. The agent's chat page reads that link and shows the answer through the app's answer route, `#/answer/<conversation>/<message>` (below).

## The link

The agent and the app both run as the system's owner and share `<system dir>/agent/` (`link.py`): the key the agent signs a member with, where the app is, and which deployment the agent is. The app reads the key once, when it starts, writing it when the file holds none, and keeps it until it stops (`server/agent_chat/service.py`); the agent reads it at every question. The agent signs each request with `x-ontology-agent-user`, `x-ontology-agent-time` and `x-ontology-agent-signature`, and sends the member's session in `x-ontology-agent-session`.

## The member's session

A member's token for the semantic layer (`X-Hopsworks-User-Token`) reaches the app only on that member's own requests through the Hopsworks app proxy. So the agent's chat page has the app keep it:

1. The page posts `POST /api/agent-chat/turn` through the proxy, which adds the member's token. The app keeps the token under a session, a random secret it makes for that page and returns with how long it keeps it: `{"session": ..., "seconds": 240}` (`server/agent_chat/turns.py`).
2. The page posts again with `{"session": ...}` well within those 240 s, and when it is shown again. The app keeps the new token under the same session while that session is live and the member's, and under a new one otherwise, which it returns.
3. A member holds at most 8 sessions, one per open chat page: a new one ends the one renewed least recently. Sessions live in the app process's memory only, which relies on Hopsworks running a Python app as one replica; a restarted app does not know them until each page renews.
4. The page puts the session in each run's `state` under `ontology_session` (`app.py` `SESSION_STATE`), which the SDK does not record on the trace. The agent sends it on in `x-ontology-agent-session`.
5. `server/authz.py` takes the agent's signature on `AGENT_PATHS` only, and only with a live session of the member it names; the route's queries then run with the token kept under it (`authz.member_token`). When the session it carries is not live, expired or unknown to a restarted app, the question is refused with 401 and `authz.NO_AGENT_TOKEN`, which the agent's reply shows; a question with no session never reaches the app (see "Who can ask"). The page asks for a session again at once when a reply opens with the first words of `NO_AGENT_TOKEN`, which `only_on_the_chat_page` begins with too, so they change together with the page.

## Who can ask

Only the chat app's page has a session: it is the one client that reaches the app through the Hopsworks app proxy as the member. Every other way to the agent carries no session, and the agent answers it with where to ask instead (`app.py` `only_on_the_chat_page`), without asking the app:

| Client | What reaches the agent | Answered |
|---|---|---|
| The chat app's page (AG-UI `/v1/run`) | the member, and the session in the run's `state` | yes |
| The Hopsworks agent panel (AG-UI through the deployment's proxy) | the member, and an empty `state` | no: ask on the Chat page |
| `/v1/chat`, A2A | a member or none (the SDK's subject is optional), and no session; A2A has no `state` | no: ask on the Chat page |
| Evaluations (`/v1/chat` from the evaluation job) | a member, and no `state` | no: ask on the Chat page |

A session for any of them needs a member's semantic-layer token on its way to the agent, which Hopsworks gives only to an app created with `semantic_access`, on that member's own requests.

## Changes the member confirms

A guide, and the ontology's items, the agent changes at once. What every member's later answers follow waits for the member: `AGENTS.md`, a file of a skill, a policy, and a `change_ontology` call that changes a rule of a policy document.

1. The agent posts the change (`POST /api/agent/context` or `POST /api/agent/operations`). The app checks it as it would to write it, holds it in memory (`server/agent_changes/held.py`) and answers `{"waiting": <id>, "changes": [...]}`.
2. The agent sends that id as `after` with the next change of the same answer. The app holds both under a new id and drops the earlier one: an id names what the member was shown, and cannot come to mean more.
3. After the answer come a line that says what waits and the link `<app>#/change/<id>`. The chat page takes the link out of the text, shows a row in its place and opens the dialog once by itself; any other client has the link.
4. The dialog frames the app's page of the change (`frontend/components/chatPage/ChangeView.tsx`), which shows the lines it removes and adds against the file as it is now. **Confirm** posts `/api/agent/changes/<id>/confirm`, **Discard** deletes the change, and **Later** leaves it waiting.
5. The app makes the whole change in one generation, as the member, with the role they have then. It writes nothing when a file was written since the agent read it, or a rule changed since: the change waits still, and the member asks again.

The agent cannot do step 4: the routes of a change are not in `AGENT_PATHS`, and the app refuses its signature there. A change is kept for a day, for the member it was proposed for alone, and not across a restart of the app. `read_context` gives the agent the member's newest waiting version of a file beside the file, so "make it shorter" goes on from that.

The agent's prompt and `/context/` are of a project copy, which lags a file by about a minute. When a text it writes leaves out lines of the file `read_context` gave it, `write_context` refuses it once and names those lines. A turn whose changes were all refused ends with "Nothing was changed in the ontology."

## The chat app

A Hopsworks app that runs the SDK's chat page, which the ontology factory's skill ships. The app's Chat page frames it while it serves (`GET /api/agent-chat`, `frontend/components/chatPage/ChatPage.tsx`). The page keeps the member's session as above and shows a kept answer by framing the app's answer route, `#/answer/<conversation>/<message>` (`frontend/components/chatPage/AnswerView.tsx`), which posts its height to the page. A change that waits is a dialog (above).
