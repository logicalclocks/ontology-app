<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Release notes

This project is derived from NVIDIA Auto-Ontology, whose own release notes and text-to-SQL benchmarks (BEAVER, BIRD-Interact) are on the [upstream releases page](https://github.com/NVIDIA/auto-ontology/releases). These notes cover what changed for Hopsworks and what the changes measure. The work up to HWORKS-3940 was done in a fork of the upstream repository and imported here without its history.

## HWORKS-3744: the chat agent works with tools

- **A turn is an agent on the system's `llm`**, the model the app plans with, built on deepagents. It asks the app's planner for the data, reads the graph with Cypher, searches the ontology, lists and reads tables and metrics from the semantic layer as the member who asks, and keeps files in a directory of the conversation's own. It runs no commands. While the model cannot be reached, the app's chat answers alone, as before.
- **It changes the ontology for the member who asks**, within their role: the operations of the Taxonomy, Processes and Terms views, a Term's synonyms, acronyms and the context files, each change in a generation of its own that a restore undoes. Tags and the rules that set them are not among them. It reads a context file as it is before it replaces or deletes it, and an answer names a change the app did not confirm.
- **What every member's answers follow changes once the member confirms it.** A change to `AGENTS.md`, a skill, a policy or a rule of a policy document opens a dialog with the answer that proposes it, which shows the lines it removes and adds, with **Confirm**, **Discard** and **Later**. The agent has no way to confirm it. A proposal is kept for a day, and is refused once somebody else changed the file or the rule. Guides and the ontology's items change at once, as before.
- **Context files.** `AGENTS.md`, skills, policies and guides are written on **Settings > Context** or by the agent, kept in the graph, and written with Markdown views of the ontology into every project copy, where the agent reads them. The views mark what nobody has certified with `[not reviewed]`, and **Data > Context** says that they are generated.
- **Policy documents.** A document can be a `policy`: it is read as a guide is, and its business rules, with the policies of the context files, are in the agent's prompt on every turn. A policy grants no access.
- **Every answer ends with where it came from**, worked out from the tools the turn called, with the figures no tool gave. The items used by the answers members marked wrong are listed for review on **Settings > Context**.

## HWORKS-4265: the semantic layer on MetricFlow v2

Branch `HWORKS-4265`. Needs a Hopsworks whose semantic layer runs MetricFlow v2 and whose app proxy sends member tokens to apps with semantic access.

- **The generated semantic project is MetricFlow v2.** `models/generated.yml` holds `knowledge:` YAML: one dataset per feature group with `source: ref('<feature group>')`, its key, a relationship per foreign key, and metrics as aggregate calculations, ratio and derived ones as expressions over `AGG(...)`. A division, also in a drafted metric, is written `CAST(a AS DOUBLE) / NULLIF(b, 0)`, since Trino divides whole numbers as whole numbers. A dataset whose rows have a date records under `meta.ontology.time` the date its metrics are reported by, its own (`order_date`) or a parent's over a relationship (`sales_orders.order_date`), and why; no calculation stands for it. A metric is named uniquely within its dataset, and a proposal that counts the dataset's key, unless its feature group has an event time and so repeats a key over time, or computes what another metric does, is left out. No `dbt_project.yml` or time spine is written, and the project is created without a format. A semantic project an earlier version published keeps files the compiler refuses (`dbt_project.yml`, `models/time_spine.yml`, `models/drafted/*.yml` with `metrics:`): delete them, or the semantic project, before the next compile, which then publishes it again.
- **Certified questions are saved queries.** Each is `models/saved/<name>.sql`, a MetricFlow SQL query under a `{{ config(metricflow=true, ...) }}` header; a suggested question carries its statement in `structured_query.sql` until it is certified.
- **Chat plans one query of one table** and the app writes it as MetricFlow SQL: metrics as `AGG(<metric>)`, fields over relationships as `customer.country`, a time grain as `DATE_TRUNC`. A request names a group-by by its path (`city.state_province.name`) and a grain after a colon (`order_date:month`); a time range names the date it bounds; the planner is told the date each table is reported by. An answer's columns have plain names (`state_province_name`, `order_date_month`, never two alike) and `labels`, what the semantic layer calls them, which tables and charts show. An answer's `semantic_query` keeps the request, the `statement` it sent and the `sql` the layer compiled; `served_from` is gone. `cut` is true when the answer holds only a part of what the query has, for the gateway's row cap or the app's own 1000 rows, and the answer, its table and its tile say so. A query with group-bys, from the chat, a starting question, a tile's refresh, a suggestion's run or a confirmed draft, is sent with a `LIMIT` of at most 1001, one row more than an answer keeps. A metric over a window is queried only grouped by what the window orders by.
- **Every query runs as the member who asks.** Chat questions, starting questions, a drafted metric's question, dashboard tiles and a suggestion's run send the member token Hopsworks adds to the member's request (`X-Hopsworks-User-Token`), and are refused with 401 without one. The build an answer names is the one the gateway serves that member. The agent's chat page has the app keep the member's token in memory under a session the app makes for that page (`POST /api/agent-chat/turn`) and sends the session in the state of each run; a question the agent asks for a member runs only with a live session of that member's, which lasts four minutes after the page last renewed it. A member holds at most eight sessions: a new one ends the one renewed least recently. Jobs keep running as the system's owner and keep no rows.
- **Dashboard results are each member's own.** Tiles stay shared; a tile's rows are those of the member's own last refresh, and a member who never ran a tile sees none until they do. A refresh refused because the member may not read what the query reads deletes their rows of the tile. A tile saved before holds a query of MetricFlow v1, which no build accepts: remove it and add its question's new answer. A query whose time range names no date is refused, never run over every date: ask its question again.
- **A drafted metric is a dataset calculation**, saved as `models/drafted/<dataset>.<metric>.yml` and named `<dataset>.<metric>`. Before it is offered, its expression holds no SQL comment and its dataset is the table its question's query reads; a value it compares a column with is written as the column holds it in the build the graph mirrors, or the model is told the values there are and the draft names only the value no row has; and its question's query runs once as the asker with the expression written into it: a definition Trino cannot run is drafted again, twice at most. A confirmed metric whose own SQL Trino fails once served is taken out again, by the confirmation that saved its file only. A statement the gateway refuses as written, as a replica still on the build before does, is asked again until the wait ends and then said with the metric kept, and a question the new build cannot write is said at once with the metric kept. A confirmation that cannot read the asker's catalog once the build is valid leaves the draft pending confirmation with why, and the next confirmation checks it again.

## HWORKS-4183: the chat agent

Fork branch `HWORKS-4183`.

- **The chat is served by an agent deployment** built on the Hopsworks agent SDK, which the factory deploys beside the app. It keeps each member's conversations, traces every turn and records the thumbs up or down given on a reply with the turn's trace. It asks the app for the answers, so a question is planned with the turns the app kept, and the Chat page frames the agent's chat app, which shows under each reply the answer's query, chart or table. Without the agent the Chat page is the app's own chat.
- **A starting question is a turn of the conversation.** Asked as it is written, a question the ontology suggested is answered by its saved query and kept, so the next question can change it or ask about its result.

## HWORKS-3744: Auto Ontology as a Hopsworks factory

Fork branch `HWORKS-3744`, upstream `v1.3.0` and `main` merged.

### What changed

- **Runs inside a Hopsworks project.** The `ontology` factory builds a system: the API and UI run as one Python app, and ingest, compile, embed, reset, import and resolve run as Hopsworks jobs. Sources are Hopsworks data sources, and identity comes from the Hopsworks app proxy, mapped from the member's project role.
- **The ontology is a relate graph store.** Immutable `checkpoint-<id>` directories in the owner's home, accepted one generation at a time by a history in RonDB; the app and the jobs are writers under a fenced lease. RonDB keeps the operational tables.
- **Members other than the owner read a filtered copy** of each accepted generation under `Resources/ontology/<slug>/graph/`, built from an allowlist that leaves out what an Observer may not see.
- **The vectors are a relate vectors store** beside the graph, derived from it: every object's text is rendered from the graph, and a search drops a hit whose object changed in the caller's generation. Chat workers search the app's copy over a local socket.
- **Restore.** A Data owner lists the retained generations and restores one as a new generation (`hops ontology history`, `hops ontology restore`).
- **Mounting and the semantic layer.** Source tables become external feature groups, and compile publishes each database as a semantic project with suggested questions.
- **Entity resolution.** Columns that name entities are proposed and certified in the app; resolve writes every spelling and the entity it names to online feature groups, and chat finds an entity by any of its spellings.
- **Provenance** on every node and relationship: source, reference, time, who, generation.
- **Compile progress** on the Semantic Compilation settings page: the stage, the tables done and the time running.
- **relate 1.5.0, and the upgrade of a system built on 1.4.0.** relate 1.5.0 opens a store that 1.4.0 wrote read-only only after a writable open, and a checkpoint is never written again, so the first writer on 1.5.0 publishes the head of each store again with the same content (`store/upgrade.py`): the app before it serves, or a job right after its check-out. The app waits 30 s for a job's lease and then serves the head that job published, or does not start. A restore of a checkpoint 1.4.0 wrote publishes it the same way, the project's copy is built from the new generation, and a reader refuses a checkpoint 1.4.0 wrote with a message that names the upgrade, where relate's own message names a writable open, which would change an accepted checkpoint.
- **relate 1.7.0.** It reads the checkpoints and copies relate 1.5.0 wrote as they are, so a system built on 1.5.0 needs no step of its own, and writes store format 9, which 1.5.0 refuses. Once an app or a job on 1.7.0 has published, the system is not moved back, and a terminal or a cloned environment still on 1.5.0 no longer opens its checkpoints.
- **Dashboard.** Members who may chat keep answers that ran a semantic query as tiles of one shared dashboard, each its chart or table, refreshed by running the query again through the semantic layer with no model call, and opened to show the query, its SQL and the conversation it came from.

### Benchmarks

#### Answers on the example (jim-ontology, OpenAI `gpt-5.4-mini`, `text-embedding-3-small` at 1,024 dimensions)

| Check | Result |
|---|---|
| The five wwi questions, against the source | 5 of 5 |
| Entity resolution on Customer, 80 spellings, 48 entities, against a labelled set | precision 1.0, recall 1.0 (36 of 36 pairs) |
| Loadtest `e2e_ontology` (system build, phases, project copy as an Observer, entity resolution, semantic layer) | 15 of 15 |
| Loadtest `e2e_ontology_lineage` (writers, leases, kills, restore, in separate pods) | 16 of 16 |

#### The store on a cluster (jim-ontology, 2 cores and 4 GiB for the app pod)

| Operation | Median |
|---|---|
| Publish a generation | 1.20 s |
| Verify a checkpoint (download and check) | 0.68 s |
| Upload a checkpoint | 0.43 s |
| Check a checkpoint out | 0.13 s |
| Restore a generation | 1.52 s |
| An edit at the reference size, on an open candidate / as a writer of its own | 2.26 s / 2.74 s |
| A term edit in the app, end to end, edits 10 s apart | 1.50 s (1.37 to 2.00 s) |
| A job's publication until the app serves it | about 1.3 s (0.66 to 2.37 s) |
| The vectors published at a job's publication point | 1.0 to 1.2 s, 17 to 50 ms after the graph |
| The project's copy after an app edit | about 31 s (a 30 s debounce and the build) |
| Upgrade from the feature-group vectors: redeploy to the first answered question | 45 s |

| App pod memory | |
|---|---|
| Idle, after start and six questions | 994 MiB |
| Four questions at once, peak | 2,168 MiB of 4,096 MiB |

#### At the reference size, locally

Reference size: 3 databases of 5 schemas of 100 tables of 23 columns, about 36,800 nodes and 87,900 relationships.

| Operation | Result |
|---|---|
| Vectors store, 36,000 objects at 1,024 dimensions | 205 MB on disk |
| Open it read-only / build its index | 1.35 s / 2.2 s |
| A checked search (the fingerprint check included) | 8 to 40 ms |
| Four searches at once | 44 ms median, 72 ms at the 95th percentile |
| A search from a chat worker over the socket | 0.6 ms more than in the app's process |
| Reconcile with nothing changed / into an empty store | 2.4 to 2.9 s / 12.3 s |
| Import the whole store, statement by statement / in one transaction | 304 s / 1,201 s (86.5 MiB of write-ahead log, 34 percent of relate's cap) |
| Reset one database's semantic layer / catalog | 0.1 s / 1.5 s |
| The largest rule replay transaction | 38.6 MiB of write-ahead log, 15 percent of the cap |

Every read of the data-access layer at the reference size, 20 runs each after one not counted, on fork `e91afd16` with load average 1.2 to 1.5 (`auto_ontology/dal/tests/*_timing.py`). Each read's median is held to a threshold of about twice the largest median measured when the ontology moved to relate; all passed.

| Group | Reads | Median of the medians | 90th percentile | Slowest read |
|---|---:|---:|---:|---|
| Catalog | 41 | 0.3 ms | 28.6 ms | `fetch_schemas_by_ids` of all 34,500 rows, 176 ms |
| Terms | 36 | 2.1 ms | 11.6 ms | `find_unlinked_fk_columns` of a database of 11,500 columns, 159 ms |
| Analyses | 35 | 0.8 ms | 12.6 ms | `fetch_tables_from_sql_attributes` of 50, 27 ms |
| Exploration | 28 | 3.0 ms | 278 ms | `fetch_data_exploration_graph` of a database, 374 ms |
| Governance | 20 | 1.6 ms | 10.6 ms | `pii_tagged_column_ids` of 1,000, 11 ms |
| Access | 20 | 0.6 ms | 5.2 ms | `fetch_table_zones_map` as an admin, 15 ms |
| Search | 30 | 71.7 ms | 144 ms | `fetch_global_search` matching 50,000 columns, 240 ms |

On relate 1.5.0 every read passes its threshold too: two rounds on the same machine, each script on 1.4.0 and on 1.5.0 one after the other, with load average 1.3 to 6. Most medians move within the noise between rounds. Slower on 1.5.0 in both rounds: `fetch_column_attribute_columns_map` of 100, 4.3 to 11.9 ms (threshold 18 ms); `list_certified` of 300, 7.8 to 15.6 ms (29 ms); `fetch_attributes_of_pii_columns`, 11.3 to 18.8 ms (38 ms); `fetch_tags_map` of 1,000 columns, 10.4 to 16.3 ms (33 ms); `fetch_global_search` within a schema, 16.6 to 28.5 ms (54 ms). Faster: `fetch_term_table_pairs` of all, 13.9 to 7.5 ms. The vectors store, which keeps its vectors as strings, times the same on both (`vectors/tests/vectors_timing.py`).

A read in the app's process takes 1.0 ms at the median with no write running (1.2 ms at the 95th percentile).

On relate 1.7.0 the catalog, terms and exploration reads were timed against 1.5.0 on the same machine under load average 5 to 37, two rounds of 20 runs each, the fastest run of each read compared, since the load moves the medians. Every read is within its threshold, and each that differs by more than 1.3 times is faster on 1.7.0: `list_certified` of 300, 25.9 to 9.4 ms; `fetch_column_attribute_columns_map` of 100, 25.9 to 5.3 ms; `fetch_semantic_exploration_graph` of a database, 98.5 to 52.7 ms; `find_unlinked_fk_columns` of a database, 357 to 206 ms.

During ten writes, a read in the app's process takes 0.4 ms at the median and 0.6 ms at the 95th percentile on relate 1.5.0, which gives up the interpreter lock while a store opens and closes; measured beside it on relate 1.4.0, which kept the lock, the read waited for the writes' opens and closes: 129 ms and 308 ms (`store/tests/serving_timing.py`).

### Known limits

- A system moves to relate 1.5.0 while none of its jobs runs: a job on relate 1.4.0 holds the lease and publishes checkpoints relate 1.5.0 does not open read-only, and relate 1.4.0, in a terminal or an environment cloned before the upgrade, does not open what relate 1.5.0 publishes.
- Resolve lists a term's embedding keys by reading the vector feature group, which returns every embedding and at most 10,000 of them.
