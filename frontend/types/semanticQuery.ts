// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Mirrors `QueryRequest.record()` in `auto_ontology/hopsworks/semantic_project.py`. */
export type SemanticRequest = {
	/** The one table the query reads, a dataset or a constellation. */
	table: string | null;
	/** Metrics of `table`, by their name in it. */
	metrics: string[];
	/**
	 * Fields of `table` by their paths: its own (`status`), one over relationships
	 * (`customer.category`), a date with a grain after a colon (`order_date:month`).
	 */
	group_by: string[];
	/** Trino SQL conditions over fields by their paths. */
	where: string[];
	filters: { group_by: string; op: string; value: unknown }[];
	having: { metric: string; op: string; value: unknown }[];
	/** A leading `-` sorts descending. */
	order_by: string[];
	limit: number | null;
	/** Bounds the date `field` names, both ends inclusive. */
	time_range: { field: string; start: string | null; end: string | null } | null;
	/** `false` lists every row, not each distinct combination. */
	apply_group_by: boolean;
};

/** States of a drafted metric, as `auto_ontology/dal/schema.py` names them. */
export type MetricDraftState =
	| 'pending_confirmation'
	| 'confirming'
	| 'completed'
	| 'pending_promotion'
	| 'failed';

/** Mirrors `MetricDraft` in `auto_ontology/server/models.py`. */
export type MetricDraft = {
	id: string;
	/** `<dataset>.<metric>`. */
	name: string;
	label: string;
	/** What a confirmation names: the sha256 of `definition`. */
	hash: string;
	words: string;
	/** The `knowledge:` YAML saved under `models/drafted/` once confirmed. */
	definition: string;
	state: MetricDraftState;
	/** The semantic layer's message when the confirmation failed or waits. */
	message: string | null;
	build_id: number | null;
};

/** An item a name of a graph query was taken for. */
export type GraphItem = { id: string; type: string; name: string };

/**
 * A graph answer's query. Mirrors `Answer.record()` in
 * `auto_ontology/retrieval/semantic_chat/graph_queries.py`.
 */
export type GraphRecord = {
	/** `count`, `list`, `neighbours`, `process`, `path` or `gaps`. */
	query: string;
	parameters: Record<string, string | number | string[]>;
	/** What each name of the query was taken for, and what fit as well. */
	resolved: Record<
		string,
		{ asked: string; item: GraphItem | null; how: string | null; others: GraphItem[] }
	>;
	rows: number;
	/** How many a list, the gaps, or a process's steps and rules hold in all. */
	total: number | null;
	cut: boolean;
	/** False when a name fit nothing and no query ran. */
	ran: boolean;
};

/**
 * What an answer asked of the system's semantic project, and what the
 * gateway said of the run. Mirrors `SourceSemanticQuery` in
 * `auto_ontology/server/models.py`; fields absent from older answers.
 */
export type SemanticQuery = {
	project: string;
	saved_query?: string | null;
	build: number | null;
	/**
	 * `metric_query`, `listing`, `draft`, `no_metric_fits`, `no_dimension`, `information`,
	 * `document`, `redraw`, `about_result`, `no_earlier_turn`, `graph` or `refused`.
	 */
	kind?: string | null;
	request?: SemanticRequest | null;
	/** What the semantic layer calls the answer's columns, of those it labels. */
	labels?: Record<string, string> | null;
	/** The MetricFlow SQL statement the app sent to the semantic layer for `request`. */
	statement?: string | null;
	/** The SQL the semantic layer compiled `statement` to, which is what Trino ran. */
	sql?: string | null;
	rows?: number | null;
	/** The answer holds only a part of what the query has, for the gateway's row cap or the app's own. */
	cut?: boolean | null;
	/** The gateway's row cap cut the result. */
	truncated?: boolean | null;
	/** `hit`, `miss` or `bypass`. */
	cache?: string | null;
	stale?: boolean | null;
	/** What a `no_dimension` answer says has to be added. */
	missing?: string | null;
	explanation?: string | null;
	draft?: MetricDraft | null;
	/** Whether a query's answer also says what the documents state; null without documents. */
	with_documents?: boolean | null;
	/** The statements of documents that decided the query. */
	document_items?: { kind: string; id: string; name: string | null; state: string }[] | null;
	/** Why the answer was given without what the documents state. */
	documents_left_out?: string | null;
	/** The earlier turn of the conversation the answer is about, or its query was built from. */
	refers_to?: { turn: number; message_id: string | null; question: string } | null;
	/** A graph answer's query, and a redraw's of one. */
	graph?: GraphRecord | null;
};

/** A question answered through the semantic layer, as a confirmed draft answers it. */
export type SemanticAnswer = {
	response?: string | null;
	sql_code?: string | null;
	sql_columns?: string[];
	sql_response_from_db?: string[] | null;
	semantic_query?: SemanticQuery | null;
	error?: string | null;
};

/** `GET /api/metric-drafts/{id}` and `POST .../confirm`. */
export type MetricDraftResult = {
	draft: MetricDraft;
	answer: SemanticAnswer | null;
};
