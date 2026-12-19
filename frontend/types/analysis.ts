// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { AnalysisState, SuggestionPublication } from '@/enums/analysis';

/** The semantic-layer query a suggested analysis is answered by. */
export type StructuredQuery = {
	/** The catalog database it was asked of. */
	database: string;
	/** The name of its saved query in that database's semantic project, which holds it once certified. */
	name: string;
	question: string;
	/** The one table the query reads, a dataset or a constellation. */
	table: string | null;
	/** Metrics of `table`, by their name in it. */
	metrics: string[];
	/** Fields of `table`, as `SemanticRequest.group_by` names them. */
	group_by: string[];
	/** SQL conditions over `group_by` names. */
	where: string[];
	/** A leading `-` sorts descending. */
	order_by: string[];
	limit: number | null;
	/** The query as MetricFlow SQL; null when it was stored without one. */
	sql: string | null;
	why: string | null;
	/** `model` or `query_history`. */
	source: string;
	model: string | null;
};

/** A question the ontology suggested of a database's semantic layer. */
export type CustomAnalysis = {
	id: string;
	name: string;
	description: string | null;
	state: AnalysisState;
	structured_query: StructuredQuery | null;
};

export type SuggestionDecision = {
	analysis: CustomAnalysis;
	publication: SuggestionPublication;
};

/**
 * A bulk certify or reject: the questions now in the state asked, as they
 * stand; the ids that are no suggestion, with the reason; and whether the
 * publication started, null when no question changed.
 */
export type SuggestionsBulkResult = {
	done: CustomAnalysis[];
	skipped: { id: string; reason: string }[];
	publication: SuggestionPublication | null;
};
