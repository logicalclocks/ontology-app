// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// One agent answer renders as up to two assistant bubbles (illumex-style):
// Message 1 — prose + SQL; Message 2 — charts, or the raw result table when
// visualization is off or produced nothing.
//
// The two bubbles land at different times because charts are a separate step
// run after the SQL pipeline resolves: Message 1 ships as soon as the answer
// is ready, Message 2 once the chart step (run server-side, right inside
// `_pump` — see auto_ontology/server/chat/router.py) finishes and streams back as its
// own `charts` SSE event. FastAPI builds and persists both (Message 2's
// formatting lives in auto_ontology/server/chat/helpers.py now — there is no client-side
// equivalent to keep in sync anymore), so history always matches the live view
// regardless of whether any browser tab stuck around to watch.

import { t } from '@/lib/i18n';
import { stringifySqlResponse } from '@/lib/sqlResponse';
import type { ChatMessage } from '@/types/chat';
import type { MetricDraft, SemanticQuery } from '@/types/semanticQuery';

export const genericAnswerError = (): string => t('chat.answer.genericError');

/** The agent's answer: prose in `response`, plus the SQL it ran and its result. */
export type AgentAnswer = {
	response?: string | null;
	sql_code?: string | null;
	sql_response_from_db?: unknown;
	thoughts?: string | null;
	semantic_query?: SemanticQuery | null;
	draft?: MetricDraft | null;
};

export type AnswerMessage = {
	content: string;
	sql?: string;
	sqlResponse?: string;
	thoughts?: string;
	semanticQuery?: SemanticQuery;
	draft?: MetricDraft;
};

const hasChartFence = (content: string): boolean =>
	/(^|\n)```(?:chart|chart-carousel)\b/.test(content);

/** Strip ```chart / ```chart-carousel fences so Message 1 stays prose-only. */
export const stripChartFences = (markdown: string): string =>
	markdown
		.replace(/(^|\n)```(?:chart|chart-carousel)\b[\s\S]*?```/g, '\n')
		.replace(/\n{3,}/g, '\n\n')
		.trim();

/**
 * Whether `message` is a Message 2 — the bubble carrying the charts or the
 * result table. Recognising it is what tells "this turn is fully written" from
 * "Message 2 is still on its way" when polling history for a finished run.
 */
export const isResultMessage = (message: {
	role: string;
	content: string;
	sqlResponse?: string | null;
}): boolean =>
	message.role === 'assistant' && (message.sqlResponse != null || hasChartFence(message.content));

// The kinds of an answer whose query the semantic layer ran, which a dashboard
// tile can run again; a redraw stands for the query of the answer it redrew.
const TILE_KINDS = new Set(['metric_query', 'listing', 'redraw']);

/**
 * For `messages[index]`, a Message 2: the id the server keeps its answer (the
 * Message 1 before it) under, when that answer can be saved as a tile of the
 * dashboard. Null for any other message, for an answer that ran no query (from
 * the documents alone, a refusal, a drafted metric) and for one not kept.
 */
export const tileAnswerId = (messages: ChatMessage[], index: number): string | null => {
	const answer = messages[index - 1];
	if (answer?.role !== 'assistant' || !isResultMessage(messages[index])) return null;
	const query = answer.semanticQuery;
	if (answer.persistedId == null || query?.request == null || query.rows == null) return null;
	return query.kind != null && TILE_KINDS.has(query.kind) ? answer.persistedId : null;
};

/**
 * Whether `messages[index]`, a Message 2, shows only a part of what its
 * answer's query has.
 */
export const showsPart = (messages: ChatMessage[], index: number): boolean =>
	isResultMessage(messages[index]) && messages[index - 1]?.semanticQuery?.cut === true;

/**
 * What the semantic layer calls the columns of `messages[index]`'s rows: of
 * its own query, or of the answer a Message 2 follows.
 */
export const columnLabels = (messages: ChatMessage[], index: number): Record<string, string> =>
	messages[index]?.semanticQuery?.labels ??
	(isResultMessage(messages[index]) ? messages[index - 1]?.semanticQuery?.labels : null) ??
	{};

/** Message 1: prose, the semantic query with its SQL, and a drafted metric, ready the moment the answer lands. */
export const buildSqlAnswerMessage = (answer: AgentAnswer): AnswerMessage | null => {
	const { response, sql_code: sqlCode, thoughts } = answer;
	const prose = stripChartFences(response ?? '');
	const semanticQuery = answer.semantic_query ?? undefined;
	const draft = answer.draft ?? semanticQuery?.draft ?? undefined;

	if (prose || sqlCode || draft) {
		return {
			content: prose,
			sql: sqlCode || undefined,
			thoughts: thoughts ?? undefined,
			semanticQuery,
			draft,
		};
	}

	// Nothing to say and no executed result for Message 2 to fall back on —
	// surface something rather than leaving the user without a reply.
	if (stringifySqlResponse(answer.sql_response_from_db) === undefined) {
		return { content: genericAnswerError() };
	}
	return null;
};
