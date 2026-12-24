// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { IconName } from '@/common/icons';
import { SqlBlock } from '@/common/SqlBlock';
import { formatNumber, t, type TextKey } from '@/lib/i18n';
import type { GraphItem, GraphRecord, SemanticQuery, SemanticRequest } from '@/types/semanticQuery';
import { AnswerCard } from './AnswerCard';

const KINDS: Record<string, TextKey> = {
	metric_query: 'chat.query.kind.metricQuery',
	listing: 'chat.query.kind.listing',
	draft: 'chat.query.kind.draft',
	no_metric_fits: 'chat.query.kind.noMetricFits',
	no_dimension: 'chat.query.kind.noDimension',
	information: 'chat.query.kind.information',
	document: 'chat.query.kind.document',
	refused: 'chat.query.kind.refused',
	redraw: 'chat.query.kind.redraw',
	about_result: 'chat.query.kind.aboutResult',
	no_earlier_turn: 'chat.query.kind.noEarlierTurn',
	graph: 'chat.query.kind.graph',
};

const GRAPH_QUERIES: Record<string, TextKey> = {
	count: 'chat.query.graph.queries.count',
	list: 'chat.query.graph.queries.list',
	neighbours: 'chat.query.graph.queries.neighbours',
	process: 'chat.query.graph.queries.process',
	path: 'chat.query.graph.queries.path',
	gaps: 'chat.query.graph.queries.gaps',
};

const GRAPH_PARAMETERS: Record<string, TextKey> = {
	type: 'chat.query.graph.parameters.type',
	types: 'chat.query.graph.parameters.types',
	state: 'chat.query.graph.parameters.state',
	contains: 'chat.query.graph.parameters.contains',
	depth: 'chat.query.graph.parameters.depth',
	relationship: 'chat.query.graph.parameters.relationship',
	missing: 'chat.query.graph.parameters.missing',
	offset: 'chat.query.graph.parameters.offset',
	page_size: 'chat.query.graph.parameters.pageSize',
};

const NAMES: Record<string, TextKey> = {
	name: 'chat.query.graph.names.name',
	to: 'chat.query.graph.names.to',
	document: 'chat.query.graph.names.document',
};

const graphItem = (item: GraphItem): string =>
	t('chat.query.graph.item', { name: item.name, type: item.type });

const graphRowsText = (graph: GraphRecord): string => {
	const rows =
		graph.total != null
			? t('chat.query.graph.rowsOfTotal', { rows: graph.rows, total: graph.total })
			: formatNumber(graph.rows);
	return graph.cut ? t('chat.query.graph.rowsCut', { rows }) : rows;
};

const graphRows = (graph: GraphRecord): [string, string][] => {
	const query = graph.query in GRAPH_QUERIES ? t(GRAPH_QUERIES[graph.query]) : graph.query;
	const rows: [string, string][] = [[t('chat.query.graph.query'), query]];
	for (const [key, label] of Object.entries(GRAPH_PARAMETERS)) {
		const value = graph.parameters[key];
		// A count of several types names each under Types, the first included.
		if (key === 'type' && graph.parameters.types != null) continue;
		if (value != null) {
			rows.push([t(label), Array.isArray(value) ? value.join(', ') : String(value)]);
		}
	}
	for (const [key, label] of Object.entries(NAMES)) {
		const found = graph.resolved[key];
		if (found == null) continue;
		const taken = found.item ? graphItem(found.item) : t('chat.query.graph.nothingFits');
		rows.push([t(label), t('chat.query.graph.taken', { asked: found.asked, taken })]);
		if (found.others.length > 0) {
			rows.push([t('chat.query.graph.alsoFits'), found.others.map(graphItem).join(', ')]);
		}
	}
	if (graph.ran) rows.push([t('chat.query.rows'), graphRowsText(graph)]);
	return rows;
};

// The kinds whose answer says why no query ran: shown as a notice.
const REFUSALS = new Set(['no_metric_fits', 'no_dimension', 'refused', 'no_earlier_turn']);

const valueText = (value: unknown): string =>
	typeof value === 'string' ? `'${value}'` : JSON.stringify(value);

const orderText = (name: string): string =>
	name.startsWith('-') ? t('chat.query.descending', { name: name.slice(1) }) : name;

const requestRows = (request: SemanticRequest): [string, string][] => {
	const rows: [string, string][] = [];
	const listing = request.metrics.length === 0;
	if (request.table != null) rows.push([t('chat.query.table'), request.table]);
	if (!listing) rows.push([t('chat.query.metrics'), request.metrics.join(', ')]);
	if (request.group_by.length > 0) {
		const how = request.apply_group_by
			? t('chat.query.eachDistinctValue')
			: t('chat.query.everyRow');
		rows.push(
			listing
				? [
						t('chat.query.kind.listing'),
						t('chat.query.listingValue', { columns: request.group_by.join(', '), how }),
					]
				: [t('chat.query.groupedBy'), request.group_by.join(', ')],
		);
	}
	const filters = [
		...request.filters.map((f) => `${f.group_by} ${f.op} ${valueText(f.value)}`),
		...request.where,
	];
	if (filters.length > 0) rows.push([t('chat.query.filters'), filters.join('; ')]);
	if (request.having.length > 0) {
		rows.push([
			t('chat.query.having'),
			request.having.map((h) => `${h.metric} ${h.op} ${valueText(h.value)}`).join('; '),
		]);
	}
	if (request.time_range) {
		const { field, start, end } = request.time_range;
		rows.push([
			t('chat.query.timeRange'),
			t('chat.query.timeRangeValue', {
				field,
				start: start ?? t('chat.query.anyStart'),
				end: end ?? t('chat.query.anyEnd'),
			}),
		]);
	}
	if (request.order_by.length > 0) {
		rows.push([t('chat.query.order'), request.order_by.map(orderText).join(', ')]);
	}
	if (request.limit != null) rows.push([t('chat.query.limit'), String(request.limit)]);
	return rows;
};

/** The most rows an answer keeps: `MAX_ROWS` of `auto_ontology/retrieval/semantic_chat/chat.py`. */
const KEPT_ROWS = 1000;

const runRows = (query: SemanticQuery): [string, string][] => {
	const rows: [string, string][] = [];
	if (query.refers_to) rows.push([t('chat.query.from'), `“${query.refers_to.question}”`]);
	// A graph answer reads the ontology, not the semantic project.
	if (query.graph) return rows;
	const where = [
		query.project,
		query.build != null ? t('chat.query.build', { build: String(query.build) }) : null,
	]
		.filter(Boolean)
		.join(', ');
	rows.push([t('chat.query.semanticProject'), where]);
	if (query.rows != null) {
		// The count as the gateway reported it, a plain integer.
		const count = String(query.rows);
		rows.push([
			t('chat.query.rows'),
			!query.cut
				? count
				: query.rows > KEPT_ROWS
					? t('chat.query.rowsCut')
					: t('chat.query.rowsPart', { rows: count }),
		]);
	}
	const notes = [
		query.truncated ? t('chat.query.note.truncated') : null,
		query.cache ? t('chat.query.note.cache', { cache: query.cache }) : null,
		query.stale ? t('chat.query.note.stale') : null,
	].filter(Boolean);
	if (notes.length > 0) rows.push([t('chat.query.run'), notes.join(', ')]);
	if (query.missing) rows.push([t('chat.query.toBeAdded'), query.missing]);
	if (query.with_documents) {
		rows.push([t('chat.query.documents'), t('chat.query.withDocuments')]);
	}
	if (query.documents_left_out) {
		rows.push([t('chat.query.documentsLeftOut'), query.documents_left_out]);
	}
	if (query.document_items?.length) {
		rows.push([
			t('chat.query.plannedWith'),
			query.document_items.map((item) => item.name ?? item.id).join('; '),
		]);
	}
	return rows;
};

type SemanticQuerySectionProps = {
	query: SemanticQuery;
	/** The SQL the semantic layer compiled; the query's own when not given. */
	sql?: string;
	className?: string;
};

/**
 * What an answer asked of the semantic layer: the request, the MetricFlow SQL
 * statement sent for it, and the SQL the semantic layer compiled that to.
 */
export const SemanticQuerySection = ({ query, sql, className }: SemanticQuerySectionProps) => {
	const compiled = sql || query.sql || undefined;
	const rows = [
		...(query.request ? requestRows(query.request) : []),
		...(query.graph ? graphRows(query.graph) : []),
		...runRows(query),
	];
	const kind = query.kind
		? query.kind in KINDS
			? t(KINDS[query.kind])
			: query.kind
		: t('chat.query.kind.savedQuery');
	const refused = query.kind != null && REFUSALS.has(query.kind);
	return (
		<AnswerCard
			label={t('chat.query.label')}
			title={t('chat.query.title', { kind })}
			icon={refused ? IconName.Warning : IconName.Connection}
			tone={refused ? 'notice' : 'default'}
			className={className}
		>
			{query.explanation && <p className="text-foreground">{query.explanation}</p>}
			<dl className="grid grid-cols-[max-content_1fr] gap-x-3 gap-y-0.5">
				{/* A term can repeat: "Also fits" under each name of a path, "From" for
				    a list's offset and for the turn a redraw is from. */}
				{rows.map(([term, text], index) => (
					<div key={`${index}-${term}`} className="contents">
						<dt className="text-muted-foreground">{term}</dt>
						<dd className="wrap-anywhere text-foreground">{text}</dd>
					</div>
				))}
			</dl>
			{query.statement && (
				<SqlBlock sql={query.statement} label={t('chat.query.metricflowSql')} />
			)}
			{compiled && <SqlBlock sql={compiled} label={t('chat.query.compiledSql')} />}
		</AnswerCard>
	);
};
