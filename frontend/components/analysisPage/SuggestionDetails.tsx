// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { CertificationBadge } from '@/common/CertificationBadge';
import { Icon, IconName } from '@/common/icons';
import { SqlBlock } from '@/common/SqlBlock';
import { AnalysisState, SuggestionPublication } from '@/enums/analysis';
import { CertificationStatus } from '@/enums/certification';
import { t, tx } from '@/lib/i18n';
import type { StructuredQuery } from '@/types/analysis';

/**
 * What a member is told after a certify or a reject, by whether the job
 * started; each read is in the app's language.
 */
export const PUBLICATION_MESSAGE: Record<SuggestionPublication, string> = {
	get [SuggestionPublication.Started]() {
		return t('analysis.publication.started');
	},
	get [SuggestionPublication.JobActive]() {
		return t('analysis.publication.jobActive');
	},
	get [SuggestionPublication.NotStarted]() {
		return t('analysis.publication.notStarted');
	},
};

export const SuggestionBadge = ({ state }: { state: AnalysisState }) =>
	state === AnalysisState.Certified ? (
		<CertificationBadge status={CertificationStatus.Certified} />
	) : (
		<span
			title={t('analysis.badge.suggestedHelp')}
			className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border border-warning/40 bg-warning/15 px-2.5 py-1 text-xs font-medium text-warning-foreground"
		>
			<Icon name={IconName.Lightning} className="h-3.5 w-3.5" />
			{t('analysis.badge.suggested')}
		</span>
	);

const describeOrder = (name: string) =>
	name.startsWith('-') ? t('analysis.query.descending', { name: name.slice(1) }) : name;

const Row = ({ label, value }: { label: string; value: string }) => (
	<div className="flex gap-2">
		<dt className="w-24 shrink-0 text-muted-foreground">{label}</dt>
		<dd className="min-w-0 break-words font-mono text-foreground">{value}</dd>
	</div>
);

/** The semantic-layer query a suggestion is answered by, and where it came from. */
export const SuggestionQuery = ({
	query,
	className = '',
}: {
	query: StructuredQuery;
	className?: string;
}) => (
	<div className={`rounded-lg border border-border bg-muted/50 px-3 py-2 text-xs ${className}`}>
		<div className="mb-1.5 font-medium text-muted-foreground">
			{tx('analysis.query.title', {
				name: <span className="font-mono">{query.name}</span>,
				database: query.database,
			})}
		</div>
		<dl className="flex flex-col gap-1">
			{query.table != null && <Row label={t('analysis.query.table')} value={query.table} />}
			<Row label={t('analysis.query.metrics')} value={query.metrics.join(', ')} />
			{query.group_by.length > 0 && (
				<Row label={t('analysis.query.groupedBy')} value={query.group_by.join(', ')} />
			)}
			{query.where.length > 0 && (
				<Row label={t('analysis.query.where')} value={query.where.join(' AND ')} />
			)}
			{query.order_by.length > 0 && (
				<Row
					label={t('analysis.query.orderedBy')}
					value={query.order_by.map(describeOrder).join(', ')}
				/>
			)}
			{query.limit != null && (
				<Row label={t('analysis.query.limit')} value={String(query.limit)} />
			)}
		</dl>
		{query.sql && (
			<SqlBlock sql={query.sql} label={t('analysis.query.sql')} className="mt-1.5" />
		)}
		<p className="mt-1.5 text-muted-foreground">
			{query.source === 'query_history'
				? t('analysis.query.fromHistory')
				: query.model != null
					? t('analysis.query.suggestedByModel', { model: query.model })
					: t('analysis.query.suggestedByTheModel')}
		</p>
	</div>
);
