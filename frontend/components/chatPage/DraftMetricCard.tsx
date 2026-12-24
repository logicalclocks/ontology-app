// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useState } from 'react';
import { metricDrafts } from '@/api/metricDrafts';
import { badgeClass } from '@/common/Badge';
import { Button } from '@/common/Button';
import { CodeBlock } from '@/common/CodeBlock';
import { BadgeVariant } from '@/enums/badge';
import { Size } from '@/enums/button';
import { t, type TextKey } from '@/lib/i18n';
import { parseSqlResponse } from '@/lib/parseSqlResponse';
import type { MetricDraft, MetricDraftState, SemanticAnswer } from '@/types/semanticQuery';
import { ColumnLabels } from '@/lib/columnLabels';
import { DynamicTable } from './DynamicTable';
import { FormattedContent } from './FormattedContent';
import { SemanticQuerySection } from './SemanticQuerySection';

const STATE_BADGE: Record<MetricDraftState, BadgeVariant> = {
	pending_confirmation: BadgeVariant.Notice,
	confirming: BadgeVariant.Info,
	completed: BadgeVariant.Success,
	pending_promotion: BadgeVariant.Notice,
	failed: BadgeVariant.Fail,
};

const STATES: Record<MetricDraftState, TextKey> = {
	pending_confirmation: 'chat.draft.state.pendingConfirmation',
	confirming: 'chat.draft.state.confirming',
	completed: 'chat.draft.state.completed',
	pending_promotion: 'chat.draft.state.pendingPromotion',
	failed: 'chat.draft.state.failed',
};

type DraftMetricCardProps = {
	draft: MetricDraft;
	className?: string;
};

/**
 * A metric chat drafted for a question no metric answered: its definition in
 * words and as YAML, a confirm action while it waits for its asker, then
 * where it stands and, once served, the question's answer.
 */
export const DraftMetricCard = ({ draft: offered, className }: DraftMetricCardProps) => {
	const [draft, setDraft] = useState(offered);
	const [answer, setAnswer] = useState<SemanticAnswer | null>(null);
	const [confirming, setConfirming] = useState(false);
	const [problem, setProblem] = useState<string | null>(null);

	// A turn read back from history shows the draft as it was offered; ask
	// where its confirmation stands now.
	useEffect(() => {
		if (offered.state !== 'pending_confirmation' && offered.state !== 'confirming') return;
		let current = true;
		void metricDrafts.get(offered.id).then((response) => {
			if (current && !response.error && response.data) setDraft(response.data.draft);
		});
		return () => {
			current = false;
		};
	}, [offered.id, offered.state]);

	const confirm = async () => {
		setConfirming(true);
		setProblem(null);
		const response = await metricDrafts.confirm(draft.id, draft.hash);
		setConfirming(false);
		if (response.error || !response.data) {
			setProblem(response.message ?? t('chat.draft.confirmFailed'));
			return;
		}
		setDraft(response.data.draft);
		setAnswer(response.data.answer);
	};

	const table = useMemo(
		() => parseSqlResponse(answer?.sql_response_from_db?.[0] ?? null),
		[answer],
	);
	const failed = draft.state === 'failed';

	const waiting = draft.state === 'pending_confirmation';
	// Waiting on its asker it is drawn as the factory chat draws a question
	// waiting on the user: ringed in green, with what to do in its first line.
	return (
		<section
			aria-label={t('chat.draft.label')}
			className={`flex flex-col gap-3 rounded-lg bg-card p-3 text-sm ${
				waiting ? 'border-2 border-primary ring-4 ring-primary/10' : 'border border-border'
			} ${className ?? ''}`}
		>
			{waiting && (
				<p className="rounded-md bg-primary/10 px-3 py-2 font-medium text-primary-strong">
					{t('chat.draft.waiting')}
				</p>
			)}
			<div className="flex flex-wrap items-center justify-between gap-2">
				<span className="font-medium text-foreground">
					<span className="font-normal text-muted-foreground">
						{t('chat.draft.label')}:{' '}
					</span>
					{draft.label}
				</span>
				<span
					role="status"
					className={badgeClass(STATE_BADGE[draft.state] ?? BadgeVariant.Secondary)}
				>
					{draft.state in STATES ? t(STATES[draft.state]) : draft.state}
				</span>
			</div>
			<p className="text-foreground">{draft.words}</p>
			<CodeBlock
				code={draft.definition}
				// eslint-disable-next-line i18n/no-literal-ui-text -- the file's path in the semantic project
				title={`models/drafted/${draft.name}.yml`}
			/>
			{draft.message && (
				<p
					className={`text-xs wrap-anywhere ${failed ? 'text-destructive-foreground' : 'text-muted-foreground'}`}
				>
					{draft.message}
				</p>
			)}
			{problem && (
				<p role="alert" className="text-xs text-destructive-foreground">
					{problem}
				</p>
			)}
			{waiting && (
				<div>
					<Button size={Size.SMALL} loading={confirming} onClick={confirm}>
						{t('chat.draft.confirm')}
					</Button>
				</div>
			)}
			{answer?.error && (
				<p role="alert" className="text-xs text-destructive-foreground">
					{answer.error}
				</p>
			)}
			{answer?.response && (
				<FormattedContent content={answer.response} className="leading-relaxed" />
			)}
			{table && (
				<ColumnLabels value={answer?.semantic_query?.labels ?? {}}>
					<DynamicTable table={table} />
				</ColumnLabels>
			)}
			{answer?.semantic_query && (
				<SemanticQuerySection
					query={answer.semantic_query}
					sql={answer.sql_code ?? undefined}
				/>
			)}
		</section>
	);
};
