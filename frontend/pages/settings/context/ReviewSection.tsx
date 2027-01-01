// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useQuery } from '@tanstack/react-query';

import { contextApi } from '@/api/context';
import { Table } from '@/common/Table';
import { formatNumber, t } from '@/lib/i18n';
import type { ReviewItem } from '@/types/context';

const NOT_FOUND = 404;

/** What the chat agent's answers that members marked wrong drew on. */
export const ReviewSection = () => {
	const { data, error } = useQuery({
		queryKey: ['context', 'review'],
		queryFn: async () => {
			const res = await contextApi.review();
			if (res.error && res.status === NOT_FOUND) return null;
			if (res.error) throw new Error(res.message ?? t('settings.context.reviewFailed'));
			return res.data;
		},
		staleTime: 60_000,
	});

	const body = () => {
		if (error != null) return <p className="text-xs text-destructive">{error.message}</p>;
		if (data === undefined) return null;
		if (data === null)
			return (
				<p className="text-xs text-muted-foreground">
					{t('settings.context.reviewNoAgent')}
				</p>
			);
		if (data.verdicts === 0)
			return (
				<p className="text-xs text-muted-foreground">{t('settings.context.reviewNone')}</p>
			);
		return (
			<>
				<Table<ReviewItem>
					columns={[
						{
							key: 'name',
							header: t('settings.context.reviewItem'),
							cell: (item) => <span className="font-mono text-xs">{item.name}</span>,
						},
						{
							key: 'negative',
							header: t('settings.context.reviewNegative'),
							cell: (item) => formatNumber(item.negative),
						},
						{
							key: 'questions',
							header: t('settings.context.reviewQuestions'),
							cell: (item) => item.questions.join(' · '),
						},
					]}
					rows={data.items}
					rowKey={(item) => `${item.kind}:${item.name}`}
					layout="auto"
					emptyMessage={t('settings.context.reviewNoItems')}
				/>
				{data.unread > 0 && (
					<p className="mt-2 text-xs text-muted-foreground">
						{t('settings.context.reviewUnread', { count: formatNumber(data.unread) })}
					</p>
				)}
				{data.general.length > 0 && (
					<>
						<h4 className="mt-4 mb-1 text-xs font-semibold text-foreground">
							{t('settings.context.reviewGeneral')}
						</h4>
						<ul className="space-y-1 text-xs text-foreground">
							{data.general.map((answer, index) => (
								<li key={`${answer.at ?? ''}:${index}`}>
									{answer.question}
									{answer.note != null && answer.note !== '' && (
										<span className="text-muted-foreground">
											{' '}
											{answer.note}
										</span>
									)}
								</li>
							))}
						</ul>
					</>
				)}
			</>
		);
	};

	return (
		<section
			className="mt-8 border-t border-border pt-4"
			aria-label={t('settings.context.review')}
		>
			<h3 className="text-sm font-semibold text-foreground">
				{t('settings.context.review')}
			</h3>
			<p className="mb-3 text-xs text-muted-foreground">{t('settings.context.reviewHelp')}</p>
			{body()}
		</section>
	);
};
