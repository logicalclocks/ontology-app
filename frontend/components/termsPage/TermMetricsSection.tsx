// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState, type ReactNode } from 'react';

import { termsApi } from '@/api/terms';
import { SkeletonRows } from '@/common/Skeleton';
import { t, tx } from '@/lib/i18n';
import type { TermDimension, TermMetric, TermMetrics } from '@/types/terms';

const Heading = ({ children }: { children: ReactNode }) => (
	<h3 className="mb-2 text-sm font-semibold text-foreground">{children}</h3>
);

const Empty = ({ children }: { children: ReactNode }) => (
	<p className="text-sm text-muted-foreground">{children}</p>
);

const Chip = ({ children }: { children: ReactNode }) => (
	<span className="rounded bg-muted px-1.5 py-0.5 text-xs text-muted-foreground">{children}</span>
);

const MetricRow = ({ metric }: { metric: TermMetric }) => (
	<li className="py-2 text-sm">
		<div className="flex flex-wrap items-center gap-2">
			<span className="font-medium text-foreground">{metric.label ?? metric.name}</span>
			{metric.label != null && (
				<span className="font-mono text-xs text-muted-foreground">{metric.name}</span>
			)}
			{metric.type != null && <Chip>{metric.type}</Chip>}
			{metric.origin != null && <Chip>{metric.origin}</Chip>}
		</div>
		{metric.description != null && metric.description.trim() !== '' && (
			<p className="mt-0.5 text-xs text-muted-foreground">{metric.description}</p>
		)}
	</li>
);

const DimensionRow = ({ dimension }: { dimension: TermDimension }) => (
	<li className="flex flex-wrap items-baseline gap-2 py-2 text-sm">
		<span className="font-mono text-foreground">{dimension.dimension}</span>
		<span className="text-xs text-muted-foreground">
			{tx('terms.metrics.dimensionColumn', {
				column: <span className="font-mono">{dimension.column_name}</span>,
				table: <span className="font-mono">{dimension.table_name}</span>,
			})}
		</span>
	</li>
);

type TermMetricsSectionProps = {
	termId: string;
};

/**
 * The metrics of the semantic project that read a Term's tables, and its
 * fields over those tables' columns. Read-only: both are defined in the
 * Hopsworks semantic layer.
 */
export const TermMetricsSection = ({ termId }: TermMetricsSectionProps) => {
	const [loaded, setLoaded] = useState<{ termId: string; data: TermMetrics } | null>(null);
	const [error, setError] = useState<string | null>(null);

	useEffect(() => {
		let cancelled = false;
		void termsApi.getMetrics(termId).then((res) => {
			if (cancelled) return;
			setError(res.error ? (res.message ?? t('terms.metrics.loadFailed')) : null);
			setLoaded({
				termId,
				data: res.error ? { metrics: [], dimensions: [] } : res.data,
			});
		});
		return () => {
			cancelled = true;
		};
	}, [termId]);

	const data = loaded?.termId === termId ? loaded.data : null;

	return (
		<section
			aria-label={t('terms.metrics.sectionLabel')}
			className="mx-6 mb-8 space-y-6 rounded-lg border border-border p-5"
		>
			<header>
				<h2 className="text-base font-semibold text-foreground">
					{t('terms.metrics.title')}
				</h2>
				<p className="text-sm text-muted-foreground">{t('terms.metrics.help')}</p>
			</header>

			{error && (
				<p
					role="alert"
					className="rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-sm text-destructive-foreground"
				>
					{error}
				</p>
			)}

			{data == null ? (
				<SkeletonRows rows={3} />
			) : (
				<>
					<div>
						<Heading>
							{t('terms.metrics.metricsTitle', { count: data.metrics.length })}
						</Heading>
						{data.metrics.length === 0 ? (
							<Empty>{t('terms.metrics.metricsEmpty')}</Empty>
						) : (
							<ul
								aria-label={t('terms.card.metrics')}
								className="divide-y divide-border"
							>
								{data.metrics.map((metric) => (
									<MetricRow key={metric.id} metric={metric} />
								))}
							</ul>
						)}
					</div>

					<div>
						<Heading>
							{t('terms.metrics.dimensionsTitle', { count: data.dimensions.length })}
						</Heading>
						{data.dimensions.length === 0 ? (
							<Empty>{t('terms.metrics.dimensionsEmpty')}</Empty>
						) : (
							<ul
								aria-label={t('terms.metrics.dimensions')}
								className="divide-y divide-border"
							>
								{data.dimensions.map((dimension) => (
									<DimensionRow
										key={`${dimension.column_id}|${dimension.dimension}`}
										dimension={dimension}
									/>
								))}
							</ul>
						)}
					</div>
				</>
			)}
		</section>
	);
};
