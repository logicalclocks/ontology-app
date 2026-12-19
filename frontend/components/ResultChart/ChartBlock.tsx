// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { type FC, type ReactNode, useMemo } from 'react';

import { labelChart, labelKpis, useColumnLabels } from '@/lib/columnLabels';
import { parseCarouselSpec, parseChartSpec, parseKpiSpec } from './parse';
import { degenerateKpis, normalizeChart } from './normalize';
import { ResultChart } from './ResultChart';
import { ResultChartCarousel } from './ResultChartCarousel';
import { ChartKpiCard } from './ChartKpi';

/**
 * Render a ```chart / ```chart-carousel fenced block. A full spec draws the
 * interactive chart, unless it conveys no comparison (a single value or a
 * near-constant metric), which renders as a KPI card instead. A KPI-only block
 * renders as a card. Anything malformed falls back to the raw block.
 * Without `dataToggle` a chart offers no "Show data" table of its own, only
 * the CSV export. Its columns are named as the {@link ColumnLabels} around it
 * call them.
 */
export const ChartBlock: FC<{ raw: string; fallback?: ReactNode; dataToggle?: boolean }> = ({
	raw,
	fallback = null,
	dataToggle = true,
}) => {
	const labels = useColumnLabels();
	return useMemo<ReactNode>(() => {
		const carousel = parseCarouselSpec(raw);
		if (carousel) {
			const charts = carousel.charts.map((chart) => labelChart(chart, labels));
			return <ResultChartCarousel spec={{ ...carousel, charts }} dataToggle={dataToggle} />;
		}

		const parsed = parseChartSpec(raw);
		if (parsed) {
			const spec = labelChart(parsed, labels);
			const kpis = degenerateKpis(spec);
			if (kpis)
				return <ChartKpiCard title={spec.title} subtitle={spec.subtitle} kpis={kpis} />;
			const { spec: normalized, truncation } = normalizeChart(spec);
			return (
				<ResultChart spec={normalized} truncation={truncation} dataToggle={dataToggle} />
			);
		}

		const kpiOnly = parseKpiSpec(raw);
		if (kpiOnly)
			return (
				<ChartKpiCard
					title={kpiOnly.title}
					subtitle={kpiOnly.subtitle}
					kpis={labelKpis(kpiOnly.kpis, labels)}
				/>
			);

		return fallback;
	}, [raw, fallback, dataToggle, labels]);
};
