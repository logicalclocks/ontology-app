// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { createContext, useContext } from 'react';

import type { ChartKpi, ChartSpec } from '@/components/ResultChart/types';

/**
 * What the semantic layer calls the columns of the result shown, by column:
 * the headings of its table and the names on its chart. A column it does not
 * label is shown by its name.
 */
export const ColumnLabels = createContext<Readonly<Record<string, string>>>({});

export const useColumnLabels = (): Readonly<Record<string, string>> => useContext(ColumnLabels);

/** What `labels` call the column `name`; `name` when they do not label it. */
export const labelOf = (labels: Readonly<Record<string, string>>, name: string): string =>
	Object.hasOwn(labels, name) ? labels[name] : name;

const labelled = (labels: Readonly<Record<string, string>>, name?: string) =>
	name != null ? labelOf(labels, name) : name;

/** `kpis` with each figure named after a column called as `labels` call it. */
export const labelKpis = (kpis: ChartKpi[], labels: Readonly<Record<string, string>>) =>
	kpis.map((kpi) => ({ ...kpi, label: labelOf(labels, kpi.label) }));

/** `spec` with its axes, series and figures named as `labels` call their columns. */
export const labelChart = <T extends ChartSpec>(
	spec: T,
	labels: Readonly<Record<string, string>>,
): T => ({
	...spec,
	x: { ...spec.x, label: labelled(labels, spec.x.label ?? spec.x.key) },
	y: spec.y && { ...spec.y, label: labelled(labels, spec.y.label) },
	series: spec.series.map((series) => ({
		...series,
		label: labelled(labels, series.label ?? series.key),
	})),
	kpis: spec.kpis && labelKpis(spec.kpis, labels),
});
