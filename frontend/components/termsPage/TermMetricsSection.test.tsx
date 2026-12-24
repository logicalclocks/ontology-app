// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { termsApi } from '@/api/terms';
import type { TermMetrics } from '@/types/terms';
import { TermMetricsSection } from './TermMetricsSection';

const METRICS: TermMetrics = {
	metrics: [
		{
			id: 'm-1',
			name: 'sales_orders.order_total',
			label: 'Order total',
			description: 'Sum of order amounts.',
			type: 'aggregate',
			origin: 'generated',
		},
		{
			id: 'm-2',
			name: 'sales_orders.refund_rate',
			label: null,
			description: null,
			type: 'derived',
			origin: 'drafted',
		},
	],
	dimensions: [
		{
			column_id: 'c-1',
			column_name: 'status',
			table_id: 't-1',
			table_name: 'sales_orders',
			dimension: 'sales_orders.status',
		},
	],
};

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('TermMetricsSection', () => {
	it("lists the term's metrics and dimensions, read-only", async () => {
		const getMetrics = vi.spyOn(termsApi, 'getMetrics').mockResolvedValue({ data: METRICS });
		render(<TermMetricsSection termId="term-1" />);

		const metrics = await screen.findByRole('list', { name: 'Metrics' });
		expect(getMetrics).toHaveBeenCalledWith('term-1');
		const [labelled, unlabelled] = within(metrics).getAllByRole('listitem');
		expect(labelled.textContent).toContain('Order total');
		expect(within(labelled).getByText('sales_orders.order_total').className).toContain(
			'font-mono',
		);
		expect(labelled.textContent).toContain('aggregate');
		expect(labelled.textContent).toContain('generated');
		expect(labelled.textContent).toContain('Sum of order amounts.');
		// Without a label the name is the title, shown once.
		expect(within(unlabelled).getAllByText('sales_orders.refund_rate')).toHaveLength(1);
		expect(unlabelled.textContent).toContain('derived');
		expect(unlabelled.textContent).toContain('drafted');

		const dimensions = screen.getByRole('list', { name: 'Fields' });
		expect(dimensions.textContent).toContain('sales_orders.status');
		expect(dimensions.textContent).toContain('column status of table sales_orders');
		expect(screen.getByText('Metrics (2)')).toBeTruthy();
		expect(screen.getByText('Fields (1)')).toBeTruthy();
		expect(screen.queryByRole('button')).toBeNull();
	});

	it('says when nothing reads the term, and shows a refusal', async () => {
		vi.spyOn(termsApi, 'getMetrics').mockResolvedValue({
			data: { metrics: [], dimensions: [] },
		});
		render(<TermMetricsSection termId="term-1" />);

		expect(await screen.findByText("No metric reads this Term's tables.")).toBeTruthy();
		expect(
			screen.getByText("No column of this Term's tables is a field of the semantic layer."),
		).toBeTruthy();

		cleanup();
		vi.spyOn(termsApi, 'getMetrics').mockResolvedValue({
			error: true,
			message: 'The semantic layer could not be read',
		} as Awaited<ReturnType<typeof termsApi.getMetrics>>);
		render(<TermMetricsSection termId="term-2" />);

		expect((await screen.findByRole('alert')).textContent).toBe(
			'The semantic layer could not be read',
		);
	});
});
