// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { ColumnLabels } from '@/lib/columnLabels';
import { ChartBlock } from './ChartBlock';

const ORDERS_BY_STATUS = JSON.stringify({
	type: 'bar',
	title: 'Orders by status',
	x: { key: 'order_status' },
	y: { label: 'Orders', format: 'number' },
	series: [{ key: 'order_count', color: 'green' }],
	data: [
		{ order_status: 'Delivered', order_count: 31 },
		{ order_status: 'Shipped', order_count: 7 },
		{ order_status: 'Cancelled', order_count: 4 },
	],
});

afterEach(cleanup);

describe('ChartBlock', () => {
	it("offers the chart's rows as a table of its own, as the chat shows it", () => {
		render(<ChartBlock raw={ORDERS_BY_STATUS} />);

		fireEvent.click(screen.getByRole('button', { name: 'Show data' }));

		expect(screen.getByRole('table')).toBeTruthy();
		expect(screen.getByRole('button', { name: 'Hide data' })).toBeTruthy();
		expect(screen.getByRole('button', { name: 'CSV' })).toBeTruthy();
	});

	it('leaves the table out without dataToggle, and keeps the CSV export', () => {
		render(<ChartBlock raw={ORDERS_BY_STATUS} dataToggle={false} />);

		expect(screen.getByRole('img', { name: 'bar chart: Orders by status' })).toBeTruthy();
		expect(screen.queryByRole('button', { name: 'Show data' })).toBeNull();
		expect(screen.queryByRole('table')).toBeNull();
		expect(screen.getByRole('button', { name: 'CSV' })).toBeTruthy();
	});

	it('names each column as the semantic layer labels it', () => {
		render(
			<ColumnLabels value={{ order_status: 'Order status', order_count: 'Orders placed' }}>
				<ChartBlock raw={ORDERS_BY_STATUS} />
			</ColumnLabels>,
		);

		fireEvent.click(screen.getByRole('button', { name: 'Show data' }));

		const headings = screen.getAllByRole('columnheader').map((h) => h.textContent);
		expect(headings).toEqual(['Order status', 'Orders placed']);
	});
});
