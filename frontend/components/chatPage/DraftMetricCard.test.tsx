// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { toMessage } from '@/api/conversations';
import { metricDrafts } from '@/api/metricDrafts';
import type { MetricDraft, MetricDraftResult } from '@/types/semanticQuery';
import { DraftMetricCard } from './DraftMetricCard';
import { MessageBubble } from './MessageBubble';

const DEFINITION = `knowledge:
  datasets:
  - name: sales_products
    calculations:
    - name: stock_value
      label: Stock value
      expr: SUM(stock_on_hand * unit_price)
`;

const offered: MetricDraft = {
	id: 'd1',
	name: 'sales_products.stock_value',
	label: 'Stock value',
	hash: 'a'.repeat(64),
	words: 'Stock value (sales_products.stock_value): SUM(stock_on_hand * unit_price) over sales_products.',
	definition: DEFINITION,
	state: 'pending_confirmation',
	message: null,
	build_id: null,
};

const result = (draft: Partial<MetricDraft>, answer: MetricDraftResult['answer'] = null) => ({
	data: { draft: { ...offered, ...draft }, answer },
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

const card = () => screen.getByRole('region', { name: 'Drafted metric' });

describe('DraftMetricCard', () => {
	it('shows the definition in words and as YAML, and confirms it with its hash', async () => {
		vi.spyOn(metricDrafts, 'get').mockResolvedValue(result({}));
		const confirm = vi.spyOn(metricDrafts, 'confirm').mockResolvedValue(
			result(
				{ state: 'completed', build_id: 5141 },
				{
					response: 'stock_value: 1234.5.',
					sql_code:
						'SELECT SUM("stock_on_hand" * "unit_price") AS "stock_value" FROM "sales_products_1"',
					sql_columns: ['stock_value'],
					sql_response_from_db: ['[{"stock_value": 1234.5}]'],
					semantic_query: {
						kind: 'metric_query',
						project: 'sales_ontology_p3',
						build: 5141,
						request: {
							table: 'sales_products',
							metrics: ['stock_value'],
							group_by: [],
							where: [],
							filters: [],
							having: [],
							order_by: [],
							limit: null,
							time_range: null,
							apply_group_by: true,
						},
						statement:
							'SELECT AGG("stock_value") AS "stock_value" FROM "sales_products"',
					},
				},
			),
		);
		render(<DraftMetricCard draft={offered} />);

		expect(within(card()).getByText(offered.words)).toBeTruthy();
		expect(
			within(card()).getByText('models/drafted/sales_products.stock_value.yml'),
		).toBeTruthy();
		expect(within(card()).getByText(/expr: SUM\(stock_on_hand \* unit_price\)/)).toBeTruthy();
		expect(within(card()).getByRole('status').textContent).toBe(
			'Waiting for your confirmation',
		);

		fireEvent.click(
			within(card()).getByRole('button', { name: 'Confirm and add to the semantic layer' }),
		);

		expect(await within(card()).findByText('Added to the semantic layer')).toBeTruthy();
		expect(confirm).toHaveBeenCalledWith('d1', offered.hash);
		expect(within(card()).queryByRole('button', { name: /Confirm/ })).toBeNull();
		expect(card().textContent).toContain('stock_value: 1234.5');
		expect(within(card()).getByText('1234.5')).toBeTruthy();
		const query = within(card()).getByRole('region', { name: 'Semantic query' });
		expect(within(query).getByText('MetricFlow SQL')).toBeTruthy();
		expect(
			within(query).getByText(
				'SELECT AGG("stock_value") AS "stock_value" FROM "sales_products"',
			),
		).toBeTruthy();
	});

	it('shows a pending promotion and a failure with the layer’s message', async () => {
		vi.spyOn(metricDrafts, 'get').mockResolvedValue(result({}));
		vi.spyOn(metricDrafts, 'confirm').mockResolvedValue(
			result({
				state: 'pending_promotion',
				build_id: 5141,
				message: 'build 5141 holds the metric; a Data owner promotes it in Hopsworks',
			}),
		);
		render(<DraftMetricCard draft={offered} />);
		fireEvent.click(within(card()).getByRole('button', { name: /Confirm/ }));

		expect(
			await within(card()).findByText('Valid, waiting for a Data owner to promote its build'),
		).toBeTruthy();
		expect(within(card()).getByText(/a Data owner promotes it in Hopsworks/)).toBeTruthy();

		cleanup();
		render(
			<DraftMetricCard
				draft={{
					...offered,
					state: 'failed',
					message:
						'build 5141 is INVALID: ERROR EXPR calculation:sales_products.stock_value: broken',
				}}
			/>,
		);
		expect(within(card()).getByRole('status').textContent).toBe('Not added');
		expect(within(card()).getByText(/is INVALID: ERROR EXPR/)).toBeTruthy();
		expect(within(card()).queryByRole('button', { name: /Confirm/ })).toBeNull();
	});

	it('says why a confirmation was refused and keeps the action', async () => {
		vi.spyOn(metricDrafts, 'get').mockResolvedValue(result({}));
		vi.spyOn(metricDrafts, 'confirm').mockResolvedValue({
			data: undefined as unknown as MetricDraftResult,
			error: true,
			status: 409,
			message: 'another drafted metric is being added; try again shortly',
		});
		render(<DraftMetricCard draft={offered} />);
		fireEvent.click(within(card()).getByRole('button', { name: /Confirm/ }));

		expect((await within(card()).findByRole('alert')).textContent).toBe(
			'another drafted metric is being added; try again shortly',
		);
		expect(within(card()).getByRole('button', { name: /Confirm/ })).toBeTruthy();
	});

	it('reads where a draft from history stands now', async () => {
		const get = vi
			.spyOn(metricDrafts, 'get')
			.mockResolvedValue(result({ state: 'completed', build_id: 5141 }));
		const message = toMessage({
			id: 'm1',
			conversation_id: 'c1',
			role: 'assistant',
			content: 'No metric of the semantic project measures this. I drafted one.',
			sql_code: null,
			sql_response: null,
			created_at: '2026-12-01T10:00:00Z',
			semantic_query: {
				kind: 'draft',
				project: 'sales_ontology_p3',
				build: 5140,
				draft: offered,
			},
		});
		render(<MessageBubble message={message} />);

		expect(await within(card()).findByText('Added to the semantic layer')).toBeTruthy();
		expect(get).toHaveBeenCalledWith('d1');
	});
});
