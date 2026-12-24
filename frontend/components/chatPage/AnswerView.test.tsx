// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, screen, waitFor } from '@testing-library/react';
import { Route, Routes } from 'react-router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { conversationsApi, type ConversationDetail } from '@/api/conversations';
import { dashboardApi } from '@/api/dashboard';
import { EDITOR, renderWithMe } from '@/test/renderWithMe';
import type { SemanticQuery } from '@/types/semanticQuery';
import { AnswerView } from './AnswerView';

const AT = '2026-12-01T10:00:00Z';

const message = (
	id: string,
	role: 'user' | 'assistant',
	content: string,
	more: Partial<ConversationDetail['messages'][number]> = {},
): ConversationDetail['messages'][number] => ({
	id,
	conversation_id: 'c-1',
	role,
	content,
	sql_code: null,
	sql_response: null,
	created_at: AT,
	...more,
});

const QUERY = {
	kind: 'metric_query',
	project: 'bank',
	build: 4,
	request: {
		table: 'sales_orders',
		metrics: ['order_count'],
		group_by: ['status'],
		where: [],
		filters: [],
		having: [],
		order_by: [],
		limit: null,
		time_range: null,
		apply_group_by: true,
	},
	statement:
		'SELECT "status" AS "status", AGG("order_count") AS "order_count" FROM "sales_orders" GROUP BY 1',
	sql: 'SELECT status, count(*) FROM orders GROUP BY 1',
	rows: 2,
} as unknown as SemanticQuery;

const conversation = (query: SemanticQuery = QUERY): ConversationDetail => ({
	id: 'c-1',
	title: 'Orders',
	created_at: AT,
	updated_at: AT,
	messages: [
		message('q-1', 'user', 'How many orders by status?'),
		message('a-1', 'assistant', 'Most orders were delivered.', {
			semantic_query: query,
			sql_code: QUERY.sql,
		}),
		message('r-1', 'assistant', '', {
			sql_response: JSON.stringify([
				{ status: 'Delivered', order_count: 31 },
				{ status: 'Cancelled', order_count: 4 },
			]),
		}),
		message('q-2', 'user', 'And by month?'),
		message('a-2', 'assistant', 'A later answer.'),
	],
});

const page = () => (
	<Routes>
		<Route path="/answer/:conversationId/:messageId" element={<AnswerView />} />
	</Routes>
);

beforeEach(() => {
	vi.spyOn(conversationsApi, 'get').mockResolvedValue(conversation());
	vi.spyOn(dashboardApi, 'get').mockResolvedValue({ error: true } as never);
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('a kept answer under its reply in the agent chat', () => {
	it('shows its rows and its query, not its text or another turn', async () => {
		renderWithMe(page(), EDITOR, '/answer/c-1/a-1');

		expect(await screen.findByText('Delivered')).toBeTruthy();
		expect(screen.getByText('Cancelled')).toBeTruthy();
		expect(conversationsApi.get).toHaveBeenCalledWith('c-1');
		expect(screen.queryByText('Most orders were delivered.')).toBeNull();
		expect(screen.queryByText('How many orders by status?')).toBeNull();
		expect(screen.queryByText('A later answer.')).toBeNull();
		expect(screen.getByRole('button', { name: /Add to dashboard/ })).toBeTruthy();
	});

	it('heads each column as the semantic layer labels it', async () => {
		vi.spyOn(conversationsApi, 'get').mockResolvedValue(
			conversation({ ...QUERY, labels: { order_count: 'Sales Order count' } }),
		);
		renderWithMe(page(), EDITOR, '/answer/c-1/a-1');

		await screen.findByText('Delivered');
		const headings = screen.getAllByRole('columnheader').map((h) => h.textContent);
		expect(headings).toEqual(['status', 'Sales Order count']);
	});

	it('says the rows are a part when the row cap cut the result', async () => {
		vi.spyOn(conversationsApi, 'get').mockResolvedValue(
			conversation({ ...QUERY, cut: true, truncated: true }),
		);
		renderWithMe(page(), EDITOR, '/answer/c-1/a-1');

		expect(await screen.findByText('the first 2 rows, the query has more')).toBeTruthy();
		expect(screen.getByText('2, the query has more')).toBeTruthy();
	});

	it('says so when the answer is no longer kept', async () => {
		renderWithMe(page(), EDITOR, '/answer/c-1/gone');

		await waitFor(() =>
			expect(screen.getByText('This answer is no longer kept.')).toBeTruthy(),
		);
	});

	it('says so when the conversation cannot be read', async () => {
		vi.spyOn(conversationsApi, 'get').mockRejectedValue(new Error('API 404'));
		renderWithMe(page(), EDITOR, '/answer/c-9/a-1');

		await waitFor(() =>
			expect(screen.getByText('This answer is no longer kept.')).toBeTruthy(),
		);
	});
});
