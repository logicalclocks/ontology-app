// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { toMessage } from '@/api/conversations';
import type { SemanticQuery } from '@/types/semanticQuery';
import { MessageBubble } from './MessageBubble';
import { SemanticQuerySection } from './SemanticQuerySection';

const STATEMENT =
	'SELECT "city"."state_province"."name" AS "state_province_name", ' +
	'AGG("customer_count") AS "customer_count" FROM "sales_customers" GROUP BY 1';

const COMPILED =
	'SELECT "t2"."name" AS "state_province_name", COUNT(DISTINCT "t"."customer_id") ' +
	'AS "customer_count" FROM "ontmount__sales_mysql"."ontmount"."sales_customers" AS "t"';

const answered: SemanticQuery = {
	kind: 'metric_query',
	project: 'sales_ontology_p3',
	build: 5140,
	saved_query: null,
	request: {
		table: 'sales_customers',
		metrics: ['customer_count'],
		group_by: ['city.state_province.name'],
		where: ["category = 'Corporate' OR category = 'Novelty Shop'"],
		filters: [{ group_by: 'account_opened:year', op: '>=', value: 2024 }],
		having: [],
		order_by: ['-customer_count'],
		limit: 1,
		time_range: { field: 'account_opened', start: '2025-03-01', end: '2025-03-31' },
		apply_group_by: true,
	},
	statement: STATEMENT,
	sql: COMPILED,
	rows: 1,
	cut: false,
	truncated: false,
	cache: 'bypass',
	stale: false,
	missing: null,
	explanation: 'Customers per state, the most first.',
	draft: null,
};

afterEach(cleanup);

const row = (section: HTMLElement, term: string): string | null =>
	within(section).getByText(term).nextElementSibling?.textContent ?? null;

describe('SemanticQuerySection', () => {
	it('shows the table, metrics, group-bys, filters and time range, and both SQL texts', () => {
		render(<SemanticQuerySection query={answered} />);

		const section = screen.getByRole('region', { name: 'Semantic query' });
		expect(within(section).getByText(/Semantic query · Metric query/)).toBeTruthy();
		expect(row(section, 'Table')).toBe('sales_customers');
		expect(row(section, 'Metrics')).toBe('customer_count');
		expect(row(section, 'Grouped by')).toBe('city.state_province.name');
		expect(row(section, 'Filters')).toBe(
			"account_opened:year >= 2024; category = 'Corporate' OR category = 'Novelty Shop'",
		);
		expect(row(section, 'Time range')).toBe('account_opened, 2025-03-01 to 2025-03-31');
		expect(row(section, 'Order')).toBe('customer_count descending');
		expect(row(section, 'Limit')).toBe('1');
		expect(row(section, 'Semantic project')).toBe('sales_ontology_p3, build 5140');
		expect(row(section, 'Run')).toBe('cache bypass');
		// The statement the app sent, then what the semantic layer compiled it to.
		const statement = within(section).getByText('MetricFlow SQL');
		const compiled = within(section).getByText('Compiled SQL');
		expect(within(section).getByText(STATEMENT)).toBeTruthy();
		expect(within(section).getByText(COMPILED)).toBeTruthy();
		expect(
			statement.compareDocumentPosition(compiled) & Node.DOCUMENT_POSITION_FOLLOWING,
		).toBeTruthy();
	});

	it('shows no table or statement for an answer that carries neither', () => {
		render(
			<SemanticQuerySection
				query={{
					...answered,
					statement: null,
					request: { ...answered.request!, table: null },
				}}
			/>,
		);

		const section = screen.getByRole('region', { name: 'Semantic query' });
		expect(within(section).queryByText('Table')).toBeNull();
		expect(within(section).queryByText('MetricFlow SQL')).toBeNull();
		expect(within(section).getByText('Compiled SQL')).toBeTruthy();
	});

	it('says a listing of every row, and a cut result', () => {
		render(
			<SemanticQuerySection
				query={{
					...answered,
					kind: 'listing',
					request: {
						...answered.request!,
						table: 'sales_products',
						metrics: [],
						group_by: ['name'],
						apply_group_by: false,
						time_range: null,
					},
					rows: 1500,
					cut: true,
					truncated: true,
					cache: null,
				}}
			/>,
		);

		const section = screen.getByRole('region', { name: 'Semantic query' });
		expect(row(section, 'Table')).toBe('sales_products');
		expect(row(section, 'Listing')).toBe('name (every row)');
		expect(within(section).queryByText('Metrics')).toBeNull();
		expect(row(section, 'Rows')).toBe('more than 1000, the first 1000 kept');
		expect(row(section, 'Run')).toBe('cut at the gateway’s row cap');
	});

	it('says a result the row cap cut below what an answer keeps has more rows', () => {
		render(
			<SemanticQuerySection
				query={{ ...answered, rows: 500, cut: true, truncated: true, cache: null }}
			/>,
		);

		const section = screen.getByRole('region', { name: 'Semantic query' });
		expect(row(section, 'Rows')).toBe('500, the query has more');
		expect(row(section, 'Run')).toBe('cut at the gateway’s row cap');
	});

	it('says what a question with no dimension or join needs, with no SQL', () => {
		render(
			<SemanticQuerySection
				query={{
					project: 'sales_ontology_p3',
					build: 5140,
					kind: 'no_dimension',
					request: null,
					statement: null,
					sql: null,
					missing: "a field for the customer's name",
				}}
			/>,
		);

		const section = screen.getByRole('region', { name: 'Semantic query' });
		expect(within(section).getByText(/No dimension or join for this/)).toBeTruthy();
		expect(row(section, 'To be added')).toBe("a field for the customer's name");
		expect(within(section).queryByText('MetricFlow SQL')).toBeNull();
		expect(within(section).queryByText('Compiled SQL')).toBeNull();
	});

	it('says an earlier result was shown again, from which question, with no SQL', () => {
		render(
			<SemanticQuerySection
				query={{
					...answered,
					kind: 'redraw',
					statement: null,
					sql: null,
					rows: 8,
					explanation: null,
					refers_to: {
						turn: 1,
						message_id: 'm1',
						question: 'Which states have the most customers?',
					},
				}}
			/>,
		);

		const section = screen.getByRole('region', { name: 'Semantic query' });
		expect(
			within(section).getByText(/Shown again from an earlier result, no query run/),
		).toBeTruthy();
		expect(row(section, 'From')).toBe('“Which states have the most customers?”');
		expect(row(section, 'Metrics')).toBe('customer_count');
		expect(within(section).queryByText('MetricFlow SQL')).toBeNull();
		expect(within(section).queryByText('Compiled SQL')).toBeNull();
	});

	it('marks a question that refers to nothing earlier as a notice', () => {
		render(
			<SemanticQuerySection
				query={{
					...answered,
					kind: 'no_earlier_turn',
					request: null,
					statement: null,
					sql: null,
				}}
			/>,
		);

		const section = screen.getByRole('region', { name: 'Semantic query' });
		expect(
			within(section).getByText(/Nothing earlier in the conversation to refer to/),
		).toBeTruthy();
		expect(section.className).toContain('border-warning');
	});

	it('replaces the bare SQL block of an answer read back from history', () => {
		const message = toMessage({
			id: 'm1',
			conversation_id: 'c1',
			role: 'assistant',
			content: 'Georgia has the most customers, 7.',
			sql_code: COMPILED,
			sql_response: null,
			created_at: '2026-12-01T10:00:00Z',
			semantic_query: answered,
		});
		render(<MessageBubble message={message} />);

		expect(screen.getByRole('region', { name: 'Semantic query' })).toBeTruthy();
		expect(screen.getAllByText(COMPILED)).toHaveLength(1);
		expect(screen.getAllByText(STATEMENT)).toHaveLength(1);
		expect(screen.queryByText('SQL')).toBeNull();
	});
});
