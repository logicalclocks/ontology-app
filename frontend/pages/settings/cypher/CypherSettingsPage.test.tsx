// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { graphApi } from '@/api/graph';
import { GraphStore } from '@/enums/graph';
import { ADMIN, renderWithMe } from '@/test/renderWithMe';
import type { CypherAnswer, CypherStores } from '@/types/graph';
import { CypherSettingsPage, EXAMPLES } from './CypherSettingsPage';

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

const OWNED: CypherStores = {
	owner: true,
	stores: [
		{ store: GraphStore.Graph, generation: 42, checkpoint_id: 'c42' },
		{ store: GraphStore.Copy, generation: 41, checkpoint_id: 'c41' },
	],
};
const MEMBER: CypherStores = {
	owner: false,
	stores: [{ store: GraphStore.Copy, generation: 41, checkpoint_id: 'c41' }],
};

const answer = (overrides: Partial<CypherAnswer> = {}): CypherAnswer => ({
	store: GraphStore.Graph,
	generation: 42,
	checkpoint_id: 'c42',
	columns: ['t.name', 't'],
	rows: [
		['Backorder', { labels: ['Term'], properties: { name: 'Backorder' } }],
		['Pick wave', null],
	],
	truncated: false,
	ms: 12,
	...overrides,
});

const run = () => fireEvent.click(screen.getByRole('button', { name: 'Run' }));

describe('the Cypher tab', () => {
	it('lets the owner pick the store and shows the rows as a table', async () => {
		vi.spyOn(graphApi, 'stores').mockResolvedValue(OWNED);
		const query = vi.spyOn(graphApi, 'query').mockResolvedValue(answer());
		renderWithMe(<CypherSettingsPage />, ADMIN);

		const store = await screen.findByRole('combobox', { name: 'Store' });
		expect(store.textContent).toContain('Graph store, generation 42 (served)');
		expect(store.textContent).toContain('Project’s copy, generation 41');
		run();

		await waitFor(() =>
			expect(query).toHaveBeenCalledWith({
				query: EXAMPLES[0].statement,
				store: GraphStore.Graph,
				limit: 200,
			}),
		);
		const table = await screen.findByRole('table');
		expect(within(table).getByText('t.name')).toBeTruthy();
		expect(within(table).getByText('Backorder')).toBeTruthy();
		expect(
			within(table).getByText('{"labels":["Term"],"properties":{"name":"Backorder"}}'),
		).toBeTruthy();
		expect(within(table).getByText('null')).toBeTruthy();
		expect(screen.getByText(/2 rows in 12 ms/)).toBeTruthy();

		fireEvent.change(store, { target: { value: GraphStore.Copy } });
		run();
		await waitFor(() => expect(query.mock.calls.at(-1)?.[0].store).toBe(GraphStore.Copy));
	});

	it('tells a Data owner who is not the system owner they read the project copy', async () => {
		vi.spyOn(graphApi, 'stores').mockResolvedValue(MEMBER);
		const query = vi
			.spyOn(graphApi, 'query')
			.mockResolvedValue(answer({ store: GraphStore.Copy, truncated: true }));
		renderWithMe(<CypherSettingsPage />, { ...ADMIN, username: 'anna' });

		expect(await screen.findByText('Project’s copy, generation 41')).toBeTruthy();
		expect(screen.queryByRole('combobox', { name: 'Store' })).toBeNull();
		run();

		await waitFor(() => expect(query.mock.calls[0][0].store).toBe(GraphStore.Copy));
		expect(await screen.findByText(/First 2 rows/)).toBeTruthy();
	});

	it('shows relate’s message as it is', async () => {
		vi.spyOn(graphApi, 'stores').mockResolvedValue(OWNED);
		const refusal =
			'semantic error: WriteOnReadOnlyAccessDatabase: No write operations are allowed on this database.';
		vi.spyOn(graphApi, 'query').mockResolvedValue({
			...answer(),
			error: true,
			message: refusal,
			status: 400,
		});
		renderWithMe(<CypherSettingsPage />, ADMIN);

		fireEvent.change(await screen.findByRole('textbox', { name: 'Cypher statement' }), {
			target: { value: "CREATE (:Rule {id: 'r'})" },
		});
		run();

		expect((await screen.findByRole('alert')).textContent).toBe(refusal);
		expect(screen.queryByRole('table')).toBeNull();
	});

	it('runs on Ctrl+Enter and fills an example', async () => {
		vi.spyOn(graphApi, 'stores').mockResolvedValue(OWNED);
		const query = vi.spyOn(graphApi, 'query').mockResolvedValue(answer());
		renderWithMe(<CypherSettingsPage />, ADMIN);

		const editor = await screen.findByRole('textbox', { name: 'Cypher statement' });
		fireEvent.click(screen.getByRole('button', { name: EXAMPLES[2].label }));
		expect((editor as HTMLTextAreaElement).value).toBe(EXAMPLES[2].statement);
		fireEvent.keyDown(editor, { key: 'Enter', ctrlKey: true });

		await waitFor(() => expect(query.mock.calls[0][0].query).toBe(EXAMPLES[2].statement));
	});
});
