// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { contextApi } from '@/api/context';
import { EDITOR, READER, renderWithMe } from '@/test/renderWithMe';
import { ContextDataView } from './ContextDataView';

const FILES: Record<string, string> = {
	'context/AGENTS.md': '# How to answer\n\n- Numbers: ask_data.',
	'views/index.md':
		'# Sales ontology\n\n- [tables.md](tables.md): 2 tables\n- [site](https://example.com)',
	'views/tables.md': '# Tables\n\n| Table | Rows |\n| --- | --- |\n| sales_orders | 14 |',
};

beforeEach(() => {
	vi.spyOn(contextApi, 'tree').mockResolvedValue({
		data: {
			generation: 12,
			files: Object.entries(FILES).map(([path, body]) => ({ path, size: body.length })),
		},
	});
	vi.spyOn(contextApi, 'treeFile').mockImplementation(async (path: string) => ({
		data: { path, generation: 12, body: FILES[path] },
	}));
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('the Context view', () => {
	it('lists the two trees and opens the views index first, rendered', async () => {
		renderWithMe(<ContextDataView />, READER, '/data?view=context');

		const tree = await screen.findByRole('list', { name: 'Context files' });
		expect(within(tree).getByRole('button', { name: '/context/' })).toBeTruthy();
		expect(within(tree).getByRole('button', { name: '/views/' })).toBeTruthy();
		expect(
			within(tree).getByRole('link', { name: 'index.md' }).getAttribute('aria-current'),
		).toBe('page');
		expect(await screen.findByRole('heading', { name: 'Sales ontology' })).toBeTruthy();
		expect(screen.getByText('/views/index.md')).toBeTruthy();
		expect(screen.getByText(/generation 12/)).toBeTruthy();
		// A reader may not edit the context files.
		expect(screen.queryByRole('link', { name: /Edit the context files/ })).toBeNull();
	});

	it('says that the views, and only they, are generated', async () => {
		renderWithMe(<ContextDataView />, EDITOR, '/data?view=context');

		const label = await screen.findByText('Generated from the ontology, read-only');
		const views = screen.getByRole('button', { name: '/views/' });
		expect(views.closest('li')?.contains(label)).toBe(true);
		fireEvent.click(views);
		expect(screen.queryByText('Generated from the ontology, read-only')).toBeNull();
	});

	it('follows a link between the views and keeps another site outside', async () => {
		renderWithMe(<ContextDataView />, EDITOR, '/data?view=context');

		await screen.findByRole('heading', { name: 'Sales ontology' });
		const file = screen.getByRole('main', { name: 'views/index.md' });
		const link = within(file).getByRole('link', { name: 'tables.md' });
		expect(link.getAttribute('href')).toBe('/data?view=context&file=views%2Ftables.md');
		const site = within(file).getByRole('link', { name: 'site' });
		expect(site.getAttribute('target')).toBe('_blank');
		expect(screen.getByRole('link', { name: /Edit the context files/ })).toBeTruthy();
	});

	it('opens the file the address names, a table rendered as one', async () => {
		renderWithMe(<ContextDataView />, READER, '/data?view=context&file=views%2Ftables.md');

		expect(await screen.findByRole('table')).toBeTruthy();
		expect(screen.getByRole('cell', { name: 'sales_orders' })).toBeTruthy();
		expect(contextApi.treeFile).toHaveBeenCalledWith('views/tables.md');
	});

	it('lists the files again when a newer copy took the place of the one listed', async () => {
		vi.mocked(contextApi.treeFile).mockResolvedValue({
			data: { path: 'views/index.md', generation: 13, body: '# Newer' },
		});
		vi.mocked(contextApi.tree)
			.mockResolvedValueOnce({
				data: { generation: 12, files: [{ path: 'views/index.md', size: 1 }] },
			})
			.mockResolvedValue({
				data: { generation: 13, files: [{ path: 'views/index.md', size: 1 }] },
			});
		renderWithMe(<ContextDataView />, READER, '/data?view=context');

		expect(await screen.findByText(/generation 13/)).toBeTruthy();
		expect(await screen.findByRole('heading', { name: 'Newer' })).toBeTruthy();
		expect(contextApi.tree).toHaveBeenCalledTimes(2);
	});

	it('folds a folder away', async () => {
		renderWithMe(<ContextDataView />, READER, '/data?view=context');

		const folder = await screen.findByRole('button', { name: '/context/' });
		fireEvent.click(folder);
		await waitFor(() => expect(screen.queryByRole('link', { name: 'AGENTS.md' })).toBeNull());
		expect(folder.getAttribute('aria-expanded')).toBe('false');
	});

	it('says when no copy holds the files yet', async () => {
		vi.mocked(contextApi.tree).mockResolvedValue({ data: { generation: null, files: [] } });
		renderWithMe(<ContextDataView />, READER, '/data?view=context');

		expect(await screen.findByText('No context files yet')).toBeTruthy();
		expect(contextApi.treeFile).not.toHaveBeenCalled();
	});
});
