// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { contextApi } from '@/api/context';
import { datasources } from '@/api/datasources';
import { documentsApi } from '@/api/documents';
import { ownersApi } from '@/api/owners';
import { AppClassificationState } from '@/enums/documents';
import { DOCS, DOCUMENTS, ENTRIES, mockDocuments } from '@/test/documentsData';
import { READER, renderWithMe } from '@/test/renderWithMe';
import { DataWorkspaceView } from './DataWorkspaceView';

beforeEach(() => {
	vi.spyOn(ownersApi, 'list').mockResolvedValue({ data: [], count: 0 });
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

const SALES = { id: 'db-sales', name: 'sales_featurestore', num_of_schemas: 0, schemas: [] };

const tabs = () => within(screen.getByRole('navigation', { name: 'Data views' }));
const catalogTab = () => tabs().getByRole('link', { name: 'Catalog' });
const documentsTab = () => tabs().getByRole('link', { name: /^Documents/ });

describe('the Data section', () => {
	it('opens on the catalog, with a tab for the documents that counts the indexed files', async () => {
		mockDocuments();
		vi.spyOn(datasources, 'getDBs').mockResolvedValue({ data: [SALES], count: 1 });
		renderWithMe(<DataWorkspaceView />, READER, '/data');

		expect(await screen.findByRole('navigation', { name: 'Datasource tree' })).toBeTruthy();
		expect(catalogTab().getAttribute('aria-current')).toBe('page');
		expect(catalogTab().getAttribute('href')).toBe('/data');
		expect(documentsTab().getAttribute('aria-current')).toBeNull();
		expect(documentsTab().getAttribute('href')).toBe('/data?view=documents');
		// Two of the five are indexed; the catalog reads the count, never the list.
		await waitFor(() => expect(documentsTab().textContent).toBe('Documents2'));
		expect(DOCUMENTS).toHaveLength(5);
		expect(documentsApi.list).not.toHaveBeenCalled();
	});

	it('counts the indexed files of the list the documents view reads', async () => {
		mockDocuments();
		vi.spyOn(datasources, 'getDBs').mockResolvedValue({ data: [SALES], count: 1 });
		renderWithMe(<DataWorkspaceView />, READER, '/data?view=documents');

		await waitFor(() => expect(documentsTab().textContent).toBe('Documents2'));
		expect(documentsApi.indexedCount).not.toHaveBeenCalled();
	});

	it('opens the files the chat agent reads under the Context tab', async () => {
		mockDocuments();
		vi.spyOn(datasources, 'getDBs').mockResolvedValue({ data: [SALES], count: 1 });
		vi.spyOn(contextApi, 'tree').mockResolvedValue({
			data: { generation: 3, files: [{ path: 'views/index.md', size: 9 }] },
		});
		vi.spyOn(contextApi, 'treeFile').mockResolvedValue({
			data: { path: 'views/index.md', generation: 3, body: '# Ontology' },
		});
		renderWithMe(<DataWorkspaceView />, READER, '/data?view=context');

		const tabs = screen.getByRole('navigation', { name: 'Data views' });
		const tab = within(tabs).getByRole('link', { name: 'Context' });
		expect(tab.getAttribute('aria-current')).toBe('page');
		expect(tab.getAttribute('href')).toBe('/data?view=context');
		expect(await screen.findByRole('heading', { name: 'Ontology' })).toBeTruthy();
	});

	it('keeps the tabs above the catalog when its tree is collapsed', async () => {
		mockDocuments();
		vi.spyOn(datasources, 'getDBs').mockResolvedValue({ data: [SALES], count: 1 });
		renderWithMe(<DataWorkspaceView />, READER, '/data');

		fireEvent.click(await screen.findByRole('button', { name: 'Collapse explorer' }));

		expect(screen.queryByRole('navigation', { name: 'Datasource tree' })).toBeNull();
		expect(catalogTab()).toBeTruthy();
		expect(documentsTab()).toBeTruthy();
	});

	it('opens the documents the address asks for, keeping their kind filter on their tab', async () => {
		mockDocuments();
		vi.spyOn(datasources, 'getDBs').mockResolvedValue({ data: [SALES], count: 1 });
		renderWithMe(<DataWorkspaceView />, READER, '/data?view=documents&tab=entries&kind=guide');

		expect(await screen.findByRole('heading', { name: 'Documents' })).toBeTruthy();
		expect(documentsTab().getAttribute('aria-current')).toBe('page');
		expect(documentsTab().getAttribute('href')).toBe('/data?view=documents&kind=guide');
		expect(catalogTab().getAttribute('aria-current')).toBeNull();
		expect(screen.queryByRole('navigation', { name: 'Datasource tree' })).toBeNull();
	});

	it('shows the documents while the databases are still being read', async () => {
		mockDocuments();
		vi.spyOn(datasources, 'getDBs').mockReturnValue(new Promise(() => {}));
		renderWithMe(<DataWorkspaceView />, READER, '/data?view=documents');

		expect(await screen.findByRole('heading', { name: 'Documents' })).toBeTruthy();
		expect(screen.queryByRole('status', { name: 'Loading databases' })).toBeNull();
	});

	it("links a file's details to its entry, which the Entries tab marks, under the Documents tab and its kind filter", async () => {
		const classified = {
			state: AppClassificationState.Classified,
			kinds: ['glossary'],
			reason: '2 of 3 of its files read as glossary',
		};
		const said = 'Classified by the app as Glossary: 2 of 3 of its files read as glossary';
		mockDocuments(
			[{ ...ENTRIES[0], kinds: ['glossary'], app_classification: classified }, ENTRIES[1]],
			DOCUMENTS.map((document) =>
				document.id === 'doc-glossary'
					? { ...document, app_classification: classified }
					: document,
			),
		);
		vi.spyOn(documentsApi, 'items').mockResolvedValue({ data: [], count: 0 });
		vi.spyOn(datasources, 'getDBs').mockResolvedValue({ data: [SALES], count: 1 });
		const scrolled = vi.fn();
		Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', {
			value: scrolled,
			configurable: true,
		});
		renderWithMe(
			<DataWorkspaceView />,
			READER,
			'/data?view=documents&kind=glossary&file=doc-glossary',
		);

		const details = await screen.findByRole('region', { name: 'Details of wwi_glossary.pdf' });
		expect(details.textContent).toContain(said);
		expect(documentsTab().getAttribute('aria-current')).toBe('page');
		expect(documentsTab().getAttribute('href')).toBe('/data?view=documents&kind=glossary');

		fireEvent.click(within(details).getByRole('link', { name: DOCS }));
		const groups = within(
			await screen.findByRole('table', { name: 'Documents entries' }),
		).getAllByRole('rowgroup');
		const marked = groups.filter((group) => group.getAttribute('aria-current'));
		expect(marked).toHaveLength(1);
		expect(within(marked[0]).getByRole('heading', { name: DOCS })).toBeTruthy();
		expect(marked[0].textContent).toContain(said);
		await waitFor(() => expect(scrolled.mock.contexts).toEqual([marked[0]]));
		expect(documentsTab().getAttribute('aria-current')).toBe('page');
		expect(documentsTab().getAttribute('href')).toBe('/data?view=documents&kind=glossary');
		Reflect.deleteProperty(HTMLElement.prototype, 'scrollIntoView');
	});

	it("keeps a file's folder in view on the Documents tab when its details close", async () => {
		mockDocuments();
		vi.spyOn(documentsApi, 'items').mockResolvedValue({ data: [], count: 0 });
		vi.spyOn(datasources, 'getDBs').mockResolvedValue({ data: [SALES], count: 1 });
		renderWithMe(<DataWorkspaceView />, READER, '/data?view=documents&kind=all&file=doc-guide');

		const details = await screen.findByRole('region', {
			name: 'Details of wwi_order_guide.docx',
		});
		const crumbs = screen.getByRole('navigation', { name: 'Folder in view' });
		expect(crumbs.textContent).toBe('ProjectResourceswwi_documentsorders');
		fireEvent.click(
			within(details).getByRole('button', {
				name: 'Close the details of wwi_order_guide.docx',
			}),
		);
		await waitFor(() =>
			expect(screen.queryByRole('region', { name: /^Details of / })).toBeNull(),
		);
		expect(crumbs.textContent).toBe('ProjectResourceswwi_documentsorders');
		expect(documentsTab().getAttribute('aria-current')).toBe('page');
	});

	it('gives a system without a database the same two tabs', async () => {
		mockDocuments([], []);
		vi.spyOn(datasources, 'getDBs').mockResolvedValue({ data: [], count: 0 });
		renderWithMe(<DataWorkspaceView />, READER, '/data');

		expect(await screen.findByText('No Databases Found')).toBeTruthy();
		expect(catalogTab().getAttribute('aria-current')).toBe('page');
		expect(documentsTab().getAttribute('href')).toBe('/data?view=documents');
		await waitFor(() => expect(documentsTab().textContent).toBe('Documents0'));

		cleanup();
		renderWithMe(<DataWorkspaceView />, READER, '/data?view=documents');
		expect(await screen.findByText('No documents yet')).toBeTruthy();
		expect(documentsTab().getAttribute('aria-current')).toBe('page');
	});
});
