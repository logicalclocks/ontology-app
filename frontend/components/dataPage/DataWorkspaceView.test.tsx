// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { datasources } from '@/api/datasources';
import { documentsApi } from '@/api/documents';
import { READER, renderWithMe } from '@/test/renderWithMe';
import { DataWorkspaceView } from './DataWorkspaceView';

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

const mocked = () => {
	vi.spyOn(documentsApi, 'entries').mockResolvedValue({
		data: [],
		job: {
			name: 'sales-ontology-documents',
			exists: false,
			created: false,
			started: false,
			schedule: null,
			next_run: null,
			error: null,
		},
	});
	vi.spyOn(documentsApi, 'list').mockResolvedValue({ data: [], count: 0 });
};

describe('the Data section', () => {
	it('opens the documents from its link, beside an empty catalog too', async () => {
		mocked();
		vi.spyOn(datasources, 'getDBs').mockResolvedValue({ data: [], count: 0 });
		renderWithMe(<DataWorkspaceView />, READER, '/data');
		const link = await screen.findByRole('link', { name: 'Documents' });
		expect(link.getAttribute('href')).toBe('/data?view=documents');

		cleanup();
		renderWithMe(<DataWorkspaceView />, READER, '/data?view=documents');
		expect(await screen.findByRole('heading', { name: 'Documents' })).toBeTruthy();
		expect(await screen.findByText('No documents yet')).toBeTruthy();
	});
});
