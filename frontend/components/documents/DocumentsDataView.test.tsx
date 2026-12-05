// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { documentsApi } from '@/api/documents';
import { DocumentState, FileChange } from '@/enums/documents';
import { summary } from '@/test/documents';
import { ADMIN, EDITOR, READER, renderWithMe } from '@/test/renderWithMe';
import type { DocumentsEntryView, DocumentsJob } from '@/types/documents';
import { jobErrorTitle } from '@/lib/documents';
import { DocumentsDataView, jobText } from './DocumentsDataView';

const ROOT = 'Resources/wwi_documents';

const JOB: DocumentsJob = {
	name: 'sales-ontology-documents',
	exists: true,
	created: false,
	started: false,
	schedule: '0 30 2 * * ?',
	next_run: '2026-12-06T02:30:00Z',
	error: null,
};

const ENTRY: DocumentsEntryView = {
	path: ROOT,
	kinds: ['glossary', 'guide'],
	recursive: true,
	include: [],
	exclude: ['*draft*'],
	scan: false,
	language: null,
	role_addresses: [],
	document_ids: ['doc-glossary', 'doc-guide'],
	available: [
		{ path: `${ROOT}/wwi_codes.xlsx`, size: 8_621, modified: null, change: FileChange.New },
		{
			path: `${ROOT}/wwi_handbook.md`,
			size: 4_305,
			modified: null,
			change: FileChange.Changed,
		},
	],
	files: 7,
	truncated: false,
	error: null,
};

const DOCUMENTS = [
	summary({
		id: 'doc-glossary',
		path: `${ROOT}/wwi_glossary.pdf`,
		name: 'wwi_glossary.pdf',
		kinds: ['glossary'],
		state: DocumentState.Indexed,
		passages: 4,
		extracted_at: '2026-12-01T15:00:00Z',
		extraction_version: 17,
	}),
	summary({
		id: 'doc-guide',
		path: `${ROOT}/wwi_order_guide.docx`,
		name: 'wwi_order_guide.docx',
		kinds: ['guide'],
		state: DocumentState.Pending,
	}),
	summary({
		id: 'doc-gone',
		path: 'Resources/old/wwi_old_notice.pdf',
		name: 'wwi_old_notice.pdf',
		state: DocumentState.Removing,
	}),
];

const mocked = () => {
	vi.spyOn(documentsApi, 'entries').mockResolvedValue({ data: [ENTRY], job: JOB });
	vi.spyOn(documentsApi, 'list').mockResolvedValue({ data: DOCUMENTS, count: 3 });
};

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('the documents of the Data section', () => {
	it('shows a member each entry, its indexed files and what waits to be indexed', async () => {
		mocked();
		renderWithMe(<DocumentsDataView />, READER);

		const list = await screen.findByRole('list', { name: 'Documents entries' });
		const [card] = within(list).getAllByRole('listitem');
		expect(card.textContent).toContain(ROOT);
		expect(card.textContent).toContain('Both');
		expect(card.textContent).toContain('7 files listed, with subdirectories · not *draft*');
		const rows = within(card).getAllByRole('row');
		expect(rows[1].textContent).toContain('wwi_glossary.pdf');
		expect(rows[1].textContent).toContain('Indexed');
		expect(rows[1].textContent).toContain('(version 17)');
		expect(rows[2].textContent).toContain('Indexed; extraction pending');
		const waiting = within(card).getByRole('list', {
			name: `Available for indexing in ${ROOT}`,
		});
		expect(waiting.textContent).toContain('Newwwi_codes.xlsx');
		expect(waiting.textContent).toContain('Changedwwi_handbook.md');
		expect(screen.getByText(/In no entry/)).toBeTruthy();
		expect(screen.getByText(/wwi_old_notice.pdf/)).toBeTruthy();
		expect(screen.getByText(/at its next run, Dec 06 2026/)).toBeTruthy();
		expect(screen.queryByRole('button', { name: 'Add files for indexing' })).toBeNull();
		expect(screen.queryByRole('button', { name: 'Index now' })).toBeNull();
		expect(screen.queryByRole('button', { name: `Remove ${ROOT}` })).toBeNull();
	});

	it('lets a Data owner index now, remove an entry and open the add dialog', async () => {
		mocked();
		const run = vi.spyOn(documentsApi, 'run').mockResolvedValue({
			job: { ...JOB, started: true },
		});
		const remove = vi.spyOn(documentsApi, 'removeEntry').mockResolvedValue({ data: [] });
		vi.spyOn(documentsApi, 'projectFiles').mockResolvedValue({
			data: [],
			count: 0,
			has_more: false,
		});
		renderWithMe(<DocumentsDataView />, ADMIN);

		fireEvent.click(await screen.findByRole('button', { name: 'Index now' }));
		await waitFor(() => expect(run).toHaveBeenCalled());

		fireEvent.click(screen.getByRole('button', { name: `Remove ${ROOT}` }));
		const dialog = await screen.findByRole('dialog');
		expect(dialog.textContent).toContain('unless another entry covers them');
		fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }));
		await waitFor(() => expect(remove).toHaveBeenCalledWith(ROOT));

		fireEvent.click(screen.getByRole('button', { name: 'Add files for indexing' }));
		expect(await screen.findByRole('heading', { name: 'Add files for indexing' })).toBeTruthy();
	});

	it('gives a Data scientist no add or index', async () => {
		mocked();
		renderWithMe(<DocumentsDataView />, EDITOR);
		await screen.findByRole('list', { name: 'Documents entries' });
		expect(screen.queryByRole('button', { name: 'Index now' })).toBeNull();
	});

	it('says when the waiting files are read', () => {
		expect(jobText({ ...JOB, exists: false })).toContain('no documents job yet');
		expect(jobText({ ...JOB, next_run: null, schedule: null })).toContain('not scheduled');
	});

	it('says whether the job started when a part of its setup failed', () => {
		const error = 'ingest runs on 0 45 23 ? * MON-FRI; schedule it by hand';
		expect(jobErrorTitle({ ...JOB, started: true, error })).toContain('started');
		expect(jobErrorTitle({ ...JOB, started: false, error })).toContain('did not start');
	});
});
