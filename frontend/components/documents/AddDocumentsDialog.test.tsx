// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { documentsApi } from '@/api/documents';
import { ADMIN, renderWithMe } from '@/test/renderWithMe';
import type { FileCount, FileSelection, ProjectFile } from '@/types/documents';
import { AddDocumentsDialog } from './AddDocumentsDialog';

const ROOT = 'Resources/wwi_documents';

const entry = (path: string, dir: boolean): ProjectFile => ({
	path,
	name: path.split('/').pop() ?? path,
	dir,
	size: dir ? 0 : 8_258,
	modified: null,
});

const LISTINGS: Record<string, ProjectFile[]> = {
	'': [entry('Resources', true), entry('Users', true)],
	Resources: [entry(ROOT, true)],
	[ROOT]: [
		entry(`${ROOT}/wwi_glossary.pdf`, false),
		entry(`${ROOT}/wwi_order_guide.docx`, false),
		entry(`${ROOT}/notices`, true),
	],
};

const counted = (selection: FileSelection, readable: number, passages: number): FileCount => ({
	path: selection.path,
	files: readable + 1,
	matched: readable,
	readable,
	bytes: readable * 10_000,
	passages_estimate: passages,
	by_extension: { pdf: readable },
	matched_sample: ['wwi_returns_notice.pdf', 'wwi_closing_notice.pdf'],
	left_out_sample: ['logo.png'],
	truncated: false,
});

const mocked = ({ notices = [3, 7] as [number, number] } = {}) => {
	vi.spyOn(documentsApi, 'projectFiles').mockImplementation(async (path) => ({
		data: LISTINGS[path] ?? [],
		count: (LISTINGS[path] ?? []).length,
		has_more: false,
	}));
	const count = vi.spyOn(documentsApi, 'countFiles').mockImplementation(async (selection) => ({
		data: selection.path.endsWith('notices')
			? counted(selection, ...notices)
			: counted(selection, 1, 1),
	}));
	return { count };
};

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

const choose = async (...names: string[]) => {
	fireEvent.click(await screen.findByRole('button', { name: 'Open Resources' }));
	fireEvent.click(await screen.findByRole('button', { name: 'Open wwi_documents' }));
	for (const name of names)
		fireEvent.click(await screen.findByRole('checkbox', { name: `Choose ${ROOT}/${name}` }));
};

const row = (path: string) => {
	const list = screen.getByRole('list', { name: 'Chosen files' });
	const found = within(list)
		.getAllByRole('listitem')
		.find((li) => li.textContent?.includes(path));
	if (found == null) throw new Error(`no row for ${path}`);
	return found;
};

describe('the Add files for indexing dialog', () => {
	it('classifies files and a directory, keeps a kind the member chose, and adds them', async () => {
		mocked();
		const classify = vi.spyOn(documentsApi, 'classify').mockResolvedValue({
			data: [
				{
					path: `${ROOT}/wwi_glossary.pdf`,
					kinds: ['glossary'],
					reason: 'Terms and codes',
				},
				{ path: `${ROOT}/wwi_order_guide.docx`, kinds: ['guide'], reason: 'Steps' },
				{
					path: `${ROOT}/notices/wwi_returns_notice.pdf`,
					kinds: ['other'],
					reason: 'A notice',
				},
				{
					path: `${ROOT}/notices/wwi_closing_notice.pdf`,
					kinds: ['other'],
					reason: 'A notice',
				},
			],
		});
		const add = vi.spyOn(documentsApi, 'addEntries').mockResolvedValue({
			data: [],
			job: {
				name: 'sales-ontology-documents',
				exists: true,
				created: true,
				started: true,
				schedule: '0 30 2 * * ?',
				next_run: null,
				error: null,
			},
		});
		const added = vi.fn();
		renderWithMe(<AddDocumentsDialog open onClose={vi.fn()} onAdded={added} />, ADMIN);

		await choose('wwi_glossary.pdf', 'wwi_order_guide.docx', 'notices');
		expect(screen.getByText(/Every file chosen here is indexed for search/)).toBeTruthy();
		await waitFor(() =>
			expect(
				screen.getByText('5 files, about 9 passages, will be indexed for search.'),
			).toBeTruthy(),
		);
		const add_button = screen.getByRole('button', { name: 'Add and read now' });
		expect((add_button as HTMLButtonElement).disabled).toBe(true);

		fireEvent.change(within(row('wwi_order_guide.docx')).getByRole('combobox'), {
			target: { value: 'both' },
		});
		fireEvent.click(screen.getByRole('checkbox', { name: 'Read the beginning of each file' }));
		fireEvent.click(screen.getByRole('button', { name: 'Classify' }));
		await waitFor(() =>
			expect(row('wwi_glossary.pdf').textContent).toContain('Terms and codes'),
		);
		expect(classify).toHaveBeenCalledWith(
			[
				`${ROOT}/wwi_glossary.pdf`,
				`${ROOT}/notices/wwi_returns_notice.pdf`,
				`${ROOT}/notices/wwi_closing_notice.pdf`,
			],
			false,
		);
		const kind = (path: string) =>
			(within(row(path)).getByRole('combobox') as HTMLSelectElement).value;
		expect(kind('wwi_glossary.pdf')).toBe('glossary');
		expect(kind('wwi_order_guide.docx')).toBe('both');
		expect(kind(`${ROOT}/notices`)).toBe('other');
		expect(row(`${ROOT}/notices`).textContent).toContain('2 of 2 of its files read as Other');

		fireEvent.click(
			within(row(`${ROOT}/notices`)).getByRole('checkbox', {
				name: 'Include subdirectories',
			}),
		);
		await waitFor(() => expect((add_button as HTMLButtonElement).disabled).toBe(false));
		fireEvent.click(add_button);
		await waitFor(() => expect(added).toHaveBeenCalled());
		expect(add).toHaveBeenCalledWith(
			[
				{
					path: `${ROOT}/wwi_glossary.pdf`,
					kinds: ['glossary'],
					recursive: true,
					include: [],
					exclude: [],
				},
				{
					path: `${ROOT}/wwi_order_guide.docx`,
					kinds: ['glossary', 'guide'],
					recursive: true,
					include: [],
					exclude: [],
				},
				{
					path: `${ROOT}/notices`,
					kinds: ['other'],
					recursive: false,
					include: [],
					exclude: [],
				},
			],
			true,
		);
	});

	it('turns words into patterns a directory then reads, and warns of a large one', async () => {
		const { count } = mocked({ notices: [340, 6_100] });
		const patterns = vi.spyOn(documentsApi, 'patterns').mockResolvedValue({
			data: {
				include: ['*.pdf'],
				exclude: ['*draft*'],
				explanation: 'PDF files, without drafts',
				count: counted(
					{ path: `${ROOT}/notices`, recursive: true, include: [], exclude: [] },
					2,
					2,
				),
			},
		});
		renderWithMe(<AddDocumentsDialog open onClose={vi.fn()} />, ADMIN);
		await choose('notices');

		const warning = await screen.findByRole('status');
		expect(warning.textContent).toContain('These 340 files make about 6,100 passages');
		expect(warning.textContent).not.toContain('OpenSearch');

		const notices = row(`${ROOT}/notices`);
		fireEvent.change(within(notices).getByRole('textbox', { name: 'Which files of notices' }), {
			target: { value: 'only the PDFs, not drafts' },
		});
		fireEvent.click(within(notices).getByRole('button', { name: 'Turn into patterns' }));
		const proposal = await within(notices).findByLabelText('Patterns for notices');
		expect(patterns).toHaveBeenCalledWith(`${ROOT}/notices`, true, 'only the PDFs, not drafts');
		expect(proposal.textContent).toContain('2 of 3 files match');
		fireEvent.click(within(proposal).getByRole('button', { name: 'Use these' }));
		await waitFor(() =>
			expect(count).toHaveBeenLastCalledWith({
				path: `${ROOT}/notices`,
				recursive: true,
				include: ['*.pdf'],
				exclude: ['*draft*'],
			}),
		);
		expect(notices.textContent).toContain('*draft*');
	});
});
