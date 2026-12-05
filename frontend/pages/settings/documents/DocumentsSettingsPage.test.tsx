// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { documentsApi } from '@/api/documents';
import { ReviewState } from '@/enums/documents';
import { item, ROOT, summary } from '@/test/documents';
import { EDITOR, READER, renderWithMe } from '@/test/renderWithMe';
import { DocumentsSettingsPage } from './DocumentsSettingsPage';

const HANDBOOK = summary({
	id: 'doc-handbook',
	path: `${ROOT}/wwi_handbook.md`,
	name: 'wwi_handbook.md',
	kinds: ['glossary', 'guide'],
	format: 'md',
	pages: 0,
	pages_with_text: 0,
	pages_skipped: 0,
	passages: 9,
	items: { extracted: 30, certified: 1 },
});
const NOTICE = summary({});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

const listed = () =>
	vi.spyOn(documentsApi, 'list').mockResolvedValue({ data: [HANDBOOK, NOTICE], count: 2 });

const card = async (name: string) => {
	const list = await screen.findByRole('list', { name: 'Documents' });
	const found = within(list)
		.getAllByRole('listitem')
		.find((li) => li.textContent?.includes(name));
	if (found == null) throw new Error(`no card for ${name}`);
	return found;
};

describe('the Documents page', () => {
	it('shows a member each document read-only: kinds, pages, statements and scan', async () => {
		listed();
		renderWithMe(<DocumentsSettingsPage />, READER);

		const notice = await card('wwi_returns_notice.pdf');
		expect(notice.textContent).toContain('Guide');
		expect(notice.textContent).toContain(
			'2 pages · 1 with text · 0 scanned · 1 skipped · 0 failed',
		);
		expect(notice.textContent).toContain('2 extracted · 0 certified');
		expect(notice.textContent).toContain('Not asked for');
		const handbook = await card('wwi_handbook.md');
		expect(handbook.textContent).toContain('Glossary');
		expect(handbook.textContent).toContain('No pages');
		expect(screen.queryByRole('button', { name: /Ask for a scan/ })).toBeNull();
		expect(screen.queryByRole('button', { name: /Save the kinds/ })).toBeNull();
	});

	it("shows an owner's scan request refused as the app refuses it", async () => {
		listed();
		const scan = vi.spyOn(documentsApi, 'scan').mockResolvedValue({
			data: undefined as never,
			error: true,
			status: 409,
			message: 'Set llm.vision_model to a model that reads images.',
		});
		renderWithMe(<DocumentsSettingsPage />, EDITOR);

		const notice = await card('wwi_returns_notice.pdf');
		fireEvent.click(
			within(notice).getByRole('button', {
				name: 'Ask for a scan of wwi_returns_notice.pdf',
			}),
		);
		expect((await within(notice).findByRole('alert')).textContent).toBe(
			'Set llm.vision_model to a model that reads images.',
		);
		expect(scan).toHaveBeenCalledWith('doc-notice');
		// A file without pages has nothing to scan.
		const handbook = await card('wwi_handbook.md');
		expect(within(handbook).queryByRole('button', { name: /Ask for a scan/ })).toBeNull();
	});

	it("records an owner's scan request and changed kinds", async () => {
		listed();
		vi.spyOn(documentsApi, 'scan').mockResolvedValue({
			data: { ...NOTICE, scan_requested: true, scan_requested_by: 'scientist' },
		});
		const setKinds = vi.spyOn(documentsApi, 'setKinds').mockResolvedValue({
			data: { ...NOTICE, kinds: ['glossary', 'guide'], kinds_set_by: 'scientist' },
		});
		renderWithMe(<DocumentsSettingsPage />, EDITOR);

		const notice = await card('wwi_returns_notice.pdf');
		fireEvent.click(within(notice).getByRole('button', { name: /Ask for a scan/ }));
		await waitFor(() => expect(notice.textContent).toContain('Asked for by scientist'));

		fireEvent.click(within(notice).getByRole('checkbox', { name: 'Glossary' }));
		fireEvent.click(within(notice).getByRole('button', { name: /Save the kinds/ }));
		await waitFor(() => expect(notice.textContent).toContain('Kinds set by scientist'));
		expect(setKinds).toHaveBeenCalledWith('doc-notice', ['guide', 'glossary']);
		fireEvent.click(within(notice).getByRole('button', { name: "Use the entry's kinds" }));
		expect(setKinds).toHaveBeenLastCalledWith('doc-notice', null);
	});

	it('offers Other, which stands alone among the kinds', async () => {
		listed();
		const setKinds = vi.spyOn(documentsApi, 'setKinds').mockResolvedValue({
			data: { ...NOTICE, kinds: ['other'], kinds_set_by: 'scientist' },
		});
		renderWithMe(<DocumentsSettingsPage />, EDITOR);

		const notice = await card('wwi_returns_notice.pdf');
		const other = within(notice).getByRole('checkbox', { name: 'Other' });
		const guide = within(notice).getByRole('checkbox', { name: 'Guide' });
		fireEvent.click(other);
		expect((guide as HTMLInputElement).checked).toBe(false);
		expect((other as HTMLInputElement).checked).toBe(true);
		fireEvent.click(within(notice).getByRole('button', { name: /Save the kinds/ }));
		await waitFor(() => expect(setKinds).toHaveBeenCalledWith('doc-notice', ['other']));
		fireEvent.click(within(notice).getByRole('checkbox', { name: 'Glossary' }));
		expect(
			(within(notice).getByRole('checkbox', { name: 'Other' }) as HTMLInputElement).checked,
		).toBe(false);
		expect(screen.getByRole('link', { name: 'Data > Documents' }).getAttribute('href')).toBe(
			'/data?view=documents',
		);
	});

	it('lists what the documents state, filtered, each with its quote and file', async () => {
		listed();
		const items = vi.spyOn(documentsApi, 'items').mockResolvedValue({
			data: [
				item({}),
				item({
					kind: 'IS_A',
					id: 'isa-1',
					name: 'Backorder IS_A Order line',
					text: null,
					synonyms: [],
					languages: {},
					source: { kind: 'Term', id: 'term-backorder', name: 'Backorder' },
					target: { kind: 'Term', id: 'term-order-line', name: 'Order line' },
					state: ReviewState.Certified,
					decided_by: 'owner',
				}),
			],
			count: 2,
		});
		renderWithMe(<DocumentsSettingsPage />, READER);

		fireEvent.click(await screen.findByRole('tab', { name: 'Extracted items' }));
		const list = await screen.findByRole('list', { name: 'Extracted items' });
		const [term, relation] = within(list).getAllByRole('listitem');
		expect(term.textContent).toContain('Backorder');
		expect(term.textContent).toContain('Synonyms: restorder (sv)');
		expect(term.textContent).toContain('wwi_handbook.md');
		expect(term.textContent).toContain('An order line that waits for stock.');
		expect(within(term).getByRole('link', { name: 'Open file' }).getAttribute('href')).toBe(
			'/p/119/settings/fb/path/Resources/wwi?file=wwi_handbook.md',
		);
		expect(relation.textContent).toContain('Backorder is a kind of Order line');
		expect(relation.textContent).toContain('Certified by owner');
		expect(screen.queryByRole('button', { name: /^Certify/ })).toBeNull();

		const state = screen.getByRole('combobox', { name: 'State' });
		expect(within(state).queryByRole('option', { name: 'Rejected' })).toBeNull();
		fireEvent.change(screen.getByRole('combobox', { name: 'Kind' }), {
			target: { value: 'IS_A' },
		});
		fireEvent.change(screen.getByRole('combobox', { name: 'Document' }), {
			target: { value: 'doc-handbook' },
		});
		await waitFor(() =>
			expect(items).toHaveBeenLastCalledWith({
				kind: ['IS_A'],
				state: undefined,
				document_id: 'doc-handbook',
			}),
		);
	});

	it('lets an owner certify and reject an item, and see the rejected ones', async () => {
		listed();
		vi.spyOn(documentsApi, 'items').mockResolvedValue({ data: [item({})], count: 1 });
		const reject = vi.spyOn(documentsApi, 'reject').mockResolvedValue({
			data: item({ state: ReviewState.Rejected, decided_by: 'scientist' }),
		});
		renderWithMe(<DocumentsSettingsPage />, EDITOR);

		fireEvent.click(await screen.findByRole('tab', { name: 'Extracted items' }));
		const list = await screen.findByRole('list', { name: 'Extracted items' });
		expect(within(list).getByRole('button', { name: 'Certify Backorder' })).toBeTruthy();
		fireEvent.click(within(list).getByRole('button', { name: 'Reject Backorder' }));
		await waitFor(() => expect(list.textContent).toContain('Rejected by scientist'));
		expect(reject).toHaveBeenCalledWith(
			expect.objectContaining({ kind: 'Term', id: 'term-backorder' }),
		);
		expect(within(list).queryByRole('button', { name: 'Reject Backorder' })).toBeNull();
		const state = screen.getByRole('combobox', { name: 'State' });
		expect(within(state).getByRole('option', { name: 'Rejected' })).toBeTruthy();
	});
});
