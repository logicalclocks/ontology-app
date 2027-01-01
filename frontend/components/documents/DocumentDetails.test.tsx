// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { documentsApi } from '@/api/documents';
import {
	AppClassificationState,
	DocumentState,
	Extracted,
	KindFilter,
	ReviewState,
} from '@/enums/documents';
import { item, summary } from '@/test/documents';
import { DOCS, DOCUMENTS, ENTRIES, fileLink } from '@/test/documentsData';
import { EDITOR, READER, renderWithMe } from '@/test/renderWithMe';
import type { Me } from '@/types/auth';
import type { DocumentSummary } from '@/types/documents';
import { DocumentDetails, statementHref } from './DocumentDetails';

const [GLOSSARY] = DOCUMENTS;
const NOTICE = summary({ id: 'doc-notice', path: `${DOCS}/wwi_returns_notice.pdf` });
const HANDBOOK = DOCUMENTS[2];

const STATED = [
	item({ documents: ['doc-glossary'] }),
	item({
		kind: 'Acronym',
		id: 'acr-eta',
		name: 'ETA',
		text: 'Estimated time of arrival',
		synonyms: [],
	}),
	item({
		kind: 'IS_A',
		id: 'isa-1',
		name: 'Backorder IS_A Order line',
		text: null,
		synonyms: [],
		source: { kind: 'Term', id: 'term-backorder', name: 'Backorder' },
		target: { kind: 'Term', id: 'term-order-line', name: 'Order line' },
		state: ReviewState.Certified,
		decided_by: 'owner',
	}),
	item({ kind: 'Process', id: 'proc-delivery', name: 'Order to delivery', text: null }),
	item({ kind: 'Step', id: 'step-pick', name: 'Pick the order lines', text: null }),
	item({ kind: 'Role', id: 'role-clerk', name: 'Warehouse clerk', text: null }),
	item({
		kind: 'BusinessRule',
		id: 'rule-backorder',
		name: 'A backorder ships within 14 days.',
		text: null,
	}),
];

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

const details = (document: DocumentSummary, me: Me = READER, items = STATED) => {
	const read = vi.spyOn(documentsApi, 'items').mockResolvedValue({
		data: items,
		count: items.length,
	});
	renderWithMe(<DocumentDetails document={document} entry={ENTRIES[0]} onClose={vi.fn()} />, me);
	return { read, panel: screen.getByRole('region', { name: /^Details of / }) };
};

const field = (panel: HTMLElement, label: string) =>
	within(panel).getByText(label, { selector: 'dt' }).nextElementSibling?.textContent;

describe("an indexed file's details", () => {
	it('shows where the file is, its entry and how far it got into the ontology', async () => {
		const { panel } = details(GLOSSARY);

		expect(within(panel).getByRole('heading', { name: 'wwi_glossary.pdf' })).toBeTruthy();
		expect(panel.textContent).toContain(`${DOCS}/wwi_glossary.pdf`);
		expect(
			within(panel)
				.getByRole('link', { name: 'Open in the file browser' })
				.getAttribute('href'),
		).toBe(fileLink(DOCS, 'wwi_glossary.pdf'));
		expect(field(panel, 'Read as')).toBe('Glossary');
		expect(within(panel).getByRole('link', { name: DOCS }).getAttribute('href')).toBe(
			`/data?view=documents&tab=entries&entry=${encodeURIComponent(DOCS)}`,
		);
		expect(field(panel, 'State')).toBe('Indexed');
		expect(field(panel, 'Pages')).toBe(
			'4 pages · 4 with text · 0 scanned · 0 skipped · 0 failed',
		);
		expect(field(panel, 'Passages')).toBe('12');
		expect(field(panel, 'Extracted')).toMatch(
			/^Dec 1, 2026, \d\d:\d\d [AP]M, extraction version 17$/,
		);
		expect(field(panel, 'Scan')).toBe('Not asked for');
		expect(field(panel, 'Statements')).toBe('2 extracted · 0 certified');
		await screen.findByRole('list', { name: 'What it states' });
	});

	it('says what the app classified its entry as, or that it could not', () => {
		const { panel } = details({
			...HANDBOOK,
			kinds: ['guide'],
			app_classification: {
				state: AppClassificationState.Classified,
				kinds: ['guide'],
				reason: '3 of 5 of its files read as guide',
			},
		});
		expect(panel.textContent).toContain(
			'Classified by the app as Guide or processes: 3 of 5 of its files read as guide',
		);
		cleanup();

		const failed = details({
			...HANDBOOK,
			kinds: ['other'],
			app_classification: {
				state: AppClassificationState.Unclassified,
				kinds: ['other'],
				reason: 'none of its files could be read',
			},
		});
		expect(failed.panel.textContent).toContain(
			'The app could not classify it (none of its files could be read): it is read as Other until its kinds are chosen.',
		);
	});

	it('keeps the kind filter it is given on its link to the entries', () => {
		vi.spyOn(documentsApi, 'items').mockResolvedValue({ data: [], count: 0 });
		renderWithMe(
			<DocumentDetails document={GLOSSARY} entry={ENTRIES[0]} kind={KindFilter.Guide} />,
			READER,
		);
		expect(screen.getByRole('link', { name: DOCS }).getAttribute('href')).toBe(
			`/data?view=documents&tab=entries&kind=guide&entry=${encodeURIComponent(DOCS)}`,
		);
	});

	it('says why a file has no extraction time', () => {
		const older = details({ ...GLOSSARY, extracted_at: null, extraction_version: 14 }).panel;
		expect(field(older, 'Extracted')).toBe(
			'The date was not recorded for files indexed before this version of the app (extraction version 14).',
		);
		cleanup();
		const pending = details(DOCUMENTS[1]).panel;
		expect(field(pending, 'Extracted')).toBe('Not extracted yet.');
	});

	it("shows a failed file's error and a file in no entry", () => {
		vi.spyOn(documentsApi, 'items').mockResolvedValue({ data: [], count: 0 });
		renderWithMe(
			<DocumentDetails
				document={summary({ error: 'The file could not be read.', link: null })}
				entry={null}
			/>,
			READER,
		);
		const panel = screen.getByRole('region', { name: 'Details of wwi_returns_notice.pdf' });
		expect(panel.textContent).toContain('The file could not be read.');
		expect(field(panel, 'Entry')).toBe('In no entry; the next documents run takes it out');
		expect(within(panel).queryByRole('link', { name: 'Open in the file browser' })).toBeNull();
		expect(within(panel).queryByRole('button', { name: /^Close/ })).toBeNull();
	});

	it('says a file is deleted and what stays of it, and offers no kinds or scan for it', () => {
		const { panel } = details(
			summary({
				state: DocumentState.Deleted,
				link: null,
				delete_requested_by: 'meb10000',
				delete_requested_at: '2026-12-12T10:00:00Z',
				file_deleted_at: '2026-12-12T10:05:00Z',
				kept: [Extracted.Passages, Extracted.Statements],
				pages_skipped: 1,
			}),
			EDITOR,
		);

		expect(field(panel, 'State')).toBe('File deleted');
		expect(field(panel, 'File')).toMatch(
			/^Deleted on .+\. Staying in the system: its passages in the search index and what it states in the ontology\.$/,
		);
		expect(within(panel).queryByRole('button', { name: /^Save the kinds of/ })).toBeNull();
		expect(within(panel).queryByRole('button', { name: /^Ask for a scan of/ })).toBeNull();
		expect(within(panel).queryByRole('link', { name: 'Open in the file browser' })).toBeNull();
	});

	it('says who asked for a file to be deleted until the run deletes it', () => {
		vi.spyOn(documentsApi, 'items').mockResolvedValue({ data: [], count: 0 });
		renderWithMe(
			<DocumentDetails
				document={summary({
					state: DocumentState.Deleting,
					delete_requested_by: 'meb10000',
					delete_requested_at: '2026-12-12T10:00:00Z',
				})}
				entry={null}
			/>,
			READER,
		);
		const panel = screen.getByRole('region', { name: /^Details of / });

		expect(field(panel, 'State')).toBe('File deleted at the next run');
		expect(field(panel, 'File')).toBe(
			'meb10000 asked for the file to be deleted; the next documents run deletes it.',
		);
		expect(field(panel, 'Entry')).toBe('In no entry');
	});

	it('lists what it gave the ontology, by kind with counts, each linking to where it is shown', async () => {
		const { read } = details(GLOSSARY);

		const stated = await screen.findByRole('list', { name: 'What it states' });
		expect(read).toHaveBeenCalledWith({ document_id: 'doc-glossary' });
		expect(
			[...stated.querySelectorAll('summary')].map((summary) => summary.textContent),
		).toEqual([
			'Terms1',
			'Acronyms1',
			'Is a1',
			'Processes1',
			'Steps1',
			'Roles1',
			'Business rules1',
		]);
		const href = (name: string) =>
			within(stated).getByRole('link', { name }).getAttribute('href');
		expect(href('Backorder')).toBe('/terms?focus=term-backorder');
		expect(href('Backorder is a kind of Order line')).toBe('/exploration?view=taxonomy');
		expect(href('Order to delivery')).toBe('/exploration?view=processes');
		expect(href('Pick the order lines')).toBe('/exploration?view=processes');
		expect(href('Warehouse clerk')).toBe('/exploration?semanticId=role-clerk');
		expect(href('A backorder ships within 14 days.')).toBe(
			'/exploration?semanticId=rule-backorder',
		);
		expect(within(stated).queryByRole('link', { name: 'ETA' })).toBeNull();
		const isA = within(stated).getByRole('list', { name: 'Is a' });
		expect(isA.textContent).toContain('Certified');
		expect(within(stated).getByRole('list', { name: 'Terms' }).textContent).toContain(
			'Extracted',
		);
	});

	it('says when a file states nothing', async () => {
		details(GLOSSARY, READER, []);
		expect(await screen.findByText('It states nothing in the ontology.')).toBeTruthy();
	});

	it('links the other statements to where they are shown', () => {
		const end = (id: string) => ({ kind: 'Term', id, name: id });
		expect(
			statementHref(item({ kind: 'addition', id: 'add-1', target: end('term-sku') })),
		).toBe('/terms?focus=term-sku');
		expect(statementHref(item({ kind: 'PART_OF', id: 'po-1' }))).toBe(
			'/exploration?view=taxonomy',
		);
		expect(
			statementHref(item({ kind: 'RELATED_TO', id: 'rel-1', source: end('term-order') })),
		).toBe('/exploration?semanticId=term-order');
		expect(statementHref(item({ kind: 'USES', id: 'uses-1' }))).toBe(
			'/exploration?view=processes',
		);
	});
});

describe('the kinds and the scan in the details', () => {
	it('are read-only for a member who may not change them', () => {
		details(NOTICE);
		expect(screen.queryByRole('button', { name: /Ask for a scan/ })).toBeNull();
		expect(screen.queryByRole('button', { name: /Save the kinds/ })).toBeNull();
		expect(screen.queryByRole('checkbox')).toBeNull();
	});

	it("show an owner's scan request refused as the app refuses it", async () => {
		const scan = vi.spyOn(documentsApi, 'scan').mockResolvedValue({
			data: undefined as never,
			error: true,
			status: 409,
			message: 'Set llm.vision_model to a model that reads images.',
		});
		const { panel } = details(NOTICE, EDITOR);

		fireEvent.click(
			within(panel).getByRole('button', {
				name: 'Ask for a scan of wwi_returns_notice.pdf',
			}),
		);
		expect((await within(panel).findByRole('alert')).textContent).toBe(
			'Set llm.vision_model to a model that reads images.',
		);
		expect(scan).toHaveBeenCalledWith('doc-notice');
	});

	it('are edited where the panel says what the file is read as, under one label', () => {
		const { panel } = details(GLOSSARY, EDITOR);

		expect(within(panel).getAllByText('Read as')).toHaveLength(1);
		const readAs = within(panel).getByText('Read as', { selector: 'dt' })
			.nextElementSibling as HTMLElement;
		const kinds = within(readAs).getByRole('group', { name: 'Read as' });
		expect(
			within(kinds)
				.getAllByRole('checkbox')
				.map((box) => [box.parentElement?.textContent, (box as HTMLInputElement).checked]),
		).toEqual([
			['Glossary', true],
			['Guide', false],
			['Policy', false],
			['Other', false],
		]);
		expect(within(readAs).getByRole('button', { name: /Save the kinds/ })).toBeTruthy();
	});

	it('offer no scan of a file without pages to scan', () => {
		details(HANDBOOK, EDITOR);
		expect(screen.queryByRole('button', { name: /Ask for a scan/ })).toBeNull();
		expect(screen.getByRole('button', { name: /Save the kinds/ })).toBeTruthy();
	});

	it("record an owner's scan request and changed kinds", async () => {
		const scan = vi.spyOn(documentsApi, 'scan').mockResolvedValue({
			data: { ...NOTICE, scan_requested: true, scan_requested_by: 'scientist' },
		});
		const setKinds = vi.spyOn(documentsApi, 'setKinds').mockResolvedValue({
			data: { ...NOTICE, kinds: ['glossary', 'guide'], kinds_set_by: 'scientist' },
		});
		const { panel } = details(NOTICE, EDITOR);

		fireEvent.click(within(panel).getByRole('button', { name: /Ask for a scan/ }));
		await waitFor(() => expect(scan).toHaveBeenCalledWith('doc-notice'));

		fireEvent.click(within(panel).getByRole('checkbox', { name: 'Glossary' }));
		fireEvent.click(within(panel).getByRole('button', { name: /Save the kinds/ }));
		await waitFor(() =>
			expect(setKinds).toHaveBeenCalledWith('doc-notice', ['guide', 'glossary']),
		);
	});

	it('offer Other, which stands alone among the kinds', async () => {
		const setKinds = vi.spyOn(documentsApi, 'setKinds').mockResolvedValue({
			data: { ...NOTICE, kinds: ['other'], kinds_set_by: 'scientist' },
		});
		const { panel } = details(NOTICE, EDITOR);

		const other = within(panel).getByRole('checkbox', { name: 'Other' });
		const guide = within(panel).getByRole('checkbox', { name: 'Guide' });
		fireEvent.click(other);
		expect((guide as HTMLInputElement).checked).toBe(false);
		expect((other as HTMLInputElement).checked).toBe(true);
		fireEvent.click(within(panel).getByRole('button', { name: /Save the kinds/ }));
		await waitFor(() => expect(setKinds).toHaveBeenCalledWith('doc-notice', ['other']));
		fireEvent.click(within(panel).getByRole('checkbox', { name: 'Glossary' }));
		expect(
			(within(panel).getByRole('checkbox', { name: 'Other' }) as HTMLInputElement).checked,
		).toBe(false);
	});

	it("give an owner's changed kinds back to the entry", async () => {
		const setKinds = vi.spyOn(documentsApi, 'setKinds').mockResolvedValue({
			data: { ...NOTICE, kinds_set_by: null },
		});
		const { panel } = details({ ...NOTICE, kinds_set_by: 'scientist' }, EDITOR);

		expect(panel.textContent).toContain('Kinds set by scientist');
		fireEvent.click(within(panel).getByRole('button', { name: "Use the entry's kinds" }));
		await waitFor(() => expect(setKinds).toHaveBeenCalledWith('doc-notice', null));
	});
});
