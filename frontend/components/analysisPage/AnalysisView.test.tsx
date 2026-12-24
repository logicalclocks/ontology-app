// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { analyses } from '@/api/analyses';
import { commandsApi } from '@/api/commands';
import { Notifier } from '@/common/notifier';
import { AnalysisBulkAction, AnalysisState, SuggestionPublication } from '@/enums/analysis';
import { Permission } from '@/enums/auth';
import { CommandState, CommandTab } from '@/enums/commands';
import { ADMIN, EDITOR, READER, renderWithMe } from '@/test/renderWithMe';
import type { Me } from '@/types/auth';
import type { CustomAnalysis } from '@/types/analysis';
import type { CommandHistoryEntry } from '@/types/commands';
import { AnalysisView } from './AnalysisView';
import { PUBLICATION_MESSAGE } from './SuggestionDetails';

const question = (
	id: string,
	name: string,
	state: AnalysisState = AnalysisState.Suggested,
): CustomAnalysis => ({
	id,
	name,
	description: `Why ${name} matters to the order desk.`,
	state,
	structured_query: {
		database: 'wwi_orders',
		name: id.replace('-', '_'),
		question: name,
		table: 'sales_orders',
		metrics: ['order_count'],
		group_by: ['customer.city.name'],
		where: [],
		order_by: [],
		limit: null,
		sql: `SELECT AGG(order_count) AS order_count FROM sales_orders -- ${id}`,
		why: null,
		source: 'model',
		model: 'm',
	},
});

const BACKORDERS = question('q-backorders', 'Backorders by city');
const PICKS = question('q-picks', 'Pick waves by week');

const page = (rows: CustomAnalysis[], total = rows.length) => ({
	data: rows,
	count: rows.length,
	total,
});

const thread = (...entries: CommandHistoryEntry[]) => ({
	data: entries,
	count: entries.length,
	total: entries.length,
});

let scrolled: Element[] = [];

beforeEach(() => {
	vi.spyOn(commandsApi, 'history').mockResolvedValue(thread());
	scrolled = [];
	Element.prototype.scrollIntoView = function (this: Element) {
		scrolled.push(this);
	};
	vi.stubGlobal(
		'IntersectionObserver',
		class {
			observe() {}
			unobserve() {}
			disconnect() {}
		},
	);
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
});

const renderAnalysis = (path = '/analysis', me: Me = EDITOR) =>
	renderWithMe(
		<>
			<AnalysisView />
			<Notifier />
		</>,
		me,
		path,
	);

const rows = () => screen.findByRole('list', { name: 'Questions' });
const row = (name: string) => screen.getByText(name).closest('li') as HTMLElement;

describe('the Analysis page', () => {
	it('lists the questions compact by default and as cards behind the Detailed switch', async () => {
		vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		renderAnalysis();

		const list = await rows();
		expect(within(list).getAllByRole('listitem')).toHaveLength(2);
		expect(row('Backorders by city').textContent).toContain(
			'Why Backorders by city matters to the order desk.',
		);
		expect(row('Backorders by city').textContent).toContain('wwi_orders');
		expect(row('Backorders by city').textContent).toContain('Suggested');
		expect(screen.queryByText(/Semantic layer query/)).toBeNull();
		const detailed = screen.getByRole('switch', { name: 'Detailed' });
		expect(detailed.getAttribute('aria-checked')).toBe('false');

		fireEvent.click(detailed);

		expect(screen.queryByRole('list', { name: 'Questions' })).toBeNull();
		expect(screen.getAllByText(/Semantic layer query/)).toHaveLength(2);
		expect(screen.getByRole('button', { name: 'Actions for Pick waves by week' })).toBeTruthy();
	});

	it("opens a question's query from its name", async () => {
		vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		renderAnalysis();
		await rows();

		const name = screen.getByRole('button', { name: 'Pick waves by week' });
		fireEvent.click(name);

		expect(name.getAttribute('aria-expanded')).toBe('true');
		const opened = within(row('Pick waves by week'));
		expect(opened.getByText(/Semantic layer query/)).toBeTruthy();
		expect(opened.getByText('Table').nextElementSibling?.textContent).toBe('sales_orders');
		expect(opened.getByText('MetricFlow SQL')).toBeTruthy();
		expect(row('Pick waves by week').textContent).toContain('FROM sales_orders -- q-picks');
		expect(opened.getByText('Grouped by').nextElementSibling?.textContent).toBe(
			'customer.city.name',
		);
	});

	it('certifies every question selected in one request and shows them certified in place', async () => {
		const list = vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		const bulk = vi.spyOn(analyses, 'bulk').mockResolvedValue({
			data: {
				done: [
					{ ...BACKORDERS, state: AnalysisState.Certified },
					{ ...PICKS, state: AnalysisState.Certified },
				],
				skipped: [],
				publication: SuggestionPublication.Started,
			},
		});
		renderAnalysis();
		await rows();
		expect(screen.queryByRole('button', { name: 'Certify' })).toBeNull();

		fireEvent.click(screen.getByRole('checkbox', { name: 'Select every question loaded' }));
		expect(screen.getByText('2 selected')).toBeTruthy();
		fireEvent.click(screen.getByRole('button', { name: 'Certify' }));

		await waitFor(() =>
			expect(bulk).toHaveBeenCalledWith(AnalysisBulkAction.Certify, [
				'q-backorders',
				'q-picks',
			]),
		);
		expect(await screen.findByText('2 questions certified')).toBeTruthy();
		expect(screen.getByText(PUBLICATION_MESSAGE[SuggestionPublication.Started])).toBeTruthy();
		expect(row('Backorders by city').textContent).toContain('Certified');
		expect(row('Pick waves by week').textContent).toContain('Certified');
		expect(screen.getByText('2 questions loaded')).toBeTruthy();
		expect(list).toHaveBeenCalledTimes(1);
	});

	it('asks before rejecting, drops the rejected rows and keeps the others selected with the reason', async () => {
		vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		const bulk = vi.spyOn(analyses, 'bulk').mockResolvedValue({
			data: {
				done: [{ ...BACKORDERS, state: AnalysisState.Rejected }],
				skipped: [{ id: 'q-picks', reason: 'No such suggested question.' }],
				publication: SuggestionPublication.JobActive,
			},
		});
		renderAnalysis();
		await rows();

		fireEvent.click(screen.getByRole('checkbox', { name: 'Select Backorders by city' }));
		fireEvent.click(screen.getByRole('checkbox', { name: 'Select Pick waves by week' }));
		fireEvent.click(screen.getByRole('button', { name: 'Reject' }));
		const dialog = await screen.findByRole('dialog');
		expect(dialog.textContent).toContain('Reject 2 questions?');
		expect(bulk).not.toHaveBeenCalled();
		fireEvent.click(within(dialog).getByRole('button', { name: 'Reject' }));

		await waitFor(() => expect(screen.queryByText('Backorders by city')).toBeNull());
		expect(bulk).toHaveBeenCalledWith(AnalysisBulkAction.Reject, ['q-backorders', 'q-picks']);
		expect(row('Pick waves by week').textContent).toContain('No such suggested question.');
		expect(
			(
				screen.getByRole('checkbox', {
					name: 'Select Pick waves by week',
				}) as HTMLInputElement
			).checked,
		).toBe(true);
		expect(screen.getByText('1 selected')).toBeTruthy();
		expect(await screen.findByText('1 question rejected')).toBeTruthy();
	});

	it('keeps every question selected, with the reason, when the request fails', async () => {
		vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		const busy = 'The ontology is being updated by compile: try again in 30 s';
		vi.spyOn(analyses, 'bulk').mockResolvedValue({
			error: true,
			message: busy,
		} as Awaited<ReturnType<typeof analyses.bulk>>);
		renderAnalysis();
		await rows();

		fireEvent.click(screen.getByRole('checkbox', { name: 'Select every question loaded' }));
		fireEvent.click(screen.getByRole('button', { name: 'Certify' }));

		expect(await screen.findByText('0 questions certified')).toBeTruthy();
		expect(within(row('Backorders by city')).getByText(busy)).toBeTruthy();
		expect(within(row('Pick waves by week')).getByText(busy)).toBeTruthy();
		expect(screen.getByText('2 selected')).toBeTruthy();
		expect(row('Backorders by city').textContent).toContain('Suggested');
	});

	it('drops a question rejected from its card without reading the list again', async () => {
		const list = vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		vi.spyOn(analyses, 'reject').mockResolvedValue({
			data: {
				analysis: { ...BACKORDERS, state: AnalysisState.Rejected },
				publication: SuggestionPublication.Started,
			},
		});
		renderAnalysis();
		await rows();
		fireEvent.click(screen.getByRole('switch', { name: 'Detailed' }));

		fireEvent.click(screen.getByRole('button', { name: 'Actions for Backorders by city' }));
		fireEvent.click(screen.getByRole('button', { name: 'Reject' }));

		await waitFor(() => expect(screen.queryByText('Backorders by city')).toBeNull());
		expect(screen.getByText('Pick waves by week')).toBeTruthy();
		expect(await screen.findByText('Rejected')).toBeTruthy();
		expect(list).toHaveBeenCalledTimes(1);
	});

	it('gives a member who may not certify the rows without checkboxes or the bar', async () => {
		vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		renderAnalysis('/analysis', READER);

		await rows();
		expect(screen.queryByRole('checkbox')).toBeNull();
		expect(screen.queryByRole('button', { name: 'Certify' })).toBeNull();
	});

	it('reads on to a focused question and marks it in the compact list', async () => {
		const first = Array.from({ length: 10 }, (_, n) => question(`q-${n}`, `Question ${n}`));
		const list = vi
			.spyOn(analyses, 'list')
			.mockImplementation(async (params) =>
				params?.skip ? page([PICKS], 11) : page(first, 11),
			);
		renderAnalysis('/analysis?focus=q-picks');

		await waitFor(() => expect(row('Pick waves by week')).toBeTruthy());
		const focused = row('Pick waves by week');
		expect(focused.getAttribute('aria-current')).toBe('true');
		expect(row('Question 0').getAttribute('aria-current')).toBeNull();
		await waitFor(() => expect(scrolled).toContain(focused));
		expect(list.mock.calls.at(-1)?.[0]?.skip).toBe(10);
	});
});

describe('the commands of the Analysis page', () => {
	const PROPOSED: CommandHistoryEntry = {
		id: 'e-certify',
		tab: CommandTab.Analysis,
		command: 'certify Backorders by city',
		answer: '1 change, 1 object: Apply to make it.',
		operations: [{ op: 'certify', summary: 'Certify Backorders by city', count: 1 }],
		count: 1,
		preview: 'preview-1',
		state: CommandState.Proposed,
		generation: null,
		done: [],
		skipped: [],
		reason: null,
		created_at: '2026-12-05T10:00:00+00:00',
		decided_at: null,
	};
	const APPLIED: CommandHistoryEntry = {
		...PROPOSED,
		preview: null,
		state: CommandState.Applied,
		generation: 7,
		done: ['Certify Backorders by city'],
		decided_at: '2026-12-05T10:01:00+00:00',
	};

	const applyIt = async () => {
		const preview = await screen.findByRole('region', { name: 'Preview' });
		fireEvent.click(within(preview).getByRole('button', { name: 'Apply' }));
	};

	it.each([
		['a Data owner', ADMIN],
		['a member who may manage the questions', EDITOR],
	])('are beside the list for %s', async (_who, me) => {
		vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		renderAnalysis('/analysis', me);

		expect(await screen.findByRole('complementary', { name: 'Commands' })).toBeTruthy();
		expect(await screen.findByText('Applies to Analysis')).toBeTruthy();
		expect(commandsApi.history).toHaveBeenCalledWith(CommandTab.Analysis, { limit: 50 });
		expect(await rows()).toBeTruthy();
	});

	it.each([
		['a reader', READER],
		[
			'a member who may edit the catalog and not manage the questions',
			{
				...EDITOR,
				permissions: EDITOR.permissions.filter(
					(permission) => permission !== Permission.AnalysisManage,
				),
			},
		],
	])('are not there for %s', async (_who, me) => {
		vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		renderAnalysis('/analysis', me);

		await rows();
		expect(screen.queryByRole('complementary', { name: 'Commands' })).toBeNull();
		expect(screen.queryByRole('button', { name: 'Show commands' })).toBeNull();
		expect(commandsApi.history).not.toHaveBeenCalled();
	});

	it('read the list again once one is applied, and show it as it now stands', async () => {
		const list = vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		const read = vi.spyOn(commandsApi, 'history').mockResolvedValue(thread(PROPOSED));
		const apply = vi.spyOn(commandsApi, 'apply').mockImplementation(async () => {
			read.mockResolvedValue(thread(APPLIED));
			list.mockResolvedValue(
				page([{ ...BACKORDERS, state: AnalysisState.Certified }, PICKS]),
			);
			return { data: { done: APPLIED.done, skipped: [] } };
		});
		renderAnalysis();
		await rows();
		expect(row('Backorders by city').textContent).toContain('Suggested');
		expect(list).toHaveBeenCalledTimes(1);

		await applyIt();

		await waitFor(() => expect(list).toHaveBeenCalledTimes(2));
		expect(apply).toHaveBeenCalledWith(CommandTab.Analysis, 'preview-1');
		await waitFor(() => expect(row('Backorders by city').textContent).toContain('Certified'));
		expect(row('Pick waves by week').textContent).toContain('Suggested');
	});

	it('leave the list as it is when the apply fails', async () => {
		const list = vi.spyOn(analyses, 'list').mockResolvedValue(page([BACKORDERS, PICKS]));
		vi.spyOn(commandsApi, 'history').mockResolvedValue(thread(PROPOSED));
		vi.spyOn(commandsApi, 'apply').mockResolvedValue({
			error: true,
			status: 409,
			message: 'Backorders by city changed since the preview, or is gone: ask again',
		} as Awaited<ReturnType<typeof commandsApi.apply>>);
		renderAnalysis();
		await rows();

		await applyIt();

		expect(await screen.findByRole('alert')).toBeTruthy();
		expect(list).toHaveBeenCalledTimes(1);
	});
});
