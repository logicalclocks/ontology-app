// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { renderInRouter } from '@/test/renderWithMe';
import { commandsApi } from '@/api/commands';
import { ReviewState } from '@/enums/documents';
import { item } from '@/test/documents';
import type {
	DocumentItem,
	DocumentProcess,
	DocumentProcessActor,
	DocumentProcessStep,
} from '@/types/documents';
import {
	COL_W,
	LANE_H,
	LANE_HEADER_W,
	processGroups,
	processLayout,
	ProcessesView,
} from './ProcessesView';

const actor = (kind: 'PERFORMS' | 'USES', id: string, name: string): DocumentProcessActor => ({
	id,
	name,
	state: ReviewState.Extracted,
	via: item({ kind, id: `${kind}-${id}`, name: null, text: null, synonyms: [] }),
});

const step = (
	position: number,
	text: string,
	role: [string, string] | null,
	systems: [string, string][],
): DocumentProcessStep => ({
	id: `s${position}`,
	position,
	text,
	state: ReviewState.Extracted,
	item: item({ kind: 'Step', id: `s${position}`, name: text, text: null, synonyms: [] }),
	roles: role ? [actor('PERFORMS', ...role)] : [],
	systems: systems.map((system) => actor('USES', ...system)),
});

// The wwi order guide's first process.
const taking: DocumentProcess = {
	id: 'p-taking',
	name: 'Taking a sales order',
	state: ReviewState.Certified,
	documents: ['d-guide'],
	item: item({
		kind: 'Process',
		id: 'p-taking',
		name: 'Taking a sales order',
		text: null,
		state: ReviewState.Certified,
	}),
	steps: [
		step(
			2,
			'The order system checks the credit limit.',
			['r-credit', 'Credit controller'],
			[['y-order', 'Order system']],
		),
		step(
			1,
			'The salesperson records the order.',
			['r-sales', 'Salesperson'],
			[['y-order', 'Order system']],
		),
		step(
			3,
			'The salesperson adds an order line.',
			['r-sales', 'Salesperson'],
			[['y-order', 'Order system']],
		),
		step(4, 'The goods are picked.', null, [['y-wms', 'Warehouse management system']]),
	],
};

const rule = (id: string, name: string, documents: string[]) =>
	item({ kind: 'BusinessRule', id, name, text: null, documents });

const cancelled = rule('b-1', 'An order with status Cancelled is left out of revenue.', [
	'd-guide',
]);

// The command panel a member who may decide is given reads the history.
beforeEach(() => {
	vi.spyOn(commandsApi, 'history').mockResolvedValue({ data: [], count: 0, total: 0 });
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('the process layout', () => {
	it('puts each step in its role lane and its own column, in order', () => {
		const layout = processLayout(taking);
		expect(layout.lanes.map((lane) => lane.name)).toEqual([
			'Salesperson',
			'Credit controller',
			'No role',
		]);
		expect(layout.steps.map(({ step: s, lane }) => [s.position, lane])).toEqual([
			[1, 0],
			[2, 1],
			[3, 0],
			[4, 2],
		]);
		const xs = layout.steps.map(({ x }) => x);
		xs.slice(1).forEach((x, index) => expect(x - xs[index]).toBe(COL_W));
		expect(layout.height).toBe(3 * LANE_H);
	});

	it('draws an arrow from each step to the following one when no step carries next, turning between columns across lanes', () => {
		const { arrows, steps } = processLayout(taking);
		expect(arrows).toHaveLength(3);
		expect(arrows[0]).toMatch(/^M \S+ \S+ H \S+ V \S+ H \S+$/);
		const sameLane = processLayout({ ...taking, steps: [taking.steps[1], taking.steps[2]] });
		expect(sameLane.arrows[0]).toMatch(/^M \S+ \S+ H \S+$/);
		expect(steps[0].y).toBe(steps[2].y);
	});

	it('draws a forward arrow only for a NEXT to the following step', () => {
		const [first, second, third, fourth] = [...taking.steps].sort(
			(a, b) => a.position - b.position,
		);
		const positional = processLayout(taking).arrows;
		const { arrows } = processLayout({
			...taking,
			steps: [
				{ ...first, next: [second.id] },
				{ ...second, next: [] },
				{ ...third, next: [fourth.id] },
				{ ...fourth, next: [] },
			],
		});
		expect(arrows).toEqual([positional[0], positional[2]]);
	});

	it('arches a NEXT that loops back or skips a step above the steps, and no other', () => {
		const [first, second, third, fourth] = [...taking.steps].sort(
			(a, b) => a.position - b.position,
		);
		const { jumps } = processLayout({
			...taking,
			steps: [
				{ ...first, next: [second.id] },
				{ ...second, next: [third.id] },
				third,
				{ ...fourth, next: [second.id] },
			],
		});
		expect(jumps).toHaveLength(1);
		expect(jumps[0]).toMatch(/^M \S+ \S+ C \S+ \S+ \S+ \S+ \S+ \S+$/);
		expect(processLayout(taking).jumps).toEqual([]);
	});
});

describe('the process groups', () => {
	it("groups processes by their documents, each with those documents' rules", () => {
		const handbook = { ...taking, id: 'p-close', documents: ['d-handbook'] };
		const both = { ...taking, id: 'p-both', documents: ['d-handbook', 'd-guide'] };
		const shared = rule('b-3', 'Prices are in cents.', ['d-guide', 'd-handbook']);
		const groups = processGroups([taking, handbook, both], [cancelled, shared]);
		expect(
			groups.map((group) => [
				group.documents,
				group.processes.map((p) => p.id),
				group.rules.map((r) => r.id),
			]),
		).toEqual([
			[['d-guide'], ['p-taking'], ['b-1', 'b-3']],
			[['d-handbook'], ['p-close'], ['b-3']],
			[['d-guide', 'd-handbook'], ['p-both'], ['b-1', 'b-3']],
		]);
	});
});

describe('the Processes view', () => {
	it('shows each process with its steps, systems and rules, read-only for a member', () => {
		renderInRouter(
			<ProcessesView
				processes={[taking]}
				rules={[cancelled]}
				graph={null}
				resolve={(found) => found}
				canDecide={false}
				onDecided={vi.fn()}
			/>,
		);
		const process = screen.getByRole('region', { name: 'Process Taking a sales order' });
		expect(process.textContent).toContain('Certified');
		expect(
			within(process).getAllByRole('button', { name: 'Order system Extracted' }),
		).toHaveLength(3);
		expect(screen.getByRole('list', { name: 'Business rules' }).textContent).toContain(
			'An order with status Cancelled is left out of revenue.',
		);
		fireEvent.click(within(process).getByRole('button', { name: /The order system checks/ }));
		const card = screen.getByRole('region', { name: 'Step Taking a sales order, step 2' });
		expect(card.textContent).toContain('The order system checks the credit limit.');
		expect(within(card).queryByRole('button', { name: /^Certify/ })).toBeNull();
	});

	it('marks each step, role and system as certified, to review or rejected', () => {
		const decided: Record<string, ReviewState> = {
			s1: ReviewState.Certified,
			s3: ReviewState.Rejected,
		};
		renderInRouter(
			<ProcessesView
				processes={[taking]}
				rules={[cancelled]}
				graph={null}
				resolve={(found) => ({ ...found, state: decided[found.id] ?? found.state })}
				canDecide={false}
				onDecided={vi.fn()}
			/>,
		);
		const process = screen.getByRole('region', { name: 'Process Taking a sales order' });
		const card = (text: RegExp) =>
			within(process).getByRole('button', { name: text }).parentElement as HTMLElement;
		const first = card(/The salesperson records/);
		expect(within(first).getByRole('img', { name: 'Certified' })).toBeTruthy();
		expect(first.className).not.toMatch(/border-dashed|border-dotted/);
		expect(first.className).toContain('border-input');
		const second = card(/The order system checks/);
		expect(within(second).getAllByRole('img', { name: 'Extracted' })).toHaveLength(2);
		expect(second.className).toContain('border-dashed border-warning');
		const third = card(/The salesperson adds/);
		expect(within(third).getByRole('img', { name: 'Rejected' })).toBeTruthy();
		expect(third.className).toContain('border-dotted');
		const lane = within(process).getByRole('button', { name: 'Credit controller' });
		expect(
			within(lane.parentElement as HTMLElement).getByRole('img', { name: 'Extracted' }),
		).toBeTruthy();
		expect(screen.getByRole('list', { name: 'Review state' })).toBeTruthy();
	});

	it('gives an owner certify and reject, and shows the decision at once', () => {
		const resolve = (found: typeof taking.item) =>
			found.id === 's1' ? { ...found, state: ReviewState.Rejected } : found;
		renderInRouter(
			<ProcessesView
				processes={[taking]}
				rules={[cancelled]}
				graph={null}
				resolve={resolve}
				canDecide
				onDecided={vi.fn()}
			/>,
		);
		fireEvent.click(screen.getByRole('button', { name: /The order system checks/ }));
		expect(
			screen.getByRole('button', {
				name: 'Certify The order system checks the credit limit.',
			}),
		).toBeTruthy();
		const first = screen.getByRole('button', { name: /The salesperson records/ });
		expect(first.querySelector('.line-through')).not.toBeNull();
	});

	it("lists a document's rules once for all of its processes", () => {
		const returning: DocumentProcess = {
			...taking,
			id: 'p-return',
			name: 'Handling a return',
			item: { ...taking.item, id: 'p-return', name: 'Handling a return' },
		};
		const closing: DocumentProcess = {
			...taking,
			id: 'p-close',
			name: 'Closing a month',
			documents: ['d-handbook'],
			item: { ...taking.item, id: 'p-close', name: 'Closing a month' },
		};
		const closed = rule('b-2', 'A month is closed on its third working day.', ['d-handbook']);
		renderInRouter(
			<ProcessesView
				processes={[taking, returning, closing]}
				rules={[cancelled, closed]}
				graph={null}
				resolve={(found) => found}
				canDecide={false}
				onDecided={vi.fn()}
			/>,
		);
		const lists = screen.getAllByRole('list', { name: 'Business rules' });
		expect(lists.map((list) => within(list).getAllByRole('listitem').length)).toEqual([1, 1]);
		expect(lists[0].textContent).toContain('Cancelled');
		expect(lists[1].textContent).toContain('third working day');
		expect(screen.getAllByRole('region', { name: /^Process / })).toHaveLength(3);
	});

	it("draws each lane's header as wide as the layout's header column, by its class", () => {
		renderInRouter(
			<ProcessesView
				processes={[taking]}
				rules={[]}
				graph={null}
				resolve={(found) => found}
				canDecide={false}
				onDecided={vi.fn()}
			/>,
		);
		const header = screen.getByText('No role').parentElement as HTMLElement;
		expect(header.getAttribute('style')).toBeNull();
		expect(header.classList).toContain(`w-[${LANE_HEADER_W}px]`);
	});

	it('shows the open statement as the processes read after a command state it', () => {
		const props = {
			rules: [cancelled],
			graph: null,
			resolve: (found: typeof taking.item) => found,
			canDecide: false,
			onDecided: vi.fn(),
		};
		const { rerender } = renderInRouter(<ProcessesView processes={[taking]} {...props} />);
		fireEvent.click(screen.getByRole('button', { name: /The order system checks/ }));

		const renamed: DocumentProcess = {
			...taking,
			name: 'Entering a sales order',
			steps: taking.steps.map((s) =>
				s.id === 's2' ? { ...s, text: 'The order system checks the credit terms.' } : s,
			),
		};
		rerender(<ProcessesView processes={[renamed]} {...props} />);
		const card = screen.getByRole('region', { name: 'Step Entering a sales order, step 2' });
		expect(card.textContent).toContain('The order system checks the credit terms.');

		const without = { ...renamed, steps: renamed.steps.filter((s) => s.id !== 's2') };
		rerender(<ProcessesView processes={[without]} {...props} />);
		expect(screen.queryByRole('region', { name: /^Step / })).toBeNull();
	});

	it('says there is no process yet and where processes come from', () => {
		const props = { processes: [], rules: [], graph: null, resolve: (f: DocumentItem) => f };
		const { container } = renderInRouter(
			<ProcessesView {...props} canDecide onDecided={vi.fn()} />,
		);
		expect(container.querySelectorAll('section')).toHaveLength(0);
		expect(
			screen.getByText(
				'No process yet: the documents job adds the processes your documents describe, and you add and change them in Commands.',
			),
		).toBeTruthy();
		cleanup();

		renderInRouter(<ProcessesView {...props} canDecide={false} onDecided={vi.fn()} />);
		expect(
			screen.getByText(
				'No process yet: the documents job adds the processes your documents describe.',
			),
		).toBeTruthy();
	});
});
