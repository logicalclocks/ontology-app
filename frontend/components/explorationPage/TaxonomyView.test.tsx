// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { renderInRouter } from '@/test/renderWithMe';
import { commandsApi } from '@/api/commands';
import { ReviewState } from '@/enums/documents';
import { link, node } from '@/test/documents';
import type { DocumentGraph, DocumentItem } from '@/types/documents';
import { taxonomyLayout, TaxonomyView } from './TaxonomyView';

const salesOrder = node('t-order', 'Term', 'Sales order', { source: 'semantic' });
const orderLine = node('t-line', 'Term', 'Order line');
const backorder = node('t-back', 'Term', 'Backorder');
const shipment = node('t-ship', 'Term', 'Shipment');
const pickList = node('t-pick', 'Term', 'Pick list');
const product = node('t-product', 'Term', 'Product');

// The wwi shape: Order line is part of Sales order and of Shipment, so it
// and its narrower Backorder hang under both.
const graph: DocumentGraph = {
	nodes: [salesOrder, orderLine, backorder, shipment, pickList, product],
	links: [
		link('PART_OF', orderLine, salesOrder),
		link('IS_A', backorder, orderLine),
		link('PART_OF', pickList, shipment),
		link('PART_OF', orderLine, shipment),
		link('RELATED_TO', product, orderLine, { name: 'appears on', cardinality: 'one to many' }),
	],
};

// The command panel a member who may decide is given reads the history.
beforeEach(() => {
	vi.spyOn(commandsApi, 'history').mockResolvedValue({ data: [], count: 0, total: 0 });
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('the taxonomy layout', () => {
	it('draws a forest with each Term under each of its broader Terms', () => {
		const { boxes } = taxonomyLayout(graph);
		const names = boxes.map((box) => `${'  '.repeat(box.depth)}${box.term.name}`);
		expect(names).toEqual([
			'Sales order',
			'  Order line',
			'    Backorder',
			'Shipment',
			'  Order line',
			'    Backorder',
			'  Pick list',
		]);
		expect(boxes.some((box) => box.term.name === 'Product')).toBe(false);
	});

	it('centres a parent on its children and never crosses a connector', () => {
		const { boxes } = taxonomyLayout(graph);
		const byKey = new Map(boxes.map((box) => [box.key, box]));
		boxes
			.filter((box) => box.parentKey != null)
			.forEach((box) => {
				const parent = byKey.get(box.parentKey as string);
				expect(box.x).toBeGreaterThan(parent?.x ?? Infinity);
			});
		const shipment = boxes.find((box) => box.key === 't-ship');
		const children = boxes.filter((box) => box.parentKey === 't-ship');
		expect(shipment?.y).toBe((children[0].y + children[children.length - 1].y) / 2);
		// Leaves take rows in order, so each subtree's rows are contiguous.
		const leaves = boxes.filter((box) => !boxes.some((other) => other.parentKey === box.key));
		const ys = leaves.map((box) => box.y);
		expect([...ys].sort((a, b) => a - b)).toEqual(ys);
		expect(new Set(ys).size).toBe(ys.length);
	});

	it('cuts a cycle where it would repeat a Term', () => {
		const a = node('a', 'Term', 'A');
		const b = node('b', 'Term', 'B');
		const { boxes } = taxonomyLayout({
			nodes: [a, b],
			links: [link('IS_A', a, b), link('IS_A', b, a)],
		});
		expect(boxes.map((box) => box.term.name)).toEqual(['A', 'B']);
	});
});

describe('the Taxonomy view', () => {
	it('shows the selected Term with its broader, narrower and related Terms', () => {
		renderInRouter(
			<TaxonomyView
				graph={graph}
				resolve={(item) => item}
				canDecide={false}
				onDecided={vi.fn()}
				onOpenTerm={vi.fn()}
			/>,
		);
		const [first] = screen.getAllByRole('button', { name: /^Order line/ });
		fireEvent.click(first);
		const related = screen.getByRole('list', { name: 'Related Terms' });
		const text = related.textContent ?? '';
		expect(text).toContain('part of (broader)Sales order');
		expect(text).toContain('part of (broader)Shipment');
		expect(text).toContain('is a (narrower)Backorder');
		expect(text).toContain('appears on 1:nProduct');
		expect(screen.queryByRole('button', { name: /^Certify/ })).toBeNull();

		fireEvent.click(within(related).getByRole('button', { name: 'Product' }));
		expect(screen.getByRole('heading', { name: 'Product' })).toBeTruthy();
	});

	it('gives an owner certify and reject on the Term and its relationships', () => {
		renderInRouter(
			<TaxonomyView
				graph={graph}
				resolve={(item) => item}
				canDecide
				onDecided={vi.fn()}
				onOpenTerm={vi.fn()}
			/>,
		);
		fireEvent.click(
			screen.getAllByRole('button', { name: 'Backorder Extracted From documents' })[0],
		);
		expect(screen.getByRole('button', { name: 'Certify Backorder' })).toBeTruthy();
		expect(
			screen.getByRole('button', { name: 'Reject Backorder is a kind of Order line' }),
		).toBeTruthy();
	});

	it('marks each Term and relationship as certified, to review or rejected', () => {
		const decided: Record<string, ReviewState> = {
			't-line': ReviewState.Certified,
			't-pick': ReviewState.Rejected,
			'PART_OF-t-line-t-ship': ReviewState.Certified,
			'PART_OF-t-pick-t-ship': ReviewState.Rejected,
		};
		const { container } = renderInRouter(
			<TaxonomyView
				graph={graph}
				resolve={(found) => ({ ...found, state: decided[found.id] ?? found.state })}
				canDecide={false}
				onDecided={vi.fn()}
				onOpenTerm={vi.fn()}
			/>,
		);
		const box = (name: RegExp) => screen.getAllByRole('button', { name })[0];
		const [line] = screen.getAllByRole('button', { name: /^Order line/ });
		expect(within(line).getByRole('img', { name: 'Certified' })).toBeTruthy();
		expect(line.className).not.toMatch(/border-dashed|border-dotted/);
		expect(line.className).toContain('border-(--node-term)');
		const back = box(/^Backorder/);
		expect(within(back).getByRole('img', { name: 'Extracted' })).toBeTruthy();
		expect(back.className).toContain('border-dashed border-warning');
		const pick = box(/^Pick list/);
		expect(within(pick).getByRole('img', { name: 'Rejected' })).toBeTruthy();
		expect(pick.className).toContain('border-dotted');
		// A Term from data is no statement of a document: it has no mark.
		const order = box(/^Sales order/);
		expect(within(order).queryByRole('img')).toBeNull();

		const dashes = [...container.querySelectorAll('svg.pointer-events-none > g > path')].map(
			(path) => path.getAttribute('stroke-dasharray'),
		);
		// Under Sales order: Order line (to review), Backorder (to review);
		// under Shipment: Order line (certified), Backorder, Pick list (rejected).
		expect(dashes).toEqual(['5 4', '5 4', null, '5 4', '2 3']);
		const legend = screen.getByRole('list', { name: 'Review state' });
		expect(legend.textContent).toBe('CertifiedExtracted, to reviewRejected');
	});

	it('says there is no IS_A or PART_OF yet, and where to ask for one when the member may', () => {
		const props = {
			graph: { nodes: [salesOrder], links: [] },
			resolve: (found: DocumentItem) => found,
			onDecided: vi.fn(),
			onOpenTerm: vi.fn(),
		};
		renderInRouter(<TaxonomyView {...props} canDecide />);
		expect(
			screen.getByText(
				'No IS_A or PART_OF yet: ask in Commands, such as Backorder is a kind of Order line.',
			),
		).toBeTruthy();
		expect(screen.queryByRole('button', { name: /^Sales order/ })).toBeNull();
		cleanup();

		renderInRouter(<TaxonomyView {...props} canDecide={false} />);
		expect(screen.getByText('No IS_A or PART_OF yet.')).toBeTruthy();
		expect(screen.queryByRole('complementary', { name: 'Commands' })).toBeNull();
	});
});
