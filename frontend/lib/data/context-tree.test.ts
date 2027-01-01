// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';

import { contextHref, contextTree, linkedFile } from './context-tree';

describe('the context tree', () => {
	it('nests the files by folder, context before views, folders before files', () => {
		const tree = contextTree([
			{ path: 'views/tables/sales_orders.md', size: 1 },
			{ path: 'views/index.md', size: 1 },
			{ path: 'context/policies/_documents.md', size: 1 },
			{ path: 'context/AGENTS.md', size: 1 },
			{ path: 'views/terms.md', size: 1 },
		]);

		expect(tree.map((folder) => folder.path)).toEqual(['context', 'views']);
		const [context, views] = tree;
		expect(context.folders.map((folder) => folder.path)).toEqual(['context/policies']);
		expect(context.files.map((file) => file.path)).toEqual(['context/AGENTS.md']);
		expect(views.folders.map((folder) => folder.path)).toEqual(['views/tables']);
		expect(views.files.map((file) => file.path)).toEqual(['views/index.md', 'views/terms.md']);
	});

	it.each([
		['views/index.md', 'terms.md', 'views/terms.md'],
		['views/index.md', 'tables/sales_orders.md#columns', 'views/tables/sales_orders.md'],
		['views/tables/sales_orders.md', '../index.md', 'views/index.md'],
		[
			'views/tables/sales_orders.md',
			'./sales_order_lines.md',
			'views/tables/sales_order_lines.md',
		],
		['views/index.md', '../../outside.md', null],
		['views/index.md', 'https://example.com/a.md', null],
		['views/index.md', '/views/index.md', null],
		['views/index.md', '#top', null],
	])('resolves a link in %s to %s as %s', (from, href, expected) => {
		expect(linkedFile(from, href)).toBe(expected);
	});

	it('names the open file in the view link', () => {
		expect(contextHref()).toBe('/data?view=context');
		expect(contextHref('views/tables/a b.md')).toBe(
			'/data?view=context&file=views%2Ftables%2Fa%20b.md',
		);
	});
});
