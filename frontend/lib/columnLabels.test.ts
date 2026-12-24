// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';

import { labelKpis, labelOf } from './columnLabels';

describe('labelOf', () => {
	it('names a column the labels do not label by its own name, whatever the name', () => {
		const labels = { order_count: 'Order count' };

		expect(labelOf(labels, 'order_count')).toBe('Order count');
		expect(labelOf(labels, 'status')).toBe('status');
		expect(labelOf(labels, 'constructor')).toBe('constructor');
		expect(labelOf(labels, 'toString')).toBe('toString');
		expect(labelKpis([{ label: 'constructor', value: '3' }], labels)).toEqual([
			{ label: 'constructor', value: '3' },
		]);
	});
});
