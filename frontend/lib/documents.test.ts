// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';

import { item } from '@/test/documents';
import { DocumentClass } from '@/enums/documents';
import {
	classOf,
	itemTitle,
	kindsOf,
	passagePlace,
	selectionWarning,
	statementText,
	synonymsText,
} from './documents';

const rule = { kind: 'BusinessRule', id: 'b1', name: 'Unit prices are stored in US cents.' };
const column = { kind: 'Column', id: 'c1', name: 'unit_price' };

describe('how statements of documents read', () => {
	it('says where in its file a passage is', () => {
		expect(passagePlace({ page: 2 })).toBe('page 2');
		expect(passagePlace({ heading: 'Handbook > 1. Glossary' })).toBe('Handbook > 1. Glossary');
		expect(passagePlace({ sheet: 'Order status', cell_range: 'A2:D4' })).toBe(
			'sheet Order status, cells A2:D4',
		);
		expect(passagePlace({})).toBe('');
	});

	it('reads a relationship as a sentence', () => {
		expect(itemTitle(item({ kind: 'ABOUT', source: rule, target: column }))).toBe(
			'Unit prices are stored in US cents, about unit_price',
		);
		expect(
			itemTitle(
				item({
					kind: 'RELATED_TO',
					name: 'places',
					source: { kind: 'Term', id: 't1', name: 'Customer' },
					target: { kind: 'Term', id: 't2', name: 'Sales order' },
				}),
			),
		).toBe('Customer places Sales order');
		expect(statementText('IS_A', 'Backorder IS_A Order line')).toBe(
			'Backorder is a kind of Order line',
		);
		expect(statementText('Term', 'Backorder')).toBe('Term Backorder');
	});

	it('marks the synonyms that are translations with their language', () => {
		expect(synonymsText({ synonyms: ['client', 'kund'], languages: { kund: 'sv' } })).toBe(
			'client, kund (sv)',
		);
	});
});

describe('what a member says a file is, and the warning of a large selection', () => {
	it('maps the four choices to the kinds an entry takes and back', () => {
		expect(kindsOf(DocumentClass.Both)).toEqual(['glossary', 'guide']);
		expect(kindsOf(DocumentClass.Other)).toEqual(['other']);
		expect(classOf(['guide', 'glossary'])).toBe(DocumentClass.Both);
		expect(classOf(['glossary'])).toBe(DocumentClass.Glossary);
		expect(classOf(['other', 'guide'])).toBeNull();
		expect(classOf([])).toBeNull();
	});

	it('warns above 200 files or 5,000 passages, and names OpenSearch above 2,000 or 30,000', () => {
		expect(selectionWarning(200, 5_000)).toBeNull();
		const files = selectionWarning(340, 6_100);
		expect(files?.strong).toBe(false);
		expect(files?.text).toBe(
			'These 340 files make about 6,100 passages: on CPU, the first documents run embeds them in about 68 minutes, and extraction reads about 200 sections a run, so their terms and processes reach the ontology over about 6 runs. Their passages are searchable after the first run.',
		);
		expect(selectionWarning(12, 5_001)?.strong).toBe(false);
		const strong = selectionWarning(2_001, 100);
		expect(strong?.strong).toBe(true);
		expect(strong?.text).toContain("Passages live in the cluster's OpenSearch");
		expect(selectionWarning(10, 30_001)?.strong).toBe(true);
	});
});
