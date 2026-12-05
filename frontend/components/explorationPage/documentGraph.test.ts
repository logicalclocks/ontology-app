// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';

import { ExplorationLayer } from '@/enums/exploration';
import { link, node } from '@/test/documents';
import type { ExplorationGraph } from '@/types/exploration';
import { documentViews, hiddenNodeIds, TermSource } from './documentViews';
import { mergeDocumentGraph, statementLabel } from './ExplorationSemantic';

const customer = node('t-customer', 'Term', 'Customer', { source: 'semantic' });
const salesOrder = node('t-order', 'Term', 'Sales order', { source: 'semantic' });
const corporate = node('t-corporate', 'Term', 'Corporate customer');
const salesperson = node('r-salesperson', 'Role', 'Salesperson');
const rule = node(
	'b-cancelled',
	'BusinessRule',
	'An order with status Cancelled is left out of revenue.',
);
const guide = node('d-guide', 'Document', 'wwi_order_guide.docx', {
	text: 'Resources/wwi/wwi_order_guide.docx',
});

const semantic: ExplorationGraph = {
	nodes: [
		{
			id: customer.id,
			name: 'Customer',
			description: 'Generated.',
			synonyms: [],
			layer: ExplorationLayer.Semantic,
			nodeType: 'term',
			relationshipCount: 1,
			columnAttributesCount: 2,
		},
		{
			id: salesOrder.id,
			name: 'Sales order',
			description: null,
			synonyms: [],
			layer: ExplorationLayer.Semantic,
			nodeType: 'term',
			relationshipCount: 1,
			columnAttributesCount: 0,
			glossary: true,
		},
	],
	links: [{ source: customer.id, target: salesOrder.id, relationshipTypes: ['REPRESENTS'] }],
};

const documents = {
	nodes: [customer, salesOrder, corporate, salesperson, rule, guide],
	links: [
		link('IS_A', corporate, customer),
		link('RELATED_TO', customer, salesOrder, { name: 'places', cardinality: 'one to many' }),
		link('ABOUT', rule, salesOrder),
		link('CITES', corporate, guide),
		link('CITES', rule, guide),
	],
};

describe('the documents drawn into the Semantic layer', () => {
	it('adds their Terms, marked as from documents, and their roles, rules and documents', () => {
		const merged = mergeDocumentGraph(semantic, documents);
		const byId = new Map(merged.nodes.map((n) => [n.id, n]));

		const added = byId.get(corporate.id);
		expect(added).toMatchObject({ nodeType: 'term', source: 'document' });
		expect(byId.get(customer.id)).toMatchObject({
			nodeType: 'term',
			source: 'semantic',
			description: 'Generated.',
			columnAttributesCount: 2,
		});
		expect(byId.get(salesperson.id)?.nodeType).toBe('role');
		expect(byId.get(rule.id)?.nodeType).toBe('businessRule');
		expect(byId.get(guide.id)?.nodeType).toBe('document');
	});

	it('labels a stated edge and lets it take the place of a shared-table edge', () => {
		const merged = mergeDocumentGraph(semantic, documents);
		const between = merged.links.filter(
			(l) =>
				[l.source, l.target].includes(customer.id) &&
				[l.source, l.target].includes(salesOrder.id),
		);
		expect(between).toHaveLength(1);
		expect(between[0].label).toBe('places 1:n');
		expect(between[0].statements?.map((s) => s.kind)).toEqual(['RELATED_TO']);
		const cites = merged.links.filter((l) => l.cites);
		expect(cites.map((l) => l.source).sort()).toEqual([rule.id, corporate.id].sort());
		expect(cites.every((l) => l.statements == null)).toBe(true);
	});

	it('leaves the graph as it is without documents', () => {
		expect(mergeDocumentGraph(semantic, null)).toBe(semantic);
		expect(mergeDocumentGraph(semantic, { nodes: [], links: [] })).toBe(semantic);
	});

	it('names each stated relationship', () => {
		expect(statementLabel(link('IS_A', corporate, customer))).toBe('is a');
		expect(statementLabel(link('PART_OF', corporate, customer))).toBe('part of');
		expect(
			statementLabel(
				link('RELATED_TO', customer, salesOrder, {
					name: 'is invoiced by',
					cardinality: 'one to one',
				}),
			),
		).toBe('is invoiced by 1:1');
		expect(
			statementLabel(link('RELATED_TO', customer, salesOrder, { cardinality: 'a few' })),
		).toBe('related to (a few)');
	});

	it('hides nodes by kind, and Terms by whether the glossary has them', () => {
		const merged = mergeDocumentGraph(semantic, documents);
		expect(hiddenNodeIds(merged, new Set(['role', 'document']), new Set())).toEqual(
			new Set([salesperson.id, guide.id]),
		);
		expect(hiddenNodeIds(merged, new Set(), new Set([TermSource.Glossary]))).toEqual(
			new Set([corporate.id, salesOrder.id]),
		);
		expect(hiddenNodeIds(merged, new Set(), new Set([TermSource.Data]))).toEqual(
			new Set([customer.id]),
		);
	});
});

describe('the views offered', () => {
	const noHierarchy = { nodes: [customer, salesOrder], links: documents.links.slice(1, 2) };

	it('offers none without documents, and only those with something to show', () => {
		expect(documentViews(null, [], false)).toEqual([]);
		const glossaryOnly = {
			nodes: [corporate, customer],
			links: [link('IS_A', corporate, customer)],
		};
		expect(documentViews(glossaryOnly, [], false)).toEqual([ExplorationLayer.Taxonomy]);
		expect(documentViews(noHierarchy, [], false)).toEqual([]);
	});

	it('offers both to a member who may edit the catalog, documents or not', () => {
		const both = [ExplorationLayer.Taxonomy, ExplorationLayer.Processes];
		expect(documentViews(null, [], true)).toEqual(both);
		expect(documentViews(noHierarchy, [], true)).toEqual(both);
	});
});
