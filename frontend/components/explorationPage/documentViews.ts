// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { ExplorationLayer } from '@/enums/exploration';
import type { DocumentGraph, DocumentProcess } from '@/types/documents';
import type { ExplorationGraph, ExplorationNode } from '@/types/exploration';
import type { NodeType } from './graph/nodeTypeColors';

/**
 * The views of what documents state that are offered. Both when `editable`,
 * documents or not, so that a view with nothing in it yet still has its
 * Commands panel. Otherwise those with something to show: none without
 * documents, the Taxonomy view when they state an `IS_A` or `PART_OF`, the
 * Processes view when they state a process.
 */
export const documentViews = (
	graph: DocumentGraph | null,
	processes: DocumentProcess[],
	editable: boolean,
): ExplorationLayer[] => {
	if (editable) return [ExplorationLayer.Taxonomy, ExplorationLayer.Processes];
	if (graph == null) return [];
	const views: ExplorationLayer[] = [];
	if (graph.links.some((link) => link.kind === 'IS_A' || link.kind === 'PART_OF')) {
		views.push(ExplorationLayer.Taxonomy);
	}
	if (processes.length > 0) views.push(ExplorationLayer.Processes);
	return views;
};

/**
 * What a Term on the Semantic layer is: in the organisation's glossary (a
 * document made it, or a person edited or certified it), or one from data
 * that stands for a table.
 */
export enum TermSource {
	Glossary = 'glossary',
	Data = 'data',
}

export const nodeKind = (node: ExplorationNode): NodeType =>
	node.layer === ExplorationLayer.Data ? 'table' : node.nodeType;

export const termSource = (node: ExplorationNode): TermSource | null => {
	if (node.layer !== ExplorationLayer.Semantic || node.nodeType !== 'term') return null;
	return node.glossary === true || node.source === 'document'
		? TermSource.Glossary
		: TermSource.Data;
};

/** The nodes the legend's filters hide: by kind, and Terms by where they come from. */
export const hiddenNodeIds = (
	graph: ExplorationGraph,
	hiddenKinds: ReadonlySet<NodeType>,
	hiddenSources: ReadonlySet<TermSource>,
): Set<string> =>
	new Set(
		graph.nodes
			.filter((node) => {
				const source = termSource(node);
				return (
					hiddenKinds.has(nodeKind(node)) || (source != null && hiddenSources.has(source))
				);
			})
			.map((node) => node.id),
	);
