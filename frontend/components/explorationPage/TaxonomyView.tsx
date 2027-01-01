// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useMemo, useState } from 'react';

import { Icon, IconName } from '@/common/icons';
import { CommandPanel } from '@/components/commands/CommandPanel';
import { ReviewStateChip } from '@/components/documents/ReviewStateChip';
import {
	ReviewLegend,
	reviewBorder,
	ReviewStateMark,
	reviewStroke,
} from '@/components/documents/ReviewStateMark';
import { CommandTab } from '@/enums/commands';
import { ReviewState } from '@/enums/documents';
import { t } from '@/lib/i18n';
import type {
	DocumentGraph,
	DocumentGraphLink,
	DocumentGraphNode,
	DocumentItem,
} from '@/types/documents';
import { statementLabel } from './ExplorationSemantic';
import { PANEL_CARD_CLASS, StatementCard } from './StatementCard';

const HIERARCHY = new Set(['IS_A', 'PART_OF']);

// Pixels. A column per level of the hierarchy, a row per Term.
export const BOX_W = 184;
export const BOX_H = 34;
const COL_GAP = 96;
const ROW_H = 46;
const PAD = 24;
// Rows between two trees of the forest.
const TREE_GAP = 0.5;

export type TaxonomyBox = {
	/** Unique per place: a Term under two broader Terms is drawn under each. */
	key: string;
	term: DocumentGraphNode;
	/** The `IS_A` or `PART_OF` to the box it hangs under; null for a root. */
	relation: DocumentGraphLink | null;
	parentKey: string | null;
	depth: number;
	x: number;
	y: number;
};

export type TaxonomyLayout = { boxes: TaxonomyBox[]; width: number; height: number };

/**
 * The Terms of `graph` as a forest along `IS_A` and `PART_OF` (plan D13):
 * a root is a Term with narrower Terms and no broader one, and each Term is
 * drawn under each of its broader Terms. Laid out left to right, a column
 * per level and a row per leaf, each parent centred on its children, so no
 * connector crosses another. A cycle, which the backend refuses, is cut
 * where it would repeat a Term.
 */
export const taxonomyLayout = (graph: DocumentGraph): TaxonomyLayout => {
	const terms = new Map(
		graph.nodes.filter((node) => node.kind === 'Term').map((node) => [node.id, node]),
	);
	const narrower = new Map<string, DocumentGraphLink[]>();
	const broader = new Set<string>();
	const placed = new Set<string>();
	graph.links.forEach((link) => {
		if (!HIERARCHY.has(link.kind) || !terms.has(link.source) || !terms.has(link.target)) return;
		narrower.set(link.target, [...(narrower.get(link.target) ?? []), link]);
		broader.add(link.source);
		placed.add(link.source);
		placed.add(link.target);
	});
	const byName = (a: string, b: string) =>
		(terms.get(a)?.name ?? '').localeCompare(terms.get(b)?.name ?? '');
	const roots = [...placed].filter((id) => !broader.has(id)).sort(byName);

	const boxes: TaxonomyBox[] = [];
	const reached = new Set<string>();
	let row = 0;
	const place = (
		id: string,
		relation: DocumentGraphLink | null,
		parentKey: string | null,
		depth: number,
		path: string[],
	): number => {
		reached.add(id);
		const key = [...path, id].join('/');
		const children = [...(narrower.get(id) ?? [])]
			.filter((link) => !path.includes(link.source) && link.source !== id)
			.sort((a, b) => byName(a.source, b.source));
		const box: TaxonomyBox = {
			key,
			term: terms.get(id) as DocumentGraphNode,
			relation,
			parentKey,
			depth,
			x: PAD + depth * (BOX_W + COL_GAP),
			y: 0,
		};
		boxes.push(box);
		if (children.length === 0) {
			box.y = PAD + row * ROW_H;
			row += 1;
			return box.y;
		}
		const ys = children.map((link) => place(link.source, link, key, depth + 1, [...path, id]));
		box.y = (ys[0] + ys[ys.length - 1]) / 2;
		return box.y;
	};
	roots.forEach((root) => {
		place(root, null, null, 0, []);
		row += TREE_GAP;
	});
	[...placed].sort(byName).forEach((id) => {
		if (reached.has(id)) return;
		place(id, null, null, 0, []);
		row += TREE_GAP;
	});
	const depth = boxes.reduce((most, box) => Math.max(most, box.depth), 0);
	return {
		boxes,
		width: PAD * 2 + (depth + 1) * BOX_W + depth * COL_GAP,
		height: PAD * 2 + Math.max(row - 1 - TREE_GAP, 0) * ROW_H,
	};
};

/** Elbow from a parent's right edge to its child's left edge, turning halfway between them. */
const connector = (parent: TaxonomyBox, child: TaxonomyBox): string => {
	const x1 = parent.x + BOX_W;
	const y1 = parent.y + BOX_H / 2;
	const x2 = child.x;
	const y2 = child.y + BOX_H / 2;
	const middle = x1 + COL_GAP / 2;
	return `M ${x1} ${y1} H ${middle} V ${y2} H ${x2}`;
};

type TaxonomyViewProps = {
	graph: DocumentGraph;
	/** A statement as last decided on this page. */
	resolve: (item: DocumentItem) => DocumentItem;
	canDecide: boolean;
	onDecided: (item: DocumentItem) => void;
	onOpenTerm: (termId: string) => void;
	/** After a command changed the ontology. */
	onChanged?: () => void;
};

/** The Terms of the documents as a hierarchy, with the related Terms of the selected one beside it. */
export const TaxonomyView = ({
	graph,
	resolve,
	canDecide,
	onDecided,
	onOpenTerm,
	onChanged,
}: TaxonomyViewProps) => {
	const layout = useMemo(() => taxonomyLayout(graph), [graph]);
	const [selectedId, setSelectedId] = useState<string | null>(null);
	const byKey = useMemo(() => new Map(layout.boxes.map((box) => [box.key, box])), [layout]);
	const names = useMemo(() => new Map(graph.nodes.map((node) => [node.id, node.name])), [graph]);
	const selected = graph.nodes.find((node) => node.id === selectedId) ?? null;
	const stateOf = (node: DocumentGraphNode) => {
		const own = node.items.find((item) => item.id === node.id);
		return own != null ? resolve(own).state : node.state;
	};
	const linkState = (link: DocumentGraphLink) =>
		link.item != null ? resolve(link.item).state : link.state;
	const links = selected
		? graph.links.filter(
				(link) =>
					link.kind !== 'CITES' &&
					(link.source === selected.id || link.target === selected.id),
			)
		: [];
	const related = (link: DocumentGraphLink) => {
		const other = link.source === selected?.id ? link.target : link.source;
		let how = statementLabel(link);
		if (HIERARCHY.has(link.kind))
			how = t(
				link.source === selected?.id
					? 'exploration.taxonomy.broader'
					: 'exploration.taxonomy.narrower',
				{ how },
			);
		return { other, how };
	};

	return (
		<div className="flex h-full min-h-0 gap-4 px-4 pb-4 pt-20">
			<div className="flex min-h-0 min-w-0 flex-1 flex-col gap-3">
				{layout.boxes.length > 0 && <ReviewLegend />}
				<div
					className="min-h-0 min-w-0 flex-1 overflow-auto rounded-lg border border-border bg-card/80"
					aria-label={t('exploration.views.taxonomy')}
				>
					{layout.boxes.length === 0 && (
						<p className="p-4 text-sm text-muted-foreground">
							{t(
								canDecide
									? 'exploration.taxonomy.emptyEditable'
									: 'exploration.taxonomy.empty',
							)}
						</p>
					)}
					<div
						className="relative"
						style={{ width: layout.width, height: layout.height + BOX_H }}
					>
						<svg
							className="pointer-events-none absolute inset-0"
							width={layout.width}
							height={layout.height + BOX_H}
							aria-hidden
						>
							{layout.boxes.map((box) => {
								const parent = box.parentKey ? byKey.get(box.parentKey) : null;
								if (parent == null || box.relation == null) return null;
								const stroke = reviewStroke(linkState(box.relation));
								return (
									<g key={box.key}>
										<path
											d={connector(parent, box)}
											fill="none"
											className={stroke.lineClass}
											strokeOpacity={stroke.opacity}
											strokeDasharray={stroke.dash}
											strokeWidth={1.5}
										/>
										<text
											x={box.x - COL_GAP / 4}
											y={box.y + BOX_H / 2 - 5}
											textAnchor="middle"
											className={`${stroke.textClass} text-[10px]`}
										>
											{statementLabel(box.relation)}
										</text>
									</g>
								);
							})}
						</svg>
						{layout.boxes.map((box) => {
							const isSelected = box.term.id === selectedId;
							const fromDocuments = box.term.source === 'document';
							const state = stateOf(box.term);
							return (
								<button
									key={box.key}
									type="button"
									onClick={() => setSelectedId(box.term.id)}
									title={box.term.name}
									aria-pressed={isSelected}
									style={{ left: box.x, top: box.y, width: BOX_W, height: BOX_H }}
									className={`absolute flex items-center gap-1.5 rounded-md border px-2 text-left text-xs font-medium text-foreground shadow-sm transition-colors ${
										isSelected
											? 'bg-primary/15 ring-2 ring-primary/40'
											: 'bg-(--node-term)/15 hover:bg-(--node-term)/25'
									} ${reviewBorder(state, isSelected ? 'border-primary' : 'border-(--node-term)')} ${state === ReviewState.Rejected ? 'line-through opacity-60' : ''}`}
								>
									<Icon
										name={IconName.Terms}
										className="h-3.5 w-3.5 shrink-0 text-(--node-term)"
									/>
									<span className="min-w-0 flex-1 truncate">{box.term.name}</span>
									<ReviewStateMark state={state} />
									{fromDocuments && (
										<Icon
											name={IconName.Copy}
											aria-label={t('exploration.taxonomy.fromDocuments')}
											className="h-3.5 w-3.5 shrink-0 text-muted-foreground"
										/>
									)}
								</button>
							);
						})}
					</div>
				</div>
			</div>
			{selected != null && (
				<StatementCard
					kindLabel={t(
						selected.source === 'document'
							? 'exploration.kind.termFromDocuments'
							: 'exploration.kind.term',
					)}
					icon={IconName.Terms}
					title={selected.name}
					state={stateOf(selected)}
					text={selected.text}
					items={[
						...selected.items,
						...links.flatMap((link) => (link.item ? [link.item] : [])),
					].map(resolve)}
					ownId={selected.id}
					canDecide={canDecide}
					onDecided={onDecided}
					onClose={() => setSelectedId(null)}
					className={PANEL_CARD_CLASS}
				>
					<div className="flex flex-wrap gap-2">
						<button
							type="button"
							onClick={() => onOpenTerm(selected.id)}
							className="text-xs font-medium text-primary underline hover:text-primary-strong"
						>
							{t('exploration.termCard.view')}
						</button>
					</div>
					{links.length > 0 && (
						<div>
							<p className="mb-1 text-xs font-semibold text-foreground">
								{t('exploration.taxonomy.relatedHeading')}
							</p>
							<ul
								aria-label={t('exploration.hoverCard.relatedTerms')}
								className="space-y-1"
							>
								{links.map((link) => {
									const { other, how } = related(link);
									return (
										<li
											key={link.id}
											className="flex items-center gap-2 text-xs"
										>
											<span className="text-muted-foreground">{how}</span>
											<button
												type="button"
												onClick={() => setSelectedId(other)}
												className="font-medium text-primary underline hover:text-primary-strong"
											>
												{names.get(other) ?? other}
											</button>
											{linkState(link) && (
												<ReviewStateChip
													state={linkState(link) as ReviewState}
												/>
											)}
										</li>
									);
								})}
							</ul>
						</div>
					)}
				</StatementCard>
			)}
			{canDecide && <CommandPanel tab={CommandTab.Taxonomy} onApplied={onChanged} />}
		</div>
	);
};
