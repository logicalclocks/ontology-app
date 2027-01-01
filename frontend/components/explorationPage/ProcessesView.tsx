// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { useId, useMemo, useState } from 'react';

import { IconName } from '@/common/icons';
import { CommandPanel } from '@/components/commands/CommandPanel';
import { ReviewStateChip } from '@/components/documents/ReviewStateChip';
import {
	ReviewLegend,
	reviewBorder,
	ReviewStateMark,
} from '@/components/documents/ReviewStateMark';
import { CommandTab } from '@/enums/commands';
import { ReviewState } from '@/enums/documents';
import { t } from '@/lib/i18n';
import type {
	DocumentGraph,
	DocumentItem,
	DocumentProcess,
	DocumentProcessActor,
	DocumentProcessStep,
} from '@/types/documents';
import { PANEL_CARD_CLASS, StatementCard } from './StatementCard';

// Pixels: a header column naming each lane, a column per step.
// Four steps fit beside an open card in a 1600-pixel window.
// The lane header's w-[128px] class repeats LANE_HEADER_W: Tailwind reads
// only whole class names in the source.
export const LANE_HEADER_W = 128;
export const COL_W = 236;
export const STEP_W = 204;
export const STEP_H = 136;
export const LANE_H = 164;
const JUMP_LIFT = 12;

const NO_ROLE = '';

export type ProcessLane = { id: string; name: string; actor: DocumentProcessActor | null };
export type PlacedStep = { step: DocumentProcessStep; lane: number; x: number; y: number };
export type ProcessLayout = {
	lanes: ProcessLane[];
	steps: PlacedStep[];
	/**
	 * One SVG path per `NEXT` to the following step. A step without `next`, as
	 * an older response sends it, leads to the following step by position.
	 */
	arrows: string[];
	/** One SVG path per `NEXT` to a step other than the following one, arched above the steps. */
	jumps: string[];
	width: number;
	height: number;
};

/**
 * A process as a flow (plan D13): a lane per role, in the order the steps
 * first reach it, and a lane for steps no role performs; each step in its
 * role's lane (the first role, when several perform it) and in its own
 * column, in order, so the arrow from one step to the next always runs
 * forward through the gap between two columns.
 */
export const processLayout = (process: DocumentProcess): ProcessLayout => {
	const lanes: ProcessLane[] = [];
	const laneOf = new Map<string, number>();
	const steps = [...process.steps].sort((a, b) => a.position - b.position);
	steps.forEach((step) => {
		const role = step.roles[0] ?? null;
		const id = role?.id ?? NO_ROLE;
		if (laneOf.has(id)) return;
		laneOf.set(id, lanes.length);
		lanes.push({ id, name: role?.name ?? t('exploration.processes.noRole'), actor: role });
	});
	const placed = steps.map((step, column) => {
		const lane = laneOf.get(step.roles[0]?.id ?? NO_ROLE) ?? 0;
		return {
			step,
			lane,
			x: LANE_HEADER_W + column * COL_W + (COL_W - STEP_W) / 2,
			y: lane * LANE_H + (LANE_H - STEP_H) / 2,
		};
	});
	const linked = placed.slice(1).flatMap((to, index) => {
		const from = placed[index];
		return from.step.next == null || from.step.next.includes(to.step.id) ? [{ from, to }] : [];
	});
	const arrows = linked.map(({ from, to }) => {
		const x1 = from.x + STEP_W;
		const y1 = from.y + STEP_H / 2;
		const x2 = to.x;
		const y2 = to.y + STEP_H / 2;
		if (y1 === y2) return `M ${x1} ${y1} H ${x2}`;
		const middle = (x1 + x2) / 2;
		return `M ${x1} ${y1} H ${middle} V ${y2} H ${x2}`;
	});
	const column = new Map(placed.map((at, index) => [at.step.id, index]));
	const jumps = placed.flatMap((from, index) =>
		(from.step.next ?? [])
			.filter((id) => column.has(id) && column.get(id) !== index + 1)
			.map((id) => {
				const to = placed[column.get(id) as number];
				const x1 = from.x + STEP_W / 2;
				const x2 = to.x + STEP_W / 2;
				const top = Math.max(Math.min(from.y, to.y) - JUMP_LIFT, 2);
				return `M ${x1} ${from.y} C ${x1} ${top} ${x2} ${top} ${x2} ${to.y}`;
			}),
	);
	return {
		lanes,
		steps: placed,
		arrows,
		jumps,
		width: LANE_HEADER_W + steps.length * COL_W,
		height: lanes.length * LANE_H,
	};
};

type Selected =
	| { kind: 'process'; process: DocumentProcess }
	| { kind: 'step'; process: DocumentProcess; step: DocumentProcessStep }
	| { kind: 'actor'; actorKind: 'role' | 'system'; actor: DocumentProcessActor }
	| { kind: 'rule'; rule: DocumentItem };

/** What is open, by id: its card follows each read of the processes, as after a command. */
type Selection =
	| { kind: 'process'; processId: string }
	| { kind: 'step'; processId: string; stepId: string }
	| { kind: 'actor'; actorKind: 'role' | 'system'; actorId: string }
	| { kind: 'rule'; ruleId: string };

const CHIP =
	'max-w-full truncate rounded-full border bg-(--node-system)/15 px-2 py-0.5 text-[11px] font-medium text-foreground hover:bg-(--node-system)/25';

type ProcessFlowProps = {
	process: DocumentProcess;
	documentName: (id: string) => string;
	onSelect: (selection: Selection) => void;
	selectedId: string | null;
};

const ProcessFlow = ({ process, documentName, onSelect, selectedId }: ProcessFlowProps) => {
	const layout = useMemo(() => processLayout(process), [process]);
	const marker = `arrow-${useId().replace(/:/g, '')}`;
	return (
		<section
			aria-label={t('exploration.processes.processLabel', { name: String(process.name) })}
			className="space-y-3 rounded-lg border border-border bg-card p-4"
		>
			<header className="flex flex-wrap items-center gap-2">
				<button
					type="button"
					onClick={() => onSelect({ kind: 'process', processId: process.id })}
					className="text-sm font-semibold text-foreground hover:text-primary-strong"
				>
					{process.name}
				</button>
				<ReviewStateChip state={process.state} />
				<span className="text-xs text-muted-foreground">
					{process.documents.length > 0
						? process.documents.map(documentName).join(', ')
						: t('exploration.processes.ofNoDocument')}
				</span>
			</header>
			<div className="overflow-x-auto">
				<div
					className="relative"
					style={{ width: layout.width, height: layout.height }}
					aria-label={t('exploration.processes.stepsByRole')}
				>
					{layout.lanes.map((lane, index) => (
						<div
							key={lane.id || 'none'}
							style={{ top: index * LANE_H, height: LANE_H }}
							className={`absolute inset-x-0 border-border ${
								index > 0 ? 'border-t' : ''
							} ${index % 2 === 1 ? 'bg-muted/50' : ''}`}
						>
							<div className="flex h-full w-[128px] items-center border-r border-border px-3">
								{lane.actor ? (
									<div className="flex min-w-0 items-center gap-1">
										<button
											type="button"
											onClick={() =>
												lane.actor &&
												onSelect({
													kind: 'actor',
													actorKind: 'role',
													actorId: lane.actor.id,
												})
											}
											className={`text-left text-xs font-semibold text-(--node-role) hover:underline ${
												lane.actor.state === ReviewState.Rejected
													? 'line-through opacity-60'
													: ''
											}`}
										>
											{lane.name}
										</button>
										<ReviewStateMark state={lane.actor.state} />
									</div>
								) : (
									<span className="text-xs italic text-muted-foreground">
										{lane.name}
									</span>
								)}
							</div>
						</div>
					))}
					<svg
						className="pointer-events-none absolute inset-0"
						width={layout.width}
						height={layout.height}
						aria-hidden
					>
						<defs>
							<marker
								id={marker}
								viewBox="0 0 10 10"
								refX="9"
								refY="5"
								markerWidth="7"
								markerHeight="7"
								orient="auto-start-reverse"
							>
								<path d="M 0 0 L 10 5 L 0 10 z" className="fill-primary" />
							</marker>
						</defs>
						{layout.arrows.map((path) => (
							<path
								key={path}
								d={path}
								fill="none"
								className="stroke-primary"
								strokeWidth={1.5}
								markerEnd={`url(#${marker})`}
							/>
						))}
						{layout.jumps.map((path) => (
							<path
								key={path}
								d={path}
								fill="none"
								className="stroke-primary"
								strokeWidth={1.5}
								strokeDasharray="4 3"
								markerEnd={`url(#${marker})`}
							/>
						))}
					</svg>
					{layout.steps.map(({ step, x, y }) => (
						<div
							key={step.id}
							style={{ left: x, top: y, width: STEP_W, height: STEP_H }}
							className={`absolute flex flex-col gap-1 rounded-md border bg-card p-2 shadow-sm ${
								selectedId === step.id ? 'ring-2 ring-primary/40' : ''
							} ${reviewBorder(step.state, selectedId === step.id ? 'border-primary' : 'border-input')} ${step.state === ReviewState.Rejected ? 'opacity-60' : ''}`}
						>
							<button
								type="button"
								onClick={() =>
									onSelect({
										kind: 'step',
										processId: process.id,
										stepId: step.id,
									})
								}
								title={step.text ?? ''}
								className="flex min-h-0 flex-1 items-start gap-1.5 text-left"
							>
								<span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-primary text-[11px] font-semibold text-primary-foreground">
									{step.position}
								</span>
								<span
									className={`line-clamp-5 min-w-0 flex-1 text-xs text-foreground ${
										step.state === ReviewState.Rejected ? 'line-through' : ''
									}`}
								>
									{step.text}
								</span>
								<ReviewStateMark
									state={step.state}
									className="mt-0.5 h-3.5 w-3.5"
								/>
							</button>
							{step.systems.length > 0 && (
								<div className="flex min-w-0 flex-wrap gap-1 overflow-hidden">
									{step.systems.map((system) => (
										<button
											key={system.id}
											type="button"
											onClick={() =>
												onSelect({
													kind: 'actor',
													actorKind: 'system',
													actorId: system.id,
												})
											}
											className={`${CHIP} inline-flex items-center gap-1 ${reviewBorder(system.state, 'border-(--node-system)/50')} ${
												system.state === ReviewState.Rejected
													? 'line-through opacity-60'
													: ''
											}`}
										>
											<span className="truncate">{system.name}</span>
											<ReviewStateMark
												state={system.state}
												className="h-3 w-3"
											/>
										</button>
									))}
								</div>
							)}
						</div>
					))}
				</div>
			</div>
		</section>
	);
};

/** The processes one set of documents states, and the business rules of those documents. */
export type ProcessGroup = {
	documents: string[];
	processes: DocumentProcess[];
	rules: DocumentItem[];
};

/**
 * The processes grouped by the documents that state them, each group with
 * the rules any of its documents states, so that a document's rules are
 * listed once for all of its processes.
 */
export const processGroups = (
	processes: DocumentProcess[],
	rules: DocumentItem[],
): ProcessGroup[] => {
	const groups = new Map<string, ProcessGroup>();
	processes.forEach((process) => {
		const documents = [...process.documents].sort();
		const key = documents.join('\n');
		const group = groups.get(key) ?? { documents, processes: [], rules: [] };
		group.processes.push(process);
		groups.set(key, group);
	});
	groups.forEach((group) => {
		group.rules = rules.filter((rule) =>
			rule.documents.some((document) => group.documents.includes(document)),
		);
	});
	return [...groups.values()];
};

type RuleListProps = {
	rules: DocumentItem[];
	documents: string;
	onSelect: (selection: Selection) => void;
};

const RuleList = ({ rules, documents, onSelect }: RuleListProps) => (
	<section
		aria-label={t('exploration.processes.rulesOf', { documents })}
		className="rounded-lg border border-border bg-card p-4"
	>
		<p className="mb-1 text-xs font-semibold text-foreground">
			{t('exploration.processes.rulesOf', { documents })}
		</p>
		<ul aria-label={t('exploration.processes.rules')} className="space-y-1">
			{rules.map((rule) => (
				<li key={rule.id} className="flex items-start gap-2 text-xs">
					<button
						type="button"
						onClick={() => onSelect({ kind: 'rule', ruleId: rule.id })}
						className={`text-left text-foreground hover:text-primary-strong ${
							rule.state === ReviewState.Rejected ? 'line-through' : ''
						}`}
					>
						{rule.name}
					</button>
					<ReviewStateChip state={rule.state} />
				</li>
			))}
		</ul>
	</section>
);

/** `selection` as `groups` state it, `null` once it is gone from them. */
const selectedIn = (groups: ProcessGroup[], selection: Selection): Selected | null => {
	const processes = groups.flatMap((group) => group.processes);
	if (selection.kind === 'rule') {
		const rule = groups.flatMap((group) => group.rules).find((r) => r.id === selection.ruleId);
		return rule == null ? null : { kind: 'rule', rule };
	}
	if (selection.kind === 'actor') {
		const actor = processes
			.flatMap((process) => process.steps)
			.flatMap((step) => (selection.actorKind === 'role' ? step.roles : step.systems))
			.find((found) => found.id === selection.actorId);
		return actor == null ? null : { kind: 'actor', actorKind: selection.actorKind, actor };
	}
	const process = processes.find((p) => p.id === selection.processId);
	if (process == null) return null;
	if (selection.kind === 'process') return { kind: 'process', process };
	const step = process.steps.find((s) => s.id === selection.stepId);
	return step == null ? null : { kind: 'step', process, step };
};

type ProcessesViewProps = {
	processes: DocumentProcess[];
	/** The business rules of the processes' documents, each once. */
	rules: DocumentItem[];
	/** For the documents' names and the roles' and systems' own statements. */
	graph: DocumentGraph | null;
	/** A statement as last decided on this page. */
	resolve: (item: DocumentItem) => DocumentItem;
	canDecide: boolean;
	onDecided: (item: DocumentItem) => void;
	/** After a command changed the ontology. */
	onChanged?: () => void;
};

/**
 * Each process the documents state as a flow of its steps in lanes by role,
 * by the documents that state it, followed by those documents' rules.
 */
export const ProcessesView = ({
	processes,
	rules,
	graph,
	resolve,
	canDecide,
	onDecided,
	onChanged,
}: ProcessesViewProps) => {
	const [selection, setSelection] = useState<Selection | null>(null);
	const nodes = useMemo(
		() => new Map((graph?.nodes ?? []).map((node) => [node.id, node])),
		[graph],
	);
	const shown = useMemo(() => {
		const actor = (found: DocumentProcessActor): DocumentProcessActor => {
			const own = nodes.get(found.id)?.items.find((item) => item.id === found.id);
			return {
				...found,
				state: own != null ? resolve(own).state : found.state,
				via: resolve(found.via),
			};
		};
		return processGroups(
			processes.map((process) => ({
				...process,
				state: resolve(process.item).state,
				item: resolve(process.item),
				steps: process.steps.map((step) => ({
					...step,
					state: resolve(step.item).state,
					item: resolve(step.item),
					roles: step.roles.map(actor),
					systems: step.systems.map(actor),
				})),
			})),
			rules.map(resolve),
		);
	}, [processes, rules, nodes, resolve]);
	const documentName = (id: string) => nodes.get(id)?.name ?? id;
	const selected = selection == null ? null : selectedIn(shown, selection);

	let card = null;
	if (selected != null) {
		const common = {
			canDecide,
			onDecided,
			onClose: () => setSelection(null),
			className: PANEL_CARD_CLASS,
		};
		if (selected.kind === 'process') {
			card = (
				<StatementCard
					{...common}
					kindLabel={t('exploration.kind.process')}
					icon={IconName.Exploration}
					title={selected.process.name ?? ''}
					state={selected.process.state}
					items={[selected.process.item]}
					ownId={selected.process.id}
				/>
			);
		} else if (selected.kind === 'step') {
			const { step } = selected;
			card = (
				<StatementCard
					{...common}
					kindLabel={t('exploration.kind.step')}
					icon={IconName.ChevronRight}
					title={t('exploration.processes.stepTitle', {
						process: String(selected.process.name),
						position: String(step.position),
					})}
					state={step.state}
					text={step.text}
					items={[
						step.item,
						...step.roles.map((role) => role.via),
						...step.systems.map((system) => system.via),
					]}
					ownId={step.id}
				/>
			);
		} else if (selected.kind === 'actor') {
			const { actor } = selected;
			const own = nodes.get(actor.id);
			card = (
				<StatementCard
					{...common}
					kindLabel={t(
						selected.actorKind === 'role'
							? 'exploration.kind.role'
							: 'exploration.kind.system',
					)}
					icon={selected.actorKind === 'role' ? IconName.User : IconName.Connection}
					title={actor.name ?? ''}
					state={actor.state}
					items={own?.items ?? []}
					ownId={actor.id}
				/>
			);
		} else {
			card = (
				<StatementCard
					{...common}
					kindLabel={t('exploration.kind.businessRule')}
					icon={IconName.Lightning}
					title={selected.rule.name ?? ''}
					state={selected.rule.state}
					items={[selected.rule]}
					ownId={selected.rule.id}
				/>
			);
		}
	}
	const selectedId = selected?.kind === 'step' ? selected.step.id : null;
	const openProcess =
		selected?.kind === 'process' || selected?.kind === 'step' ? selected.process : null;

	return (
		<div className="flex h-full min-h-0 gap-4 px-4 pb-4 pt-20">
			<div className="flex min-h-0 min-w-0 flex-1 flex-col gap-3">
				<div
					className="min-h-0 min-w-0 flex-1 space-y-4 overflow-y-auto"
					aria-label={t('exploration.views.processes')}
				>
					{shown.length > 0 && <ReviewLegend />}
					{shown.length === 0 && (
						<p className="rounded-lg border border-border bg-card p-4 text-sm text-muted-foreground">
							{t(
								canDecide
									? 'exploration.processes.emptyEditable'
									: 'exploration.processes.empty',
							)}
						</p>
					)}
					{shown.map((group) => (
						<div key={group.documents.join('\n')} className="space-y-4">
							{group.processes.map((process) => (
								<ProcessFlow
									key={process.id}
									process={process}
									documentName={documentName}
									onSelect={setSelection}
									selectedId={selectedId}
								/>
							))}
							{group.rules.length > 0 && (
								<RuleList
									rules={group.rules}
									documents={group.documents.map(documentName).join(', ')}
									onSelect={setSelection}
								/>
							)}
						</div>
					))}
				</div>
			</div>
			{card}
			{canDecide && (
				<CommandPanel
					tab={CommandTab.Processes}
					processId={openProcess?.id ?? null}
					processName={openProcess?.name ?? null}
					onApplied={onChanged}
				/>
			)}
		</div>
	);
};
