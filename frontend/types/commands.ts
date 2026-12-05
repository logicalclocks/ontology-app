// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import type { CommandState, CommandTab } from '@/enums/commands';

/** An object an operation acts on: a node by its label, or a relationship by its type. */
export type CommandTarget = { label: string; id: string; name: string };

/** One operation of a preview, as the chat shows it. */
export type PlannedOperation = {
	op: string;
	summary: string;
	relation: string | null;
	targets: CommandTarget[];
	process: string | null;
	position: number | null;
	text: string | null;
	/** Objects it changes. */
	count: number;
};

export type CommandSkipped = { summary: string; reason: string };

/** A command of the member's history of a view, with what became of it. */
export type CommandHistoryEntry = {
	id: string;
	tab: CommandTab;
	command: string;
	answer: string;
	operations: { op: string; summary: string; count: number }[];
	/** Objects the preview changes in all. */
	count: number;
	/** What Apply and Cancel name, while the entry is proposed. */
	preview: string | null;
	state: CommandState;
	/** The generation of the graph an apply was published in. */
	generation: number | null;
	done: string[];
	skipped: CommandSkipped[];
	/** Why it was refused, stale or expired, as the member was told. */
	reason: string | null;
	created_at: string;
	decided_at: string | null;
};

/** `GET commands/history`: one page of the member's own commands in a view, newest first. */
export type CommandHistoryPage = { data: CommandHistoryEntry[]; count: number; total: number };

/**
 * `POST commands/interpret`: the chat's answer and the operations it proposes, none when it cannot.
 * `preview` is what Apply sends, `null` without operations; the app holds it for 15 minutes.
 * `entry` is the command as the member's history keeps it.
 */
export type CommandPreview = {
	answer: string;
	preview: string | null;
	operations: PlannedOperation[];
	/** Objects changed in all, each once. */
	count: number;
	entry: CommandHistoryEntry;
};

/** `POST commands/apply`: the summaries of the operations written, and those skipped with why. */
export type CommandOutcome = { data: { done: string[]; skipped: CommandSkipped[] } };
