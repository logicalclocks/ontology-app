// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

/** A line of a difference; `count` is how many a `skipped` one stands for. */
export type ChangeLine = {
	op: 'added' | 'removed' | 'same' | 'skipped';
	text: string;
	count?: number;
};

/** `changed` when somebody wrote the file since the agent read it: the change is refused then. */
export type ChangedFile = {
	path: string;
	action: 'create' | 'replace' | 'delete';
	changed: boolean;
	lines: ChangeLine[];
};

/** `documents` are the paths of the documents whose rules it changes; `restores` when it puts a rejected rule back in force. */
export type ChangedItem = {
	summary: string;
	lines: ChangeLine[];
	documents: string[];
	restores: boolean;
	changed: boolean;
};

/** `unchanged` was confirmed, and the ontology allowed none of it. */
export type AgentChangeState = 'waiting' | 'applying' | 'applied' | 'unchanged' | 'discarded';

/** What the chat agent proposed for the member, as `GET api/agent/changes/{id}` gives it. */
export type AgentChange = {
	id: string;
	state: AgentChangeState;
	files: ChangedFile[];
	operations: ChangedItem[];
	done: string[];
	skipped: { summary: string; reason: string }[];
	generation: number | null;
};
