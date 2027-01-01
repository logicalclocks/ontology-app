// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import type { ContextKind } from '@/enums/context';

/** A context file of the system's chat agent, as `GET api/context` lists it. */
export type ContextFile = {
	id: string;
	path: string;
	kind: ContextKind;
	size: number;
	created: string | null;
	modified: string | null;
	created_by: string | null;
	modified_by: string | null;
};

export type ContextFileWithBody = ContextFile & { body: string };

/** A metric or context file that answers members marked wrong drew on. */
export type ReviewItem = {
	kind: 'metric' | 'context_file';
	name: string;
	negative: number;
	questions: string[];
};

/** A wrong answer the agent gave from its model's general knowledge. */
export type GeneralAnswer = { question: string; note: string | null; at: string | null };

/** `unread` counts the verdicts whose trace was not read: gone, or past the review's time. */
export type ContextReview = {
	verdicts: number;
	items: ReviewItem[];
	general: GeneralAnswer[];
	unread: number;
};

/** A file the chat agent reads beside the graph, as `GET api/context/tree` lists it. */
export type ContextTreeFile = { path: string; size: number };

/** `generation` is that of the project copy the files are read from; null before one is built. */
export type ContextTree = { generation: number | null; files: ContextTreeFile[] };

/** `generation` is that of the copy the body was read from, newer than the one listed at times. */
export type ContextTreeBody = { path: string; generation: number | null; body: string };
