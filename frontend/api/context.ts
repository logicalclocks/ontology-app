// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { requests } from './requests';
import type {
	ContextFile,
	ContextFileWithBody,
	ContextReview,
	ContextTree,
	ContextTreeBody,
} from '@/types/context';

export const contextApi = {
	list: () => requests.get<{ data: ContextFile[] }>('context'),
	read: (path: string) => requests.get<{ data: ContextFileWithBody }>('context/file', { path }),
	/**
	 * Writes the whole file; a new generation of the ontology holds it. `base` is when the
	 * file edited was last written, null for a new one: 409 when that is no longer so.
	 */
	write: (path: string, body: string, base: string | null) =>
		requests.post<{ data: ContextFile }>('context/file', {
			path,
			body,
			...(base == null ? { create: true } : { base }),
		}),
	/** What the answers members marked wrong drew on; 404 before the system has a chat agent. */
	review: () => requests.get<{ data: ContextReview }>('context/review'),
	/** The files the agent reads beside the graph, from the newest project copy. */
	tree: () => requests.get<{ data: ContextTree }>('context/tree'),
	treeFile: (path: string) =>
		requests.get<{ data: ContextTreeBody }>('context/tree/file', { path }),
	/** Deletes the file; 409 when it was written after `base`, as for `write`. */
	remove: (path: string, base: string | null) => {
		const params = new URLSearchParams({ path, ...(base == null ? {} : { base }) });
		return requests.delete<{ data: { path: string } }>(`context/file?${params}`);
	},
};
