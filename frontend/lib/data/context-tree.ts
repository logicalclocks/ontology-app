// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { DataView } from '@/enums/data';
import type { ContextTreeFile } from '@/types/context';

export const CONTEXT_VIEW = `/data?view=${DataView.Context}`;

/** The Context view with the file at `path` open. */
export const contextHref = (path?: string | null): string =>
	path ? `${CONTEXT_VIEW}&file=${encodeURIComponent(path)}` : CONTEXT_VIEW;

/** The file opened first: the views' index, else the first file listed. */
export const FIRST_FILE = 'views/index.md';

/** The folder whose files are all written from the ontology. */
export const GENERATED_FOLDER = 'views';

export type ContextFolder = {
	name: string;
	/** From the copy's root, such as `views/tables`. */
	path: string;
	folders: ContextFolder[];
	files: ContextTreeFile[];
};

/**
 * `files` as folders, by their paths: `context` then `views` at the top,
 * each folder's subfolders before its files, both by name.
 */
export const contextTree = (files: ContextTreeFile[]): ContextFolder[] => {
	const root: ContextFolder = { name: '', path: '', folders: [], files: [] };
	files.forEach((file) => {
		const parts = file.path.split('/');
		let folder = root;
		parts.slice(0, -1).forEach((name) => {
			let next = folder.folders.find((found) => found.name === name);
			if (next == null) {
				const path = folder.path ? `${folder.path}/${name}` : name;
				next = { name, path, folders: [], files: [] };
				folder.folders.push(next);
			}
			folder = next;
		});
		folder.files.push(file);
	});
	const sort = (folder: ContextFolder): ContextFolder => ({
		...folder,
		folders: [...folder.folders].sort((a, b) => a.name.localeCompare(b.name)).map(sort),
		files: [...folder.files].sort((a, b) => a.path.localeCompare(b.path)),
	});
	return sort(root).folders;
};

export const fileName = (path: string): string => path.slice(path.lastIndexOf('/') + 1);

/**
 * The file of the copy a relative link in the file at `from` points to, as
 * the views link to each other (`tables/orders.md`, `../index.md`); null
 * for a link with a scheme or an absolute one, and for one that leaves the
 * copy.
 */
export const linkedFile = (from: string, href: string): string | null => {
	const target = href.split('#')[0];
	if (!target || /^[a-z][a-z0-9+.-]*:/i.test(target) || target.startsWith('/')) return null;
	const parts = from.split('/').slice(0, -1);
	for (const part of target.split('/')) {
		if (part === '..') {
			if (parts.length === 0) return null;
			parts.pop();
		} else if (part !== '.' && part !== '') {
			parts.push(part);
		}
	}
	return parts.length > 1 ? parts.join('/') : null;
};
