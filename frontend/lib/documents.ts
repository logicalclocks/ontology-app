// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { DocumentClass, DocumentKind } from '@/enums/documents';
import type { DocumentItem, DocumentsJob } from '@/types/documents';

/** How each kind of statement is named on screen. */
export const ITEM_KIND_LABEL: Record<string, string> = {
	Term: 'Term',
	Acronym: 'Acronym',
	Role: 'Role',
	System: 'System',
	Process: 'Process',
	Step: 'Step',
	BusinessRule: 'Business rule',
	IS_A: 'Is a',
	PART_OF: 'Part of',
	RELATED_TO: 'Related to',
	PERFORMS: 'Performs',
	USES: 'Uses',
	ABOUT: 'About',
	SAME_AS: 'Same as',
	addition: 'Added to',
	Document: 'Document',
	Table: 'Table',
	Column: 'Column',
	Schema: 'Schema',
};

export const itemKindLabel = (kind: string | null | undefined): string =>
	kind == null ? '' : (ITEM_KIND_LABEL[kind] ?? kind);

/** The file name of a project-relative path. */
export const fileName = (path: string | null | undefined): string =>
	path == null ? '' : (path.split('/').pop() ?? path);

type Place = {
	page?: number | null;
	heading?: string | null;
	sheet?: string | null;
	cell_range?: string | null;
};

/** Where in its file a passage is: its page, heading path, and sheet and cells. */
export const passagePlace = ({ page, heading, sheet, cell_range }: Place): string =>
	[
		page != null ? `page ${page}` : null,
		heading || null,
		sheet ? (cell_range ? `sheet ${sheet}, cells ${cell_range}` : `sheet ${sheet}`) : null,
	]
		.filter(Boolean)
		.join(' · ');

/** A statement in a line: a node's name, or what a relationship or addition says. */
export const itemTitle = (item: DocumentItem): string => {
	const source = item.source?.name ?? '';
	const target = item.target?.name ?? '';
	switch (item.kind) {
		case 'IS_A':
			return `${source} is a kind of ${target}`;
		case 'PART_OF':
			return `${source} is part of ${target}`;
		case 'RELATED_TO':
			return `${source} ${item.name ?? 'is related to'} ${target}`;
		case 'PERFORMS':
			return `${source} performs: ${target}`;
		case 'USES':
			return `${source} uses ${target}`;
		case 'ABOUT':
			return `${source.replace(/\.$/, '')}, about ${target}`;
		case 'SAME_AS':
			return `${source} is the same as ${target}`;
		case 'addition':
			return `${itemKindLabel(item.target?.kind)} ${target}`;
		default:
			return item.name ?? '';
	}
};

/** Synonyms with the language of each translation, as "kund (sv)". */
export const synonymsText = (item: Pick<DocumentItem, 'synonyms' | 'languages'>): string =>
	item.synonyms
		.map((synonym) => {
			const language = item.languages?.[synonym];
			return language ? `${synonym} (${language})` : synonym;
		})
		.join(', ');

const RELATION_WORDS: Record<string, string> = {
	IS_A: 'is a kind of',
	PART_OF: 'is part of',
	RELATED_TO: 'is related to',
	PERFORMS: 'performs',
	USES: 'uses',
	ABOUT: 'is about',
	SAME_AS: 'is the same as',
};

/**
 * A statement named by its kind and name, as a chat answer's sources list
 * it; a relationship's name as the backend gives it (`Backorder IS_A Order
 * line`) reads as a sentence.
 */
export const statementText = (kind: string, name: string | null): string => {
	const words = RELATION_WORDS[kind];
	if (words != null && name?.includes(` ${kind} `))
		return name.replace(` ${kind} `, ` ${words} `);
	return `${itemKindLabel(kind)} ${name ?? ''}`.trim();
};

/** The Data section's view of the documents, beside the catalog. */
export const DOCUMENTS_VIEW = '/data?view=documents';

/** What a request that set the documents job up and asked it to start says of its `error`. */
export const jobErrorTitle = (job: DocumentsJob): string =>
	job.started
		? 'The documents job started; its setup is not complete'
		: 'The documents job did not start';

/** How a member names what a file is when adding it. */
export const CLASS_LABEL: Record<DocumentClass, string> = {
	[DocumentClass.Glossary]: 'Glossary',
	[DocumentClass.Guide]: 'Guide or processes',
	[DocumentClass.Both]: 'Both',
	[DocumentClass.Other]: 'Other',
};

/** A documents entry's `kinds` for what a member says a file is. */
export const kindsOf = (choice: DocumentClass): string[] => {
	if (choice === DocumentClass.Both) return [DocumentKind.Glossary, DocumentKind.Guide];
	return [choice];
};

/** What an entry's `kinds` say a file is; null for kinds no choice gives. */
export const classOf = (kinds: readonly string[]): DocumentClass | null => {
	const set = new Set(kinds);
	if (set.size === 2 && set.has(DocumentKind.Glossary) && set.has(DocumentKind.Guide))
		return DocumentClass.Both;
	if (set.size !== 1) return null;
	const [only] = set;
	return Object.values(DocumentClass).includes(only as DocumentClass)
		? (only as DocumentClass)
		: null;
};

/** What being indexed for search means, said wherever documents are added. */
export const INDEXED_HELP =
	"Every file chosen here is indexed for search: its text is split into passages, which are embedded and stored in the system's passages feature group, where the app's chat searches them and cites them in its answers. Data owners and Data scientists of the project can search and read the passages. Glossaries and guides are also read for terms, processes, roles and rules; Other is only indexed.";

/** Readable files or estimated passages above which a selection is warned of (HWORKS-3744). */
export const WARN = { files: 200, passages: 5_000 };
/** ...and above which OpenSearch's memory is named too. */
export const WARN_STRONGLY = { files: 2_000, passages: 30_000 };
/** Passages a second a documents job embeds on its two CPU cores. */
const CPU_PASSAGES_A_SECOND = 1.5;
/** Model calls a documents run makes, each reading a section of up to six passages. */
const EXTRACT_CALLS = 200;
const PASSAGES_A_SECTION = 6;

/** The warning for a selection of `files` readable files making about `passages`; null below it. */
export const selectionWarning = (
	files: number,
	passages: number,
): { strong: boolean; text: string } | null => {
	if (files <= WARN.files && passages <= WARN.passages) return null;
	const minutes = Math.max(1, Math.round(passages / CPU_PASSAGES_A_SECOND / 60));
	const runs = Math.max(1, Math.ceil(passages / PASSAGES_A_SECTION / EXTRACT_CALLS));
	const text =
		`These ${files.toLocaleString('en')} files make about ${passages.toLocaleString('en')} passages: ` +
		`on CPU, the first documents run embeds them in about ${minutes} minutes, and extraction reads ` +
		`about ${EXTRACT_CALLS} sections a run, so their terms and processes reach the ontology over ` +
		`about ${runs} ${runs === 1 ? 'run' : 'runs'}. Their passages are searchable after the first run.`;
	const strong = files > WARN_STRONGLY.files || passages > WARN_STRONGLY.passages;
	return {
		strong,
		text: strong
			? `${text} Passages live in the cluster's OpenSearch, whose memory bounds them; ask an administrator first.`
			: text,
	};
};
