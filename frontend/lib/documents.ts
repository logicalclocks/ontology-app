// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import {
	AppClassificationState,
	DocumentClass,
	DocumentKind,
	DocumentState,
	DocumentsTab,
	FileChange,
	KindFilter,
} from '@/enums/documents';
import { t, type TextKey } from '@/lib/i18n';
import type {
	AppClassification,
	DocumentItem,
	DocumentSummary,
	DocumentsEntryView,
	DocumentsJob,
	EntryFileCounts,
} from '@/types/documents';

/** How each kind of statement is named on screen. */
const ITEM_KIND_LABEL: Record<string, TextKey> = {
	Term: 'documents.itemKind.term',
	Acronym: 'documents.itemKind.acronym',
	Role: 'documents.itemKind.role',
	System: 'documents.itemKind.system',
	Process: 'documents.itemKind.process',
	Step: 'documents.itemKind.step',
	BusinessRule: 'documents.itemKind.businessRule',
	IS_A: 'documents.itemKind.isA',
	PART_OF: 'documents.itemKind.partOf',
	RELATED_TO: 'documents.itemKind.relatedTo',
	PERFORMS: 'documents.itemKind.performs',
	USES: 'documents.itemKind.uses',
	ABOUT: 'documents.itemKind.about',
	SAME_AS: 'documents.itemKind.sameAs',
	addition: 'documents.itemKind.addition',
	Document: 'documents.itemKind.document',
	Table: 'documents.itemKind.table',
	Column: 'documents.itemKind.column',
	Schema: 'documents.itemKind.schema',
};

/** How a kind of statement is named on screen; a kind without a name as it is. */
export const itemKindLabel = (kind: string | null | undefined): string => {
	if (kind == null) return '';
	const key = ITEM_KIND_LABEL[kind];
	return key != null ? t(key) : kind;
};

/** Statements counted by kind, as `About 2, Business rule 1`, kinds without one left out. */
export const kindCountsLabel = (counts: Record<string, number>) =>
	Object.entries(counts)
		.filter(([, count]) => count > 0)
		.sort(([a], [b]) => itemKindLabel(a).localeCompare(itemKindLabel(b)))
		.map(([kind, count]) =>
			t('documents.remove.kindCount', { kind: itemKindLabel(kind), count }),
		)
		.join(', ');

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
		page != null ? t('documents.place.page', { page: String(page) }) : null,
		heading || null,
		sheet
			? cell_range
				? t('documents.place.sheetCells', { sheet, cells: cell_range })
				: t('documents.place.sheet', { sheet })
			: null,
	]
		.filter(Boolean)
		.join(' · ');

/** A statement in a line: a node's name, or what a relationship or addition says. */
export const itemTitle = (item: DocumentItem): string => {
	const source = item.source?.name ?? '';
	const target = item.target?.name ?? '';
	switch (item.kind) {
		case 'IS_A':
			return t('documents.relation.isA', { source, target });
		case 'PART_OF':
			return t('documents.relation.partOf', { source, target });
		case 'RELATED_TO':
			return item.name != null
				? t('documents.statement.named', { source, relation: item.name, target })
				: t('documents.relation.relatedTo', { source, target });
		case 'PERFORMS':
			return t('documents.statement.performs', { source, target });
		case 'USES':
			return t('documents.relation.uses', { source, target });
		case 'ABOUT':
			return t('documents.statement.about', { source: source.replace(/\.$/, ''), target });
		case 'SAME_AS':
			return t('documents.relation.sameAs', { source, target });
		case 'addition':
			return t('documents.statement.addition', {
				kind: itemKindLabel(item.target?.kind),
				target,
			});
		default:
			return item.name ?? '';
	}
};

/** Synonyms with the language of each translation, as "kund (sv)". */
export const synonymsText = (item: Pick<DocumentItem, 'synonyms' | 'languages'>): string =>
	item.synonyms
		.map((synonym) => {
			const language = item.languages?.[synonym];
			return language ? t('documents.synonym.withLanguage', { synonym, language }) : synonym;
		})
		.join(', ');

const RELATION_STATEMENT: Record<string, TextKey> = {
	IS_A: 'documents.relation.isA',
	PART_OF: 'documents.relation.partOf',
	RELATED_TO: 'documents.relation.relatedTo',
	PERFORMS: 'documents.relation.performs',
	USES: 'documents.relation.uses',
	ABOUT: 'documents.relation.about',
	SAME_AS: 'documents.relation.sameAs',
};

/**
 * A statement named by its kind and name, as a chat answer's sources list
 * it; a relationship's name as the backend gives it (`Backorder IS_A Order
 * line`) reads as a sentence.
 */
export const statementText = (kind: string, name: string | null): string => {
	const statement = RELATION_STATEMENT[kind];
	const at = name?.indexOf(` ${kind} `) ?? -1;
	if (statement != null && name != null && at >= 0)
		return t(statement, {
			source: name.slice(0, at),
			target: name.slice(at + kind.length + 2),
		});
	return t('documents.statement.kindName', {
		kind: itemKindLabel(kind),
		name: name ?? '',
	}).trim();
};

/** The Data section's view of the documents, beside the catalog. */
export const DOCUMENTS_VIEW = '/data?view=documents';

/** `value` as a kind filter; null for anything else. */
export const kindFilterOf = (value: string | null): KindFilter | null =>
	Object.values(KindFilter).find((kind) => kind === value) ?? null;

/**
 * Data > Documents at a tab, with a kind filter, a file open and, on the
 * Entries tab, an entry scrolled to and marked; what is left out the view
 * decides.
 */
export const documentsHref = ({
	tab,
	kind,
	file,
	entry,
}: {
	tab?: DocumentsTab;
	kind?: KindFilter | null;
	file?: string | null;
	entry?: string | null;
}): string => {
	const params = new URLSearchParams({ view: 'documents' });
	if (tab != null) params.set('tab', tab);
	if (kind != null) params.set('kind', kind);
	if (file) params.set('file', file);
	if (entry) params.set('entry', entry);
	return `/data?${params}`;
};

/** A document's details, in the Files tab of Data > Documents, under `kind` when given. */
export const documentHref = (documentId: string, kind?: KindFilter | null): string =>
	documentsHref({ tab: DocumentsTab.Files, kind, file: documentId });

/** Whether a document of `kinds` shows under `filter`: one of a glossary and a guide shows under both. */
export const matchesKind = (kinds: readonly string[], filter: KindFilter): boolean =>
	filter === KindFilter.All || kinds.includes(filter);

/**
 * The entries and documents a kind filter shows: an entry whose kinds match
 * or that owns a document that does, with only those documents and, when its
 * own kinds match, the files available under it.
 */
export const filterByKind = (
	entries: readonly DocumentsEntryView[],
	documents: readonly DocumentSummary[],
	filter: KindFilter,
) => {
	const shown = documents.filter((document) => matchesKind(document.kinds, filter));
	const ids = new Set(shown.map((document) => document.id));
	return {
		documents: shown,
		entries: entries
			.filter(
				(entry) =>
					matchesKind(entry.kinds, filter) ||
					entry.document_ids.some((id) => ids.has(id)),
			)
			.map((entry) =>
				matchesKind(entry.kinds, filter) ? entry : { ...entry, available: [] },
			),
	};
};

/** What a request that set the documents job up and asked it to start says of its `error`. */
export const jobErrorTitle = (job: DocumentsJob): string =>
	job.started ? t('documents.job.startedIncomplete') : t('documents.job.notStarted');

const CLASS_LABEL: Record<DocumentClass, TextKey> = {
	[DocumentClass.Glossary]: 'documents.class.glossary',
	[DocumentClass.Guide]: 'documents.class.guide',
	[DocumentClass.Both]: 'documents.class.both',
	[DocumentClass.Policy]: 'documents.class.policy',
	[DocumentClass.Other]: 'documents.class.other',
};

/** How a member names what a file is when adding it. */
export const classLabel = (choice: DocumentClass): string => t(CLASS_LABEL[choice]);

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

/** What `kinds` say a file is, as a member names it when adding it; the kinds as they are when no choice gives them. */
export const kindsLabel = (kinds: readonly string[]): string => {
	const found = classOf(kinds);
	return found != null ? classLabel(found) : kinds.join(', ');
};

/** How many of `documents` are indexed: the count the Data page's Documents tab and the Indexed files section show. */
export const indexedCount = (documents: readonly DocumentSummary[]): number =>
	documents.filter((document) => document.state === DocumentState.Indexed).length;

/** What an entry's files are read as, or that the app has yet to classify an entry whose kinds say `auto`. */
export const entryKindsLabel = (entry: DocumentsEntryView): string =>
	entry.app_classification?.state === AppClassificationState.Waiting
		? t('documents.entry.toBeClassified')
		: kindsLabel(entry.kinds);

/**
 * What the app made of an entry whose kinds say `auto`, as a sentence. A
 * member who may not read the passages gets no reason for one file, whose
 * model's reason may quote it.
 */
export const appClassificationText = (classification: AppClassification): string => {
	if (classification.state === AppClassificationState.Waiting)
		return t('documents.appClassification.waiting');
	if (classification.state === AppClassificationState.Classified) {
		const kinds = kindsLabel(classification.kinds);
		return classification.reason != null
			? t('documents.appClassification.classifiedBecause', {
					kinds,
					reason: classification.reason,
				})
			: t('documents.appClassification.classified', { kinds });
	}
	return t('documents.appClassification.failed', {
		reason: classification.reason ?? t('documents.appClassification.noAnswer'),
	});
};

/** The states of a document no entry owns: leaving at the next run, or its file deleted. */
const IN_NO_ENTRY: ReadonlySet<DocumentState> = new Set([
	DocumentState.Removing,
	DocumentState.Deleting,
	DocumentState.Deleted,
]);

/**
 * Each entry with the listed documents it owns, and the listed documents no
 * entry owns: those the next run takes out, and those whose file is deleted
 * or about to be. A document an entry names that the list leaves out is in
 * no group.
 */
export const documentsByEntry = (
	entries: readonly DocumentsEntryView[],
	documents: readonly DocumentSummary[],
) => {
	const owned = new Set(entries.flatMap((entry) => entry.document_ids));
	return {
		groups: entries.map((entry) => ({
			entry,
			documents: documents.filter((document) => entry.document_ids.includes(document.id)),
		})),
		orphans: documents.filter(
			(document) =>
				!owned.has(document.id) &&
				document.state != null &&
				IN_NO_ENTRY.has(document.state),
		),
	};
};

/** Whether the file at `path` is in what `entry` lists: below its directory, directly unless it reads subdirectories. */
const listedBy = (entry: DocumentsEntryView, path: string): boolean =>
	path.startsWith(`${entry.path}/`) &&
	(entry.recursive || !path.slice(entry.path.length + 1).includes('/'));

/** The paths an entry shows as its files: its documents, then the new files available under it. */
const shownFiles = (entry: DocumentsEntryView, paths: ReadonlyMap<string, string>): string[] => [
	...entry.document_ids.flatMap((id) => paths.get(id) ?? []),
	...entry.available.filter((file) => file.change === FileChange.New).map((file) => file.path),
];

/**
 * The files `entry` shows as its own, and how many files of what its
 * directory lists show under other entries, each file belonging to the
 * entry that reads it. `entries` and `documents` unfiltered.
 */
export const entryFileCounts = (
	entry: DocumentsEntryView,
	entries: readonly DocumentsEntryView[],
	documents: readonly DocumentSummary[],
): EntryFileCounts => {
	const paths = new Map(documents.map((document) => [document.id, document.path]));
	return {
		own: shownFiles(entry, paths).length,
		elsewhere: entries
			.filter((other) => other.path !== entry.path)
			.flatMap((other) => shownFiles(other, paths))
			.filter((path) => listedBy(entry, path)).length,
	};
};

/** An entry's line: its own files, how its directory is read, and the files in it other entries show. */
export const entryFilesText = (
	entry: Pick<DocumentsEntryView, 'directory' | 'recursive'>,
	{ own, elsewhere }: EntryFileCounts,
): string => {
	const listed = !entry.directory
		? t('documents.entry.filesListed', { count: own })
		: entry.recursive
			? t('documents.entry.filesListedRecursive', { count: own })
			: t('documents.entry.filesListedDirectoryOnly', { count: own });
	if (elsewhere === 0) return listed;
	return t('documents.entry.listedAndElsewhere', {
		listed,
		elsewhere: t('documents.entry.filesElsewhere', { count: elsewhere }),
	});
};

/**
 * Why a document has no `extracted_at`: extracted before the app recorded
 * the time, which leaves only its version; read as Other; or not yet.
 */
export const extractionNote = (
	document: Pick<DocumentSummary, 'kinds' | 'extraction_version'>,
): string => {
	if (document.extraction_version != null)
		return t('documents.extraction.dateNotRecorded', {
			version: String(document.extraction_version),
		});
	const extractable = [DocumentKind.Glossary, DocumentKind.Guide, DocumentKind.Policy].some(
		(kind) => document.kinds.includes(kind),
	);
	return extractable ? t('documents.extraction.notYet') : t('documents.extraction.other');
};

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
	const text = t('documents.selection.warning', {
		count: files,
		passages: t('documents.count.passages', { count: passages }),
		minutes: t('documents.count.minutes', { count: minutes }),
		sections: EXTRACT_CALLS,
		runs: t('documents.count.runs', { count: runs }),
	});
	const strong = files > WARN_STRONGLY.files || passages > WARN_STRONGLY.passages;
	return {
		strong,
		text: strong ? t('documents.selection.warningStrong', { warning: text }) : text,
	};
};
