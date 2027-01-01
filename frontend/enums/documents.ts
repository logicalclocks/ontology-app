// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

/** The review state of a statement a document made (HWORKS-3942 plan D6). */
export enum ReviewState {
	Extracted = 'extracted',
	Certified = 'certified',
	Rejected = 'rejected',
}

/** What a document is read as (plan D11); `other` stands alone: searched, never extracted. */
export enum DocumentKind {
	Glossary = 'glossary',
	Guide = 'guide',
	/** Read as a guide; its business rules bind every answer the chat agent gives (HWORKS-3744). */
	Policy = 'policy',
	Other = 'other',
}

/** What a member says a file is when adding it: `both` is a glossary and a guide. */
export enum DocumentClass {
	Glossary = 'glossary',
	Guide = 'guide',
	Both = 'both',
	Policy = 'policy',
	Other = 'other',
}

/** Where a document is on its way into the ontology, as `GET api/documents` says. */
export enum DocumentState {
	Indexed = 'indexed',
	/** Its passages are searchable; its statements wait for a run to extract them. */
	Pending = 'pending',
	Failed = 'failed',
	/** No entry covers it any more, or its file is gone: the next run takes it out. */
	Removing = 'removing',
	/** The system's owner asked for its file to be deleted: the next run deletes it. */
	Deleting = 'deleting',
	/** Its file is deleted; `kept` on the document says what of it stays. */
	Deleted = 'deleted',
}

/** What was extracted from a document, which goes with its file or stays when the file is deleted. */
export enum Extracted {
	/** Its passages in the search index, with its page counts. */
	Passages = 'passages',
	/** What it states in the ontology. */
	Statements = 'statements',
}

/** What the app made of a documents entry whose kinds say `auto`. */
export enum AppClassificationState {
	/** The next documents run that lists a file under it classifies it. */
	Waiting = 'waiting',
	Classified = 'classified',
	/** The fast model gave no kinds, or no file could be read: its files are read as Other. */
	Unclassified = 'unclassified',
}

/** Why a file of an entry is available for indexing. */
export enum FileChange {
	New = 'new',
	Changed = 'changed',
}

/** Where a passage's text came from: its text layer, or a vision model's reading of a page without one. */
export enum PassageOrigin {
	Text = 'text',
	Scan = 'scan',
}

/** Which documents the documents views show, by what they are read as; `all` leaves none out. */
export enum KindFilter {
	All = 'all',
	Glossary = 'glossary',
	Guide = 'guide',
	Policy = 'policy',
	Other = 'other',
}

export enum DocumentsTab {
	Files = 'files',
	Entries = 'entries',
	Items = 'items',
}
