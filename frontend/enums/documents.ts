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
	Other = 'other',
}

/** What a member says a file is when adding it: `both` is a glossary and a guide. */
export enum DocumentClass {
	Glossary = 'glossary',
	Guide = 'guide',
	Both = 'both',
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
