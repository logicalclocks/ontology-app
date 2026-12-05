// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

/** The Terms page's views: the organisation's glossary, and the Terms that only stand for a table. */
export enum TermsView {
	Glossary = 'glossary',
	Data = 'data',
}

/** What `POST terms/bulk` does to each Term. */
export enum BulkAction {
	Certify = 'certify',
	Remove = 'remove',
}

/** Where a Term comes from: a document, or compile for a table. */
export enum TermSource {
	Document = 'document',
	Semantic = 'semantic',
}
