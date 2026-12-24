// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { CertificationStatus } from '@/enums/certification';
import type { TagAuthor, TagChip } from '@/types/tags';

/** Who last saved a glossary row, once the detail read has resolved the account. */
export type GlossaryActivity = {
	/** ISO 8601. Null for a row that predates the column. */
	created?: string | null;
	/** ISO 8601. Null until someone saves an edit. */
	modified?: string | null;
	created_by_user?: TagAuthor | null;
	modified_by_user?: TagAuthor | null;
};

export type Term = {
	id: string;
	name: string;
	description: string | null;
	synonyms: string[];
	name_certified: boolean;
	description_certified: boolean;
	/**
	 * Aggregate three-state certification status: the term's own
	 * name/description flags plus every column attribute flag, rolled up
	 * server-side (see `_certification_flags_clause` in auto_ontology/dal/terms.py). Both
	 * `/terms` and `/terms/{id}` return it, and every certification PATCH
	 * returns the recomputed value — never derive it on the client.
	 */
	certification: CertificationStatus;
	/** A user id or a group id. Null when the term is unassigned. */
	owner_id?: string | null;
	/**
	 * In the organisation's glossary: a document made it, or a person
	 * edited or certified it. Otherwise it stands for a table.
	 */
	glossary?: boolean;
	/** Where the Term comes from, a `TermSource`. */
	source?: string | null;
	/** A document's Term's review state: `extracted` or `certified`. */
	state?: string | null;
	/** A document's Term that outlived its document, which was removed. */
	source_lost?: boolean | null;
	/**
	 * Chips on the list card. The paged list resolves them with the page.
	 * Absent only on a response that predates that, which the card treats as
	 * no tags.
	 */
	tags?: TagChip[];
};

export type TermTable = {
	id: string;
	name: string;
	schema_id: string;
	db_id: string;
};

/** The detail read adds the tables and related terms the list card does not. */
export type TermDetail = Term &
	GlossaryActivity & {
		table_count: number;
		tables: TermTable[];
		related_terms: RelatedTerm[];
		tags: TagChip[];
	};

export type AttributeColumnRef = {
	id: string;
	column_name: string;
	table_id: string;
	table_name: string;
	schema_id: string;
	db_id: string;
};

export type ColumnAttribute = {
	id: string;
	name: string;
	description: string | null;
	term_name: string;
	source_column: string;
	datatype: string | null;
	table_id: string;
	/** Profiled sample values from the owning Column, when available. */
	sample_values: string[] | null;
	/** Absent from the patch response, which echoes only the fields it wrote. */
	tags?: TagChip[];
	/** The Column that owns this attribute via `HAS_ATTRIBUTE`, if any. */
	primary_column: AttributeColumnRef | null;
	/** Columns elsewhere that point at this attribute via `SEMANTIC_FK`. */
	referenced_columns: AttributeColumnRef[];
	certified: boolean;
} & GlossaryActivity;

/** `derived` for a metric whose expression reads other metrics, `aggregate` otherwise. */
export type MetricType = 'aggregate' | 'derived';

/** How a metric entered the semantic layer. */
export type MetricOrigin = 'generated' | 'drafted' | 'authored';

/** A metric of the semantic project that reads one of a Term's tables. */
export type TermMetric = {
	id: string;
	/** `<table>.<field>`, such as `sales_orders.order_count`. */
	name: string;
	label: string | null;
	description: string | null;
	type: MetricType | null;
	origin: MetricOrigin | null;
};

/** A column of a Term's tables and the semantic layer's field over it. */
export type TermDimension = {
	column_id: string;
	column_name: string;
	table_id: string;
	table_name: string;
	/** `<dataset>.<field>`, such as `sales_orders.status`. */
	dimension: string;
};

export type TermMetrics = {
	metrics: TermMetric[];
	dimensions: TermDimension[];
};

export type RelatedTerm = {
	id: string;
	name: string;
	description: string | null;
};

export type TermCount = {
	term_id: string;
	count: number;
};

export type RelatedTermCount = TermCount;
