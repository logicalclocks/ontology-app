// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import type { GraphStore } from '@/enums/graph';

/** A store the caller's Cypher statements may read; `generation` null for a copy not built yet. */
export type CypherStore = {
	store: GraphStore;
	generation: number | null;
	checkpoint_id: string | null;
};

/** `GET graph/stores`: the stores the caller may read, the default first. */
export type CypherStores = {
	owner: boolean;
	stores: CypherStore[];
};

export type CypherRequest = {
	query: string;
	store?: GraphStore;
	limit?: number;
	parameters?: Record<string, unknown>;
};

/** `POST graph/query`: each row's values in the order of `columns`. */
export type CypherAnswer = {
	store: GraphStore;
	generation: number;
	checkpoint_id: string;
	columns: string[];
	rows: unknown[][];
	truncated: boolean;
	ms: number;
};
