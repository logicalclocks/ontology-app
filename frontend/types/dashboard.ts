// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import type { SemanticQuery, SemanticRequest } from '@/types/semanticQuery';

/**
 * What a tile's query returned when the calling member last ran it. Mirrors
 * `DashboardTileResult` in `auto_ontology/server/models.py`.
 */
export type DashboardTileResult = {
	refreshed_at: string;
	/** The build of the semantic project it ran on. */
	build: number | null;
	columns: string[];
	rows: Record<string, unknown>[];
	/** A chart spec as a chat answer carries one (`components/ResultChart`); null for a table. */
	chart: Record<string, unknown> | null;
	semantic_query: SemanticQuery;
};

/** A saved chat answer on the dashboard. Mirrors `DashboardTile` in `auto_ontology/server/models.py`. */
export type DashboardTile = {
	id: string;
	title: string;
	/** `metric_query` or `listing`. */
	kind: string;
	request: SemanticRequest;
	/** Whether the result is drawn as the answer's chart was, when its rows allow one. */
	charted: boolean;
	created_by: string;
	created_at: string;
	/** The chat answer it was saved from: its ids, for the member who can open it (`available`). */
	source: {
		conversation_id: string | null;
		message_id: string | null;
		available: boolean;
	} | null;
	/**
	 * The calling member's own result: a tile's rows are read as the member who
	 * refreshes it and shown to nobody else. Absent from a listing asked for
	 * without results; null until the member has refreshed the tile.
	 */
	result?: DashboardTileResult | null;
	/** Why the member's last refresh kept the result they had: it is not current. */
	refresh_error: { message: string; at: string } | null;
};

export type DashboardLimits = {
	/** Tiles the dashboard holds at most. */
	tiles: number;
	/** Rows a tile keeps at most. */
	rows: number;
	/** Queries the dashboard runs at once. */
	refreshes: number;
};

export type Dashboard = {
	tiles: DashboardTile[];
	limits: DashboardLimits;
};
