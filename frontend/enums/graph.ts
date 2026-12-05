// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

/** What a Cypher statement reads. */
export enum GraphStore {
	/** The generation the app serves: the system's owner only. */
	Graph = 'graph',
	/** The project's copy, which leaves out what an Observer may not see. */
	Copy = 'copy',
}
