// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

/** The views a command can change. */
export enum CommandTab {
	Taxonomy = 'taxonomy',
	Processes = 'processes',
}

/** What became of a command of the chat. */
export enum CommandState {
	/** Its preview waits for Apply or Cancel. */
	Proposed = 'proposed',
	Applied = 'applied',
	Cancelled = 'cancelled',
	/** It planned nothing, or the apply refused it. */
	Refused = 'refused',
	/** An object it read changed before the apply. */
	Stale = 'stale',
	/** Its preview was not held any more: 15 minutes passed, or the app restarted. */
	Expired = 'expired',
}
