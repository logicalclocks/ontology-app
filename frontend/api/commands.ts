// SPDX-FileCopyrightText: Copyright (c) 2026, Hopsworks AB
// SPDX-License-Identifier: Apache-2.0

import { pageQuery, requests } from './requests';
import type { PageParams } from './types';
import type { CommandTab } from '@/enums/commands';
import type { CommandHistoryPage, CommandOutcome, CommandPreview } from '@/types/commands';

export const commandsApi = {
	/** What a command would change; writes nothing but the command's entry in the member's history. */
	interpret: (tab: CommandTab, command: string, processId?: string | null) =>
		requests.post<CommandPreview>('commands/interpret', {
			tab,
			command,
			process_id: processId ?? null,
		}),
	/** Writes the operations of the preview the server holds under `preview`, in one write of the ontology. */
	apply: (tab: CommandTab, preview: string) =>
		requests.post<CommandOutcome>('commands/apply', { tab, preview }),
	/** Drops the preview the server holds under `preview`; its entry is kept as cancelled. */
	cancel: (tab: CommandTab, preview: string) =>
		requests.post<{ data: { cancelled: boolean } }>('commands/cancel', { tab, preview }),
	/** One page of the member's own commands in the view, newest first. */
	history: (tab: CommandTab, page: PageParams = {}) =>
		requests.get<CommandHistoryPage>('commands/history', { tab, ...pageQuery(page) }),
	/** Deletes the member's own commands in the view. */
	clear: (tab: CommandTab) =>
		requests.delete<{ data: { deleted: number } }>(
			`commands/history?tab=${encodeURIComponent(tab)}`,
		),
};
